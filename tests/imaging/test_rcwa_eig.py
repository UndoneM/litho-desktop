"""python -B -m unittest -v tests.imaging.test_rcwa_eig"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from litho.imaging import rcwa_eig
from tools import install_rcwa_cuda as installer


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.package = self.root / "私有 CUDA" / "13.4.1"
        self.bin = self.package / "bin" / "x64"
        env = patch.dict(os.environ, LOCALAPPDATA=str(self.root / "user"),
                         ProgramFiles=str(self.root / "programs"), CUDA_PATH=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("LITHO_CUDA_EIG_PATH", None)

    def test_frozen_config_independent_of_executable(self):
        installer._configure(self.package)
        self.bin.mkdir(parents=True)
        for name in rcwa_eig._DLLS[0]:
            (self.bin / name).touch()
        exe = self.root / "dist-v224" / "计算光刻研究工具" / "计算光刻研究工具.exe"
        with patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "executable", str(exe)), \
                patch.object(sys, "_MEIPASS", str(self.root), create=True), \
                patch.object(rcwa_eig.compute_backend, "_cuda_bins") as system:
            for location in (exe, self.root / "installed" / "app.exe"):
                sys.executable = str(location)
                self.assertEqual(list(rcwa_eig._folders()), [self.bin])
                self.assertEqual(list(rcwa_eig._libraries()),
                                 [tuple(self.bin / name for name in rcwa_eig._DLLS[0])])
            installer._config_path().unlink()
            self.assertEqual(list(rcwa_eig._folders()), [])
            system.assert_not_called()

    def test_override_precedes_config_and_rejects_unsafe_paths(self):
        config = installer._configure(self.package)
        for text in ("", ".", "relative", str(self.root / ".." / "lib"),
                     "\\\\server\\share\\cuda", f"{self.root}\n{self.package}"):
            config.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, "rcwa_cuda_path"):
                list(rcwa_eig._folders())
        with patch.dict(os.environ, LITHO_CUDA_EIG_PATH=str(self.root)):
            self.assertEqual(next(rcwa_eig._folders()), self.root)
        config.write_text(str(self.package) + "\n", encoding="utf-8-sig")
        self.assertEqual(next(rcwa_eig._folders()), self.bin)

    def test_installer_is_opt_in(self):
        with patch.object(installer, "urlopen") as fetch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(installer.main([]), 0)
            fetch.assert_not_called()
        self.assertFalse(installer._config_path().exists())

    def test_bad_hash_keeps_previous_installation(self):
        config = installer._configure(self.package)
        before = config.read_bytes()
        dest = self.root / "new"
        with patch.object(installer.sys, "platform", "win32"), \
                patch.object(installer, "urlopen", return_value=io.BytesIO(b"bad manifest")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                installer.install(dest)
        self.assertEqual(config.read_bytes(), before)
        self.assertFalse(dest.exists())

    def test_install_only_expected_files(self):
        def download(relative, dest, expected, size):
            if relative == installer._MANIFEST:
                data = {key: {"windows-x86_64": {"relative_path": key + ".zip",
                                                 "sha256": "dummy", "size": "8"}}
                        for key in installer._COMPONENTS}
                dest.write_text(json.dumps(data), encoding="utf-8")
            else:
                with zipfile.ZipFile(dest, "w") as z:
                    z.writestr(f"{dest.stem}/LICENSE", "license")
                    for name in (*installer._COMPONENTS[dest.stem], "extra.dll"):
                        z.writestr(f"{dest.stem}/bin/x64/{name}", "test")

        with patch.object(installer.sys, "platform", "win32"), \
                patch.object(installer, "_download", side_effect=download), \
                patch("sys.stdout", io.StringIO()):
            self.assertEqual(installer.main(["--install", str(self.package)]), 0)
            with self.assertRaises(RuntimeError):
                installer.install(self.package)
        self.assertEqual(rcwa_eig._configured_bin(), self.bin)
        expected = {name for names in installer._COMPONENTS.values() for name in names}
        self.assertEqual({p.name for p in self.bin.iterdir()}, expected)


class BackendTests(unittest.TestCase):
    def test_explicit_path_is_exclusive(self):
        root = Path(__file__).resolve().parent
        with patch.dict(os.environ, LITHO_CUDA_EIG_PATH=str(root)), \
                patch.object(rcwa_eig.compute_backend, "_cuda_bins") as system:
            folders = list(rcwa_eig._folders())
            self.assertIn(root, folders)
            self.assertIn(root / "bin" / "x64", folders)
            self.assertIn(root / "13.4.1" / "bin" / "x64", folders)
            system.assert_not_called()
        with patch.dict(os.environ, LITHO_CUDA_EIG_PATH="relative"):
            with self.assertRaisesRegex(RuntimeError, "LITHO_CUDA_EIG_PATH"):
                list(rcwa_eig._folders())

    def test_unavailable(self):
        with patch.object(rcwa_eig, "_backend", None), \
                patch.object(rcwa_eig, "_libraries", return_value=()):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                rcwa_eig.get_backend()

    def test_failed_probe_releases_handle(self):
        released = Mock()

        def create(runtime, solver, stack):
            stack.callback(released)
            gpu = Mock()
            gpu._probe.side_effect = RuntimeError("probe failed")
            return gpu

        with patch.object(sys, "platform", "win32"), \
                patch.object(rcwa_eig, "_backend", None), \
                patch.object(rcwa_eig, "_libraries", return_value=[("rt", "solver")]), \
                patch.object(rcwa_eig, "_Eig", side_effect=create):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                rcwa_eig.get_backend()
            released.assert_called_once()
            self.assertIsNone(rcwa_eig._backend)

    def test_invalid_and_empty(self):
        gpu = object.__new__(rcwa_eig._Eig)
        for a in ([1], [[1, 2]], [["x"]], [[np.nan]], [[1j*np.inf]], np.ones((2, 2, 2))):
            with self.subTest(a=a), self.assertRaises(RuntimeError):
                gpu.eig(a)
        w, v = gpu.eig(np.empty((0, 0)))
        self.assertEqual(w.shape, (0,))
        self.assertEqual(v.shape, (0, 0))

    def test_info(self):
        rcwa_eig._check_info(0)
        for code in (-3, 5):
            with self.assertRaisesRegex(RuntimeError, str(abs(code))):
                rcwa_eig._check_info(code)

    def test_residual_checks_every_block_at_small_scale(self):
        a = 1e-25j * np.eye(257)
        w = a.diagonal().copy()
        w[-1] *= -1
        with self.assertRaisesRegex(RuntimeError, "257"):
            rcwa_eig._check_residual(a, w, np.eye(len(a), dtype=complex))

    def test_eig_rejects_corrupt_output(self):
        gpu = object.__new__(rcwa_eig._Eig)
        a = np.diag([1j, 2])
        for w, v in [([2, 1j], np.eye(2)), ([1j, 2], np.diag([1, 0])),
                     ([np.nan, 2], np.eye(2)), ([1j, 2], np.diag([np.inf, 1]))]:
            def compute(matrix, values, vectors):
                values[:] = w
                vectors[:] = v

            gpu._compute = compute
            with self.subTest(w=w, v=v), self.assertRaises(RuntimeError):
                gpu.eig(a)


class RealEigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
            raise unittest.SkipTest("需要 64 位 Windows")
        # 显式指定的安装若损坏应直接报错。自动发现时跳过没有 Xgeev 或 GPU 的机器。
        if not os.environ.get("LITHO_CUDA_EIG_PATH"):
            for runtime, solver in rcwa_eig._libraries():
                lib = ct.WinDLL(str(solver), winmode=rcwa_eig._WINMODE)
                if not hasattr(lib, "cusolverDnXgeev"):
                    continue
                count = ct.c_int()
                rt = ct.WinDLL(str(runtime), winmode=rcwa_eig._WINMODE)
                if rt.cudaGetDeviceCount(ct.byref(count)) == 0 and count.value:
                    break
            else:
                raise unittest.SkipTest("需要支持 cusolverDnXgeev 的 CUDA 和 GPU")
        cls.gpu = rcwa_eig.get_backend()

    def check_eigenpairs(self, a):
        original = a.copy()
        w, v = self.gpu.eig(a)
        assert_array_equal(a, original)
        self.assertEqual(w.dtype, np.complex128)
        self.assertEqual(v.dtype, np.complex128)
        self.assertEqual(w.shape, (len(a),))
        self.assertEqual(v.shape, a.shape)
        a = a.astype(np.complex128)
        assert_allclose(np.linalg.norm(v, axis=0), 1, atol=2e-13, rtol=0)
        assert_allclose(a @ v, v*w, rtol=2e-12, atol=2e-12)
        # 不依赖排序、相位或重根子空间中基的选择。
        ref = linalg.eigvals(a)
        i, j = linear_sum_assignment(abs(w[:, None] - ref))
        assert_allclose(w[i], ref[j], rtol=2e-11, atol=2e-11)

    def test_general_complex(self):
        self.assertIn("cusolverDnXgeev", self.gpu.name)
        self.assertIs(self.gpu, rcwa_eig.get_backend())
        rng = np.random.default_rng(4090)
        a = (rng.normal(size=(37, 74)) + 1j*rng.normal(size=(37, 74)))[::-1, ::2]
        for matrix in (a, a.copy(), np.asfortranarray(a), a.astype(np.complex64)):
            matrix.setflags(write=False)
            self.check_eigenpairs(matrix)

    def test_small_and_degenerate(self):
        for a in (np.array([[3-2j]]), np.array([[0, -1], [1, 0]]),
                  np.zeros((5, 5)), np.diag([1j, 1j, 2, -3j])):
            with self.subTest(a=a):
                self.check_eigenpairs(a)

    def test_shared_handle(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(self.check_eigenpairs, [np.array([[k, 2j], [1, 3]]) for k in range(6)]))

    def test_release_after_solver_failure(self):
        with patch.object(self.gpu, "_geev", side_effect=RuntimeError("solver failed")), \
                patch.object(self.gpu, "_free", wraps=self.gpu._free) as free, \
                patch.object(self.gpu, "_free_host", wraps=self.gpu._free_host) as free_host:
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                self.gpu.eig(np.eye(9))
            args = self.gpu._geev.call_args.args
            # A、W、VR、info，工作区按查询返回的非零字节数分配。
            self.assertEqual(free.call_count, 4 + bool(args[-4]))
            self.assertEqual(free_host.call_count, int(bool(args[-2])))
        self.check_eigenpairs(np.array([[0, 1j], [1, 0]]))


if __name__ == "__main__":
    unittest.main()
