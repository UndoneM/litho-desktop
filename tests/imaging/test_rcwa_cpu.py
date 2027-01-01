"""Windows SciPy ZGEEV 并行入口及不兼容环境的回退。"""
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import numpy as np
from scipy import linalg

from litho.imaging import rcwa, rcwa_cpu


def _matrix(n):
    rng = np.random.default_rng(2027+n)
    return rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))


class CpuEigTests(unittest.TestCase):
    def test_right_eigenvectors_and_input_preserved(self):
        a = _matrix(17)
        for matrix in (a, a.copy(order="F"), a[::-2, ::2], np.eye(4, dtype=complex),
                       np.array([[1.-2j]])):
            original = matrix.copy()
            matrix.setflags(write=False)
            w, v = rcwa_cpu.eig(matrix)
            self.assertEqual(w.dtype, np.complex128)
            self.assertEqual(v.dtype, np.complex128)
            np.testing.assert_array_equal(matrix, original)
            np.testing.assert_allclose(matrix @ v, v*w, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(v, axis=0), 1., atol=1e-13)

    def test_reject_wrong_capsule_and_integer_width(self):
        from scipy.linalg import cython_lapack
        self.assertIsNone(rcwa_cpu._bind(None))
        self.assertIsNone(rcwa_cpu._bind(cython_lapack.__pyx_capi__["dgeev"]))
        with patch.object(linalg.lapack, "HAS_ILP64", True, create=True), \
                patch.object(rcwa_cpu, "_bind", side_effect=AssertionError):
            self.assertIsNone(rcwa_cpu._driver.__wrapped__())

    def test_fallback(self):
        a = _matrix(7)
        expected = linalg.eig(a)
        with patch.object(rcwa_cpu, "_driver", return_value=None), \
                patch.object(linalg, "eig", wraps=linalg.eig) as delegate:
            actual = rcwa_cpu.eig(a)
            delegate.assert_called_once_with(a)
        for x, y in zip(actual, expected):
            np.testing.assert_array_equal(x, y)

        def no_driver(*args):
            raise AttributeError("入口不可用")

        with patch.object(rcwa_cpu, "_driver", return_value=no_driver), \
                patch.object(linalg, "eig", wraps=linalg.eig) as delegate:
            rcwa_cpu.eig(a)
            delegate.assert_called_once_with(a)
        with patch.object(rcwa_cpu, "_driver", side_effect=AssertionError):
            for b in (a.real, a.astype(np.complex64), a[:0, :0], a.astype(">c16")):
                for x, y in zip(rcwa_cpu.eig(b), linalg.eig(b)):
                    np.testing.assert_array_equal(x, y)

    def test_invalid_inputs(self):
        for a in (np.ones((2, 3), complex), [1, 2], [[complex(np.inf)]], [[1j*np.nan]]):
            with self.assertRaises(ValueError):
                rcwa_cpu.eig(a)

    def test_bad_workspace_and_solver_failure(self):
        a = _matrix(6)

        def no_convergence(*args):
            args[-1].value = 2

        with patch.object(rcwa_cpu, "_driver", return_value=no_convergence):
            with self.assertRaisesRegex(np.linalg.LinAlgError, "info=2"):
                rcwa_cpu.eig(a)
            with patch.object(linalg.lapack, "zgeev_lwork", return_value=(1+0j, 0)), \
                    patch.object(linalg, "eig", return_value="fallback"):
                self.assertEqual(rcwa_cpu.eig(a), "fallback")

    def test_real_parallel_driver(self):
        if rcwa_cpu._driver() is None:
            self.skipTest("当前构建没有兼容的 Windows LP64 Cython LAPACK 接口")
        matrices = [_matrix(n) for n in (1, 2, 18, 50, 98, 162)]
        with rcwa._single_thread():
            expected = [linalg.eig(a) for a in matrices]
            with patch.object(linalg, "eig", side_effect=AssertionError), \
                    ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(rcwa_cpu.eig, matrices*2))
        for (w, v), (w0, v0) in zip(results, expected*2):
            np.testing.assert_array_equal(w, w0)
            np.testing.assert_array_equal(v, v0)
