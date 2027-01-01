"""小规模真实传播、层级 GDS、大阵列和独立进程恢复测试。"""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import gdstk
import numpy as np
from PIL import Image

from litho.distributed import batch, _tiles
from litho.imaging import resist
from litho.imaging.coating_pupil import PupilDomainWarning
from litho.imaging.optics import Optics


class Batch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.gds = self.dir / "掩模.gds"
        self.folder = self.dir / "批次"
        self.c = dict(n=128, size=128., mag=4., source="point", mask3d_on=False,
                      focus=21., dose=33., polarization="scalar", scan_on=False)
        # GDS 使用微米。晶圆 nm 的选中图形范围 [-30,120] × [5,77]。
        lib = gdstk.Library()
        leaf = lib.new_cell("LEAF")
        leaf.add(gdstk.rectangle((0, 0), (.12, .288), layer=7, datatype=2),
                 gdstk.rectangle((1., 2.), (2., 3.), layer=7, datatype=1))
        lib.new_cell("TOP").add(gdstk.Reference(leaf, (-.12, .02), columns=3,
                                                rows=1, spacing=(.24, 0)))
        lib.write_gds(self.gds)

    def prepare(self, **kwargs):
        options = dict(layer=(7, 2), core_nm=64., halo_nm=32.)
        options.update(kwargs)
        return batch.prepare(self.gds, self.folder, self.c, **options)

    @property
    def root(self):
        return self.folder / "job"

    def tiles(self):
        return sorted((self.root / "tiles").rglob("*.npz"))

    def test_real_physics_with_halo_and_global_coordinates(self):
        p = self.prepare(top="TOP")
        self.assertEqual((p["nx"], p["ny"]), (3, 2))
        np.testing.assert_allclose(p["bounds_nm"], [-30, 5, 120, 77])
        self.assertEqual(batch.merge(self.folder)["missing"], 6)
        self.gds.unlink()  # 其他 PC 只有共享目录
        trace = []
        work = batch.work(self.folder, progress=lambda f, m: trace.append(f))
        self.assertEqual(trace, sorted(trace))
        self.assertEqual(trace[-1], 1.)
        self.assertEqual(work["processed"], 6)
        # 独立生成首块 128×128 掩模，第二根线穿过右侧边界。
        axis = np.arange(128) - 31.5
        target = (axis[:, None] >= 0) & (axis[:, None] < 72) & (
            (axis[None, :] >= 0) & (axis[None, :] % 60 < 30))
        c = json.loads(Path(p["manifest"]).read_text(encoding="utf-8"))["config"]
        image = Optics(c, target).image(self.c["focus"])
        d = resist.develop(c, image, self.c["dose"])
        crop = np.s_[32:96, 32:96]
        with np.load(self.tiles()[0]) as a:
            np.testing.assert_array_equal(a["mask"], target[crop])
            np.testing.assert_allclose(a["image"], image[crop], atol=1e-7)
            np.testing.assert_allclose(a["resist"], d["resist"][crop], atol=1e-7)
            np.testing.assert_array_equal(a["binary"], d["binary"][crop])
        result = batch.merge(self.folder)
        self.assertEqual(result["done"], 6)
        self.assertEqual(result["summary"], batch.merge(self.folder)["summary"])
        with np.load(result["preview_npz"]) as a, Image.open(result["preview"]) as img:
            np.testing.assert_array_equal(a["mask"], np.tile(np.arange(150) % 60 < 30, (72, 1)))
            np.testing.assert_array_equal(np.asarray(img), a["binary"][::-1]*255)
            self.assertEqual(np.sum(a["mask"] != a["binary"]),
                             result["missing_px"] + result["extra_px"])
        for obj in (p, work, result):
            json.dumps(obj, allow_nan=False)

    def test_nondivisible_bins_blank_tiles_and_hotspots(self):
        lib = gdstk.Library(unit=1e-9)
        lib.new_cell("STRIP").add(gdstk.rectangle((0, 0), (101, 19), layer=3),
                                  gdstk.rectangle((3150, 6), (3161, 19), layer=3))
        lib.write_gds(self.gds)
        self.c.update(mag=1., dose=.1, epe_limit=2.)
        p = self.prepare(core_nm=257., layer=3, halo_nm=12.5)
        self.assertEqual(p["preview_stride"], 3)
        self.assertEqual(p["effective_halo_nm"], 13.)
        self.assertEqual(batch.work(self.folder)["processed"], 13)
        result = batch.merge(self.folder)
        self.assertEqual(result["hotspot_count"], 2)
        self.assertEqual(result["max_epe_nm"], 10.)
        with open(result["hotspots_csv"], encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            self.assertEqual([row["tile"] for row in rows], ["0", "12"])
        target = np.zeros((19, 3161))
        target[:, :101] = target[6:, 3150:] = 1.
        expected = np.array([[target[j:j+3, i:i+3].mean() for i in range(0, 3161, 3)]
                             for j in range(0, 19, 3)])
        with np.load(result["preview_npz"]) as a:
            np.testing.assert_allclose(a["mask"], expected)
            self.assertFalse(a["binary"].any())
        with np.load(self.tiles()[4]) as a:
            self.assertFalse(a["mask"].any())
            self.assertFalse(a["image"].any())  # 全暗窗没有入射功率

    def test_huge_array_implicit_plan(self):
        lib = gdstk.Library(unit=1e-9)
        leaf = lib.new_cell("LINE").add(gdstk.rectangle((0, 0), (10, 10)))
        lib.new_cell("ARRAY").add(gdstk.Reference(leaf, columns=30000, rows=30000,
                                                  spacing=(2048, 2048)))
        lib.write_gds(self.gds)
        p = self.prepare(layer=None, core_nm=512.)
        self.assertEqual(p["total"], 900_000_000)
        self.assertLess(Path(p["manifest"]).stat().st_size, 20000)
        self.assertFalse((self.root / "tiles").exists())
        # 只实际计算第一块就取消，确保没有为后面的块生成任务列表。
        with self.assertRaises(InterruptedError):
            batch.work(self.folder, cancel=lambda: bool(self.tiles()))
        self.assertEqual(len(self.tiles()), 1)
        info = batch.merge(self.folder)
        self.assertEqual(info["missing"], 899_999_999)
        self.assertEqual(info["missing_tiles"], list(range(1, 11)))

    def test_cancel_and_resume_and_conflicting_prepare(self):
        with self.assertRaises(InterruptedError):
            self.prepare(cancel=lambda: True)
        self.assertFalse(self.root.exists())
        self.c.update(stochastic_on=True, seed=456)
        self.prepare()
        self.assertTrue(self.prepare()["reused"])
        with self.assertRaises(FileExistsError):
            self.prepare(core_nm=47.)
        with self.assertRaises(InterruptedError):
            batch.work(self.folder, cancel=lambda: len(self.tiles()) == 2)
        old = {file: file.stat().st_mtime_ns for file in self.tiles()}
        self.assertEqual(batch.work(self.folder)["processed"], 4)
        self.assertEqual(batch.work(self.folder)["skipped"], 6)
        for file, stamp in old.items():
            self.assertEqual(stamp, file.stat().st_mtime_ns)
        with self.assertRaises(InterruptedError):
            batch.merge(self.folder, cancel=lambda: True)
        self.assertFalse(list(self.root.glob("merged-*")))
        result = batch.merge(self.folder)
        damaged = self.tiles()[2]
        damaged.write_bytes(b"partial")
        self.assertEqual(batch.merge(self.folder)["invalid"], 1)
        self.assertEqual(batch.work(self.folder)["processed"], 1)
        self.assertEqual(result["summary"], batch.merge(self.folder)["summary"])

    def test_publish_is_exclusive_and_cancel_is_atomic(self):
        p = self.prepare()
        self.assertEqual(batch.work(self.folder)["processed"], 6)
        path = self.tiles()[0]
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            with batch.publish(path) as stream:
                stream.write(b"late result")
        self.assertEqual(path.read_bytes(), before)
        cancelled = False

        def stop(fraction, message):
            nonlocal cancelled
            if fraction > .2:
                cancelled = True

        with self.assertRaises(InterruptedError):
            batch.merge(self.folder, cancel=lambda: cancelled, progress=stop)
        self.assertFalse(list(self.root.glob("*merge*")))
        self.assertEqual(batch.merge(self.folder)["done"], p["total"])

    def test_epe_lower_bound_for_uniform_window(self):
        mask = np.ones((16, 16), bool)
        crop = np.s_[2:14, 2:14]
        missing = np.zeros((12, 12), bool)
        stats = _tiles._errors(mask, missing, crop, 1.5)
        self.assertTrue(stats["limited"])
        self.assertEqual(stats["epe_nm"], 12.)
        self.assertEqual(stats["missing_px"], 144)

    def test_failed_and_retry(self):
        self.prepare()
        real = _tiles.simulate
        attempts = []

        def fail(job, index, number, cancel):
            attempts.append(number)
            if number == 1 or (number == 0 and attempts.count(0) == 1):
                raise RuntimeError("模拟瞬时或持续故障")
            return real(job, index, number, cancel)

        with patch.object(_tiles, "simulate", fail):
            w = batch.work(self.folder)
        self.assertEqual((w["processed"], w["failed"], w["retries"]), (5, 1, 2))
        self.assertEqual(batch.merge(self.folder)["missing_tiles"], [1])
        self.assertEqual(batch.work(self.folder)["processed"], 1)
        self.assertEqual(batch.merge(self.folder)["status"], "complete")

    def test_shards_and_busy_merge(self):
        with patch.object(batch, "_SHARD", 2):
            p = self.prepare()
            with batch.claim(self.root, p["total"]) as locked:
                self.assertTrue(locked)
                self.assertEqual(batch.merge(self.folder)["status"], "busy")
            self.assertEqual(batch.work(self.folder)["processed"], 6)
            self.assertEqual(batch.merge(self.folder)["status"], "complete")
            self.tiles()[3].unlink()
            self.assertEqual(batch.merge(self.folder)["missing_tiles"], [3])
            self.assertEqual(batch.work(self.folder)["processed"], 1)
            self.assertEqual(batch.merge(self.folder)["status"], "complete")

    def test_local_mask_physics_rejected_before_copy(self):
        for flags, reasons in [
            (dict(edge_roughness_on=True, edge_rms_nm=0.), ["edge_roughness_on", "不连续"]),
            (dict(defect_on=True, defect_height_nm=0.), ["defect_on", "重复计算"]),
            (dict(edge_roughness_on=True, defect_on=True), ["不连续", "重复计算"]),
        ]:
            with self.subTest(flags=flags), self.assertRaises(ValueError) as caught:
                batch.prepare(self.gds, self.folder, dict(self.c, **flags))
            for reason in reasons:
                self.assertIn(reason, str(caught.exception))
            self.assertFalse(self.folder.exists())

    def test_unsupported_old_snapshot_rejected_before_claim(self):
        path = Path(self.prepare()["manifest"])
        original = json.loads(path.read_text(encoding="utf-8"))
        for option in ("edge_roughness_on", "defect_on"):
            old = dict(original, config=dict(original["config"], **{option: True}))
            old.pop("batch_id")
            old["batch_id"] = batch._fingerprint(old)
            path.write_text(json.dumps(old), encoding="utf-8")
            for action in (batch.work, batch.merge):
                with self.subTest(option=option, action=action), self.assertRaisesRegex(
                        ValueError, option):
                    action(self.folder)
            self.assertEqual({p.name for p in self.root.iterdir()}, {"manifest.json", "source.gds"})

    def test_boundary_fractional_pitch_and_zero_halo(self):
        # 63 nm 核心分 32 格，晶圆 X=33 nm 和 Y=68 nm 处均有连续图形穿过。
        self.c.update(n=128, size=256.)
        for halo in (0., 12.1):
            self.folder = self.dir / f"halo-{halo}"
            p = self.prepare(core_nm=63., halo_nm=halo)
            dx = 63./32
            self.assertEqual(p["pixel_nm"], dx)
            self.assertEqual(p["halo_px"], 0 if not halo else 7)
            self.assertEqual(batch.work(self.folder)["processed"], 6)
            result = batch.merge(self.folder)
            x = (np.arange(77)+.5)*dx
            y = (np.arange(37)+.5)*dx
            expected = (y[:, None] < 72) & (x[None, :] < 150) & (x[None, :] % 60 < 30)
            with np.load(result["preview_npz"]) as data:
                np.testing.assert_array_equal(data["mask"], expected)
            with np.load(self.tiles()[-1]) as last:
                self.assertEqual(last["mask"].shape, (5, 13))
                np.testing.assert_allclose(json.loads(str(last["stats"]))["bounds_nm"],
                                           [96., 68., 120., 77.])

    def test_dynamic_coating_matches_explicit_slit_fields_across_seam(self):
        self.c.update(tmm_on=True, dynamic_coating=True, scan_on=True, scan_count=2,
                      slit_map_on=True, slit_column=9, slit_map=[[1.]*13, [3.]*13],
                      mirror_pose=[80.] + [0.]*29, polarization="x")
        p = self.prepare(core_nm=96., halo_nm=16.)
        with self.assertWarns(PupilDomainWarning):
            self.assertEqual(batch.work(self.folder)["processed"], 2)
        result = batch.merge(self.folder)
        # 独立构造两侧含 halo 的掩模。两块均用第 9 列（+4 mm），按 1:3 加权。
        c = json.loads(Path(p["manifest"]).read_text(encoding="utf-8"))["config"]
        self.assertTrue(c["dynamic_coating"])
        self.assertEqual(c["mirror_pose"], self.c["mirror_pose"])
        ref = dict(c, scan_on=False, _field_x_mm=4.)
        y = np.arange(128)-15.5
        with np.load(result["preview_npz"]) as data:
            for start, width in ((0, 96), (96, 54)):
                x = y + start
                target = ((y[:, None] >= 0) & (y[:, None] < 72) & (x[None, :] >= 0)
                          & (x[None, :] < 150) & (x[None, :] % 60 < 30))
                with self.assertWarns(PupilDomainWarning):
                    images = [Optics(dict(ref, _slit_pos=s), target).image(c["focus"])
                              for s in (-.5, .5)]
                self.assertGreater(np.max(abs(images[0]-images[1])), 1e-5)
                expected = (.25*images[0]+.75*images[1])[16:88, 16:16+width]
                np.testing.assert_allclose(data["image"][:, start:start+width], expected,
                                           rtol=1e-6, atol=1e-7)

    def test_dynamic_coating_domain_and_measured_precedence(self):
        self.c.update(dynamic_coating=True, tmm_on=True)
        for change in (dict(mag=5.), dict(na=.34)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "动态镀膜"):
                batch.prepare(self.gds, self.folder, dict(self.c, **change))
        self.assertFalse(self.folder.exists())
        self.c.update(na=.34, tmm_on=False)
        self.prepare()
        self.assertEqual(batch.work(self.folder)["status"], "complete")
        table = np.zeros((1, 1, 2, 2, 2))
        table[0, 0, :, :, 0] = np.eye(2)
        self.c.update(jones_on=True, tmm_on=True, jones_map=table.tolist())
        self.folder = self.dir / "实测优先"
        self.prepare()
        self.assertEqual(batch.work(self.folder)["status"], "complete")

    def test_validation(self):
        for kwargs in [dict(layer=1), dict(top="BAD"), dict(core_nm=0),
                       dict(halo_nm=-1), dict(core_nm=float("nan")), dict(halo_nm=2100)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)
        self.prepare()
        (self.root / "source.gds").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "校验"):
            batch.work(self.folder)

    def test_independent_workers_and_process_death(self):
        self.prepare()
        code = """
import sys
from litho.distributed.batch import work
def report(f, message):
    if message.startswith('正在计算分块'):
        print(message.split()[-1], flush=True)
        sys.stdin.readline()
work(sys.argv[1], progress=report)
"""
        with subprocess.Popen([sys.executable, "-B", "-c", code, str(self.folder)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            try:
                self.assertEqual(child.stdout.readline().strip(), b"1/6")
                w = batch.work(self.folder)
                self.assertEqual((w["processed"], w["busy"]), (5, 1))
                self.assertEqual(batch.merge(self.folder)["missing_tiles"], [0])
            finally:
                child.kill()
                child.wait(timeout=20)
        w = batch.work(self.folder)
        self.assertEqual((w["processed"], w["skipped"]), (1, 5))
        self.assertEqual(batch.merge(self.folder)["done"], 6)
