"""扫描曝光 几何 ETC、地图和 Qt 配置往返。"""
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from tests._paths import temporary_directory
import litho.scanning.scan as scan
import litho.ui.scanning.scan_ui as scan_ui
import litho.scanning.wafer_inputs as wafer_inputs


def single(**kwargs):
    return scan.run({"scan12c": dict(extent="single", **kwargs)})


class PlanTests(unittest.TestCase):
    def test_web_route_and_dual_sampling(self):
        # 网页 route92 / prepare91 的历史基准显式使用 5 ms，固定狭缝、无挡板或反馈。
        config = {"scan12c": {"wait": 5.}}
        r = scan.run(config)
        self.assertAlmostEqual(r["total"], 14541.129564880634)
        self.assertEqual(r["valid"].shape, (96, 65, 17))
        self.assertEqual(r["valid"].sum(), 90744)
        q = scan.run(config,grid="exposure",planned=r)
        self.assertEqual(q["valid"].shape, (96, 19, 13))
        self.assertEqual(q["valid"].sum(), 20272)
        self.assertIs(q["planning"],r)
        for key in ("nce","time","ma","msd"):
            # 每场中心行有五个 X 重合的采样点。两网格必须按同一条轨迹计算。
            np.testing.assert_allclose(r[key][:,32,::4],q[key][:,9,::3],atol=1e-10,equal_nan=True)
        # 与原网页的连续时间拟合采样不同，独立用每个样本的物理坐标回代新拟合曲线。
        for data in (r,q):
            for i in (0,47,95):
                field=data["fields"][i]
                use=data["valid"][i]
                x=data["x"][i,use,None]-field.x
                y=data["y"][i,use,None]-field.y
                t=data["time"][i,use]
                dy=y-field.entry-field.sign*(t-field.start)*.5
                np.testing.assert_allclose(dy,(x/13)**2+data["pos"]*1.25,atol=1e-11)
                u=(t-field.start)/field.duration
                z,sx,sy=scan._evaluate(data["curves"][i],u).transpose(2,0,1)
                pred=data["height"][i,use,None]-data["reference"]-z-sx*x-sy*dy
                np.testing.assert_allclose(pred,data["nce"][i,use],atol=1e-10)
        self.assertTrue(np.isnan(r["ma"][~r["valid"]]).all())
        np.testing.assert_array_equal(np.isfinite(r["nce"]).all(axis=-1), r["valid"])
        for i, field in enumerate(r["fields"]):
            t = r["time"][i, r["valid"][i]]
            self.assertTrue(np.all(np.diff(t, axis=1)*field.sign < 0))
            self.assertTrue(np.all((t >= field.start) & (t <= field.end)))
            self.assertTrue(np.all(np.diff(field.path[:, 0]) >= -1e-9))
            if i:
                np.testing.assert_allclose(field.path[0], r["fields"][i-1].path[-1])
            self.assertAlmostEqual(field.end, field.path[-1, 0])

    def test_order_and_bounds(self):
        for key, n in (("96", 96), ("shift", 96), ("87", 87)):
            p = scan.options({"scan12c": {"extent": key}})
            fs = scan.route(p)
            self.assertEqual(len(fs), n)
            self.assertEqual(fs[0].sign, 1)
            self.assertLessEqual(fs[-1].end, scan.route(p | {"route": "alternate"})[-1].end+1e-8)
            self.assertLess(fs[0].duration, scan.route(p | {"edge": "full"})[0].duration)
            self.assertEqual(len(set(scan.centers(key))), n)
        p.update(route="nn")
        nn = scan.route(p)
        self.assertEqual(set((g.x, g.y) for g in nn), set(scan.centers("87")))
        self.assertEqual(nn[0].sign, 1)
        self.assertTrue(all(f.sign == 1 for f in scan.route(p | {"route": "up"})))

    def test_datum_and_travel(self):
        kw = dict(surface="poly", poly="0,0,1030", datum="manual", origin=1000)
        r = single(**kw, mode="off")
        np.testing.assert_allclose(r["ma"], 30)
        np.testing.assert_allclose(r["msd"], 0)
        r = single(**kw, mode="z", z_limit=12)
        self.assertTrue(r["fields"][0].limited)
        np.testing.assert_allclose(r["ma"], 18, atol=1e-8)
        self.assertLessEqual(abs(r["trajectory"][0][:, 2]).max(), 12+1e-10)
        np.testing.assert_allclose(single(**kw)["ma"], 0, atol=1e-8)
        np.testing.assert_allclose(single(surface="flat")["nce"], 0)

    def test_large_datum_precision_and_log(self):
        p = dict(surface="poly", poly="0,0,100000000\n1,0,1e-7", samples=7)
        with self.assertLogs(scan.__name__, level="INFO") as log:
            r = single(**p, mode="off")
        self.assertIn("限幅 0 场", log.output[-1])
        np.testing.assert_allclose(r["ma"], r["x"]/150*1e-7, atol=1e-22)
        np.testing.assert_array_equal(single(**p, datum="zero", mode="off")["msd"], 0.)
        small = single(surface="poly", poly="1,0,1e-7", samples=7)
        np.testing.assert_allclose(single(**p)["nce"], small["nce"], atol=1e-21)

    def test_weights_and_symmetry(self):
        a = single()
        for key in ("ma", "msd"):
            np.testing.assert_allclose(a[key], a[key][:, :, ::-1], atol=1e-9)
        p = dict(profile="custom", samples=3, weights="2,0,6")
        r = single(**p, sub=3)
        np.testing.assert_allclose(r["weights"], np.repeat([.25, 0., .75], 3)/3)
        self.assertAlmostEqual(r["weights"].sum(), 1.)
        e = r["nce"][0, 4, 5]
        mean = np.average(e, weights=r["weights"])
        self.assertAlmostEqual(mean, r["ma"][0, 4, 5])
        self.assertAlmostEqual(np.sqrt(np.average((e-mean)**2, weights=r["weights"])),
                               r["msd"][0, 4, 5])
        self.assertTrue(np.isnan(single(**(p | {"weights": "0,1,0"}))["msd"]).all())
        np.testing.assert_allclose(single(samples=1)["pos"], [0])

    def test_surface(self):
        m = single(matrix="1,3\n-3,-1", bow=0)["model"]
        self.assertTrue(m.square)
        self.assertAlmostEqual(m(-150, 150), 1)
        self.assertAlmostEqual(m(150, -150), -1)
        self.assertAlmostEqual(m(0, 0), 0)
        xyz = wafer_inputs.template_csv("xyz").splitlines()[1:]
        m = single(surface="xyz", xyz="\n".join(xyz+["250,0,4"]))["model"]
        self.assertEqual(m.count, len(xyz))
        self.assertLess(m.rms, 1e-10)
        self.assertAlmostEqual(m(0, 0), 2)
        m = single(surface="poly", poly="1,0,3\n1,0,4\n0,1,2")["model"]
        self.assertAlmostEqual(m(150, 0), 7)
        self.assertAlmostEqual(m(0, -150), -2)

    def test_spline_continuity(self):
        for k in (1, 2, 4, 7, 10, 20, 79):
            coeff = scan._basis(k)
            for d in range(6):
                np.testing.assert_allclose(coeff[:-1].sum(axis=1), coeff[1:, 0], atol=1e-10)
                if d == 0:
                    np.testing.assert_allclose(coeff.sum(axis=2)[:, 0], 1, atol=1e-12)
                    np.testing.assert_allclose(coeff.sum(axis=2)[:, 1:], 0, atol=1e-12)
                coeff = np.polynomial.polynomial.polyder(coeff, axis=1)

    def test_invalid_and_cancel(self):
        for args in (dict(speed=1300), dict(segment_mm=0), dict(slit=0), dict(sag=np.nan),
                     dict(surface="poly", poly="1,6,2"), dict(surface="xyz", xyz="1,1,1"),
                     dict(matrix="0,1\n2"), dict(profile="custom", weights="0 0 0 0 0"),
                     dict(extent="custom", centers=[[0, 0], [1, 2]]),
                     dict(extent="custom", centers=[[800, 900]])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                scan.run({"scan12c": args})
        log = []
        with self.assertRaises(InterruptedError):
            scan.run({}, lambda v, msg: log.append(v), lambda: len(log) >= 4)
        self.assertEqual(log[0], 0.)
        self.assertLess(log[-1], 1.)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_edit(self):
        c = dict(scan_count=7, other={"v": [1]}, scan12c=dict(extent="single", focus_step=.5))
        before = json.dumps(c)
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(scan_ui.edit(None, c))

        def accept():
            dialog = self.app.activeModalWidget()
            dialog.save()
        QTimer.singleShot(0, accept)
        saved = scan_ui.edit(None, c)
        self.assertEqual(saved["scan12c"]["focus_step"], .5)
        self.assertNotIn("mesh", saved["scan12c"])
        self.assertEqual(saved["scan12c"]["scheme"], "1")
        self.assertEqual(saved["scan_count"], 7)
        json.dumps(saved, allow_nan=False)
        saved["other"]["v"].append(2)
        self.assertEqual(json.dumps(c), before)

    def test_views_and_imports(self):
        d = scan_ui.Editor(None, {"scan12c": {"extent": "single"}})
        d.initial_preview = False
        self.addCleanup(d.deleteLater)
        d.show()
        self.app.processEvents()
        self.assertFalse(d.grab().isNull())
        with temporary_directory() as folder:
            file = Path(folder)/"data.csv"
            for kind in scan_ui.KINDS:
                d.kind.setCurrentIndex(d.kind.findData(kind))
                file.write_text(wafer_inputs.template_csv(kind), encoding="utf-8-sig")
                d.load_file(file)
                self.assertIsNone(d.result)
                self.assertTrue(d.calculate(), d.summary.text())
            self.assertEqual(len(d.result["fields"]), 6)
            self.assertEqual(d.result["grid_dx"].shape, (6,))
            self.assertEqual(d.result["valid"].shape, (6, 65, 17))
            d.field.setValue(1)
            d.draw()
            d.pick(SimpleNamespace(button=1, inaxes=d.canvas.figure.axes[0], xdata=0, ydata=0))
            self.assertEqual(d.field.value(), 2)
            d.draw()
            x = d.result["x"][1, 32, 14]
            d.pick(SimpleNamespace(button=1, inaxes=d.canvas.figure.axes[1], xdata=x, ydata=0))
            self.assertEqual(d.point, (32, 14))
            d.metric_box.setCurrentIndex(1)
            for tab in range(d.tabs.count()):
                d.tabs.setCurrentIndex(tab)
                d.draw()
                d.canvas.draw()
                self.assertTrue(d.canvas.figure.axes)
            for trajectory in (False, True):
                scan_ui.export_csv(file, d.result, trajectory)
                with file.open(encoding="utf-8-sig") as stream:
                    rows = list(csv.reader(stream))
                self.assertGreater(len(rows), 100)
                self.assertTrue(all(len(row) == len(rows[0]) for row in rows))
            d.clear_grid()
            d.inputs["pre"].setValue(9)
            d.save_btn.click()
            self.assertTrue(d.busy)
            self.assertTrue(d.job.wait(5000))
            self.app.processEvents()
            self.assertFalse(d.busy)
            self.assertIsNotNone(d.result_config)
            self.assertEqual(d.result_config["scan12c"]["pre"], 9.)
        d.reject()


if __name__ == "__main__":
    unittest.main()

