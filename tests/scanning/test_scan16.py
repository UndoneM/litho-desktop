"""Invariants across physical sampling grids, correction modes and reusable plans."""
import unittest

import numpy as np

import litho.core.config as config
import litho.scanning.scan as scan
import litho.scanning.wafer_imaging as wafer_imaging


class Sampling(unittest.TestCase):
    def test_coordinates_and_optical_free_stage_plan(self):
        c=config.defaults()
        c.update(focus=17,scan_tilt=5)
        c["coeff"][3]=.1
        c["scan12c"]=dict(extent="single",scheme="1",surface="flat",mesh=7)
        r=scan.run(c)
        np.testing.assert_array_equal(r["x"][0,0],1.5*np.arange(-8,9))
        np.testing.assert_array_equal(r["y"][0,:,0],.5*np.arange(-32,33))
        np.testing.assert_array_equal(r["ma"],0.)
        np.testing.assert_allclose(r["focus_ma"],17-4*np.sqrt(3)*.1/.33**2)
        s=scan.run(c,grid="exposure",planned=r)
        np.testing.assert_array_equal(s["x"][0,0],np.arange(-12.,13.,2.))
        np.testing.assert_allclose(s["y"][0,:,0],np.arange(-9,10)*33/19)

    def test_split_does_not_move_focus(self):
        for mag in (4.,8.):
            baseline=None
            for share in (0.,15.,100.):
                c={"mag":mag,"scan12c":dict(extent="single",share_z=share,
                     surface="poly",poly="0,0,25\n1,0,10\n0,1,18",datum="zero")}
                p=scan.run(c)
                q=scan.run(c,grid="exposure",planned=p)
                self.assertIs(q["stage_commands"],p["stage_commands"])
                _,_,z,sx,sy=p["trajectory"][0].T
                ws,wp,wr,rs,rp,rr=p["stage_commands"][0].T
                np.testing.assert_allclose(ws-rs/mag**2,-z,atol=1e-12)
                np.testing.assert_allclose(wp-rp/mag,-sy,atol=1e-12)
                np.testing.assert_allclose(wr-rr/mag,sx,atol=1e-12)
                if baseline is None:baseline=p["nce"]
                np.testing.assert_array_equal(baseline,p["nce"])

    def test_no_stale_wave_or_stage_reuse(self):
        c=config.defaults()
        c.update(n=128,source="point",scan12c=dict(extent="single",scheme="4"))
        p=scan.run(c)
        q=scan.run(c,grid="exposure",planned=p)
        for d in (dict(c,focus=1.),dict(c,scan12c=dict(extent="single",scheme="1")),
                  dict(c,coeff=[0.,0.,0.,.7]+[0.]*60)):
            with self.assertRaisesRegex(ValueError,"不匹配"):
                wafer_imaging.local(d,q,123)
            new=scan.run(d,grid="exposure",planned=p)
            self.assertIsNot(new["planning"],p)
        d=dict(c,dose=45.,scan12c=dict(c["scan12c"],focus_step=0.))
        self.assertIs(scan.run(d,grid="exposure",planned=p)["planning"],p)
        self.assertTrue(np.isfinite(wafer_imaging.local(d,q,123)["image"]).all())

    def test_old_project(self):
        p=scan.options({"scan12c":dict(mesh=3,degree=4,surface="xyz",mode="off")})
        self.assertEqual((p["scheme"],p["xyz_method"]),("0","fit"))
        self.assertEqual(scan.options({})["xyz_method"],"direct")

    def test_fit_uses_grid_errors_at_actual_exposure_times(self):
        # 没有离散正则项时检查残差对常数平面的加权正交性。
        c={"scan12c":dict(extent="single",smooth=0.,surface="poly",
               poly="0,0,7\n2,0,200\n2,1,300\n0,3,60",datum="zero",
               samples=3,profile="custom",weights="2,1,5")}
        p=scan.run(c)
        self.assertLess(abs(p["ma"].mean()),1e-9)
        self.assertLess(abs(np.mean(p["ma"]*p["x"])),1e-8)
        self.assertGreater(p["msd"].max(),0.)


if __name__ == "__main__":
    unittest.main()
