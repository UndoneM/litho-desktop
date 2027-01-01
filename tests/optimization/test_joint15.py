"""End-to-end checks for constrained joint optimization and replay."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import litho.core.config as config
import litho.optimization.illumination_solve as free
import litho.imaging.layout as layout
import main
import litho.imaging.optics as optics
import litho.optimization.optimize as optimize
import litho.core.project_io as project_io
import litho.imaging.resist as resist


def solve(c,kind="opt"):
    return main.calculate(c,kind,lambda *_:None,lambda:False)


class FreeIllumination(unittest.TestCase):
    def test_web_lattices(self):
        for mode in ("grid","annulus"):
            p=free.basis(mode)
            self.assertEqual(p.shape,(253,2))
            self.assertEqual(len(np.unique(p,axis=0)),253)
            r=np.linalg.norm(p,axis=1)
            if mode=="grid":
                self.assertEqual((min(r),max(r)),(0.,1.))
                np.testing.assert_allclose(p*9,np.round(p*9))
            else:
                np.testing.assert_allclose(r**2,.04+.77*(np.arange(253)+.5)/253)

    def test_gradient_with_nonuniform_clear(self):
        rng=np.random.default_rng(75)
        A=rng.random((7,22))
        w=np.full(7,1/7)
        t=rng.uniform(.4,1.,7)
        args=A,t,rng.random(22)>.5,rng.random(22),[.85,1.,1.15]
        _,g=free._objective(w,*args)
        v=rng.normal(size=7)
        v-=v.mean()
        eps=1e-6
        diff=(free._objective(w+eps*v,*args)[0]-free._objective(w-eps*v,*args)[0])/(2*eps)
        self.assertAlmostEqual(g@v,diff,places=6)
        self.assertAlmostEqual(free.simplex(v).sum(),1.)

    def test_independent_and_dark_start(self):
        c=dict(config.defaults(),n=128,rounds=1,focus_span=0.,dose_mode="fixed",
               opc_on=False,sraf_on=False,source="point",smo_steps=10)
        r=solve(c)
        for p in ([],[[.4,0,0]]):
            other=solve(dict(c,source="custom",source_points=p))
            np.testing.assert_allclose(r["opt"]["source_points"],other["opt"]["source_points"])
            np.testing.assert_allclose(r["opt"]["baseline"],other["opt"]["baseline"])
        pts=np.array(r["opt"]["source_points"])
        self.assertAlmostEqual(pts[:,2].sum(),1.)
        self.assertGreater(np.ptp(pts[:,2]),1e-5)
        self.assertTrue(np.any(np.linalg.norm(pts[:,:2],axis=1)>.8))
        fixed=solve(dict(c,smo_mode="locked"))
        self.assertEqual(fixed['opt']['source_points'],[[0.,0.,1.]])

    def test_map_preset_and_reactivate(self):
        c=dict(config.defaults(),n=128,rounds=1,source="point",smo_seed="preset",
               opc_on=False,sraf_on=False)
        r=optimize.run(c,layout.raster(c),None,None)
        self.assertEqual(r['initial_source_points'],[[0.,0.,1.]])
        self.assertGreater(len(r["source_points"]),1)

    def test_manual_replay_and_safety_map(self):
        c=dict(config.defaults(),n=128,rounds=3,dose=60.,smo_on=False,focus_steps=3,
               dose_mode="range",dose_min=40.,dose_max=200.,dose_steps=3)
        a=solve(c)
        self.assertGreater(a["opt"]["after"]["removed_nm2"],0)
        self.assertTrue(a["sraf"].any())
        result=a['result']
        unsafe=result['sraf_peak']>.9
        self.assertTrue(unsafe.any())
        self.assertFalse(result['passed'][unsafe].any())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"replay.json"
            path.write_text(main.dump(layout.replay(a)),"utf8")
            c2=project_io.load_config(path,config.defaults())
        b=solve(c2,"process")
        for k in ("mask","sraf","goal"):
            np.testing.assert_array_equal(a[k],b[k])
        for k in ("images","cd","epe","passed","sraf_peak"):
            np.testing.assert_allclose(result[k],b['result'][k])
        self.assertTrue(np.allclose(a["opt"]["baseline"],optics.Optics(c,a['goal']).image(c["focus"])))
        with self.assertRaises(ValueError):solve(c2)

    def test_legacy_mode(self):
        c=config.defaults()
        for k in ("smo_mode","smo_steps","smo_seed","epe_limit"):c.pop(k)
        self.assertEqual(config.validate(c)['smo_mode'],"legacy")
        self.assertEqual(config.validate(dict(c,smo_expand=False))['smo_mode'],"locked")


    def test_v10_binary_mask_and_assist_baseline(self):
        # Pinned to the original packaged solver for the bundled HV example.
        import hashlib
        for smo,expected in ((False,(892,2628,440,2072,'7c707d6a09eea733715d94a04514cb26b9c006bd6dc0d31987ddff51231d298e')), (True,(778,3236,1034,934,'d19fde8dd29652f44893865b605d7ef238f28192a1d129419433635a28d20d4e'))):
            c=dict(config.defaults(),mask_rule="free",smo_mode="legacy",smo_on=smo)
            r=optimize.run(c,layout.raster(c),None,None)
            a=r["after"]
            checksum=hashlib.sha256(np.packbits(np.stack((r["mask"]>=.5,r["sraf"]))).tobytes()).hexdigest()
            self.assertEqual((a["error_nm2"],a["added_nm2"],a["removed_nm2"],a["sraf_nm2"],checksum),expected)


if __name__ == "__main__":
    unittest.main()
