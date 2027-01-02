"""实际解析、光学和 UI 路径之间的独立核对。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from litho.core import precision
from litho.imaging import layout, optics, slit_budget as b, zernike as z


def trial(**args):
    c=precision.preset(precision.engineering_example(),"fast")
    c.update(n=128,source="point",jitter_on=False,flare_on=False,oob_on=False,
             mask3d_on=False,apo_on=False,compute_backend="cpu",focus=0.,scan_on=True)
    c.update(args)
    return c


def wave(j, values):
    a=np.zeros((len(values),64))
    a[:,j-1]=values
    return a.tolist()


def run(c,f=0.,mask=None,span=130.,steps=15):
    m=layout.raster(c) if mask is None else mask
    a=optics.Optics(c,m).image(f)
    events=[]
    r=b.analyze(c,m,f,span,steps,a,progress=lambda v,t:events.append(v),cancel=lambda:False)
    assert 0==events[0] and 1==events[-1] and events==sorted(events)
    assert r["reconstruction_error"]<1.e-10
    return r


def closure(r):
    parts=r["parts"]
    for key,total in [("mean_nm","mean_nm"),("variance_nm2","combined_nm")]:
        expect=r[total]**(2 if total=="combined_nm" else 1)
        actual=np.sum([p[key] for p in parts],axis=0)
        assert_allclose(actual,expect,atol=1e-10)
    if "within_nm" in r:
        assert_allclose(sum(p["within_variance_nm2"] for p in parts),r["within_nm"]**2,atol=1e-10)


class Geometry(unittest.TestCase):
    def test_injected_tilt_focus_weights_and_rebase(self):
        a=np.zeros((5,64))
        a[:,1]=np.arange(5)*.165
        a[:,2]=-2*a[:,1]
        a[:,3]=[0,.1,.2,.3,.4]
        c=trial(field_coeff=a.tolist(),profile="custom",weights=[1,0,2,3,4],focus=-3.,
                jitter_on=True,jitter=.6,drift_x=2.5)
        r=b.geometry(c)
        assert_allclose(r["y_mm"],[-1,-.5,0,.5,1])
        w=np.array([.1,0,.2,.3,.4])
        assert_allclose(r["weights"],w)
        f4=4*np.sqrt(3)/.33**2
        k=np.arange(5)
        raw=np.column_stack([2*k-2,-2*k,-3+f4*k*.1])
        mu=w@raw
        cov=(raw-mu).T@(w[:,None]*(raw-mu))
        assert_allclose(r["mean_nm"],mu)
        assert_allclose(r["cov_nm2"],cov)
        assert_allclose(r["combined_nm"]**2,cov.diagonal()+[.36,.36,0])
        assert_allclose(r["best_nm"][[0,4]],[0,-.4*f4])
        self.assertTrue(np.isnan(r["xyz_nm"][1]).all())
        closure(r)
        for v in (0.,110.,-60.):
            s=b.at_focus(r,v)
            closure(s)
            assert_allclose(s["mean_nm"],mu+[0,0,v+3],atol=1e-10)
            assert_allclose(s["sigma_nm"],r["sigma_nm"])
            assert_allclose(s["within_nm"]**2,((raw[:,2]+3+v)**2@w)*.33**2/4)
        self.assertEqual(r["focus_nm"],-3.)
        self.assertEqual(r["parts"][0]["mean_nm"][2],-3.)

    def test_covariance_cancellation_and_inverse(self):
        c=trial(scan_count=3,profile="flat",drift_x=-1.5,
                field_coeff=wave(2,[-.33,0,.33]))
        r=b.geometry(c)
        self.assertLess(r["parts"][4]["variance_nm2"][0],0.)
        assert_allclose(r["sigma_nm"],[np.sqrt(2/3),0.,0.])
        closure(r)
        c["drift_x"]=-3.
        assert_allclose(b.geometry(c)["combined_nm"],0.,atol=1e-13)
        a=z.inverse([2.,3.,5.],.33,4)
        c=trial(coeff=a.tolist(),scan_on=False,focus=5.)
        s=b.geometry(c)
        assert_allclose(s["mean_nm"],[2,3,0],atol=1e-12)
        assert_allclose(s["sigma_nm"],0.)
        assert_allclose(s["within_nm"],0.,atol=1.e-7)

    def test_all_modes_spot_and_column(self):
        rng=np.random.default_rng(37)
        a=rng.normal(size=(3,64))*.02
        table=np.ones((3,13))
        table[:,0]=[1,1,3]
        c=trial(field_coeff=a.tolist(),slit_map_on=True,slit_map=table.tolist(),scan_count=3,
                slit_column=1,scan_tilt=5.,focus=8.,drift_y=2.)
        r=b.geometry(c)
        self.assertEqual(len(r["modes"]),64)
        assert_allclose(r["weights"],[.2,.2,.6])
        var=np.zeros(2)
        for i,(pos,w,coeff) in enumerate(z.fields(c)):
            x,y,area=z.rays(coeff,focus=8+5*pos,samples=24)
            var+=w*np.array([area@((a-a@area)**2) for a in [x,y]])
            assert_allclose(r["xyz_nm"][i,:2],[area@x,area@y+2*pos],atol=1e-11)
        assert_allclose(r["within_nm"]**2,var)
        closure(r)
        c.update(aberration_on=False)
        self.assertEqual(len(b.geometry(c)["modes"]),0)
        c.update(scan_on=False)
        assert_allclose(b.geometry(c)["sigma_nm"],0.)

    def test_zero_centroid_with_astigmatism(self):
        r=b.geometry(trial(coeff=wave(5,[.7])[0]))
        assert_allclose(r["mean_nm"],0.)
        assert_allclose(r["combined_nm"],0.)
        self.assertGreater(r["spot_nm"].min(),0.)
        assert_allclose(r["modes"][0]["within_variance_nm2"],r["spot_nm"]**2)


class Optical(unittest.TestCase):
    def test_symmetric_drift_residual_and_best_focus(self):
        a=wave(3,[-.33,0,.33])
        # 圆点在离焦时保持中心对称，能把刚体位移和 H/V 线条的形变分离。
        c=trial(pattern="dot",count=1,scan_count=3,profile="custom",weights=[1,1,2],
                field_coeff=a,scan_tilt=6.,drift_x=1.5)
        r=run(c,10.,span=60.,steps=25)
        g=b.at_focus(b.geometry(c),10.)
        assert_allclose(r["xyz_nm"][:,:2],g["xyz_nm"][:,:2],atol=1.e-6)
        assert_allclose(r["best_nm"],g["best_nm"],atol=.01)
        closure(r)

    def test_optical_z4_and_coating_difference(self):
        c=trial(coeff=wave(4,[.2])[0],tmm_on=True)
        r=run(c,40.)
        off=run(dict(c,tmm_on=False,polarization="unpolarized"),40.)
        self.assertAlmostEqual(off["mean_nm"][2],40+4*np.sqrt(3)*.2/.33**2,delta=1.)
        part=r["parts"][-2]
        self.assertIn("镀膜",part["name"])
        assert_allclose(r["xyz_nm"]-off["xyz_nm"],part["xyz_nm"],atol=1.e-9)
        self.assertGreater(abs(part["mean_nm"][1]),1.)
        assert_allclose(r["sigma_nm"],0.,atol=1e-12)
        closure(r)

    def test_periodic_tilt_across_pitch_and_invalid_axes(self):
        # 4 copies of a 64 nm pitch. Known tilt steps across the ±32 nm seam.
        c=trial(pattern="H",count=4,length=256.,cd=32.,gap=32.,scan_count=3,
                field_coeff=wave(3,np.array([31.,32.,33.])*.165))
        r=run(c)
        self.assertTrue(np.isnan(r["mean_nm"][0]))
        assert_allclose(r["xyz_nm"][:,1],[31,32,33],atol=1.e-6)
        self.assertLess(r["sigma_nm"][1],1.)
        self.assertTrue(np.isfinite(r["sigma_nm"][2]))
        empty=run(c,mask=np.ones((128,128)))
        self.assertTrue(np.isnan(empty["mean_nm"]).all())

    def test_zero_weight_and_ambiguous_focus(self):
        c=trial(scan_count=3,profile="custom",weights=[0,1,0],coeff=wave(4,[.5])[0])
        r=run(c,0.,span=5.)
        self.assertTrue(np.isnan(r["mean_nm"][2]))
        self.assertTrue(np.isnan(r["xyz_nm"][0]).all())
        self.assertIn("边界",r["status"][1])
        assert_allclose(r["sigma_nm"][:2],0.)

    def test_inverted_focus_recurrence_is_not_focus(self):
        c=trial(n=128,size=42.,pattern="dot",count=1,cd=21.,scan_count=2,scan_tilt=6.)
        r=run(c,span=150.,steps=13)
        self.assertAlmostEqual(r["sigma_nm"][2],3.,delta=.05)
        self.assertFalse(r["in_phase"][:,1].any())
        self.assertIn("反相",r["status"][0])
        r=run(c,f=125.,span=150.,steps=81)
        self.assertAlmostEqual(r["sigma_nm"][2],3.,delta=.005)
        self.assertTrue(np.isnan(r["mean_nm"][:2]).all())

    def test_noninteger_pitch_grid_and_translation_lattice(self):
        # 周期数 3 不整除 128，FFT 的第 125 行是 -3 级。
        m=np.tile(.5+.5*np.sin(np.arange(128)*6*np.pi/128),(128,1)).T
        c=trial(size=192.,scan_count=2,field_coeff=wave(3,np.array([30.,34.])*.165))
        r=run(c,mask=m)
        self.assertEqual(r["period_nm"][1],64.)
        assert_allclose(r["xyz_nm"][:,1],[30.,34.],atol=1e-9)
        assert_allclose(r["sigma_nm"][1],2.)
        # 棋盘对角平移可与不同的单轴选支等价。
        m=((np.indices((128,128))//32).sum(0)%2).astype(float)
        c=trial(size=128.,scan_count=2,field_coeff=[[0.,x*.165,x*.165]+[0.]*61 for x in (14.,18.)])
        r=run(c,mask=m)
        assert_allclose(r["xyz_nm"][:,:2],[[14.,14.],[18.,18.]],atol=1e-8)
        assert_allclose(r["sigma_nm"][:2],2.)

    def test_mixed_field_contributions_and_guard_against_wrong_snapshot(self):
        c=trial(source="custom",source_points=[[.1,.1,1],[.32,-.2,.5]],drift_y=1.,
                coeff=wave(3,[.1])[0],field_coeff=wave(4,[-.1,0,.1]),scan_count=3,
                jitter_on=True,jitter=.6,tmm_on=True,mask3d_on=True,apo_on=True,
                flare_on=True,oob_on=True,scan_tilt=-2.)
        r=run(c,15.,span=150.,steps=21)
        self.assertTrue(np.isfinite(r["xyz_nm"]).all())
        closure(r)
        self.assertGreater(abs(r["parts"][-2]["mean_nm"][1]),1.)
        with self.assertRaisesRegex(ValueError,"原空中像"):
            b.analyze(c,layout.raster(c),15.,120.,9,np.ones((128,128)),
                      progress=lambda *_:None,cancel=lambda:False)

    def test_minimal_optics_config(self):
        mask=layout.raster(trial())
        r=run(dict(n=128,source="point"),mask=mask)
        self.assertTrue(np.isfinite(r["mean_nm"]).all())

    def test_cancel(self):
        c=trial()
        with self.assertRaises(InterruptedError):
            b.geometry(c,lambda:True)
        with self.assertRaises(InterruptedError):
            b.analyze(c,layout.raster(c),1.,20.,5,progress=lambda *_:None,cancel=lambda:True)
