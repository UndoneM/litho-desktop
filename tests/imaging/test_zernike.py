"""独立数值验证。运行 python -m unittest tests.imaging.test_zernike。"""
import unittest
import numpy as np
from numpy.testing import assert_allclose as close
import litho.imaging.zernike as z


class WaveTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(z.MODES[:9],((0,0),(1,1),(1,-1),(2,0),(2,2),(2,-2),(3,1),(3,-1),(4,0)))
        self.assertEqual(z.MODES[-1],(14,0))
        u,w = np.polynomial.legendre.leggauss(20)
        r = np.sqrt((u[:,None]+1)/2)
        t = np.arange(40)*np.pi/20
        b = np.array([z.wave(r,t,v) for v in np.eye(64)])
        close(np.einsum("ijk,ljk,j->il",b,b,w)/80,np.eye(64),atol=3e-14)
        close(b[1],2*r*np.cos(t))
        close(b[2],2*r*np.sin(t))
        close(b[3],np.broadcast_to(u[:,None]*np.sqrt(3),b[3].shape),atol=2e-15)
        self.assertEqual(z.wave(0,0,np.eye(64)[63]),-np.sqrt(15))
        close(z.wave([0,1,1.01],0,np.eye(64)[0]),[1,1,0])

    def test_fields(self):
        e = np.eye(64)[2]
        c = dict(scan_count=4,coeff=e.tolist(),field_coeff=[(-e).tolist(),e.tolist()])
        y,w,a = map(np.asarray,zip(*z.fields(c)))
        close(y,[-.75,-.25,.25,.75])
        close(w,np.exp(-2*y*y)/sum(np.exp(-2*y*y)))
        close(a[:,2],[0,.5,1.5,2])
        close(z.fields(dict(c,scan_on=False))[0][2],e)
        close(z.fields(dict(c,aberration_on=False))[0][2],0)
        close([v[1] for v in z.fields(dict(c,profile="trap"))],np.array([1,2,2,1])/6)
        close([v[1] for v in z.fields(dict(c,profile="custom",weights=[1e308,0,0,1e308]))],[.5,0,0,.5])

    def test_reject(self):
        for w in ([0,0],[1,-1],[1],[1,np.nan],[np.inf,1]):
            with self.assertRaises(ValueError):
                z.fields(dict(scan_count=2,profile="custom",weights=w))
        for c in (dict(scan_count=0),dict(coeff=[1]),dict(field_coeff=[[0]]),dict(profile="bad")):
            with self.assertRaises(ValueError):
                z.fields(c)
        for na in (0,-1,np.nan,np.inf,1.1):
            with self.assertRaises(ValueError):
                z.psf(np.zeros(64),na)

    def test_inverse_and_gradient(self):
        a = np.random.default_rng(123).normal(size=64)
        target = z.xyz(a)
        for last in (4,9,64):
            b = z.inverse(target,last=last)
            close(z.xyz(b),target,atol=1e-10)
            close(b[last:],0)
        self.assertLess(np.linalg.norm(b),np.linalg.norm(a))
        x,y,w = z.rays(a)
        close([w@x,w@y],target[:2],atol=1e-10)
        def variance(f):
            x,y,w = z.rays(a,focus=f)
            return w@(x*x+y*y)
        f = target[2]
        close(variance(f+50),variance(f-50),rtol=1e-12)
        self.assertLess(variance(f),variance(f+50))
        # 独立中心差分验证光瞳两轴偏导。
        u = np.polynomial.legendre.leggauss(24)[0]
        p = np.sqrt((u[:,None]+1)/2)*np.exp(2j*np.pi*np.arange(96)/96)
        def opd(v):
            return z.wave(abs(v),np.angle(v),a).ravel()
        for d,g in ((1,x),(1j,y)):
            close((opd(p+d*1e-6)-opd(p-d*1e-6))/2e-6,.33*g,atol=2e-6)

    def test_best_focus_cancels_equivalent_defocus(self):
        na = .33
        for z4 in (-.4, .4):
            a = np.eye(64)[3]*z4
            # f_eff = f + 4√3 Z4/NA²，最小弥散要求 f_eff = 0。
            focus = -4*np.sqrt(3)*z4/na**2
            close(z.xyz(a,na),[0.,0.,focus],atol=1e-13)
            close(z.inverse([0.,0.,focus],na),a,atol=1e-13)
            x,y,_ = z.rays(a,na,focus)
            close([x,y],0.,atol=1e-13)
            self.assertGreater(z.psf(a,na,focus=focus)[0].max(),
                               z.psf(a,na,focus=-focus)[0].max())

    def test_psf(self):
        for n in (127,128,256):
            a = np.zeros(64)
            im,dx = z.psf(a,n=n)
            close(im.sum(),1)
            close(im,im[::-1,::-1],atol=1e-15)
            close(z.psf(a,n=n,shift=(3*dx,-5*dx))[0],np.roll(im,(-5,3),(0,1)),atol=1e-15)
            a[:3] = [1e10,3*dx*.33/2,-5*dx*.33/2]
            close(z.psf(a,n=n)[0],np.roll(im,(-5,3),(0,1)),atol=1e-15)
        a = np.eye(64)[3]*.4
        self.assertGreater(z.psf(a,focus=z.xyz(a)[2])[0].max(),z.psf(a)[0].max())

    def test_arc(self):
        x,y,h,w,a = z.arc_grid({})
        self.assertEqual(a.shape,(5,13,64))
        close(y[:,6],h*1.25e6)
        ctrl = np.zeros((6,2))
        ctrl[3,1] = .6
        rows = np.array([z.mirror(v,ctrl) for v in h])
        q,b = z.optimize_arc(h,rows,w)
        close(b,0,atol=1e-14)
        self.assertLessEqual(abs(q).max(),1)
        rows[:,1] += 100
        rows[:,4] = 7
        q,b = z.optimize_arc(h,rows,w,active=[5])
        close(q[:5],0)
        close(b[:,4],7)
        self.assertLessEqual(abs(q).max(),1)
        self.assertLess(np.linalg.norm(b),np.linalg.norm(rows))


if __name__=="__main__":
    unittest.main()

