"""python -m unittest tests.imaging.test_layout"""
import unittest
import json
import numpy as np
import litho.imaging.layout as layout


class LayoutTests(unittest.TestCase):
    def test_standard(self):
        for n in (128,256,512,1024,2048):
            h = layout.raster(dict(n=n,pattern="H"))
            self.assertEqual(h.shape,(n,n))
            self.assertEqual(h.dtype,np.float64)
            self.assertEqual(h.sum(),6600*(n/256)**2)
            np.testing.assert_array_equal(h.T,layout.raster(dict(n=n,pattern="V")))
            hv = layout.raster(dict(n=n))
            np.testing.assert_array_equal(hv[:,:n//2],h[:,n//4:3*n//4])
            np.testing.assert_array_equal(hv[:,n//2:],h.T[:,n//4:3*n//4])

    def test_even(self):
        c = dict(pattern="V",count=2,gap=4,cd=4,length=8)
        np.testing.assert_array_equal(np.flatnonzero(layout.raster(c)[128])-128,
                                      [-6,-5,-4,-3,2,3,4,5])
        dots = layout.raster(dict(c,pattern="dot"))
        self.assertEqual(dots.sum(),48)
        self.assertTrue(dots[132,132])
        self.assertFalse(dots[128,128])

    def test_boundary(self):
        c = dict(size=200,cd=20,count=3,length=90,gap=16)
        self.assertEqual(len(layout.standard(c)),6)
        for values in [dict(length=90.01),dict(gap=16.01),dict(gap=-1),
                       dict(cd=0),dict(n=2.5),dict(count=0),dict(cd=np.nan),
                       dict(size=np.inf),dict(pattern="bad"),dict(count=1.1)]:
            with self.subTest(values=values),self.assertRaises(ValueError):
                layout.raster(c|values)

    def test_geometry(self):
        def mask(*rows):
            return layout.raster(dict(pattern="custom",layout=list(rows),n=8,size=8))
        a = mask([-2,2,2,2])
        self.assertEqual(a[5:7,1:3].sum(),4)
        self.assertEqual(mask([-2,2,2,2],[-2,2,2,2]).sum(),4)
        self.assertEqual(mask([0,0,.1,.1]).sum(),0)
        self.assertEqual(mask([4,4,2,2]).sum(),1)
        self.assertEqual(mask([0,0,4,4,"triangle"])[2].sum(),4)
        self.assertEqual(mask([0,0,4,4,"triangle"])[5].sum(),0)
        np.testing.assert_array_equal(a,mask({"points":[[-3,1],[-1,1],[-1,3],[-3,3]]}))
        self.assertEqual(mask({"points":[[0,0],[3,0],[3,1],[1,1],[1,3],[0,3]]}).sum(),5)

    def test_ink(self):
        a = np.eye(7,dtype=bool)
        c = dict(pattern="custom",layout=dict(ink=layout.pack_ink(a,7)),size=7,n=7)
        np.testing.assert_array_equal(layout.raster(json.loads(json.dumps(c))),a)
        np.testing.assert_array_equal(layout.raster(dict(c,n=14)),a.repeat(2,0).repeat(2,1))
        self.assertEqual(layout.raster(dict(c,n=15,size=15)).sum(),7)
        c["layout"]["ink"]["data"]="!!!"
        with self.assertRaises(ValueError):
            layout.raster(c)


if __name__=="__main__":
    unittest.main()
