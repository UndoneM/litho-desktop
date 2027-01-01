import unittest
import numpy as np
import litho.imaging.layout as layout
import litho.core.config as config
import litho.cad.reticle as reticle

class ReticleTests(unittest.TestCase):
    def setUp(self):
        self.c=config.defaults()
        self.b=dict(reticle.tile(self.c),x=41.3,y=-55.7)
    def read(self,x,y):
        return layout.unpack_ink(reticle.extract(self.c,[self.b],x,y),layout.grid(self.c)[0])
    def test_position(self):
        a=layout.raster(self.c)>.5
        np.testing.assert_array_equal(self.read(41.3,-55.7),a)
        np.testing.assert_array_equal(self.read(41.3+4e-6,-55.7-4e-6)[1:,:-1],a[:-1,1:])
        with self.assertRaises(ValueError):self.read(0,0)
    def test_overlap(self):
        a=reticle.extract(self.c,[self.b,self.b],41.3,-55.7)
        self.assertEqual(a,self.b['ink'])


if __name__ == "__main__":
    unittest.main()
