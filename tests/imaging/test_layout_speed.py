"""Pixel regression: python -B -m unittest tests.imaging.test_layout_speed
Timing (optional): python -B -m tests.imaging.test_layout_speed --bench
"""
import sys
import unittest
from time import perf_counter

import numpy as np

import litho.imaging.layout as layout


def legacy_paint(out, axis, row):
    """V1.81 general polygon scan converter, independent of the new paths."""
    pts = np.asarray(row["points"])
    x,y = pts.T
    u,v = np.roll(pts,-1,axis=0).T
    lo,hi = axis.searchsorted([y.min(),y.max()])
    for i in range(lo,hi):
        a = axis[i]
        k = (y>a)!=(v>a)
        cross = x[k]+(a-y[k])/(v[k]-y[k])*(u[k]-x[k])
        for l,r in axis.searchsorted(np.sort(cross)).reshape(-1,2):
            out[i,l:r] = 1


def slivers(count):
    for i in range(count):
        x = 3*i-750
        yield {"points": [[float(x+dx),y] for dx,y in
                          ((0,-900.),(1,-900.),(101,900.),(100,900.))]}


class PolygonTests(unittest.TestCase):
    def compare(self, axis, points):
        n = len(axis)
        row = {"points": points}
        expected = np.zeros((n,n), bool)
        legacy_paint(expected, axis, row)
        actual = np.zeros_like(expected)
        layout.paint(actual, axis, row)
        np.testing.assert_array_equal(actual, expected)

    def test_boundaries(self):
        axis = np.arange(-8.,9.)
        for x in (3., np.nextafter(3.,-np.inf), np.nextafter(3.,np.inf)):
            for points in (
                [(-8.,-8.),(x,3.),(7.,-8.)],
                [(-20.,-20.),(x,3.),(-4.,3.),(16.,-12.),(0.,17.)],
                [(-7.,-7.),(x,3.),(-7.,3.),(x,-7.)],
                [(x,-8.),(x,8.),(x,8.),(x,-8.),(x,0.)],
                [(-9.,0.),(x,0.),(10.,0.)],
                [(-9.,-4.),(x,7.),(-9.,-4.),(9.,-4.),(x,7.),(9.,-4.)],
            ):
                self.compare(axis, points)
                self.compare(axis, points[::-1])

    def test_random_polygons(self):
        rng = np.random.default_rng(182)
        for n,size in ((1,1.),(16,16.),(37,13.7),(64,2000.)):
            axis,_ = layout.grid(dict(n=n,size=size))
            for case in range(150):
                count = int(rng.integers(3,45))
                pts = rng.uniform(-size,size,(count,2))
                if case % 3 == 0:
                    pts = rng.choice(axis, pts.shape)
                elif case % 3 == 1:
                    pts = pts[np.argsort(np.arctan2(pts[:,1],pts[:,0]))]
                if case % 5 == 0:
                    pts[-1] = pts[0]
                with self.subTest(n=n, case=case):
                    self.compare(axis, pts.tolist())

    def test_block_boundaries_and_repeated_crossings(self):
        axis,_ = layout.grid(dict(n=129,size=129))
        rng = np.random.default_rng(81)
        pts = rng.integers(-90,91,(4096,2))
        self.compare(axis, pts.tolist())
        self.compare(axis, np.tile(pts[:1024],(4,1)).tolist())

    def test_union_and_strided_destination(self):
        axis,_ = layout.grid(dict(n=512,size=2000))
        a = np.eye(512,dtype=np.float64)
        b = a.copy()
        for row in list(slivers(20)) + [
            {"points": [(-900.,-900.),(0.,600.),(300.,-600.),(800.,300.),(900.,-900.)]}
        ]:
            legacy_paint(a.T,axis,row)
            layout.paint(b.T,axis,row)
            np.testing.assert_array_equal(b,a)


def benchmark():
    axis,_ = layout.grid(dict(n=512,size=2000))
    rows = list(slivers(500))
    def measure(paint):
        out = np.zeros((512,512), bool)
        start = perf_counter()
        for row in rows:
            paint(out,axis,row)
        return out, perf_counter()-start

    expected,old = measure(legacy_paint)
    actual,new = measure(layout.paint)
    np.testing.assert_array_equal(actual, expected)
    print(f"500 slivers, 512x512: {old:.4f}s -> {new:.4f}s ({old/new:.1f}x)")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        benchmark()
    else:
        unittest.main()
