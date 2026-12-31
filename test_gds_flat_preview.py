"""Run with unittest, or python -B test_gds_flat_preview.py --bench 150 [--baseline].

Uses the existing tmp/gdsbench17 fixtures read-only. Each invocation times
one fresh worker document. Baseline modules are read from git into tmp.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import gdstk
import numpy as np


def benchmark(size):
    import json
    from time import perf_counter
    import gds_preview_ui as ui
    import reticle_worker as worker
    from bench_gds import CASES, peak_mib, verify
    from gds_ui import import_config

    path = Path(f"tmp/gdsbench17/flat{size}.gds").resolve()
    ms, hashes = {}, {}

    def timed(key, fn, *args, **kwargs):
        start = perf_counter()
        result = fn(*args, **kwargs)
        ms[key] = round((perf_counter() - start)*1000, 3)
        return result

    if ui.executable().is_file():
        data = timed("native", subprocess.check_output, [ui.executable(), path],
                     stderr=subprocess.PIPE)
        hashes["native"] = hashlib.sha256(data).hexdigest()
    doc = timed("read", worker.Document, path)
    names, _, specs, *_ = timed("catalogue", doc.catalogue)
    bounds, layers = timed("inspect", doc.dispatch, "inspect", (names[0],),
                           progress=lambda f: None)
    assert names == ["FLAT"] and layers == specs
    colors = dict(zip(specs, worker.COLORS))
    x, y, u, v = bounds
    cx, cy = (x+u)/2, (y+v)/2
    for scale, shift, mode in [(1, 0, 0), (1, .06, 0), (1.6, .01, 0), (3, 0, 0),
                               (8, 0, 0), (42, 0, 0), (42, .06, 0), (100, 0, 0),
                               (8, 0, 2), (42, 0, 2)]:
        a = max((u-x)/3, (v-y)/2)*1.05/scale
        box = (cx-a*1.5+shift*a, cy-a, cx+a*1.5+shift*a, cy+a)
        key = f"{scale}x_{shift}_mode{mode}"
        raw, caption, ink = timed(key, doc.dispatch, "frame", (colors, box, 1200, 800, mode),
                                  check=lambda: None, progress=lambda f: None)
        hashes[key] = [hashlib.sha256(raw).hexdigest(), caption, ink]
    peak = round(peak_mib(), 1)
    for spec, table in doc.index._root.tables:
        h = hashlib.sha256()
        for array in (table.boxes, table.order, table.blocks.T):
            h.update(array)
        hashes[str(spec)] = h.hexdigest()
    for case in CASES:
        center, selected, mag, *_ = case
        cfg = import_config({}, doc.cells[names[0]], selected, center=center,
                            size=400/mag, mag=mag, index=doc.index)
        verify(cfg, case)
        hashes[str(center)] = hashlib.sha256(repr(cfg["layout"]["shapes"]).encode()).hexdigest()
    print(json.dumps(dict(ms=ms, peak=peak, hashes=hashes, bounds=bounds)))


if __name__ == "__main__" and sys.argv[1:2] == ["--bench"]:
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        if "--baseline" in sys.argv:
            for module in ("reticle_worker.py", "gds_lod.py", "gds_window.py"):
                data = subprocess.check_output(["git", "show", "54fc04a:"+module])
                (Path(folder)/module).write_bytes(data)
            sys.path.insert(0, folder)
        benchmark(int(sys.argv[2]))
    sys.exit()


class FlatPreviewTests(unittest.TestCase):
    def test_grid_and_late_exception(self):
        import gds_lod as lod
        from gds_window import WindowIndex

        cell = gdstk.Cell("GRID")
        for y in range(256):
            cell.add(*(gdstk.rectangle((x-120, y-90), (x-119.5+x%3, y-89.75+y%2))
                       for x in range(256)))
        for complete in (True, False):
            if not complete:
                cell.polygons[-1].translate(.000000001, 0)
            plain = WindowIndex(cell, _from_gds=True)
            reference = WindowIndex(cell)
            table = plain._root.tables[0][1]
            for box in [(-125, -91, 150, 170), (-10.25, -30.4, 55, 130),
                        (-7, -3, -1e-17, 4), (0, 0, 7, 4), (135.5, 165, 138, 168)]:
                a, b = [lod._Overview({(0, 0)}, box, 61, 147) for _ in range(2)]
                for view, index in [(a, plain), (b, reference)]:
                    view.node(index._root, lod._Transform(), 4096)
                np.testing.assert_array_equal(a.diff, b.diff)
            self.assertEqual(bool(table.grid), complete)
        self.assertFalse(lod._cartesian(table.boxes[:-1], None))

    def test_preview_borrows_only_unchanged_flat_sources(self):
        import gds_patch
        import reticle_worker as worker
        from gds_window import WindowIndex

        cell = gdstk.Cell("FLAT").add(
            gdstk.rectangle((-4, -3), (0, 0)),
            gdstk.Polygon([(1, 1), (7, 4), (3, 12)]),
            gdstk.rectangle((-1, 4), (8, 5), layer=2),
            gdstk.rectangle((-1e7, 6), (1e7, 7)))
        colors = {(0, 0): "#ffeedd", (2, 0): "#669900"}
        box = (0, 0, 10, 10)
        before = [p.points.copy() for p in cell.polygons]
        fast = WindowIndex(cell, _from_gds=True)
        slow = WindowIndex(cell)
        for patches in ([], [dict(spec=(0, 0), box=(1, 1, 5, 5), polys=[])]):
            expected = list(gds_patch.iter_polys(slow, colors, box, patches))
            actual = list(worker._preview_polygons(fast, colors, box, patches))
            self.assertEqual([p.points.tolist() for p in actual],
                             [p.points.tolist() for p in expected])
            for mode in (0, 1, 2):
                self.assertEqual(worker.render(fast, colors, box, 132, 74, patches, mode=mode),
                                 worker.render(slow, colors, box, 132, 74, patches, mode=mode))
        for p, points in zip(cell.polygons, before):
            np.testing.assert_array_equal(p.points, points)
        copy = next(fast.polygons(colors, (5, 5), 10))
        copy.translate(7, 3)
        np.testing.assert_array_equal(cell.polygons[0].points, before[0])


if __name__ == "__main__":
    unittest.main()
