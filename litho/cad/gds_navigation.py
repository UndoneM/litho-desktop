"""Read-only navigation of a WindowIndex. All coordinates are mask nm."""
from functools import lru_cache
from itertools import islice

import numpy as np

import litho.cad.gds_patch as gds_patch
from litho.cad.gds_lod import _project
from litho.cad.gds_window import (_Transform, _box, _explicit, _finite, _grid, _ref_box,
                        _specs, _union)


# Limit distinct transformed instances even in a DAG with many orientations.
_BOUND_WORK = 20000
_SEARCH_WORK = 4096


def _repeat_bounds(t, rep, box):
    """Add the support of the repetition in parent axes, without expanding it."""
    if not rep.size:
        return box
    x, y, u, v = box
    if rep.columns is None:
        dx, dy = _explicit(rep)
        z = t.factor * (dx + (-1j if t.flip else 1j)*dy)
        return (x + z.real.min(initial=0), y + z.imag.min(initial=0),
                u + z.real.max(initial=0), v + z.imag.max(initial=0))
    m, n, a, b, c, d = _grid(rep)
    for z in (t.point(complex(a, b)*(m-1)), t.point(complex(c, d)*(n-1))):
        x, u = x + min(0, z.real), u + max(0, z.real)
        y, v = y + min(0, z.imag), v + max(0, z.imag)
    return x, y, u, v


def navigation_bounds(index, specs):
    """Return a flat selected-layer source extent or None, independent of edits."""
    selected = _specs(specs)
    root = index._root
    if selected.isdisjoint(root.specs):
        return None
    remaining = _BOUND_WORK
    fallback = {}

    # Cache in world orientation with translation removed. Projecting a new
    # axis-aligned box at each level would compound rounding of rotated extents.
    @lru_cache(None)
    def visit(node, scale, flip, angle):
        nonlocal remaining
        t = _Transform(scale, flip, angle)
        if remaining < len(node.tables) + len(node.children):
            return _project(t, node.selected(selected, fallback))
        remaining -= len(node.tables) + len(node.children)
        boxes = []
        for spec, table in node.tables:
            if spec not in selected:
                continue
            if not angle or len(table.items) > remaining:
                boxes.append(_project(t, table.bounds))
                continue
            remaining -= len(table.items)
            boxes.append(_union(_repeat_bounds(t, p.repetition, _box(t.polygon(p)))
                                for p in table.items))
        for child, refs in node.children:
            if selected.isdisjoint(child.specs):
                continue
            if len(refs.items) > remaining:
                local = child.selected(selected, fallback)
                if local == child.bounds:
                    boxes.append(_project(t, refs.bounds))
                else:
                    boxes.append(_union(_repeat_bounds(t, ref.repetition,
                                                       _project(t, _ref_box(ref, local)))
                                        for ref in refs.items))
                continue
            remaining -= len(refs.items)
            for ref in refs.items:
                r = t.child(ref)
                x, y, u, v = visit(child, r.scale, r.flip, r.angle)
                dx, dy = r.origin.real, r.origin.imag
                boxes.append(_repeat_bounds(t, ref.repetition, (x+dx, y+dy, u+dx, v+dy)))
        return _union(boxes)

    result = visit(root, 1., False, 0.)
    _finite(*result)
    return tuple(map(float, result))


def _interior(poly):
    """Intersect open horizontal bands with the polygon using even-odd fill.

    Avoid vertex heights and pair crossings including the doubled bridges that
    GDS uses for holes. Prefer a wide chord away from the ends of its band.
    """
    x, y = poly.points.T
    levels = np.unique(y)
    gaps = np.diff(levels)
    if not len(gaps):
        return None
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    best = 0.
    point = None
    for k in np.argsort(gaps)[-12:]:
        h = levels[k] + gaps[k]/2
        if not levels[k] < h < levels[k+1]:
            continue
        cross = (y < h) != (y2 < h)
        f = (h-y[cross]) / (y2[cross]-y[cross])
        edges = np.sort(x[cross] + f*(x2[cross]-x[cross]))
        for a, b in edges.reshape(-1, 2):
            score = min(b-a, gaps[k])
            if score > best:
                mid = a + (b-a)/2
                if a < mid < b and poly.contain(float(mid), float(h)):
                    best, point = score, (float(mid), float(h))
    return point


def _items(table, t, cuts, specs):
    """Sample across the table, excluding boxes fully replaced on every layer."""
    count = len(table.items)
    if count <= 64:
        yield from table.items
        return
    ids = None
    if cuts:
        x, y, u, v = _project(t, table.boxes.T)
        # Omitting a cut here only costs a probe. iter_polys still applies it.
        hidden = np.ones(count, dtype=bool)
        for layer in specs:
            covered = np.zeros(count, dtype=bool)
            for spec, (a, b, c, d) in cuts[-32:]:
                if spec == layer:
                    covered |= (x >= a) & (y >= b) & (u <= c) & (v <= d)
            hidden &= covered
            if not hidden.any():
                break
        if hidden.any():
            ids = np.flatnonzero(~hidden)
            count = len(ids)
            if count <= 64:
                for k in ids:
                    yield table.items[k]
                return
    x, y, u, v = (table.boxes if ids is None else table.boxes[ids]).T
    small = int(np.argmin(np.maximum(u-x, v-y)))
    yield table.items[small if ids is None else ids[small]]
    for k in np.linspace(0, count-1, 63, dtype=int):
        if k != small:
            yield table.items[k if ids is None else ids[k]]


def _offsets(item, t, cuts, specs, child=None):
    """Skip entire edited blocks and sample one copy per untouched block."""
    rep = item.repetition
    if not rep.size or not cuts:
        yield 0j
        return
    if rep.columns is None:
        yield 0j
        x, y = _explicit(rep)
        for k in np.linspace(0, len(x)-1, min(32, len(x)), dtype=int):
            yield complex(x[k], y[k])
        return
    if child is None:
        base = _box(t.polygon(item))
    else:
        base = _project(t.child(item), child.bounds)
    m, n, a, b, c, d = _grid(rep)
    step = _Transform(t.scale, t.flip, t.angle)
    col, row = step.point(complex(a, b)), step.point(complex(c, d))
    stack = [(0, m-1, 0, n-1)]
    for _ in range(512):
        if not stack:
            return
        i, k, j, l = stack.pop()
        z = i*col + j*row
        s, r = (k-i)*col, (l-j)*row
        box = (base[0]+z.real+min(0, s.real)+min(0, r.real),
               base[1]+z.imag+min(0, s.imag)+min(0, r.imag),
               base[2]+z.real+max(0, s.real)+max(0, r.real),
               base[3]+z.imag+max(0, s.imag)+max(0, r.imag))
        hits = [(spec, cut) for spec, cut in cuts if gds_patch._hits(cut, box)]
        if not hits or (not s and not r):
            yield complex(i*a+j*c, i*b+j*d)
            continue
        if specs <= {spec for spec, cut in hits if gds_patch._covers(cut, box)}:
            continue
        # Split along a cut boundary first (e.g. a narrow surviving column).
        split_x = any(box[0] < x < box[2] for _, cut in hits for x in cut[::2])
        split_y = any(box[1] < y < box[3] for _, cut in hits for y in cut[1::2])
        def weight(v):
            return abs(v.real)*split_x + abs(v.imag)*split_y
        if not r or (s and weight(s) >= weight(r)):
            mid = (i+k)//2
            stack.extend([(mid+1, k, j, l), (i, mid, j, l)])
        else:
            mid = (j+l)//2
            stack.extend([(i, k, mid+1, l), (i, k, j, mid)])


class _Samples:
    """Supply bounded source candidates to the ordinary patch compositor."""

    def __init__(self, root, edits):
        self.root = root
        self.cuts = [(tuple(p["spec"]), p["box"]) for p in edits]
        self.remaining = _SEARCH_WORK

    def polygons(self, specs, center, width):
        # iter_polys requests the union of all source and patch bounds.
        yield from self._walk(self.root, specs, _Transform())

    def _walk(self, node, specs, t):
        for spec, table in node.tables:
            if spec not in specs:
                continue
            cuts = [cut for cut in self.cuts if cut[0] == spec]
            for p in _items(table, t, cuts, {spec}):
                for offset in _offsets(p, t, cuts, {spec}):
                    if self.remaining <= 0:
                        return
                    self.remaining -= 1
                    yield t.polygon(p, offset)
        for child, refs in node.children:
            if specs.isdisjoint(child.specs):
                continue
            layers = specs & child.specs
            cuts = [cut for cut in self.cuts if cut[0] in layers]
            for ref in _items(refs, t, cuts, layers):
                for offset in _offsets(ref, t, cuts, layers, child):
                    if self.remaining <= 0:
                        return
                    self.remaining -= 1
                    yield from self._walk(child, specs, t.child(ref, offset))


def locate_feature(index, specs, patches):
    """Return an interior point, primitive bounds and layer of a visible sample.

    Search is bounded. A miss does not certify that an edited array is empty.
    """
    selected = _specs(specs)
    edits = [p for p in patches if tuple(p["spec"]) in selected]
    root = index._root
    boxes = [p["box"] for p in edits]
    if not selected.isdisjoint(root.specs):
        boxes.append(root.bounds)
    region = _union(boxes)
    if region and region[0] < region[2] and region[1] < region[3]:
        samples = _Samples(root, edits)
        polys = gds_patch.iter_polys(samples, selected, region, edits)
        best = float("inf")
        found = None
        for poly in islice(polys, _SEARCH_WORK):
            box = _box(poly)
            x, y, u, v = box
            span = max(u-x, v-y)
            if span >= best or u <= x or v <= y:
                continue
            point = _interior(poly)
            if point is not None:
                best = span
                found = point, box, (poly.layer, poly.datatype)
        if found:
            return found
    raise ValueError("所选层未找到可定位的图形")
