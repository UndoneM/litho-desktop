"""Pixel-scale occupancy of a WindowIndex. No polygon expansion or clipping."""
from math import ceil, floor, isfinite
from operator import index as integer

import numpy as np

from gds_window import _Transform, _box, _explicit, _grid, _hits, _overlap, _specs


# Fixed-point edge weights avoid floating-point residue in empty regions.
_UNIT = 16
_FULL = _UNIT**2
_RAMP = np.minimum(255, 64*np.log2(1 + np.arange(15*_FULL+1)/_FULL)).astype(np.uint8)
_RAMP[1:] = np.maximum(_RAMP[1:], 12)


def _visible(table, window):
    """Read contiguous chunks for full views, spatial blocks for small crops."""
    if not _overlap(table.bounds, window):
        return
    if table.order is not None:
        blocks = _hits(table.blocks, window)
        if len(blocks) < len(table.blocks) / 2:
            for start in range(0, len(blocks), 256):
                ids = blocks[start:start+256, None]*table._block + np.arange(table._block)
                ids = table.order[ids[ids < len(table.boxes)]]
                yield ids[_hits(table.boxes[ids], window)]
            return
    for start in range(0, len(table.boxes), 65536):
        yield start + _hits(table.boxes[start:start+65536], window)


def _project(t, bounds):
    """World AABB of one local box or four parallel vectors of bounds."""
    x, y, u, v = bounds
    a, b = t.factor.real, t.factor.imag
    c, d = (b, -a) if t.flip else (-b, a)
    if b == 0 and a > 0 and not t.flip:
        return (t.origin.real + a*x, t.origin.imag + a*y,
                t.origin.real + a*u, t.origin.imag + a*v)
    return (t.origin.real + a*(x if a >= 0 else u) + c*(y if c >= 0 else v),
            t.origin.imag + b*(x if b >= 0 else u) + d*(y if d >= 0 else v),
            t.origin.real + a*(u if a >= 0 else x) + c*(v if c >= 0 else y),
            t.origin.imag + b*(u if b >= 0 else x) + d*(v if d >= 0 else y))


def _span(lo, hi, step, count):
    if step == 0:
        return 0, count
    p, q = lo/step, hi/step
    return max(0, ceil(min(p, q)-1e-7)), min(count, floor(max(p, q)+1e-7)+1)


def _ranges(m, n, a, b, c, d, window):
    """Clip the index domain using both world axes and the inverse lattice."""
    x, y, u, v = window
    det = a*d - b*c
    for count, other, dx, dy, ex, ey in ((m, n, a, b, c, d), (n, m, c, d, a, b)):
        if dx == dy == 0:
            yield range(1)
            continue
        lo, hi = 0, count
        for left, right, step, cross in ((x, u, dx, ex), (y, v, dy, ey)):
            delta = (other-1)*cross
            p, q = _span(left-max(delta, 0), right-min(delta, 0), step, count)
            lo, hi = max(lo, p), min(hi, q)
        if abs(det) > 1e-12*(abs(a*d) + abs(b*c)):
            corners = [xx*ey-yy*ex for xx in (x, u) for yy in (y, v)]
            p, q = _span(min(corners), max(corners), dx*ey-dy*ex, count)
            lo, hi = max(lo, p), min(hi, q)
        yield range(lo, hi)


class _Overview:
    def __init__(self, specs, box, w, h):
        self.specs, self.box, self.w, self.h = specs, box, w, h
        x, y, u, v = box
        self.sx, self.sy = w/(u-x), h/(v-y)
        self.center = complex(x/2+u/2, y/2+v/2)
        self.half = max(u-x, v-y)/2
        self.selected = {}
        self.diff = np.zeros((h+1, w+1), dtype=np.int64)

    def pixels(self, bounds):
        x, y, u, v = bounds
        return ((x-self.box[0])*self.sx, (y-self.box[1])*self.sy,
                (u-self.box[0])*self.sx, (v-self.box[1])*self.sy)

    def paint(self, x, y, u, v, weighted=False):
        # Difference image: four increments regardless of rectangle area.
        mask = (x < self.w) & (y < self.h) & (u > 0) & (v > 0)
        if np.ndim(mask) == 0:
            if not mask:
                return
            i, j = max(0, floor(x)), max(0, floor(y))
            k, l = min(self.w, ceil(u)), min(self.h, ceil(v))
            self.diff[j, i] += _FULL
            self.diff[j, k] -= _FULL
            self.diff[l, i] -= _FULL
            self.diff[l, k] += _FULL
            return
        x, y = np.maximum(0, x[mask]), np.maximum(0, y[mask])
        u, v = np.minimum(self.w, u[mask]), np.minimum(self.h, v[mask])
        i, j = x.astype(np.intp), y.astype(np.intp)
        k, l = np.ceil(u).astype(np.intp), np.ceil(v).astype(np.intp)
        if weighted:
            # Split each edge between adjacent pixels so narrow streets
            # between blocks modulate intensity even below pixel resolution.
            def edges(start, end, low, high):
                a = ((start-low)*_UNIT).astype(np.int64)
                b = ((high-end)*_UNIT).astype(np.int64)
                return ((low, _UNIT-a), (low+1, a), (high-1, -b), (high, b-_UNIT))

            horizontal = edges(x, u, i, k)
            vertical = edges(y, v, j, l)
            for col, wx in horizontal:
                for row, wy in vertical:
                    np.add.at(self.diff, (row, col), wx*wy)
        else:
            np.add.at(self.diff, (j, i), _FULL)
            np.add.at(self.diff, (j, k), -_FULL)
            np.add.at(self.diff, (l, i), -_FULL)
            np.add.at(self.diff, (l, k), _FULL)

    def merge(self, rect, vectors):
        """Scan the swept rectangle by pixel row, retaining diagonal edges."""
        x, y, u, v = rect
        # The Minkowski sum of the box and two steps is bounded by
        # supporting lines parallel to each edge. Intersect those strips
        # with each pixel row, without walking the lattice.
        for dx, dy in vectors:
            x, u = x + min(0, dx), u + max(0, dx)
            y, v = y + min(0, dy), v + max(0, dy)
        rows = np.arange(max(0, floor(y)), min(self.h, ceil(v)))
        if not len(rows):
            return
        left = np.full(len(rows), x, dtype=float)
        right = np.full(len(rows), u, dtype=float)
        cx, cy = (x+u)/2, (y+v)/2
        for dx, dy in vectors:
            if not dx or not dy:
                continue
            slope = dx/dy
            radius = (rect[2]-rect[0] + abs(slope)*(rect[3]-rect[1]+1)
                      + sum(abs(a-slope*b) for a, b in vectors))/2
            mid = cx + slope*(rows+0.5-cy)
            np.maximum(left, mid-radius, out=left)
            np.minimum(right, mid+radius, out=right)
        self.paint(left, rows, right, rows+1)

    def template(self, node, t, budget):
        """Project a small selected cell once, independent of array size.

        Charge each stored item, including intermediate references. Abandon
        the entire template on overflow so no geometry is silently dropped.
        """
        parts = []
        remaining = min(budget, 32)

        def collect(node, t):
            nonlocal remaining
            for spec, table in node.tables:
                if spec not in self.specs:
                    continue
                remaining -= len(table.items)
                if remaining < 0:
                    return False
                parts.extend(self.pixels(_project(t, box)) for box in table.boxes)
            for child, refs in node.children:
                if self.specs.isdisjoint(child.specs):
                    continue
                remaining -= len(refs.items)
                if remaining < 0:
                    return False
                for ref in refs.items:
                    # A second lattice needs its own clipping and step vectors.
                    if ref.repetition.size or not collect(child, t.child(ref)):
                        return False
            return True

        if collect(node, t) and parts:
            return parts

    def repeat(self, rep, t, rect, visit, budget):
        x, y, u, v = rect

        def step(z):
            z = t.factor * (z.conjugate() if t.flip else z)
            return z.real*self.sx, z.imag*self.sy

        def batch(offsets):
            dx, dy = step(offsets)
            hit = (x+dx < self.w) & (y+dy < self.h) & (u+dx > 0) & (v+dy > 0)
            visible = int(hit.sum())
            if visit and 0 < visible <= budget:
                for offset in offsets[hit]:
                    visit(offset, budget//visible)
            else:
                self.paint(x+dx, y+dy, u+dx, v+dy, weighted=u-x >= 1 and v-y >= 1)

        if rep.columns is None:
            dx, dy = _explicit(rep)
            if len(dx) >= 65536:
                visit = None
            batch(np.array([0j]))
            for start in range(0, len(dx), 65536):
                sl = slice(start, start+65536)
                batch(dx[sl] + 1j*dy[sl])
            return

        m, n, a, b, c, d = _grid(rep)
        z, w = complex(a, b), complex(c, d)
        ax, ay = step(z)
        bx, by = step(w)
        cols, rows = _ranges(m, n, ax, ay, bx, by, (-u, -v, self.w-x, self.h-y))
        if not cols or not rows:
            return
        count = len(cols)*len(rows)
        dense_i = len(cols) == 1 or max(abs(ax), abs(ay)) <= 1
        dense_j = len(rows) == 1 or max(abs(bx), abs(by)) <= 1
        limit = max(65536, 4*self.w*self.h)
        if count > 4096 and ((dense_i and len(cols) > 1) or
                             (dense_j and len(rows) > 1)):
            # Keep widely spaced stripes separate even for billions of
            # copies along the other axis.
            if not dense_i:
                cols, rows, z, w = rows, cols, w, z
                dense_j = False
            if dense_j or len(rows) > max(4096, 2*(self.w+self.h)):
                lines = [rows.start]
                span = len(rows)-1
            else:
                lines = rows
                span = 0
            vectors = [step((len(cols)-1)*z), step(span*w)]
            for j in lines:
                dx, dy = step(cols.start*z + j*w)
                self.merge((x+dx, y+dy, u+dx, v+dy), vectors)
            return
        if count > limit:
            # Nearly parallel steps can map a huge index rectangle onto
            # a thin band. Bound work by screen height in that case.
            dx, dy = step(cols.start*z + rows.start*w)
            self.merge((x+dx, y+dy, u+dx, v+dy),
                       [step((len(cols)-1)*z), step((len(rows)-1)*w)])
            return
        # Do not give just the last, shorter batch a deeper level of detail.
        if count > 65536:
            visit = None
        for start in range(0, count, 65536):
            j, i = np.divmod(np.arange(start, min(start+65536, count)), len(cols))
            batch((i+cols.start)*z + (j+rows.start)*w)

    def node(self, node, t, budget):
        window = self.box
        if t.origin or t.factor != 1 or t.flip:
            window = t.window(self.center, self.half)
        for spec, table in node.tables:
            if spec in self.specs:
                self.table(table, t, window, None, None, budget)
        for child, refs in node.children:
            if not self.specs.isdisjoint(child.specs) and _overlap(refs.bounds, window):
                selected = child.selected(self.specs, self.selected)
                self.table(refs, t, window, child, selected, budget)

    def table(self, table, t, window, child, selected, budget):
        for ids in _visible(table, window):
            if not len(ids):
                continue
            x, y, u, v = self.pixels(_project(t, table.boxes[ids].T))
            # Use the table directly unless selection changes the instance bounds.
            detail = (u-x > 2) | (v-y > 2)
            if child is not None and selected != child.bounds:
                detail[:] = True
            if not detail.any():
                self.paint(x, y, u, v)
                continue
            self.paint(x[~detail], y[~detail], u[~detail], v[~detail])
            large = np.flatnonzero(detail)
            share = budget//max(1, len(large))
            if child is None and len(large):
                repeated = np.fromiter((table.items[ids[k]].repetition.size != 0
                                        for k in large), bool, len(large))
                plain = large[~repeated]
                self.paint(x[plain], y[plain], u[plain], v[plain])
                large = large[repeated]
            for k in large:
                item = table.items[ids[k]]
                rep = item.repetition
                if child is None:
                    p = item.copy()
                    p.repetition = None
                    base = _project(t, _box(p))
                    visit = None
                else:
                    base = _project(t.child(item), selected)

                    def visit(offset, remaining, item=item):
                        self.node(child, t.child(item, offset), remaining)
                rect = self.pixels(base)
                if max(rect[2]-rect[0], rect[3]-rect[1]) <= 2 or not share:
                    visit = None
                if rep.size:
                    # Merging a sparse cell's enclosing box fills every gap
                    # between its features. Sweep the component boxes instead.
                    # Keep the normal per-copy traversal for small arrays.
                    if visit and rep.size > share:
                        # Explicit offsets require a linear scan per part.
                        # Bound extra scans even for very long offset lists.
                        work = share
                        if rep.columns is None:
                            work = min(work, max(2, 262144 // rep.size))
                        parts = self.template(child, t.child(item), work)
                        if parts:
                            for part in parts:
                                self.repeat(rep, t, part, None, 0)
                            continue
                    self.repeat(rep, t, rect, visit, share)
                elif visit:
                    visit(0j, share)
                else:
                    self.paint(*rect)


def overview(index, specs, box, width, height):
    """Approximate selected occupancy in a flat nm box, with +Y at row zero.

    Intensities count overlapping projected boxes on a compressed scale.
    Merged repetition regions count as one. Use WindowIndex.polygons for detail.
    """
    try:
        w, h = integer(width), integer(height)
        x, y, u, v = map(float, box)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("整版视窗的尺寸或坐标无效") from exc
    if w <= 0 or h <= 0 or not (0 < u-x and 0 < v-y and
                               isfinite(u-x) and isfinite(v-y)):
        raise ValueError("视窗宽高必须为正，边界坐标必须有限且有序")
    view = _Overview(_specs(specs), (x, y, u, v), w, h)
    view.node(index._root, _Transform(), 4096)
    counts = view.diff
    counts.cumsum(axis=1, out=counts)
    counts.cumsum(axis=0, out=counts)
    counts = counts[-2::-1, :-1]
    peak = int(counts.max())
    if not peak:
        return np.zeros((h, w), dtype=np.uint8)
    # Saturating at 15 overlapping boxes erased all variation on full
    # masks. Stretch dense views before quantizing, keeping zero as empty.
    if peak >= len(_RAMP)-1 or counts.min() > 0:
        low = int(np.min(counts, where=counts > 0, initial=peak))
        if low == peak:
            return np.where(counts > 0, np.uint8(96), np.uint8(0))
        result = np.zeros((h, w), dtype=np.uint8)
        scale = 231 / np.log1p((peak-low)/(_FULL+low))
        for start in range(0, h, 128):
            block = counts[start:start+128]
            hit = block > 0
            values = np.log1p((block[hit]-low)/(_FULL+low))
            result[start:start+128][hit] = np.rint(24 + scale*values)
        return result
    return _RAMP[counts]
