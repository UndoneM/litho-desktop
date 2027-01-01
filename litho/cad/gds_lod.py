"""Pixel-scale occupancy of a WindowIndex. No polygon expansion or clipping."""
from collections import OrderedDict
from functools import lru_cache
from math import ceil, floor, isfinite
from operator import index as integer
from threading import Lock
from weakref import WeakKeyDictionary

import numpy as np

from litho.cad.gds_window import _Transform, _box, _expanded, _explicit, _grid, _hits, _overlap, _specs


# Fixed-point edge weights avoid floating-point residue in empty regions.
_UNIT = 16
_FULL = _UNIT**2
_RAMP = np.minimum(255, 64*np.log2(1 + np.arange(15*_FULL+1)/_FULL)).astype(np.uint8)
_RAMP[1:] = np.maximum(_RAMP[1:], 12)

# Per read-only WindowIndex: at most 16 MiB of uint8 pixels and 16 keys.
# Weak keys let the images expire with the index. Never retain geometry.
_CACHE_BYTES = 16 * 1024**2
_CACHE_ENTRIES = 16
_views = WeakKeyDictionary()
_lock = Lock()


def _visible(table, window):
    """Read contiguous chunks for full views, spatial blocks for small crops."""
    if not _overlap(table.bounds, window):
        return
    x, y, u, v = table.bounds
    if window[0] <= x and window[1] <= y and u <= window[2] and v <= window[3]:
        for start in range(0, len(table.boxes), 65536):
            yield range(start, min(start+65536, len(table.boxes)))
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


def _edges(start, end, low, high):
    a = ((start-low)*_UNIT).astype(np.int64)
    b = ((high-end)*_UNIT).astype(np.int64)
    return ((low, _UNIT-a), (low+1, a), (high-1, -b), (high, b-_UNIT))


def _axis_edges(lo, hi, indices, pitch, factor, scale, size, weighted):
    """Sum the difference edges along one axis of a Cartesian array."""
    # Match the order of operations in repeat.step even at pixel boundaries.
    delta = np.arange(indices.start, indices.stop) * pitch * factor * scale
    start, end = lo + delta, hi + delta
    keep = (start < size) & (end > 0)
    start, end = np.maximum(0, start[keep]), np.minimum(size, end[keep])
    low, high = start.astype(np.intp), np.ceil(end).astype(np.intp)
    if weighted:
        diff = np.zeros(size+1, dtype=np.int64)
        for edge, weight in _edges(start, end, low, high):
            np.add.at(diff, edge, weight)
    else:
        diff = (np.bincount(low, minlength=size+1) -
                np.bincount(high, minlength=size+1)) * _UNIT
    ids = np.flatnonzero(diff)
    return ids, diff[ids]


def _clusters(boxes, limit):
    """Split the widest spread of feature centers first, in screen space."""
    groups = []

    def add(rows):
        centers = (rows[:, :2] + rows[:, 2:]) * .5
        lo, hi = centers.min(axis=0), centers.max(axis=0)
        axis = int(np.argmax(hi-lo))
        groups.append((hi[axis]-lo[axis], rows, centers[:, axis],
                       (lo[axis]+hi[axis])*.5))

    add(boxes)
    while len(groups) < limit:
        k = max(range(len(groups)), key=lambda i: groups[i][0])
        spread, rows, values, mid = groups[k]
        if spread <= .5:
            break
        left = values < mid
        if left.all() or not left.any():
            break
        groups.pop(k)
        add(rows[left])
        add(rows[~left])
    result = []
    for _, rows, _, _ in groups:
        x, y, u, v = rows.T
        result.append((x.min(), y.min(), u.max(), v.max()))
    return result


def _cartesian(boxes, check):
    """Factor only complete products of X and Y intervals, with exact equality."""
    # The first change of Y identifies a candidate row width. A missing
    # feature or a changed edge anywhere in the table invalidates the grid.
    first = boxes[:65536]
    changes = np.flatnonzero(first[:, 1] != first[0, 1])
    if not changes.size:
        return False
    n = int(changes[0])
    if n < 16 or len(boxes) % n or len(boxes)//n < 16:
        return False
    rows = boxes.reshape(-1, n, 4)
    batch = max(1, 65536//n)
    for start in range(0, len(rows), batch):
        if check:
            check()
        part = rows[start:start+batch]
        if not (np.all(part[:, :, ::2] == rows[0, :, ::2]) and
                np.all(part[:, :, 1::2] == part[:, :1, 1::2])):
            return False
    return rows[0, :, 0], rows[:, 0, 1], rows[0, :, 2], rows[:, 0, 3]


def _flat_edges(lo, hi, size):
    mask = (lo < size) & (hi > 0)
    left = np.maximum(0, lo[mask]).astype(np.intp)
    right = np.ceil(np.minimum(size, hi[mask])).astype(np.intp)
    counts = np.bincount(left, minlength=size+1) - np.bincount(right, minlength=size+1)
    ids = np.flatnonzero(counts)
    return ids, counts[ids].astype(np.int64)


class _Overview:
    check = None
    progress = None
    last = -1.

    def report(self, fraction):
        if self.progress is not None and fraction-self.last >= .01:
            self.last = fraction
            self.progress(fraction)

    def __init__(self, specs, box, w, h):
        self.specs, self.box, self.w, self.h = specs, box, w, h
        x, y, u, v = box
        self.sx, self.sy = w/(u-x), h/(v-y)
        self.center = complex(x/2+u/2, y/2+v/2)
        self.half = (u-x)/2, (v-y)/2
        # Shared across all overflow attempts, including failed collections.
        self.extra_boxes = 65536
        self.extra_refs = 1024
        self.extra_parts = 512
        self.extra_work = 1048576
        self.selected = {}
        # Per render, at most 128 pairs of 4097 int64 vectors (~8 MiB).
        self.axis_edges = lru_cache(maxsize=128)(_axis_edges)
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
            horizontal = _edges(x, u, i, k)
            vertical = _edges(y, v, j, l)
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

    def sparse(self, node, transform, rep, parent, budget, cost):
        """Only invoked when per-copy traversal would paint the whole cell."""
        # Reserve a proportional share for later siblings. Otherwise the
        # same array can be detailed at one edge and solid at the other.
        limit = min(128, max(4, budget // 8), self.extra_parts, self.extra_work // cost)
        if rep.columns is None:
            limit = min(limit, 262144 // rep.size)
        if limit < 2 or not self.extra_boxes:
            return False

        # Subtract the full displacement envelope before inverting the
        # transform. A distant base copy can still move into the viewport.
        linear = _Transform(parent.scale, parent.flip, parent.angle)
        a, b, c, d = _project(linear, _expanded((0., 0., 0., 0.), rep))
        center = self.center - complex((a+c)/2, (b+d)/2)
        half = self.half[0]+(c-a)/2, self.half[1]+(d-b)/2
        chunks = []

        def collect(node, t):
            window = t.window(center, *half)
            for spec, table in node.tables:
                if spec not in self.specs or not _overlap(table.bounds, window):
                    continue
                if len(table.items) > self.extra_boxes:
                    if table.order is None or len(table.blocks) > self.extra_boxes:
                        return False
                    boxes = table.blocks
                else:
                    boxes = table.boxes
                self.extra_boxes -= len(boxes)
                ids = _hits(boxes, window)
                if len(ids):
                    chunks.append(np.column_stack(self.pixels(_project(t, boxes[ids].T))))
            for child, refs in node.children:
                if self.specs.isdisjoint(child.specs) or not _overlap(refs.bounds, window):
                    continue
                if len(refs.items) > self.extra_refs:
                    return False
                self.extra_refs -= len(refs.items)
                for i in _hits(refs.boxes, window):
                    ref = refs.items[i]
                    if ref.repetition.size or not collect(child, t.child(ref)):
                        return False
            return True

        if not collect(node, transform):
            return False
        if not chunks:
            return True
        boxes = np.concatenate(chunks)
        parts = boxes if len(boxes) <= limit else _clusters(boxes, min(32, limit))
        self.extra_parts -= len(parts)
        self.extra_work -= cost*len(parts)
        for i, part in enumerate(parts):
            if self.check is not None and i % 16 == 0:
                self.check()
            self.repeat(rep, parent, part, None, 0)
        return True

    def repeat(self, rep, t, rect, visit, budget, fallback=None):
        x, y, u, v = rect

        def step(z):
            z = t.factor * (z.conjugate() if t.flip else z)
            return z.real*self.sx, z.imag*self.sy

        def batch(offsets):
            dx, dy = step(offsets)
            hit = (x+dx < self.w) & (y+dy < self.h) & (u+dx > 0) & (v+dy > 0)
            visible = int(hit.sum())
            if visit and 0 < visible <= budget:
                for i, offset in enumerate(offsets[hit]):
                    visit(offset, budget//visible, i, visible)
            else:
                self.paint(x+dx, y+dy, u+dx, v+dy, weighted=u-x >= 1 and v-y >= 1)

        if rep.columns is None:
            if fallback and self.sparse(*fallback, rep, t, budget, rep.size):
                return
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
        sweep = count > 4096 and ((dense_i and len(cols) > 1) or
                                  (dense_j and len(rows) > 1))
        stripes = max(4096, 2*(self.w+self.h))
        if fallback and count > budget:
            # A dense sweep costs one scan per sparse stripe. Otherwise
            # bound the extra corner updates across all template parts.
            if sweep:
                lines = 1 if dense_i and dense_j else (len(rows) if dense_i else len(cols))
                # Even a short stripe has a fixed Python/NumPy setup cost.
                cost = max(512, self.h) * (1 if lines > stripes else lines)
            else:
                cost = count
            if self.sparse(*fallback, rep, t, budget, cost):
                return
        if sweep:
            # Keep widely spaced stripes separate even for billions of
            # copies along the other axis.
            if not dense_i:
                cols, rows, z, w = rows, cols, w, z
                dense_j = False
            if dense_j or len(rows) > stripes:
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
        # When no further traversal is needed, the sum of all Cartesian
        # corner updates factors into the outer product of two edge sums.
        # Adjacent blocks reuse entire rows and columns, including gaps.
        if (visit is None and 128 <= count <= 65536 and
                b == c == t.factor.imag == 0 and max(self.w, self.h) <= 4096):
            weighted = u-x >= 1 and v-y >= 1
            factor = t.factor.real
            ix, wx = self.axis_edges(x, u, cols, a, factor, self.sx, self.w, weighted)
            iy, wy = self.axis_edges(y, v, rows, d, -factor if t.flip else factor,
                                     self.sy, self.h, weighted)
            self.diff[iy[:, None], ix] += wy[:, None] * wx
            return
        for start in range(0, count, 65536):
            j, i = np.divmod(np.arange(start, min(start+65536, count)), len(cols))
            batch((i+cols.start)*z + (j+rows.start)*w)

    def node(self, node, t, budget, span=None):
        window = self.box
        if t.origin or t.factor != 1 or t.flip:
            window = t.window(self.center, *self.half)
        if span:
            start, end = span
            total = sum(len(table.items) for spec, table in node.tables if spec in self.specs)
            total += sum(len(refs.items) for child, refs in node.children
                         if not self.specs.isdisjoint(child.specs) and _overlap(refs.bounds, window))
        done = 0

        def draw(table, child=None, selected=None):
            nonlocal done
            interval = None
            if span:
                lo = start + (end-start)*done/total
                done += len(table.items)
                interval = lo, start + (end-start)*done/total
            self.table(table, t, window, child, selected, budget, interval)
            if interval:
                self.report(interval[1])

        for spec, table in node.tables:
            if spec in self.specs:
                draw(table)
        for child, refs in node.children:
            if not self.specs.isdisjoint(child.specs) and _overlap(refs.bounds, window):
                selected = child.selected(self.specs, self.selected)
                draw(refs, child, selected)

    def table(self, table, t, window, child, selected, budget, span):
        done = 0
        # For ordinary flat GDS polygons the four corner increments in
        # paint() factor exactly, including overlaps and subpixel gaps.
        if (table.plain and len(table.items) >= 65536 and
                not t.origin and t.factor == 1 and not t.flip and
                _overlap(table.bounds, window)):
            if table.grid is None:
                table.grid = _cartesian(table.boxes, self.check)
            if table.grid:
                # Match _visible before projection. Subtracting the origin
                # can round an out-of-window edge onto the last pixel.
                x, y, u, v = table.grid
                cols = (x <= window[2]) & (u >= window[0])
                rows = (y <= window[3]) & (v >= window[1])
                x, y, u, v = self.pixels((x[cols], y[rows], u[cols], v[rows]))
                ix, wx = _flat_edges(x, u, self.w)
                iy, wy = _flat_edges(y, v, self.h)
                for start in range(0, len(iy), 128):
                    if self.check:
                        self.check()
                    sl = slice(start, start+128)
                    self.diff[iy[sl, None], ix] += wy[sl, None] * (wx * _FULL)
                return
        for ids in _visible(table, window):
            if self.check is not None:
                self.check()
            if not len(ids):
                continue
            if span:
                lo, hi = span
                start = lo + (hi-lo)*done/len(table.items)
                done += len(ids)
                end = lo + (hi-lo)*done/len(table.items)
                self.report(start)
            # A fully visible batch can project a view without a gather.
            rows = slice(ids.start, ids.stop) if isinstance(ids, range) else ids
            x, y, u, v = self.pixels(_project(t, table.boxes[rows].T))
            # Use the table directly unless selection changes the instance bounds.
            if table.plain:
                self.paint(x, y, u, v)
                continue
            detail = (u-x > 2) | (v-y > 2)
            if child is not None and selected != child.bounds:
                detail[:] = True
            if not detail.any():
                self.paint(x, y, u, v)
                continue
            if not detail.all():
                small = ~detail
                self.paint(x[small], y[small], u[small], v[small])
            large = np.flatnonzero(detail)
            share = budget//max(1, len(large))
            if child is None and len(large):
                repeated = np.fromiter((table.items[ids[k]].repetition.size != 0
                                        for k in large), bool, len(large))
                plain = large[~repeated]
                self.paint(x[plain], y[plain], u[plain], v[plain])
                large = large[repeated]
            if span and len(large):
                stride = (end-start)/len(large)
            for pos, k in enumerate(large):
                if span:
                    base_progress = start + stride*pos
                    self.report(base_progress)
                if self.check is not None and pos and pos % 256 == 0:
                    self.check()
                item = table.items[ids[k]]
                rep = item.repetition
                if child is None:
                    p = item.copy()
                    p.repetition = None
                    base = _project(t, _box(p))
                    visit = None
                else:
                    transform = t.child(item)
                    base = _project(transform, selected)

                    def visit(offset, remaining, i=0, count=1):
                        interval = None
                        if span:
                            lo = base_progress + stride*i/count
                            self.report(lo)
                            if stride/count >= .01:
                                interval = lo, lo + stride/count
                        self.node(child, t.child(item, offset), remaining, interval)
                rect = self.pixels(base)
                resolvable = max(rect[2]-rect[0], rect[3]-rect[1]) > 2
                if not resolvable or not share:
                    visit = None
                if rep.size:
                    fallback = None
                    # Merging a sparse cell's enclosing box fills every gap
                    # between its features. Sweep the component boxes instead.
                    # Keep the normal per-copy traversal for small arrays.
                    if visit and rep.size > share:
                        # Explicit offsets require a linear scan per part.
                        # Bound extra scans even for very long offset lists.
                        work = share
                        if rep.columns is None:
                            work = min(work, max(2, 262144 // rep.size))
                        parts = self.template(child, transform, work)
                        if parts:
                            for part in parts:
                                self.repeat(rep, t, part, None, 0)
                            continue
                    if child is not None and resolvable and rep.size > share:
                        fallback = child, transform
                    self.repeat(rep, t, rect, visit, share, fallback)
                elif visit:
                    visit(0j, share)
                else:
                    self.paint(*rect)


def overview(index, specs, box, width, height, *, check=None, progress=None):
    """Approximate selected occupancy in a flat nm box, with +Y at row zero.

    Optional progress(fraction) reports traversal, prefix sums and shading.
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
    specs = _specs(specs)
    box = (x, y, u, v)
    if progress is not None:
        progress(0.)
    result = _cached_render(index, specs, box, w, h, check, progress)
    if progress is not None:
        progress(1.)
    return result


def _cached_render(index, specs, box, w, h, check, progress):
    if w*h > _CACHE_BYTES or len(specs) > 256:
        return _render(index, specs, box, w, h, check=check, progress=progress)

    # Exact windows only: even subpixel shifts can change sparse occupancy.
    key = specs, box, w, h
    with _lock:
        cache = _views.get(index)
        image = cache.get(key) if cache is not None else None
        if image is not None:
            cache.move_to_end(key)
    if image is not None:
        return image.copy()

    result = _render(index, specs, box, w, h, check=check, progress=progress)
    saved = result.copy()
    with _lock:
        cache = _views.setdefault(index, OrderedDict())
        cache[key] = saved
        cache.move_to_end(key)
        size = sum(a.nbytes for a in cache.values())
        while len(cache) > _CACHE_ENTRIES or size > _CACHE_BYTES:
            size -= cache.popitem(last=False)[1].nbytes
    return result


def _render(index, specs, box, w, h, check=None, progress=None):
    view = _Overview(specs, box, w, h)
    view.check = check
    view.progress = progress
    view.report(.03)
    view.node(index._root, _Transform(), 4096, (.03, .75) if progress is not None else None)
    view.report(.75)
    if check is not None:
        check()
    counts = view.diff
    counts.cumsum(axis=1, out=counts)
    view.report(.81)
    if check is not None:
        check()
    counts.cumsum(axis=0, out=counts)
    view.report(.89)
    if check is not None:
        check()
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
            if check is not None:
                check()
            block = counts[start:start+128]
            hit = block > 0
            values = np.log1p((block[hit]-low)/(_FULL+low))
            result[start:start+128][hit] = np.rint(24 + scale*values)
            view.report(.9 + .09*min(h, start+128)/h)
        return result
    return _RAMP[counts]
