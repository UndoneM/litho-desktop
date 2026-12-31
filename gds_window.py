"""按窗口读取 GDS 层级。坐标均为 nm，索引存活期间请勿修改原单元。"""
from collections import defaultdict
from itertools import chain
from math import cos, isfinite, isqrt, sin
from operator import index

import gdstk
import numpy as np


def _finite(*values):
    if not all(map(isfinite, values)):
        raise ValueError("GDS 坐标或变换非有限")


def _union(boxes):
    result = None
    for box in boxes:
        if box is None:
            continue
        if result is None:
            result = box
        else:
            a, b, c, d = result
            x, y, u, v = box
            result = min(a, x), min(b, y), max(c, u), max(d, v)
    return result


def _box(p):
    (x, y), (u, v) = p.bounding_box()
    return x, y, u, v


def _overlap(box, window):
    x, y, u, v = box
    a, b, c, d = window
    return x <= c and y <= d and u >= a and v >= b


def _hits(boxes, window):
    x, y, u, v = boxes.T
    a, b, c, d = window
    return np.flatnonzero((x <= c) & (y <= d) & (u >= a) & (v >= b))


class _Table:
    """Keep native objects in input order and pack four doubles per box."""
    __slots__ = "items", "boxes", "bounds", "order", "blocks"
    _block = 256

    def __init__(self, items, boxes):
        self.items = items
        n = len(items)
        # Stream directly into the final allocation, including generator inputs.
        self.boxes = boxes = np.fromiter(chain.from_iterable(boxes), np.float64,
                                         count=4*n).reshape(n, 4)
        if not np.isfinite(boxes).all():
            raise ValueError("GDS 图形包围盒非有限")
        x, y, u, v = boxes.T
        self.bounds = float(x.min()), float(y.min()), float(u.max()), float(v.max())
        self.order = None
        if n < 4096:
            return

        # Preserve stable STR traversal and keep boxes aligned with items.
        axis = int(y.max() - self.bounds[1] > x.max() - self.bounds[0])
        primary = boxes[:, axis]
        if np.all(primary[1:] >= primary[:-1]):
            order = np.arange(n, dtype=np.int32)
        else:
            order = np.argsort(primary, kind="stable").astype(np.int32)
        strip = isqrt(n // self._block) * self._block
        for start in range(0, n, strip):
            ids = order[start:start + strip]
            secondary = boxes[ids, 1-axis]
            if not np.all(secondary[1:] >= secondary[:-1]):
                ids[:] = ids[np.argsort(secondary, kind="stable")]
        self.order = order

        # Gather each box once in bounded batches. Contiguous block columns
        # speed up the four comparisons performed on every small crop.
        size = self._block
        self.blocks = np.empty(((n + size - 1) // size, 4), order="F")
        batch = 128 * size
        for start in range(0, n, batch):
            chunk = boxes.take(order[start:start + batch], axis=0)
            starts = np.arange(0, len(chunk), size)
            out = self.blocks[start // size:start // size + len(starts)]
            for k in range(4):
                op = np.minimum if k < 2 else np.maximum
                out[:, k] = op.reduceat(chunk[:, k], starts)

    def query(self, window):
        if not _overlap(self.bounds, window):
            return
        items = self.items
        if len(items) == 1:
            yield items[0]
            return
        a, b, c, d = window
        x, y, u, v = self.bounds
        if a <= x and b <= y and u <= c and v <= d:
            if self.order is None:
                yield from items
            else:
                for start in range(0, len(items), 16384):
                    for i in self.order[start:start + 16384].tolist():
                        yield items[i]
            return
        if self.order is None:
            for i in _hits(self.boxes, window).tolist():
                yield items[i]
            return

        blocks = _hits(self.blocks, window)
        size = self._block
        for start in range(0, len(blocks), 64):
            group = blocks[start:start + 64]
            if group[-1] - group[0] == len(group) - 1:
                ids = self.order[group[0]*size:(group[-1]+1)*size]
            else:
                positions = group[:, None]*size + np.arange(size)
                ids = self.order[positions[positions < len(items)]]
            hits = _hits(self.boxes.take(ids, axis=0), window)
            for i in ids[hits].tolist():
                yield items[i]


def _grid(rep):
    if rep.spacing is None:
        a, b = rep.v1
        c, d = rep.v2
    else:
        a, d = rep.spacing
        b = c = 0.
    _finite(a, b, c, d)
    if not rep.columns or not rep.rows:
        raise ValueError("GDS 阵列行列数无效")
    return rep.columns, rep.rows, a, b, c, d


def _explicit(rep):
    xy = rep.offsets
    if xy is not None:
        return xy.T
    x = rep.x_offsets
    if x is not None:
        return x, np.zeros_like(x)
    y = rep.y_offsets
    return np.zeros_like(y), y


def _expanded(box, rep):
    if not rep.size:
        return box
    x, y, u, v = box
    if rep.columns is None:
        dx, dy = _explicit(rep)
        if not np.isfinite(dx).all() or not np.isfinite(dy).all():
            raise ValueError("阵列偏移非有限")
        return (x + dx.min(initial=0), y + dy.min(initial=0),
                u + dx.max(initial=0), v + dy.max(initial=0))
    m, n, a, b, c, d = _grid(rep)
    for dx, dy in (((m-1)*a, (m-1)*b), ((n-1)*c, (n-1)*d)):
        x += min(0, dx)
        y += min(0, dy)
        u += max(0, dx)
        v += max(0, dy)
    return x, y, u, v


def _offsets(rep, box, window):
    """Repetition vectors are already in the parent coordinate system."""
    x, y, u, v = box
    left, bottom, right, top = window
    left, bottom, right, top = left-u, bottom-v, right-x, top-y
    if rep.columns is None:
        if left <= 0 <= right and bottom <= 0 <= top:
            yield 0j
        dx, dy = _explicit(rep)
        for i in np.flatnonzero((dx >= left) & (dx <= right) &
                                (dy >= bottom) & (dy <= top)):
            yield complex(dx[i], dy[i])
        return

    # Bisect index rectangles along their longer physical dimension.
    # Also works for skew, parallel, negative and zero step vectors.
    m, n, a, b, c, d = _grid(rep)
    size_i, size_j = max(abs(a), abs(b)), max(abs(c), abs(d))
    stack = [(0, m-1, 0, n-1)]
    while stack:
        i, k, j, l = stack.pop()
        if (min(i*a, k*a) + min(j*c, l*c) > right or
                max(i*a, k*a) + max(j*c, l*c) < left or
                min(i*b, k*b) + min(j*d, l*d) > top or
                max(i*b, k*b) + max(j*d, l*d) < bottom):
            continue
        if i == k and j == l:
            yield complex(i*a + j*c, i*b + j*d)
        elif j == l or (i < k and (k-i)*size_i >= (l-j)*size_j):
            mid = (i+k)//2
            stack.append((mid+1, k, j, l))
            stack.append((i, mid, j, l))
        else:
            mid = (j+l)//2
            stack.append((i, k, mid+1, l))
            stack.append((i, k, j, mid))


def _ref_box(ref, box):
    x, y, u, v = box
    if ref.x_reflection:
        y, v = -v, -y
    a = ref.magnification * cos(ref.rotation)
    b = ref.magnification * sin(ref.rotation)
    ox, oy = ref.origin
    return (ox + min(a*x, a*u) - max(b*y, b*v),
            oy + min(b*x, b*u) + min(a*y, a*v),
            ox + max(a*x, a*u) - min(b*y, b*v),
            oy + max(b*x, b*u) + max(a*y, a*v))


class _Transform:
    __slots__ = "scale", "flip", "angle", "origin", "factor"

    def __init__(self, scale=1., flip=False, angle=0., origin=0j):
        _finite(scale, angle, origin.real, origin.imag)
        if scale <= 0:
            raise ValueError("GDS 引用倍率无效")
        self.scale, self.flip, self.angle, self.origin = scale, flip, angle, origin
        self.factor = scale * complex(cos(angle), sin(angle))

    def point(self, z):
        return self.origin + self.factor * (z.conjugate() if self.flip else z)

    def child(self, ref, offset=0j):
        return _Transform(self.scale * ref.magnification,
                          self.flip ^ ref.x_reflection,
                          self.angle + (-ref.rotation if self.flip else ref.rotation),
                          self.point(complex(*ref.origin) + offset))

    def window(self, center, half, half_height=None):
        z = (center - self.origin) / self.factor
        x, y = z.real, -z.imag if self.flip else z.imag
        c, s = abs(cos(self.angle)), abs(sin(self.angle))
        if half_height is None or half_height == half:
            rx = ry = half * (c + s) / self.scale
        else:
            # |inverse linear transform| times world half-extents. Reflection
            # changes signs only. Always start from the original world box.
            rx = (c * half + s * half_height) / self.scale
            ry = (s * half + c * half_height) / self.scale
        # Allow for roundoff when subtracting large translated coordinates.
        pad = 1e-14 * max(1., abs(x), abs(y), abs(self.origin)/self.scale)
        if half_height is not None and half_height != half:
            pad = max(pad, 1e-14 * max(half, half_height) / self.scale)
        rx, ry = rx + pad, ry + pad
        _finite(x, y, rx, ry)
        return x-rx, y-ry, x+rx, y+ry

    def polygon(self, p, offset=0j):
        q = p.copy()
        q.repetition = None
        return q.transform(self.scale, self.flip, self.angle, self.point(offset))


def _poly_box(p):
    # gdstk bounding_box can silently ignore individual NaN vertices.
    if not isfinite(p.area()):
        raise ValueError("GDS 多边形坐标非有限")
    rep = p.repetition
    if not rep.size:
        (x, y), (u, v) = p.bounding_box()
        return x, y, u, v
    q = p.copy()
    q.repetition = None
    return _expanded(_box(q), rep)


def _geometry(cell, scale, absolute):
    groups = defaultdict(list)
    first = {}
    if not absolute:
        polygons = cell.polygons
        # gdstk returns a fresh list. Reuse it for a single flat layer.
        if polygons:
            layer, datatype = polygons[0].layer, polygons[0].datatype
            if all(p.layer == layer and p.datatype == datatype for p in polygons):
                groups[layer, datatype] = polygons
            else:
                for p in polygons:
                    groups[p.layer, p.datatype].append(p)
            del polygons
    for position, path in enumerate(cell.paths):
        if (not path.scale_width) != absolute:
            continue
        # Negative GDS WIDTH is absolute. Stroke at the final scale, then
        # normalize to cell coordinates for the ordinary spatial query.
        if absolute and scale != 1:
            path = path.copy().scale(scale)
        for p in path.to_polygons():
            if absolute and scale != 1:
                p.scale(1/scale)
            spec = p.layer, p.datatype
            if spec not in groups:
                first[spec] = position
                groups[spec] = []
            groups[spec].append(p)
    return [(first.get(spec, -1), spec, _Table(items, map(_poly_box, items)))
            for spec, items in groups.items()]


class _Node:
    def __init__(self, tables, children):
        self.tables = tables
        self.children = children
        self.specs = set(spec for spec, _ in tables)
        for child, _ in children:
            self.specs.update(child.specs)
        self.bounds = _union(t.bounds for _, t in tables + children)

    def first(self, specs, transform):
        for spec, table in self.tables:
            if spec in specs:
                return transform.polygon(table.items[0])
        for child, refs in self.children:
            if not specs.isdisjoint(child.specs):
                return child.first(specs, transform.child(refs.items[0]))
        raise ValueError("所选层没有图元")

    def selected(self, specs, cache):
        if self.specs <= specs:
            return self.bounds
        if self not in cache:
            boxes = [t.bounds for s, t in self.tables if s in specs]
            for child, refs in self.children:
                if specs.isdisjoint(child.specs):
                    continue
                selected = child.selected(specs, cache)
                if selected == child.bounds:
                    boxes.append(refs.bounds)
                else:
                    # A distant unselected layer can otherwise make every
                    # instance in an enclosing array appear to intersect.
                    boxes.append(_union(_expanded(_ref_box(ref, selected), ref.repetition)
                                        for ref in refs.items))
            cache[self] = _union(boxes)
        return cache[self]

    def query(self, specs, center, half, transform, cache, half_height=None):
        window = transform.window(center, half, half_height)
        for spec, table in self.tables:
            if spec not in specs:
                continue
            for p in table.query(window):
                rep = p.repetition
                if not rep.size:
                    yield transform.polygon(p)
                else:
                    q = p.copy()
                    q.repetition = None
                    for offset in _offsets(rep, _box(q), window):
                        yield transform.polygon(q, offset)
        for child, refs in self.children:
            if specs.isdisjoint(child.specs):
                continue
            for ref in refs.query(window):
                rep = ref.repetition
                if not rep.size:
                    yield from child.query(specs, center, half, transform.child(ref),
                                           cache, half_height)
                else:
                    box = _ref_box(ref, child.selected(specs, cache))
                    for offset in _offsets(rep, box, window):
                        yield from child.query(specs, center, half,
                                               transform.child(ref, offset), cache, half_height)


def _build(root):
    sensitive, height, active = {}, {}, set()

    def check(cell):
        if not isinstance(cell, gdstk.Cell):
            raise ValueError("存在未解析的单元引用")
        if cell in active or len(active) >= 64:
            raise ValueError("单元引用循环或层级超过 64")
        if cell in sensitive:
            if len(active) + height[cell] > 64:
                raise ValueError("单元引用层级超过 64")
            return sensitive[cell]
        active.add(cell)
        depth = 1
        absolute = any(not path.scale_width for path in cell.paths)
        for ref in cell.references:
            _finite(*ref.origin, ref.rotation, ref.magnification)
            if ref.magnification <= 0:
                raise ValueError("GDS 引用倍率无效")
            absolute |= check(ref.cell)
            depth = max(depth, 1 + height[ref.cell])
        height[cell] = depth
        active.remove(cell)
        sensitive[cell] = absolute
        return absolute

    check(root)
    shared, nodes = {}, {}

    def build(cell, scale):
        if not sensitive[cell]:
            scale = 1.
        key = cell, scale
        if key in nodes:
            return nodes[key]
        _finite(scale)
        if scale <= 0:
            raise ValueError("GDS 累计倍率无效")
        if cell not in shared:
            shared[cell] = _geometry(cell, 1., False)
        geometry = shared[cell]
        if sensitive[cell]:
            geometry = sorted(geometry + _geometry(cell, scale, True), key=lambda t: t[0])
        tables = [(spec, table) for _, spec, table in geometry]
        groups = {}
        for ref in cell.references:
            child = build(ref.cell, scale * ref.magnification)
            if child.bounds is not None:
                groups.setdefault(child, []).append(ref)
        children = []
        for child, refs in groups.items():
            boxes = (_expanded(_ref_box(r, child.bounds), r.repetition) for r in refs)
            children.append((child, _Table(refs, boxes)))
        nodes[key] = _Node(tables, children)
        return nodes[key]

    return build(root, 1.)


def _specs(specs):
    try:
        return frozenset((index(layer), index(datatype)) for layer, datatype in specs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("图层应为 (layer, datatype) 整数对") from exc


class WindowIndex:
    """Read-only hierarchy index. Bounds conservatively enclose rotated cells."""

    def __init__(self, cell):
        try:
            self._root = _build(cell)
        except (TypeError, ArithmeticError, RuntimeError) as exc:
            raise ValueError("GDS 层级或几何数据无效") from exc
        box = self._root.bounds
        self.bounds = None if box is None else (box[:2], box[2:])

    def first_center(self, specs):
        """Return the actual bounding-box center of one selected primitive."""
        x, y, u, v = _box(self._root.first(_specs(specs), _Transform()))
        _finite(x, y, u, v)
        return x/2 + u/2, y/2 + v/2

    def polygons(self, specs, center, width):
        """Yield independent, unclipped polygon candidates in root coordinates."""
        try:
            x, y = center
            z, width = complex(float(x), float(y)), float(width)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("裁窗中心或宽度无效") from exc
        _finite(z.real, z.imag, width)
        if width <= 0:
            raise ValueError("裁窗宽度必须为正")
        return self._root.query(_specs(specs), z, width/2, _Transform(), {})

    def polygons_rect(self, specs, center, width, height):
        """Yield unclipped candidates for an axis-aligned rectangle in root nm."""
        try:
            x, y = center
            z = complex(float(x), float(y))
            width, height = float(width), float(height)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("矩形视窗中心或尺寸无效") from exc
        _finite(z.real, z.imag, width, height)
        if width <= 0 or height <= 0:
            raise ValueError("矩形视窗宽高必须为正")
        return self._root.query(_specs(specs), z, width/2, _Transform(), {}, height/2)
