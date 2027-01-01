"""按 nm 窗口另存 GDSII。只在命中的引用分支上复制单元。"""
import math
import mmap
import os
from operator import index
from pathlib import Path
import struct
import tempfile
import warnings

import gdstk
import numpy as np

from litho.cad.gds_window import _Transform, _box, _expanded, _finite, _grid, _ref_box, _union


def _spec(pair):
    layer, datatype = map(index, pair)
    if not (0 <= layer <= 65535 and 0 <= datatype <= 65535):
        raise ValueError("GDS 图层或数据类型超出范围")
    return layer, datatype


def _inside(a, b):
    return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]


def _miss(a, b):
    return (a is None or a[2] <= b[0] or a[3] <= b[1] or
            a[0] >= b[2] or a[1] >= b[3])


def _world(t, box):
    x, y, u, v = box
    corners = [t.point(complex(i, j)) for i in (x, u) for j in (y, v)]
    xs, ys = zip(*((z.real, z.imag) for z in corners))
    result = min(xs), min(ys), max(xs), max(ys)
    _finite(*result)
    return result


def _stroke(path, scale):
    if path.scale_width or scale == 1:
        return path.to_polygons()
    return [p.scale(1 / scale) for p in path.copy().scale(scale).to_polygons()]


def _grid_ref(ref, i, j, m, n, a, b, child):
    r = ref.copy()
    r.cell = child
    z = complex(*ref.origin) + i*a + j*b
    r.origin = z.real, z.imag
    if m == n == 1:
        r.repetition = None
    elif ref.repetition.spacing is not None:
        r.repetition = gdstk.Repetition(columns=m, rows=n, spacing=(a.real, b.imag))
    else:
        r.repetition = gdstk.Repetition(columns=m, rows=n, v1=a, v2=b)
    return r


def _vectors(rep):
    m, n, a, b, c, d = _grid(rep)
    return m, n, complex(a, b), complex(c, d)


def _interval(count, step, other, lo, hi):
    # Project possible hits onto one index axis, including the full span
    # of the other axis. This also works for parallel/zero step vectors.
    start, stop = 0, count
    for delta, span, left, right in zip((step.real, step.imag),
                                       (other.real, other.imag), lo, hi):
        if delta:
            x = (left - max(0, span)) / delta
            y = (right - min(0, span)) / delta
            start = max(start, math.ceil(min(x, y) - 1e-7))
            stop = min(stop, math.floor(max(x, y) + 1e-7) + 1)
    return start, stop


def _project(step, other, lo, hi, start, stop):
    # Project the four corners through the inverse lattice. Near a singular
    # lattice use the conservative axis intervals alone.
    det = step.real*other.imag - step.imag*other.real
    if abs(det) <= 1e-6 * abs(step) * abs(other):
        return start, stop
    values = [(x*other.imag - y*other.real) / det
              for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    return max(start, math.ceil(min(values)-1e-4)), min(stop, math.floor(max(values)+1e-4)+1)


class _Edit:
    def __init__(self, save, patch):
        self.save = save
        self.spec = _spec(patch["spec"])
        x, y, u, v = save.snap(patch["box"])
        if not (x < u and y < v):
            raise ValueError("编辑窗口在 DBU 网格上必须有正面积")
        self.box = x, y, u, v
        self.window = gdstk.rectangle((x, y), (u, v))
        self.bounds = {}
        self.cleared = {}
        self.fragments = []
        self.additions = []
        for points in patch["polys"]:
            pts = save.snap(points)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                raise ValueError("编辑多边形顶点无效")
            p = gdstk.Polygon(pts, *self.spec)
            if not p.area():
                raise ValueError("编辑多边形在 DBU 网格上退化")
            if _inside(_box(p), self.box):
                self.additions.append(p)
            else:
                self.additions.extend(self.cut(p, "and"))

    def cut(self, p, op):
        parts = gdstk.boolean(p, self.window, op, precision=self.save.dbu,
                              layer=self.spec[0], datatype=self.spec[1])
        for part in parts:
            part.properties = p.properties
        return parts

    def matches(self, p):
        return (p.layer, p.datatype) == self.spec

    def bound(self, cell, scale):
        key = cell, scale
        if key not in self.bounds:
            _finite(scale)
            if scale <= 0:
                raise ValueError("GDS 累计倍率无效")
            boxes = [_union(_box(p) for p in cell.polygons if self.matches(p))]
            for path in cell.paths:
                if self.spec in zip(path.layers, path.datatypes):
                    boxes.extend(_box(p) for p in _stroke(path, scale) if self.matches(p))
            for r in cell.references:
                child = self.bound(r.cell, scale * r.magnification)
                if child is not None:
                    region = _expanded(_ref_box(r, child), r.repetition)
                    _finite(*region)
                    boxes.append(region)
            self.bounds[key] = _union(boxes)
        return self.bounds[key]

    def references(self, r, t, clear):
        child = r.cell
        base = t.child(r)
        bounds = self.bound(child, base.scale)
        if bounds is None:
            yield r
            return
        box = _world(base, bounds)
        rep = r.repetition
        if not rep.size or clear:
            new = self.edit(child, base, clear)
            if new is child:
                yield r
            else:
                q = r.copy()
                q.cell = new
                yield q
            return
        if rep.columns is None:
            # Explicit lists have no compact GDSII representation.
            for offset in rep.get_offsets():
                z = complex(*offset)
                q = r.copy()
                q.repetition = None
                q.origin = tuple(np.add(r.origin, offset))
                q.cell = self.edit(child, t.child(r, z))
                yield q
            return

        m, n, a, b = _vectors(rep)
        da = t.factor * (a.conjugate() if t.flip else a)
        db = t.factor * (b.conjugate() if t.flip else b)
        x, y, u, v = self.box

        def split(i, j, w, h):
            z = i*da + j*db
            left, bottom = box[0]+z.real, box[1]+z.imag
            right, top = box[2]+z.real, box[3]+z.imag
            dx, dy = (w-1)*da, (h-1)*db
            region = (left + min(0, dx.real) + min(0, dy.real),
                      bottom + min(0, dx.imag) + min(0, dy.imag),
                      right + max(0, dx.real) + max(0, dy.real),
                      top + max(0, dx.imag) + max(0, dy.imag))
            if _miss(region, self.box):
                yield i, j, w, h, child
                return
            full = _inside(region, self.box)
            if full or (not dx and not dy):
                yield i, j, w, h, self.edit(child, t.child(r, i*a+j*b), full)
                return
            lo, hi = (x-right, y-top), (u-left, v-bottom)
            s, e = _interval(w, da, dy, lo, hi)
            f, g = _interval(h, db, dx, lo, hi)
            s, e = _project(da, db, lo, hi, s, e)
            f, g = _project(db, da, lo, hi, f, g)
            if e <= s or g <= f:
                yield i, j, w, h, child
            elif s or f or e < w or g < h:
                for block in ((i, j, w, f), (i, j+g, w, h-g),
                              (i, j+f, s, g-f), (i+e, j+f, w-e, g-f)):
                    if block[2] and block[3]:
                        yield *block, child
                yield from split(i+s, j+f, e-s, g-f)
            elif abs(dx) >= abs(dy):
                yield from split(i, j, w//2, h)
                yield from split(i+w//2, j, w-w//2, h)
            else:
                yield from split(i, j, w, h//2)
                yield from split(i, j+h//2, w, h-h//2)

        blocks = list(split(0, 0, m, n))
        if all(target is child for *_, target in blocks):
            yield r
            return
        for i, j, w, h, target in blocks:
            yield _grid_ref(r, i, j, w, h, a, b, target)

    def edit(self, cell, t, clear=False, root=False):
        key = cell, t.scale
        bounds = self.bound(*key)
        if not root:
            if bounds is None:
                return cell
            region = _world(t, bounds)
            if not clear and _miss(region, self.box):
                return cell
            clear |= _inside(region, self.box)
            if clear and key in self.cleared:
                return self.cleared[key]

        def hit(p):
            if not self.matches(p):
                return False
            if clear:
                return True
            region = _world(t, _box(p))
            if _miss(region, self.box):
                return False
            if _inside(region, self.box):
                return True
            # A window can lie in a hole or outside a rotated outline.
            # Preserve the original primitive (and its PATH) in that case.
            q = t.polygon(p)
            self.save.check(*_box(q))
            return bool(self.cut(q, "and"))

        changed = False

        def remove(p):
            nonlocal changed
            changed = True
            # Cut only the intersected primitive in selected-cell coordinates.
            # This avoids quantizing an inverse window before magnification.
            if not clear:
                q = t.polygon(p)
                if not _inside(_box(q), self.box):
                    self.save.check(*_box(q))
                    self.fragments.extend(self.cut(q, "not"))

        result = gdstk.Cell(cell.name if root else self.save.name())
        result.properties = cell.properties
        for p in cell.polygons:
            if hit(p):
                remove(p)
            else:
                result.add(p)
        for path in cell.paths:
            if self.spec in zip(path.layers, path.datatypes):
                polys = _stroke(path, t.scale)
                hits = [hit(p) for p in polys]
                if any(hits):
                    # Keep other tracks as PATHs, especially absolute WIDTH.
                    if path.num_paths > 1:
                        keep = gdstk.Cell("tracks").add(path.copy())
                        keep.filter([self.spec], polygons=False, labels=False)
                        for track in keep.paths:
                            result.add(track)
                    for p, matched in zip(polys, hits):
                        if matched:
                            remove(p)
                        elif self.matches(p):
                            result.add(p)
                    continue
            result.add(path)
        for label in cell.labels:
            result.add(label)
        for r in cell.references:
            for q in self.references(r, t, clear):
                changed |= q is not r
                result.add(q)
        if not root and not changed:
            return cell
        if root:
            for p in self.fragments + self.additions:
                result.add(p)
        elif clear:
            self.cleared[key] = result
        return result


class _Save:
    def __init__(self, library):
        if not math.isclose(library.unit, 1e-9):
            raise ValueError("请用 unit=1e-9 读取 GDS")
        self.dbu = library.precision / library.unit
        _finite(self.dbu)
        if self.dbu <= 0:
            raise ValueError("GDS DBU 必须为正")
        _real8(library.precision)
        _real8(self.dbu)
        self.names = set()
        self.serial = 0
        self.cells = {}
        for cell in library.cells:
            if not isinstance(cell, gdstk.Cell) or cell.name in self.names:
                raise ValueError("GDS 单元无效或重名")
            self.names.add(cell.name)
            self.cells[cell.name] = cell
        self.active = set()
        self.ready = {}

    def name(self):
        while True:
            self.serial += 1
            name = f"LD_EDIT_{self.serial}"
            if name not in self.names:
                self.names.add(name)
                return name

    def check(self, *values):
        _finite(*values)
        if min(values)/self.dbu <= -2147483648.5 or max(values)/self.dbu >= 2147483647.5:
            raise ValueError("GDS 坐标或 AREF 端点超出 32 位 DBU 范围")

    def snap(self, values):
        pts = np.asarray(values, dtype=float)
        self.check(pts.min(), pts.max())
        scaled = pts / self.dbu
        return np.copysign(np.floor(abs(scaled) + 0.5), scaled) * self.dbu

    def polygon(self, p):
        _spec((p.layer, p.datatype))
        if p.size < 3 or not math.isfinite(p.area()):
            raise ValueError("GDS 多边形无效")
        self.check(*_box(p))

    def validate(self, obj):
        if isinstance(obj, gdstk.Polygon):
            self.polygon(obj)
        elif isinstance(obj, gdstk.Label):
            _spec((obj.layer, obj.texttype))
            self.check(*obj.origin)
            _finite(obj.rotation, obj.magnification)
            if obj.magnification <= 0:
                raise ValueError("GDS 文字倍率无效")
            _real8(obj.magnification)
            if obj.rotation:
                _real8(abs(math.degrees(obj.rotation)))
        else:
            for spec in zip(obj.layers, obj.datatypes):
                _spec(spec)
            if obj.simple_path:
                for pts in obj.path_spines():
                    if len(pts) > 8191:
                        raise ValueError("GDS PATH 顶点过多")
                    self.check(pts.min(), pts.max())
                for end in obj.ends:
                    if isinstance(end, tuple):
                        self.check(*end)
                widths = obj.widths(0) if isinstance(obj, gdstk.RobustPath) else obj.widths()
                self.check(widths.min(), widths.max())
                if 0 < widths.min() < 0.5*self.dbu:
                    raise ValueError("GDS PATH 宽度在 DBU 网格上退化")
            else:
                for p in obj.to_polygons():
                    self.polygon(p)

    def prepare(self, cell):
        if cell in self.active or len(self.active) >= 64:
            raise ValueError("GDS 引用循环或层级超过 64")
        if cell in self.ready:
            result, height = self.ready[cell]
            if height + len(self.active) > 64:
                raise ValueError("GDS 引用层级超过 64")
            return result, height
        self.active.add(cell)
        height = 1
        # gdstk removes duplicate spine points in-place when stroking or
        # writing a PATH. Give it private paths even in unedited cells.
        result = gdstk.Cell(cell.name)
        result.properties = cell.properties
        for group in (cell.polygons, cell.paths, cell.labels):
            for obj in group:
                rep = obj.repetition
                if rep.size or isinstance(obj, (gdstk.FlexPath, gdstk.RobustPath)):
                    obj = obj.copy()
                    obj.repetition = None
                self.validate(obj)
                if rep.size:
                    # GDS only supports repetition on references.
                    r = gdstk.Reference(gdstk.Cell(self.name()).add(obj))
                    r.repetition = rep
                    result.add(r)
                    height = max(height, 2)
                else:
                    result.add(obj)
        for r in cell.references:
            self.check(*r.origin)
            _finite(r.magnification, r.rotation)
            if r.magnification <= 0:
                raise ValueError("GDS 引用倍率无效")
            _real8(r.magnification)
            if r.rotation:
                _real8(abs(math.degrees(r.rotation)))
            child = self.cells.get(r.cell_name)
            if child is None or (not isinstance(r.cell, str) and child is not r.cell):
                raise ValueError("未解析或不一致的 GDS 单元引用")
            target, depth = self.prepare(child)
            height = max(height, depth+1)
            r = r.copy()
            r.cell = target
            result.add(r)
        self.active.remove(cell)
        self.ready[cell] = result, height
        return result, height

    def output(self, selected):
        # References in GDS bind by name. All parents, including unedited
        # ones, resolve to the new definition. Skip obsolete patch clones.
        pending = [selected if c.name == selected.name else self.ready[c][0]
                   for c in self.cells.values()]
        seen = set()
        while pending:
            cell = pending.pop()
            if cell.name in seen:
                continue
            seen.add(cell.name)
            yield cell
            for r in cell.references:
                if r.cell.name not in self.cells:
                    pending.append(r.cell)

    def arrays(self, r):
        self.check(*r.origin)
        rep = r.repetition
        if not rep.size:
            yield r, None
            return
        if rep.columns is None:
            self.check(*_expanded((*r.origin, *r.origin), rep))
            yield r, None
            return
        m, n, a, b = _vectors(rep)
        self.check(*_expanded((*r.origin, *r.origin), rep))
        # COLROW uses positive signed 16-bit counts. XY encodes the point
        # one pitch *past* the last instance, not its origin.
        for i in range(0, m, 32767):
            for j in range(0, n, 32767):
                w, h = min(m-i, 32767), min(n-j, 32767)
                q = r if (w, h) == (m, n) else _grid_ref(r, i, j, w, h, a, b, r.cell)
                if w == h == 1:
                    q = r.copy() if q is r else q
                    q.repetition = None
                    yield q, None
                    continue
                z = complex(*q.origin)
                u, v = z + w*a, z + h*b
                xy = (*q.origin, u.real, u.imag, v.real, v.imag)
                self.check(*xy)
                if rep.spacing is not None and not r.rotation and not r.x_reflection:
                    yield q, None
                else:
                    # gdstk may emit one SREF per instance for arbitrary
                    # vectors. Force a native AREF, then restore its XY.
                    q = q.copy()
                    q.repetition = gdstk.Reference(
                        q.cell, rotation=q.rotation, x_reflection=q.x_reflection,
                        columns=w, rows=h, spacing=(self.dbu, self.dbu)).repetition
                    q.origin = (0, 0)
                    yield q, struct.pack(">6i", *(round(x/self.dbu) for x in self.snap(xy)))

    def write(self, library, selected, path, unit):
        out = gdstk.Library(library.name, unit=library.unit, precision=library.precision)
        fixes = {}
        count = 0
        for cell in self.output(selected):
            refs = cell.references
            result = cell
            for k, r in enumerate(refs):
                for q, xy in self.arrays(r):
                    if q is not r and result is cell:
                        result = cell.copy(cell.name, deep_copy=False)
                        result.remove(*refs[k:])
                    if result is not cell:
                        result.add(q)
                    if q.repetition.columns is not None:
                        if xy is not None:
                            fixes[count] = xy
                        count += 1
            out.add(result)
        out.write_gds(path, max_points=8190)
        _finish(path, library.precision / unit, fixes, count)


def _real8(value):
    _finite(value)
    exponent = (math.frexp(value)[1] + 3) // 4
    if value <= 0 or not -64 <= exponent <= 63:
        raise ValueError("GDS 实数超出范围")
    return bytes([exponent + 64]) + int(math.ldexp(value, 56-4*exponent)).to_bytes(7, "big")


def _finish(path, ratio, fixes, count):
    with path.open("r+b") as stream:
        with mmap.mmap(stream.fileno(), 0) as data:
            if data[-4:] != b"\0\4\4\0":
                raise OSError("GDS 文件写入不完整")
            pos = 0
            number = 0
            aref = units = False
            while pos < len(data):
                size, kind = struct.unpack_from(">HH", data, pos)
                if size < 4 or pos + size > len(data):
                    raise OSError("GDS 记录长度错误")
                if kind == 0x0305:
                    data[pos+4:pos+12] = _real8(ratio)
                    units = True
                    if not fixes:
                        break
                elif kind == 0x0B00:
                    aref = True
                elif kind == 0x1003 and aref:
                    if size != 28:
                        raise OSError("AREF 坐标记录错误")
                    if number in fixes:
                        data[pos+4:pos+28] = fixes[number]
                    number += 1
                    aref = False
                pos += size
            if not units or (fixes and count != number):
                raise OSError("GDS 单位或 AREF 写入失败")
            data.flush()
        os.fsync(stream.fileno())


def save_copy(library, cell_name, patches, path, *, original_unit=None):
    """另存到不存在的文件。library、box、polys 均为 nm。

    保持 library.precision。original_unit 为原用户单位（米），默认 1 nm。
    按顺序在选中单元内替换指定层，窗口、裁切结果和拆分后的 AREF
    均按源 DBU 取整。跨窗图元的残片存放在选中单元。
    """
    dest = Path(path).absolute()
    if dest.exists():
        raise FileExistsError(dest)
    unit = library.unit if original_unit is None else float(original_unit)
    if not math.isfinite(unit) or unit <= 0:
        raise ValueError("GDS 用户单位无效")
    _real8(library.precision / unit)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            save = _Save(library)
            for cell in save.cells.values():
                save.prepare(cell)
            selected = save.ready[save.cells[cell_name]][0]
            for patch in patches:
                selected = _Edit(save, patch).edit(selected, _Transform(), root=True)
        except (KeyError, TypeError, ArithmeticError, RuntimeWarning) as exc:
            raise ValueError("GDS 单元、编辑数据或变换无效") from exc
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".gds", delete=False) as f:
            temp = Path(f.name)
        try:
            save.write(library, selected, temp, unit)
            if os.name == "nt":
                os.rename(temp, dest)
            else:
                os.link(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
