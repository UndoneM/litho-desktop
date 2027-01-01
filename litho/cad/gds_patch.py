"""源单元 nm 坐标下的单层窗口替换。索引和已保存的 patch 均只读。"""
from math import isfinite, pi
from operator import index as integer

import gdstk
import numpy as np

import litho.imaging.layout as layout
from litho.cad.gds_worker import MAX_POINTS, _cad_shape, _check_size, _clip


def _spec(pair):
    try:
        layer, datatype = map(integer, pair)
        if 0 <= layer <= 65535 and 0 <= datatype <= 65535:
            return layer, datatype
    except (TypeError, ValueError):
        pass
    raise ValueError("图层及数据类型应为 0 至 65535 的整数")


def _box(values):
    x, y, u, v = map(layout.number, values)
    if x >= u or y >= v or not isfinite(max(u-x, v-y)):
        raise ValueError("编辑窗口宽高必须为有限正数")
    return x, y, u, v


def _window(center, size):
    x, y = map(layout.number, center)
    r = size / 2
    return (x, y), _box((x-r, y-r, x+r, y+r))


def _bounds(poly):
    (x, y), (u, v) = poly.bounding_box()
    return x, y, u, v


def _hits(a, b):
    return a[0] < b[2] and a[1] < b[3] and a[2] > b[0] and a[3] > b[1]


def _covers(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3]


def _boolean(poly, boxes, op):
    # 在图元附近做整数裁切，保留原图层。未命中的图元不经过量化。
    x, y, u, v = _bounds(poly)
    cx, cy = x/2 + u/2, y/2 + v/2
    masks = []
    for a, b, c, d in boxes:
        if max(abs(a-cx), abs(b-cy), abs(c-cx), abs(d-cy),
               u-x, v-y) > 1e12:
            raise ValueError("图形超出裁切精度范围")
        masks.append(gdstk.rectangle((a-cx, b-cy), (c-cx, d-cy)))
    parts = gdstk.boolean(poly.translate(-cx, -cy), masks, op, precision=1e-6,
                          layer=poly.layer, datatype=poly.datatype)
    for part in parts:
        yield part.translate(cx, cy)


def _visible(poly, query, newer):
    bounds = _bounds(poly)
    if not _hits(bounds, query):
        return
    cuts = []
    for box in newer:
        if _covers(box, bounds):
            return
        if _hits(bounds, box):
            cuts.append(box)
    if not cuts:
        yield poly
    else:
        for part in _boolean(poly, cuts, "not"):
            if _hits(_bounds(part), query):
                yield part


def iter_polys(index, specs, box, patches):
    """按层返回查询框候选，坐标为绝对 nm。调用方可再裁到查询框。"""
    query = _box(box)
    selected = {_spec(s) for s in specs}
    # 后写入的整个窗口遮住此前图形，包括空白区域。每个图元只减一次。
    newer = {s: [] for s in selected}
    for patch in reversed(patches):
        spec = _spec(patch["spec"])
        if spec not in selected:
            continue
        window = _box(patch["box"])
        if not _hits(window, query):
            continue
        cuts = newer[spec]
        if any(_covers(b, window) for b in cuts):
            continue
        for points in patch["polys"]:
            poly = gdstk.Polygon(points, *spec)
            bounds = _bounds(poly)
            if not _hits(bounds, query) or not _hits(bounds, window):
                continue
            parts = ([poly] if _covers(window, bounds) else
                     _boolean(poly, [window], "and"))
            for part in parts:
                yield from _visible(part, query, cuts)
        if _covers(window, query):
            selected.remove(spec)
            if not selected:
                return
        else:
            cuts.append(window)

    if selected:
        x, y, u, v = query
        center = x/2 + u/2, y/2 + v/2
        width, height = u-x, v-y
        rect = getattr(index, "polygons_rect", None)
        if width != height and callable(rect):
            candidates = rect(selected, center, width, height)
        else:
            # Navigation samples expose only the original square interface.
            candidates = index.polygons(selected, center, max(width, height))
        for poly in candidates:
            yield from _visible(poly, query, newer[poly.layer, poly.datatype])


def edit_config(index, spec, center, size, n, patches):
    """返回可直接传给 cad_ui.Editor 的源掩模局部版图，空窗也可编辑。"""
    size = layout.number(size, True)
    n = layout.integer(n, 4096)
    (x, y), box = _window(center, size)
    candidates = iter_polys(index, [spec], box, patches)
    local = (p.translate(-x, -y) for p in candidates)
    rows = []
    points = 0
    for part in _clip(local, size):
        pieces = ([part] if part.size <= 4096 else
                  part.fracture(max_points=4096, precision=1e-6))
        if not pieces:
            raise ValueError("复杂多边形切分失败，请缩小编辑窗口")
        for piece in pieces:
            points += piece.size
            _check_size(len(rows)+1, points)
            rows.append(_cad_shape(np.clip(piece.points, -size/2, size/2)))
    return dict(pattern="custom", size=size, n=n, layout={"shapes": rows})


def _check_rows(data, size):
    # layout.layers 会一次性复制所有顶点，先对原始输入检查预算。
    rows = data.get("shapes", []) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("自绘版图格式错误")
    _check_size(len(rows), 0)
    points = 0
    for row in rows:
        if isinstance(row, dict):
            vertices = row.get("points")
            if not isinstance(vertices, (list, tuple)):
                raise ValueError("多边形顶点格式错误")
            points += len(vertices)
        else:
            x, y, w, h, kind = layout.normalize(row)
            if max(abs(x)+w/2, abs(y)+h/2) > size/2 + 1e-9:
                raise ValueError("图形超出编辑窗口")
            # 在 gdstk 按 0.005 nm 弦高生成椭圆前排除极端尺寸。
            if kind == "ellipse" and max(w, h) > .02*((MAX_POINTS+1)/pi)**2:
                raise ValueError("椭圆离散化超过顶点预算")
            points += 3 if kind == "triangle" else 4
        _check_size(len(rows), points)


def _units(coords, dbu):
    # GDSII 写出时坐标按最近整数取整，半格远离零。
    with np.errstate(over="ignore"):
        scaled = np.asarray(coords) / dbu
        units = np.copysign(np.floor(np.abs(scaled) + .5), scaled)
    if units.min() < -2**31 or units.max() >= 2**31:
        raise ValueError("图形或窗口超出 GDSII 32 位坐标范围")
    return units


def make_patch(cfg, spec, center, dbu):
    """验证源 GDS 网格上的可表示性，保留绝对 nm 浮点值，避免重复编辑累积舍入。"""
    # 延迟加载 UI，索引查询和窗口读取不需要 Qt。
    from litho.cad.gds_ui import _geometry

    spec = _spec(spec)
    dbu = layout.number(dbu, True)
    size = layout.number(cfg["size"], True)
    origin, box = _window(center, size)
    x, y, u, v = _units(box, dbu)
    if x >= u or y >= v:
        raise ValueError("编辑窗口在源 GDS 精度下坍缩")
    _check_rows(cfg["layout"], size)
    polys = []
    count = 0
    for poly in _geometry(dict(cfg, pattern="custom")):
        count += poly.size
        _check_size(len(polys)+1, count)
        local = poly.points
        if not np.isfinite(local).all() or np.abs(local).max() > size/2 + 1e-9:
            raise ValueError("图形超出编辑窗口")
        absolute = np.clip(local, -size/2, size/2) + origin
        units = _units(absolute, dbu)
        if not poly.area() or not gdstk.Polygon(units - units[0]).area():
            raise ValueError("图形在源 GDS 精度下坍缩，请增大特征尺寸")
        polys.append(absolute.tolist())
    return dict(spec=spec, box=box, polys=polys)
