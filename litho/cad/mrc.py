"""只读、有限窗口的晶圆侧制造规则研究检查。无需 Qt，详见 docs/MRC.md。"""
import csv
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from litho.imaging import layout


@dataclass(frozen=True)
class Rules:
    """最小值，零关闭对应阈值。长度 nm，面积 nm²，夹角 °。"""
    width: float = 10
    gap: float = 10
    island: float = 100
    margin: float = 5
    hole: float = 25
    burr: float = 3
    notch: float = 5
    angle: float = 60
    radius: float = 0
    grid: float = 0
    edge: float = 0

    def __post_init__(self):
        for field in fields(self):
            value = layout.number(getattr(self, field.name))
            if value < 0 or (field.name == "angle" and value > 180):
                raise ValueError("阈值须非负，夹角不能超过 180°")
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True)
class Site:
    kind: str
    x: float
    y: float
    value: float
    detail: str
    source: str = "栅格"

    @property
    def unit(self):
        return _unit(self.kind)


def _unit(kind):
    if kind in ("孤岛", "亮区", "孔洞"):
        return "nm²"
    return "°" if kind in ("尖角", "矢量尖角") else "nm"


# 无阈值项目始终检查。格点值为偏差，阈值字段记录格距。
_KEYS = {"线宽": "width", "间距": "gap", "孤岛": "island", "边界": "margin",
         "孔洞": "hole", "毛刺": "burr", "内凹缺口": "notch", "点接触": None,
         "尖角": "angle", "曲率半径": "radius", "格点": "grid",
         "矢量最小尺寸": "width", "矩形间距": "gap",
         "矢量尖角": "angle", "短边": "edge", "椭圆曲率半径": "radius",
         "矢量格点": "grid", "退化图元": None, "裁切": None}


def _below(values, limit):
    # 避免 0.3 / 0.1 之类的舍入把等于阈值的结果算成违规。
    return values < limit * (1 - 1e-12)


class _Report:
    def __init__(self, rules, limit, dx, shape):
        if not isinstance(rules, Rules):
            raise TypeError("请使用 Rules 配置阈值")
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("每类定位上限必须为正整数")
        self.rules = rules
        self.limit = limit
        self.dx = dx
        self.h, self.w = shape
        self.sites = []
        self.counts = dict.fromkeys(_KEYS, 0)
        self.warnings = []
        self.skipped = {k: "阈值关闭" for k, key in _KEYS.items()
                        if key and key != "margin" and not getattr(rules, key)}

    def add(self, site):
        k = site.kind
        self.counts[k] += 1
        if self.counts[k] <= self.limit:
            self.sites.append(site)

    def regions(self, kind, values, selected, note, *, vertices=False, scale=1.):
        """同类四连通告警只保留最小读数坐标，计数不受列出上限影响。"""
        if not selected.any():
            return
        labels, count = ndi.label(selected)
        self.counts[kind] = count
        offset = 0 if vertices else .5
        for i, box in enumerate(ndi.find_objects(labels, max_label=min(self.limit, count)), 1):
            valid = labels[box] == i
            local = values[box]
            index = np.argmin(np.where(valid, local, np.inf))
            y, x = np.unravel_index(index, valid.shape)
            self.sites.append(Site(kind, (box[1].start+x+offset-self.w/2)*self.dx,
                                   (box[0].start+y+offset-self.h/2)*self.dx,
                                   float(local[y, x])*scale, note))

    def components(self, kind, labels, pixels, selected):
        # 查找选中标签的边界框，避免为高频位图的所有小岛创建 Python 对象。
        ids = np.flatnonzero(selected)[:self.limit]
        if not ids.size:
            return
        lookup = np.zeros(len(pixels), np.int32)
        lookup[ids] = np.arange(1, len(ids)+1)
        boxes = ndi.find_objects(lookup[labels], max_label=len(ids))
        for ident, (ys, xs) in zip(ids, boxes):
            y = ys.start
            x = xs.start + int((labels[y, xs] == ident).argmax())
            w, h = (xs.stop-xs.start)*self.dx, (ys.stop-ys.start)*self.dx
            note = f"{kind} {ident} · 包围盒 {w:g} × {h:g} nm，定位于首个像素"
            self.sites.append(Site(kind, (x+.5-self.w/2)*self.dx, (y+.5-self.h/2)*self.dx,
                                   float(pixels[ident])*self.dx**2, note))


def _areas(report, mask):
    rules, dx = report.rules, report.dx
    dark, n = ndi.label(~mask, np.ones((3, 3), bool))
    enclosed = np.ones(n+1, bool)
    enclosed[0] = False
    for side in (dark[0], dark[-1], dark[:, 0], dark[:, -1]):
        enclosed[side] = False
    pixels = np.bincount(dark.ravel(), minlength=n+1)
    small = enclosed & _below(pixels, rules.hole / dx**2)
    report.counts["孔洞"] = int(small.sum())
    report.components("孔洞", dark, pixels, small)
    hole_count = int(enclosed.sum())
    holes = enclosed[dark]
    del dark, pixels, small, enclosed

    bright, count = ndi.label(mask)
    pixels = np.bincount(bright.ravel(), minlength=count+1)
    small = _below(pixels, rules.island / dx**2)
    small[0] = False
    report.counts["孤岛"] = int(small.sum())
    report.components("孤岛", bright, pixels, small)
    small[0] = True
    report.components("亮区", bright, pixels, ~small)
    return bright, count, holes, hole_count


def _runs(mask, bright, notch_limit):
    """亮弦和有两端的暗弦。暗弦两端标签相同时另记缺口候选。"""
    sentinel = max(mask.shape)+1
    spans = np.full(mask.shape, sentinel, np.uint16)
    notches = np.zeros_like(spans) if notch_limit else None
    for transpose in (False, True):
        bits, out, ids = (a.T if transpose else a for a in (mask, spans, bright))
        n = bits.shape[1]
        for start in range(0, len(bits), 64):
            block = bits[start:start+64]
            cuts = np.ones((len(block), n+1), bool)
            cuts[:, 1:-1] = block[:, :-1] != block[:, 1:]
            y, x = np.nonzero(cuts)
            same = y[:-1] == y[1:]
            row, left, right = y[:-1][same], x[:-1][same], x[1:][same]
            length = right-left
            dark = ~block[row, left]
            bounded = (left != 0) & (right != n)
            values = np.where(dark & ~bounded, sentinel, length).astype(np.uint16)
            dest = out[start:start+len(block)]
            np.minimum(dest, np.repeat(values, length).reshape(block.shape), out=dest)
            if notches is not None:
                use = dark & bounded & _below(length, notch_limit)
                rows = start+row[use]
                same_body = ids[rows, left[use]-1] == ids[rows, right[use]]
                use[use] = same_body
                if use.any():
                    lengths = np.where(use, length, 0).astype(np.uint16)
                    view = (notches.T if transpose else notches)[start:start+len(block)]
                    new = np.repeat(lengths, length).reshape(block.shape)
                    np.copyto(view, new, where=(new > 0) & ((view == 0) | (new < view)))
    return spans, notches


def _linear(report, mask, bright, holes):
    dx, rules = report.dx, report.rules
    sentinel = max(mask.shape)+1
    spans, notches = _runs(mask, bright, rules.notch/dx)
    minima = []
    for kind, fg, limit, note in (
        ("线宽", mask, rules.width, "亮区水平或垂直最短弦"),
        ("间距", ~mask, rules.gap, "两侧均有亮区的水平或垂直暗段，含孔洞与缺口"),
    ):
        value = int(spans.min(where=fg, initial=sentinel))
        minima.append(value*dx if value < sentinel else None)
        selected = fg & (spans < sentinel) & _below(spans, limit/dx)
        if selected.any():
            report.regions(kind, spans, selected, note, scale=dx)
    if notches is not None:
        selected = (notches > 0) & ~holes
        if selected.any():
            report.regions("内凹缺口", notches, selected, "同一亮区两侧夹住的窄暗段，与外界连通", scale=dx)
    # 方形开运算移除的部分中，仅保留仍有主体的连通域，排除独立细线。
    k = math.ceil(min(rules.burr / dx, min(mask.shape)+1) * (1-1e-12))
    if 1 < k <= min(mask.shape):
        core = ndi.minimum_filter(mask, size=k, mode="constant", cval=0)
        opened = ndi.maximum_filter(core, size=k, origin=-1 if k % 2 == 0 else 0,
                                    mode="constant", cval=0)
        bodies = np.zeros(int(bright.max())+1, bool)
        bodies[bright[opened]] = True
        residue = mask & ~opened & bodies[bright]
        if residue.any():
            report.regions("毛刺", spans, residue,
                           f"{k} × {k} 像素方形开运算残差，读数为最短亮弦，可能含细桥或斜边", scale=dx)
    return minima


# 顶点四象限从西南起逆时针编码。沿轮廓双向各走三条像素边，
# 对角接触没有唯一后继，触及视场边缘时也不外推。
def _directions():
    table = np.zeros((2, 16, 2), np.int8)
    for code in range(1, 15):
        if code in (5, 10):
            continue
        sw, se, ne, nw = [bool(code & bit) for bit in (1, 2, 4, 8)]
        for i, left, right in ((0, ne, se), (1, nw, ne), (2, sw, nw), (3, se, sw)):
            if left != right:
                table[int(left), code] = ((1, 0), (0, 1), (-1, 0), (0, -1))[i]
    return table


_STEPS = _directions()


def _chords(codes, x, y):
    valid = np.ones(len(x), bool)
    ends = []
    midway = None
    for table in _STEPS:
        u, v = x.copy(), y.copy()
        for step in range(3):
            du, dv = table[codes[v, u]].T
            valid &= (du != 0) | (dv != 0)
            u += du
            v += dv
            if step == 1:
                if midway is None:
                    midway = (u.copy(), v.copy())
                else:
                    # 单像素闭环周长 4，双向采样已在第二步相遇。
                    valid &= (u != midway[0]) | (v != midway[1])
        ends.append((u-x, v-y))
    (a, b), (c, d) = ends
    cross = np.abs(a*d-b*c)
    valid &= cross > 0
    angle = np.degrees(np.arctan2(cross, a*c+b*d))
    radius = np.hypot(a, b)*np.hypot(c, d)*np.hypot(a-c, b-d)/(2*np.maximum(cross, 1))
    return valid, angle, radius


def _offset(x, step):
    return np.abs(x - np.rint(x/step)*step)


def _corners(report, mask):
    rules, dx = report.rules, report.dx
    h, w = mask.shape
    codes = np.zeros((h+1, w+1), np.uint8)
    codes[1:-1, 1:-1] = (mask[:-1, :-1].astype(np.uint8) | (mask[:-1, 1:] << 1)
                         | (mask[1:, 1:] << 2) | (mask[1:, :-1] << 3))
    contact = (codes == 5) | (codes == 10)
    report.regions("点接触", np.broadcast_to(0, codes.shape), contact, "两亮像素仅在顶点接触，净距为零", vertices=True)
    if not (rules.angle or rules.radius or rules.grid):
        return
    turns = np.array([i.bit_count() in (1, 3) for i in range(16)])
    if rules.grid:
        # 边界格点也要检查；轮廓上直线段内部的采样点不作为设计顶点。
        at = turns[codes] | contact
        for row, edge in ((at[0], mask[0]), (at[-1], mask[-1]),
                          (at[:, 0], mask[:, 0]), (at[:, -1], mask[:, -1])):
            row[1:-1] = edge[:-1] != edge[1:]
            row[0], row[-1] = edge[0], edge[-1]
        u = _offset((np.arange(w+1)-w/2)*dx, rules.grid)
        v = _offset((np.arange(h+1)-h/2)*dx, rules.grid)
        for j in range(0, h+1, 128):
            y, x = np.nonzero(at[j:j+128])
            y += j
            diff = np.maximum(u[x], v[y])
            bad = np.flatnonzero(diff > rules.grid*1e-9)
            remaining = max(0, report.limit-report.counts["格点"])
            for i in bad[:remaining]:
                report.add(Site("格点", (x[i]-w/2)*dx, (y[i]-h/2)*dx, float(diff[i]),
                                "轮廓顶点距最近格点的最大单轴偏差"))
            report.counts["格点"] += max(0, len(bad)-remaining)
    if not (rules.angle or rules.radius):
        return
    measured = 0
    angles = np.zeros(codes.shape, np.float32) if rules.angle else None
    radii = np.zeros(codes.shape, np.float32) if rules.radius else None
    for j in range(1, h, 64):
        y, x = np.nonzero(turns[codes[j:j+64]])
        if not len(x):
            continue
        y += j
        valid, angle, radius = _chords(codes, x, y)
        measured += int(valid.sum())
        if angles is not None:
            bad = valid & _below(angle, rules.angle)
            angles[y[bad], x[bad]] = angle[bad]
        if radii is not None:
            bad = valid & _below(radius, rules.radius/dx)
            radii[y[bad], x[bad]] = radius[bad]
    if not measured:
        for kind in ("尖角", "曲率半径"):
            report.skipped.setdefault(kind, "无可测轮廓转角")
    if angles is not None:
        report.regions("尖角", angles, angles > 0, "沿轮廓两侧各取 3 条像素边，估算较小夹角（含内凹）",
                       vertices=True)
    if radii is not None:
        report.regions("曲率半径", radii, radii > 0, "沿轮廓两侧各取 3 条像素边，三点外接圆近似圆角半径",
                       vertices=True, scale=dx)


def _vertices(row):
    if isinstance(row, dict):
        pts = np.asarray(row["points"])
        return pts[:-1] if np.array_equal(pts[0], pts[-1]) else pts
    x, y, w, h, kind = row
    a, b = w/2, h/2
    if kind == "ellipse":
        return np.array([(x+a, y), (x-a, y), (x, y+b), (x, y-b)])
    if kind == "triangle":
        return np.array([(x-a, y-b), (x+a, y-b), (x, y+b)])
    return np.array([(x-a, y-b), (x+a, y-b), (x+a, y+b), (x-a, y+b)])


def _rectangles(report, boxes):
    """轴对齐原始矩形的正间隙，含对角距离。重叠、共边和接触不算正间隙。"""
    kind = "矩形间距"
    gap = report.rules.gap
    if len(boxes) < 2:
        report.skipped[kind] = "不足两个轴对齐矩形"
        return
    if not gap:
        return
    # 用 x 投影裁掉不可能命中的候选，不分配 N × N 距离矩阵。
    boxes.sort(key=lambda b: b[1])
    ids, left, bottom, right, top = np.asarray(boxes).T
    stop = np.searchsorted(left, right+gap)
    if int(np.sum(stop-np.arange(1, len(boxes)+1), dtype=np.int64)) > 10_000_000:
        report.skipped[kind] = "X 投影候选超过 1000 万对，请缩小窗口"
        report.warnings.append(f"{kind}未查，{report.skipped[kind]}")
        return
    for i, end in enumerate(stop):
        if end <= i+1:
            continue
        sl = slice(i+1, end)
        dx = np.maximum(left[sl]-right[i], 0)
        lo = np.maximum(bottom[i], bottom[sl])
        hi = np.minimum(top[i], top[sl])
        dist = np.hypot(dx, np.maximum(lo-hi, 0))
        bad = np.flatnonzero((dist > 0) & _below(dist, gap))
        remaining = max(0, report.limit-report.counts[kind])
        for k in bad[:remaining]:
            j = i+1+k
            x = (left[j]+min(right[i], right[j]))/2
            y = (lo[k]+hi[k])/2
            note = f"原矩形 {int(ids[i])} 与 {int(ids[j])} 的最近点中点，未合并其他图元"
            report.add(Site(kind, float(x), float(y), float(dist[k]), note, "矢量"))
        report.counts[kind] += max(0, len(bad)-remaining)


def _vectors(report, rows):
    r = report.rules
    half = report.dx*report.w/2
    polygons = ellipses = 0
    boxes = []
    for number, row in enumerate(rows, 1):
        pts = _vertices(row)
        ellipse = not isinstance(row, dict) and row[-1] == "ellipse"

        def mark(kind, i, value, detail):
            x, y = pts[i]
            note = f"原图元 {number} · {detail}"
            if max(abs(x), abs(y)) > half:
                note += "（原坐标在视场外）"
            report.add(Site(kind, float(x), float(y), float(value), note, "矢量"))

        if r.grid:
            offsets = _offset(pts, r.grid).max(axis=1)
            for i in np.flatnonzero(offsets > r.grid*1e-9):
                mark("矢量格点", i, offsets[i], "椭圆轴端格点偏差" if ellipse else "顶点格点偏差")
        rect = not isinstance(row, dict) and row[-1] == "rect"
        if isinstance(row, dict) and len(pts) == 4:
            # 四个不同的角点，四条轴向边，排除交叉和退化四边形。
            rect = len(set(map(tuple, pts))) == 4 and all(
                a == c or b == d for (a, b), (c, d) in zip(pts, np.roll(pts, 1, axis=0)))
            rect = rect and len(set(pts[:, 0])) == len(set(pts[:, 1])) == 2
        if rect or ellipse:
            l, b = pts.min(axis=0)
            u, t = pts.max(axis=0)
            if rect:
                boxes.append((number, l, b, u, t))
            value = min(u-l, t-b)
            if _below(value, r.width):
                detail = "椭圆短轴" if ellipse else "矩形短边"
                report.add(Site("矢量最小尺寸", float((l+u)/2), float((b+t)/2), float(value),
                                f"原图元 {number} · {detail}，定位于中心", "矢量"))
        if ellipse:
            ellipses += 1
            a, b = row[2]/2, row[3]/2
            rho = min(a, b)/max(a, b)*min(a, b)
            if _below(rho, r.radius):
                mark("椭圆曲率半径", 0 if a >= b else 2, rho, "椭圆长轴端最小曲率半径")
            continue
        polygons += 1
        edge = np.roll(pts, -1, axis=0)-pts
        length = np.hypot(*edge.T)
        for i in np.flatnonzero(_below(length, r.edge)):
            mark("短边", i, length[i], f"第 {i+1} 条边的起点")
        area2 = np.sum((pts[:, 0]-pts[0, 0])*edge[:, 1] - (pts[:, 1]-pts[0, 1])*edge[:, 0])
        if not area2 or np.any(length == 0):
            mark("退化图元", int(length.argmin()), 0, "零有向面积或重复相邻顶点，未计夹角")
            continue
        if r.angle:
            prev = np.roll(edge, 1, axis=0)
            cross = prev[:, 0]*edge[:, 1]-prev[:, 1]*edge[:, 0]
            angle = np.degrees(np.arctan2(abs(cross), -(prev*edge).sum(axis=1)))
            for i in np.flatnonzero(_below(angle, r.angle)):
                name = "内凹开口" if cross[i]*area2 < 0 else "凸角"
                mark("矢量尖角", i, angle[i], f"顶点 {i+1} · {name}")
    _rectangles(report, boxes)
    if not boxes and not ellipses:
        report.skipped["矢量最小尺寸"] = "无轴对齐矩形或椭圆"
    if not polygons:
        for kind in ("矢量尖角", "短边", "退化图元"):
            report.skipped[kind] = "无直边矢量图元"
    if not ellipses:
        report.skipped["椭圆曲率半径"] = "无矢量椭圆"
    if not polygons and not ellipses:
        report.skipped["矢量格点"] = "无原始矢量顶点"


def _clips(c, half):
    """越界距离按原始包围盒计，定位点落在视场最近边上。"""
    if c.get("pattern", "HV") != "custom":
        return
    data = c.get("layout", [])
    if isinstance(data, list):
        data = {"shapes": data}

    def bounds():
        for i, raw in enumerate(data.get("shapes", []), 1):
            row = layout.normalize(raw)
            if isinstance(row, dict):
                pts = np.asarray(row["points"])
                l, b = pts.min(axis=0)
                r, t = pts.max(axis=0)
            else:
                x, y, w, h, _ = row
                l, r, b, t = x-w/2, x+w/2, y-h/2, y+h/2
            yield f"图元 {i}", l, r, b, t
        ink = data.get("ink")
        if ink and float(ink["size"]) > 2*half:
            axis, size = layout.grid(ink)
            bits = layout.unpack_ink(ink, axis)
            if bits.any():
                x = np.flatnonzero(bits.any(axis=0))
                y = np.flatnonzero(bits.any(axis=1))
                d = size/len(axis)/2
                yield "位图", axis[x[0]]-d, axis[x[-1]]+d, axis[y[0]]-d, axis[y[-1]]+d

    for name, l, r, b, t in bounds():
        edges = [(-l, l, (b+t)/2), (r, r, (b+t)/2),
                 (-b, (l+r)/2, b), (t, (l+r)/2, t)]
        extent, x, y = max(edges)
        if extent > half:
            outside = r <= -half or l >= half or t <= -half or b >= half
            note = "完全在视场外" if outside else "包围盒越界"
            yield Site("裁切", np.clip(x, -half, half), np.clip(y, -half, half),
                       extent-half, f"{name} {note}，标记为边界投影，读数为最大越界量",
                       "位图包围盒" if name == "位图" else "矢量包围盒")


def _check(mask, dx, rules, limit, rows=(), config=None, bitmap=False):
    h, w = mask.shape
    report = _Report(rules, limit, dx, mask.shape)
    extent = max(h, w)*dx
    if not math.isfinite(extent*extent) or dx*dx == 0:
        raise ValueError("像素步长超出可计算范围")
    if config is not None and config.get("pattern", "HV") == "custom":
        for site in _clips(config, extent/2):
            report.add(site)
    else:
        report.skipped["裁切"] = "无裁切前的自绘数据"
    area = int(mask.sum()) * dx**2
    perimeter = sum(int(np.count_nonzero(np.diff(mask, axis=i))) for i in (0, 1))
    perimeter += sum(int(edge.sum()) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    bright, count, holes, hole_count = _areas(report, mask)
    width, gap = _linear(report, mask, bright, holes)
    del bright, holes

    def distance(n):
        a = np.arange(n, dtype=np.uint16)
        return np.minimum(a, a[::-1])
    distances = np.minimum.outer(distance(h), distance(w))
    nearest = int(distances.min(where=mask, initial=max(h, w)+1))
    report.regions("边界", distances, mask & (_below(distances, rules.margin/dx) | (distances == 0)),
                   "亮像素外沿到最近视场边界的距离，接触边界始终提示", scale=dx)
    del distances
    _corners(report, mask)
    _vectors(report, rows)
    notes = ["研究初筛，非制造签核。有限视场，不跨边拼接。横纵弦可能漏检斜向间隙。",
             "栅格角度和半径为局部估计，接触点或视场边缘附近可能跳过。"]
    if rows:
        notes.append("矢量按原图元逐个检查，含被覆盖或裁切部分。合并后的轮廓按栅格检查。")
    if bitmap:
        notes.append("位图没有原始矢量边，矢量规则不覆盖位图。")
    if any(0 < getattr(rules, key) < dx for key in ("width", "gap", "burr", "notch", "radius", "margin")):
        notes.append("部分长度阈值小于像素步长，请加密采样复核。")
    if _below(min(h, w)*dx, rules.burr):
        notes.append("毛刺核大于视场，无法确定主体。")
        report.skipped["毛刺"] = "方形核大于视场"
    if rules.burr and not _below(dx, rules.burr):
        report.skipped["毛刺"] = "尺度不超过一个像素"
    notes.extend(report.warnings)
    if not count:
        notes.append("空版图，未采到亮像素。")
    report.sites.sort(key=lambda s: s.kind == "亮区")
    return dict(mask=mask, size=extent, pitch=dx, area=area, perimeter=perimeter*dx,
                components=count, holes=hole_count, width=width, gap=gap,
                margin=nearest*dx if count else None, counts=report.counts, sites=report.sites,
                rules=asdict(rules), skipped=report.skipped, notes=notes, limit=limit,
                warnings=report.warnings,
                input="矢量与位图" if bitmap and rows else "矢量" if rows else "栅格",
                truncated={k: v-limit for k, v in report.counts.items() if v > limit})


def check_mask(mask, pitch_nm, rules=Rules(), *, limit=100):
    """检查优化后的 0/1 数组（行 Y、列 X，首行在下），pitch_nm 是晶圆侧方像素边长。"""
    a = np.asarray(mask)
    if a.ndim != 2 or not a.size or max(a.shape) > 4096:
        raise ValueError("掩模必须是非空二维数组，每轴至多 4096 像素")
    if a.dtype.kind not in "buif" or not np.all((a == 0) | (a == 1)):
        raise ValueError("仅接受 0/1 二值掩模，请先明确阈值并二值化")
    return _check(a.astype(bool, order="C"), layout.number(pitch_nm, True), rules, limit, bitmap=True)


def check_layout(c, rules=Rules(), *, limit=100):
    """按 CAD 中心点采样规则合并图层，同时保留原图元用于矢量检查。"""
    axis, size = layout.grid(c)
    custom = c.get("pattern", "HV") == "custom"
    if custom:
        rows, mask = layout.layers(c, axis)
    else:
        rows = layout.standard(c)
        mask = np.zeros((len(axis), len(axis)), bool)
    for row in rows:
        layout.paint(mask, axis, row)
    data = c.get("layout")
    bitmap = custom and isinstance(data, dict) and data.get("ink") is not None
    return _check(mask, size/len(axis), rules, limit, rows, c, bitmap)


def export_report(result, path, *, kind=None):
    """导出全部或指定规则的统计及保留的定位点，CSV 使用 UTF-8 BOM。"""
    path = Path(path)
    summary = {k: v for k, v in result.items() if k not in ("mask", "sites")}
    if kind is not None:
        if kind not in result["counts"]:
            raise ValueError("未知规则")
        for key in ("counts", "skipped", "truncated"):
            summary[key] = {k: v for k, v in result[key].items() if k == kind}
    summary.update(scope=kind or "全部规则", shape=list(result["mask"].shape), units="晶圆侧 nm、nm²、°",
                   coordinates="视场中心 (0,0)，+Y 向上，第 0 行在下")
    sites = [dict(asdict(s), unit=s.unit) for s in result["sites"] if s.kind in summary["counts"]]
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(dict(summary, sites=sites), ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")
    elif path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["规则", "状态", "总数", "省略", "阈值或格距", "单位", "来源",
                             "X (nm)", "Y (nm)", "实测值", "说明", "晶圆侧步长 (nm)", "行", "列",
                             "输入", "坐标", "局限"])
            for kind, count in summary["counts"].items():
                key = _KEYS[kind]
                row = [kind, result["skipped"].get(kind, "已检查"), count,
                       result["truncated"].get(kind, 0), result["rules"].get(key), _unit(kind)]
                entries = [s for s in sites if s["kind"] == kind]
                for site in entries or [{}]:
                    writer.writerow(row + [site.get(k) for k in ("source", "x", "y", "value", "detail")]
                                    + [summary["pitch"], *summary["shape"], summary["input"],
                                       summary["coordinates"], " ".join(summary["notes"])])
    else:
        raise ValueError("报告扩展名应为 .csv 或 .json")
