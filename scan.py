"""扫描曝光 晶圆侧几何规划。长度 mm，时间 ms，高度 nm，斜率 nm/mm = μrad。

run(c) 从 c['scan12c'] 读取独立参数，返回场序、扫描样条和片内点阵。
坐标为弧缝在晶圆上的位置。ETC 只计算合成平面，不分配执行器。
"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, comb, sqrt
import logging
import re

import numpy as np


_log = logging.getLogger(__name__)

ROWS = {"96": (6, 8, 10, 12, 12, 12, 12, 10, 8, 6),
        "shift": (8, 10, 12, 12, 12, 12, 12, 10, 8),
        "87": (7, 9, 11, 11, 11, 11, 11, 9, 7), "single": (1,)}
DEFAULTS = dict(extent="96", route="dp", edge="clip", mesh=19, speed=500.,
                wait=5., pre=1., post=1., slit=2.5, sag=1., vmax=1200.,
                aw=50., am=200., jerk=30000., mode="plane", smooth=1.5,
                z_limit=1e8, x_limit=10000., y_limit=10000.,
                profile="gauss", samples=5, weights="", sub=1,
                surface="matrix", degree=4, bow=25., matrix="", xyz="",
                poly="0,0,3\n1,0,8\n0,1,-5\n2,0,32\n1,1,-18\n0,2,14\n2,1,9\n3,3,-12",
                datum="center", origin=1000.)
RANGES = dict(mesh=(2, 101), speed=(10, 2000), wait=(0, 100), pre=(0, 10),
              post=(0, 10), slit=(.2, 8), sag=(0, 6), vmax=(100, 5000),
              aw=(1, 500), am=(1, 2000), jerk=(100, 1000000), smooth=(0, 20),
              z_limit=(0, 1e8), x_limit=(0, 1e5), y_limit=(0, 1e5),
              samples=(1, 41), degree=(2, 6), bow=(-300, 300), origin=(-1e8, 1e8))
CHOICES = dict(extent=(*ROWS, "custom"), route=("dp", "alternate", "up", "nn"),
               edge=("clip", "full"), mode=("plane", "z", "off"),
               profile=("gauss", "flat", "trap", "custom"), sub=(1, 3, 6),
               surface=("matrix", "poly", "xyz", "flat"), datum=("center", "zero", "manual"))


def options(c):
    p = DEFAULTS | c.get("scan12c", {})
    for key, (low, high) in RANGES.items():
        v = p[key]
        if not isinstance(v, (int, float)) or not low <= v <= high or (
                isinstance(DEFAULTS[key], int) and int(v) != v):
            raise ValueError(f"{key} 需要在 {low:g} 至 {high:g} 之间")
        p[key] = type(DEFAULTS[key])(v)
    for key, choices in CHOICES.items():
        if p[key] not in choices:
            raise ValueError(f"{key} 选项无效")
    if p["speed"] > p["vmax"]:
        raise ValueError("扫描速度超过单轴速度上限")
    return p


def centers(extent):
    """从左下首场开始，蛇形遍历。"""
    rows = ROWS[extent]
    return [((i-(n-1)/2)*26*(-1)**j, (j-(len(rows)-1)/2)*33)
            for j, n in enumerate(rows) for i in range(n)]


def _table(text, cols=None):
    rows = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = re.split(r"\s*[,，]\s*|\s+", line.strip())
        if i == 1 and [s.lower() for s in parts] == ["x", "y", "z"]:
            continue
        cols = cols or len(parts)
        try:
            if len(parts) != cols:
                raise ValueError
            rows.append([float(s) for s in parts])
        except ValueError:
            raise ValueError(f"第 {i} 行需要 {cols} 列数字") from None
    a = np.asarray(rows, float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("请提供非空、有限的数值表")
    return a


@dataclass
class Surface:
    coeff: np.ndarray
    count: int = 0
    rms: float = 0.
    square: bool = False

    def __call__(self, x, y):
        u, v = np.broadcast_arrays(np.asarray(x)/150, np.asarray(y)/150)
        return np.polynomial.polynomial.polyval2d(u, v, self.coeff)


def surface(p):
    """片内等权最小二乘。矩阵片内秩不足时按网页改用完整方阵范围。"""
    kind = p["surface"]
    model = Surface(np.zeros((7, 7)))
    a = model.coeff
    if kind == "poly":
        for i, j, v in _table(p["poly"], 3):
            if min(i, j) < 0 or i+j > 6 or int(i) != i or int(j) != j or abs(v) > 1e8:
                raise ValueError("多项式指数须为非负整数，总阶 ≤ 6，系数限 ±10⁸ nm")
            a[int(i), int(j)] += v
    elif kind in ("matrix", "xyz"):
        matrix = kind == "matrix"
        if not matrix or p["matrix"].strip():
            data = _table(p[kind], None if matrix else 3)
            if matrix:
                ny, nx = data.shape
                if min(nx, ny) < 2 or max(nx, ny) > 201 or abs(data).max() > 500:
                    raise ValueError("高度矩阵需 2 至 201 行和列，高度在 ±500 nm 内")
                u, v = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(1, -1, ny))
                u, v, z = u.ravel(), v.ravel(), data.ravel()
            else:
                nx = ny = 7
                x, y, z = data.T
                if abs(z).max() > 1e8:
                    raise ValueError("XYZ 高度限 ±10⁸ nm，请核对单位")
                u, v = x/150, y/150
            terms = [(d-j, j) for d in range(p["degree"]+1) for j in range(d+1)
                     if d-j < nx and j < ny]
            use = np.hypot(u, v) <= 1+1e-12
            for _ in range(2):
                design = np.column_stack([u[use]**i*v[use]**j for i, j in terms])
                # 先消去大常量，避免基准高度污染高阶项和拟合残差。
                values = z[use]
                baseline = values[0] if values.size else 0.
                centered = values-baseline
                coeff, _, rank, _ = np.linalg.lstsq(design, centered, rcond=None)
                if rank == len(terms):
                    break
                if not matrix or use.all():
                    raise ValueError("片内测点不足或分布退化，无法拟合，请降阶或增加测点")
                model.square = True
                use[:] = True
            a[tuple(np.array(terms).T)] = coeff
            a[0, 0] += baseline
            model.count = int(use.sum())
            model.rms = float(np.sqrt(np.mean((design @ coeff-centered)**2)))
        if matrix:
            a[2, 0] += p["bow"]
            a[0, 2] += p["bow"]
    model.coeff = a[:np.flatnonzero(a.any(axis=1)).max(initial=0)+1,
                    :np.flatnonzero(a.any(axis=0)).max(initial=0)+1]
    return model


def illumination(p):
    n, sub = p["samples"], p["sub"]
    h = (2*np.arange(n)+1-n)/n
    if p["profile"] == "custom":
        w = _table(p["weights"]).ravel()
        if len(w) != n or w.min() < 0 or w.max() <= 0:
            raise ValueError(f"请输入 {n} 个非负权重，至少一项为正")
        w /= w.max()
    elif p["profile"] == "gauss":
        w = np.exp(-2*h*h)
    elif p["profile"] == "trap":
        w = np.minimum(1, 2-2*abs(h))
    else:
        w = np.ones(n)
    offsets = (2*np.arange(n*sub)+1-n*sub)/(n*sub)*(p["slit"]/2)
    return offsets, np.repeat(w/w.sum()/sub, sub)


@dataclass
class Field:
    x: float
    y: float
    sign: int
    entry: float
    exit: float
    settle: float
    duration: float
    limited: bool = False  # 合成平面的样条系数是否发生过裁剪
    transfer: float = 0.
    start: float = 0.     # 匀速扫描起点，已含稳定等待
    path: np.ndarray | None = None  # t, X, Y（转场、稳定、扫描）

    @property
    def end(self):
        return self.start + self.duration


def _field(x, y, sign, p):
    lo, hi = -16.5, 16.5
    if p["edge"] == "clip":
        h = sqrt(150**2-max(0, abs(x)-13)**2)
        lo, hi = max(lo, -h-y), min(hi, h-y)
    pad = p["sag"]+p["slit"]/2
    entry, end = (lo, hi) if sign > 0 else (hi, lo)
    entry -= sign*(pad+p["pre"])
    end += sign*(pad+p["post"])
    length = abs(end-entry)
    if length > 40+1e-12:
        raise ValueError(f"扫描行程 {length:.3f} mm 超过 10 段共 40 mm，请减小缓冲、缝宽或弓高")
    v = p["speed"]/1000
    return Field(x, y, sign, entry, end, entry-sign*v*p["wait"], length/v)


def _derivatives():
    # 九次 Bézier 控制点对 [位移, 起速×时长, 末速×时长] 的线性系数。
    c = np.zeros((10, 3))
    c[5:, 0] = 1
    c[:5, 1] = np.arange(5)/9
    c[5:, 2] = np.arange(-4, 1)/9
    for k in (9, 8, 7):
        c = np.diff(c, axis=0)*k
        blocks = [c]
        for _ in range(3):
            split = []
            for b in blocks:
                left, right = [b[0]], [b[-1]]
                while len(b) > 1:
                    b = (b[:-1]+b[1:])/2
                    left.append(b[0])
                    right.append(b[-1])
                split.extend((np.array(left), np.array(right[::-1])))
            blocks = split
        yield np.vstack(blocks)


_DERIVATIVES = tuple(_derivatives())


def _linker(p, mag):
    """对名义 X、Y 及折回像方的掩模 Y 评估细分控制点上界。"""
    vmax, v = p["vmax"]/1000, p["speed"]/1000
    limits = ((vmax+1e-8,)*2 + (vmax+1e-8/mag,),
              (p["aw"]/1000, p["aw"]/1000, p["am"]/mag/1000),
              (p["jerk"]/1e6,)*3)

    @lru_cache(None)
    def duration(dx, dy, local, a, b):
        times = max(.2, dx/vmax)*1.045**np.arange(240)
        dist = np.array([dx, dy, local])
        times = times[times*(vmax+1e-8) >= max(abs(dist))]
        for d, (basis, limit) in enumerate(zip(_DERIVATIVES, limits), 1):
            slope = v*(a*basis[:, 1]+b*basis[:, 2])
            for i in range(3):
                controls = basis[:, 0]*dist[i]
                if i:
                    controls = controls + times[:, None]*slope
                peak = np.max(np.abs(controls), axis=-1)
                times = times[peak <= limit[i]*times**d]
                if not times.size:
                    return np.inf
        return float(times[0])

    def link(f, g, best=np.inf):
        dx = abs(g.x-f.x)
        dy = (g.y+g.settle)-(f.y+f.exit)
        local = g.settle-f.exit
        if max(dx, abs(dy), abs(local)) > best*(vmax+1e-8):
            return np.inf
        return duration(dx, dy, local, f.sign, g.sign)
    return link


def _path(prev, f, p):
    path = []
    if prev:
        t = np.linspace(0., 1., 33)
        bern = np.array([comb(9, i)*t**i*(1-t)**(9-i) for i in range(10)]).T
        y = np.r_[np.full(5, prev.y+prev.exit), np.full(5, f.y+f.settle)]
        y += np.r_[np.arange(5)*prev.sign, np.arange(-4, 1)*f.sign]*p["speed"]*f.transfer/9000
        path = np.column_stack((prev.end+t*f.transfer,
                                prev.x+(f.x-prev.x)*bern[:, 5:].sum(axis=1), bern @ y)).tolist()
    path.extend([[f.start-p["wait"], f.x, f.y+f.settle],
                 [f.start, f.x, f.y+f.entry], [f.end, f.x, f.y+f.exit]])
    return np.array(path)


def _centers(p):
    if p["extent"] != "custom":
        return centers(p["extent"])
    a = np.asarray(p.get("centers", []), float)
    if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all():
        raise ValueError("请导入 X、Y 两列场中心坐标")
    for i, xy in enumerate(a):
        if np.linalg.norm(np.maximum(abs(xy)-[13, 16.5], 0)) >= 150:
            raise ValueError(f"第 {i+1} 场与晶圆无有效交集")
        if np.any(np.all(abs(a[:i]-xy) < [25.999999, 32.999999], axis=1)):
            raise ValueError(f"第 {i+1} 场与前面的场重叠")
    return a.tolist()


def route(p, mag=4., cancel=None):
    if not np.isfinite(mag) or mag <= 0:
        raise ValueError("缩小倍率须为正数")
    link = _linker(p, mag)
    pairs = [[_field(x, y, sign, p) for sign in (1, -1)] for x, y in _centers(p)]
    if p["route"] == "nn":
        order = [pairs[0][0]]
        remaining = pairs[1:]
        while remaining:
            if cancel and cancel():
                raise InterruptedError
            cost, pick = np.inf, None
            for i, pair in enumerate(remaining):
                for f in pair:
                    t = link(order[-1], f, cost)
                    if t < cost:
                        cost, pick = t, (i, f)
            if pick is None:
                raise ValueError("没有可行的下一场，请调整运动限值")
            remaining.pop(pick[0])
            order.append(pick[1])
    elif p["route"] == "dp":
        costs = np.array([0., np.inf])
        back = []
        for left, right in zip(pairs, pairs[1:]):
            if cancel and cancel():
                raise InterruptedError
            q = costs[:, None] + [[link(f, g) for g in right] for f in left]
            costs = q.min(axis=0)
            back.append(q.argmin(axis=0))
        j = costs.argmin()
        order = [pairs[-1][j]]
        for i in reversed(range(len(back))):
            j = back[i][j]
            order.append(pairs[i][j])
        order.reverse()
    else:
        order = [pair[i % 2 if p["route"] == "alternate" else 0] for i, pair in enumerate(pairs)]
    prev = None
    for f in order:
        f.transfer = link(prev, f) if prev else 0.
        if not np.isfinite(f.transfer):
            raise ValueError("所选场序无可行转场，请调整运动限值或选择动态规划")
        f.start = (prev.end if prev else 0.) + f.transfer+p["wait"]
        f.path = _path(prev, f, p)
        prev = f
    return order


@lru_cache(4)
def _basis(k):
    """六次等距 B 样条各段幂系数，两端各消去一至四阶导数。"""
    powers = np.zeros((7, 7))
    for d in range(7):
        for i in range(7):
            powers[d, i] = comb(6, d)*sum(
                (-1)**j*comb(7, j)*(i-j)**(6-d) for j in range(i+1))/720
    # 六个端点系数的零空间由常数和交替倒二项式两列张成。
    tail = [1., -.2, .1, -.1, .2, -1.]
    basis = np.zeros((k, 7, k-2))
    for segment in range(k):
        for i in range(7):
            t = segment-i
            if t < 0:
                basis[segment, :, 0] += powers[:, i]
                basis[segment, :, 1] += powers[:, i]*tail[-1-t]
            elif t >= k-6:
                basis[segment, :, -1] += powers[:, i]
                basis[segment, :, -2] += powers[:, i]*tail[t-k+6]
            else:
                basis[segment, :, t+2] += powers[:, i]
    return basis


def _evaluate(curves, u):
    t = np.clip(u*len(curves), 0, len(curves))
    segment = np.minimum(t.astype(int), len(curves)-1)
    r = (t-segment)[..., None]
    value = curves[segment, 6]
    for i in range(5, -1, -1):
        value = value*r+curves[segment, i]
    return value


def _fit(f, p, model, reference, offsets, weights, cancel):
    length = abs(f.exit-f.entry)
    k = max(7, ceil(length/4-1e-12))
    n = k*ceil(max(64, f.duration*.96, length*3)/k)
    u = np.linspace(0, 1, n+1)
    y = f.entry+(f.exit-f.entry)*u
    basis = _basis(k)
    a = _evaluate(basis, u)
    m = k-2
    bounds = np.array([p["z_limit"], p["x_limit"], p["y_limit"]])
    if p["mode"] == "off":
        bounds[:] = 0
    if p["mode"] == "z":
        bounds[1:] = 0
    coef = np.zeros((3, m))
    if bounds.any():
        x, h = np.meshgrid(np.arange(-12., 13., 2.), offsets)
        w = np.repeat(weights, 13)
        x = x.ravel()
        h = h.ravel()+p["sag"]*(x/13)**2
        plane = np.column_stack((np.ones_like(x), x, h))
        products = (plane[:, :, None]*plane[:, None, :]).reshape(-1, 9)
        # 每时刻先累加 3×3 平面矩，再与样条基组合，避免展开整场设计矩阵。
        gram = np.empty((n+1, 9))
        rhs = np.empty((n+1, 3))
        chunk = max(1, 150000//len(x))
        for first in range(0, n+1, chunk):
            if cancel and cancel():
                raise InterruptedError
            sl = slice(first, first+chunk)
            local_y = y[sl, None]+h
            on = (abs(local_y) <= 16.5) & ((x+f.x)**2+(local_y+f.y)**2 <= 150**2)
            lit = on*w
            z = model(x+f.x, local_y+f.y)-reference
            gram[sl] = lit @ products
            rhs[sl] = (lit*z) @ plane
        gram = gram.reshape(-1, 3, 3)
        system = np.einsum("tia,tj,tk->ijak", gram, a, a, optimize=True).reshape(3*m, 3*m)
        diff = np.diff(a, axis=0)
        system += np.kron(np.diag([1., 56., .6]), diff.T @ diff)*(.08*p["smooth"])
        system += np.diag(np.repeat([1e-10, 1e-5, 1e-5], m))
        active = np.repeat(bounds > 0, m)
        coef.ravel()[active] = np.linalg.solve(system[np.ix_(active, active)],
                                              (rhs.T @ a).ravel()[active])
        unconstrained = coef.copy()
        np.clip(coef, -bounds[:, None], bounds[:, None], out=coef)
        for end, side in ((0, 1), (-1, -2)):
            margin = bounds-abs(coef[:, end])
            coef[:, side] = np.clip(coef[:, side], -margin, margin)
        f.limited = bool(np.any(coef != unconstrained))
    return basis @ coef.T, np.column_stack((f.start+f.duration*u, y, a @ coef.T))


def run(c, progress=None, cancel=None):
    """按 SCAN_API.md 返回全片规划。数组的前三维依次为访问场、行、列。"""
    if cancel and cancel():
        raise InterruptedError
    if progress:
        progress(0., "拟合晶圆面形与规划场序")
    p = options(c)
    model = surface(p)
    ref = {"center": float(model(0, 0)), "zero": 0., "manual": p["origin"]}[p["datum"]]
    # 在多项式常数项上扣除基准，保留小于绝对高度舍入间隔的面形变化。
    relative = Surface(model.coeff.copy())
    relative.coeff[0, 0] -= ref
    offsets, weights = illumination(p)
    fs = route(p, float(c.get("mag", 4)), cancel)
    rows = p["mesh"]
    lx, ly = np.meshgrid(np.arange(-12., 13., 2.), ((np.arange(rows)+.5)/rows-.5)*33)
    x = np.array([f.x+lx for f in fs])
    y = np.array([f.y+ly for f in fs])
    valid = x*x+y*y <= 150**2
    height = np.where(valid, model(x, y), np.nan)
    deviation = relative(x, y) if ref else height
    nce = np.full((*x.shape, len(weights)), np.nan)
    time = np.full_like(nce, np.nan)
    ma, msd = np.full_like(x, np.nan), np.full_like(x, np.nan)
    trajectory = []
    anchor = int(np.argmax(weights))
    slit_y = p["sag"]*(lx[..., None]/13)**2+offsets
    for i, f in enumerate(fs):
        if cancel and cancel():
            raise InterruptedError
        curve, path = _fit(f, p, relative, 0., offsets, weights, cancel)
        trajectory.append(path)
        # 对同一个固定晶圆点，逐缝内样本反解曝光时刻。反扫仍按缝内 +Y 排序。
        use = valid[i]
        dy = slit_y[use]
        u = (ly[use, None]-dy-f.entry)/(f.exit-f.entry)
        time[i, use] = f.start+f.duration*u
        z, sx, sy = np.moveaxis(_evaluate(curve, u), -1, 0)
        compensation = z+sx*lx[use, None]+sy*dy
        nce[i, use] = deviation[i, use, None]-compensation
        # 同一点的高度不随曝光时刻改变，直接统计补偿变化。
        delta = compensation-compensation[:, anchor, None]
        mean = np.sum(delta*weights, axis=-1)
        ma[i, use] = nce[i, use, anchor]-mean
        if np.count_nonzero(weights) > 1:
            variance = np.sum(weights*(delta-mean[:, None])**2, axis=-1)
            msd[i, use] = np.sqrt(variance)
        if progress and i+1 < len(fs):
            progress((i+1)/len(fs), f"几何 ETC · 第 {i+1} / {len(fs)} 场")
    result = dict(fields=fs, settings=p, x=x, y=y, valid=valid, height=height,
                  nce=nce, time=time, ma=ma, msd=msd, weights=weights,
                  pos=offsets*2/p["slit"], reference=ref, total=fs[-1].end,
                  trajectory=trajectory, model=model)
    if p.get("grid"):
        from wafer_inputs import grid_offsets
        result["grid_dx"], result["grid_dy"] = grid_offsets(
            p["grid"], np.array([f.x for f in fs]), np.array([f.y for f in fs]))
    if cancel and cancel():
        raise InterruptedError
    summary = (f"扫描规划已完成，共 {len(fs)} 场，片内 {valid.sum()} 点，"
               f"限幅 {sum(f.limited for f in fs)} 场，总时长 {fs[-1].end:.3f} ms")
    _log.info("%s，面形拟合 RMS %.6g nm，方阵回退 %s", summary, model.rms, model.square)
    if progress:
        progress(1., summary)
    return result

