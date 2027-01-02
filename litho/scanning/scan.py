"""扫描曝光 晶圆侧几何规划。长度 mm，时间 ms，高度 nm，斜率 nm/mm = μrad。

run(c) 从 c['scan12c'] 读取独立参数，返回场序、扫描样条和片内点阵。
合成台面与光学修正分开保存。规划按 17×65 求解，成像在 13×19 上重采样。
"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, comb, sqrt
import logging
from copy import deepcopy
import re

import numpy as np
from litho.core import precision
from litho.imaging.slit_profile import column_weights, parse_weights, validate_map


_log = logging.getLogger(__name__)

ROWS = {"96": (6, 8, 10, 12, 12, 12, 12, 10, 8, 6),
        "shift": (8, 10, 12, 12, 12, 12, 12, 10, 8),
        "87": (7, 9, 11, 11, 11, 11, 11, 9, 7), "single": (1,)}
SCHEMES = {"0":"① 对照 · 不加补偿", "1":"② 仅双台", "2":"③ 双台＋静态五镜",
           "3":"④ 双台＋动态五镜", "4":"⑤ 双台＋动态五镜＋变形镜"}
DEFAULTS = dict(scheme="1", share_z=15., xyz_method="direct", mirror_gain=10., mirror_stroke=10.,
                mirror_rate=2., dm_rate=30., dm_gain=.15, mirror_reg=8.,
                extent="96", route="dp", edge="clip", mesh=19, speed=500., command_hz=10000,
                wait=6., pre=1., post=1., segment_mm=4., slit=2.5, sag=1., vmax=1200.,
                aw=50., am=200., jerk=30000., mode="plane", smooth=1.5,
                z_limit=1e8, x_limit=10000., y_limit=10000.,
                profile="gauss", samples=5, weights="", sub=1,
                surface="matrix", degree=4, bow=25., matrix="", xyz="",
                poly="0,0,3\n1,0,8\n0,1,-5\n2,0,32\n1,1,-18\n0,2,14\n2,1,9\n3,3,-12",
                datum="center", origin=1000.)
RANGES = dict(share_z=(0,100), mirror_gain=(0,1000), mirror_stroke=(0,100), mirror_rate=(0,200),
              dm_rate=(0,1000), dm_gain=(0,2), mirror_reg=(.001,10000),
              mesh=(2, 101), speed=(10, 2000), command_hz=(10, 1_000_000), wait=(0, 100), pre=(0, 10),
              post=(0, 10), segment_mm=(.5, 40.), slit=(.2, 8), sag=(0, 6), vmax=(100, 5000),
              aw=(1, 500), am=(1, 2000), jerk=(100, 1000000), smooth=(0, 20),
              z_limit=(0, 1e8), x_limit=(0, 1e5), y_limit=(0, 1e5),
              samples=(1, 41), degree=(2, 6), bow=(-300, 300), origin=(-1e8, 1e8))
CHOICES = dict(scheme=tuple(SCHEMES), xyz_method=("direct","fit"), extent=(*ROWS, "custom"), route=("dp", "alternate", "up", "nn"),
               edge=("clip", "full"), mode=("plane", "z", "off"),
               profile=("gauss", "flat", "trap", "custom"), sub=(1, 3, 6),
               surface=("matrix", "poly", "xyz", "flat"), datum=("center", "zero", "manual"))


def options(c):
    raw = c.get("scan12c", {})
    p = DEFAULTS | raw
    if ("xyz_method" not in raw and "scheme" not in raw and raw.get("surface")=="xyz"
            and "mesh" in raw and "degree" in raw):
        p["xyz_method"]="fit"  # V1.5 保存的完整扫描工程采用全局拟合。
    if p["mode"] == "off":
        if "scheme" not in raw:
            p["scheme"] = "0"
        p["mode"] = "plane"
    # 旧工程 mesh 仅用于兼容载入，两个网格固定独立。
    p["mesh"] = 19
    for key, (low, high) in RANGES.items():
        v = p[key]
        if not isinstance(v, (int, float)) or not low <= v <= high or (
                isinstance(DEFAULTS[key], int) and int(v) != v):
            raise ValueError(f"{key} 需要在 {low:g} 至 {high:g} 之间")
        p[key] = type(DEFAULTS[key])(v)
    for key, choices in CHOICES.items():
        if p[key] not in choices:
            raise ValueError(f"{key} 选项无效")
    if type(p.get("slit_map_on", False)) is not bool:
        raise ValueError("slit_map_on 须为布尔值")
    if p.get("slit_map_on", False):
        validate_map(p.get("slit_map"), p["samples"])
    if p.get("objective_matrix") is not None:
        from litho.scanning.objective_matrix import validate
        validate(p["objective_matrix"])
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


# 单项缓存只持有不可变输入和已完成的模型，不持有任务回调。
_last_surface = None


def _scatter(p, cancel, progress):
    global _last_surface
    from litho.scanning.wafer_inputs import xyz_array, xyz_count, _XYZ_CACHE_LIMIT
    import litho.scanning.scatter_surface as scatter_surface
    value = p["xyz"]
    method, degree = p.get("xyz_method", "direct"), p["degree"]
    key = None
    if isinstance(value, dict):
        count = xyz_count(value)
        if count <= _XYZ_CACHE_LIMIT:
            key = (value["data"], count, method, degree)
    cached = _last_surface
    if key is not None and cached is not None and cached[0] == key:
        _check(cancel)
        if progress:
            progress(1., "散点面形就绪")
        _check(cancel)
        return cached[1].for_task(cancel)
    data = xyz_array(value)
    model = scatter_surface.build(data, method, degree, cancel=cancel, progress=progress)
    if key is not None:
        _last_surface = key, model.for_task(None)
    return model


def surface(p, cancel=None, progress=None):
    """片内等权最小二乘。矩阵片内秩不足时按网页改用完整方阵范围。"""
    kind = p["surface"]
    if kind == "xyz":
        return _scatter(p, cancel, progress)
    model = Surface(np.zeros((7, 7)))
    a = model.coeff
    if kind == "poly":
        for i, j, v in _table(p["poly"], 3):
            if min(i, j) < 0 or i+j > 6 or int(i) != i or int(j) != j or abs(v) > 1e8:
                raise ValueError("多项式指数须为非负整数，总阶 ≤ 6，系数限 ±10⁸ nm")
            a[int(i), int(j)] += v
    elif kind == "matrix":
        if p["matrix"].strip():
            data = _table(p[kind])
            ny, nx = data.shape
            if min(nx, ny) < 2 or max(nx, ny) > 201 or abs(data).max() > 500:
                raise ValueError("高度矩阵需 2 至 201 行和列，高度在 ±500 nm 内")
            u, v = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(1, -1, ny))
            u, v, z = u.ravel(), v.ravel(), data.ravel()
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
                if use.all():
                    raise ValueError("片内测点不足或分布退化，无法拟合，请降阶或增加测点")
                model.square = True
                use[:] = True
            a[tuple(np.array(terms).T)] = coeff
            a[0, 0] += baseline
            model.count = int(use.sum())
            model.rms = float(np.sqrt(np.mean((design @ coeff-centered)**2)))
        a[2, 0] += p["bow"]
        a[0, 2] += p["bow"]
    model.coeff = a[:np.flatnonzero(a.any(axis=1)).max(initial=0)+1,
                    :np.flatnonzero(a.any(axis=0)).max(initial=0)+1]
    return model


def illumination(p, x_mm=None):
    """按 −Y 到 +Y 返回采样偏移及权重。省略场内 X 时取中心列。"""
    n, sub = p["samples"], p["sub"]
    offsets = (2*np.arange(n*sub)+1-n*sub)/(n*sub)*(p["slit"]/2)
    if p.get("slit_map_on", False):
        w = column_weights(p, [0.] if x_mm is None else x_mm)
        return offsets, w[0] if x_mm is None else w
    h = (2*np.arange(n)+1-n)/n
    if p["profile"] == "custom":
        w = np.asarray(parse_weights(p["weights"], n), float)
        w /= w.max()
    elif p["profile"] == "gauss":
        w = np.exp(-2*h*h)
    elif p["profile"] == "trap":
        w = np.minimum(1, 2-2*abs(h))
    else:
        w = np.ones(n)
    weights = np.repeat(w/w.sum()/sub, sub)
    if x_mm is not None:
        weights = np.broadcast_to(weights, (len(x_mm), len(weights))).copy()
    return offsets, weights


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


@lru_cache(32)
def _basis(k):
    """六次均匀 B 样条的局部升幂系数，等价于 C5 的六次截断幂展开。"""
    powers = np.zeros((7, 7))
    for d in range(7):
        for i in range(7):
            powers[d, i] = comb(6, d)*sum(
                (-1)**j*comb(7, j)*(i-j)**(6-d) for j in range(i+1))/720
    basis = np.zeros((k, 7, k+6))
    for j in range(k):
        basis[j, :, j:j+7] = powers[:, ::-1]
    return basis


def _continuation(k, u, weights):
    """以有剂量时刻附近的控制点拟合，向扫描两端延续末端控制多边形斜率。

    等距六次基第 i 列的 Greville 坐标是 i-2.5（单位为单段）。
    延伸最外侧相邻控制点的一阶差分，因而不会在无观测的缓冲区
    拟合无约束高次曲线。全程共用同一基，分段点仍为 C5。
    """
    if u.size:
        live = np.broadcast_to(weights > 0, u.shape)
        support = u[live]
    else:
        support = np.empty(0)
    lo, hi = (float(support.min()), float(support.max())) if support.size else (0., 1.)
    left = max(0, int(np.floor(k*lo + 2.5)))
    right = min(k+5, int(np.ceil(k*hi + 2.5)))
    right = max(right, left+1)
    count = right-left+1
    extension = np.zeros((k+6, count))
    extension[left:right+1] = np.eye(count)
    d = np.arange(left, 0, -1)
    extension[:left, 0], extension[:left, 1] = 1+d, -d
    d = np.arange(1, k+6-right)
    extension[right+1:, -1], extension[right+1:, -2] = 1+d, -d
    return extension


def _evaluate(curves, u):
    t = np.clip(u*len(curves), 0, len(curves))
    segment = np.minimum(t.astype(int), len(curves)-1)
    r = (t-segment)[..., None]
    curves = curves.astype(np.result_type(curves, r), copy=False)
    value = np.take(curves[:, 6], segment, axis=0)
    for i in range(5, -1, -1):
        value *= r
        value += np.take(curves[:, i], segment, axis=0)
    return value


def _stage_commands(path, fraction, mag):
    """WS/RS 调焦调平的指令增量。Z 指令向上，P 绕 X、R 绕 Y。"""
    z, sx, sy = path[:,2:].T
    w, r = 1.-fraction, fraction*mag
    return np.column_stack((-w*z,-w*sy,w*sx,mag*r*z,r*sy,-r*sx))


def _axes(grid):
    if grid == "plan":
        return np.arange(-8, 9)*1.5, np.arange(-32, 33)*.5
    if grid == "exposure":
        return np.arange(-6, 7)*2., np.arange(-9, 10)*(33./19)
    raise ValueError("未知点阵，须为 plan 或 exposure")


def _check(cancel):
    if cancel and cancel():
        raise InterruptedError("扫描已取消")


def _fit(f, p, x, h, u, target, weights, cancel, designs=None, *, ratio=1.):
    """每个晶圆点按曝光时刻、狭缝权重直接进入六次样条的加权最小二乘。"""
    length = abs(f.exit-f.entry)
    k = max(1, ceil(length/p["segment_mm"]))
    n = k*ceil(max(64, f.duration*.96, length*3)/k)
    times = np.linspace(0, 1, n+1)
    y = f.entry+(f.exit-f.entry)*times
    raw = _basis(k)
    extension = _continuation(k, u, weights)
    basis = raw @ extension
    m = basis.shape[-1]
    bounds = np.array([p["z_limit"], p["x_limit"], p["y_limit"]])
    if p["scheme"] == "0":
        bounds[:] = 0
    if p["mode"] == "z":
        bounds[1:] = 0
    coef = np.zeros((3, m))
    if bounds.any() and x.size:
        # 控制多边形二阶差分抑制曲率，直线延续不会产生额外惩罚。
        diff = np.diff(np.eye(m), n=2, axis=0)
        # 边界缺少外侧观测，保留末端曲率约束，即使内部平滑设为 0。
        # 两端斜率仍由测量得到。对任意平面这一项恒为零。
        end_rows = np.minimum(np.arange(len(diff)), np.arange(len(diff))[::-1]) < 3
        strengths = np.maximum(.08*p["smooth"], .12*end_rows)
        system = np.kron(np.diag([1., 56., .6]), diff.T @ (strengths[:,None]*diff))
        # 将只用于防奇异的微弱先验放在实测最佳平面上。对斜坡不向零位
        # 拉回，尤其是在很短的边缘场和没有设置平滑时。
        ridge = np.repeat([1e-7, 1e-5, 1e-5], m)
        system += np.diag(ridge)
        rhs = np.zeros(3*m)
        root = np.sqrt(weights) if weights.ndim == 1 else None
        # 缝内子采样最多 246 点，按空间点分块，限制临时设计阵的内存。
        chunk = max(1, 16384//weights.shape[-1])
        for first in range(0, len(x), chunk):
            _check(cancel)
            sl = slice(first, first+chunk)
            w = root if root is not None else np.sqrt(weights[sl])
            # 同次规划的完整场仅方向不同。只缓存单块设计阵，避免大子采样常驻。
            key = (f.entry, f.exit, k, m, ratio)
            cached = designs.get(key) if designs is not None and len(x) <= chunk else None
            if cached is None:
                v = _evaluate(basis, u[sl])*w[..., None]
                design = np.concatenate((v, v*x[sl, None, None], v*h[sl,:,None]), axis=2)
                if ratio != 1:
                    # 在 sqrt(w) 空间中分开每个晶圆点的均值和零均值分量。
                    # 只缩放后者，避免在旧样本平方和上再次叠加一次 MSD²。
                    mean = np.sum(design*w[...,None],axis=1,keepdims=True)
                    design += (np.sqrt(ratio)-1.)*(design-mean*w[...,None])
                design = design.reshape(-1, 3*m)
                gram = design.T @ design
                if designs is not None and len(x) <= chunk and len(designs) < 4 and design.nbytes <= 12<<20:
                    designs[key] = design, gram
            else:
                design, gram = cached
            system += gram
            rhs_target = target[sl]*w
            if ratio != 1:
                ave = np.sum(rhs_target*w,axis=1,keepdims=True)
                rhs_target += (np.sqrt(ratio)-1.)*(rhs_target-ave*w)
            rhs += np.einsum("ij,i->j",design,rhs_target.ravel())
        # 斜坡解析解 Z=a+b·y_scan, Sx=c, Sy=b。岭项以实测平面为基准，
        # 减小平滑为零时欠约束边缘控制点的漂移。
        physical_y = f.entry+(f.exit-f.entry)*u+h
        # 各缝位置对应同一片上点，均值消除扫向换算中最后一位的舍入差。
        xy = np.column_stack((x, np.round(physical_y.mean(axis=1), 11)))
        w0 = np.broadcast_to(weights, target.shape)
        support = w0.sum(axis=1)
        origin = np.average(xy, weights=support, axis=0)
        coords = np.column_stack((np.ones(x.size), xy-origin))
        plane = np.linalg.lstsq(coords*np.sqrt(support[:,None]),
                    np.sum(target*w0,axis=1)/np.sqrt(support),rcond=1e-11)[0]
        plane[0] -= plane[1:] @ origin
        # 退化成一行或一列时没有横向基线，保持不可辨识的对应倾角为零。
        bounds[1:][np.ptp(xy, axis=0) < 1e-9] = 0.
        grid = np.arange(k+6)-2.5
        center = np.flatnonzero((extension == 1).any(axis=1))
        ys = f.entry+(f.exit-f.entry)*grid[center]/k
        anchor = np.repeat(plane[:,None], m, axis=1)
        anchor[0] += plane[2]*ys
        rhs += ridge*anchor.ravel()
        active = np.repeat(bounds > 0, m)
        if active.any():
            coef.ravel()[active] = np.linalg.solve(system[np.ix_(active, active)], rhs[active])
    controls = extension @ coef.T
    # 先外拓再施加控制点行程限幅。非负单位分解使段内轨迹满足同一限幅。
    clipped = np.clip(controls, -bounds, bounds)
    f.limited = bool(np.any(controls != clipped))
    curves = raw @ clipped
    return curves, np.column_stack((f.start+f.duration*times, y, _evaluate(curves, times)))


def _dispatch(etc, residual, column, u, path, weights, cancel):
    """将每个曝光样本的剂量按线性插值权重分到相邻的两个物镜时间节点。"""
    if not len(column):  # 场与晶圆相交，但没有网格点落在片内。
        return np.zeros((len(path), etc.sensitivity.shape[-1]))
    n = len(path)-1
    nx, nt = etc.wave.shape[:2]
    stride = nx*nt
    size = len(path)*stride
    t = np.clip(u*n,0,n)
    i = np.minimum(t.astype(int),n-1)
    r = t-i
    idx = (i*stride + column[:, None]*nt + np.arange(nt)).ravel()
    def deposit(field):
        return (np.bincount(idx, ((1-r)*field).ravel(), minlength=size)
                + np.bincount(idx+stride, (r*field).ravel(), minlength=size)).reshape(
                    len(path), nx, nt)
    lit = deposit(weights)
    err = deposit(weights*residual)
    np.divide(err, lit, where=lit>0, out=err)
    return etc.solve(err, lit, (path[-1,0]-path[0,0])/n, cancel=cancel)


def _dynamic_z4(etc, commands, column, u):
    n = len(commands)-1
    t = np.clip(u*n,0,n)
    i = np.minimum(t.astype(int), n-1)
    r = t-i
    # 先把每个时刻的指令映射到瞳面，避免物化 点×样本×64×46 的张量。
    g = etc.sensitivity[:,:,3,:]
    s = np.arange(0,len(g[0]))
    if len(commands)*g.shape[0]*len(s) <= 2000000:
        a = np.einsum("tk,xsk->txs", commands,g)
        return a[i,column[:,None],s]*(1-r) + a[i+1,column[:,None],s]*r
    out = np.empty_like(t)
    for k in range(len(g)):
        use = column==k
        v = np.einsum("tk,sk->ts", commands,g[k])
        out[use]=v[i[use],s]*(1-r[use])+v[i[use]+1,s]*r[use]
    return out


def rcwa_settings(c):
    """规划、曝光和配置报告共用求解参数，旧工程按统一默认值比较。"""
    return {k: c.get(k, v) for k, v in precision.defaults().items() if k.startswith("rcwa_")}


def _signature(c,p):
    # 几何规划只依赖扫描和追迹输入。成像规划还依赖版图、源、掩模、剂量与胶等。
    keys = ("mag na focus scan_tilt aberration_on coeff field_coeff arc_delta scan_count "
            "drift_x drift_y wavelength trace_on dynamic_jacobian precision_mode mirror_pose").split()
    if c.get("image_etc_on"):
        # 焦面/剂量搜索、SMO 参数与曝光量化步长不参与固定剂量的局部查表。
        keys += ("image_etc_on image_etc_span image_etc_steps image_cd_weight image_epe_weight "
                 "image_focus_weight image_msd_weight pattern size n cd gap length count layout mask_reference "
                 "dose target polarization source source_points source_count outer inner pole radius "
                 "mask3d_on mask_height angle mask_axis jitter_on jitter apo_on apo_edge pupil_on "
                 "pupil_map flare_on flare flare_sigma oob_on oob resist_on blur threshold contrast "
                 "stochastic_on absorption seed compute_backend em_on absorber_n absorber_k "
                 "jones_on jones_map source_jones tmm_on tuned_coatings ml_pairs ml_layers ml_substrate").split()
    inputs = {k:c.get(k) for k in keys}
    if c.get("image_etc_on") and c.get("em_on"):
        inputs.update({k:v for k,v in rcwa_settings(c).items() if k != "rcwa_workers"})
    if c.get("image_etc_on"):
        inputs.update({k:c.get(k, v) for k,v in precision.defaults().items()
                       if k.startswith(("edge_", "defect_")) or k == "dynamic_coating"})
    def freeze(value):
        if isinstance(value,dict):return {k:freeze(v) for k,v in value.items()}
        if isinstance(value,np.ndarray):return freeze(value.tolist())
        if isinstance(value,(list,tuple)):return tuple(map(freeze,value))
        return value
    # 指令频率只决定导出时刻，不能改变 ETC 拟合或使已经求好的轨迹失效。
    params = {k:v for k,v in p.items() if k not in ("focus_step", "objective_matrix", "command_hz")}
    # 隐藏的另一种光强输入不参与规划，也不使已求解的轨迹失效。
    if p.get("slit_map_on", False):
        params.pop("profile", None)
        params.pop("weights", None)
    else:
        params.pop("slit_map_on", None)
        params.pop("slit_map", None)
    spec = p.get("objective_matrix")
    if spec is not None:
        # A fixed-size signature avoids freezing 191,360 Python numbers
        # on each attempt to reuse the plan. It owns no mutable data.
        from hashlib import sha256
        values = np.asarray(spec["values"], dtype="<f8", order="C")
        params["objective_matrix"] = (spec["units"], values.shape, sha256(values).hexdigest())
    return freeze((inputs, params))


def _stats(values, weights):
    # 相对最大权重点求矩，以保留大基准高度上的极小波动。
    if weights.ndim == 1:
        anchor = values[:, np.argmax(weights)]
    else:
        anchor = values[np.arange(len(values)), np.argmax(weights, axis=1)]
    delta = values-anchor[:,None]
    mean = np.sum(delta*weights, axis=1)
    if weights.ndim == 1 and np.count_nonzero(weights) <= 1:
        return anchor+mean, np.full_like(mean, np.nan)
    msd = np.sqrt(np.sum(weights*(delta-mean[:,None])**2,axis=1))
    if weights.ndim == 2:
        msd[np.count_nonzero(weights, axis=1) <= 1] = np.nan
    return anchor+mean,msd


@dataclass
class _Solution:
    curve: np.ndarray
    path: np.ndarray
    cmd: np.ndarray | None
    geom: np.ndarray
    effective: np.ndarray
    limited: bool


def run(c, progress=None, cancel=None, *, grid="plan", planned=None):
    """规划与曝光共用一组补偿指令。曝光点直接计算高度和曝光时刻，不插值残差图。"""
    _check(cancel)
    p = options(c)
    ax,ay = _axes(grid)
    signature = _signature(c,p)
    reuse = grid=="exposure"
    if reuse and (not planned or planned.get("grid")!="plan" or planned.get("_signature")!=signature):
        planned = run(c,(lambda v,msg:progress(.85*v,msg)) if progress else None,cancel)
        if progress:
            outer = progress
            progress = lambda v,msg:outer(.85+.15*v,msg)
    scheme = p["scheme"]
    title = SCHEMES[scheme]
    def report(frac, msg):
        _check(cancel)
        if progress:progress(frac,msg)
        _check(cancel)
    report(0.,f"{title} · "+("复用 17×65 规划，在 13×19 计算曝光时刻" if reuse
                             else "轨迹求解与 NCEz 统计 · 每场 17×65"))
    if reuse:
        model,ref,fs = (planned[k] for k in ("model","reference","fields"))
    else:
        model = surface(p,cancel,lambda v,msg:report(.02+.12*v,msg))
        if hasattr(model,"_cancel"):
            model._cancel=None  # 不让已完成的结果持有旧线程，曝光复用改用新任务的取消回调。
        ref = {"center":float(model(0,0)),"zero":0.,"manual":p["origin"]}[p["datum"]]
        report(.15,"规划场序和转场")
        fs = route(p,float(c.get("mag",4)),cancel)
    offsets, weights_by_x = illumination(p, ax)
    weights = weights_by_x[len(ax)//2].copy()
    mapped = p.get("slit_map_on", False)
    pos = offsets*2/p["slit"]
    lx,ly = np.meshgrid(ax,ay)
    x = np.array([f.x+lx for f in fs])
    y = np.array([f.y+ly for f in fs])
    valid = x*x+y*y<=150**2
    height = np.full_like(x,np.nan)
    report(.18,f"计算 {int(valid.sum()):,} 个片内点的高度")
    if model.coeff is None:
        height[valid] = model(x[valid],y[valid],cancel=cancel,
                              progress=lambda v,msg:report(.18+.10*v,msg))
    else:
        height[valid] = model(x[valid],y[valid])
    deviation = height-ref
    if ref and model.coeff is not None:
        rel = Surface(model.coeff.copy())
        rel.coeff[0,0] -= ref
        deviation[valid] = rel(x[valid],y[valid])
    na = float(c.get("na",.33))
    if not 0<na<=1:raise ValueError("NA 须大于零且不超过 1")
    from litho.scanning import etc_optics
    factor = etc_optics.z4_focus_scale(na)
    etc = None
    image_on = c.get("image_etc_on", False)
    if int(scheme)>=2:
        from litho.scanning.objective_matrix import describe
        spec = p.get("objective_matrix")
        source = "追迹动态 Jacobian" if spec is None and c.get("dynamic_jacobian") else describe(spec)
        action = "复用静态指令，计算曝光列响应" if reuse else "计算五镜静态修正"
        report(.29, f"{title} · {source} · {action}")
        # 静态五镜始终拟合原始 13 列。签名匹配时复用该指令，按曝光列重算响应。
        static_weights = weights
        if mapped:
            static_weights = weights_by_x if reuse else column_weights(p, _axes("exposure")[0])
        static = planned["etc"].static if reuse else None
        etc = etc_optics.prepare(c,p,ax,pos,static_weights,cancel=cancel,static=static)
        wave = etc.wave
    else:
        wave = etc_optics._wave(c,ax,pos,cancel=cancel)
    setting = float(c.get("focus",0))
    # 正离焦朝物镜。Z4 只改变光学离焦，不改变双台指令到几何 NCEz 的换算。
    slit_shift = pos*float(c.get("scan_tilt",0)) + factor*wave[...,3]
    correction = setting + slit_shift
    if not np.isfinite(correction).all():raise ValueError("曝光离焦或 Z4 非有限")
    objective = None
    start = .30
    if image_on and not reuse:
        from litho.scanning.image_etc import Objective
        center = len(ax)//2
        offset = weights @ slit_shift[center]
        objective = Objective(c,wave[center],offset,weights,
                              lambda v,msg:report(.30+.20*v,msg),cancel,
                              static=etc.static if etc is not None else None)
        start = .50
    nce = np.full((*x.shape,len(weights)),np.nan)
    time = np.full_like(nce,np.nan)
    ma,msd,focus_ma,focus_msd = (np.full_like(x,np.nan) for _ in range(4))
    trajectory,curves,commands = [],[],[]
    designs = {}
    slit_y = p["sag"]*(lx[...,None]/13)**2+offsets
    for i,f in enumerate(fs):
        _check(cancel)
        use = valid[i]
        column = np.nonzero(use)[1]
        # 仅展开当前场片内点。正反扫改变时刻，不改变缝内样本或场内列号。
        point_weights = weights_by_x[column] if mapped else weights
        dy = slit_y[use]
        u = (ly[use,None]-dy-f.entry)/(f.exit-f.entry)
        time[i,use] = f.start+f.duration*u
        optical = correction[column]
        dz = deviation[i,use,None]
        local_x = lx[use]

        def solve(goal=None, *, ratio=1., mirror_seed=None):
            # 保留原几何解。所有候选应用同一行程、速率和外拓约束后评分。
            if reuse:
                curve,path,cmd = (planned[k][i] for k in ("curves","trajectory","commands"))
            else:
                if goal is None:
                    target = dz + (optical if etc is not None else np.zeros_like(u))
                else:
                    target = dz + optical - goal
                if mirror_seed is not None:
                    target = target + factor*_dynamic_z4(etc,mirror_seed,column,u)
                curve,path = _fit(f,p,local_x,dy,u,target,point_weights,cancel,
                                  designs if use.all() else None,ratio=ratio)
                cmd = None
            z,sx,sy = np.moveaxis(_evaluate(curve,u),-1,0)
            geom = dz-(z+sx*local_x[:,None]+sy*dy)
            effective = geom+optical
            if int(scheme)>=3:
                if mirror_seed is not None:
                    from .moment_mirrors import refine
                    cmd = refine(etc,mirror_seed,column,u,effective-goal,point_weights,
                                 (path[-1,0]-path[0,0])/(len(path)-1),1.,ratio,cancel)
                elif not reuse:
                    error = effective if goal is None else effective-goal
                    cmd = _dispatch(etc,error,column,u,path,point_weights,cancel)
                effective += factor*_dynamic_z4(etc,cmd,column,u)
            return _Solution(curve,path,cmd,geom,effective,f.limited)

        solution = solve()
        if objective is not None:
            goal = objective.target
            candidate = None
            extra = []
            if goal is not None and scheme != "0" and len(column):
                # 方案 2–4 的原拟合已含光学项，目标为零时不用重复求解。
                different = goal != 0 if etc is not None else np.any(optical != goal)
                if different:
                    candidate = solve(goal)
                if objective.msd_weight and np.any(np.count_nonzero(point_weights,axis=-1)>1):
                    ratio = objective.ratio
                    seed = candidate if candidate is not None else solution
                    if ratio!=1.:
                        seed = solve(goal,ratio=ratio)
                        extra.append(seed)
                    if int(scheme)>=3 and etc.dim:
                        # 用当前镜组响应回代台面，再按同一点完整过缝样本修正镜组。
                        extra.append(solve(goal,ratio=ratio,mirror_seed=seed.cmd))
            solution = objective.select(solution,candidate,point_weights,extra)
            f.limited = solution.limited
        trajectory.append(solution.path)
        curves.append(solution.curve)
        commands.append(solution.cmd)
        nce[i,use]=solution.geom
        ma[i,use],msd[i,use]=_stats(solution.geom,point_weights)
        focus_ma[i,use],focus_msd[i,use]=_stats(solution.effective,point_weights)
        report(start+(.99-start)*(i+1)/len(fs),f"{title} · 第 {i+1}/{len(fs)} 场 · {use.sum()} 个片内点")
    result = dict(fields=fs,settings=deepcopy(p),x=x,y=y,valid=valid,height=height,
                  nce=nce,time=time,ma=ma,msd=msd,weights=weights,weights_by_x=weights_by_x,pos=pos,
                  focus_ma=focus_ma,focus_msd=focus_msd,reference=ref,total=fs[-1].end,
                  trajectory=trajectory,curves=curves,model=model,commands=commands,etc=etc,
                  grid=grid,scheme=scheme,_signature=signature)
    result["stage_commands"] = (planned["stage_commands"] if reuse else [
        _stage_commands(path, p["share_z"]/100, float(c.get("mag",4.))) for path in trajectory])
    if reuse:
        result["planning"]=planned
    if image_on:
        result["image_etc"] = planned["image_etc"] if reuse else objective.result()
    if p.get("grid"):
        from litho.scanning.wafer_inputs import grid_offsets
        result["grid_dx"],result["grid_dy"]=grid_offsets(
            p["grid"],np.array([f.x for f in fs]),np.array([f.y for f in fs]))
    summary=(f"{title} · {len(ax)}×{len(ay)}，共 {len(fs)} 场，片内 {valid.sum()} 点，"
             f"限幅 {sum(f.limited for f in fs)} 场，总时长 {fs[-1].end:.3f} ms")
    if image_on:
        info = result["image_etc"]
        before,after = info["baseline"],info["optimized"]
        summary += (f" · 成像 ETC {info['changed_fields']} 场，规划估计损失 "
                    f"{before['loss']:.5g} → {after['loss']:.5g}，几何 NCE RMS "
                    f"{before['nce_rms_nm']:.5g} → {after['nce_rms_nm']:.5g} nm"
                    if info["valid"].any() else " · "+info["note"])
        if "sraf_peak" in info and info["valid"].any():
            summary += " · " + info["note"]
        if info.get("rcwa_report"):
            summary += " · " + info["rcwa_report"]
        if info["valid"].any():
            def change(key):
                return " → ".join(f"{row[key]:.5g}" if np.isfinite(row[key]) else "—"
                                  for row in (before,after))
            summary += f" · MA 的 RMS {change('ma_rms_nm')} nm · MSD 的 RMS {change('msd_rms_nm')} nm"
    _log.info("%s",summary)
    report(1.,summary)
    return result

