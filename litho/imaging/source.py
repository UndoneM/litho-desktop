"""照明方向用无量纲 σ 表示。权重为非相干强度，未标定通量。"""
import csv
import math
import numpy as np
from scipy.special import roots_legendre

import litho.imaging.nxe3400 as nxe3400


def _disk(inner, outer, n, m):
    """在 r² 上用 Gauss-Legendre 求积，方位角周期梯形求积，逐环错位。"""
    if outer == 0:
        return np.array([[0., 0., 1.]])
    nodes, weights = roots_legendre(n)
    r = outer*np.sqrt((inner/outer)**2 + (1-(inner/outer)**2)*(nodes+1)/2)

    angle = (np.arange(m) + (np.arange(n)[:, None] % 2)*.5)*(2*np.pi/m)
    x = r[:, None]*np.cos(angle)
    y = r[:, None]*np.sin(angle)
    return np.column_stack((x.ravel(), y.ravel(), np.repeat(weights/(2*m), m)))


def _golden(count, inner, outer):
    j = np.arange(count)
    r = np.sqrt(inner**2+(outer**2-inner**2)*(j+.5)/count)
    angle = j*np.pi*(3-np.sqrt(5))
    return np.column_stack((r*np.cos(angle), r*np.sin(angle), np.ones(count)))


def _checked(points):
    try:
        p = np.array(points, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("每个方向需要三个数值 x、y、强度") from exc
    if not p.size or p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("请提供至少一个方向，每行 x、y、强度")
    if not np.isfinite(p).all() or np.any(p[:, 2] < 0):
        raise ValueError("坐标和强度须为有限数，且强度不能为负")
    if np.any(np.hypot(*p[:, :2].T) > 1+1e-12):
        raise ValueError("照明方向超出单位瞳")
    p = p[p[:, 2] > 0]
    if not len(p):
        raise ValueError("照明总强度必须大于零")
    return p



MODES = {"disk": "圆盘", "ring": "环形", "x": "双极 X", "y": "双极 Y",
         "quad": "轴向四极 ＋", "quad45": "对角四极 ×", "point": "轴上点",
         "custom": "自定义 / 复眼"}
NXE_MODES = nxe3400.MODES
MODES.update({key: f"3400B · {name}" for key, name in sorted(NXE_MODES.items())})
DEFAULTS = dict(outer=.8, inner=.45, pole=.65, radius=.18, source_count=21)


def _number(c, key):
    try:
        value = float(c.get(key, DEFAULTS[key]))
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    if key == "source_count":
        if not 1 <= value <= 65536 or not value.is_integer():
            raise ValueError("目标点数应为 1 至 65536 的整数")
        return int(value)
    if not 0 <= value <= 1:
        raise ValueError(f"{key} 应在 0 到 1 之间")
    return value


def samples(c):
    """返回 (sx, sy, w)。目标点数向对称求积规则取整，自定义源逐行保留正权点。"""
    mode = c.get("source", "disk")
    if mode == "point":
        return np.array([[0., 0., 1.]])
    if mode == "custom":
        p = _checked(c.get("source_points", []))
    else:
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError(f"未知照明类型 {mode}")
        count = _number(c, "source_count")
        if mode in NXE_MODES:
            return _checked(nxe3400.samples(mode, count))
        if mode in ("disk", "ring"):
            radius = _number(c, "outer")
            inner = _number(c, "inner") if mode == "ring" else 0.
            if inner >= radius:
                raise ValueError("外径参数须大于内径参数且大于零")
            centers = np.zeros((1, 2))
        else:
            inner = 0.
            radius = _number(c, "radius")
            pole = _number(c, "pole")
            if radius+pole > 1+1e-14:
                raise ValueError("极心距与光斑半径之和不能超过 1")
            centers = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
            if mode == "x":
                centers = centers[:2]
            elif mode == "y":
                centers = centers[2:]
            elif mode == "quad45":
                centers = centers @ np.array([[1., 1.], [-1., 1.]])/np.sqrt(2)
            centers = np.zeros((1, 2)) if pole == 0 else centers*pole
        budget = count/len(centers)
        n = max(1, round(math.sqrt(budget/4)))
        m = 4*max(1, round(budget/(4*n)))
        offsets = _disk(inner, radius, n, m)
        p = np.tile(offsets, (len(centers), 1))
        p[:, :2] += np.repeat(centers, len(offsets), axis=0)
    p[:, 2] /= p[:, 2].max()
    p[:, 2] /= p[:, 2].sum()
    return p[p[:, 2] > 0]


def facets(kind="常规"):
    """光源优化 的 253 个等面积黄金角方向，非实测分面。"""
    p = _golden(253, .2, .9)
    x, y = p[:, :2].T
    r = np.hypot(x, y)
    a = abs((np.degrees(np.arctan2(y, x))+45) % 90-45)
    masks = {"常规": r > 0, "环形": r >= .65, "低 σ": r <= .65,
             "双极 X": abs(x) >= abs(y), "双极 Y": abs(y) >= abs(x),
             "轴向四极": a <= 22.5, "对角四极": a >= 22.5}
    return p[masks[kind]]


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.reader(stream), 1):
            if not row or row[0].strip().startswith("#"):
                continue
            if not rows and row[0].strip().lower() in ("x", "sx"):
                continue
            if len(row) != 3:
                raise ValueError(f"第 {i} 行应为 x,y,w")
            try:
                rows.append(list(map(float, row)))
            except ValueError as exc:
                raise ValueError(f"第 {i} 行数值无效") from exc
    return _checked(rows)


def from_array(values):
    """正方形强度图，行朝 +Y，瞳外裁去。"""
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size:
        raise ValueError("请使用非空正方形强度图")
    if not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("像素强度必须有限且非负")
    t = (np.arange(len(a))-(len(a)-1)/2)*2/len(a)
    j, i = np.nonzero((a > 0) & (t[:, None]**2+t**2 <= 1))
    return _checked(np.column_stack((t[i], t[j], a[j, i])))

