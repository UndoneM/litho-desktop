"""像方 Jones 矢量场。掩模与投影瞳矩阵均按正交功率基 [出, 入] 排列。

各源仅将入射偏振态归一。无遮挡时也沿同一条光路计算零级功率，
由成像器连同源权重和标量瞳透过率统一定标，保留源间及级间的功率差。
"""
import numpy as np


def _incident(c, index):
    """每列是一个独立计强度的入射态，非偏振两列各占一半功率。"""
    states = c.get("source_jones", []) if c.get("jones_on", True) else None
    if states is not None and len(states):
        a = np.asarray(states[index], dtype=float)
        if a.shape != (2, 2) or not np.isfinite(a).all():
            raise ValueError("source_jones 每项应为有限的 [[Ex实,Ex虚],[Ey实,Ey虚]]")
        scale = np.max(np.abs(a))
        if scale == 0:
            raise ValueError("source_jones 的入射偏振不能为零")
        a = a / scale
        return (a[:, :1] + 1j*a[:, 1:]) / np.linalg.norm(a)

    pol = c.get("polarization", "unpolarized")
    if pol == "x":
        return np.array([[1.], [0.]])
    if pol == "y":
        return np.array([[0.], [1.]])
    if pol in ("unpolarized", "scalar"):
        return np.eye(2) / np.sqrt(2)
    raise ValueError(f"未知偏振方式 {pol!r}")


def _measured(table, x, y, na):
    """与标量瞳同向，行朝 +Y、列朝 +X。对实部、虚部双线性插值。"""
    a = np.asarray(table, dtype=float)
    if (a.ndim != 5 or a.shape[2:] != (2, 2, 2) or not a.size
            or not np.isfinite(a).all()):
        raise ValueError("jones_map 应为有限的 行×列×2×2×[实,虚] 数组")
    if not 0 < na <= 1:
        raise ValueError("na 应在 (0, 1] 内")

    def axis(t, size):
        pos = (np.clip(t/na, -1, 1) + 1) * ((size-1)/2)
        lo = pos.astype(np.intp)
        return lo, np.minimum(lo+1, size-1), (pos-lo)[:, None, None, None]

    i, ii, u = axis(x, a.shape[1])
    j, jj, v = axis(y, a.shape[0])
    top = (1-u)*a[j, i] + u*a[j, ii]
    bottom = (1-u)*a[jj, i] + u*a[jj, ii]
    val = (1-v)*top + v*bottom
    return val[..., 0] + 1j*val[..., 1]


def _measured_map(c):
    table = c.get("jones_map") if c.get("jones_on", True) else None
    return table if table is not None and len(table) else None


def _six_mirrors(c, x, y):
    """默认中心场零位，dynamic_coating 启用逐场逐姿态六镜 TMM。"""
    from .coating_pupil import sample

    return sample(c, x, y)


def vectors(c, x, y, z, index, mask_jones=None):
    """返回同源 K 个方向的 (3,K) 场或非偏振的 (6,K) 场。

    x,y,z 为像方方向余弦，index 按 source.samples 的正权点编号。
    可选 (K,2,2) 掩模矩阵先作用，再通过投影瞳。启用的实测图优先，
    可独立于 tmm_on 使用。jones_on=False 时忽略实测图及逐源偏振表。
    标量模式进入本矢量接口时按非偏振处理。
    """
    x, y, z = (np.asarray(t, dtype=float) for t in (x, y, z))
    if (x.ndim != 1 or x.shape != y.shape or x.shape != z.shape
            or not all(np.isfinite(t).all() for t in (x, y, z)) or np.any(z < 0)):
        raise ValueError("x、y、z 应为等长有限一维方向余弦，z 非负")

    field = _incident(c, index)[None, :, :]  # (方向, 偏振分量, 独立态)
    if mask_jones is not None:
        mask = np.asarray(mask_jones, dtype=complex)
        if mask.shape != (x.size, 2, 2) or not np.isfinite(mask).all():
            raise ValueError("mask_jones 应为有限的 K×2×2 复矩阵")
        field = mask @ field

    table = _measured_map(c)
    if table is not None:
        field = _measured(table, x, y, float(c.get("na", .33))) @ field
    elif c.get("tmm_on", False):
        field = _six_mirrors(c, x, y) @ field

    # optics._vectors 的最小旋转，直接作用于每个态的 (Ex,Ey)，不加余弦因子。
    ex, ey = field[:, 0, :].T, field[:, 1, :].T
    dot = x*ex + y*ey
    q = dot/(1+z)
    return np.stack((ex-x*q, ey-y*q, -dot), axis=-2).reshape(3*field.shape[-1], x.size)


def clear_power(c, x, y, z, index, mask_jones=None):
    """返回每个方向的无遮挡功率 (K,)。有反射掩模时传同源清场零级矩阵。"""
    field = vectors(c, x, y, z, index, mask_jones)
    return np.sum(np.abs(field)**2, axis=0)
