"""公开六镜结构的中心场零位镀膜 Jones 瞳，物理参考 NA 0.33。

较小 NA 取对应的实际光线，较大 NA 的归一化瞳映射到参考 NA 0.33。
默认周期按各镜主光线调谐，固定膜厚，不随光线、场点或位姿调整。
只积累偏振与镀膜复相位，几何 OPD 由成像器处理。
"""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from . import mirror_trace, multilayer
from .compute_backend import cached_response


_BLOCK = 4096
_NY, _NX = 321, 161
_PAD = 28
_REFERENCE_NA = .33
# pol_review/report.md 的主光线固定周期（nm），用于估算，非设备标定。
_PERIODS = (6.960, 6.970, 7.748, 7.143, 7.123, 6.944)


def _reflection(c, sine):
    """仅投影镜调谐。显式层表（含空表）与裸基底完全沿用原配置。"""
    if ("ml_layers" in c or c.get("ml_pairs", 40) == 0
            or not c.get("tuned_coatings", True)):
        return multilayer.reflection(c, sine)
    # multilayer 采用固定光学常数，膜厚仅以 d/λ 进入传播相位。
    # 用等效波长同比例缩放 Si、Mo 厚度，复用周期矩阵快速幂，不改掩模膜堆。
    wavelength = c.get("wavelength", 13.5)
    return np.stack([multilayer.reflection(c, u, wavelength=wavelength*(6.95/period))
                     for u, period in zip(sine, _PERIODS)], axis=1)


def _basis(d):
    """沿 +Z 到单位方向 d 的最小旋转，列为两支正交横向基。"""
    xy = d[:, :2]
    b = np.empty((len(d), 3, 2))
    b[:, :2] = np.eye(2) - xy[:, :, None]*xy[:, None, :]/(1+d[:, 2, None, None])
    b[:, 2] = -xy
    return b


def _trace(c, pupil):
    """在 NA 0.33 参考瞳上逐镜追迹，在三维空间传递两个正交入射态。"""
    point, d, _ = mirror_trace._launch(0., 0., pupil=pupil)
    rays = [d]
    for i in range(6):
        point, d, _, _ = mirror_trace._reflect(i, point, d, np.zeros(3), np.eye(3), None)
        rays.append(d)

    # 反射前后单位方向之和为两倍切向分量。
    rays = np.stack(rays)
    sine = .5*np.linalg.norm(rays[:-1]+rays[1:], axis=-1)
    rs, rp = _reflection(c, sine)
    field = _basis(rays[0])
    for incoming, outgoing, s_amp, p_amp in zip(rays[:-1], rays[1:], rs, rp):
        s = np.cross(incoming, outgoing)
        norm = np.linalg.norm(s, axis=1)
        # 法向时 rs=rp，任一横向 s 均可。
        normal = norm < 1e-14
        if normal.any():
            # 中间镜入射方向可能朝 -Z，选与光线最不平行的轴构造 s。
            ray = incoming[normal]
            axis = np.eye(3)[np.argmin(abs(ray), axis=1)]
            s[normal] = np.cross(ray, axis)
            s[normal] /= np.linalg.norm(s[normal], axis=1)[:, None]
            norm[normal] = 1
        s /= norm[:, None]
        # 两支 p 的镜面切向投影必须同向，故反射侧交换叉乘次序。
        pin = np.cross(s, incoming)
        pout = np.cross(outgoing, s)
        es = s_amp[:, None]*np.einsum("ki,kij->kj", s, field)
        ep = p_amp[:, None]*np.einsum("ki,kij->kj", pin, field)
        field = s[:, :, None]*es[:, None, :] + pout[:, :, None]*ep[:, None, :]
    return _basis(rays[-1]).transpose(0, 2, 1) @ field


def _reference_grid(tuned):
    """默认膜系的五次样条系数。用 y=sin(a)、x=cos(a)sin(b) 覆盖闭圆盘。

    两端 b=±π/2 天然镜像。跨越 a=±π/2 时反转 b，延拓后再预滤波，
    在圆周附近也不需要任何瞳外射线。沿入射角变化较快的 Y 向加密。
    """
    a = np.linspace(-np.pi/2, np.pi/2, _NY)[:, None]
    # 中心场关于 YZ 平面对称。X 反号时 J 变为 diag(-1,1) J diag(-1,1)，
    # 只追迹右半瞳，镜像时反转两项交叉偏振的符号。
    b = np.linspace(0, np.pi/2, _NX//2 + 1)
    x = np.cos(a)*np.sin(b)
    y = np.broadcast_to(np.sin(a), x.shape)
    pupil = np.column_stack((x.ravel(), y.ravel()))
    c = dict(tuned_coatings=tuned)
    grid = np.concatenate([_trace(c, pupil[i:i+_BLOCK])
                           for i in range(0, len(pupil), _BLOCK)])
    right = grid.reshape(_NY, len(b), 4)
    left = right[:, :0:-1]*np.array([1, -1, -1, 1])
    grid = np.concatenate((left, right), axis=1)
    grid = np.concatenate((grid[_PAD:0:-1, ::-1], grid, grid[-2:-2-_PAD:-1, ::-1]))
    return np.stack([spline_filter(g, order=5, output=complex, mode="mirror")
                     for g in grid.transpose(2, 0, 1)])


def _interpolate(coeff, pupil):
    x, y = pupil.T
    a = np.arcsin(y)
    b = np.arcsin(np.clip(x/np.cos(a), -1., 1.))
    coords = np.array([_PAD + (_NY-1)*(.5+a/np.pi), (_NX-1)*(.5+b/np.pi)])
    values = [map_coordinates(g, coords, order=5, mode="mirror", prefilter=False)
              for g in coeff]
    return np.stack(values, axis=-1).reshape(-1, 2, 2)


def _freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return type(value), value


def sample(c, x, y):
    """按有序归一化瞳坐标和膜系复用结果，限制追迹与 TMM 的临时数组。"""
    na = float(c.get("na", .33))
    if not 0 < na <= 1:
        raise ValueError("na 应在 (0, 1] 内")
    # 只对已验证的默认 Mo/Si 膜系使用固定密度插值。小批量和其他膜系
    # 直接分块计算，以免稀疏级次触发建表或漏掉自定义膜系的窄峰。
    # Optics 清场批量与各源级次数通常不同，按同一视野估算级次数，
    # 保证清场和成像使用同一种采样方法。独立调用则按输入点数判断。
    dense = x.size >= 512
    if "size" in c:
        dense = (np.pi*(float(c["size"])*na/13.5)**2 >= 512
                 or c.get("source_count", 0) >= 128
                 or (c.get("source") == "custom" and len(c.get("source_points", [])) >= 128))
    tuned = c.get("tuned_coatings", True)
    coeff = None
    if (dense and c.get("wavelength", 13.5) == 13.5 and c.get("ml_pairs", 40) == 40
            and "ml_layers" not in c and "ml_substrate" not in c):
        coeff = cached_response(("coating_pupil", "default_grid", tuned),
                                lambda: _reference_grid(tuned))
    else:
        coating = _freeze({k: c[k] for k in ("wavelength", "ml_layers", "ml_pairs",
                                             "ml_substrate") if k in c})
    result = np.empty((x.size, 2, 2), complex)
    for start in range(0, x.size, _BLOCK):
        block = slice(start, start + _BLOCK)
        # 以参考 NA 为单位缓存。小口径只取表的内圈，大口径使用整张参考表。
        pupil = np.column_stack((x[block], y[block])) / max(na, _REFERENCE_NA)
        # optics 允许瞳缘有微小舍入偏差，单位圆外沿径向取边界值。
        pupil /= np.maximum(1., np.hypot(*pupil.T))[:, None]
        if coeff is not None:
            result[block] = _interpolate(coeff, pupil)
        else:
            key = ("coating_pupil", tuned, coating, pupil.tobytes())
            result[block] = cached_response(key, lambda: _trace(c, pupil))
    return result
