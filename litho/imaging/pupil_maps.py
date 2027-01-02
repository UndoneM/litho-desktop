"""单位瞳上的标量透过率与功率密度。数组 [y, x]，行向 +Y，列向 +X。"""
import numpy as np
from scipy.ndimage import gaussian_filter

from .optics import _pupil_factors, _pupil_parameters


def _grid(axis):
    axis = np.asarray(axis, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError("瞳坐标须为非空有限一维数组")
    r2 = axis**2
    return axis, r2[:, None] + r2 <= 1.


def apodization(c, axis):
    """amplitude 为合成振幅，intensity 为其平方。analytic 和 pupil 分别为
    解析切趾和实测表的独立强度，关闭或缺省的实测表在圆内为 1。圆外均为零。
    """
    axis, inside = _grid(axis)
    edge, pupil = _pupil_parameters(c)
    x, y = np.meshgrid(axis, axis, copy=False)
    analytic, measured = _pupil_factors(edge, pupil, x, y)
    analytic[~inside] = 0.
    if measured is None:
        measured = inside.astype(float)
    else:
        measured[~inside] = 0.
    amplitude = analytic * measured
    return dict(amplitude=amplitude, intensity=amplitude**2,
                analytic=analytic**2, pupil=measured**2)


def density(power, axis, sigma):
    """将圆内格点功率转为每单位归一化瞳面积的密度，积分为 sum() * 格距²。

    axis 等距递增。sigma 以瞳半径为单位，零表示仅换算面积。圆外不收发功率。
    """
    axis, inside = _grid(axis)
    power = np.asarray(power, dtype=float)
    if power.shape != inside.shape or not np.isfinite(power).all() or (power < 0).any():
        raise ValueError("功率须为与瞳坐标匹配的非负有限方阵")
    if axis.size < 2 or axis[-1] <= axis[0]:
        raise ValueError("瞳坐标须至少有两个递增格点")
    step = (axis[-1] - axis[0]) / (axis.size-1)
    if not np.allclose(np.diff(axis), step, rtol=1e-5, atol=0.):
        raise ValueError("瞳坐标须等距")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("高斯标准差须为非负有限数")
    if sigma == 0:
        return np.where(inside, power, 0.) / step**2

    width = sigma / step
    # 8.5σ 外的高斯尾部低于双精度舍入量，网格内两点最多相隔 N-1 格。
    radius = int(min(axis.size-1, np.ceil(8.5*width)))
    # 高斯核对称，卷积圆盘得到每个源点能落在瞳内的核权重。先逐源补偿再扩散。
    mass = gaussian_filter(inside.astype(float), width, mode="constant", radius=radius)
    scaled = np.divide(power, mass, out=np.zeros_like(power), where=inside)
    result = gaussian_filter(scaled, width, mode="constant", radius=radius)
    result[~inside] = 0.
    return result / step**2
