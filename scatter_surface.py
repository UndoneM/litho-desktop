"""晶圆 XYZ 散点面形。输入已换算为 mm、mm、nm，不再推断文件单位。

对应网页 cloud98 和 scatter100。只筛选输入测点，查询可超出测区。
cKDTree 与网页自建模的等距邻点次序可能不同，重复坐标不合并。
拟合采用分块 QR，保留 scan.py 的基准扣除、秩判定和高度限制。
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


_BLOCK = 16384
_RANK_ERROR = "片内测点不足或分布退化，无法拟合，请降阶或增加测点"


def _report(cancel, progress, fraction, message):
    if cancel is not None and cancel():
        raise InterruptedError
    if progress is not None:
        progress(fraction, message)
        if cancel is not None and cancel():
            raise InterruptedError


@dataclass
class Surface:
    count: int
    pv: float  # 片内原始测量值的峰谷差，nm
    coeff: np.ndarray | None = None
    rms: float = 0.  # 直接插值没有拟合残差
    square: bool = False

    _cancel = None

    def for_task(self, cancel):
        """独立保存任务回调与拟合系数，直接插值仅共享只读索引和高度。"""
        model = copy(self)
        model._cancel = cancel
        if self.coeff is not None:
            model.coeff = self.coeff.copy()
        return model

    def _interpolate(self, xy):
        u, v = xy.T/150
        return np.polynomial.polynomial.polyval2d(u, v, self.coeff)

    def __call__(self, x, y, *, cancel=None, progress=None):
        """查询进度独立于建模进度，默认沿用建模时的取消检查。"""
        if cancel is None:
            cancel = self._cancel
        x, y = np.broadcast_arrays(x, y)
        result = np.full(x.size, np.nan)
        for start in range(0, x.size, _BLOCK):
            _report(cancel, progress, start/x.size, "查询散点面形")
            block = slice(start, start + _BLOCK)
            xy = np.column_stack((x.flat[block], y.flat[block])).astype(float, copy=False)
            valid = np.isfinite(xy).all(axis=1)
            if valid.all():
                result[block] = self._interpolate(xy)
            elif valid.any():
                result[block][valid] = self._interpolate(xy[valid])
        _report(cancel, progress, 1., "面形查询完成")
        return result.reshape(x.shape)


class _ReadOnlyTree:
    """Share the index, exposing only fresh views of its read-only arrays."""
    __slots__ = ("__tree",)

    def __init__(self, xy):
        tree = self.__tree = cKDTree(xy)
        for array in (tree.data, tree.indices, tree.mins, tree.maxes):
            array.flags.writeable = False

    def query(self, *args, **kwargs):
        return self.__tree.query(*args, **kwargs)

    @property
    def data(self):
        return self.__tree.data.view()

    @property
    def indices(self):
        return self.__tree.indices.view()

    @property
    def mins(self):
        return self.__tree.mins.view()

    @property
    def maxes(self):
        return self.__tree.maxes.view()


class _Direct(Surface):
    def __init__(self, points, pv, cancel):
        super().__init__(len(points), pv)
        self._tree = _ReadOnlyTree(np.ascontiguousarray(points[:, :2]))
        self.__heights = points[:, 2].copy()
        self.__heights.flags.writeable = False
        self._cancel = cancel

    @property
    def _z(self):
        return self.__heights.view()

    def _interpolate(self, xy):
        # 仅并行独立查询，仍按原树顺序精确查找全部近邻。
        workers = 4 if len(xy) >= 4096 and self.count >= 10000 else 1
        distance, index = self._tree.query(xy, k=min(8, self.count), workers=workers)
        # 极大坐标可能导致距离溢出，树以 count 标记缺失邻点。
        missing = index[:, -1] == self.count
        index[missing] = 0
        distance[missing] = 1.
        np.square(distance, out=distance)
        hit = distance[:, 0] < 1e-20
        # 命中时也可能有多个重合点。先消除零分母，再直接返回首点。
        distance[hit] = 1.
        weights = distance[:, :1] / distance
        z = self._z[index]
        first = z[:, 0].copy()
        z -= first[:, None]
        value = first + np.einsum("ij,ij->i", weights, z)/weights.sum(axis=1)
        value[hit] = first[hit]
        value[missing] = np.nan
        return value


def _fit(points, pv, degree, cancel, progress):
    if degree not in range(2, 7):
        raise ValueError("拟合总阶数应为 2 至 6 的整数")
    terms = [(d-j, j) for d in range(int(degree)+1) for j in range(d+1)]
    column = {term: k for k, term in enumerate(terms)}
    count = len(points)
    if count < len(terms):
        raise ValueError(_RANK_ERROR)
    baseline = points[0, 2]
    # 对增广矩阵 [A, z-baseline] 做 QR。只保留上三角部分供下一块
    # 合并，最后一列同时保留了先前各块的残差范数。
    r = np.empty((0, len(terms)+1))
    for start in range(0, count, _BLOCK):
        _report(cancel, progress, .15 + .8*start/count, "分块拟合散点面形")
        x, y, z = points[start:start+_BLOCK].T
        u, v = x/150, y/150
        a = np.empty((len(r)+len(z), len(terms)+1), order="F")
        a[:len(r)] = r
        rows = a[len(r):]
        rows[:, 0] = 1.
        for k, (i, j) in enumerate(terms[1:], 1):
            # 上一总阶的同一 y 次幂列，或上一总阶的纯 y 项。
            prev = column[i-1, j] if i else column[0, j-1]
            np.multiply(rows[:, prev], u if i else v, out=rows[:, k])
        rows[:, -1] = z-baseline
        r = np.linalg.qr(a, mode="r")

    _report(cancel, progress, .96, "检查拟合秩与残差")
    # 压缩后仍按原矩阵行数设置 lstsq 的相对奇异值截断。
    coef, _, rank, _ = np.linalg.lstsq(r[:, :-1], r[:, -1],
                                       rcond=count*np.finfo(float).eps)
    if rank < len(terms) or np.any(abs(r.diagonal()[:len(terms)]) < 1e-10*np.sqrt(count)):
        raise ValueError(_RANK_ERROR)
    rms = np.linalg.norm(r[:, :-1] @ coef-r[:, -1])/np.sqrt(count)
    c = np.zeros((int(degree)+1, int(degree)+1))
    c[tuple(np.array(terms).T)] = coef
    c[0, 0] += baseline
    model = Surface(count, pv, c, float(rms))
    model._cancel = cancel
    return model


def build(xyz, method, degree, cancel=None, progress=None):
    """建立直接插值或总阶多项式模型。直接模式忽略 degree。"""
    _report(cancel, progress, 0., "筛选片内散点")
    if method not in ("direct", "fit"):
        raise ValueError("散点方法应为 direct 或 fit")
    points = np.asarray(xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("XYZ 散点需要 n×3 数组")
    x, y, z = points.T
    with np.errstate(over="ignore", invalid="ignore"):
        valid = np.isfinite(z) & (x*x+y*y <= 22500.000001)
    if not valid.all():
        points = points[valid]
    if len(points) < 3:
        raise ValueError("请至少提供三个片内散点" if method == "direct" else _RANK_ERROR)
    lo, hi = points[:, 2].min(), points[:, 2].max()
    if lo < -1e8 or hi > 1e8:
        raise ValueError("XYZ 高度限 ±10⁸ nm，请核对单位")
    pv = float(hi-lo)
    if method == "direct":
        _report(cancel, progress, .15, "建立散点近邻索引")
        model = _Direct(points, pv, cancel)
    else:
        model = _fit(points, pv, degree, cancel, progress)
    _report(cancel, progress, 1., "散点面形就绪")
    return model
