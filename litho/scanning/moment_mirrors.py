"""逐晶圆点的 MA/MSD 动态调镜。只生成一个候选，场间取舍由规划器负责。"""
import numpy as np
from scipy.sparse import csr_matrix


def _check(cancel):
    if cancel and cancel():
        raise InterruptedError("动态调镜已取消")


class _Field:
    """缓存时间插值和样本索引。每块保留完整过缝过程，限制样本 × 通道临时数组。"""

    def __init__(self, etc, count, column, u, residual, weights, a, b, cancel):
        self.etc, self.a, self.b, self.cancel = etc, a, b, cancel
        # 数据项按片内点取平均，正则按时间间隔取平均，含末次回零。
        self.reg = etc.reg / (count-1)
        self.parts = []
        # 以 max(a,b) 上界化两个正交分量，插值用一次权重估计对角曲率。
        curvature = max(a, b)*etc.z**2 + 8*np.einsum("ijk,ijk->ik", etc.xy, etc.xy)
        diag = np.zeros((count, etc.dim))
        chunk = max(1, 8192//u.shape[1])
        for start in range(0, len(column), chunk):
            _check(cancel)
            sl = slice(start, start+chunk)
            point, s = np.nonzero(weights[sl])
            w = weights[sl][point, s]
            first = np.searchsorted(point, np.arange(len(column[sl])))
            field = column[sl][point]*u.shape[1]+s
            r = residual[sl][point, s]
            t = np.clip(u[sl][point, s], 0., 1.)*(count-1)
            left = np.minimum(t.astype(np.intp), count-2)
            frac = t-left
            # 每行两个相邻时间节点。转置即梯度回传，不在时间节点重新归一化。
            interp = csr_matrix((np.column_stack((1-frac, frac)).ravel(),
                                 np.column_stack((left, left+1)).ravel(),
                                 np.arange(0, 2*len(t)+1, 2)),
                                shape=(len(t), count))
            self.parts.append((point, first, w, field, r, interp))
            diag += interp.T @ (w[:, None]*curvature[field])
        self.n = len(column)
        diag = 2*(diag/self.n + 3*self.reg)
        self.step = np.divide(1., diag, out=np.zeros_like(diag), where=diag > 0)

    def gradient(self, q, *, hessian=False):
        """完整目标梯度，或去掉常数项后计算 Hessian 与方向 q 的乘积。"""
        g = np.zeros_like(q)
        etc = self.etc
        for point, first, w, field, r, interp in self.parts:
            _check(self.cancel)
            cmd = interp @ q
            z, xy = etc.z[field], etc.xy[field]
            focus = np.einsum("ij,ij->i", z, cmd)
            # 先取差，避免大公共焦移吞掉动态 Z4 的微小变化。
            anchor = focus[first]
            delta = focus-anchor[point]
            if not hessian:
                anchor += r[first]
                delta += r-r[first][point]
            mean = np.bincount(point, w*delta)
            force = self.a*(anchor+mean)[point] + self.b*(delta-mean[point])
            grad = force[:, None]*z
            lateral = np.einsum("ijk,ik->ij", xy, cmd)
            grad += 8*np.einsum("ijk,ij->ik", xy, lateral)
            if not hessian:
                # xy_rhs 已含静态 Z2/Z3、外加漂移及系数 8。
                grad += etc.xy_rhs[field]
            g += interp.T @ (w[:, None]*grad)
        g /= self.n
        g += q*self.reg
        diff = np.diff(q, axis=0)*self.reg
        g[1:] += diff
        g[:-1] -= diff
        return 2*g


def _feasible(values, lo, hi, rate):
    """在行程盒内取满足速率的上下包络中点。已可行的轨迹保持原值。"""
    q = np.clip(values, lo, hi)
    q[[0, -1]] = 0.
    excess = np.any(abs(np.diff(q, axis=0)) > rate, axis=0)
    if not excess.any():
        return q
    # 同时限制从首点出发和回到末点的可达行程。包络为 min_j(v_j+r|i-j|)。
    t = np.arange(len(q))[:, None]
    speed = rate[excess]
    room = np.minimum(t, len(q)-1-t)*speed
    v = np.clip(q[:, excess], -room, room)
    ramp = t*speed

    def lower(x):
        forward = np.minimum.accumulate(x-ramp, axis=0)+ramp
        backward = np.minimum.accumulate((x+ramp)[::-1], axis=0)[::-1]-ramp
        return np.minimum(forward, backward)

    q[:, excess] = np.clip(.5*(lower(v)-lower(-v)), lo[excess], hi[excess])
    q[[0, -1]] = 0.
    return q


def refine(etc, commands, column, u, residual, weights, dt_ms, a, b, cancel=None):
    """从旧指令出发返回独立的 (时间节点, 46) 动态增量候选。

    residual 已扣除目标，含静态焦移，不含动态 Z4。u 为归一化时刻。
    每点损失为 a MA² + b MSD² + 8 E[横向误差模方]，另计指令和差分正则。
    """
    _check(cancel)
    commands = np.asarray(commands, float)
    column = np.asarray(column)
    u, residual, weights = (np.asarray(x, float) for x in (u, residual, weights))
    nx, ns = etc.wave.shape[:2]
    if (commands.ndim != 2 or commands.shape[1] != 46 or not np.isfinite(commands).all()
            or column.ndim != 1 or (column.size and column.dtype.kind not in "iu")
            or np.any(column < 0) or np.any(column >= nx)
            or residual.shape != (column.size, ns) or u.shape != residual.shape
            or weights.shape not in ((ns,), residual.shape)
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.isfinite([dt_ms, a, b]).all() or dt_ms <= 0 or a < 0 or b < 0):
        raise ValueError("动态调镜的指令、采样、权重或时间步长无效")
    total = weights.sum(axis=-1, keepdims=True)
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("每点至少需要一个正权样本")
    w = np.broadcast_to(weights/total, residual.shape)
    if np.any((w > 0) & ~(np.isfinite(u) & np.isfinite(residual))):
        raise ValueError("有光样本的时刻和残差须为有限数")
    out = np.zeros_like(commands)
    if not column.size or not etc.dim or len(commands) < 3:
        return out
    rate = etc.speed*(dt_ms/1000.)
    lo, hi = etc.lo, etc.hi
    q = _feasible(commands[:, etc.cols], lo, hi, rate)
    model = _Field(etc, len(q), column.astype(np.intp, copy=False), u, residual, w, a, b, cancel)
    g = model.gradient(q)
    for _ in range(5):
        _check(cancel)
        trial = q-model.step*g
        direction = _feasible(trial, lo, hi, rate)-q
        slope = np.sum(g*direction)
        if slope >= 0:
            # 包络不是正交投影。退回到同时满足两个原邻点速率的半步。
            low = np.maximum(lo, np.maximum(q[:-2], q[2:])-rate)
            high = np.minimum(hi, np.minimum(q[:-2], q[2:])+rate)
            direction[1:-1] = .5*(np.clip(trial[1:-1], low, high)-q[1:-1])
            slope = np.sum(g*direction)
            if slope >= 0:
                break
        # 二次目标沿该方向的极小值。若预调节步长偏小，可沿射线继续至首个约束。
        hd = model.gradient(direction, hessian=True)
        curvature = np.sum(direction*hd)
        alpha = -slope/curvature if curvature > 0 else 1.
        if alpha > 1.:
            for x, d, low, high in ((q, direction, lo, hi),
                                    (np.diff(q, axis=0), np.diff(direction, axis=0), -rate, rate)):
                slack = np.where(d > 0, high-x, x-low)
                limit = np.divide(slack, abs(d), out=np.full_like(d, np.inf), where=d != 0)
                alpha = min(alpha, max(1., limit.min()))
        # 目标是二次型，直接复用 H·d 更新梯度。
        q += alpha*direction
        g += alpha*hd
    _check(cancel)
    if not np.isfinite(q).all():
        raise ValueError("动态调镜结果超出数值范围")
    out[:, etc.cols] = q
    return out
