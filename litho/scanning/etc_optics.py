"""ETC 五镜与变形镜教学模型。波前为晶圆侧 nm、单位 RMS Fringe。

刚体顺序 M1/2/3/4/6 各 Tx Ty Tz Rx Ry Rz，指令单位为标称单侧
行程 (100,100,50 nm, 2,2,5 μrad)。静态已计入 wave，动态只返回增量。
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import lsq_linear

from litho.imaging.zernike import MODES
from litho.scanning import objective_matrix


_X = np.arange(-12., 13., 2.)


def z4_focus_scale(na):
    """近轴等效离焦 nm / Z4 nm。正离焦朝物镜，k f (1−q) 与正 Z4 曲率同号。"""
    return 4*np.sqrt(3)/na**2


@lru_cache(maxsize=1)
def _coefficients():
    """网页 build18 首次生成的标称灵敏度，不引入网页随机初始波像差。"""
    seed = 18

    def rnd():
        nonlocal seed
        seed = seed*16807 % 2147483647
        return 2*seed/2147483647-1

    # 跳过初始 30 个偏置和每阶最后 8 个噪声系数。
    draws = np.fromiter((rnd() for _ in range(30+63*248)), float)
    a = draws[30:].reshape(63, 248)[:, :240].reshape(63, 30, 8)
    n = np.array([n for n, m in MODES[1:]])
    a *= (.36/(1+.28*n)**1.65)[:, None, None]
    a *= [1., .63, .63, .32, .32, .32, .32, .32]
    a[:, 5::6] *= .28
    a *= (1+.2*np.sin(np.arange(1, 64)[:, None]+np.arange(30)))[:, :, None]
    return a


def _rigid(x, pos):
    # sensitivity94 在五条 y 中心线上采样后线性插值，端点常值延拓。
    # 对 y² 插值，不能直接使用插值后 y 的平方。
    nodes = np.arange(-2, 3)*.4
    y = np.clip(pos, -.8, .8)
    yy = np.interp(y, nodes, nodes**2)
    x = x[:, None]/13
    phi = np.stack(np.broadcast_arrays(1., x, y, x*y, x*x-.4, yy-.5,
                                       x*x*y, x*yy), axis=-1)
    return np.einsum('xsp,kjp->xskj', phi, _coefficients())


def _interpolate(rows, indices):
    t = np.clip(indices, 0, len(rows)-1)
    i = t.astype(int)
    f = (t-i).reshape((-1,)+(1,)*(rows.ndim-1))
    return rows[i]*(1-f)+rows[np.minimum(i+1, len(rows)-1)]*f


def _trace_grid(c, x, pos, q, cancel, *, jacobian=False):
    """追迹模块按总位姿和场点缓存。这里的 q 始终是相对基准的物理增量。"""
    from litho.imaging import mirror_trace

    sample = mirror_trace.jacobian if jacobian else mirror_trace.wave_delta
    shape = (64, 30) if jacobian else (64,)
    grid = np.empty((len(x), len(pos)) + shape)
    for i, mm in enumerate(x):
        for j, slit in enumerate(pos):
            if cancel and cancel():
                raise InterruptedError("六镜追迹已取消")
            value = np.asarray(sample(c, float(mm), float(slit), q=q), float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"六镜追迹 {shape} 输出维度或数值无效")
            grid[i, j] = value
    return grid


def _traced_rigid(c, x, pos, q, cancel):
    """仅对耗时的中心差分做场插值，波前本身逐点计算。"""
    mode = c.get("precision_mode", "engineering")
    limits = {"fast": 3, "engineering": 5, "high": None}
    if mode not in limits:
        raise ValueError("精度模式须为 fast、engineering 或 high")
    limit = limits[mode]

    def nodes(axis):
        if limit is None or len(axis) <= limit:
            return axis
        return np.linspace(axis.min(), axis.max(), limit) if np.ptp(axis) else axis[:1]

    xs, ys = nodes(x), nodes(pos)
    grid = _trace_grid(c, xs, ys, q, cancel, jacobian=True)
    # 从 nm/nm、nm/μrad 转换成每标称行程的 nm，活塞不参与求解。
    grid = grid[..., 1:, :]
    grid *= objective_matrix.SCALES[:30]
    if xs is not x:
        grid = _interpolate(grid, np.interp(x, xs, np.arange(len(xs))))
    if ys is not pos:
        grid = _interpolate(grid.swapaxes(0, 1),
                            np.interp(pos, ys, np.arange(len(ys)))).swapaxes(0, 1)
    return grid


def _wave(c, x, pos, *, q=None, cancel=None):
    """场内输入波前加一次当前位姿追迹，q 以 nm 和 μrad 表示。"""
    x, pos = np.asarray(x, float), np.asarray(pos, float)
    wave = np.zeros((len(x), len(pos), 64))
    if c.get("trace_on") or q is not None:
        wave += _trace_grid(c, x, pos, q, cancel)
        if not c.get("trace_on"):
            wave -= _trace_grid(c, x, pos, None, cancel)
    if not c.get('aberration_on', True):
        return wave
    base = np.asarray(c.get('coeff', np.zeros(64)), float)
    if base.shape != (64,):
        raise ValueError('公共波前需要 64 项')
    wave += base
    rows = np.asarray(c.get('field_coeff', []), float)
    if rows.size:
        if rows.ndim != 2 or rows.shape[1] != 64 or not np.isfinite(rows).all():
            raise ValueError('多场波像差每行须为 64 个有限数')
        wave += _interpolate(rows, (pos+1)*len(rows)/2-.5)
    if c.get('arc_delta') is not None:
        arc = np.asarray(c['arc_delta'], float)
        if (arc.shape != (c.get('scan_count', 5), 13, 64)
                or not len(arc) or not np.isfinite(arc).all()):
            raise ValueError('弧场增量需要扫描点数 × 13 × 64 个有限数')
        grid = _interpolate(arc, (pos+1)*len(arc)/2-.5)
        wave += _interpolate(grid.swapaxes(0, 1), x/2+6)
    if not np.isfinite(wave).all():
        raise ValueError('波像差须为有限数')
    return wave


def _static(wave, rigid, weights, gain):
    """lens91 的有界加权岭回归，Cholesky 将问题压缩到 30 维。"""
    # 每条扫描线等剂量。共享分布沿 X 广播，二维分布先在各列内归一化。
    w = (weights/weights.sum(axis=-1, keepdims=True)/len(wave))[..., None]
    design = rigid.reshape(-1, 30)
    gram = design.T @ (rigid*w[..., None]).reshape(-1, 30)
    rhs = -design.T @ (wave[..., 1:]*w).ravel()
    upper = np.linalg.cholesky(gram+.002*np.eye(30)).T
    fit = lsq_linear(upper, np.linalg.solve(upper.T, rhs),
                     bounds=(-gain, gain), method='bvls', tol=1e-12)
    if not fit.success:
        raise ValueError('静态五镜拟合未收敛')
    return np.clip(fit.x, -gain, gain)


class _Optics:
    def __init__(self, wave, static, sensitivity, c, p, pos, gain):
        self.wave = wave
        self.static = static
        self.sensitivity = sensitivity
        dim = {'2': 0, '3': 30, '4': 46}[p['scheme']]
        na = float(c.get('na', .33))
        if not 0 < na <= 1:
            raise ValueError('数值孔径须大于 0 且不超过 1')
        stroke = gain*p.get('mirror_stroke', 10.)/100
        self.lo = np.r_[np.maximum(-stroke, -gain-static), -np.ones(16)][:dim]
        self.hi = np.r_[np.minimum(stroke, gain-static), np.ones(16)][:dim]
        self.speed = np.repeat([gain*p.get('mirror_rate', 2.),
                                p.get('dm_rate', 30.)], [30, 16])[:dim]
        self.reg = p.get('mirror_reg', 8.)*np.repeat([1., .05], [30, 16])[:dim]
        # 固定或无光学响应的列不能参与预调节和步长计算。
        response = np.any(sensitivity[:, :, 1:4, :dim], axis=(0, 1, 2))
        active = np.flatnonzero((self.speed > 0) & (self.lo < self.hi) & response)
        self.dim = dim = len(active)
        if not dim:
            return
        # 连续前缀保留原切片及内存布局，关 DM 时两种方案走相同路径。
        cols = slice(dim) if active[-1] == dim-1 else active
        self.cols = cols
        self.lo, self.hi = self.lo[cols], self.hi[cols]
        self.speed, self.reg = self.speed[cols], self.reg[cols]
        # residual 已含静态 Z4。动态指令增加的 Z4 与正离焦同号，Z2/Z3 对应正 X/Y。
        self.z = (z4_focus_scale(na)*sensitivity[:, :, 3, cols]).reshape(-1, dim)
        xy = (2/na*sensitivity[:, :, 1:3, cols]).reshape(-1, 2, dim)
        drift = np.array([c.get('drift_x', 0.), c.get('drift_y', 0.)])
        error = wave[:, :, 1:3]*(2/na)+pos[:, None]*drift
        self.xy_rhs = 8*np.einsum('nij,ni->nj', xy, error.reshape(-1, 2))
        self.xy = xy

    def solve(self, residual, lit, dt, cancel=None):
        """输入 (时间, 横列, 缝内位置)，lit 已含照明权重，dt 单位 ms。"""
        if cancel and cancel():
            raise InterruptedError
        r, w = np.asarray(residual, float), np.asarray(lit, float)
        if (r.ndim != 3 or r.shape[1:] != self.wave.shape[:2] or w.shape != r.shape
                or not np.isfinite(dt) or dt <= 0 or not np.isfinite(w).all()
                or np.any(w < 0) or np.any((w > 0) & ~np.isfinite(r))):
            raise ValueError('动态 ETC 输入维度、权重、残差或时间步长无效')
        count, d = len(r), self.dim
        out = np.zeros((count, 46))
        if not d or count < 3:
            return out
        rate = self.speed*(dt/1000)
        if not rate.any():
            return out
        r, w = r.reshape(count, -1), w.reshape(count, -1)
        # 同一照明区域共用法方程。按块限制长轨迹内存，不展开 T×X×S×46。
        for start in range(1, count-1, 128):
            stop = min(start+128, count-1)
            weights = w[start:stop].copy()
            total = weights.sum(axis=1, keepdims=True)
            weights /= np.where(total > 0, total, 1.)
            wr = weights*np.where(weights > 0, r[start:stop], 0.)
            rhs = wr @ self.z
            mean_r = wr.sum(axis=1)
            systems = {}
            for i, mask in enumerate(weights):
                t = start+i
                if cancel and cancel():
                    raise InterruptedError
                # 同一块内按照明权重缓存法方程。
                key = mask.tobytes()
                if key not in systems:
                    systems[key] = self._system(mask)
                gram, step, lateral, mean_z = systems[key]
                prev = out[t-1, self.cols]
                room = rate*(count-1-t)
                lo = np.maximum(np.maximum(self.lo, prev-rate), -room)
                hi = np.minimum(np.minimum(self.hi, prev+rate), room)
                b = rhs[i]+lateral-self.reg*prev
                q = prev
                trim = 0.
                # optics94 四轮局部调焦。整组投影梯度替代逐轴 Python 循环。
                # trim 仅用于拟合，不写回台面或波前。
                for _ in range(4):
                    grad = gram @ q+b+trim*mean_z
                    q = np.minimum(hi, np.maximum(lo, q-step*grad))
                    trim = -mean_r[i]-mean_z @ q
                out[t, self.cols] = q
        return out

    def _system(self, w):
        gram = self.z.T @ (w[:, None]*self.z)
        for a in self.xy.transpose(1, 0, 2):
            gram += 8*(a.T @ (w[:, None]*a))
        gram += np.diag(2*self.reg)
        # 对角预调节，缩放后 Frobenius 范数为最大特征值上界。
        # 零正则下，当前照明无响应的通道不更新，仍由 solve 投影到可行行程。
        scale = np.sqrt(gram.diagonal())
        np.divide(1., scale, out=scale, where=scale > 0)
        norm = np.linalg.norm(gram*scale[:, None]*scale)
        step = scale**2/norm if norm else np.zeros_like(scale)
        return gram, step, w @ self.xy_rhs, w @ self.z


def _dm(x, pos, gain):
    u, v = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 4))
    r2 = (x[:, None, None]/13-u.ravel())**2+(pos[:, None]-v.ravel())**2
    return gain*np.exp(-r2/.36)


def prepare(c, p, x_mm, pos, weights, *, cancel=None, static=None):
    """固定 13 列拟合静态指令，再在 x_mm 求值。pos 为缝内归一化 Y。

    weights 为共享的 (S,) 或静态拟合网格 X = −12:2:+12 mm 的 (13, S)。
    """
    x, pos, weights = (np.asarray(v, float) for v in (x_mm, pos, weights))
    if (x.ndim != 1 or not x.size or pos.ndim != 1 or not pos.size
            or weights.shape not in (pos.shape, (_X.size, pos.size)) or not np.isfinite(x).all()
            or not np.isfinite(pos).all() or np.any(abs(pos) > 1)
            or not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any(axis=-1).all()):
        raise ValueError('ETC 采样位置或权重无效')
    gain = p.get('mirror_gain', 10.)
    spec = p.get("objective_matrix")
    traced = spec is None and c.get("dynamic_jacobian", False)
    if spec is not None:
        calibration = objective_matrix.normalized(spec)

    def response(x_axis, q=None):
        if traced:
            return _traced_rigid(c, x_axis, pos, q, cancel), None
        if spec is None:
            return _rigid(x_axis, pos), None
        grid = objective_matrix.evaluate(calibration, x_axis, pos)
        return grid[..., 1:, :30], grid[..., 30:] if grid.shape[-1] == 46 else None

    rigid = dm = wave = None
    if static is None:
        wave = _wave(c, _X, pos, cancel=cancel)
        # 无需静态拟合时直接在目标网格求灵敏度，跳过 13 列中心差分。
        if gain and wave[..., 1:].any():
            rigid, dm = response(_X)
            static = _static(wave, rigid, weights, gain)
        else:
            static = np.zeros(30)
    else:
        # 仅复用规划在原始 13 列上拟合的指令，不插值 17 列波前或灵敏度。
        static = np.array(static, float, copy=True)
        if static.shape != (30,) or not np.isfinite(static).all():
            raise ValueError("静态五镜指令须为 30 个有限数")
    # 以静态修正后的真实位姿重新线性化。追迹波前已包含静态响应。
    q = static*objective_matrix.SCALES[:30] if traced and static.any() else None
    if wave is None or q is not None or not np.array_equal(x, _X):
        rigid = dm = None
        wave = _wave(c, x, pos, q=q, cancel=cancel)
    if rigid is None:
        rigid, dm = response(x, q)
    if not traced:
        wave[..., 1:] += rigid @ static
    sensitivity = np.zeros(wave.shape+(46,))
    sensitivity[..., 1:, :30] = rigid
    if dm is None:
        sensitivity[..., 3, 30:] = _dm(x, pos, p.get("dm_gain", .15))
    else:
        sensitivity[..., 30:] = dm
    return _Optics(wave, static, sensitivity, c, p, pos, gain)
