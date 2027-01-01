"""双台名义路径与调焦调平指令。时间 ms，XY mm，Z nm，角度 μrad。"""
from math import comb, factorial
from typing import NamedTuple

import numpy as np


_ZPR = np.array([2, 3, 4, 8, 9, 10])
_Y = [1, 7]


def _mag(r):
    # V2.1 只在规划签名中保留倍率，RS 分担为零时也有名义行程。
    return float(r["_signature"][0]["mag"] or 4.)


def _limits(r):
    """按合成面 Z、Sy、Sx 依次构造 WS/RS 的 Z、P、R 绝对限值。"""
    p, m = r["settings"], _mag(r)
    b = p["share_z"] / 100
    base = np.array([p["z_limit"], p["y_limit"], p["x_limit"]])
    return np.r_[(1-b)*base, b*m*np.array([m, 1., 1.])*base]


def stage_coefficients(r, i):
    """第 i 场 (从 0 起) 的 (k, 7, 12) 升幂系数，含两端匀速缓冲。

    每段 τ 随时间从 0 增至 1。先 WS 后 RS，各为 X,Y,Z,P,R,Yaw。
    Z 保留台指令的符号。名义 RS X 和两台 Yaw 为零。
    """
    if not 0 <= i < len(r["fields"]):
        raise IndexError("场序越界")
    f = r["fields"][i]
    curve = np.asarray(r["curves"][i], float)
    k = len(curve)
    if not k or curve.shape != (k, 7, 3) or not np.isfinite(curve).all():
        raise ValueError("每场须有 k×7×3 个有限扫描系数")
    m = _mag(r)
    b = r["settings"]["share_z"] / 100
    z, sx, sy = np.moveaxis(curve, -1, 0)
    c = np.zeros((k, 7, 12))
    dy = (f.exit - f.entry) / k
    y = f.entry + np.arange(k) * dy
    c[:, 0, 0] = f.x
    c[:, 0, 1], c[:, 1, 1] = f.y + y, dy
    c[:, 0, 7], c[:, 1, 7] = m * y, m * dy
    ws, rs = 1-b, b*m
    c[:, :, 2], c[:, :, 3], c[:, :, 4] = -ws*z, -ws*sy, ws*sx
    c[:, :, 8], c[:, :, 9], c[:, :, 10] = m*rs*z, rs*sy, -rs*sx
    return c


def _endpoint(c, ms, end):
    """单段 τ 多项式在端点的位置和一至四阶时间导数。"""
    state = []
    for d in range(5):
        state.append(c.sum(axis=0) if end else c[0])
        if d < 4:
            c = np.polynomial.polynomial.polyder(c, scl=1/ms)
    return np.array(state)


def _boundary(c, step, end, position, limits):
    state = _endpoint(c, step, end)
    state[0] = position
    # 触限平台从 B 样条转成幂系数时可能残留舍入量。仅在整个端点
    # 导数向量按段长无量纲化后均属舍入量时视为静止，避免 T⁴ 放大。
    tol = 32 * np.finfo(float).eps * limits
    at_limit = abs(position[_ZPR]) >= limits - tol
    scaled = state[1:, _ZPR] * step**np.arange(1, 5)[:, None]
    quiet = np.all(abs(scaled) <= tol, axis=0)
    state[1:, _ZPR[at_limit & quiet]] = 0.
    return state


# 九次 Bézier 前五个控制点相对端点的偏移。末端用负时长反向计算。
# 第 j 个点的 d 阶项为 C(j,d) / C(9,d) 乘以归一化 Taylor 系数。
_CONTROL = np.array([[comb(j, d) / comb(9, d) / factorial(d) for d in range(1, 5)]
                     for j in range(5)])


def _offsets(state, ms):
    return _CONTROL @ (state[1:] * np.asarray(ms, float)**np.arange(1, 5)[:, None])


def _bernstein(u, n=9):
    u = np.asarray(u)[..., None]
    j = np.arange(n+1)
    return np.array([comb(n, k) for k in j]) * u**j * (1-u)**(n-j)


def _settle_controls(entry, step):
    # 逆时间，以入口为原点，避免大 Z 基准掩盖微小导数。
    offsets = _offsets(entry, -step)
    controls = np.vstack((offsets, np.tile(offsets[-1], (5, 1))))
    controls[:, _Y] = -np.arange(10)[:, None] * (step/9) * entry[1, _Y]
    return controls


def _outside(state, offsets, limits):
    """由端点到上下限的有向余量。先减基准，防止微小向外偏移被加法吞掉。"""
    pos = state[0, _ZPR]
    if np.any(abs(pos) > limits * (1 + 32*np.finfo(float).eps)):
        raise ValueError("双台接点已超出 Z/P/R 限值，请检查扫描端点")
    delta = offsets[:, _ZPR]
    return np.any((delta > np.maximum(limits-pos, 0.)) |
                  (-delta > np.maximum(limits+pos, 0.)), axis=0)


def _settle_step(entry, step, limits):
    # 末五个控制点重复第五点，前五点合规即保证整段合规。
    for _ in range(53):
        if not _outside(entry, _offsets(entry, -step), limits).any():
            return step
        step *= .5
    raise ValueError("稳定段无法在限值内 C4 延续，请为扫描入口留余量或消除向外导数")


def _settle_positions(entry, step, controls, elapsed):
    """elapsed 是离扫描入口的剩余毫秒数。Y 全程匀速，其余轴在延续区间外保持。"""
    delta = _bernstein(np.minimum(elapsed / step, 1.)) @ controls
    delta[:, _Y] = -elapsed[:, None] * entry[1, _Y]
    return entry[0] + delta


def _settle(entry, step, wait, limits=np.inf):
    """从扫描入口倒推。最多延续一个扫描段，随后保持常值，Y 始终匀速。"""
    return _settle_nodes(entry, _settle_step(entry, step, limits), wait)


def _settle_nodes(entry, step, wait):
    controls = _settle_controls(entry, step)
    elapsed = np.linspace(min(wait, step), 0., 17)
    if wait > step:
        elapsed = np.r_[wait, elapsed]
    positions = _settle_positions(entry, step, controls, elapsed)

    start = np.zeros_like(entry)
    start[0] = positions[0]
    if wait < step:
        for d in range(1, 5):
            controls = np.diff(controls, axis=0) * ((10-d) / -step)
            start[d] = _bernstein(wait / step, 9-d) @ controls
    start[1:, _Y] = entry[1:, _Y]
    return elapsed, positions, start


def _edge_controls(state, ms, span, limits=np.inf):
    """单端导数项的有效时长比例和控制点。末五点为零，截断处满足 C4。"""
    # 控制点凸包约束导数项不超过相邻两场的指令极差。若 T⁴ 等造成
    # 越界，只缩短对应轴的作用区间。两台同一物理量共用时间尺度。
    width = np.ones(12)
    offsets = _offsets(state, ms)
    for _ in range(53):
        peak = np.max(abs(offsets[:, _ZPR]), axis=0)
        unsafe = (peak > span) | _outside(state, offsets, limits)
        large = unsafe.reshape(2, 3).any(axis=0)
        if not large.any():
            return width, offsets
        width[_ZPR[np.tile(large, 2)]] *= .5
        offsets = _offsets(state, ms * width)
    raise ValueError("转场无法在限值内 C4 连接，请为扫描接点留余量或消除向外导数")


def _correction(u, width, offsets):
    local = np.minimum(u[:, None] / width, 1.)
    return np.einsum("tij,ji->ti", _bernstein(local)[..., :5], offsets)


def _transfer(left, right, ms, u, span, limits=np.inf):
    a = _edge_controls(left, ms, span, limits)
    b = _edge_controls(right, -ms, span, limits)
    # 保留原路由节点，短作用区间内至少采样 8 个小区间，避免整个峰落在两点之间。
    widths = np.unique(np.r_[a[0], b[0]])
    narrow = widths[widths * (len(u)-1) < 8]
    if len(narrow):
        extra = (narrow[:, None] * np.linspace(0., 1., 9)).ravel()
        u = np.unique(np.r_[u, extra, 1-extra])
    return u, _transfer_positions(left, right, u, a, b)


def _transfer_positions(left, right, u, a, b):
    # 零端导数位移加两端独立的导数项。XY 始终使用整段九次曲线。
    # 设 H(u) = Σ B⁹ⱼ(u), j=0..4。H 单调递减，故左端偏移权重和
    # H(min(u/width,1)) ≤ H(u)。剩余权重仍给左端原位，右端同理。
    # 因 H(u)+H(1-u)=1，全程都是两端原位和已验控制点的凸组合。
    blend = _bernstein(u)[:, 5:].sum(axis=1, keepdims=True)
    return ((1-blend) * left[0] + blend * right[0]
            + _correction(u, *a) + _correction(1-u, *b))


def _scan(r, i, samples=slice(None)):
    f = r["fields"][i]
    t, y = r["trajectory"][i][samples, :2].T
    rows = np.zeros((len(t), 13))
    rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 8] = t, f.x, f.y+y, _mag(r)*y
    rows[:, _ZPR + 1] = r["stage_commands"][i][samples]
    return rows


def _distinct_times(rows):
    # 绝对时刻较大时，极短子区间可能舍入到同一时刻。保留两端共用的节点。
    time = rows[:, 0]
    if np.all(np.diff(time) > 0):
        return rows
    if time[0] == time[-1]:
        return rows[-1:]
    keep = np.r_[True, np.diff(time) > 0]
    keep[time == time[-1]] = False
    keep[-1] = True
    return rows[keep]


class _Motion(NamedTuple):
    coefficients: np.ndarray
    scan: np.ndarray
    settle: np.ndarray
    entry: np.ndarray
    settle_step: float
    left: np.ndarray | None
    right: np.ndarray
    span: np.ndarray | None
    limits: np.ndarray


def _motion(r, i):
    """画图与固定时钟导出共用连续运动的接点状态、限幅与六次式。"""
    c = stage_coefficients(r, i)
    f = r["fields"][i]
    step = f.duration / len(c)
    limits = _limits(r)
    scan = _scan(r, i)
    entry = _boundary(c[0], step, False, scan[0, 1:], limits)
    wait = r["settings"]["wait"]
    settle = np.empty((0, 13))
    right = entry
    if wait > 0:
        step = _settle_step(entry, step, limits)
        elapsed, positions, right = _settle_nodes(entry, step, wait)
        settle = _distinct_times(np.column_stack((f.start - elapsed, positions)))
        right[0] = settle[0, 1:]
    left = span = None
    if i:
        prev = r["fields"][i-1]
        prev_c = stage_coefficients(r, i-1)
        position = _scan(r, i-1, slice(-1, None))[0, 1:]
        left = _boundary(prev_c[-1], prev.duration / len(prev_c), True, position, limits)
        commands = np.vstack((r["stage_commands"][i-1], r["stage_commands"][i]))
        span = np.maximum(np.ptp(commands, axis=0), 1e-12)
    return _Motion(c, scan, settle, entry, step, left, right, span, limits)


def segments(r, i):
    """返回本场之前的转场、稳定等待和本场匀速扫描，均含各自两端。

    每行为绝对时间 t_ms 和与 stage_coefficients 相同的 12 轴指令。
    首场无转场，wait=0 无稳定段，空段形状为 (0, 13)。扫描保留规划
    原节点。转场沿用场路由节点并按需加密，RS Y 独立按场内坐标连接。
    Z/P/R 以双台分摊后的限值约束控制点，必要时缩短导数项的作用时间。
    若接点触限且向外延续与 C4 不相容，抛出 ValueError。
    """
    motion = _motion(r, i)
    transfer = np.empty((0, 13))
    if i:
        prev, f = r["fields"][i-1:i+1]
        u = np.linspace(0., 1., len(f.path)-3)
        u, values = _transfer(motion.left, motion.right, f.transfer, u, motion.span, motion.limits)
        values[0], values[-1] = motion.left[0], motion.right[0]
        transfer = np.column_stack((prev.end + u * f.transfer, values))
        transfer[-1, 0] = f.start - r["settings"]["wait"]
        transfer = _distinct_times(transfer)
    return {"transfer": transfer, "settle": motion.settle, "scan": motion.scan}
