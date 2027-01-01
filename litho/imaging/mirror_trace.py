"""公开六镜几何的局部波前变化。长度内部用 mm，输出用 nm。

沿用 tools.trace_mirror_reference 的 CN114217512B 表 1、3、4、图 3–4
与标准 Q-bfs 分母。固定 NA 0.33、四倍缩小、真空几何光程。印刷精度、
估计的入瞳匹配及镜心不足以预测实机像差。未建模光阑、遮挡、镀膜相位。
输出基底的单位圆对应配置的像方 NA（默认 0.33）。受镜面归一化半径
限制时，只追迹有效子瞳，在对应的物理坐标上正则拟合目标瞳。未测外环
尤其是高阶有不确定性，超过 0.33 无对应公开处方。无效射线使整个场点报错。

使用参考脚本的右手 XYZ（+Z 从掩模指向晶圆）。M1/2/3/4/6 各自按
Tx Ty Tz (nm)、Rx Ry Rz (μrad，全局旋转向量) 排列，M5 固定。
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy.spatial.transform import Rotation

from litho.imaging import zernike
from tools import trace_mirror_reference as ref


_MOVING = (0, 1, 2, 3, 5)
# build_reference()['mirrors'] 的 estimated_footprint.center_xyz_mm，
# 固定离轴转心。绕母面顶点转动会人为消去轴对称母面的 Rz 响应。
_PIVOT = np.array([
    [0., 64.532515531, 688.623124817],
    [0., 1.525644028, 147.141020166],
    [0., -88.596289422, 901.764885004],
    [0., -198.992411442, 777.070350066],
    [0., -18.115853438, 1433.480943582],
    [0., 29.358308916, 1141.329958667],
])
_RADIUS = 200.  # 共用参考球半径，球心在理想像点，近侧球面在 M6 与晶圆之间
_ZERO = np.zeros(30)
_STEP = np.tile([20., 20., 20., .5, .5, .5], 5)


@lru_cache(maxsize=6)
def _polynomial(i):
    # 一次性展开 Q-bfs，变量 s=2t-1 始终在 [-1,1]，避免在 t≈1
    # 直接使用高阶 t 幂的相消。Horner 同时用于面形及其解析导数。
    t = Polynomial([.5, .5])
    p = t*(1-t)*ref.qbfs_sum(t, ref.B[:, i])
    return p.coef, p.deriv().coef


def _surface(i, r2):
    """返回 sag 和 2*d(sag)/d(r²)，乘 (x,y) 即斜率。"""
    r = ref.R[i]
    c2 = r2/r**2
    conic = np.sqrt(1 - (1+ref.K[i])*c2)
    den = np.sqrt(1-c2)
    s = 2*r2/ref.RHO[i]**2 - 1
    p, dp = _polynomial(i)
    extra = np.polynomial.polynomial.polyval(s, p)/den
    slope = (1/(r*conic) + extra/(r**2*(1-c2))
             + 4*np.polynomial.polynomial.polyval(s, dp)/(ref.RHO[i]**2*den))
    return r2/(r*(1+conic)) + extra, slope


@lru_cache(maxsize=1)
def _pupil():
    # 最高径向次数 14、角频率 7。对 64 项的两两乘积，8 点 r² 高斯
    # 求积 × 16 方位已精确，故加权最小二乘左逆就是带面积权的转置。
    # 加密至 10×20 降低满瞳时高阶面形混入最后几项的误差。
    u, w = np.polynomial.legendre.leggauss(10)
    r = np.sqrt((1+u[:, None])/2)
    theta = np.arange(20)*np.pi/10
    z = (r*np.exp(1j*theta)).ravel()
    basis = np.array([zernike.wave(r, theta, a).ravel() for a in np.eye(64)])
    return np.column_stack((z.real, z.imag)), basis*np.repeat(w/(2*len(theta)), len(theta))


def _field(x_mm, slit):
    x, s = float(x_mm), float(slit)
    if not abs(x) <= ref.FIELD_WIDTH/2 or not abs(s) <= 1:
        raise ValueError('六镜追迹要求 x_mm 在 [-13,13]，slit 在 [-1,1]')
    return x, s


def trace_na(slit):
    """估计入瞳可追迹的像方 NA 上限。与姿态无关，差分两侧共用。"""
    # 参考脚本的边缘扇形采样表明正缝侧 M3、M4、M6 会越界。
    # 线性收缩至 +1 处的 70% 留出余量，实际交点仍逐条检查。
    if not -1 <= slit <= 1:
        raise ValueError('slit 须在 [-1,1]')
    return ref.NA*(1-.30*max(slit, 0.))


def _launch(x_mm, slit, pupil=None, *, pupil_na=None):
    """返回掩模点 (3,)、出射单位方向 (N,3)、理想像点 (3,)，坐标为 mm。

    pupil 各行为单位圆内的 (px, py)，按输入顺序发射，原点为主光线。
    单位半径默认对应波前拟合的 trace_na(slit)，镀膜追迹显式给定 pupil_na。
    """
    x_mm, slit = _field(x_mm, slit)
    if pupil is None:
        pupil = _pupil()[0]
    else:
        pupil = np.asarray(pupil)
        if (pupil.ndim != 2 or pupil.shape[1] != 2 or not len(pupil)
                or not np.isrealobj(pupil)):
            raise ValueError('瞳样本须为非空的 (N,2) 实数数组')
        pupil = np.asarray(pupil, dtype=float)
        if not np.isfinite(pupil).all() or np.any(np.hypot(*pupil.T) > 1+1e-14):
            raise ValueError('瞳样本须为单位圆内的有限坐标')
    y = np.sqrt((ref.MASK_Y*ref.MAG)**2-x_mm**2) + slit*ref.FIELD_HEIGHT/2
    image = np.array([x_mm, y, ref.Z[-1]])
    start = np.array([x_mm, y, 0.])/ref.MAG
    chief = -start[:2]/np.sqrt(ref.PUPIL_DZ**2 + start @ start)
    # 正瞳坐标在像方对应负方向余弦，使正线性 OPD 对应正像移。
    if pupil_na is None:
        pupil_na = trace_na(slit)
    xy = chief - pupil_na*ref.MAG*pupil
    d = np.column_stack((xy, np.sqrt(1-_dot(xy, xy))))
    return start, d, image


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _check(valid, where):
    if not np.all(valid):
        raise ValueError(f'{where} 有 {np.count_nonzero(~valid)} 条无效射线')


def _reflect(i, point, d, translation, rotation, seed, *, return_domain=False):
    """批量进入零位母面坐标，牛顿求交，再将反射方向变回全局。"""
    p = (point-translation-_PIVOT[i]) @ rotation + _PIVOT[i]
    v = d @ rotation
    _check((-1)**i*v[..., 2] > 1e-10, f'M{i+1} 入射方向')
    dz = ref.Z[i+1]-p[..., 2]
    slope = v[..., :2]/v[..., 2:]
    base = p[..., :2] + dz[..., None]*slope
    if seed is None:
        # 仅限制迭代初值，不裁切实际交点。
        h, _ = _surface(i, np.minimum(_dot(base, base), ref.RHO[i]**2))
    else:
        h = seed
    for _ in range(10):
        xy = base + h[..., None]*slope
        r2 = _dot(xy, xy)
        height, factor = _surface(i, r2)
        residual = h-height
        if np.max(np.abs(residual)) < 1e-12:
            break
        h = h - residual/(1-factor*_dot(xy, slope))
    else:
        _check(np.abs(residual) < 1e-12, f'M{i+1} 求交未收敛')
    length = (dz+h)/v[..., 2]
    _check(length > 0, f'M{i+1} 非前向交点')
    inside = r2 <= ref.RHO[i]**2
    if not return_domain:
        _check(inside, f'M{i+1} 超出面形归一化半径')
    normal = np.empty_like(v)
    normal[..., :2] = -factor[..., None]*xy
    normal[..., 2] = 1.
    normal = normal @ rotation.swapaxes(-1, -2)
    incidence = _dot(d, normal)
    _check((-1)**i*incidence > 1e-10, f'M{i+1} 掠射或背面')
    out = d - (2*incidence/_dot(normal, normal))[..., None]*normal
    out /= np.sqrt(_dot(out, out))[..., None]
    result = point+length[..., None]*d, out, length, h
    return (*result, inside) if return_domain else result


def _sphere(point, d, image):
    offset = image-point
    along = _dot(offset, d)
    perpendicular = offset-along[..., None]*d
    disc = _RADIUS**2-_dot(perpendicular, perpendicular)
    _check(disc > 0, '未穿过参考球')
    length = along-np.sqrt(disc)
    _check((length > 0) & (d[..., 2] > 0), '参考球非前向交点')
    return length


def _transforms(poses):
    """全局平移和绕各自固定转心的旋转。M5 始终在零位。"""
    motion = np.zeros((len(poses), 6, 6))
    motion[:, _MOVING] = poses.reshape(-1, 5, 6)*1e-6
    rot = Rotation.from_rotvec(motion[..., 3:].reshape(-1, 3)).as_matrix()
    rot = rot.reshape(-1, 6, 3, 3)
    return motion[..., :3], rot


def pupil_rays(x_mm, slit, pose, pupil):
    """按 NA 0.33 为单位发射，返回通过射线的七段方向及原序首个越界镜号。

    镜号 0 表示通过。仅允许剔除已收敛但超出母面归一化半径的点，
    不将其外推方向传给下一镜。其余几何错误同波前追迹一样报错。
    """
    point, d, image = _launch(x_mm, slit, pupil, pupil_na=ref.NA)
    shift, rot = _transforms(_vector(pose)[None])
    missed = np.zeros(len(d), dtype=np.uint8)
    active = np.arange(len(d))
    rays = [d]
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        for i in range(6):
            point, d, _, _, inside = _reflect(
                i, point, d, shift[0, i], rot[0, i], None, return_domain=True)
            if not inside.all():
                missed[active[~inside]] = i+1
                active = active[inside]
                if not len(active):
                    return np.empty((7, 0, 3)), missed
                point, d = point[inside], d[inside]
                rays = [ray[inside] for ray in rays]
            rays.append(d)
        _sphere(point, d, image)
    return np.stack(rays), missed


def _trace(x, slit, poses, seeds=None, *, na=ref.NA):
    """在位姿和瞳点两维上并行。返回七段长度及六面交点局部高度。"""
    limit = trace_na(slit)
    uv = _pupil()[0]*(na/limit) if na < limit else None
    point, d, image = _launch(x, slit, uv)
    shift, rot = _transforms(poses)
    lengths, heights = [], []
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        for i in range(6):
            point, d, length, h = _reflect(
                i, point, d, shift[:, i, None], rot[:, i],
                None if seeds is None else seeds[i])
            lengths.append(length)
            heights.append(h)
        lengths.append(_sphere(point, d, image))
    return np.stack(lengths), heights


@lru_cache(maxsize=256)
def _reference(x, slit, na=ref.NA):
    return _trace(x, slit, _ZERO[None, :], na=na)


@lru_cache(maxsize=128)
def _extension(fraction):
    """从有效子瞳系数求目标瞳系数。保留不同径向阶数之间的耦合。"""
    uv, projection = _pupil()
    r = fraction*np.hypot(*uv.T)
    theta = np.arctan2(uv[:, 1], uv[:, 0])
    # A 将目标瞳多项式限制到子瞳，例如纯倾斜缩为 f，离焦缩为 f²
    # 并产生常量。直接求逆会严重放大高阶数值误差。
    basis = np.array([zernike.wave(r, theta, a) for a in np.eye(64)])
    restriction = projection @ basis.T
    # 最小化 ||A c - measured||² + ||D c||²。二阶及以下自由，
    # 正则强度随缺失半径和径向阶数增加，避免对未测外环作无约束延拓。
    n = np.array([n for n, _ in zernike.MODES])
    penalty = (1-fraction)*(np.maximum(n-2, 0)/2)**2
    system = np.vstack((restriction, np.diag(penalty)))
    return np.linalg.lstsq(system, np.eye(128, 64), rcond=None)[0]


def _fit(length_delta, fraction=1.):
    # 逐段相减后累加，避免先合计数米长的光路再作纳米差分。
    opd = 1e6*length_delta.sum(axis=0)
    projection = _pupil()[1]
    opd -= (opd @ projection[0])[:, None]
    coeff = opd @ projection.T
    if fraction < 1:
        coeff = coeff @ _extension(fraction).T
    coeff[:, 0] = 0.
    return coeff


def _vector(v):
    if np.iscomplexobj(v):
        raise ValueError('镜组位姿和增量须为实数')
    a = np.asarray(v, dtype=float)
    if a.shape != (30,) or not np.isfinite(a).all():
        raise ValueError('镜组位姿和增量各需 30 个有限数')
    return a


def _key(c, x_mm, slit, q):
    x, s = _field(x_mm, slit)
    na = float(c.get('na', ref.NA))
    if not 0 < na <= 1:
        raise ValueError('六镜追迹目标 NA 须在 (0,1]')
    pose = _vector(c.get('mirror_pose', _ZERO))
    if q is not None:
        with np.errstate(over='ignore'):
            pose = _vector(pose + _vector(q))
    return x, s, tuple(pose), na


@lru_cache(maxsize=1024)
def _wave(x, slit, pose, na=ref.NA):
    if not any(pose):
        return np.zeros(64)
    actual = min(na, trace_na(slit))
    nominal, seeds = _reference(x, slit, actual)
    lengths, _ = _trace(x, slit, np.array([pose]), seeds, na=actual)
    return _fit(lengths-nominal, actual/na)[0]


def wave_delta(c, x_mm=0., slit=0., q=None):
    """返回 mirror_pose + q 相对全零位姿的 64 项单位 RMS Fringe 增量 (nm)。

    x_mm 为像方弧场横坐标，slit 为归一化缝内位置。按相同入瞳光线
    配对，比较到同一参考球的光程，不随位姿重新对焦或扣除倾斜。
    单位圆对应 c.get('na', .33)，受限场点使用正则化的子瞳拟合。
    """
    return _wave(*_key(c, x_mm, slit, q)).copy()


@lru_cache(maxsize=512)
def _jacobian(x, slit, pose, na=ref.NA):
    actual = min(na, trace_na(slit))
    seeds = _reference(x, slit, actual)[1]
    step = np.diag(_STEP)
    lengths, _ = _trace(x, slit, pose + np.vstack((step, -step)), seeds, na=actual)
    delta = _fit(lengths[:, :30]-lengths[:, 30:], actual/na)
    return (delta/(2*_STEP[:, None])).T


def jacobian(c, x_mm=0., slit=0., q=None):
    """在 mirror_pose + q 处中心差分，返回 (64,30)，列单位 nm/nm 或 nm/μrad。"""
    return _jacobian(*_key(c, x_mm, slit, q)).copy()
