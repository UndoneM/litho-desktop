"""周期掩模的相关边缘位移和埋藏界面局部复反射。见 docs/MASK_PHYSICS.md。

横向长度为晶圆侧 nm，膜厚和界面高度为掩模侧 nm。只处理掩模，
不修改配置、清场定标或既有 RCWA 谱。行、列分别沿 +Y、+X。
"""
from numbers import Integral

import numpy as np
from scipy import fft
from scipy.interpolate import CubicSpline

from . import multilayer as ml, rcwa


def _grid(mask, *, binary):
    a = np.asarray(mask)
    if a.ndim != 2 or not a.size or len(a) != a.shape[1] or a.dtype.kind not in "biufc":
        raise ValueError("需要非空方形数值掩模")
    for start in range(0, len(a), 64):
        block = a[start:start+64]
        if binary:
            if not np.all((block == 0) | (block == 1)):
                raise ValueError("掩模边缘位移和 RCWA 需要 0/1 二值掩模")
        elif not np.isfinite(block).all():
            raise ValueError("薄掩模必须有限")
    return a


def _displacement(rng, n, corr, rms):
    """周期高斯位移，单位为像素。去除平移后对每个分量定标。"""
    noise = rng.standard_normal((n, n), dtype=np.float32)
    freq = fft.rfft2(noise, workers=1)
    del noise
    # 功率谱 exp[-(π L f)²]，故直边上的协方差约为 exp[-(r/L)²]。
    # 以首个非零频率为基准，L 远大于视场时仍保留该频率的能量。
    scale = .5*(np.pi*corr/n)**2
    k = np.arange(n//2+1, dtype=float)
    with np.errstate(under="ignore"):
        w = np.exp(-scale*np.maximum(k*k-1, 0)).astype(np.float32)
        freq *= w
        freq *= w[np.minimum(np.arange(n), n-np.arange(n)), None]
        freq[1:, 1:] *= np.float32(np.exp(-scale))
    freq[0, 0] = 0
    field = fft.irfft2(freq, s=(n, n), workers=1, overwrite_x=True)
    del freq
    length = np.sqrt(np.einsum("ij,ij->", field, field, dtype=np.float64))
    if not length:
        raise FloatingPointError("无法归一化边缘位移")
    field *= rms*n/length
    np.rint(field, out=field)
    np.remainder(field, n, out=field)
    return field.astype(np.int16 if n <= 32768 else np.int32)


def roughen(c, mask):
    """逆向最近邻采样。只扰动二值边界，保留输入 dtype；RMS 是量化前的值。"""
    if not c.get("edge_roughness_on", False):
        return np.asarray(mask)
    rms = ml._real(c.get("edge_rms_nm", 1.), "edge_rms_nm")
    a = _grid(mask, binary=True)
    if not rms or a.all() or not a.any():
        return a
    corr = ml._real(c.get("edge_corr_nm", 10.), "edge_corr_nm", positive=True)
    seed = c.get("edge_seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("edge_seed 须为非负整数")
    n = len(a)
    pitch = ml._real(c.get("size", 256.), "size", positive=True)/n
    rng = np.random.default_rng(seed)
    dx = _displacement(rng, n, corr/pitch, rms/pitch)
    dy = _displacement(rng, n, corr/pitch, rms/pitch)
    result = np.empty_like(a)
    axis = np.arange(n, dtype=np.int32)
    for start in range(0, n, 64):
        rows = slice(start, start+64)
        result[rows] = a[(axis[rows, None]-dy[rows]) % n, (axis-dx[rows]) % n]
    return result


def _layers(c, height):
    """保留显式膜序列中的真空层。基底界面移动时只有最后一层改变厚度。"""
    if "ml_layers" in c:
        if not isinstance(c["ml_layers"], (tuple, list)):
            raise ValueError("ml_layers 须为层列表")
        layers = []
        for row in c["ml_layers"]:
            layer, _, gap = ml._stack({"ml_layers": [row]})
            if not layer and not gap:
                raise ValueError("缺陷模型需要正厚度的膜层，请去掉零厚度层后重新编号")
            layers.append((1., gap) if gap else layer[0])
    else:
        period, count, _ = ml._stack(c)
        if count > 500:
            raise ValueError("ml_pairs 不可超过 500")
        layers = list(period)*count
    k = c.get("defect_depth", 5)
    if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= len(layers):
        raise ValueError(f"defect_depth 须指向已有膜层后的界面，当前有 {len(layers)} 层")
    if height > layers[k-1][1] or (k < len(layers) and -height > layers[k][1]):
        raise ValueError("缺陷高度使相邻膜层交叉，请减小绝对高度或调整界面层号")
    return layers, k


@np.errstate(under="ignore")
def _response(c, sx, sy, height, covered, cancel):
    """按峰高比例查复振幅差。直接对移动的两层做向量化特征矩阵递推。"""
    x, y, step, depth = rcwa._geometry(c, sx, sy)
    u = np.hypot(x, y)
    q0 = np.sqrt((1-u)*(1+u))
    wavelength = c.get("wavelength", 13.5)
    sub = ml._index(c.get("ml_substrate", ml._SI), "ml_substrate")
    qs = ml._q(sub, u)
    layers, k = _layers(c, height)

    # 只让会改变厚度的一至两层带高度采样维，固定上下膜段按标量算一次。
    def fixed(segment):
        ms = mp = (1., 0., 0., 1.)
        for start in range(0, len(segment), 32):
            rcwa._check(cancel)
            a, b = ml._matrices(segment[start:start+32], 1, u, wavelength)
            ms, mp = ml._product(ms, a), ml._product(mp, b)
        return ms, mp

    above = fixed(layers[:k-1])
    below = fixed(layers[k+1:])
    top = [1.]
    if covered and depth:
        index = complex(ml._real(c.get("absorber_n", .95), "absorber_n", positive=True),
                        ml._real(c.get("absorber_k", .03), "absorber_k"))
        if index != 1:
            top.append(index)

    def sample(t):
        n, d = layers[k-1]
        local = [(n, d-height*t)]
        if k < len(layers):
            n, d = layers[k]
            local.append((n, d+height*t))
        # 整个膜堆只算一次，再分别终接开口真空和吸收体。参考面同 rcwa。
        ms, mp = ml._matrices(local, 1, np.full_like(t, u), wavelength)
        ms = ml._product(above[0], ml._product(ms, below[0]))
        mp = ml._product(above[1], ml._product(mp, below[1]))
        values = []
        for material in top:
            rcwa._check(cancel)
            a, b = ml._matrices([(material, c.get("mask_height", 60.))], 1, u, wavelength)
            rs = ml._amplitude(ml._product(a, ms), q0, qs, False)
            rp = -ml._amplitude(ml._product(b, mp), q0, qs/sub**2, False)
            values.append(np.stack((rs, rs if not u else rp), axis=-1))
        return np.stack(values, axis=1)

    # 用嵌套网格的中点检验插值，短波或高反差自定义膜堆可能需要加密。
    for steps in (128, 512, 2048, 8192):
        rcwa._check(cancel)
        t = np.linspace(0., 1., steps+1)
        r = sample(t)
        if not np.isfinite(r).all():
            raise FloatingPointError("缺陷局部复反射非有限")
        delta = r-r[0]
        check = CubicSpline(t[::2], delta[::2])
        if np.max(abs(check(t[1::2])-delta[1::2])) <= 1e-9:
            break
    else:
        raise ValueError("缺陷高度方向的复反射未收敛，请检查波长和膜系")
    if not covered:
        # 薄掩模为相对振幅，投影到无缺陷开口的复偏振响应上。
        ref = r[0, 0]
        power = np.vdot(ref, ref).real
        if power < 1e-24:
            raise ValueError("开口反射接近零，无法定义薄掩模相对缺陷振幅")
        delta = (delta[:, 0] @ ref.conj())/power
    return CubicSpline(t, delta), rcwa._basis(x, y, u), (x, y, step)


def _profile(c, n):
    """周期最近像高斯，返回非忽略区域的两个轴及一维积分权重。"""
    size = ml._real(c.get("size", 256.), "size", positive=True)
    radius = ml._real(c.get("defect_radius_nm", 12.), "defect_radius_nm", positive=True)
    pitch = size/n
    axis = (np.arange(n)-(n-1)/2)*pitch
    # 窄于像素时对像素内的复场差求积，避免尖峰在相邻像素间消失。
    coarse = radius < pitch
    if coarse:
        nodes, weights = np.polynomial.legendre.leggauss(16)
        nodes = ((nodes + np.arange(-3, 4, 2)[:, None])/4).ravel()
        weights = np.tile(weights/4, 4)

    def along(name):
        center = rcwa._real(c.get(name, 0.), name)
        dist = ((axis-center+size/2) % size-size/2)/radius
        half = .5*pitch/radius if coarse else 0.
        idx = np.flatnonzero(abs(dist) < 9+half)
        z = dist[idx, None]
        if not coarse:
            return idx, np.exp(-.5*z*z), np.ones_like(z)
        lo, hi = np.maximum(-9., z-half), np.minimum(9., z+half)
        p = (lo+hi+(hi-lo)*nodes)/2
        return idx, np.exp(-.5*p*p), weights*(hi-lo)/(4*half)

    return along("defect_y_nm"), along("defect_x_nm")


def _blocks(c, a, curve, cancel):
    """仅生成小行带，避免建立 n×n×2×2 复场。"""
    (iy, gy, wy), (ix, gx, wx) = _profile(c, len(a))
    step = min(64, max(1, 65536//(len(ix)*gx.shape[1]**2)))
    for start in range(0, len(iy), step):
        rcwa._check(cancel)
        band = slice(start, start+step)
        rows = iy[band]
        if gx.shape[1] == 1:
            value = curve(gy[band]*gx.T)
        else:
            v = curve(gy[band, None, :, None]*gx[None, :, None, :])
            value = np.einsum("ijab...,ia,jb->ij...", v, wy[band], wx)
        if value.ndim == 4:
            if value.shape[2] == 2:
                opaque = a[np.ix_(rows, ix)] == 0
                value = np.where(opaque[..., None], value[:, :, 1], value[:, :, 0])
            else:
                value = value[:, :, 0]
        yield rows, ix, value


def _height(c):
    if not c.get("defect_on", False):
        return 0.
    return rcwa._real(c.get("defect_height_nm", .5), "defect_height_nm")


def thin_defect(c, mask, sx, sy, cancel=None):
    """非 RCWA 的相对复振幅，保留不透明零值和原有局部复相位。"""
    rcwa._check(cancel)
    a = np.asarray(mask)
    dtype = a.dtype if a.dtype.kind == "c" else np.dtype(np.complex128)
    height = _height(c)
    if not height:
        return a.astype(dtype, copy=False)
    a = _grid(a, binary=False)
    curve, _, _ = _response(c, sx, sy, height, False, cancel)
    result = a.astype(dtype)
    for rows, ix, delta in _blocks(c, a, curve, cancel):
        result[np.ix_(rows, ix)] *= 1+delta
    rcwa._check(cancel)
    return result


def apply_defect(c, mask, sx, sy, matrix, cancel=None):
    """在全域或已拼合的去载波谱 [my+h,mx+h,出,入] 上加一次局部场差。"""
    rcwa._check(cancel)
    base = np.asarray(matrix)
    height = _height(c)
    if not height:
        return base
    if (base.ndim != 4 or base.shape[0] != base.shape[1] or len(base) % 2 != 1
            or base.shape[2:] != (2, 2) or base.dtype.kind != "c"):
        raise ValueError("需要奇数边长的方形 2×2 复 Jones 谱")
    a = _grid(mask, binary=True)
    curve, rot, (x, y, step) = _response(c, sx, sy, height, True, cancel)
    n, h = len(a), len(base)//2
    keep = min(h, (n-1)//2)
    orders = np.arange(-keep, keep+1)
    # 正指数分析，首像素中心为原点。先截取 x 级，再分列带对 y 分析。
    partial = np.zeros((n, len(orders), 2), complex)
    for rows, ix, delta in _blocks(c, a, curve, cancel):
        band = np.zeros((len(rows), 2, n), complex)
        band[:, :, ix] = delta.transpose(0, 2, 1)
        spec = fft.ifft(band, axis=-1, overwrite_x=True, workers=1)
        partial[rows] = spec[:, :, orders].transpose(0, 2, 1)
    result = base.copy()
    for start in range(0, len(orders), 32):
        rcwa._check(cancel)
        cols = orders[start:start+32]
        values = fft.ifft(partial[:, start:start+32], axis=0, overwrite_x=True, workers=1)[orders]
        # 固定入射方向的局部平面近似仅用于传播级，保留原解中的近场。
        values[np.hypot(x+step*cols, y+step*orders[:, None]) >= 1] = 0.
        change = rot.T @ (values[..., None]*rot)
        result[np.ix_(h+orders, h+cols)] += change
    rcwa._check(cancel)
    return result
