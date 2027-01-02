"""狭缝逐场空中像的周期平移和穿焦计量。坐标按 (X, Y)，行号增大为 +Y。"""
from dataclasses import dataclass

import numpy as np
from scipy import fft


@dataclass(frozen=True)
class _Reference:
    n: int
    pitch: float
    conjugate: np.ndarray | None


def _image(image):
    a = np.asarray(image)
    if a.ndim != 2 or not len(a) or len(a) != a.shape[1] or np.iscomplexobj(a):
        raise ValueError("空中像须为非空正方形实数数组")
    return a


def _spectrum(a):
    """去直流并归一化。只存实图半谱，大网格用单精度控制工作内存。"""
    lo, hi = float(a.min()), float(a.max())
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > 0 and hi - lo > 1e-12 * hi):
        return None
    n = len(a)
    centered = np.empty(a.shape, dtype=np.float32 if n >= 2048 else np.float64)
    np.subtract(a, a.mean(dtype=np.float64), out=centered, dtype=np.float64)
    f = fft.rfft2(centered, workers=1)
    del centered
    f[0, 0] = 0
    power = sum(np.einsum("ij,ij->", v, v, dtype=np.float64) for v in (f.real, f.imag))
    if not np.isfinite(power) or power <= 0:
        return None
    f /= np.sqrt(power)
    if n % 2 == 0:
        # Nyquist 分量没有可独立测量的正交相位。归一化后再剔除，避免放大残差。
        f[n // 2, :] = f[:, -1] = 0
    # 高频噪声在二阶导数中被频率平方放大，会把低频斜条纹误判成二维图案。
    f[np.abs(f) < np.finfo(f.real.dtype).eps] = 0
    return f


def make_reference(image, size_nm):
    """缓存参考图共轭半谱。size_nm 为整个正方形计算域的边长。"""
    a = _image(image)
    size = float(size_nm)
    if not np.isfinite(size) or size <= 0:
        raise ValueError("视窗边长须为正的有限值")
    f = _spectrum(a)
    if f is not None:
        np.conjugate(f, out=f)
    return _Reference(len(a), size / len(a), f)


def _fit(cross, kx, ky, start):
    """在整数峰附近用周期相关的梯度和 Hessian 做牛顿插值，保留 XY 耦合。"""
    xy = np.array(start, dtype=float)
    for _ in range(8):
        x = np.exp(1j * kx * xy[0])
        y = np.exp(1j * ky * xy[1])
        # 分离两个方向的相位，避免生成整幅相位图或放大的相关图。
        cx = x * np.einsum("ij,i->j", cross, y)
        cy = y * np.einsum("ij,j->i", cross, x)
        cxy = (ky * y) @ np.einsum("ij,j->i", cross, kx * x)
        curvature = np.array([[(kx*kx) @ cx.real, cxy.real],
                              [cxy.real, (ky*ky) @ cy.real]])
        grad = -np.array([kx @ cx.imag, ky @ cy.imag])
        low, high = np.linalg.eigvalsh(curvature)
        if high <= 0:
            return None
        if low < -1e-10 * high:
            # 两轴都接近半像素时，离散峰可能尚在连续峰的凹区外。
            if np.max(np.abs(grad)) < 1e-12 * high:
                return None
            xy += .25 * grad / np.max(np.abs(grad))
            continue
        if low <= 1e-10 * high:
            # 轴向条纹只报告法向。斜条纹只有一个投影，X、Y 均不唯一。
            axis = int(np.argmax(curvature.diagonal()))
            if curvature[1-axis, 1-axis] > 1e-10 * high:
                return None
            delta = np.zeros(2)
            delta[axis] = grad[axis] / curvature[axis, axis]
        else:
            axis = None
            delta = np.linalg.solve(curvature, grad)
        if np.max(np.abs(delta)) < 1e-9:
            if axis is not None:
                xy[1-axis] = np.nan
            return cx.real.sum(), xy
        # 高频图在峰肩处曲率小，限制牛顿步长以免跳过峰顶。
        xy += delta / max(1., 2 * np.max(np.abs(delta)))
        if np.max(np.abs(xy - start)) > 2:
            return None
    return None


def _near_origin(corr):
    """从零位移爬到邻近峰，避免非整像素节距使远处周期副峰采样得更高。"""
    n = len(corr)
    x = y = 0
    for _ in range(n):
        patch = corr[np.ix_([(y-1) % n, y, (y+1) % n], [(x-1) % n, x, (x+1) % n])]
        if patch[1, 1] >= patch.max():
            break
        j, i = divmod(int(patch.argmax()), 3)
        x, y = (x+i-1) % n, (y+j-1) % n
    return x, y


def _ramp(ref, xy_nm):
    """去掉已知倾斜和扫描平移，周期歧义只在剩余量上处理。"""
    x,y=np.asarray(xy_nm,dtype=float)/ref.pitch
    return (np.exp(2j*np.pi*fft.rfftfreq(ref.n)*x),
            np.exp(2j*np.pi*fft.fftfreq(ref.n)*y))


def aligned_template(ref, xy_nm):
    """按已知位移把去直流参考像平移到测量位置，用于检查穿焦反相。"""
    if ref.conjugate is None:
        return None
    px,py=_ramp(ref,xy_nm)
    a=ref.conjugate.conj()
    a*=px.conj()
    a*=py.conj()[:,None]
    return fft.irfft2(a,s=(ref.n,ref.n),workers=1,overwrite_x=True)


def offset_nm(ref, image, origin_nm=None):
    """返回相对参考图的 [dx, dy] nm。等价周期峰选近零解，不可辨方向为 NaN。"""
    a = _image(image)
    n = ref.n
    if len(a) != n:
        raise ValueError("待测图和参考图尺寸不一致")
    missing = np.full(2, np.nan)
    if ref.conjugate is None:
        return missing
    cross = _spectrum(a)
    if cross is None:
        return missing
    cross *= ref.conjugate
    if origin_nm is not None:
        px,py=_ramp(ref,origin_nm)
        cross*=px
        cross*=py[:,None]
    corr = fft.irfft2(cross, s=a.shape, workers=1)
    row, col = divmod(int(corr.argmax()), n)
    tol = 1e-7 if cross.dtype == np.complex64 else 1e-12
    if corr[row, col] * n**2 <= tol:
        return missing
    starts = [(col, row)]
    if col or row:
        near = _near_origin(corr)
        if near != starts[0]:
            starts.append(near)
        if near != (0, 0) and any(1 < v < n-1 for v in near):
            starts.append((0, 0))
    del corr

    # 实半谱的正频率在完整谱中有共轭伙伴，零频列已含正负 Y。
    cross[:, 1:] *= 2
    kx = 2*np.pi * fft.rfftfreq(n)
    ky = 2*np.pi * fft.fftfreq(n)
    # 衍射图常只占很小的频带。丢弃全零行列，减少逐次拟合的访存。
    rows = np.flatnonzero(np.any(cross, axis=1))
    cols = np.flatnonzero(np.any(cross, axis=0))
    if len(rows) * len(cols) < cross.size // 2:
        cross = cross[np.ix_(rows, cols)]
        kx, ky = kx[cols], ky[rows]
    best = None
    for start in starts:
        result = _fit(cross, kx, ky, start)
        if result is None:
            continue
        score, xy = result
        xy = (xy + n/2) % n - n/2
        if best is None or score > best[0] + tol or (
                abs(score - best[0]) <= tol and np.nansum(xy**2) < np.nansum(best[1]**2)):
            best = score, xy
    if best is None:
        return missing
    result=best[1]*ref.pitch
    return result if origin_nm is None else result+origin_nm


def sharpness(image):
    """周期前向差分的梯度能量 / 光强平方和，消除整体光强倍率。暗场返回 NaN。"""
    a = _image(image)
    hi = a.max()
    if not np.isfinite(a.min()) or not np.isfinite(hi) or hi <= 0:
        return np.nan
    energy = gradient = 0.
    # 分块累加，含左右、上下跨周期的像素对。
    for first in range(0, len(a), 64):
        block = np.asarray(a[first:first+64], dtype=float)
        energy += np.einsum("ij,ij->", block, block)
        for axis in (0, 1):
            diff = np.roll(block, -1, axis=axis)
            if axis == 0:
                diff[-1] = a[(first + len(block)) % len(a)]
            diff -= block
            gradient += np.einsum("ij,ij->", diff, diff)
    return float(gradient / energy) if energy > 0 else np.nan


def best_focus(focuses, scores):
    """用唯一内峰及其左右邻点拟合抛物线，支持非等距焦面，禁止外推。"""
    z, s = np.asarray(focuses, dtype=float), np.asarray(scores, dtype=float)
    if z.ndim != 1 or z.shape != s.shape or len(z) < 3:
        return np.nan, "至少需要三个焦面及对应清晰度"
    if not (np.isfinite(z).all() and np.isfinite(s).all()):
        return np.nan, "焦面或清晰度无效"
    order = z.argsort()
    z, s = z[order], s[order]
    if np.any(np.diff(z) <= 0):
        return np.nan, "焦面位置重复"
    i = int(s.argmax())
    tol = 1e-12 * np.max(np.abs(s))
    if np.ptp(s) <= tol:
        return np.nan, "清晰度无明显变化"
    if np.count_nonzero(s[i] - s <= tol) > 1:
        return np.nan, "清晰度峰值不唯一"
    if i == 0 or i == len(z)-1:
        return np.nan, "峰值位于扫焦边界"
    left, right = z[i] - z[i-1], z[i+1] - z[i]
    rise = (s[i] - s[i-1]) / left
    fall = (s[i] - s[i+1]) / right
    peak = z[i] + .5 * (rise * right - fall * left) / (rise + fall)
    if not z[i-1] < peak < z[i+1]:
        return np.nan, "峰值插值无效"
    return float(peak), "三点抛物线插值"
