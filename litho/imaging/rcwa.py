"""二维周期单层二值吸收体的全矢量 Fourier 模态法，膜系从下方终接。

+z 指向基底，时间因子 exp(-iωt)。横向采用 optics 的负指数合成，
级次按 y、x 排列。参考面在吸收层顶面。所有尺寸为 nm。
每轴只保留 |m| <= h（晶圆侧 h/size 周期/nm）。普通 Fourier
分解在介电跳变处有 Gibbs 振铃，尤其窄线和高反差材料须检查增阶收敛。
"""
import ctypes
import sys
import threading
from contextlib import contextmanager
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import scipy
from scipy import fft

from litho.core.precision import MAX_ORDER
from litho.imaging.multilayer import reflection
from litho.imaging.rcwa_linalg import run_backend


def _blas_control():
    """只查已加载的 Windows SciPy wheel DLL，不加载路径上的其他库。"""
    if sys.platform == "win32":
        get_handle = ctypes.WinDLL("kernel32").GetModuleHandleW
        get_handle.restype = ctypes.c_void_p
        get_handle.argtypes = [ctypes.c_wchar_p]
        folder = Path(scipy.__file__).parent.parent / "scipy.libs"
        for dll in folder.glob("*openblas*.dll"):
            handle = get_handle(dll.name)
            if handle:
                lib = ctypes.CDLL(dll.name, handle=handle)
                try:
                    return lib.scipy_openblas_get_num_threads, lib.scipy_openblas_set_num_threads
                except AttributeError:
                    continue
    return None


_BLAS = _blas_control()
_lock = threading.Lock()
_active = 0
_previous = 1


@contextmanager
def _single_thread():
    # OpenBLAS 的开关为进程级，重叠的调用全部结束后才恢复。
    global _active, _previous
    if _BLAS is None:
        yield
        return
    get, set_threads = _BLAS
    with _lock:
        if not _active:
            _previous = get()
            if _previous != 1:
                set_threads(1)
        _active += 1
    try:
        yield
    finally:
        with _lock:
            _active -= 1
            if not _active and _previous != 1:
                set_threads(_previous)


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("RCWA 计算已取消")


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(float(x)):
        raise ValueError(f"{name} 须为有限实数")
    return float(x)


def _geometry(c, sx, sy):
    mag = _real(c.get("mag", 4), "mag")
    size = _real(c.get("size", 256), "size")
    wavelength = _real(c.get("wavelength", 13.5), "wavelength")
    na = _real(c.get("na", .33), "na")
    angle = _real(c.get("angle", 6), "angle")
    axis = c.get("mask_axis", "x")
    height = _real(c.get("mask_height", 60), "mask_height")
    if min(mag, size, wavelength) <= 0 or not 0 < na <= 1 or height < 0:
        raise ValueError("倍率、视野、波长须为正，0 < NA <= 1，吸收层高度须非负")
    if axis not in ("x", "y") or abs(angle) >= 90:
        raise ValueError("mask_axis 须为 x 或 y，入射角绝对值须小于 90 度")
    # 时间因子 exp(-iωt)，横向按负指数合成。物理入射指向 +X/+Y
    # 对应负的频谱坐标；照明源与级次继续用成像器的瞳坐标。
    chief = -np.sin(np.deg2rad(angle))
    x = _real(sx, "sx") * na / mag + (chief if axis == "x" else 0.)
    y = _real(sy, "sy") * na / mag + (chief if axis == "y" else 0.)
    if np.hypot(x, y) >= 1:
        raise ValueError("入射方向须为真空传播波")
    return x, y, wavelength / (size * mag), 2*np.pi*height / wavelength


def _basis(x, y, u):
    """最小旋转 xy 到局部 s、p；两传播方向的 p 采用同一切向符号。"""
    scale = np.where(u == 0, 1., u)
    a, b = np.where(u == 0, 1., x/scale), y/scale
    return np.stack((-b, a, a, b), axis=-1).reshape(np.shape(u) + (2, 2))


def _uniform(c, x, y, depth, index):
    u = np.hypot(x, y)
    q0 = np.sqrt((1-u)*(1+u))
    r = np.array(reflection(c, u))
    if index == 1 or depth == 0:
        r *= np.exp(2j*q0*depth)
    else:
        # 匀质吸收体的解析极限。给特征矩阵乘公共相位，避免增长指数；
        # 层内恰好截止时 sin(q*d)/q 取极限 d。
        eps = index**2
        q = np.sqrt((index-u)*(index+u) + 0j)
        t = .5*np.expm1(2j*q*depth)
        b = -t/q if q else -1j*depth
        adm = np.array([q0, 1/q0])
        e, f = 1+r, adm*(1-r)
        top_e = (1+t)*e + b*np.array([1, q*q/eps])*f
        top_f = (1+t)*f + b*np.array([q*q, eps])*e
        r = (adm*top_e-top_f) / (adm*top_e+top_f)
    rot = _basis(x, y, u)
    return rot.T @ (r[:, None]*rot)


def clear(c, sx, sy):
    """返回全透明零级功率基 Jones，包含真空层往返相位，未做清场归一。"""
    x, y, _, depth = _geometry(c, sx, sy)
    return _uniform(c, x, y, depth, 1.)


def _convolution(mask, index, mx, my):
    # 对每个像素精确积分。以第一个像素中心为原点，不加半像素相位。
    # 差阶可高于输入 Nyquist，只有 DFT 样值取模，sinc 按真实差阶。
    ny, nx = mask.shape
    spectrum = fft.ifft2(mask.real.astype(np.float64, copy=False), workers=1)
    # 先在小差阶表上积分，再索引成卷积矩阵，避免多份 n×n 浮点临时量。
    rx, ry = np.ptp(mx), np.ptp(my)
    dx, dy = np.arange(-rx, rx+1), np.arange(-ry, ry+1)[:, None]
    fill = spectrum[dy % ny, dx % nx] * np.sinc(dy/ny) * np.sinc(dx/nx)
    eps = index**2
    coeff = (1-eps)*fill
    coeff[ry, rx] += eps
    return coeff[my[:, None]-my+ry, mx[:, None]-mx+rx]


def _modes(eps, x, y, cancel, alg=None, *, limiting=False):
    """消去 Ez、Hz 后，dE/d(k0 z)=i P F，dF/d(k0 z)=i Q E，F=(Hy,-Hx)。"""
    n = x.size
    if alg is None:
        return run_backend({}, 2*n, lambda a: _modes(eps, x, y, cancel, a, limiting=limiting))

    # 先截断介电常数卷积，再求解纵向位移场约束。
    _check(cancel)
    inv = alg.solve(eps, np.eye(n, dtype=complex, order="F"))
    _check(cancel)
    # h=20 时每个二维全矢量矩阵约 172 MiB。直接填块，避免拼接副本。
    p = np.empty((2*n, 2*n), complex, order="F")
    for i, k in ((0, x), (n, y)):
        block = p[i:i+n]
        np.multiply(-k[:, None], inv, out=block[:, :n])
        np.multiply(block[:, :n], y, out=block[:, n:])
        block[:, :n] *= x
    del block, inv
    d = np.arange(n)
    p[d, d] += 1
    p[n+d, n+d] += 1
    q = np.zeros_like(p)
    q[:n, :n] = q[n:, n:] = eps
    q[d, d] -= y*y
    q[n+d, n+d] -= x*x
    q[d, n+d] = q[n+d, d] = x*y
    _check(cancel)
    squared = alg.gemm(p, q)
    del p
    _check(cancel)
    values, e = alg.eig(squared)
    del squared
    _check(cancel)
    # 在层内截止点，±kz 两支合并，Q E/kz 不再唯一。只在舍入精度
    # 范围内取一次被动侧极限，保留原本无损材料的常规传播解。
    if not limiting and np.any(abs(values) < 1e-14):
        del q, e
        shifted = eps.astype(complex)
        shifted[d, d] += 1e-13j
        return _modes(shifted, x, y, cancel, alg, limiting=True)
    kz = np.sqrt(values)
    kz[kz.imag < 0] *= -1
    # 实传播模态的舍入虚部可能随机选中反向支，导致底面方程病态。
    real = (kz.real < 0) & (kz.imag < 1e-13*abs(kz.real))
    kz[real] = -kz[real].real
    if np.any(kz == 0):
        raise np.linalg.LinAlgError("RCWA 层内截止模态退化")
    f = alg.gemm(q, e)
    _check(cancel)
    f /= kz
    return kz, e, f


def _rotate(modes, rot):
    x, y = np.split(modes, 2)
    result = np.empty_like(modes)
    for dst, row in zip(np.split(result, 2), rot.transpose(1, 0, 2)):
        np.multiply(row[:, :1], x, out=dst)
        dst += row[:, 1:]*y
    return result


def _pattern(c, eps, x, y, depth, cancel, alg=None):
    n = x.size
    if alg is None:
        return run_backend(c, 2*n, lambda alg: _pattern(c, eps, x, y, depth, cancel, alg))
    mid = n//2
    u = np.hypot(x, y)
    rot = _basis(x, y, u)
    vacuum = np.sqrt((1-u)*(1+u) + 0j)
    # 恰掠射的真空 TMM 反射退化为 ±1，取相邻传播侧极限恢复负载。
    load_u = np.where(u == 1., 1.-1e-14, u)
    load_q = np.sqrt((1-load_u)*(1+load_u) + 0j)
    r = np.concatenate(reflection(c, load_u))[:, None]
    kz, e, f = _modes(eps, x, y, cancel, alg)
    e = _rotate(e, rot)
    _check(cancel)
    f = _rotate(f, rot)
    phase = np.exp(1j*depth*kz)

    # 上行振幅在底面定义，下行振幅在顶面定义。消去底面上行波；
    # s 行使用 F ± q0 E，p 行使用 q0 F ± E，避免掠射时除以 q0。
    def boundary(q, reflectivity):
        ones = np.ones(n)
        a = (np.concatenate((q, ones))[:, None]*(1-reflectivity))*e
        b = (np.concatenate((ones, q))[:, None]*(1+reflectivity))*f
        total = b+a
        b -= a
        return total, b

    _check(cancel)
    lhs, rhs = boundary(load_q, r)
    _check(cancel)
    back = alg.solve(lhs, rhs)
    del lhs, rhs
    _check(cancel)
    back *= phase
    back *= phase[:, None]
    _check(cancel)

    system, diff = boundary(vacuum, 0.)
    _check(cancel)
    system -= alg.gemm(diff, back)
    del diff
    _check(cancel)
    root = np.sqrt(vacuum)[:, None]
    drive = np.zeros((2*n, 2), complex)
    drive[[mid, n+mid]] = 2*root[mid]*rot[mid]
    down = alg.solve(system, drive)
    del system
    _check(cancel)
    up = alg.gemm(back, down)
    del back
    _check(cancel)
    # 从总场中减去入射。s 取 E，p 取 -F，均无 1/q0 奇点。
    out = np.empty((n, 2, 2), complex)
    out[:, 0] = root*alg.gemm(e[:n], down+up)
    _check(cancel)
    out[:, 1] = -root*alg.gemm(f[n:], down-up)
    out[mid, 0] -= rot[mid, 0]
    out[mid, 1] += rot[mid, 1]
    return rot.transpose(0, 2, 1) @ out


def _orders(mask, h):
    # 平移不变轴上的卷积按级次分块，只有入射所在的零级块被激励。
    # 仅消去该轴的非零衍射级，不消去入射波矢分量或任何偏振分量。
    orders = np.arange(-h, h+1)
    if np.all(mask == mask[:1, :]):
        return mask[:1, :], orders, np.zeros_like(orders)
    if np.all(mask == mask[:, :1]):
        return mask[:, :1], np.zeros_like(orders), orders
    mx, my = np.meshgrid(orders, orders)
    return mask, mx.ravel(), my.ravel()


def solve(c, mask, sx, sy, cancel=None):
    """返回 [my+h,mx+h,出,入] 复 Jones，mask[y,x] 的 1 表示开口。

    真空传播级以法向单位功率归一。倏逝级按复数延拓，恰掠射级置零，
    统计能量时仅计传播级。有限阶截断不等于瞳孔裁剪。
    轴向一维条纹仅求解不变轴的零级，返回时沿该轴其余级次补零。
    """
    _check(cancel)
    h = c.get("rcwa_order", 3)
    if isinstance(h, bool) or not isinstance(h, Integral) or not 1 <= h <= MAX_ORDER:
        raise ValueError(f"rcwa_order 须为 1..{MAX_ORDER} 的整数")
    h = int(h)
    x, y, step, depth = _geometry(c, sx, sy)
    index = complex(_real(c.get("absorber_n", .95), "absorber_n"),
                    _real(c.get("absorber_k", .03), "absorber_k"))
    if index.real <= 0 or index.imag < 0:
        raise ValueError("吸收层须满足 n > 0 且 k >= 0")
    mask = np.asarray(mask)
    if (mask.ndim != 2 or not mask.size or mask.dtype.kind not in "biufc"
            or not np.all((mask == 0) | (mask == 1))):
        raise ValueError("RCWA 需要非空二维 0/1 掩模")
    side = 2*h+1
    shape = (side, side, 2, 2)
    result = np.zeros(shape, complex)
    transparent = not depth or index == 1 or mask.all()
    if transparent or not mask.any():
        result[h, h] = _uniform(c, x, y, depth, 1. if transparent else index)
    else:
        mask, mx, my = _orders(mask, h)
        _check(cancel)
        eps = _convolution(mask, index, mx, my)
        _check(cancel)
        with _single_thread(), np.errstate(under="ignore"):
            amplitudes = _pattern(c, eps, x+step*mx, y+step*my, depth, cancel)
        result[my+h, mx+h] = amplitudes
    _check(cancel)
    if not np.isfinite(result).all():
        raise FloatingPointError("RCWA 模态解非有限，请检查材料及级次截止")
    return result
