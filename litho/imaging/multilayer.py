"""真空到半无限基底的各向同性多层膜。长度 nm，时间因子 exp(-iωt)。

+z 朝向基底，N = n + iκ。默认 Mo/Si 光学常数固定在 13.5 nm，
改变波长只改变传播相位。反射复振幅以顶面、固定切向电场为基准。
"""
import math
from numbers import Complex, Integral, Real

import numpy as np


_SI = 0.999 + 0.00182j
_PERIOD = ((_SI, 4.17), (0.923 + 0.00622j, 2.78))


def _real(value, name, *, positive=False):
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} 须为实数")
    try:
        x = float(value)
    except OverflowError:
        raise ValueError(f"{name} 超出浮点数范围") from None
    if not math.isfinite(x) or x < 0 or (positive and x == 0):
        raise ValueError(name + (" 须为有限正实数" if positive else " 须为有限非负实数"))
    return x


def _index(value, name):
    if isinstance(value, Complex) and not isinstance(value, bool):
        n, k = value.real, value.imag
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        n, k = value
    else:
        raise ValueError(f"{name} 须为折射率或 [n, k]")
    return complex(_real(n, name + ".n", positive=True), _real(k, name + ".k"))


def _stack(c):
    if "ml_layers" not in c:
        count = c.get("ml_pairs", 40)
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("ml_pairs 须为非负整数")
        return _PERIOD, int(count), 0.

    if not isinstance(c["ml_layers"], (list, tuple)):
        raise ValueError("ml_layers 须为层列表")
    layers = []
    gap = 0.
    for i, layer in enumerate(c["ml_layers"]):
        name = f"ml_layers[{i}]"
        if isinstance(layer, dict) and {"n", "k", "d"} <= layer.keys():
            index, d = (layer["n"], layer["k"]), layer["d"]
        elif isinstance(layer, (tuple, list)) and len(layer) == 3:
            index, d = layer[:2], layer[2]
        elif isinstance(layer, (tuple, list)) and len(layer) == 2:
            index, d = layer
        else:
            raise ValueError(f"{name} 须给出 n、k、d 或 (复折射率, d)")
        index = _index(index, name)
        d = _real(d, name + ".d")
        # 顶部真空层单独平移参考面，避免强倏逝波的微小反射被相减舍入。
        if not layers and index == 1:
            gap += d
        elif d:
            layers.append((index, d))
    return layers, 1, gap


def _q(index, u):
    # q = kz/k0。正虚部对应向下衰减，分解平方差保留临界角附近精度。
    return np.sqrt((index - u) * (index + u) + 0j)


def _product(left, right):
    """逐级次相乘并除去公共尺度；反射只依赖场分量的比值。"""
    a, b, c, d = left
    e, f, g, h = right
    aa, bb = a*e + b*g, a*f + b*h
    cc, dd = c*e + d*g, c*f + d*h
    scale = np.maximum(np.maximum(abs(aa), abs(bb)), np.maximum(abs(cc), abs(dd)))
    return aa/scale, bb/scale, cc/scale, dd/scale


def _power(matrix, count):
    """按周期二进制分解，避免逐对展开默认膜堆。"""
    result = None
    while count:
        if count & 1:
            result = matrix if result is None else _product(result, matrix)
        count >>= 1
        if count:
            matrix = _product(matrix, matrix)
    return result


def _matrices(layers, count, u, wavelength):
    # 从底面传到顶面。s 使用 (E, H)，p 交换为 (H, E)，
    # 两者的向下行波第二分量/第一分量分别为 q、q/N²。
    ms = mp = (1., 0., 0., 1.)
    if not count:
        return ms, mp
    for index, thickness in layers:
        q = _q(index, u)
        eps = index*index
        length = 2*np.pi * (thickness / wavelength)
        # 整个特征矩阵乘 exp(iδ)，仅计算模长 <= 1 的 exp(2iδ)。
        # δ = q k0 d。q = 0 时 -i exp(iδ) sin(δ)/q 的极限为 -i k0 d。
        half = 0.5 * np.expm1(2j * length * q)
        a = 1 + half
        b = np.divide(-half, q, out=np.full_like(q, -1j*length), where=q != 0)
        c = -half*q
        ms = _product(ms, (a, b, c, a))
        mp = _product(mp, (a, b*eps, c/eps, a))
    return _power(ms, count), _power(mp, count)


def _amplitude(matrix, q0, load, lossless):
    a, b, c, d = matrix
    field = a + b*load
    x = q0 * field
    y = c + d*load
    if lossless:
        # 只在恰好掠射时判断共振，容许半波相位的舍入残差。
        # 若分子分母同为零，取 q0 一阶项。仅真空基底有 load'=1。
        matched = (q0 == 0) & (abs(y) <= 16*np.finfo(float).eps*abs(field))
        x = np.where(matched, field, x)
        y = np.where(matched, np.where(load == 0, d, 0.), y)
    return (x - y) / (x + y)


def reflection(c, sin_theta, wavelength=None):
    """返回顶面切向电场 (rs, rp)，标量为 complex，数组保持形状和 complex128。

    sin_theta = |k_parallel|/k0，允许有符号输入及大于 1 的倏逝级次。
    ml_layers 按顶面到基底排列，显式 [] 为裸基底，省略时用 ml_pairs
    对 Si/Mo（默认 40 对）。wavelength 参数优先于配置值。
    """
    if not isinstance(c, dict):
        raise ValueError("多层膜配置须为字典")
    if wavelength is None:
        wavelength = c.get("wavelength", 13.5)
    wavelength = _real(wavelength, "wavelength", positive=True)
    substrate = _index(c.get("ml_substrate", _SI), "ml_substrate")
    layers, count, gap = _stack(c)
    u = np.asarray(sin_theta)
    if u.dtype.kind not in "iuf":
        raise ValueError("sin_theta 须为有限实数或实数组")
    u = np.abs(u.astype(np.float64, copy=False))
    if not np.isfinite(u).all():
        raise ValueError("sin_theta 须为有限实数或实数组")

    with np.errstate(under="ignore"):
        q0 = _q(1., u)
        qs = _q(substrate, u)
        ms, mp = _matrices(layers, count, u, wavelength)
        lossless = substrate.imag == 0 and (not count or all(n.imag == 0 for n, _ in layers))
        rs = _amplitude(ms, q0, qs, lossless)
        # p 的反射磁场相对固定切向电场反号，法向两偏振严格一致。
        rp = -_amplitude(mp, q0, qs/(substrate*substrate), lossless)
        if gap:
            phase = np.exp(4j*np.pi * (gap / wavelength) * q0)
            rs, rp = rs*phase, rp*phase
        rp = np.where(u == 0, rs, rp)
    if np.isscalar(sin_theta):
        return complex(rs), complex(rp)
    return np.asarray(rs), rp
