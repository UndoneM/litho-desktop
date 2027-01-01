"""NXE:3400B reference pupils, reconstructed from public angular envelopes.

See references.md for the figures and the geometric approximations. All fields
are in normalized source coordinates with +Y upwards, not machine recipes.
"""
import math
import operator
from functools import lru_cache

import numpy as np

# Column-major, top to bottom in ASML's 2016 slide 24. Entries hold
# (label, number of repeated lobes, axis angle, half sector width, inner, outer).
# For curved lobes the radial bounds are circular intersections instead.
_PROFILES = (
    ("外环", 4, 0, 45, .65, .90),
    ("低 σ 环", 4, 0, 45, .20, .65),
    ("常规宽环", 4, 0, 45, .20, .90),
    ("轴向扇区四极", 4, 0, 22.5, .20, .90),
    ("对角扇区四极", 4, 45, 22.5, .20, .90),
    ("扇区双极 Y", 2, 90, 45, .20, .90),
    ("扇区双极 X", 2, 0, 45, .20, .90),
    ("曲边六极 Y", 6, 30, 30, 0, 1),
    ("曲边六极 X", 6, 0, 30, 0, 1),
    ("菱形四极", 4, 45, 45, 0, 1),
    ("叶形双极 Y", 2, 90, 45, 0, 1),
    ("叶形双极 X", 2, 0, 45, 0, 1),
    ("小圆盘", 4, 0, 45, 0, math.sqrt(.2)),
    ("满圆盘", 4, 0, 45, 0, 1),
    ("叶形 Y +30°", 2, 120, 45, 0, 1),
    ("叶形 Y −30°", 2, 60, 45, 0, 1),
    ("叶形 X +30°", 2, 30, 45, 0, 1),
    ("叶形 X −30°", 2, -30, 45, 0, 1),
    ("叶形 Y +22°", 2, 112, 45, 0, 1),
    ("叶形 Y −22°", 2, 68, 45, 0, 1),
    ("叶形 X +22°", 2, 22, 45, 0, 1),
    ("叶形 X −22°", 2, -22, 45, 0, 1),
)
MODES = {f"nxe{i:02}": f"{i:02} · {p[0]}" for i, p in enumerate(_PROFILES, 1)}
_BINS = 2048


def _centers(i):
    if i in (8, 9):
        return ((1.46, -30.), (1.46, 30.))
    if i == 10:
        return ((1.105, -45.), (1.105, 45.), (math.sqrt(2)*1.105, 0.))
    if i in (11, 12) or i >= 15:
        return ((13.5/(.33*26), 0.),)
    return ()


def _limits(i, angle):
    """Intersect one radial ray with the base aperture and shifted unit disks."""
    _, _, _, _, inner, outer = _PROFILES[i-1]
    lo, hi = np.full_like(angle, inner), np.full_like(angle, outer)
    for distance, offset in _centers(i):
        theta = angle - math.radians(offset)
        u = distance*np.cos(theta)
        h2 = 1-(distance*np.sin(theta))**2
        h = np.sqrt(np.maximum(0., h2))
        lo = np.maximum(lo, u-h)
        hi = np.minimum(hi, np.where(h2 >= 0., u+h, -1.))
    return lo, hi


@lru_cache(maxsize=22)
def _distribution(i):
    step = math.radians(_PROFILES[i-1][3])/_BINS
    lo, hi = _limits(i, (np.arange(_BINS)+.5)*step)
    # The polar area between the two boundaries is proportional to d(r^2).
    area = np.where(hi > lo, hi**2-lo**2, 0.)
    return step, np.r_[0., np.cumsum(area)]


def samples(mode, count):
    """Return independent, equal-weight triples. Round to a complete symmetry orbit."""
    if mode not in MODES:
        raise ValueError("未知参考照明")
    count = operator.index(count)
    if not 1 <= count <= 65536:
        raise ValueError("目标方向数须在 1～65536 之间")
    i = int(mode[3:])
    _, folds, angle, _, _, _ = _PROFILES[i-1]
    orbit = folds*2
    n = max(1, min(65536//orbit, (count+orbit//2)//orbit))
    k = np.arange(n)
    step, cdf = _distribution(i)
    mass = (k+.5)*cdf[-1]/n
    b = np.searchsorted(cdf, mass, side="right")-1
    theta = step*(b+(mass-cdf[b])/(cdf[b+1]-cdf[b]))
    lo, hi = _limits(i, theta)
    # Use a coprime stride to permute radial strata without concentrating on a diagonal.
    stride = max(1, math.floor(n*.6180339887498949+.5))
    while math.gcd(n, stride) != 1:
        stride -= 1
    v = ((k*stride+n//3) % n+.5)/n
    radius = np.sqrt(lo**2 + v*(hi**2-lo**2))
    if np.any(hi <= lo):
        raise ArithmeticError("归一化照明区域为空")
    t = (math.radians(angle)+np.arange(folds)[:, None, None]*(2*math.pi/folds)
         +np.array([1., -1.])[None, :, None]*theta)
    p = np.empty((folds, 2, n, 3))
    p[..., 0] = np.cos(t)*radius
    p[..., 1] = np.sin(t)*radius
    p[..., 2] = 1/(orbit*n)
    return p.reshape(-1, 3)
