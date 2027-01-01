"""The line angles are in wafer coordinates. Signed orders follow their normals."""
import math
import operator

import numpy as np

LABELS = ("X · V 线条", "Y · H 线条", "↗ +45° 线条", "↘ −45° 线条")
HINT = ("先选实际线条的走向。角度从 +X 逆时针量起，+Y 向上。\n"
        "衍射沿法向展开，正级次方向为 V →、H ↑、+45° ↖、−45° ↗。\n"
        "参考节距沿法向量取。切换分带只重新统计已有频谱，不会旋转版图。")
S = math.sqrt(.5)
_NORMALS = ((1., 0.), (0., 1.), (-S, S), (S, S))


def normal(axis):
    """Return the positive order unit vector in physical, Y-up coordinates."""
    try:
        index = operator.index(axis)
    except TypeError:
        raise ValueError("分带方向无效") from None
    if not 0 <= index < len(_NORMALS):
        raise ValueError("分带方向无效")
    return _NORMALS[index]


def indices(i, j, axis, pitch, size):
    """Nearest signed bands. i, j are integer Fourier bins, not pupil coordinates."""
    normal(axis)
    if not (math.isfinite(pitch) and pitch > 0 and math.isfinite(size) and size > 0):
        raise ValueError("参考节距和版图边长必须为有限正数")
    if axis < 2:
        # Keep the historical arithmetic order for the two axial directions.
        f = i if axis == 0 else j
    else:
        # Combine integer indices before scaling so an entire diagonal has one label.
        f = (j-i if axis == 2 else i+j)*S
    magnitude = np.abs(f)*pitch/size
    if axis >= 2:
        # L and pitch sometimes both contain sqrt(2). A mathematical tie can
        # round just below k+1/2 in float64. Cover only the last few ULPs.
        magnitude = magnitude*(1+4*np.finfo(np.float64).eps)
    return np.floor(magnitude+.5)*np.sign(f)


def default_axis(c):
    """Recognize only our intact parametric geometry, never infer a rotated arbitrary GDS."""
    kind = c.get("pattern", "H")
    if kind == "H":
        return 1
    rows = c.get("layout")
    if (kind == "custom" and isinstance(rows, list) and 2 <= len(rows) <= 256
            and len(rows) % 2 == 0 and c.get("cd", 0) > 0 and c.get("gap", 0) > 0):
        from litho.imaging.diagonal_examples import geometry
        for axis in (2, 3):
            example = geometry(axis, c["cd"], c["gap"], len(rows)//2)
            if rows == example["layout"]:
                return axis
    return 0
