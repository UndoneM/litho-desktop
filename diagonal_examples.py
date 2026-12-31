"""桌面版衍射示例。节距按线条法向计，坐标单位为晶圆侧 nm。"""
from math import sqrt


def geometry(axis, cd, gap, periods):
    """Generate complete periods on both sides of the tiling square."""
    if axis not in (2, 3) or not (0 < cd and 0 < gap and 1 <= periods <= 128):
        raise ValueError("请选择斜线方向，线宽、净间距须为正，每边 1 至 128 个周期。")
    nx_sign = -1 if axis == 2 else 1
    pitch = cd + gap
    size = periods * sqrt(2) * pitch
    half = size / 2
    shapes = []
    for k in range(periods):
        # Intersect the diagonal stripe with both edges and reflect through (0,0).
        center = (k + .5) * pitch
        lo = sqrt(2) * (center - cd / 2) - half
        hi = sqrt(2) * (center + cd / 2) - half
        corners = [(lo, half), (hi, half), (half, hi), (half, lo)]
        for side in (1, -1):
            shapes.append({"points": [[side * nx_sign * x, side * y] for x, y in corners]})
    return dict(pattern="custom", layout=shapes, size=size, cd=cd, gap=gap, count=len(shapes))


def examples():
    presets = {}
    for name, axis in (("14 ↗ +45° 线条衍射", 2), ("15 ↘ −45° 线条衍射", 3)):
        presets[name] = dict(
            **geometry(axis, 30., 70., 4), n=512,
            na=.33, wavelength=13.5, source="point", polarization="scalar",
            mask3d_on=False, scan_on=False, apo_on=False, jitter_on=False,
            flare_on=False, oob_on=False,
        )
    return presets
