"""Relative irradiance samples along the slit, ordered from -Y to +Y."""
from math import isfinite
import re
import numpy as np


def parse_weights(text, count):
    """Read one sequence, including tabular data pasted from a spreadsheet."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'请按 −Y 到 +Y 输入 {count} 个相对光强值。')
    parts = re.split(r'\s*[,，;；、]\s*|\s+', text.strip())
    if not all(parts):
        raise ValueError('有空白项。暗点请直接填 0。')
    if len(parts) != count:
        raise ValueError(f'需要 {count} 个数，当前有 {len(parts)} 个。')
    result = []
    for i, part in enumerate(parts, 1):
        try:
            value = float(part)
            if not isfinite(value) or value < 0:
                raise ValueError
        except ValueError:
            raise ValueError(f'第 {i} 项应为不小于 0 的有限数值。') from None
        result.append(value)
    if not any(result):
        raise ValueError('光强不能全为 0，请至少点亮一个位置。')
    return result


def format_weights(values):
    """Use decimal values that round-trip imported measurements exactly."""
    return ', '.join(str(float(v)).removesuffix('.0') for v in values)


def preset_weights(profile, count):
    """Sample the same slit bin centres as zernike.fields and scan.illumination."""
    h = (2*np.arange(count)+1-count)/count
    if profile == 'gauss':
        return np.exp(-2*h*h).tolist()
    if profile == 'trap':
        return np.minimum(1, 2-2*abs(h)).tolist()
    if profile == 'flat':
        return [1.0]*count
    raise ValueError('请选择高斯、均匀或梯形分布。')


def resample_weights(values, count):
    """Interpolate at bin centres, retaining isolated bright bins if all are missed."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or values.min() < 0 or not values.max():
        raise ValueError('相对光强须非负且至少一项为正。')
    if len(values) == count:
        return values.tolist()
    p = (np.arange(count)+.5)*len(values)/count-.5
    out = np.interp(p, np.arange(len(values)), values)
    if not out.any():
        # Downsampling may skip an isolated lit sample. Integrate the original
        # piecewise-constant bins instead of manufacturing a dark exposure.
        mass = np.r_[0., np.cumsum(values/values.max())]
        edges = np.linspace(0, len(values), count+1)
        out = np.diff(np.interp(edges, np.arange(len(mass)), mass))*(count/len(values))*values.max()
    return out.tolist()


def sample_positions(count, width):
    """Image-side Y in mm relative to the arc centreline, one centre per bin."""
    return ((2*np.arange(count)+1-count)/count*(width/2)).tolist()


def sampling_text(count, width):
    if count == 1:
        return '仅取狭缝中心 Y = 0 mm'
    points = sample_positions(count, width)
    labels = [f'{y:+.5g}' if y else '0' for y in points]
    span = '、'.join(labels) if count <= 5 else f'{labels[0]} 至 {labels[-1]}'
    return f'点距 {width/count:.5g} mm · Y 位置 {span} mm'


def integration_summary(c):
    """Report the actual quadrature of the saved result, independent of the live UI."""
    if not c.get('scan_on', True):
        return '狭缝积分已关闭 · 仅取中心 1 点（Y = 0 mm）'
    count, width = c.get('scan_count', 5), c.get('slit_width', 2.5)
    profile = c.get('profile', 'gauss')
    name = {'gauss':'高斯', 'flat':'均匀', 'trap':'梯形', 'custom':'自定义'}[profile]
    active = np.count_nonzero(c.get('weights', [])) if profile == 'custom' else count
    if c.get('slit_map_on'):
        col = c.get('slit_column', 7)
        name = f'逐点光强 · 第 {col} 列 X = {(col-7)*2:g} mm'
        active = np.count_nonzero(validate_map(c['slit_map'], count)[:,col-1])
    used = f'（{active} 点有光）' if active != count else ''
    spacing = f'点距 {width/count:.5g} mm' if count > 1 else 'Y = 0 mm'
    return f'狭缝积分 {count} 点{used} · {name} · 像方缝宽 {width:g} mm · {spacing}'


def validate_map(rows, count):
    """Rows run from −Y to +Y. Columns run from X = −12 to +12 mm."""
    try:
        raw = np.asarray(rows)
        if not isinstance(rows, np.ndarray) and any(type(v) is bool for r in rows for v in r):
            raise ValueError
        if raw.dtype.kind not in 'uif' or raw.shape != (count, 13) or not count:
            raise ValueError
        a = raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'狭缝光强矩阵应为 {count} 行 × 13 列数值。') from None
    if not np.isfinite(a).all() or a.min() < 0:
        raise ValueError('狭缝光强须为非负有限数值。')
    dark = np.flatnonzero(a.max(axis=0) == 0)
    if dark.size:
        raise ValueError(f'第 {dark[0]+1} 列光强全为 0。每列至少要有一个亮点。')
    return a


def resize_map(rows, count):
    a = validate_map(rows, len(rows))
    return np.column_stack([resample_weights(col, count) for col in a.T]).tolist()


def column_weights(p, x_mm):
    """Normalize each Y profile first. Interpolate only dose fractions on the planning grid."""
    n, sub = p['samples'], p.get('sub', 1)
    a = validate_map(p['slit_map'], n)
    x = np.asarray(x_mm, dtype=float).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError('X 坐标须为有限值。')
    grid = np.arange(-12., 13., 2.)
    # Each measured X column has its own arbitrary intensity scale. Normalize
    # before interpolating onto the 17 planning columns so no X gain leaks in.
    profile = a/a.max(axis=0)
    profile /= profile.sum(axis=0)
    w = np.column_stack([np.interp(x, grid, row) for row in profile])
    return np.repeat(w/sub, sub, axis=1)
