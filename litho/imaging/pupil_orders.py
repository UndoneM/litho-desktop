"""将所有通光的 (照明方向, 离散频点) 非相干投射到归一化瞳面。"""
import math
import operator

import numpy as np

import litho.imaging.order_axes as order_axes


_BLOCK = 131072
_BANDS = ("all", "dc", "zero", "-1", "+1", "first", "higher", "-2", "+2", "second", "other")


def order_of(data, i, j, axis, pitch):
    """按原始频点在 V、H、+45°、−45° 线条法向上的投影求有符号带次。"""
    return int(order_axes.indices(i, j, axis, float(pitch), data.op.size))


def outside_points(c, beams, axis, pitch):
    """返回瞳外几何参考点 [x, y, m, 源序号, sx, sy]，不参与功率计算。"""
    nx, ny = order_axes.normal(axis)
    wavelength = float(c.get("wavelength", 13.5))
    na = float(c.get("na", .33))
    pitch = float(pitch)
    if not all(math.isfinite(v) and v > 0 for v in (wavelength, na, pitch)):
        raise ValueError("波长、NA 和周期须为有限正数")
    src = np.asarray(beams, dtype=np.float64)
    if not src.size:
        return np.empty((0, 6), dtype=np.float64)
    if src.ndim != 2 or src.shape[1] not in (2, 3) or not np.isfinite(src).all():
        raise ValueError("照明点须为有限的 [sx, sy] 或 [sx, sy, 权重]")
    m = np.arange(-2, 3)
    offsets = m * wavelength / na / pitch
    x = src[:, 0, None] + nx*offsets
    y = src[:, 1, None] + ny*offsets
    outside = x**2 + y**2 > 1 + 3e-12
    if src.shape[1] == 3:
        outside &= src[:, 2, None] > 0
    beam, order = np.nonzero(outside)
    return np.column_stack((x[beam, order], y[beam, order], m[order], beam, src[beam, :2]))


def _keep(m, band):
    if band == "zero":
        return m == 0
    if band in ("-1", "+1", "-2", "+2"):
        return m == int(band)
    if band in ("first", "second"):
        return abs(m) == (1 if band == "first" else 2)
    return abs(m) >= (2 if band == "higher" else 3)


def _labels(m):
    return np.where(abs(m) <= 2, m+2, 5).astype(np.intp, copy=False)


def _selection(op, side, band, axis, pitch, classify=False):
    side = operator.index(side)
    order_axes.normal(axis)
    if side < 2 or band not in _BANDS:
        raise ValueError("瞳面边长至少为 2，分带须为已知名称")
    freq = op.freq
    cols = rows = np.flatnonzero(freq == 0) if band == "dc" else np.arange(len(freq))
    filtered = band not in ("all", "dc")
    if not (classify or filtered):
        return side, cols, rows, None, None
    pitch = float(pitch)
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("周期须为有限正数")
    if axis >= 2:
        diagonal = (axis, pitch, band if filtered else None)
        return side, cols, rows, None, diagonal

    # V/H 仅需一次一维分带，所有照明点复用筛选和分类结果。
    m = order_axes.indices(freq, freq, axis, pitch, op.size)
    labels = _labels(m) if classify else None
    if filtered:
        selected = np.flatnonzero(_keep(m, band))
        if axis == 0:
            cols = selected
        else:
            rows = selected
    return side, cols, rows, labels, None


def _pixel(x, side):
    return np.rint((1+x)*(side-1)/2).astype(np.intp)


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("衍射级次瞳面投射已取消")


def _window(indices, offsets, sigma, side, pixel):
    # 反查时放宽候选范围，然后按正向量化精确筛选半格边界。
    if pixel is None:
        low, high = -1-3e-12, 1+3e-12
    else:
        low, high = 2*(pixel-1)/(side-1)-1, 2*(pixel+1)/(side-1)-1
    start, end = np.searchsorted(offsets, [low-sigma, high-sigma])
    index = indices[start:end]
    coord = sigma + offsets[start:end]
    if pixel is None:
        return index, coord
    hit = _pixel(coord, side) == pixel
    return index[hit], coord[hit]


def _blocks(data, side, cols, rows, diagonal, cell=(None, None), progress=None, cancel=None):
    op = data.op
    offsets = op.freq / op.F
    xs, ys = offsets[cols], offsets[rows]
    total = len(op.beams)
    order = range(total)
    if cell == (None, None) and total > 1:
        # 极弱源逐个加到强峰上可能全部被舍去。仅投射时调整累加顺序，
        # 反查仍按原源序号遍历，等功率时保持稳定顺序。
        weights = np.asarray(op.beams)[:, 2]
        if weights.min() <= weights.max()*np.finfo(float).eps:
            order = np.argsort(weights, kind="stable")
    for step_index, beam in enumerate(order):
        _check(cancel)
        sx, sy, weight = op.beams[beam]
        ix, x = _window(cols, xs, sx, side, cell[0])
        iy, y = _window(rows, ys, sy, side, cell[1])
        if weight > 0 and len(ix) and len(iy):
            step = max(1, _BLOCK//len(ix))
            x2 = x**2
            for lo in range(0, len(iy), step):
                _check(cancel)
                part = slice(lo, lo+step)
                power = weight*data.incident[np.ix_(iy[part], ix)]
                r, c = np.nonzero((y[part, None]**2 + x2 <= 1+3e-12) & (power > 0))
                # 斜向只对块内通光频点逐对投影，不生成整幅二维带次表。
                m = None
                if diagonal is not None and len(r):
                    axis, pitch, band = diagonal
                    m = order_axes.indices(op.freq[ix[c]], op.freq[iy[part][r]], axis, pitch, op.size)
                    if band is not None:
                        keep = _keep(m, band)
                        r, c, m = r[keep], c[keep], m[keep]
                if len(r):
                    u, v = x[c], y[part][r]
                    before = power[r, c]
                    after = before*op._amp(u, v)**2
                    yield beam, ix[c], iy[part][r], u, v, before, after, m
                if progress is not None and lo+step < len(iy):
                    progress((step_index+(lo+step)/len(iy))/total, f"投射照明方向 {step_index+1}/{total}")
        if progress is not None:
            progress((step_index+1)/total, f"投射照明方向 {step_index+1}/{total}")
    _check(cancel)


def project(data, side=801, band="all", axis=0, pitch=44., progress=None, cancel=None, classify=False):
    """返回 [v, u] 功率和及入瞳非零贡献数。行沿 +Y，功率均未除以 clear。

    classify=True 时另返回 groups[入/出, 带次, v, u]，带次依次为 -2、-1、0、+1、+2、其余。
    """
    _check(cancel)
    side, cols, rows, labels, diagonal = _selection(data.op, side, band, axis, pitch, classify)
    if progress is not None:
        progress(0., "准备投射衍射级次")
    before = np.zeros((side, side), dtype=np.float64)
    after = np.zeros_like(before)
    counts = np.zeros(before.shape, dtype=np.int64)
    result = dict(before=before, after=after, counts=counts, side=side, band=band,
                  axis=axis, pitch=pitch, clear=data.op.clear)
    if classify:
        groups = result["groups"] = np.zeros((2, 6, side, side), dtype=np.float64)
    for _, ix, iy, u, v, a, b, m in _blocks(
            data, side, cols, rows, diagonal, progress=progress, cancel=cancel):
        index = _pixel(v, side)*side + _pixel(u, side)
        # 同一块也可能有多个频点落入同一格，不能用高级索引 +=。
        np.add.at(before.ravel(), index, a)
        np.add.at(after.ravel(), index, b)
        np.add.at(counts.ravel(), index, 1)
        if classify:
            group = _labels(m) if diagonal is not None else labels[ix if axis == 0 else iy]
            group_index = group*(side*side) + index
            np.add.at(groups[0].ravel(), group_index, a)
            np.add.at(groups[1].ravel(), group_index, b)
    return result


def probe(data, u, v, side=801, band="all", axis=0, pitch=44., *, limit=8, cancel=None):
    """按出瞳、入瞳功率降序列出该格最强贡献。source 从零开始，u/v 为实际落点。"""
    _check(cancel)
    op = data.op
    side, cols, rows, _, diagonal = _selection(op, side, band, axis, pitch)
    limit = operator.index(limit)
    if limit <= 0 or not (-1 <= u <= 1 and -1 <= v <= 1):
        return []
    cell = _pixel(float(u), side), _pixel(float(v), side)
    best = []
    for beam, ix, iy, x, y, a, b, _ in _blocks(data, side, cols, rows, diagonal, cell, cancel=cancel):
        for k in np.lexsort((-a, -b))[:limit]:
            best.append(dict(source=beam,
                             i=int(op.freq[ix[k]]), j=int(op.freq[iy[k]]),
                             u=float(x[k]), v=float(y[k]), before=float(a[k]), after=float(b[k])))
        best.sort(key=lambda item: (item["after"], item["before"]), reverse=True)
        del best[limit:]
    return best
