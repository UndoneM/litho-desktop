"""将所有通光的 (照明方向, 离散频点) 非相干投射到归一化瞳面。"""
import math
import operator

import numpy as np


_BLOCK = 131072
_BANDS = ("all", "dc", "zero", "-1", "+1", "first", "higher", "-2", "+2", "second", "other")


def _orders(op, freq, pitch):
    pitch = float(pitch)
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("周期须为有限正数")
    # 与 Spectrum.bands 一致，半整数向外取整。
    return np.floor(np.abs(freq)*pitch/op.size + .5)*np.sign(freq)


def order_of(data, i, j, axis, pitch):
    """按原始频点求有符号带次，axis=0 沿 X，axis=1 沿 Y。"""
    if axis not in (0, 1):
        raise ValueError("轴须为 0 或 1")
    return int(_orders(data.op, i if axis == 0 else j, pitch))


def outside_points(c, beams, axis, pitch):
    """返回瞳外几何参考点 [x, y, m, 源序号, sx, sy]，不参与功率计算。"""
    if axis not in (0, 1):
        raise ValueError("轴须为 0 或 1")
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
    along = src[:, axis, None] + offsets
    outside = along**2 + src[:, 1-axis, None]**2 > 1 + 3e-12
    if src.shape[1] == 3:
        outside &= src[:, 2, None] > 0
    beam, order = np.nonzero(outside)
    xy = src[beam, :2]
    result = np.column_stack((xy, m[order], beam, xy))
    result[:, axis] = along[beam, order]
    return result


def _selection(op, side, band, axis, pitch, classify=False):
    side = operator.index(side)
    if side < 2 or axis not in (0, 1) or band not in _BANDS:
        raise ValueError("瞳面边长至少为 2，轴须为 0 或 1，分带须为已知名称")
    freq = op.freq
    full = np.arange(len(freq))
    labels = None
    if classify or band not in ("all", "dc"):
        m = _orders(op, freq, pitch)
        if classify:
            labels = np.where(abs(m) <= 2, m+2, 5).astype(np.intp)
    if band == "all":
        return side, full, full, labels
    if band == "dc":
        dc = np.flatnonzero(freq == 0)
        return side, dc, dc, labels
    keep = {"zero": m == 0, "-1": m == -1, "+1": m == 1,
            "-2": m == -2, "+2": m == 2, "first": abs(m) == 1,
            "second": abs(m) == 2, "higher": abs(m) >= 2, "other": abs(m) >= 3}
    selected = np.flatnonzero(keep[band])
    cols, rows = (selected, full) if axis == 0 else (full, selected)
    return side, cols, rows, labels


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


def _blocks(data, side, cols, rows, cell=(None, None), progress=None, cancel=None):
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
                if len(r):
                    u, v = x[c], y[part][r]
                    before = power[r, c]
                    after = before*op._amp(u, v)**2
                    yield beam, ix[c], iy[part][r], u, v, before, after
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
    side, cols, rows, labels = _selection(data.op, side, band, axis, pitch, classify)
    if progress is not None:
        progress(0., "准备投射衍射级次")
    before = np.zeros((side, side), dtype=np.float64)
    after = np.zeros_like(before)
    counts = np.zeros(before.shape, dtype=np.int64)
    result = dict(before=before, after=after, counts=counts, side=side, band=band,
                  axis=axis, pitch=pitch, clear=data.op.clear)
    if classify:
        groups = result["groups"] = np.zeros((2, 6, side, side), dtype=np.float64)
    for _, ix, iy, u, v, a, b in _blocks(data, side, cols, rows, progress=progress, cancel=cancel):
        index = _pixel(v, side)*side + _pixel(u, side)
        # 同一块也可能有多个频点落入同一格，不能用高级索引 +=。
        np.add.at(before.ravel(), index, a)
        np.add.at(after.ravel(), index, b)
        np.add.at(counts.ravel(), index, 1)
        if classify:
            group_index = labels[ix if axis == 0 else iy]*(side*side) + index
            np.add.at(groups[0].ravel(), group_index, a)
            np.add.at(groups[1].ravel(), group_index, b)
    return result


def probe(data, u, v, side=801, band="all", axis=0, pitch=44., *, limit=8, cancel=None):
    """按出瞳、入瞳功率降序列出该格最强贡献。source 从零开始，u/v 为实际落点。"""
    _check(cancel)
    op = data.op
    side, cols, rows, _ = _selection(op, side, band, axis, pitch)
    limit = operator.index(limit)
    if limit <= 0 or not (-1 <= u <= 1 and -1 <= v <= 1):
        return []
    cell = _pixel(float(u), side), _pixel(float(v), side)
    best = []
    for beam, ix, iy, x, y, a, b in _blocks(data, side, cols, rows, cell, cancel=cancel):
        for k in np.lexsort((-a, -b))[:limit]:
            best.append(dict(source=beam,
                             i=int(op.freq[ix[k]]), j=int(op.freq[iy[k]]),
                             u=float(x[k]), v=float(y[k]), before=float(a[k]), after=float(b[k])))
        best.sort(key=lambda item: (item["after"], item["before"]), reverse=True)
        del best[limit:]
    return best
