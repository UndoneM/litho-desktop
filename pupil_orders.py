"""将所有通光的 (照明方向, 离散频点) 非相干投射到归一化瞳面。"""
import math
import operator

import numpy as np


_BLOCK = 131072
_BANDS = ("all", "dc", "zero", "-1", "+1", "first", "higher")


def _selection(op, side, band, axis, pitch):
    side = operator.index(side)
    if side < 2 or axis not in (0, 1) or band not in _BANDS:
        raise ValueError("瞳面边长至少为 2，轴须为 0 或 1，分带须为已知名称")
    freq = op.freq
    full = np.arange(len(freq))
    if band == "all":
        return side, full, full
    if band == "dc":
        dc = np.flatnonzero(freq == 0)
        return side, dc, dc
    pitch = float(pitch)
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("周期须为有限正数")
    # 与 Spectrum.bands 一致，半整数向外取整。axis 是被求和的维度。
    m = np.floor(np.abs(freq)*pitch/op.size + .5)*np.sign(freq)
    keep = {"zero": m == 0, "-1": m == -1, "+1": m == 1,
            "first": abs(m) == 1, "higher": abs(m) >= 2}
    selected = np.flatnonzero(keep[band])
    return (side, selected, full) if axis == 0 else (side, full, selected)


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


def project(data, side=801, band="all", axis=0, pitch=44., progress=None, cancel=None):
    """返回 [v, u] 功率和及入瞳非零贡献数。行沿 +Y，功率均未除以 clear。"""
    _check(cancel)
    side, cols, rows = _selection(data.op, side, band, axis, pitch)
    if progress is not None:
        progress(0., "准备投射衍射级次")
    before = np.zeros((side, side), dtype=np.float64)
    after = np.zeros_like(before)
    counts = np.zeros(before.shape, dtype=np.int64)
    for _, _, _, u, v, a, b in _blocks(data, side, cols, rows, progress=progress, cancel=cancel):
        index = _pixel(v, side)*side + _pixel(u, side)
        # 同一块也可能有多个频点落入同一格，不能用高级索引 +=。
        np.add.at(before.ravel(), index, a)
        np.add.at(after.ravel(), index, b)
        np.add.at(counts.ravel(), index, 1)
    return dict(before=before, after=after, counts=counts, side=side, band=band,
                axis=axis, pitch=pitch, clear=data.op.clear)


def probe(data, u, v, side=801, band="all", axis=0, pitch=44., *, limit=8, cancel=None):
    """按出瞳、入瞳功率降序列出该格最强贡献。source 从零开始，u/v 为实际落点。"""
    _check(cancel)
    op = data.op
    side, cols, rows = _selection(op, side, band, axis, pitch)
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
