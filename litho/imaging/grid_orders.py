"""Two-dimensional diffraction orders on the wafer-side mask FFT."""
from copy import copy
import operator

import numpy as np

import litho.imaging.order_axes as order_axes
import litho.imaging.pupil_orders as pupil


def _source(data, beam):
    if beam is None:
        return data
    beam = operator.index(beam)
    if not 0 <= beam < len(data.op.beams):
        raise ValueError("beam index out of range")
    # Share the FFT and pupil, without changing the GUI's source during a scan.
    view = copy(data)
    view.op = copy(data.op)
    view.op.beams = data.op.beams[beam:beam+1].copy()
    view.op.beams[0, 2] = 1.
    return view


def _targets(data, pitch, orders):
    """FFT bin of each theoretical center, or NaN for an unavailable bin."""
    with np.errstate(over="ignore", under="ignore"):
        target = orders * data.op.size / pitch
    nearest = np.rint(target)
    # Allow only floating-point roundoff, never a fraction-of-a-bin snap.
    aligned = np.isclose(target, nearest, rtol=8*np.finfo(float).eps, atol=0.)
    aligned &= (orders == 0) | (nearest != 0)
    n = data.op.n
    aligned &= (nearest >= -(n//2)) & (nearest < n-n//2)
    return np.where(aligned, nearest, np.nan)


def _axis(data, pitch, exact):
    freq = data.op.freq
    pitch = float(pitch)
    labels = order_axes.indices(freq, freq, 0, pitch, data.op.size)
    if exact:
        labels[_targets(data, pitch, labels) != freq] = np.nan
    return labels


def solve(data, px, py, limit, beam=None, cancel=None, exact=False):
    """Sum raw pupil powers in [my+limit, mx+limit] order.

    pairs counts positive incident (source, FFT bin) contributions, even when
    the pupil amplitude vanishes. aligned describes the full mask FFT before
    source-dependent clipping. In exact mode unmatched bins go into rest.
    """
    pupil._check(cancel)
    limit = operator.index(limit)
    if not 0 <= limit <= 8:
        raise ValueError("limit must be between 0 and 8")
    data = _source(data, beam)
    x = _axis(data, px, exact)
    y = _axis(data, py, exact)
    orders = np.arange(-limit, limit+1)
    ax = np.isfinite(_targets(data, float(px), orders))
    ay = np.isfinite(_targets(data, float(py), orders))
    aligned = ay[:, None] & ax
    before = np.zeros(aligned.shape)
    after = np.zeros_like(before)
    pairs = np.zeros(aligned.shape, dtype=np.int64)
    rest_before = rest_after = dc_before = dc_after = 0.
    indices = np.arange(len(x))
    for _, ix, iy, _, _, a, b, _ in pupil._blocks(
            data, 2, indices, indices, None, cancel=cancel):
        mx, my = x[ix], y[iy]
        keep = (np.abs(mx) <= limit) & (np.abs(my) <= limit)
        cell = (my[keep].astype(np.intp)+limit, mx[keep].astype(np.intp)+limit)
        np.add.at(before, cell, a[keep])
        np.add.at(after, cell, b[keep])
        np.add.at(pairs, cell, 1)
        # Direct sums preserve weak residuals next to a bright DC peak.
        rest_before += float(a[~keep].sum())
        rest_after += float(b[~keep].sum())
        dc = (ix == data.h) & (iy == data.h)
        dc_before += float(a[dc].sum())
        dc_after += float(b[dc].sum())
    return dict(before=before, after=after, pairs=pairs, aligned=aligned,
                rest_before=rest_before, rest_after=rest_after,
                dc_before=dc_before, dc_after=dc_after)


def project_cell(data, px, py, mx, my, beam=None, cancel=None, exact=False, side=401):
    """Project one order into raw [y, x] power maps, row zero at y=-1."""
    pupil._check(cancel)
    side = operator.index(side)
    if side < 2:
        raise ValueError("side must be at least 2")
    data = _source(data, beam)
    cols = np.flatnonzero(_axis(data, px, exact) == operator.index(mx))
    rows = np.flatnonzero(_axis(data, py, exact) == operator.index(my))
    before = np.zeros((side, side))
    after = np.zeros_like(before)
    if len(cols) and len(rows):
        for _, _, _, u, v, a, b, _ in pupil._blocks(
                data, side, cols, rows, None, cancel=cancel):
            pixel = (pupil._pixel(v, side), pupil._pixel(u, side))
            np.add.at(before, pixel, a)
            np.add.at(after, pixel, b)
    return dict(before=before, after=after)
