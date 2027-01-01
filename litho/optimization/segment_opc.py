"""Optional regular-mode OPC on paired long edges of current mask features."""
import numpy as np

import litho.optimization.mask_rules as mask_rules


def _stems(mask, width):
    """Return straight stems in local coordinates, with the long axis first."""
    for y, x, view in mask_rules._components(mask):
        trans = len(x) > len(y)
        if trans:
            y, x, view = x, y, view.T
        if len(y) <= len(x) or len(y) == mask.shape[int(trans)]:
            continue  # No unique middle on a continuous periodic line.
        changes = np.flatnonzero(np.any(view[1:] != view[:-1], axis=1)) + 1
        if not changes.size:
            end = max(width, len(x)//2)
            shoulder = 0
        elif changes.size == 2:
            end, stop = changes
            if stop != len(y)-end or not (view[0].all() and view[-1].all()):
                continue
            cols = np.flatnonzero(view[end])
            if not cols.size or cols[-1]-cols[0]+1 != cols.size:
                continue
            shoulder = min(cols[0], len(x)-1-cols[-1])
            if not shoulder:
                continue
            x = x[cols]
        else:
            continue
        if len(y)-2*end >= width:
            yield trans, y[end:-end], x, shoulder


def _edit(dest, assists, allowed, error, rows, cols, shoulder, fraction, depth, grow,
          width, gap, step, radius):
    # A complete neck move joins existing shoulders, allowing a one-pixel
    # adjustment. New right-angle steps must meet the exposed edge minimum.
    margin = round(len(rows)*(1-fraction)/2)
    if margin:
        margin = max(margin, width if not grow else gap, step)
    rows = rows[margin:len(rows)-margin]
    if len(rows) < max(step, width if grow else gap):
        return
    if margin or not shoulder:
        depth = max(step, depth)
    if not grow and len(cols)-2*depth < width:
        return
    n = dest.shape[1]
    if grow and len(cols)+2*depth+gap > n:
        return

    # Average B-S on both sides of both edges. Each feature votes separately.
    reach = min(radius, gap, len(cols)//2)
    band = np.arange(-reach, reach)
    sample = np.r_[cols[0]+band, cols[-1]-band] % n
    signal = error[np.ix_(rows, sample)].mean()
    if (signal if grow else -signal) <= 0:
        return

    offset = np.arange(depth)
    if grow:
        # Include the front and both ends of each strip, also checking strips
        # already placed for other components in this same candidate.
        halo = np.r_[rows[0]-1, rows, (rows[-1]+1) % len(dest)]
        outside = np.arange(1, depth+2)
        guard = np.r_[cols[0]-outside, cols[-1]+outside] % n
        if dest[np.ix_(halo, guard)].any():
            return
        clearance = np.arange(1, depth+gap+1)
        zone = np.ix_(rows, np.r_[cols[0]-clearance, cols[-1]+clearance] % n)
        if dest[zone].any() or assists[zone].any() or assists[np.ix_(halo, guard)].any():
            return
        offset = -offset-1
    patch = np.ix_(rows, np.r_[cols[0]+offset, cols[-1]-offset] % n)
    if allowed[patch].all():
        dest[patch] = grow


def proposals(main, goal, residual, roi, px, scale, width, gap, bar, bars):
    """Yield up to four inward and two outward trials for regular mode.

    The caller supplies goal minus printed response as residual. Geometry
    always comes from main so accepted changes survive subsequent rounds.
    """
    allowed = np.zeros(main.shape, bool)
    allowed[roi] = True
    error = np.where(allowed, residual, 0.)
    if not error.any() or not np.isfinite(error).all():
        return
    stems = list(_stems(np.asarray(main, bool), width))
    if not stems:
        return
    if bars is None:
        bars = np.zeros_like(allowed)
    step = min(width, bar)
    radius = max(1, round(.1*scale/px))
    seen = set()
    for grow, fraction, depth in ((False, 1., 1), (False, .5, step),
                                  (False, .75, step), (False, 1., max(2, radius//2)),
                                  (True, .5, step), (True, .75, step)):
        trial = main.copy()
        for trans, rows, cols, shoulder in stems:
            dest, region, signal = ((trial.T, allowed.T, error.T) if trans
                                    else (trial, allowed, error))
            _edit(dest, bars.T if trans else bars, region, signal, rows, cols, shoulder, fraction, depth,
                  grow, width, gap, step, radius)
        changed = trial != main
        if not changed.any():
            continue
        key = np.packbits(changed).tobytes()
        if key in seen:
            continue
        seen.add(key)
        if mask_rules.valid(trial, bars, width, gap, bar):
            kind = "中段外扩" if grow else ("中段内收" if fraction == 1 else "对称凹槽")
            yield kind, trial
