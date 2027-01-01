"""Periodic binary mask rules and constrained OPC/SRAF candidates."""
import numpy as np
from scipy import ndimage as ndi


def _long_enough(bits, minimum):
    """Check horizontal runs on a ring. Uniform rows have no finite runs."""
    if minimum <= 1:
        return True
    y, x = np.nonzero(bits != np.roll(bits, 1, axis=1))
    if not x.size:
        return True
    starts = bits[y, x]
    # In each row a trailing start pairs with the first end across the seam.
    first = np.r_[0, np.flatnonzero(np.diff(y)) + 1]
    end = np.roll(x, -1)
    end[np.r_[first[1:] - 1, len(x) - 1]] = x[first] + bits.shape[1]
    return bool(np.all((end - x)[starts] >= minimum))


def valid(main, bars, width, gap, bar):
    """Check horizontal/vertical periodic runs in pixels, including head shoulders."""
    a, b = np.asarray(main, bool), np.asarray(bars, bool)
    if a.ndim != 2 or not a.size or a.shape != b.shape:
        return False
    if not np.array_equal(main, a) or not np.array_equal(bars, b):
        return False
    return _geometry(a, b, width, gap, bar)


def _geometry(a, b, width, gap, bar):
    has_bars = b.any()
    if has_bars and (ndi.maximum_filter(a, 3, mode="wrap") & b).any():
        return False
    dark = ~(a | b)
    # Shoulders are exposed edge spans, invisible to ordinary line-width tests.
    step = min(width, bar)
    for m, s, d in ((a, b, dark), (a.T, b.T, dark.T)):
        if not _long_enough(m, width) or not _long_enough(d, gap):
            return False
        if has_bars and not _long_enough(s, bar):
            return False
        if step > 1:
            for side in (-1, 1):
                if not _long_enough(m & ~np.roll(m, side, axis=0), step):
                    return False
    return True


def _components(mask):
    """Join 8-connected labels across both seams and unwrap their local boxes."""
    labels, count = ndi.label(mask, structure=np.ones((3, 3)))
    parent = np.arange(count + 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for grid in (labels, labels.T):
        for shift in (-1, 0, 1):
            p, q = grid[0], np.roll(grid[-1], shift)
            both = (p != 0) & (q != 0) & (p != q)
            for i, j in zip(p[both], q[both]):
                parent[root(i)] = root(j)
    boxes = {}
    for i, box in enumerate(ndi.find_objects(labels), 1):
        parent[i] = root(i)
        boxes.setdefault(parent[i], []).append(box)
    for key, group in boxes.items():
        if len(group) == 1:
            y, x = group[0]
            yield np.arange(y.start, y.stop), np.arange(x.start, x.stop), labels[y, x] == key
            continue
        axes = []
        for axis, size in enumerate(mask.shape):
            covered = np.zeros(size, bool)
            for box in group:
                covered[box[axis]] = True
            start = np.argmax(covered & ~np.roll(covered, 1))
            axes.append((start + np.arange(covered.sum())) % size)
        yield (*axes, parent[labels[np.ix_(*axes)]] == key)


def _draw(a, y, x, move, extend, head, width, gap):
    if len(y) < len(x):
        a, y, x = a.T, x, y
    if extend and len(y) == len(a):  # A periodic stripe has no ends.
        return False
    length, thick = len(y) + 2*extend, len(x) + 2*move
    depth = max(width, 2*extend, len(x)//2)
    if min(length, thick) < width or (head and length - 2*depth < max(1, gap)):
        return False
    if length > len(a) or thick + 2*head > a.shape[1]:
        return False
    rows = (y[0] - extend + np.arange(length)) % len(a)
    cols = (x[0] - move - head + np.arange(thick + 2*head)) % a.shape[1]
    # Never merge with another feature, even diagonally or across the seam.
    around = np.ix_(np.r_[rows[0]-1, rows, (rows[-1]+1) % len(a)],
                    np.r_[cols[0]-1, cols, (cols[-1]+1) % a.shape[1]])
    if a[around].any():
        return False
    if head:
        a[np.ix_(rows[:depth], cols)] = 1
        a[np.ix_(rows[-depth:], cols)] = 1
        cols = cols[head:-head]
    a[np.ix_(rows, cols)] = 1
    return True


def _symmetric(main, parts, radius, rule, width, gap, bar):
    """Move matching rectangles together, including dense periodic arrays."""
    if not parts:
        return
    blank = main.copy()
    for y, x in parts:
        blank[np.ix_(y, x)] = 0
    shoulder = min(min(len(y), len(x)) for y, x in parts)//3
    for k in dict.fromkeys((radius, 1, max(1, radius//2))):
        shapes = [(-k, 0, 0), (k, 0, 0), (0, k, 0), (-k, k, 0), (k, k, 0)]
        if rule == "regular":
            h = max(k, min(width, bar), shoulder)
            shapes.extend([(0, k, h), (0, k, 2*h), (-k, k, h), (k, k, h)])
        shapes.extend([(0, -k, 0), (-k, -k, 0)])
        for move, extend, head in shapes:
            a = blank.copy()
            if all(_draw(a, y, x, move, extend, head, width, gap) for y, x in parts):
                yield ("规则锤头" if head else "矩形移边"), a


def _edges(mask, eligible, signal):
    """Identify continuous exposed runs, joining endpoints across the period."""
    for transpose in (False, True):
        a, allowed, weight = (v.T if transpose else v for v in (mask, eligible, signal))
        for side in (-1, 1):
            edge = a & allowed & ~np.roll(a, -side, axis=0)
            starts = edge & ~np.roll(edge, 1, axis=1)
            stops = edge & ~np.roll(edge, -1, axis=1)
            full = edge.all(axis=1)
            starts[:, 0] |= full
            stops[:, -1] |= full
            ys, xs = np.nonzero(starts)
            if not ys.size:
                continue
            ends = np.flatnonzero(stops)
            n = a.shape[1]
            indices = np.searchsorted(ends, ys*n + xs)
            # Wrapped runs end at the first stop of the same row.
            wrapped = indices == np.searchsorted(ends, (ys+1)*n)
            indices[wrapped] = np.searchsorted(ends, ys[wrapped]*n)
            for y, x, end in zip(ys, xs, ends[indices]):
                length = (end-x) % n + 1
                cols = (x + np.arange(length)) % n
                values = weight[y, cols]
                yield transpose, side, y, x, length, values


def _patch(main, transpose, side, y, x, length, depth, add):
    """Change a strip with a solid back and clear front. Keep the neck intact."""
    a = main.T if transpose else main
    if depth >= len(a):
        return
    rows = (y + side * (np.arange(depth+2) - (0 if add else depth))) % len(a)
    cols = (x + np.arange(-1, length+1)) % a.shape[1]
    view = a[np.ix_(rows, cols)].astype(bool, copy=False)
    if not view[0, 1:-1].all() or view[-1, 1:-1].any():
        return
    if (view[1:-1, 1:-1] == add).any():
        return
    # A solid flank joined to the back permits an inside corner. Reject
    # detached neighbors, diagonal contacts and cuts across a branch.
    for flank in (view[:, 0], view[:, -1]):
        if flank[1:].any() and not flank[:-1].all():
            return
    trial = main.copy()
    dest = trial.T if transpose else trial
    dest[np.ix_(rows[1:-1], cols[1:-1])] = add
    return trial


def _local(main, mask, eligible, residual, radius, rule, width, bar):
    # B - S is positive just inside a missed edge, negative just outside
    # an overprinted edge. Sample both sides even after earlier corrections.
    signal = ndi.gaussian_filter(np.asarray(residual, float), max(.7, radius/2), mode="wrap")
    step = min(width, bar)
    span = max(width, radius)
    guided = signal.any()
    moves = {}
    for trans, side, y, x, length, values in _edges(mask, eligible, signal):
        for add in (False, True):
            scores = values if add else -values
            peak = int(scores.argmax())
            score = scores[peak]
            if guided and score <= 0:
                continue
            key = (add, False)
            moves.setdefault(key, []).append((scores.mean(), trans, side, y, x, length))
            size = min(span, length-step)
            if rule != "regular" or score <= 0 or size < step:
                continue
            # Snap near-end corrections to the corner to avoid short shoulders.
            offset = min(max(0, peak-size//2), length-size)
            if offset < step:
                offset = 0
            elif length-size-offset < step:
                offset = length-size
            moves.setdefault((add, True), []).append((score, trans, side, y, x+offset, size))
    for (add, local), choices in moves.items():
        depths = (step, span) if local else (1, radius)
        ranked = sorted(choices, reverse=True)[:6]
        for depth in dict.fromkeys(depths):
            for _, trans, side, y, x, length in ranked:
                trial = _patch(main, trans, side, y, x, length, depth, add)
                if trial is not None:
                    kind = ("直角补块" if add else "直角减角") if local else ("移边外扩" if add else "移边内缩")
                    yield kind, trial


def structured(main, goal, residual, roi, px, scale, rule, width=2, gap=1, bar=1, bars=None):
    """Yield bounded incremental edits. The fixed goal already enters B - S."""
    region = np.zeros(main.shape, bool)
    region[roi] = True
    mask = np.asarray(main, bool)
    bars = np.zeros_like(region) if bars is None else np.asarray(bars, bool)
    parts = []
    eligible = np.zeros_like(region)
    for y, x, view in _components(mask):
        idx = np.ix_(y, x)
        if view.all() and region[idx].all():
            parts.append((y, x))
            eligible[idx] = True
    if rule == "regular":
        eligible = mask
    radius = max(1, round(.1*scale/px))
    seen = {np.packbits(mask).tobytes()}
    local = _local(main, mask, eligible, np.where(region, residual, 0), radius, rule, width, bar)
    symmetric = _symmetric(main, parts, radius, rule, width, gap, bar)
    # Bound expensive optical evaluations independently of feature count.
    # Reserve space for both signs and for local corners in mixed fields.
    per_kind = 3 if rule == "regular" else 4
    for proposals, limit in ((local, per_kind), (symmetric, 12)):
        budget = 12
        counts = {}
        for kind, a in proposals:
            if counts.get(kind, 0) >= limit:
                continue
            if ((a != main) & ~region).any():
                continue
            signature = np.packbits(a.astype(bool, copy=False)).tobytes()
            if signature in seen:
                continue
            seen.add(signature)
            if _geometry(a.astype(bool, copy=False), bars, width, gap, bar):
                yield kind, a
                counts[kind] = counts.get(kind, 0) + 1
                budget -= 1
                if not budget:
                    break


def straight_bars(trial, bars, roi, bar=1, gap=1, main=None, width=1):
    """Keep full-width straight additions of aspect ratio >= 3 within roi."""
    added = np.zeros(bars.shape, bool)
    added[roi] = np.asarray(trial[roi], bool) & ~np.asarray(bars[roi], bool)
    out = bars.copy()
    if main is None:
        main = np.zeros_like(added)
    main = np.asarray(main, bool)
    check_spacing = gap > 1 or main.any()
    for y, x, view in _components(added):
        dest = out
        if len(y) < len(x):
            y, x, view, dest = x, y, view.T, out.T
        if len(x) < bar or len(y) < 3*len(x):
            continue
        rows = view.all(axis=1)
        if len(y) == len(dest) and not rows.all():
            offset = -np.argmin(rows)
            rows, y = np.roll(rows, offset), np.roll(y, offset)
        for segment, in ndi.find_objects(ndi.label(rows)[0]):
            line = y[segment]
            if len(line) < 3*len(x):
                continue
            border = np.ix_(np.r_[line[0]-1, line, (line[-1]+1) % len(dest)],
                            np.r_[x[0]-1, x, (x[-1]+1) % dest.shape[1]])
            if dest[border].any():
                continue
            idx = np.ix_(line, x)
            dest[idx] = True
            if check_spacing and not _geometry(main, out.astype(bool, copy=False), width, gap, bar):
                dest[idx] = False
    return out
