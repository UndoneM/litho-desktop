"""Periodic binary mask rules and isolated rectangular OPC/SRAF candidates."""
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
    length, thick = len(y) + 2*extend, len(x) + 2*move
    depth = max(width, 2*extend, len(x)//2)
    if thick < width or (head and length - 2*depth < max(1, gap)):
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


def structured(main, goal, residual, roi, px, scale, rule, width=2, gap=1, bar=1, bars=None):
    """Yield (method, main) without modifying inputs or pixels outside roi."""
    region = np.zeros(main.shape, bool)
    region[roi] = True
    parts = [(y, x) for y, x, view in _components(goal)
             if view.all() and region[np.ix_(y, x)].all()]
    if not parts:
        return
    if bars is None:
        bars = np.zeros_like(region)
    base = main.copy()
    base[roi] = goal[roi]
    r = max(1, round(.1*scale/px))
    bars = np.asarray(bars, bool)
    for direction in (None, True, False):
        group = [(y, x) for y, x in parts
                 if direction is None or (len(y) > len(x)) == direction]
        if not group or (direction is not None and len(group) == len(parts)):
            continue
        blank = base.copy()
        for y, x in group:
            blank[np.ix_(y, x)] = 0
        shoulder = min(min(len(y), len(x)) for y, x in group)//3
        for k in sorted({1, max(1, r//2), r}):
            shapes = [(k, 0, 0), (-k, 0, 0), (0, k, 0), (k, k, 0), (-k, k, 0)]
            if rule == "regular":
                h = max(k, min(width, bar), shoulder)
                shapes.extend([(0, k, h), (0, k, 2*h), (-k, k, h), (k, k, h)])
            for move, extend, head in shapes:
                a = blank.copy()
                if not all(_draw(a, y, x, move, extend, head, width, gap) for y, x in group):
                    continue
                changed = a != main
                if not changed.any() or (changed & ~region).any():
                    continue
                if _geometry(a.astype(bool, copy=False), bars, width, gap, bar):
                    yield ("规则锤头" if head else "矩形移边"), a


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
