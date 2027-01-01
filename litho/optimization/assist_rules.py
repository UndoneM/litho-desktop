"""Periodic rectangular SRAF proposals for the rule-constrained optimizer."""
import numpy as np
from scipy import ndimage as ndi

import litho.optimization.mask_rules as mask_rules


def _box(shape, y, x, h, w):
    return np.ix_((y + np.arange(h)) % shape[0], (x + np.arange(w)) % shape[1])


def _edges(mask, signal, minimum):
    """Scan vertical exposed faces, joining runs through the row seam."""
    for side in (-1, 1):
        face = mask & ~np.roll(mask, -side, axis=1)
        starts = face & ~np.roll(face, 1, axis=0)
        stops = face & ~np.roll(face, -1, axis=0)
        for x in np.flatnonzero(starts.any(axis=0)):
            ys = np.flatnonzero(starts[:, x])
            ends = np.flatnonzero(stops[:, x])
            if ends[0] < ys[0]:
                ends = np.roll(ends, -1)
            for y, length in zip(ys, (ends-ys) % len(mask) + 1):
                if length >= minimum:
                    rows = (y + np.arange(length)) % len(mask)
                    yield signal[rows, x].mean(), side, y, x, length
        for x in np.flatnonzero(face.all(axis=0)):
            yield signal[:, x].mean(), side, 0, x, len(mask)


def _sites(main, goal, residual, minimum):
    for horizontal in (False, True):
        a, b, s = (v.T if horizontal else v for v in (main, goal, residual))
        edges = list(_edges(a, s, minimum))
        if not np.array_equal(a, b):
            edges.extend(_edges(b, s, minimum))
        edges.sort(key=lambda e: (e[0], e[-1]), reverse=True)
        yield horizontal, edges[:64]


def proposals(main, goal, bars, residual, roi, px, scale, iteration, width, gap, bar):
    """Yield up to 12 distinct full boolean layers. All dimensions are in pixels
    except px (sample pitch) and scale (optical length).
    """
    a, target, old = (np.asarray(v, bool) for v in (main, goal, bars))
    region = np.zeros_like(a)
    region[roi] = True
    distance = min(max(a.shape), max(1, gap))
    blocked = ndi.maximum_filter(a | target, 2*distance+1, mode="wrap") | ~region
    seen = set()
    unit = scale / px
    step = max(1, round(.1*unit))
    thick = max(bar, step)
    length = max(3*thick, round(1.2*unit))
    near = max(distance, round(.30*unit))
    offsets = dict.fromkeys((near, distance, near+step, near+2*step,
                             max(distance, round(.55*unit)+iteration % 2)))
    parts = []
    if old.any():
        parts = [(y, x) for y, x, view in mask_rules._components(old)
                 if view.all() and region[np.ix_(y, x)].all()]
    if parts:
        start = iteration % len(parts)
        parts = parts[start:] + parts[:start]

    def edits():
        # Remove whole bars only, including those crossing a periodic seam.
        for y, x in parts[:3]:
            layer = old.copy()
            layer[np.ix_(y, x)] = False
            yield "去除辅助条", layer
        for y, x in parts[:2]:
            horizontal = len(x) > len(y)
            base = old.copy()
            base[np.ix_(y, x)] = False
            free = ~blocked & ~ndi.maximum_filter(base, 2*distance+1, mode="wrap")
            dest = base.T if horizontal else base
            space = free.T if horizontal else free
            rows, cols = (x, y) if horizontal else (y, x)
            extra = min(length, len(dest)) - len(rows)
            if extra > 0:
                idx = _box(dest.shape, rows[0]-extra//2, cols[0],
                           len(rows)+extra, len(cols))
                if space[idx].all():
                    layer = dest.copy()
                    layer[idx] = True
                    yield "补齐辅助条", layer.T if horizontal else layer
            for delta in dict.fromkeys((-1, 1, -step, step)):
                idx = _box(dest.shape, rows[0], cols[0]+delta, len(rows), len(cols))
                if space[idx].all():
                    layer = dest.copy()
                    layer[idx] = True
                    yield "移动辅助条", layer.T if horizontal else layer

    def additions():
        free = ~blocked
        if old.any():
            free &= ~ndi.maximum_filter(old, 2*distance+1, mode="wrap")
        sites = list(_sites(a, target, residual, 3*bar))
        # Keep the centered placement stable so a later round can add its mate.
        singles = []
        for variant, offset in enumerate(offsets):
            for horizontal, edges in sites:
                space = free.T if horizontal else free
                layer = old.copy()
                dest = layer.T if horizontal else layer
                group = []
                for _, side, y, x, span in edges:
                    t = min(thick, span//3)
                    if t > space.shape[1]:
                        continue
                    size = min(span, length)
                    left = x + (offset+1 if side > 0 else -offset-t)
                    shifts = [(span-size)//2, 0, span-size]
                    start = 0 if variant == 0 else (variant + iteration) % 3
                    for shift in dict.fromkeys(shifts[start:] + shifts[:start]):
                        top = y + shift
                        idx = _box(space.shape, top, left, size, t)
                        if not space[idx].all():
                            continue
                        border = _box(space.shape, top-distance, left-distance,
                                      size+2*distance, t+2*distance)
                        if dest[border].any():
                            continue
                        dest[idx] = True
                        group.append(idx)
                        break
                    if len(group) == 2:
                        break
                if group:
                    method = "水平辅助条" if horizontal else "垂直辅助条"
                    yield ("补齐辅助条" if old.any() else method), layer
                    if len(group) > 1:
                        singles.extend((horizontal, idx) for idx in group)
        for horizontal, idx in singles:
            layer = old.copy()
            (layer.T if horizontal else layer)[idx] = True
            yield "单侧辅助条", layer

    for source, limit in ((edits(), 6), (additions(), 12)):
        for method, layer in source:
            key = np.packbits(layer).tobytes()
            if key in seen or np.array_equal(layer, old):
                continue
            if mask_rules.valid(main, layer, width, gap, bar):
                seen.add(key)
                yield method, layer
                if len(seen) >= limit:
                    break
