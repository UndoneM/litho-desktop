"""周期外边界上的重叠局部 RCWA。坐标、参考面及功率基与 rcwa.solve 相同。

每块求解时都假设该块无限重复。加窗能减轻接缝，却无法恢复跨块的
多次散射。混合区外仅保留开口和吸收体各自的复反射，忽略边缘耦合。
边缘数是选块启发式，不能估计误差。可提高严格块比例、扩大分区并
同步增阶，与小视场全域解比较。局部增阶收敛不保证分区近似收敛。
"""
from math import ceil, floor, gcd, lcm
from numbers import Integral

import numpy as np

from litho.core import precision
from litho.imaging import compute_backend, rcwa
from litho.imaging.rcwa_adaptive import _period


def tile_geometry(c, n):
    """返回含重叠的方块边长、每侧余量（像素）及单轴块数。整幅只需一块时不加窗。"""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("分区需要正整数像素数 n")
    n = int(n)
    size = rcwa._real(c.get("size", 256.), "size")
    limit = rcwa._real(c.get("rcwa_tile_nm", 96.), "rcwa_tile_nm")
    ratio = rcwa._real(c.get("rcwa_overlap", .2), "rcwa_overlap")
    if size <= 0 or not 8 <= limit <= 32768 or not .05 <= ratio <= .4:
        raise ValueError("视场须为正，分区边长须在 8 至 32768 nm，单侧重叠比例须在 0.05 至 0.4")
    if limit >= size:
        return n, 0, 1
    side = floor(limit*n/size)
    if side < 3:
        raise ValueError("分区边长不足 3 像素，无法保留两侧重叠和中心，请增大边长或加密网格")
    margin = min((side-1)//2, max(1, floor(side*ratio + .5)))
    core = side - 2*margin
    return side, margin, (n + core - 1)//core


def _windows(n, side, margin, count):
    # 余数均摊给各步距，最大步距不超过 core。首块从负下标开始，跨越全域接缝。
    starts = np.arange(count)*n//count - margin
    indices = (starts[:, None] + np.arange(side)) % n
    # 相邻等步距块的过渡带宽为两侧余量之和。宽窗相交或多块覆盖时也要逐点归一。
    centers = np.arange(side)+.5
    ramp = min(2*margin, side/2)
    distance = np.minimum(centers, side-centers)
    taper = np.sin(.5*np.pi*np.minimum(1., distance/ramp))**2
    total = np.zeros(n)
    np.add.at(total, indices, np.broadcast_to(taper, indices.shape))
    return indices, taper / total[indices]


def _selection(mask, indices, fraction, cancel):
    """优先取内部横纵跳变多的块，同分优先两相面积更接近的块，再按行序。"""
    count, side = indices.shape
    scores = np.empty((count, count))
    # 分批取块，不生成全图滑窗。只统计真实相邻像素，排除人为的局部周期闭合边。
    batch = max(1, (1 << 20)//(side*side))
    for i, y in enumerate(indices):
        rcwa._check(cancel)
        for j in range(0, count, batch):
            x = indices[j:j+batch]
            patches = mask[y[:, None, None], x]
            edges = (np.count_nonzero(patches[1:] != patches[:-1], axis=(0, 2))
                     + np.count_nonzero(patches[:, :, 1:] != patches[:, :, :-1], axis=(0, 2)))
            fill = patches.mean(axis=(0, 2))
            scores[i, j:j+batch] = edges + np.minimum(fill, 1-fill)
    # 预算按全体块数向上取整。均匀块校正严格为零，无需占用求解次数。
    budget = ceil(np.nextafter(fraction * scores.size, 0.))
    if budget >= np.count_nonzero(scores):
        return scores > 0
    threshold = np.partition(scores.ravel(), -budget)[-budget]
    selected = scores > threshold
    ties = np.flatnonzero(scores == threshold)
    selected.flat[ties[:budget-np.count_nonzero(selected)]] = True
    return selected


def _background(c, sx, sy):
    """同一入射方向、同一吸收体顶面上的两种均匀零级，不做强度或清场归一。"""
    x, y, _, depth = rcwa._geometry(c, sx, sy)
    index = complex(rcwa._real(c.get("absorber_n", .95), "absorber_n"),
                    rcwa._real(c.get("absorber_k", .03), "absorber_k"))
    if index.real <= 0 or index.imag < 0:
        raise ValueError("吸收层须满足 n > 0 且 k >= 0")
    return np.array([rcwa._uniform(c, x, y, depth, material) for material in (index, 1.)])


def _resolved(matrix, side):
    """只保留像素网格能唯一表示的对称级次，偶数边长的 ±Nyquist 也不能同时表示。"""
    a = np.asarray(matrix)
    if (a.ndim != 4 or a.shape[0] != a.shape[1] or a.shape[0] % 2 != 1
            or a.shape[2:] != (2, 2)):
        raise ValueError("局部 RCWA 必须返回奇数边长的方形 Jones 谱")
    if not np.isfinite(a).all():
        raise FloatingPointError("局部 RCWA 复谱非有限")
    h = len(a)//2
    keep = min(h, (side-1)//2)
    crop = slice(h-keep, h+keep+1)
    return a[crop, crop]


def _skew_period(cell):
    """在最小轴向原胞中寻找联合平移生成元，例如斜条纹和交错点阵。"""
    ny, nx = cell.shape
    common = gcd(ny, nx)
    if common == 1:
        return None
    # 每行可能有更短的周期。选出周期最小公倍数达到 nx 的几行，
    # 这样给定 dy 后至多有一个 dx。cell 是每像素一字节的二值阵列。
    probes = []
    span = 1
    for i, row in enumerate(cell):
        a = row.tobytes()
        period = (a+a).find(a, 1)
        if span % period:
            probes.append((i, a, period))
            span = lcm(span, period)
            if span == nx:
                break

    # 已去掉纯轴向重复，联合平移群在任一轴上的投影均为一一映射。
    # 群阶 r 同时整除 ny 和 nx，最小正 dy 为 ny/r。按 r 降序找生成元。
    for r in range(common, 1, -1):
        if common % r:
            continue
        dy = ny//r
        candidates = np.arange(1, r)*(nx//r)
        for i, a, period in probes:
            b = cell[(i+dy) % ny].tobytes()
            offset = (b+b).find(a)
            if offset < 0:
                break
            candidates = candidates[(candidates-offset) % period == 0]
            if not candidates.size:
                break
        else:
            dx = int(candidates[0])
            # 逐行精确复核，避免为大图分配整幅平移副本。
            for i, row in enumerate(cell):
                b = cell[(i+dy) % ny].tobytes()
                if not (b+b).startswith(row.tobytes(), dx):
                    break
            else:
                return dy, dx
    return None


def _project_periods(matrix, mask, orders):
    """按原掩模的精确平移对称性投影。只改新合成的谱，不改缓存的局部解。"""
    # 同分选块、非整除步距都可能破坏周期。去载波后，平移 p 像素给
    # 第 m 级乘 exp(-2πi m p/n)，故仅 m 为 n/p 的整数倍时可有非零振幅。
    # 先确认所有行完全重复，再用一个完整 y 周期检查 x，不能只看某一行。
    n = len(mask)
    py = _period(mask)
    px = _period(mask[:py].T)
    if py < n:
        matrix[orders % (n//py) != 0] = 0
    if px < n:
        matrix[:, orders % (n//px) != 0] = 0
    shift = _skew_period(mask[:py, :px])
    if shift is not None:
        dy, dx = shift
        for i in np.flatnonzero(orders % (n//py) == 0):
            matrix[i, (orders[i]*dy + orders*dx) % n != 0] = 0
    return matrix


def _fft_rows(a, backend, inverse=False):
    # 复用 CPU / GPU 的批量 FFT 接口。长度 1 的倒数第二轴不混合不同行。
    return compute_backend.fft2(a[..., None, :], backend, inverse=inverse)[..., 0, :]


def _synthesize_y(matrix, side, backend):
    # RCWA 级次相对于入射波矢，已去掉 Bloch 载波。负指数合成只用整数级次，
    # 不再乘入射相位或块起点相位。保留 mx，下一步按行带合成 x。
    h = len(matrix)//2
    padded = np.zeros((2, 2, len(matrix), side), complex)
    padded[..., np.arange(-h, h+1)] = matrix.transpose(2, 3, 1, 0)
    return _fft_rows(padded, backend).swapaxes(-2, -1)


def _add_band(field, modes, x, weight, start, backend, background):
    side = len(x)
    rows = field.shape[-2]
    h = modes.shape[-1]//2
    padded = np.zeros((2, 2, rows, side), complex)
    padded[..., np.arange(-h, h+1)] = modes[:, :, start:start+rows]
    local = _fft_rows(padded, backend)
    # x 连续，跨全域边界时拆成两段，避免花式索引复制整块复场。
    left = x[0]
    split = min(side, field.shape[-1] - left)
    if background is not None:
        local[..., :split] -= background[..., left:left+split]
        local[..., split:] -= background[..., :side-split]
    local *= weight
    field[..., left:left+split] += local[..., :split]
    field[..., :side-split] += local[..., split:]


def solve_tiles(c, mask, sx, sy, cancel, local_solve):
    """返回当前源点的全域复 Jones 谱及分块统计。strict_tiles 是实际回调次数。

    局部回调可逐块自适应。按一行分区、有限行像素流式合成，沿 x 先取所需
    全域级次。傅里叶分析是线性的，故沿 y 重叠相加后再做 y 分析与整幅
    复场叠加后取谱等价。全域工作区只需 4 × n × (2H+1) 个复数。
    """
    rcwa._check(cancel)
    method = c.get("rcwa_method")
    if method not in ("tiles", "hybrid"):
        raise ValueError("分区求解需要 rcwa_method 为 tiles 或 hybrid")
    mask = np.asarray(mask)
    if (mask.ndim != 2 or mask.shape[0] != mask.shape[1] or not mask.size
            or mask.dtype.kind not in "biufc" or not np.all((mask == 0) | (mask == 1))):
        raise ValueError("分区 RCWA 需要非空方形 0/1 掩模")
    mask = np.asarray(mask.real, dtype=np.uint8)
    n = len(mask)
    side, margin, count = tile_geometry(c, n)
    h = max(1, int(precision.required_orders(c, [[sx, sy]])[0]))
    if 2*h >= n:
        raise ValueError("全域通光级次达到像素 Nyquist 极限，请加密网格")
    orders = np.arange(-h, h+1)
    local = dict(c, size=c.get("size", 256.)*side/n, n=side, rcwa_method="full")
    backend = dict(compute_backend=c.get("compute_backend", "cpu"))
    info = dict(total_tiles=count**2, strict_tiles=0)
    hybrid = method == "hybrid"
    if hybrid:
        fraction = rcwa._real(c.get("rcwa_fraction", .3), "rcwa_fraction")
        if not .01 <= fraction <= 1:
            raise ValueError("rcwa_fraction 须为 0.01 至 1")
        if mask.all() or not mask.any():
            result = np.zeros((len(orders), len(orders), 2, 2), complex)
            result[h, h] = _background(c, sx, sy)[mask[0, 0]]
            return result, info

    def solve(patch):
        rcwa._check(cancel)
        matrix = local_solve(local, patch, sx, sy, cancel)
        rcwa._check(cancel)
        info["strict_tiles"] += 1
        return _resolved(matrix, side)

    if count == 1:
        matrix = solve(mask)
        mid = len(matrix)//2
        keep = min(h, mid)
        result = np.zeros((len(orders), len(orders), 2, 2), complex)
        result[h-keep:h+keep+1, h-keep:h+keep+1] = matrix[mid-keep:mid+keep+1, mid-keep:mid+keep+1]
        return _project_periods(result, mask, orders), info

    indices, weights = _windows(n, side, margin, count)
    if hybrid:
        selected = _selection(mask, indices, fraction, cancel)
        levels = _background(c, sx, sy)
    rcwa._check(cancel)
    partial = np.zeros((n, len(orders), 2, 2), complex)
    # 每个复 Jones 行带最多约 8 MiB，避免同时展开全部局部二维场。
    band = max(1, (8 << 20)//(64*n))
    for i, y in enumerate(indices):
        columns = range(count) if not hybrid else np.flatnonzero(selected[i])
        modes = {}
        for j in columns:
            matrix = solve(mask[np.ix_(y, indices[j])])
            modes[j] = _synthesize_y(matrix, side, backend)
        for start in range(0, side, band):
            rcwa._check(cancel)
            rows = y[start:start+band]
            if hybrid:
                # B + Σ wx (J严格 - B)，未选块的权重也在归一分母中。
                background = levels[mask[rows]].transpose(2, 3, 0, 1)
                field = background.copy()
            else:
                background = None
                field = np.zeros((2, 2, len(rows), n), complex)
            for j, data in modes.items():
                _add_band(field, data, indices[j], weights[j], start, backend, background)
            field *= weights[i, start:start+band, None]
            spectrum = _fft_rows(field, backend, inverse=True)
            partial[rows] += spectrum[..., orders].transpose(2, 3, 0, 1)

    # 分批变换 y，原位收紧，避免再分配同尺寸全域场。
    for start in range(0, len(orders), band):
        rcwa._check(cancel)
        block = partial[:, start:start+band].transpose(1, 2, 3, 0)
        spectrum = _fft_rows(np.ascontiguousarray(block), backend, inverse=True)
        block[..., :len(orders)] = spectrum[..., orders]
    del block
    rcwa._check(cancel)
    partial.resize((len(orders), len(orders), 2, 2))
    return _project_periods(partial, mask, orders), info
