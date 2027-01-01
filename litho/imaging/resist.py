"""晶圆侧薄胶模型。长度 nm，剂量 mJ/cm²，行沿 +Y，列沿 +X。

采用周期边界的高斯扩散和 Hill 开口响应，阈值对应半响应。关闭胶时
保留曝光与硬阈值判定，跳过扩散和软响应。随机开关独立，按输入总强度
以单一波长、固定吸收率估算独立泊松吸收数，再折回入射剂量。若光学
输入已含带外背景，也按同一波长处理。未模拟化学涨落、厚度和显影动力学。
默认值只供数值演示，不能用于预测工业良率。
"""
import math
import operator
from itertools import groupby, islice

import numpy as np
from scipy import ndimage
from scipy.special import expit


# 全亮场的源积分和 FFT 会累积数十个 float64 舍入单位。
_CLEAR_TOL = 64 * math.ulp(1.)


def _positive(value, name, zero=False):
    x = float(value)
    if not math.isfinite(x) or x < 0 or (not zero and x == 0):
        raise ValueError(name + ("须为有限非负数" if zero else "须为有限正数"))
    return x


def _grid(c, data):
    a = np.asarray(data, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) < 2 or a.shape[0] != a.shape[1]:
        raise ValueError("需要二维方阵")
    n = len(a)
    if n != c.get("n", n) or not np.isfinite(a).all():
        raise ValueError("数组与网格不符或含非有限值")
    return a, _positive(float(c.get("size", 256)) / n, "格距")


def _diffuse(a, sigma):
    if sigma < 0.125:  # 四倍标准差内仅中心点
        return a
    # 常量场无需卷积，保持临界剂量的精确值。
    if a.min() == a.max():
        return a
    if sigma <= 8:
        return ndimage.gaussian_filter(a, sigma, mode="wrap")
    # 大半径用周期热核，避免构建超长卷积核。
    n = len(a)
    if sigma >= 8*n:
        return np.full_like(a, a.mean())
    k = np.exp(-2 * (np.pi * sigma * np.fft.fftfreq(n))**2)
    f = np.fft.rfft2(a)
    f *= k[:, None]
    f *= k[:f.shape[1]]
    return np.maximum(np.fft.irfft2(f, s=a.shape), 0)


def develop(c, image, dose=None, stochastic=False):
    """显式 stochastic=True 或配置开启均采样。latent 为有效剂量。"""
    a, dx = _grid(c, image)
    minimum = a.min()
    if minimum < -1e-12:
        raise ValueError("光强不能为负")
    energy = _positive(c.get("dose", 40) if dose is None else dose, "曝光剂量", True)
    threshold = _positive(c.get("threshold", 12), "显影阈值")
    enabled = c.get("resist_on", True)
    sigma = _positive(c.get("blur", 2), "扩散长度", True)/dx if enabled else 0
    # 仅整幅归一化全亮场恢复解析直流值。不能放宽逐像素阈值，
    # 也不能把紧邻阈值的较低曝光剂量向上取整。
    if minimum >= 1 - _CLEAR_TOL and a.max() <= 1 + _CLEAR_TOL:
        incident = np.full_like(a, energy)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            incident = np.maximum(a, 0) * energy
    if not np.isfinite(incident).all():
        raise ValueError("曝光剂量超出数值范围")
    result = {}
    if stochastic or c.get("stochastic_on", False):
        eta = _positive(c.get("absorption", .5), "吸收率")
        wave = _positive(c.get("wavelength", 13.5), "波长")
        if eta > 1:
            raise ValueError("吸收率不能超过 1")
        # 每 mJ/cm²、每像素的平均吸收数，1 mJ/cm² = 1e-17 J/nm²。
        factor = _positive(1e-17*dx*dx*eta*wave*1e-9/(6.62607015e-34*299792458), "光子换算系数")
        seed = operator.index(c.get("seed", 42))
        if seed < 0 or float(incident.max())*factor >= 9e18:
            raise ValueError("种子须非负且平均光子数须小于 9e18")
        result["reference"] = _diffuse(incident, sigma)
        result["photons_per_pixel"] = energy*factor
        incident = np.random.default_rng(seed).poisson(incident*factor)/factor
    latent = _diffuse(incident, sigma)
    if not np.isfinite(latent).all():
        raise ValueError("扩散后剂量超出数值范围")
    binary = latent >= threshold
    if enabled:
        gamma = _positive(c.get("contrast", 8), "胶对比度")
        with np.errstate(divide="ignore", over="ignore"):
            response = expit(gamma * (np.log(latent) - np.log(threshold)))
    else:
        response = binary.astype(float)
    return dict(result, latent=latent, resist=response, binary=binary, threshold=threshold)


class _Failure(Exception):
    """可报告的轮廓失效。"""


def _trace(field, threshold, rows, a, b, center, dx):
    """第一维沿线，第二维横跨线。返回相对目标中心的左右交点。"""
    if a < 0 or b >= field.shape[1]:
        raise _Failure("测量窗超出视野")
    z = field[rows, a:b+1]
    return _trace_rows(z, threshold, a, center, dx, len(z))


def _trace_rows(z, threshold, a, center, dx, samples):
    """每 samples 行属于同一目标，仅在目标内部检查相邻截面。"""
    high = z >= threshold
    if high[:, [0, -1]].any():
        raise _Failure("开口越界或与邻线粘连")
    counts = high.sum(axis=1)
    if not counts.all():
        raise _Failure("主体断线或未曝光")
    l = high.argmax(axis=1)
    r = high.shape[1]-1-high[:, ::-1].argmax(axis=1)
    if np.any(r-l+1 != counts):
        raise _Failure("截面存在多个开口")
    if counts.min() < 2:
        raise _Failure("开口不足两个像素")
    left, right = l.reshape(-1, samples), r.reshape(-1, samples)
    if np.any((left[:, 1:] > right[:, :-1]) | (right[:, 1:] < left[:, :-1])):
        raise _Failure("相邻截面不连通")
    i = np.arange(len(z))
    def cross(j, step):
        value = z[i, j]
        frac = (value-threshold)/(value-z[i, j+step])
        return (a+j+step*frac-center)*dx
    edges = np.column_stack((cross(l, -1), cross(r, 1)))
    if np.any(edges[:, 0] >= 0) or np.any(edges[:, 1] <= 0):
        raise _Failure("开口偏离目标中心")
    return edges


def _residual(edges):
    t = np.arange(len(edges)) - (len(edges)-1)/2
    return edges - edges.mean(axis=0) - np.outer(t, (t @ edges)/(t @ t))


def _invalid(reason):
    return dict(valid=False, reason=reason, cd=np.nan, cd_min=np.nan, cd_max=np.nan,
                ler=np.nan, lwr=np.nan, epe=np.nan, samples=0)


def _pool(items):
    if not items:
        return _invalid("该方向无目标")
    for item in items:
        if not item["valid"]:
            return _invalid(item["reason"])
    total = sum(item["samples"] for item in items)
    def average(key, power=1):
        return (sum(m[key]**power*m["samples"] for m in items)/total)**(1/power)
    # 单次计量合并各目标，重复曝光统计合并各次成功计量的范围。
    return dict(valid=True, reason="", samples=total, cd=average("cd"),
                cd_min=min(m.get("cd_min", m["cd"]) for m in items),
                cd_max=max(m.get("cd_max", m["cd"]) for m in items),
                ler=average("ler", 2), lwr=average("lwr", 2),
                epe=max(m["epe"] for m in items))


def _targets(c, mask, dx):
    """生成方向、沿线中心、横向中心、长度、宽度、两侧保护距离（像素）。"""
    cache = c.get("_target_cache") if c.get("pattern") == "custom" else None
    if cache is None:
        yield from _iter_targets(c, mask, dx)
        return
    if cache.get("mask") is mask:
        yield from cache["targets"]
        return
    # 仅本次扫焦持有几何信息。碎片过多时保持流式遍历。
    source = _iter_targets(c, mask, dx)
    targets = []
    for target in source:
        if len(targets) == 65536:
            targets.clear()
            yield target
            yield from source
            return
        targets.append(target)
        yield target
    cache.update(mask=mask, targets=targets)


def _iter_targets(c, mask, dx):
    n = len(mask)
    mid = (n-1)/2
    if c.get("pattern", "HV") == "custom":
        labels, _ = ndimage.label(mask >= .5)
        for index, box in enumerate(ndimage.find_objects(labels), 1):
            y, x = box
            h, w = y.stop-y.start, x.stop-x.start
            component = labels[box] == index
            # 仅完整矩形按线统计。其他连通域取两轴最长连续弦。
            line = component.all() and h != w
            for direction in ("H", "V"):
                if line and (direction == "H") != (w > h):
                    continue
                u, v = (x, y) if direction == "H" else (y, x)
                region = component.T if direction == "H" else component
                if line:
                    center = (u.start+u.stop-1)/2
                    length = u.stop-u.start
                    start, end = v.start, v.stop
                else:
                    padded = np.pad(region, ((0, 0), (1, 1)))
                    rows, starts = np.nonzero(~padded[:, :-1] & padded[:, 1:])
                    ends = np.nonzero(padded[:, :-1] & ~padded[:, 1:])[1]
                    widths = ends-starts
                    k = np.argmin(np.where(widths == widths.max(),
                                           abs(rows-(len(region)-1)/2), np.inf))
                    center, length = u.start+rows[k], 0
                    start, end = v.start+starts[k], v.start+ends[k]
                width = end-start
                yield direction, center, (start+end-1)/2, length, width, width, width
        return

    from litho.imaging.layout import standard
    pattern = c.get("pattern", "HV")
    # 回编的标准图形仍在原设计位置。只用当前格距把 nm 换成像素。
    original = (c.get("mask_reference") or {}).get("ink", {})
    design_side = float(original.get("size", n*dx))
    design = dict(c, size=design_side) if original else c
    for i, (x, y, w, h, _) in enumerate(standard(design)):
        for direction in ("H", "V"):
            dot = pattern == "dot"
            horizontal = "H" in pattern and i < c.get("count", 3)
            if not dot and (direction == "H") != horizontal:
                continue
            u, v, length, width = (x, y, w, h) if direction == "H" else (y, x, h, w)
            guard = width if c.get("count", 3) == 1 else min(width, (width+float(c.get("gap", 24)))/2)
            left = guard
            if pattern == "HV" and direction == "V":
                h_end = -design_side/4 + length/2
                left = min(left, (v-h_end+width/2)/2)
            yield (direction, mid+u/dx, mid+v/dx, 0 if dot else length/dx,
                   width/dx, left/dx, guard/dx)


def _one(target, field, ref, threshold, dx, mask):
    direction, u, v, length, width, left, right = target
    if width < 2:
        raise _Failure("目标不足两个像素")
    if direction == "H":
        field = field.T
        if mask is not None:
            mask = mask.T
        if ref is not None:
            ref = ref.T
    if length:
        half = length/2-max(width/2, 2)
        start, end = math.ceil(u-half), math.floor(u+half)
        if end-start+1 < 8:
            raise _Failure("扣除线端后不足八个截面")
        if start < 0 or end >= len(field):
            raise _Failure("主体超出视野")
        rows = slice(start, end+1)
    else:
        rows = slice(round(u), round(u)+1)
    a, b = math.ceil(v-left), math.floor(v+right)
    if mask is not None:
        # 自绘时窗口限于最邻近暗隙，防止选中相邻目标。
        a, b = max(0, a), min(len(field)-1, b)
        projection = (mask[rows, a:b+1] >= .5).any(axis=0)
        occupied = np.flatnonzero(projection)+a
        before = occupied[occupied < v-width/2]
        after = occupied[occupied > v+width/2]
        if before.size:
            a = before[-1]+1
        if after.size:
            b = after[0]-1
    if a >= v-width/2 or b <= v+width/2:
        raise _Failure("目标两侧缺少暗区采样")
    def trace(z):
        if not length and u != int(u):
            j = math.floor(u)
            profile = z[j, a:b+1]*(1-(u-j)) + z[j+1, a:b+1]*(u-j)
            if a < 0 or b >= len(z):
                raise _Failure("测量窗超出视野")
            return _trace(profile[None, :], threshold, slice(None), 0, b-a, v-a, dx)
        return _trace(z, threshold, rows, a, b, v, dx)

    edges = trace(field)
    difference = edges if ref is None else edges-trace(ref)
    ler = lwr = np.nan
    if length:
        residual = _residual(difference)
        ler = 3*np.sqrt(np.mean(residual**2))
        lwr = 3*np.sqrt(np.mean((residual[:, 1]-residual[:, 0])**2))
    # 相对目标的向外位移。保留符号供自动曝光平衡多印与漏印。
    displacement = edges * [-1, 1] - width*dx/2
    return dict(valid=True, reason="", samples=len(edges),
                cd=float(np.mean(edges[:, 1]-edges[:, 0])),
                epe=float(np.max(abs(displacement))),
                outward=float(displacement.max()), inward=float(-displacement.min()),
                ler=float(ler), lwr=float(lwr))


def _rectangles(batch, field, ref, threshold, dx, mask):
    """同方向、同长宽的自绘矩形。窗口被裁剪或遇到邻线时交回逐目标路径。"""
    direction, _, _, length, width, _, _ = batch[0]
    if direction == "H":
        field, mask = field.T, mask.T
        if ref is not None:
            ref = ref.T
    u = np.array([t[1] for t in batch])
    v = np.array([t[2] for t in batch])
    half = length/2-max(width/2, 2)
    start = np.ceil(u-half).astype(np.intp)
    samples = int(np.floor(u[0]+half))-start[0]+1
    a = np.ceil(v-width).astype(np.intp)
    span = int(np.floor(v[0]+width))-a[0]+1
    if samples < 8 or a.min() < 0 or a.max()+span > len(mask):
        return None
    rows = start[:, None, None]+np.arange(samples)[None, :, None]
    cols = a[:, None, None]+np.arange(span)
    margin = (span-width)//2
    if ((mask[rows, cols[..., :margin]] >= .5).any() or
            (mask[rows, cols[..., -margin:]] >= .5).any()):
        return None

    def trace(z):
        profiles = z[rows, cols].reshape(-1, span)
        edges = _trace_rows(profiles, threshold, a.repeat(samples), v.repeat(samples),
                            dx, samples)
        return edges.reshape(len(batch), samples, 2)

    edges = trace(field)
    difference = edges if ref is None else edges-trace(ref)
    # 与 _residual 相同的逐目标 float64 归约次序，保留每条线独立的拟合。
    t = np.arange(samples) - (samples-1)/2
    slope = (t @ difference)/(t @ t)
    residual = difference - difference.mean(axis=1, keepdims=True) - t[:, None]*slope[:, None, :]
    ler = 3*np.sqrt(np.mean(residual**2, axis=(1, 2)))
    lwr = 3*np.sqrt(np.mean((residual[:, :, 1]-residual[:, :, 0])**2, axis=1))
    cd = np.mean(edges[:, :, 1]-edges[:, :, 0], axis=1)
    displacement = edges * [-1, 1] - width*dx/2
    outward = displacement.max(axis=(1, 2))
    inward = -displacement.min(axis=(1, 2))
    return [dict(valid=True, reason="", samples=int(samples), cd=float(c),
                 epe=float(max(out, inn)), outward=float(out), inward=float(inn),
                 ler=float(l), lwr=float(w))
            for c, out, inn, l, w in zip(cd, outward, inward, ler, lwr)]


def _scalar_targets(targets, field, ref, threshold, dx, custom):
    groups = {"H": [], "V": []}
    for target in targets:
        items = groups[target[0]]
        if items and not items[-1]["valid"]:
            continue
        try:
            items.append(_one(target, field, ref, threshold, dx, custom))
        except _Failure as error:
            items.append(_invalid(str(error)))
    return groups


def _measure_targets(targets, field, ref, threshold, dx, custom):
    groups = {"H": [], "V": []}
    args = field, ref, threshold, dx, custom
    # 只合并连续的同规格目标，保持 _pool 的加和顺序和首个失效原因。
    for (direction, length, width), run in groupby(targets, lambda t: (t[0], t[3], t[4])):
        items = groups[direction]
        limit = 1
        if length and width >= 2:
            limit = min(1024, max(1, 262144//(length*(2*width+1))))
        while not items or items[-1]["valid"]:
            batch = list(islice(run, limit))
            if not batch:
                break
            if len(batch) >= 8:
                try:
                    measured = _rectangles(batch, *args)
                except _Failure:
                    measured = None
                if measured is not None:
                    items.extend(measured)
                    continue
            items.extend(_scalar_targets(batch, *args)[direction])
    return groups


def _target_distances(mask):
    """到最近异色目标像素中心的欧氏距离（像素）。仅依赖设计，可跨剂量复用。"""
    goal = mask >= .5
    distance = ndimage.distance_transform_edt(goal)
    distance += ndimage.distance_transform_edt(~goal)
    return goal, distance


def measure(c, mask, developed, *, _bounds=None, _scalar=False):
    """主体截面等权。EPE 为最大绝对边缘误差，LER/LWR 为去直线趋势的 3σ。

    cd 为所有截面的平均宽度，cd_min 和 cd_max 为各目标平均宽度的极值。
    标准版图按原设计关联，自绘按输入掩模 0.5 等值分割。H 横截面沿 Y，
    V 沿 X。圆点测中心直径，自绘非矩形测最长轴向弦，均不报线粗糙度。
    自绘 all 的 EPE 另计全图栅格误差：多印点到目标亮区、漏印点到
    目标暗区的最大像素中心距离。方向值仍是截面计量。任一目标失败则汇总无效。
    """
    mask, dx = _grid(c, mask)
    field, _ = _grid(c, developed["latent"])
    ref = developed.get("reference")
    if ref is not None:
        ref, _ = _grid(c, ref)
    if mask.shape != field.shape or (ref is not None and ref.shape != field.shape):
        raise ValueError("掩模和显影数据尺寸不同")
    threshold = _positive(developed.get("threshold", c.get("threshold", 12)), "显影阈值")
    custom = mask if c.get("pattern") == "custom" else None
    if custom is None or _scalar:  # 保留无几何缓存的逐目标基准路径。
        groups = _scalar_targets(_iter_targets(c, mask, dx), field, ref, threshold, dx, custom)
    else:
        groups = _measure_targets(_targets(c, mask, dx), field, ref, threshold, dx, custom)
    result = {}
    for k, items in dict(groups, all=groups["H"]+groups["V"]).items():
        summary = result[k] = _pool(items)
        if not summary["valid"]:
            continue
        if _bounds is None and not (custom is not None and k == "all"):
            continue
        outward = max(item["outward"] for item in items)
        inward = max(item["inward"] for item in items)
        if custom is not None and k == "all":
            cached = c.get("_target_distances")
            goal, distance = (cached[1] if cached is not None and cached[0] is mask
                              else _target_distances(mask))
            printed = field >= threshold
            outward = max(outward, dx*distance[printed & ~goal].max(initial=0.))
            inward = max(inward, dx*distance[goal & ~printed].max(initial=0.))
            summary["epe"] = float(max(outward, inward))
        if _bounds is not None:
            _bounds[k] = outward, inward
    return result


def statistics(c, mask, image, dose=None, trials=8):
    """从 seed 起连续采样。只合并成功样本的方差，失效次数另列。"""
    trials = operator.index(trials)
    if trials <= 0:
        raise ValueError("重复次数须为正整数")
    seed = operator.index(c.get("seed", 42))
    groups = {"H": [], "V": [], "all": []}
    for i in range(trials):
        sample = develop(dict(c, seed=seed+i), image, dose, stochastic=True)
        for key, result in measure(c, mask, sample).items():
            groups[key].append(result)
    summary = {}
    for key, rows in groups.items():
        good = [r for r in rows if r["valid"]]
        result = _pool(good) if good else rows[0].copy()
        summary[key] = dict(result, trials=trials, failed=trials-len(good),
                            cd_std=float(np.std([r["cd"] for r in good])) if good else np.nan)
    return summary
