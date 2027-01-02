"""确定性焦面 × 剂量矩阵。长度单位 nm，剂量单位 mJ/cm²。

标准图形按所选方向最差单线 CD 判定，自绘按截面及全图栅格最大 EPE 判定。
正 epe_limit (nm) 额外约束最大 EPE。error 取各约束折算到相对公差尺度的最大值。
found 表示至少有一格可测。超差仍保留计量值，失效格误差为 inf。
DOF 只计最佳剂量下包含最佳点的连续合格采样段，不跨越失效点或外推。
limits_interp 在该段两侧按相对误差线性插值，dof_interp 为两端之差（nm）。
触及扫描边界（clipped）或紧邻缺测点时，该侧只计到合格采样端点。
无合格点时两种 limits 均为 None，两种焦深均为 0.0。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from litho.imaging import pupil_energy
from litho.imaging.optics import Optics
import litho.imaging.resist as resist


_MEASURES = ("cd", "ler", "lwr", "epe")


def window(axis, passed, i):
    """返回包含 i 的连续合格段（含两端），该点不合格时返回 None。"""
    if not passed[i]:
        return None
    a = b = i
    while a and passed[a-1]:
        a -= 1
    while b+1 < len(axis) and passed[b+1]:
        b += 1
    return a, b


def _interpolate_limits(focus, errors, segment, tolerance):
    """仅在相邻样点夹住容差时求交点。返回区间和未插值侧的原因。"""
    if segment is None:
        return None, "无合格点"

    notes = []

    def crossing(k, neighbor, side):
        x = float(focus[k])
        if not 0 <= neighbor < len(focus):
            notes.append(side + "侧扫描截断")
            return x
        inside, outside = float(errors[k]), float(errors[neighbor])
        if not math.isfinite(outside):
            notes.append(side + "侧邻点缺测")
            return x
        if inside == tolerance:
            return x
        fraction = (tolerance-inside)/(outside-inside)
        return x + fraction*(float(focus[neighbor])-x)

    left, right = segment
    limits = crossing(left, left-1, "左"), crossing(right, right+1, "右")
    return limits, "、".join(notes)


def _directions(c):
    pattern = c.get("pattern", "HV")
    target = c.get("target", "both")
    if target not in ("both", "H", "V"):
        raise ValueError("目标须为 both、H 或 V")
    if pattern == "HV":
        return ("H", "V") if target == "both" else (target,)
    if pattern in ("H", "V"):
        return (pattern,)
    if pattern in ("custom", "dot"):
        return ("all",)
    raise ValueError("未知版图类型")


def _number(value, name, minimum=-math.inf):
    x = float(value)
    if not math.isfinite(x) or x < minimum:
        raise ValueError(f"{name}超出范围或非有限数")
    return x


def _criteria(c):
    cd = _number(c.get("cd", 20), "目标 CD", 0)
    if not cd:
        raise ValueError("目标 CD 须为正数")
    return (cd, _number(c.get("tolerance", .1), "相对公差", 0),
            _number(c.get("epe_limit", 0), "EPE 上限", 0))


def metrics(c, mask, d):
    """共同目标报告所有选中方向中偏差最大的单线 CD，自绘按全图最大 EPE 判定。"""
    summary, by_dir, _ = _score(c, mask, d)
    return summary, by_dir


def _score(c, mask, d, *, search=False):
    cd, tol, limit = _criteria(c)
    dirs = _directions(c)
    custom = c.get("pattern") == "custom"
    bounds = {} if search and (custom or limit) else None
    r = resist.measure(c, mask, d) if bounds is None else resist.measure(c, mask, d, _bounds=bounds)
    selected = [r.get(k, {}) for k in dirs]

    def value(item, key):
        try:
            return float(item[key])
        except (KeyError, TypeError, ValueError):
            return math.nan

    def invalid():
        v = dict.fromkeys(_MEASURES, math.nan)
        v.update(error=math.inf, passed=False, valid=False)
        return v, r, math.nan

    widths = []
    for item in selected:
        # 旧版计量只有方向均值。仅在缺键时回退，不用均值掩盖失效的单线。
        mean = value(item, "cd")
        lo = mean if custom or "cd_min" not in item else value(item, "cd_min")
        hi = mean if custom or "cd_max" not in item else value(item, "cd_max")
        if (not item.get("valid", False) or not 0 < lo <= hi < math.inf
                or not 0 < mean < math.inf):
            return invalid()
        widths.extend((lo, hi))

    lo, hi = min(widths), max(widths)
    balance = (lo-cd) + (hi-cd)
    # 等偏差优先较小 CD，避免机器舍入误差使方向在最佳剂量处跳变。
    v = dict(cd=lo if balance <= 8*math.ulp(cd) else hi)
    for key in ("ler", "lwr", "epe"):
        numbers = [value(item, key) for item in selected]
        # 点图案没有线粗糙度。缺测值不应受 H/V 排列顺序影响。
        v[key] = max(numbers, key=abs) if all(map(math.isfinite, numbers)) else math.nan
    # 直接比较 nm 闭区间，避免 17.6/16 - 1 在 10% 的边界被误判。
    delta = abs(v["epe"]) if custom else max(abs(lo-cd), abs(hi-cd))
    error = delta / cd
    if not math.isfinite(error):
        return invalid()
    within = delta <= cd*tol if custom else cd*(1-tol) <= lo and hi <= cd*(1+tol)
    if within:
        error = min(error, tol)
    if limit:
        epe = abs(v["epe"])
        if not math.isfinite(epe):
            return invalid()
        # 在同一尺度比较 CD 与 EPE，保持 DOF 插值的交点为 tol。
        edge_error = tol*(epe/limit) if tol else max(0., epe-limit)/cd
        error = max(error, edge_error)
        within = within and epe <= limit
    if not within:
        error = max(error, math.nextafter(tol, math.inf))
    if bounds is not None:
        # 在每个可测区间，剂量增加时外扩单调增加，内缩单调减少。
        # 取两侧最坏约束之差求根，避免只优化 CD 或在栅格平台上漏掉窄窗口。
        out, inside = (max(bounds[k][j] for k in dirs) for j in (0, 1))
        if custom:
            balance = out - inside
        elif tol:
            scale = cd*tol/limit
            balance = max(hi-cd, out*scale) - max(cd-lo, inside*scale)
        else:
            balance = max(hi-cd, out-limit) - max(cd-lo, inside-limit)
    v.update(error=error, passed=within, valid=True)
    return v, r, balance


def evaluate(c, image, dose, mask, stochastic=False):
    d = resist.develop(c, image, float(dose), stochastic=stochastic)
    summary, by_dir = metrics(c, mask, d)
    return d, summary, by_dir


# 仅缓存标量。reason 引用 resist 中的固定原因字符串，不保留显影数组。
_SUMMARY = np.dtype([(k, float) for k in (*_MEASURES, "error")] +
                    [("passed", bool), ("valid", bool)])
_GROUP = np.dtype([("valid", bool), ("reason", object), ("samples", np.int64)] +
                  [(k, float) for k in (*_MEASURES, "cd_min", "cd_max")])
_DETAILS = np.dtype([("summary", _SUMMARY), ("H", _GROUP), ("V", _GROUP), ("all", _GROUP)])
_DETAIL_LIMIT = 32 << 20


def _preview_side(nf):
    """所有焦面共用 64 MiB 的 float32 预览预算。"""
    for side in (512, 256, 128):
        if nf * side**2 * np.dtype(np.float32).itemsize <= 64 << 20:
            return side
    return 0


def _store_preview(out, latent, dose=1.):
    """只供拖动预览。先取区块均值，再归一化，避免分配全尺寸副本。"""
    side = len(out)
    block = len(latent) // side
    small = latent.reshape(side, block, side, block).mean(axis=(1, 3))
    if dose != 1.:
        small /= dose
    out[:] = small


def _preview_contrast(out, field, level):
    """Split bright and dark contributions before previewing nonlinear resist.

    Retain area fractions and bright flux, so a narrow bright line is not
    averaged into its surroundings before applying the development threshold.
    These are for display only, never for metrics or pass/fail decisions.
    """
    side = out.shape[-1]
    block = len(field)//side
    for start in range(0, side, 32):
        rows = slice(start, start+32)
        patch = field[start*block:(start+32)*block]
        bright = patch >= level
        _shape = (-1, block, side, block)
        out[0, rows] = bright.reshape(_shape).mean(axis=(1, 3))
        out[1, rows] = np.where(bright, patch, 0.).reshape(_shape).mean(axis=(1, 3))


def _store_metrics(row, v, by):
    for name in _DETAILS.names:
        values = v if name == "summary" else by[name]
        row[name] = tuple(values[k] for k in row[name].dtype.names)


def cached_metrics(result, i, j):
    """确定性扫描计量的 (v, by) 独立副本，未缓存或越界时返回 None。

    范围扫描及自动模式非中心点（零剂量除外）沿用单位潜像缩放阈值，
    临界像素可能因舍入而与逐剂量 evaluate 不同。
    与 evaluate 一样，passed 尚未叠加 sraf_peak > .9 的安全限制。
    随机显影或更换目标、工艺参数后不可复用。
    """
    details = result.get("_metrics")
    if details is None or not (0 <= i < details.shape[0] and 0 <= j < details.shape[1]):
        return None
    row = details[i, j]
    values = {name: dict(zip(row[name].dtype.names, row[name].tolist()))
              for name in _DETAILS.names}
    return values.pop("summary"), values


def _count(value, name, minimum=1):
    x = _number(value, name, minimum)
    if not x.is_integer():
        raise ValueError(f"{name}须为整数")
    return int(x)


def _check_axis(axis, name):
    if not np.isfinite(axis).all() or np.any(axis[1:] <= axis[:-1]):
        raise ValueError(f"{name}采样超出浮点范围或相邻采样点重合")


def _axes(c):
    """在创建成像器和分配数组之前检查有效参数。"""
    _directions(c)
    _criteria(c)
    n = _count(c.get("n", 256), "网格数", 2)
    f = _number(c.get("focus", 0), "焦面")
    span = _number(c.get("focus_span", 80), "离焦半宽", 0)
    nf = _count(c.get("focus_steps", 9), "焦面数") if span else 1
    nominal = _number(c.get("dose", 40), "基准剂量", 0)
    mode = c.get("dose_mode", "fixed" if "dose" in c else "auto")
    if mode == "fixed":
        nd = 1
    elif mode == "range":
        low = _number(c.get("dose_min", 25), "剂量下限", 0)
        high = _number(c.get("dose_max", 55), "剂量上限", 0)
        if low >= high:
            raise ValueError("剂量上限需大于下限")
        nd = _count(c.get("dose_steps", 11), "剂量采样数", 2)
    elif mode == "auto":
        nd = max(13, _count(c.get("dose_steps", 11), "剂量采样数"))
        if nd % 2 == 0:
            nd += 1
    else:
        raise ValueError("剂量模式须为 fixed、range 或 auto")
    if 8*n*n*nf + 48*nf*nd > 3_200_000_000:
        raise ValueError("工艺窗口缓存超过 3.2 GB，请减少焦面数、剂量数或网格。")
    # 奇数采样的中心直接使用标称焦面，避免大跨度相减丢失低位。
    with np.errstate(over="ignore", invalid="ignore"):
        focus = np.linspace(f-span, f+span, nf) if nf > 1 else np.array([f])
    if nf % 2:
        focus[nf//2] = f
    _check_axis(focus, "焦面")
    dose = None
    if mode == "fixed":
        dose = np.array([nominal])
    elif mode == "range":
        dose = np.linspace(low, high, nd)
        _check_axis(dose, "剂量")
    return n, focus, dose, nd, f, nominal


def _profiles(c, mask, field, check):
    """按 resist 的目标及主体截面取样，仅用于限定搜索域，最终由 measure 判定。"""
    dirs = _directions(c)
    dx = float(c.get("size", 256))/len(mask)
    for direction, u, v, length, width, left, right in resist._targets(c, mask, dx):
        check()
        if "all" not in dirs and direction not in dirs:
            continue
        z = field.T if direction == "H" else field
        half = length/2 - max(width/2, 2)
        rows = (slice(math.ceil(u-half), math.floor(u+half)+1) if length
                else slice(round(u), round(u)+1))
        a, b = math.ceil(v-left), math.floor(v+right)
        if c.get("pattern") == "custom":
            m = mask.T if direction == "H" else mask
            a, b = max(0, a), min(len(m)-1, b)
            occupied = np.flatnonzero((m[rows, a:b+1] >= .5).any(axis=0)) + a
            before, after = occupied[occupied < v-width/2], occupied[occupied > v+width/2]
            if before.size:
                a = before[-1]+1
            if after.size:
                b = after[0]-1
        if (width < 2 or a < 0 or b >= len(z) or a >= v-width/2 or b <= v+width/2
                or (length and (rows.stop-rows.start < 8 or rows.start < 0 or rows.stop > len(z)))):
            return
        if not length and u != int(u):
            j = math.floor(u)
            t = u-j
            profile = (1-t)*z[j, a:b+1] + t*z[j+1, a:b+1]
            yield profile[None, :], v-a
        else:
            yield z[rows, a:b+1], v-a


def _intervals(c, mask, field, check):
    """单位剂量下的可测阈值区间。阈值 T 对应实际剂量 threshold / T。"""
    low, high = 0., math.inf
    gaps = []
    for z, center in _profiles(c, mask, field, check):
        # 两端须暗、中心须亮，至少相邻两像素曝光，且相邻截面开口有交集。
        low = max(low, float(z[:, [0, -1]].max()))
        j = math.floor(center)
        t = center-j
        high = min(high, float(((1-t)*z[:, j]+t*z[:, j+1]).min()),
                   float(np.minimum(z[:, 1:], z[:, :-1]).max(axis=1).min()))
        if len(z) > 1:
            high = min(high, float(np.minimum(z[1:], z[:-1]).max(axis=1).min()))
        if low >= high:
            return
        # 谷底低于 T、两侧峰均达到 T 时存在多个开口，整个阈值段都不可测。
        peaks = np.minimum(np.maximum.accumulate(z, axis=1),
                           np.maximum.accumulate(z[:, ::-1], axis=1)[:, ::-1])
        split = (z < peaks) & (peaks > low) & (z < high)
        if split.any():
            gaps.append((z[split], peaks[split]))
    if not math.isfinite(high):
        return
    if gaps:
        starts, ends = (np.concatenate(parts) for parts in zip(*gaps))
        order = starts.argsort()
        starts, ends = starts[order], np.maximum.accumulate(ends[order])
        # 合并重叠禁区，只保留上下界内的可测间隙。
        for k in np.flatnonzero(starts > np.r_[low, ends[:-1]]):
            a = max(low, ends[k-1]) if k else low
            if a < min(starts[k], high):
                yield a, min(starts[k], high)
        low = max(low, ends[-1])
    if low < high:
        yield low, high


def _rank(v, df, de):
    # 仅在浮点舍入精度内并列时，才比较 EPE 及与标称工况的距离。
    epe = abs(v["epe"])
    return (not v["passed"], round(v["error"], 12),
            round(epe, 10) if math.isfinite(epe) else math.inf, abs(df), abs(de))


def _measure(c, target, field, dose, *, search=False):
    # 无噪声下扩散是线性的，缩放阈值与缩放整幅潜像得到相同的亚像素交点。
    return _score(c, target, {"latent": field, "threshold": float(c.get("threshold", 12))/dose},
                  search=search)


def _auto(c, target, field, check, image=None):
    """在各可测区间中找最小的最大误差，返回该焦面的最优剂量及计量值。"""
    nominal = float(c.get("dose", 40))
    threshold = float(c.get("threshold", 12))
    best = None

    def sample(t, verify=False):
        nonlocal best
        check()
        if t <= 0:
            return math.inf
        dose = threshold/float(t)
        if not 0 < dose < math.inf:
            return math.inf
        if verify and image is not None:
            # 扩散和剂量缩放的舍入顺序可改变恰达阈值的像素归属。
            v, _, balance = _score(c, target, resist.develop(c, image, dose), search=True)
        else:
            v, _, balance = _measure(c, target, field, dose, search=True)
        if not v["valid"]:
            return math.inf
        key = _rank(v, 0, dose-nominal)
        if best is None or key < best[0]:
            best = key, dose, v
        return balance

    for low, high in _intervals(c, target, field, check):
        # 暗端必须严格低于阈值。亮端可等于阈值（如平顶像），由计量确认。
        low, high = max(float(low),c.get("_sraf_floor",0.)), float(high)
        if high<low:continue
        margin = min((high-low)/4, max((high-low)*1e-12, 8*math.ulp(high)))
        a, b = low+margin, high
        if nominal > 0 and a <= threshold/nominal < b-margin:
            sample(threshold/nominal)
        fa, fb = sample(a), sample(b, verify=True)
        if not math.isfinite(fb) or fa > 0 > fb:
            # 求根两端均用同一缩放模型，避免实际显影与近似端点异号。
            b = high-margin
            fb = sample(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            sample(a+(b-a)/2)
        if a >= b:
            continue
        if fa > 0 > fb and math.isfinite(fa):
            brentq(sample, a, b, xtol=math.ulp(b), rtol=4*math.ulp(1.))
    return None if best is None else best[1:]


def run(c, mask, progress=lambda *_: None, cancel=lambda: False, target_mask=None, assist_mask=None,
        *, collect_pupil=False):
    """扫描时关闭随机性。传入 target_mask 可相对 OPC 前的原始设计计量。

    省略 dose_mode 时，已指定 dose 则固定曝光，两者均省略则自动搜索。
    collect_pupil=True 时复用首焦面光路生成 pupil_energy，closure_error 为
    瞳面预测均值与首张空中像均值的绝对差。内部批量计算默认跳过采集。
    """
    def check():
        if cancel is not None and cancel():
            raise InterruptedError("工艺窗口计算已取消")

    def report(fraction, message):
        if progress is not None:
            progress(fraction, message)
        check()

    check()
    cfg = dict(c, stochastic_on=False)
    n, focus, dose, nd, f0, d0 = _axes(cfg)
    # 首次进度回调前固定目标。只读视图也可能有可写的底层数组。
    shared = target_mask is None or target_mask is mask
    mask = np.asarray(mask)
    design = mask if shared else np.asarray(target_mask)
    target = np.array(design, dtype=float, copy=True)
    target.setflags(write=False)
    if target.shape != (n, n) or not np.isfinite(target).all():
        raise ValueError("目标掩模须为 n×n 有限数矩阵")
    # 同一实数掩模只保留一份快照。共享存储的不同视图或复振幅须保留原光学值。
    if shared and not np.iscomplexobj(mask):
        mask = target
    else:
        mask = np.array(mask, dtype=np.complex128, copy=True)
    del design
    if cfg.get("pattern") == "custom":
        cfg["_target_distances"] = target, resist._target_distances(target)
        cfg["_target_cache"] = {}
    guard=None
    if assist_mask is not None and np.any(assist_mask):
        from scipy.ndimage import maximum_filter
        if np.shape(assist_mask)!=(n,n):raise ValueError("辅助区尺寸与掩模不一致")
        guard=maximum_filter(np.asarray(assist_mask,bool),3,mode="wrap")
    nf = len(focus)
    auto = dose is None
    mode = "自动" if auto else "固定" if nd == 1 else "范围"
    report(0., f"准备工艺窗口计算   {nf} 个焦面 × {nd} 个剂量点（{mode}）")
    engine = Optics(cfg, mask, cancel=cancel)
    if cfg.get("dynamic_coating") and cfg.get("tmm_on"):
        if cfg.get("jones_on", True) and cfg.get("jones_map") is not None and len(cfg["jones_map"]):
            report(0., "采用导入的 Jones 复瞳，动态膜系不重复叠加。")
        else:
            from .coating_pupil import diagnostics
            coordinates = [params[4] for params in engine.fields if len(params) == 5] or [0.]
            field_x = engine.electromagnetic.c.get("_field_x_mm", 0.)
            for pos in sorted(set((min(coordinates), max(coordinates)))):
                info = diagnostics(dict(cfg, _field_x_mm=field_x, _slit_pos=pos))
                report(0., f"动态镀膜 · X={field_x:g} mm，H={pos:+.3g} · 等面积瞳样本几何通过 "
                       f"{info['pass_fraction']:.2%} · 非偏振平均功率 {info['mean_power']:.3%} · "
                       f"{info['limitation']}")
    rcwa_reports = {}
    if cfg.get("em_on"):
        rcwa_reports = engine.electromagnetic.reports
        report(0., f"RCWA 光源并行数 · {engine.electromagnetic.schedule} · 按光源原顺序积分")
        def on_source(index, count, info):
            if index == 0 or index+1 == count or (index+1) % max(1, count//10) == 0:
                report(.55*(index+1)/(nf*count)*.45,
                       f"掩模电磁响应   照明点 {index+1}/{count}   h = {info['order']}   {info['backend']}")
        engine.electromagnetic.on_source = on_source
    del mask
    collector = pupil_energy.collect(engine) if collect_pupil else None
    pupil = None
    images = np.empty((nf, n, n))
    # 仅在小网格缓存第二遍计量要用的单位剂量潜像，避免大矩阵内存翻倍。
    fields = {}
    candidates = []
    for i, f in enumerate(focus):
        report(.55*(i/nf), f"传播计算   {i+1}/{nf}    离焦 {f:+.10g} nm")
        images[i] = engine.image(float(f))
        if i == 0 and rcwa_reports:
            from .em_response import format_reports
            report(.55*.48/nf, format_reports(rcwa_reports))
            report(.55*.49/nf, engine.electromagnetic.execution_summary())
            engine.electromagnetic.on_source = None
        check()
        if not np.isfinite(images[i]).all():
            raise ValueError("光强有非有限值，请检查导入数据")
        if collector is not None:
            pupil = collector.finish()
            image_mean = float(images[0].mean(dtype=np.float64))
            pupil["closure_error"] = abs(pupil["mean_image"] - image_mean)
            collector = None
        if auto:
            report(.55*(i+.5)/nf, f"自动搜索剂量   焦面 {i+1}/{nf}   离焦 {f:+.10g} nm")
            field = resist.develop(cfg, images[i], 1.)["latent"]
            if images.nbytes <= 128 << 20:
                fields[i] = field
            if guard is not None:
                cfg["_sraf_floor"]=float(field[guard].max())/.9
            opt = _auto(cfg, target, field, check, images[i])
            if opt is not None:
                d, v = opt
                candidates.append((_rank(v, f-f0, d-d0), d))
                detail = f"候选剂量 {d:.12g} mJ/cm²   相对误差 {v['error']:.6%}"
            else:
                detail = "无可测剂量"
            report(.55*((i+1)/nf), f"自动搜索结果   焦面 {i+1}/{nf}   {detail}")
            del field
    del engine

    if auto:
        # 剂量轴只供浏览，搜索本身不受手动范围限制。全失效时仍返回可查看的矩阵。
        center = min(candidates)[1] if candidates else (d0 or 40.)
        # 中心附近加密，同时保留 ±50% 的曝光范围。
        x = np.linspace(-1., 1., nd)
        dose = (1 + x*(.15+.35*x*x))*center
        dose[nd//2] = center
        if not np.isfinite(dose).all() or dose[0] <= 0:
            raise ValueError("自动剂量超出数值范围，请检查光强和阈值")
        _check_axis(dose, "自动剂量")

    result = {key: np.empty((nf, nd)) for key in (*_MEASURES, "error")}
    if guard is not None:
        import litho.optimization.sraf_check as sraf_check
        ratios=sraf_check.check_window(cfg,images,dose,assist_mask,cancel)
        report(.55,f"辅助区峰值超过阈值 90% 的采样点 {int((ratios>.9).sum())}/{nf*nd}")
    # 超大扫描保留原有回退路径，不为每个剂量保存整幅潜像。
    details = None
    if (n >= 1024 or cfg.get("pattern") == "custom") and nf*nd*_DETAILS.itemsize <= _DETAIL_LIMIT:
        details = np.empty((nf, nd), dtype=_DETAILS)
    fixed_preview = contrast = preview = None
    if n >= 1024 and n % 512 == 0 and (nd > 1 or dose[0] > 0):
        side = _preview_side(nf)
        if side:
            preview = np.empty((nf, side, side), dtype=np.float32)
            if nd == 1 and nf > 1:
                fixed_preview = np.empty_like(preview)
            elif nd > 1 and dose[nd//2] > 0:
                contrast = np.empty((nf, 2, side, side), dtype=np.float32)
                split = float(cfg.get("threshold", 12))/dose[nd//2]
    passed = np.empty((nf, nd), dtype=bool)
    best = None
    for i, image in enumerate(images):
        check()
        if nd > 1:
            field = fields.pop(i, None)
            if field is None:
                field = resist.develop(cfg, image, 1.)["latent"]
            if preview is not None:
                _store_preview(preview[i], field)
                if contrast is not None:
                    _preview_contrast(contrast[i], field, split)
        for j, d in enumerate(dose):
            report(.55+.44*(i*nd+j)/(nf*nd),
                   f"显影计量   焦面 {i+1}/{nf}（{focus[i]:+.10g} nm）   "
                   f"剂量 {j+1}/{nd}（{d:.12g} mJ/cm²）")
            if nd == 1 or d == 0 or (auto and j == nd//2):
                dev, v, by = evaluate(cfg, image, d, target)
                if nd == 1 and preview is not None:
                    _store_preview(preview[i], dev["latent"], d)
                    if fixed_preview is not None:
                        _store_preview(fixed_preview[i], dev["resist"])
                del dev
            else:
                v, by, _ = _measure(cfg, target, field, float(d))
            if details is not None:
                # 保留扫描原值，SRAF 安全限制由显示端另行叠加。
                _store_metrics(details[i, j], v, by)
            for key, array in result.items():
                array[i, j] = v[key]
            if guard is not None and ratios[i,j]>.9:
                v["passed"]=False
            passed[i, j] = v["passed"]
            key = _rank(v, focus[i]-f0, d-d0)
            if best is None or key < best[0]:
                best = key, (i, j)

    check()
    if details is not None:
        result["_metrics"] = details
    if preview is not None:
        result["latent_preview"] = preview
    if contrast is not None:
        result["_contrast_preview"] = contrast
    if fixed_preview is not None:
        result["_fixed_preview"] = fixed_preview
    if guard is not None:result['sraf_peak']=ratios
    if rcwa_reports:
        result["rcwa_reports"] = rcwa_reports
        from .rcwa_convergence import summarize
        verdict = summarize(rcwa_reports)
        if verdict is not None:
            result["rcwa_convergence"] = verdict
    if pupil is not None:
        result["pupil_energy"] = pupil
    i, j = best[1]
    w = window(focus, passed[:, j], i)
    limits = None if w is None else tuple(float(focus[k]) for k in w)
    limits_interp, note = _interpolate_limits(focus, result["error"][:, j], w, _criteria(cfg)[1])
    if guard is not None and w and any(0<=k<nf and ratios[k,j]>.9 for k in (w[0]-1,w[1]+1)):
        limits_interp=None
        note="辅助区安全限制截断合格区，仅报告采样焦深"
    result.update(focus=focus, dose=dose, images=images, best=(i, j),
                  found=bool(np.isfinite(result["error"][i, j])), passed=passed,
                  dof=limits[1]-limits[0] if limits else 0., limits=limits,
                  limits_interp=limits_interp,
                  dof_interp=limits_interp[1]-limits_interp[0] if limits_interp else 0.,
                  clipped=bool(w and (w[0] == 0 or w[1] == nf-1)))
    count = int(passed.sum())
    detail = (f"最佳离焦 {focus[i]:+.10g} nm   剂量 {dose[j]:.12g} mJ/cm²"
              if result["found"] else "无可测点")
    if result["found"] and not count:
        detail = f"仅候选，未通过公差   离焦 {focus[i]:+.10g} nm   剂量 {dose[j]:.12g} mJ/cm²"
    report(1., f"工艺窗口计算完成   合格 {count}/{nf*nd}   {detail}   "
               f"采样焦深 {result['dof']:.10g} nm   插值焦深 {result['dof_interp']:.10g} nm"
               + (f"（{note}）" if note else ""))
    return result
