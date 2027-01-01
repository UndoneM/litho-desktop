"""栅格联合优化。所有长度为晶圆侧 nm，面积为 nm²。

目标固定为输入振幅 >= 0.5。仅 HV 预设有明确的左右分组，其他图形
整幅评分。自由照明在全瞳方格或参考环带上重分配能量。旧接口兼容扩展和仅调权。
自定义源全暗时按给定方向等权起步，空列表用默认圆盘。
OPC 默认试移边、锤头和角点补偿，也可选 ilt 或 curve 的薄掩模伴随提议。
SRAF 试加独立平行条和轮廓段。启发式搜索不保证全局最优或满足掩模制造规则。默认只检查
标称工况，opt_df (nm)、opt_de (相对剂量半幅，0~1 不含1) 可扩展
到九点。sraf_peak 为辅助区及一像素邻域有效剂量与阈值之比的峰值，上限 0.9。
辅助区安全性仅针对这些离散工况的确定性显影。
"""
import heapq
import inspect
import math
import time
import warnings

import numpy as np
from scipy import ndimage as ndi

from litho.core import precision
from litho.imaging import compute_backend
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.imaging.source as source
import litho.optimization.mask_rules as mask_rules
import litho.optimization.assist_rules as assist_rules
import litho.optimization.segment_opc as segment_opc
import litho.optimization.illumination_solve as illum
from fractions import Fraction


def _number(c, key, default):
    x = float(c.get(key, default))
    if not math.isfinite(x):
        raise ValueError(f"{key} 必须是有限数")
    return x


def _region(c, n):
    target = c.get("target", "both")
    if target not in ("H", "V", "both"):
        raise ValueError("目标须为 H、V 或 both")
    if c.get("pattern") == "HV":
        if target == "H":
            return np.s_[:, :n//2]
        if target == "V":
            return np.s_[:, n//2:]
    return np.s_[:, :]


def _errors(goal, binary, roi, area):
    over = np.count_nonzero(binary[roi] & ~goal[roi])
    under = np.count_nonzero(~binary[roi] & goal[roi])
    return dict(over_nm2=over*area, under_nm2=under*area,
                error_nm2=(over+under)*area,
                full_error_nm2=np.count_nonzero(binary != goal)*area)


def _smooth(a, sigma, backend="cpu"):
    # 周期边界与曝光、胶扩散一致。大半径使用频域高斯滤波。
    if sigma <= 8:
        return ndi.gaussian_filter(a, sigma, mode="wrap")
    if backend != "cpu":
        cfg = {"compute_backend": backend}
        spectrum = compute_backend.fft2(a, cfg)
        ndi.fourier_gaussian(spectrum, sigma, output=spectrum)
        return compute_backend.fft2(spectrum, cfg, inverse=True).real.copy()
    # CPU 沿用实数半谱，减少大网格的内存峰值。
    from scipy import fft
    spectrum = fft.rfft2(a)
    ndi.fourier_gaussian(spectrum, sigma, n=a.shape[1], output=spectrum)
    return fft.irfft2(spectrum, s=a.shape)


def _edge_trials(main, residual, px, scale, backend="cpu"):
    # 正残差表示漏印，在邻域内扩张。每轮最多移动约一个光学尺度的 1/10。
    radius = max(1, round(.1*scale/px))
    signal = _smooth(residual, max(.6, .12*scale/px), backend)
    for r in dict.fromkeys((radius, max(1, radius//2), 1)):
        size = 2*r+1
        trial = np.where(signal > .02, ndi.maximum_filter(main, size, mode="wrap"),
                         np.where(signal < -.02, ndi.minimum_filter(main, size, mode="wrap"), main))
        if np.any(trial != main):
            yield trial
    # 混合修正失败时分别尝试欠曝和过曝边缘。
    for sign, op in ((1, ndi.maximum_filter), (-1, ndi.minimum_filter)):
        trial = np.where(sign*signal > .08, op(main, 3, mode="wrap"), main)
        if np.any(trial != main):
            yield trial


def _end_trials(main, goal, residual, px, scale, backend="cpu"):
    """从固定目标识别孤立矩形线端和任意直角凸角。"""
    labels, _ = ndi.label(goal)
    heads = np.zeros_like(goal)
    r = max(1, round(.1*scale/px))
    for label, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        h, w = ys.stop-ys.start, xs.stop-xs.start
        if max(h, w) < 2*min(h, w) or not (labels[ys, xs] == label).all():
            continue
        view, along, across = (heads, ys, xs) if h > w else (heads.T, xs, ys)
        # 排除跨周期边界延续的线和被邻近图形遮挡的端面。
        target = goal if h > w else goal.T
        for end, sign in ((along.start, -1), (along.stop-1, 1)):
            if target[(end+sign) % len(goal), across].any():
                continue
            view[end, across] = True
    signal = _smooth(residual, max(.6, .08*scale/px), backend)
    heads &= signal > .02
    # 每个 2×2 邻域只有一个亮像素时，该亮像素为凸角。
    corners = np.zeros_like(goal)
    for dy in (-1, 1):
        row = np.roll(goal, dy, 0)
        for dx in (-1, 1):
            corners |= goal & ~row & ~np.roll(goal | row, dx, 1)
    corners &= signal > .02
    for kind, seeds in (("锤头", heads), ("角点", corners)):
        if not seeds.any():
            continue
        for size in dict.fromkeys((r, max(1, r//2), 2*r)):
            patch = ndi.maximum_filter(seeds, 2*size+1, mode="wrap")
            # 只保留与现有主图相连的补块。
            patch = ndi.binary_propagation(patch & (main > 0), mask=patch)
            if (patch & (main < 1)).any():
                yield kind, np.maximum(main, patch)


def _assist_trials(main, goal, bars, residual, px, scale, iteration, minimum=1, backend="cpu"):
    occupied = (main > 0) | goal
    if not occupied.any() or occupied.all():
        return
    width = min(len(main),max(minimum, round(.1*scale/px)))
    pad = max(4, round(.75*scale/px)+1) + width
    padded = np.pad(~occupied, pad, mode="wrap")
    dist = ndi.distance_transform_edt(padded)[pad:-pad, pad:-pad].copy()
    del padded
    allowed = ndi.maximum_filter(bars, 2*width+3, mode="wrap") == 0 if bars.any() else True
    # 沿局部欠印处的外法线尝试辅助段，无需将任意轮廓拆成矩形。
    signal = _smooth(residual, max(.6, .15*scale/px), backend)
    reach = max(1, round(.85*scale/px))
    near = ndi.maximum_filter(signal, 2*reach+1, mode="wrap") > .035
    # 轴向投影截去环绕端头的弧段，优先尝试分离的平行条。
    for factor in (.55, .75, .4):
        start = max(3, round(factor*scale/px) + iteration % 2)
        strip = (dist >= start) & (dist < start+width) & allowed & near
        if not strip.any():
            continue
        reach_px = start+width-1
        for axis in (0, 1):
            aligned = ndi.maximum_filter1d(occupied, 2*reach_px+1, axis=axis, mode="wrap")
            straight = strip & aligned
            if not straight.any() or np.array_equal(straight, strip):
                continue
            yield bars | straight
            if width > 1:
                thin = straight & (dist < start+width//2)
                if thin.any():
                    yield bars | thin
        yield bars | strip


def _initial_source(c, expand):
    # samples 会移除零权行，先单独保存自定义暗点。全暗时以等权起步。
    dark = np.empty((0, 2))
    if expand and c.get("source") == "custom":
        raw = np.asarray(c.get("source_points", []), dtype=float)
        if raw.shape == (0,):
            return source.samples({"source": "disk"}), dark
        if raw.ndim == 2 and raw.shape[1] == 3:
            dark = raw[raw[:, 2] == 0, :2]
            if len(raw) and len(dark) == len(raw):
                seed = np.column_stack((dark, np.ones(len(dark))))
                return source.samples(dict(c, source_points=seed)), dark[:0]
    return source.samples(c).copy(), dark


def _expand_trials(points, dark):
    """逐组试加瞳内方向，保留原光源的一部分以维持全亮场归一化。"""
    active = set(map(tuple, points[:, :2].round(12)))

    def groups():
        if len(dark):
            # 少量自定义暗点逐一试，大表按方位和半径分组。
            if len(dark) <= 8:
                if len(dark) > 1:
                    yield dark
                for xy in dark:
                    yield [xy]
            else:
                x, y = dark.T
                bins = (abs(x) > abs(y)).astype(int) + 2*(x*x+y*y > .36)
                for k in np.unique(bins):
                    yield dark[bins == k]
        yield [(0., 0.)]
        for r in (.65, .9, .35):
            yield [(r, 0.), (-r, 0.)]
            yield [(0., r), (0., -r)]
            d = r/math.sqrt(2)
            yield [(d, d), (-d, -d), (d, -d), (-d, d)]

    seen = set()
    for group in groups():
        new = {}
        for xy in group:
            key = tuple(np.round(xy, 12))
            if key not in active and key not in new:
                new[key] = xy
        signature = frozenset(new)
        if new and signature not in seen:
            seen.add(signature)
            for fraction in (.65, .2):
                weights = np.full(len(new), fraction/len(new))
                trial = np.vstack((points, np.column_stack((list(new.values()), weights))))
                trial[:len(points), 2] *= 1-fraction
                yield trial


def _source_trial(points, main, residual, make, focus, check, cfg):
    """按单源强度与显影残差的相关性提出权重，再由完整曝光验证。"""
    if len(points) < 2 or not residual.any() or main.min() == main.max():
        return
    # 全亮场归一化随光源改变。大图改用全源的低维权重扰动，
    # 避免分批归一化偏差和 N 张全图的内存峰值。
    if len(points)*main.nbytes > 64 << 20:
        x, y, w = points.T
        for mode in (x*x-y*y, x*x+y*y, 2*x*y, x, y):
            if np.ptp(mode) < 1e-10:
                continue
            for sign in (1, -1):
                check()
                trial = points.copy()
                trial[:, 2] = w*np.exp(sign*mode)
                trial[:, 2] /= trial[:, 2].sum()
                yield trial
        return
    engine = make(main, points)
    stack = engine.components(focus)
    scores = np.einsum("ijk,jk->i", stack, residual)
    del stack
    if illum.vector_clear(cfg):
        # 求导包含随权重变化的统一清场分母。保留老模型的历史提议顺序。
        scores -= illum.relative_clear(cfg, engine, points[:, :2]) * (points[:, 2] @ scores)
    spread = np.ptp(scores)
    if spread <= 1e-12 * max(1., abs(scores).max()):
        return
    trial = points.copy()
    trial[:, 2] *= np.exp(3*(scores-scores.max())/spread)
    trial[:, 2] /= trial[:, 2].sum()
    yield trial
    mixed = points.copy()
    mixed[:, 2] = .75*points[:, 2] + .25*trial[:, 2]
    yield mixed


def run(c, mask, progress, cancel):
    """复算使用原配置（含逐源偏振）与 source='custom'、返回的 source_points。"""
    def check():
        if cancel and cancel():
            raise InterruptedError("优化已取消")

    def report(f, msg):
        nonlocal last_report
        last_report = (f, msg, time.monotonic())
        check()
        if progress:
            progress(f, msg)
        check()

    last_report = None
    report(0., "检查版图和曝光参数")
    precision.validate(c)
    # 手动传表时遵循 Jones 模块的缺省开关，显式关闭始终优先。
    if "jones_on" not in c and (illum.has_states(c) or illum.has_map(c)):
        c = dict(c, jones_on=True)
    if isinstance(c.get("source_jones"), np.ndarray):
        c = dict(c, source_jones=c["source_jones"].tolist())
    grid = _number(c, "n", 256)
    if grid < 2 or not grid.is_integer():
        raise ValueError("n 须为不小于 2 的整数")
    n = int(grid)
    em = c.get("em_on", False)
    backend = c.get("compute_backend", "cpu")
    if em:
        # 仅显示时补齐缺省值，保留与原配置复算一致的电磁响应缓存键。
        c = dict(c, n=n)
        settings = {**precision.defaults(), **c}
        order = settings["rcwa_order"]
        rcwa_method = settings["rcwa_method"]
        solver = precision.RCWA_METHODS[rcwa_method] + " RCWA"
        truncation = f"±{order}"
        if settings["rcwa_adaptive"]:
            truncation = f"自适应上限 ±{order}，容差 {settings['rcwa_tol']:g}"
    top_k = c.get("opt_verify_top_k", 0) if em else 0
    if np.iscomplexobj(mask):
        raise ValueError("优化仅支持实振幅掩模")
    main = np.array(mask, dtype=float, copy=True)
    if main.shape != (n, n) or not np.isfinite(main).all() or main.min() < 0 or main.max() > 1:
        raise ValueError("掩模应为 n×n 的有限振幅，范围 0 到 1")
    px = _number(c, "size", 256)/n
    na = _number(c, "na", .33)
    wavelength = _number(c, "wavelength", 13.5)
    focus = _number(c, "focus", 0)
    dose = _number(c, "dose", 40)
    df = _number(c, "opt_df", 0)
    de = _number(c, "opt_de", 0)
    rounds = _number(c, "rounds", 3)
    if min(px, na, wavelength, dose) <= 0 or df < 0 or not 0 <= de < 1:
        raise ValueError("尺寸、NA、波长、剂量须为正，焦偏半幅非负，剂量半幅应在 [0,1)")
    if rounds < 0 or not rounds.is_integer():
        raise ValueError("轮数须为非负整数")
    rounds = int(rounds)
    focuses = (focus, focus-df, focus+df) if df else (focus,)
    doses = (dose, dose*(1-de), dose*(1+de)) if de else (dose,)
    area = px*px
    if not all(map(math.isfinite, (*focuses, *doses, area*n*n))) or min(area, *doses) <= 0:
        raise ValueError("工况或面积超出数值范围")
    scale = min(wavelength/na, n*px)
    roi = _region(c, n)
    goal = main >= .5
    if em and not np.array_equal(main, goal):
        raise ValueError("RCWA 优化只支持 0/1 二值掩模，请检查输入振幅")
    bars = np.zeros_like(goal)
    rule=c.get("mask_rule","regular")
    if rule not in ("regular","strict","free"):
        raise ValueError("未知的掩模约束模式")
    constrained=rule!="free" and (c.get("opc_on") or c.get("sraf_on"))
    if constrained:
        pitch=px*_number(c,"mag",4)
        limits=[_number(c,"mask_min_"+k,v) for k,v in (("width",40),("gap",32),("bar",20))]
        if min(pitch,*limits)<=0:raise ValueError("掩模尺寸及缩小倍率必须为正")
        width,gap,bar=[max(1,math.ceil(Fraction(str(x))*n/Fraction(str(c.get("size",256)))/Fraction(str(c.get("mag",4))))) for x in limits]
        report(0.,f"掩模侧采样 {pitch:g} nm/px · 主图宽度 ≥ {width} px · 间距 ≥ {gap} px · 辅助宽度 ≥ {bar} px")
        if not np.array_equal(main,goal) or not mask_rules.valid(main,bars,width,gap,bar):
            raise ValueError("输入版图不满足所选的二值掩模宽度或间距要求，请检查版图、缩小倍率及网格采样。")
    opc = c.get("opc_method", "classic")
    if opc not in ("classic", "ilt", "curve"):
        raise ValueError("opc_method 须为 classic、ilt 或 curve")
    if opc != "classic" and c.get("opc_on"):
        for key in ("ilt_steps", "ilt_step", "curve_radius"):
            if key == "curve_radius" and opc != "curve":
                continue
            if key in c and (isinstance(c[key], bool) or not isinstance(c[key], (int, float, np.integer, np.floating))):
                raise ValueError(f"{key} 须为实数")
        steps = _number(c, "ilt_steps", 6)
        if not steps.is_integer() or not 1 <= steps <= 100:
            raise ValueError("ilt_steps 须为 1 至 100 的整数")
        if not .001 <= _number(c, "ilt_step", .15) <= 1:
            raise ValueError("ilt_step 须在 [0.001, 1] 内")
        if opc == "curve" and not .1 <= _number(c, "curve_radius", 4.) <= 200:
            raise ValueError("curve_radius 须在 [0.1, 200] 晶圆 nm 内")
    solving = bool(rounds and c.get("smo_on"))
    # API callers without a search mode retain V1.4 semantics.
    mode=c.get("smo_mode","legacy")
    if mode not in ("grid","annulus","legacy","locked"):raise ValueError("未知 SMO 模式")
    expand = solving and mode == "legacy" and c.get("smo_expand", True)
    states = illum.has_states(c)
    if states and solving and (expand or mode in ("grid", "annulus")):
        raise ValueError("逐源偏振 source_jones 无法映射到新方向，请改用 smo_mode='locked' 仅调权或关闭 SMO")
    pool=None
    excluded = 0
    if solving and mode in ("grid","annulus"):
        pool=illum.basis(mode)
        if em:
            keep = illum.covered(c, pool)
            excluded = int((~keep).sum())
            pool = pool[keep]
        points=illum.start(c,pool)
        note = f" · {solver} {truncation} 排除 {excluded} 个未覆盖方向" if em else ""
        report(0.,f"自由照明 · {len(pool)} 个可用方向 · 起始正权 {len(points)} 个"+note)
    else:
        points,dark=_initial_source(c,expand)
        if states and len(c["source_jones"]) != len(points):
            raise ValueError(f"source_jones 必须按正权光源顺序提供 {len(points)} 项")
        if em:
            illum.covered(c, points, fixed=True)
    initial=points.tolist()
    fixed_xy = points[:, :2].copy() if states else None
    if em:
        count = len(pool) if pool is not None else len(points)
        cost = f"{solver} {truncation} · 单次最多 {(2*order+1)**2} 个二维级次"
        if rcwa_method != "full":
            from litho.imaging.rcwa_tiles import tile_geometry
            side, overlap, tiles = tile_geometry(c, n)
            cost += f" · {tiles}×{tiles} 块，边长 {side} px（含每侧重叠 {overlap} px）"
            if rcwa_method == "hybrid":
                cost += f" · 严格块比例 {settings['rcwa_fraction']:.1%}"
        cost += (f" · {count} 个方向 × {len(focuses)} 个焦面 · {rounds} 轮"
                 f" · 后端 {backend} · 逐掩模逐源求解可能耗时较长，可取消")
        if top_k and (c.get("opc_on") or c.get("sraf_on")):
            cost += f" · OPC/SRAF 先关闭 RCWA 预筛，每阶段最多按原配置复核 {top_k} 个"
        elif count > 16 or order >= 4:
            cost += " · 建议少量固定源 locked、单轮、opt_verify_top_k=3"
        report(0., cost)
        if not progress and (count > 16 or order >= 4 or excluded or top_k):
            warnings.warn(cost + f" · 已排除 {excluded} 个未覆盖方向", stacklevel=2)

    # 密集求解期间即使尚未返回第一幅图，也通过已有取消轮询报告进度。
    def poll():
        nonlocal last_report
        fraction, message, since = last_report
        now = time.monotonic()
        if now - since >= 2:
            last_report = (fraction, message, now)
            progress(fraction, message + " · 计算中，可取消")
        return cancel is not None and cancel()

    stop = poll if progress and (illum.vector_clear(c) or c.get("trace_on")) else cancel
    kwargs = {"cancel": stop} if "cancel" in inspect.signature(optics.Optics).parameters else {}
    cfg = dict(c, stochastic_on=False)

    def make(a, p, settings=cfg):
        check()
        if states and (not np.array_equal(p[:, :2], fixed_xy) or np.any(p[:, 2] <= 0)):
            raise ValueError("光源方向或正权顺序发生变化，无法沿用 source_jones")
        engine = optics.Optics(dict(settings, source="custom", source_points=p.tolist()), a, **kwargs)
        if illum.vector_clear(settings) and not hasattr(engine, "clear_by_source"):
            raise ValueError("当前 Optics 缺少逐源清场 clear_by_source，无法复核 Jones/TMM/RCWA")
        return engine

    warned = False

    def diagnose(engine):
        # 同一掩模与照明的多个焦面共享电磁响应。未入选的候选也可能影响排序。
        nonlocal warned
        message, unconverged = illum.rcwa_report(engine)
        if unconverged and not warned:
            warned = True
            note = f"优化中存在未收敛的 RCWA 求解，候选排序可能受影响 · {message}"
            if progress:
                report(last_report[0], note)
            else:
                warnings.warn(note, stacklevel=3)
        return message

    def evaluate(a, p, b):
        engine = make(np.maximum(a, b), p)
        guard = ndi.maximum_filter(b, 3, mode="wrap") if b.any() else None
        worst = full = loss = peak = 0.
        conditions = []
        nominal = None
        diagnostic = ""
        # 与平均损失使用相同工况，标称无误差时仍可发现窗口边缘的漏印。
        residual = np.zeros_like(a)
        for index, z in enumerate(focuses):
            check()
            image = engine.image(z)
            if not np.isfinite(image).all():
                raise ValueError("曝光强度出现非有限值")
            if index == 0:
                if em:
                    diagnostic = diagnose(engine)
                if top_k:
                    nominal = image
            for d in doses:
                check()
                result = resist.develop(cfg, image, d, stochastic=False)
                binary = np.asarray(result["binary"], dtype=bool)
                soft = np.asarray(result["resist"], dtype=float)
                if not np.isfinite(soft).all():
                    raise ValueError("显影结果出现非有限值")
                if guard is not None:
                    peak = max(peak, float(result["latent"][guard].max()/result.get("threshold", cfg.get("threshold", 12))))
                    if binary[guard].any() or peak > .9:
                        return None
                errors = _errors(goal, binary, roi, area)
                worst = max(worst, errors["error_nm2"])
                full = max(full, errors["full_error_nm2"])
                diff = goal[roi] - soft[roi]
                loss += float(np.mean(diff**2))
                residual[roi] += diff
                conditions.append(dict(focus=z, dose=d, **errors))
        metrics = dict(**conditions[0], loss=loss/len(conditions), worst_nm2=worst,
                       full_worst_nm2=full, sraf_peak=peak, conditions=conditions)
        if diagnostic:
            metrics["rcwa_report"] = diagnostic
        residual[roi] /= len(conditions)
        return metrics, residual, nominal

    stages = [name for key, name in (("smo_on", "光源"), ("opc_on", "边缘"), ("sraf_on", "辅助图形"))
              if c.get(key, False)]
    def summary(metrics):
        text = (f"标称错印 {metrics['error_nm2']:.6g} nm²，最坏 {metrics['worst_nm2']:.6g} nm²，"
                f"损失 {metrics['loss']:.6g}")
        if metrics.get("rcwa_report"):
            text += " · " + metrics["rcwa_report"]
        return text

    report(.01, f"计算原始曝光误差 · {len(focuses)*len(doses)} 个工况")
    current, residual, nominal = evaluate(main, points, bars)
    history = [dict(round=0, stage="原始", excluded_directions=excluded, **current)]
    report(.04, "原始 · " + summary(current))
    total = rounds*len(stages)
    early=None
    unchanged = 0
    for step in range(total):
        i, j = divmod(step, len(stages))
        if j == 0:
            changed = False
        name = stages[j]
        label = f"第 {i+1}/{rounds} 轮 · {name}优化"
        inverse = name == "边缘" and opc != "classic"
        if inverse:
            from . import ilt
            original = main >= .5
            label += " · " + ("ILT" if opc == "ilt" else "曲线OPC")
        report(.05+.94*step/total, label)

        def info(t):
            report(.05+.94*step/total, label+" · "+t)

        def proposals():
            if name == "光源":
                combined = np.maximum(main, bars)
                if pool is not None:
                    yield from illum.proposals(cfg, pool, points, combined, goal, roi, make,
                                               focuses, doses, check, info, diagnose if em else None)
                    return
                for p in _source_trial(points, combined, residual, make, focus, check, cfg):
                    yield "调权", p
                if expand and residual.any() and np.ptp(combined):
                    for p in _expand_trials(points, dark):
                        yield "扩展光源", p
            elif name == "边缘":
                if inverse:
                    working = dict(cfg, source="custom", source_points=points.tolist())
                    yield from ilt.proposals(working, main, goal, roi, bars, px, scale,
                                             check, info, stop,
                                             shoulder=min(width, bar) if constrained else 1)
                    return
                if constrained:
                    if rule=="regular":
                        yield from segment_opc.proposals(main,goal,residual,roi,px,scale,width,gap,bar,bars)
                    yield from mask_rules.structured(main,goal,residual,roi,px,scale,rule,width,gap,bar,bars)
                    return
                for a in _edge_trials(main, residual, px, scale, backend):
                    yield "移边", a
                yield from _end_trials(main, goal, residual, px, scale, backend)
            else:
                if constrained:
                    yield from assist_rules.proposals(main,goal,bars,residual,roi,px,scale,i,width,gap,bar)
                for b in _assist_trials(main, goal, bars, residual, px, scale, i,
                                        bar if constrained else 1, backend):
                    if constrained:b=mask_rules.straight_bars(b,bars,roi,bar,gap,main,width)
                    yield "辅助条", b

        best = None
        tested = rejected = unsafe = dominated = screened = uncovered = 0

        unchanged_mask = duplicates = blocked = detached = worse_area = 0
        screening = top_k > 0 and name != "光源"

        def candidates():
            nonlocal rejected, uncovered, unchanged_mask, duplicates, blocked, detached
            seen = set()
            for kind, trial in proposals():
                check()
                a, p, b = main, points, bars
                if name == "光源":
                    if em and expand and len(trial) > len(points):
                        extra = trial[len(points):]
                        if np.any(precision.solver_orders(c, extra) > order):
                            uncovered += 1
                            continue
                    yield kind, a, trial, b
                    continue
                if name == "边缘":
                    a = trial
                    if roi[1] != slice(None):
                        a = main.copy()
                        a[roi] = trial[roi]
                    if np.array_equal(a, main):
                        unchanged_mask += 1
                        continue
                    if bars.any() and ndi.maximum_filter(bars, 5, mode="wrap")[a > 0].any():
                        blocked += 1
                        continue
                else:
                    b = bars.copy()
                    b[roi] = trial[roi]
                    if np.array_equal(b, bars):
                        continue
                if constrained or em or inverse:
                    signature = np.packbits(a > 0 if name == "边缘" else b).tobytes()
                    if signature in seen:
                        duplicates += 1
                        continue
                    seen.add(signature)
                    if constrained and not mask_rules.valid(a,b,width,gap,bar):
                        rejected += 1
                        continue
                    if inverse and not ilt.anchored(original, a >= .5):
                        detached += 1
                        continue
                    if screening:
                        # 直接复用去重用的二值层，避免同时保留多张全分辨率浮点图。
                        yield kind, signature
                        continue
                yield kind, a, p, b

        def unpack(kind, bits):
            layer = np.unpackbits(np.frombuffer(bits, np.uint8), count=n*n).reshape(n, n)
            if name == "边缘":
                return kind, layer.astype(float), points, bars
            return kind, main, points, layer.astype(bool)

        def ranked(layers):
            # 用薄掩模估计改动引起的强度差，叠加到已复核的当前标称像上。
            # 保留原方向、偏振与瞳。预筛结果绝不用于验收。
            nonlocal screened
            cheap = dict(cfg, em_on=False)
            offset = nominal - make(np.maximum(main, bars), points, cheap).image(focus)
            for kind, bits in layers:
                _, a, p, b = unpack(kind, bits)
                screened += 1
                fraction = (step + .45*screened/(screened+5))/total
                report(.05+.94*fraction, f"{label} · 非 RCWA 预筛 {screened}（{kind}）")
                image = make(np.maximum(a, b), p, cheap).image(focus)
                image += offset
                np.maximum(image, 0., out=image)
                check()
                dev = resist.develop(cheap, image, dose, stochastic=False)
                loss = float(np.mean((goal[roi] - dev["resist"][roi])**2))
                if not np.isfinite(loss):
                    raise ValueError("预筛损失出现非有限值")
                yield loss, screened, kind, bits

        def shortlist():
            layers = list(candidates())
            if len(layers) > top_k:
                layers = [(kind, bits) for _, _, kind, bits in heapq.nsmallest(top_k, ranked(layers))]
            for kind, bits in layers:
                yield unpack(kind, bits)

        for kind, a, p, b in (shortlist() if screening else candidates()):
            tested += 1
            # 候选总数未知，进度渐近阶段终点，无需提前生成所有掩模。
            substep = .45+.5*tested/top_k if screened else .95*tested/(tested+5)
            fraction = (step + substep)/total
            detail = f" · {solver} 复核 {len(p)} 个方向" if em else ""
            report(.05+.94*fraction, f"{label} · 候选 {tested}（{kind}）"+detail)
            candidate = evaluate(a, p, b)
            if candidate is None:
                unsafe+=1
                continue
            score, err, preview_base = candidate
            keys = ("error_nm2", "worst_nm2", "full_error_nm2", "full_worst_nm2")
            if score["loss"] < current["loss"]-1e-12 and all(score[k] <= current[k] for k in keys):
                if best is None or score["loss"] < best[0]["loss"]:
                    best = score, err, preview_base, a, p, b, kind
            else:
                dominated+=1
                if inverse and any(score[k] > current[k] for k in keys):
                    worse_area += 1
        method = ""
        if best is not None:
            current, residual, nominal, main, points, bars, method = best
            changed = True
        added=int(np.count_nonzero((main>=.5)&~goal))
        removed=int(np.count_nonzero((main<.5)&goal))
        history.append(dict(round=i+1, stage=name, accepted=bool(best), method=method,
                            tested=tested, screened=screened, rejected_coverage=uncovered,
                            rejected_geometry=rejected, rejected_print=unsafe,
                            no_gain=dominated, active_directions=len(points), added_nm2=added*area,
                            removed_nm2=removed*area, sraf_nm2=int(bars.sum())*area, **current))
        decision = f"采纳{method}" if best else "保留原方案"
        if inverse:
            counts = {"二值化未改变主图": unchanged_mask, "重复": duplicates,
                      "主图断连、合并或新增孤岛孔洞": detached, "辅助条净空不足": blocked, "掩模规则不符": rejected,
                      "未进入预筛前列": max(0, screened-tested), "辅助区显影或剂量超限": unsafe,
                      "标称或最坏错印增加": worse_area, "损失未下降": dominated-worse_area,
                      "其他候选损失更低或相同": tested-unsafe-dominated-int(bool(best))}
            reasons = {key: value for key, value in counts.items() if value}
            if not reasons and not best:
                reasons["无可移动边缘、有效梯度或可行投影"] = 1
            history[-1].update(opc_method=opc, rejection_reasons=reasons)
            if reasons:
                decision += " · 未采纳原因 " + "，".join(f"{k} {v}" for k, v in reasons.items())
        if uncovered:
            decision += f" · {solver} {truncation} 排除 {uncovered} 个未覆盖的扩展方案"
        if screened:
            decision += f" · 预筛 {screened} 个，按原配置复核 {tested} 个"
        report(.05+.94*(step+.98)/total,
               f"{label} · 测试 {tested} 个，规则复核排除 {rejected} 个，辅助区超限 {unsafe} 个，无净改善 {dominated} 个，{decision} · {summary(current)}")
        if j == len(stages)-1:
            unchanged = 0 if changed else unchanged+1
            # 辅助条位置按奇偶轮交替，两个偏移都试过才能判定停滞。
            if unchanged >= (2 if "辅助图形" in stages else 1):
                if i+1 < rounds:
                    early=f"连续 {unchanged} 轮无改善，提前结束"
                break
    if stages:
        report(.992,f"主图增加 {np.count_nonzero((main>=.5)&~goal)*area:g} nm²，移除 {np.count_nonzero((main<.5)&goal)*area:g} nm²，辅助条 {bars.sum()*area:g} nm² · 正权方向 {len(points)} 个")
    if early:report(.997,early)
    report(1., "优化完成 · 搜索中有 RCWA 未收敛，请核对阶数和容差" if warned else "优化完成")
    return dict(mask=np.maximum(main, bars), source_points=points.tolist(), history=history,
                initial_source_points=initial, source_basis=None if pool is None else pool.tolist(),
                sraf=bars, before=history[0], after=history[-1])
