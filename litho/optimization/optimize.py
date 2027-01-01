"""栅格联合优化。所有长度为晶圆侧 nm，面积为 nm²。

目标固定为输入振幅 >= 0.5。仅 HV 预设有明确的左右分组，其他图形
整幅评分。自由照明在全瞳方格或参考环带上重分配能量。旧接口兼容扩展和仅调权。
自定义源全暗时按给定方向等权起步，空列表用默认圆盘。
OPC 试移边、锤头和角点补偿，SRAF 试加独立平行条和轮廓段。启发式搜索不保证全局最优或满足掩模制造规则。默认只检查
标称工况，opt_df (nm)、opt_de (相对剂量半幅，0~1 不含1) 可扩展
到九点。sraf_peak 为辅助区及一像素邻域有效剂量与阈值之比的峰值，上限 0.9。
辅助区安全性仅针对这些离散工况的确定性显影。
"""
import inspect
import math

import numpy as np
from scipy import ndimage as ndi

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


def _smooth(a, sigma):
    # 周期边界与曝光、胶扩散一致。大半径使用频域高斯滤波。
    if sigma <= 8:
        return ndi.gaussian_filter(a, sigma, mode="wrap")
    from scipy import fft
    spectrum = fft.rfft2(a)
    ndi.fourier_gaussian(spectrum, sigma, n=a.shape[1], output=spectrum)
    return fft.irfft2(spectrum, s=a.shape)


def _edge_trials(main, residual, px, scale):
    # 正残差表示漏印，在邻域内扩张。每轮最多移动约一个光学尺度的 1/10。
    radius = max(1, round(.1*scale/px))
    signal = _smooth(residual, max(.6, .12*scale/px))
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


def _end_trials(main, goal, residual, px, scale):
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
    signal = _smooth(residual, max(.6, .08*scale/px))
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


def _assist_trials(main, goal, bars, residual, px, scale, iteration, minimum=1):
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
    signal = _smooth(residual, max(.6, .15*scale/px))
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


def _source_trial(points, main, residual, make, focus, check):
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
    stack = make(main, points).components(focus)
    scores = np.einsum("ijk,jk->i", stack, residual)
    del stack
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
    """返回独立副本。复算时使用 source='custom' 和返回的 source_points。"""
    def check():
        if cancel and cancel():
            raise InterruptedError("优化已取消")

    def report(f, msg):
        check()
        if progress:
            progress(f, msg)
        check()

    report(0., "检查版图和曝光参数")
    grid = _number(c, "n", 256)
    if grid < 2 or not grid.is_integer():
        raise ValueError("n 须为不小于 2 的整数")
    n = int(grid)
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
    expand = bool(rounds and c.get("smo_on") and c.get("smo_expand", True))
    # API callers without a search mode retain V1.4 semantics.
    mode=c.get("smo_mode","legacy")
    if mode not in ("grid","annulus","legacy","locked"):raise ValueError("未知 SMO 模式")
    pool=None
    if rounds and c.get("smo_on") and mode in ("grid","annulus"):
        pool=illum.basis(mode)
        points=illum.start(c,pool)
        report(0.,f"自由照明 · {len(pool)} 个可用方向 · 起始正权 {len(points)} 个")
    else:
        expand=expand and mode=="legacy"
        points,dark=_initial_source(c,expand)
    initial=points.tolist()
    kwargs = {"cancel": cancel} if "cancel" in inspect.signature(optics.Optics).parameters else {}
    cfg = dict(c, stochastic_on=False)

    def make(a, p):
        check()
        return optics.Optics(dict(cfg, source="custom", source_points=p.tolist()), a, **kwargs)

    def evaluate(a, p, b):
        engine = make(np.maximum(a, b), p)
        guard = ndi.maximum_filter(b, 3, mode="wrap") if b.any() else None
        worst = full = loss = peak = 0.
        conditions = []
        # 与平均损失使用相同工况，标称无误差时仍可发现窗口边缘的漏印。
        residual = np.zeros_like(a)
        for z in focuses:
            check()
            image = engine.image(z)
            if not np.isfinite(image).all():
                raise ValueError("曝光强度出现非有限值")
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
        residual[roi] /= len(conditions)
        return metrics, residual

    stages = [name for key, name in (("smo_on", "光源"), ("opc_on", "边缘"), ("sraf_on", "辅助图形"))
              if c.get(key, False)]
    def summary(metrics):
        return (f"标称错印 {metrics['error_nm2']:.6g} nm²，最坏 {metrics['worst_nm2']:.6g} nm²，"
                f"损失 {metrics['loss']:.6g}")

    report(.01, f"计算原始曝光误差 · {len(focuses)*len(doses)} 个工况")
    current, residual = evaluate(main, points, bars)
    history = [dict(round=0, stage="原始", **current)]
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
        report(.05+.94*step/total, label)

        def proposals():
            if name == "光源":
                combined = np.maximum(main, bars)
                if pool is not None:
                    def info(t):report(.05+.94*step/total,label+" · "+t)
                    yield from illum.proposals(cfg,pool,points,combined,goal,roi,make,focuses,doses,check,info)
                    return
                for p in _source_trial(points, combined, residual, make, focus, check):
                    yield "调权", p
                if expand and residual.any() and np.ptp(combined):
                    for p in _expand_trials(points, dark):
                        yield "扩展光源", p
            elif name == "边缘":
                if constrained:
                    if rule=="regular":
                        yield from segment_opc.proposals(main,goal,residual,roi,px,scale,width,gap,bar,bars)
                    yield from mask_rules.structured(main,goal,residual,roi,px,scale,rule,width,gap,bar,bars)
                    return
                for a in _edge_trials(main, residual, px, scale):
                    yield "移边", a
                yield from _end_trials(main, goal, residual, px, scale)
            else:
                if constrained:
                    yield from assist_rules.proposals(main,goal,bars,residual,roi,px,scale,i,width,gap,bar)
                for b in _assist_trials(main, goal, bars, residual, px, scale, i, bar if constrained else 1):
                    if constrained:b=mask_rules.straight_bars(b,bars,roi,bar,gap,main,width)
                    yield "辅助条", b

        best = None
        tested = rejected = unsafe = dominated = 0
        seen=set()
        for kind, trial in proposals():
            check()
            a, p, b = main, points, bars
            if name == "光源":
                p = trial
            elif name == "边缘":
                a = trial
                if roi[1] != slice(None):
                    a = main.copy()
                    a[roi] = trial[roi]
                if np.array_equal(a, main):
                    continue
                if bars.any() and ndi.maximum_filter(bars, 5, mode="wrap")[a > 0].any():
                    continue
            else:
                b = bars.copy()
                b[roi] = trial[roi]
                if np.array_equal(b, bars):
                    continue
            if constrained and name!="光源":
                signature=np.packbits(trial>0).tobytes()
                if signature in seen:continue
                seen.add(signature)
                if not mask_rules.valid(a,b,width,gap,bar):
                    rejected+=1
                    continue
            tested += 1
            # 候选总数未知，进度渐近阶段终点，无需提前生成所有掩模。
            fraction = (step + .95*tested/(tested+5))/total
            report(.05+.94*fraction, f"{label} · 候选 {tested}（{kind}）")
            candidate = evaluate(a, p, b)
            if candidate is None:
                unsafe+=1
                continue
            score, err = candidate
            keys = ("error_nm2", "worst_nm2", "full_error_nm2", "full_worst_nm2")
            if score["loss"] < current["loss"]-1e-12 and all(score[k] <= current[k] for k in keys):
                if best is None or score["loss"] < best[0]["loss"]:
                    best = score, err, a, p, b, kind
            else:
                dominated+=1
        method = ""
        if best is not None:
            current, residual, main, points, bars, method = best
            changed = True
        added=int(np.count_nonzero((main>=.5)&~goal))
        removed=int(np.count_nonzero((main<.5)&goal))
        history.append(dict(round=i+1, stage=name, accepted=bool(best), method=method,
                            tested=tested, rejected_geometry=rejected, rejected_print=unsafe,
                            no_gain=dominated, active_directions=len(points), added_nm2=added*area,
                            removed_nm2=removed*area, sraf_nm2=int(bars.sum())*area, **current))
        decision = f"采纳{method}" if best else "保留原方案"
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
    report(1., "优化完成")
    return dict(mask=np.maximum(main, bars), source_points=points.tolist(), history=history,
                initial_source_points=initial, source_basis=None if pool is None else pool.tolist(),
                sraf=bars, before=history[0], after=history[-1])
