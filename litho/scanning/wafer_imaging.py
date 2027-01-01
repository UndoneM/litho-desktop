"""扫描曝光 晶圆曝光。按空间位置配对狭缝波前和规划残差，积分强度后显影。"""
import logging
from collections import OrderedDict
from functools import lru_cache
from operator import index as integer

import numpy as np

from litho.imaging import compute_backend
import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.imaging.zernike as zernike
from litho.scanning.etc_optics import _wave, z4_focus_scale
from litho.scanning.image_etc import SRAF_LIMIT, coating_pose, measurement_inputs, rcwa_report, sraf_peak
from litho.scanning.objective_matrix import SCALES


_log = logging.getLogger(__name__)


def _check(cancel):
    if cancel and cancel():
        raise InterruptedError("晶圆曝光已取消")


def _corrected_engine(c, mask, cancel, *, batch=True, first_pupil=None):
    """固定瞳复用整条光路。动态瞳逐样本定标，仍在小网格积分后统一展开。"""
    cfg = dict(c, scan_on=False, slit_map_on=False, aberration_on=False,
               _trace_applied=True)

    def build(pupil):
        if pupil is None:
            return optics.Optics(cfg, mask, cancel=cancel)
        x_mm, slit, pose = pupil
        actual = dict(cfg, _field_x_mm=x_mm, _slit_pos=slit,
                      mirror_pose=np.frombuffer(pose, dtype=float).tolist())
        return optics.Optics(actual, mask, cancel=cancel)

    # 第一条实际光路也用于公共的网格展开和 RCWA 诊断。其它镜姿不能沿用
    # 它的清场功率和矢量瞳。逐源掩模谱仍由电磁响应缓存按掩模参数共享。
    model = build(first_pupil)
    batch = batch and first_pupil is None
    m = model.m
    count = len(model.beams)
    # 常规尺寸合并各源的通光级次，一批 FFT。大瞳或密集源退回逐源传播，
    # 避免分配 源数 × 偏振 × 网格 或 64 × 全部级次 的大数组。
    batch = batch and count*len(model.freq)**2 <= 160000
    if batch:
        paths = [model._path(0)]
        channels = paths[0][7].shape[0]
        batch = count*m*m*channels <= (1 << 19)
    if batch:
        for k in range(1, count):
            _check(cancel)
            paths.append(model._path(k))
        beam = np.repeat(np.arange(count), [len(p[0]) for p in paths])
        row, col, ix, iy, rho, theta, slope, vec, amp = (
            np.concatenate(parts, axis=-1) for parts in zip(*paths))
        del paths
        basis = np.empty((63, len(rho)))
        for k, unit in enumerate(np.eye(64)[1:]):
            _check(cancel)
            basis[k] = model.k*zernike.wave(rho, theta, unit)
        scale = 2*np.pi/model.size
        source_weights = model.beams[:, 2]

    overhead = 1408 if first_pupil is not None else 1024

    @lru_cache(maxsize=min(2048, (24 << 20)//(8*m*m+overhead)))
    def power(coeff_bytes, dx, dy, focus, pupil=None):
        _check(cancel)
        coeff = np.frombuffer(coeff_bytes, dtype=float)
        if not batch:
            current = model if pupil == first_pupil else build(pupil)
            # 直接调用 _power，不使用仅按焦面索引的 image 缓存。
            params = ((0., *coeff), dx, dy, 0.)
            if params not in current.fields:
                current._remaining += sum(a.nbytes+320 for a in current._phases.values())
                current._phases.clear()
                current.fields = {params: 1.}
            total = np.zeros((m, m))
            correction = np.zeros_like(total) if count > 16 else None
            for k, weight in enumerate(current.beams[:, 2]):
                total = optics._accumulate(total, weight*current._power(k, focus), correction)
            return total
        phase = np.einsum("i,ij->j", coeff, basis) + slope*focus
        if dx or dy:
            phase += scale*(ix*dx+iy*dy)
        grid = np.zeros((channels, count, m, m), complex)
        grid[:, beam, row, col] = vec*(amp*np.exp(1j*phase))
        field = compute_backend.fft2(grid, model._backend)
        return np.einsum("b,cbij->ij", source_weights, field.real**2+field.imag**2)

    return power, model


def _command_sampler(plan, shape, nt):
    """只保留当前场轨迹，按绝对时刻插值；反扫不改变缝内样本顺序。"""
    commands = plan.get("commands")
    if commands is None:
        return None
    if len(commands) != shape[0]:
        raise ValueError("动态物镜指令场数无效")
    if all(q is None for q in commands):
        return None
    times = np.asarray(plan["time"])
    sensitivity = np.asarray(plan["etc"].sensitivity)
    if (times.shape != shape+(nt,)
            or sensitivity.shape != (shape[-1], nt, 64, 46)):
        raise ValueError("动态物镜指令、曝光时刻或灵敏度维度无效")

    @lru_cache(maxsize=1)
    def trajectory(field):
        path = np.asarray(plan["trajectory"][field])
        if path.ndim != 2 or not path.shape[1]:
            raise ValueError("动态物镜轨迹须含时间列")
        t = path[:, 0]
        q = np.asarray(commands[field], float)
        if (not len(t) or q.shape != (len(t), 46) or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0) or not np.isfinite(q).all()):
            raise ValueError("动态物镜轨迹时间或指令无效")
        return t, q, np.arange(len(t))

    def sample(index, column, live):
        field, point = divmod(index, shape[1]*shape[2])
        if commands[field] is None:
            return None, None
        t, q, nodes = trajectory(field)
        time = times[field, point//shape[2], column, live]
        if not np.isfinite(time).all():
            raise ValueError("动态物镜曝光时刻无效")
        u = np.interp(time, t, nodes)
        lo = u.astype(int)
        values = q[lo]+(u-lo)[:, None]*(q[np.minimum(lo+1, len(t)-1)]-q[lo])
        response = sensitivity[column] if len(live) == nt else sensitivity[column, live]
        # 同一次时间插值同时用于波前和刚体姿态。DM 只参与波前。
        return np.einsum("sjk,sk->sj", response, values), values[:, :30]

    return sample


def _column_weights(plan, nx, nt):
    """新版计划按 X 列积分，旧版的一维权重由所有列共享。"""
    if "weights_by_x" in plan:
        w = np.asarray(plan["weights_by_x"], float)
        if w.shape != (nx, nt):
            raise ValueError("曝光权重须对应 X 列数 × 狭缝样本数")
    else:
        w = np.asarray(plan["weights"], float)
        if w.shape != (nt,):
            raise ValueError("曝光权重须与狭缝样本数一致")
        w = np.broadcast_to(w, (nx, nt))
    if not np.isfinite(w).all() or np.any(w < 0) or not np.all(w.any(axis=1)):
        raise ValueError("曝光权重须为非负有限数，每个 X 列至少有一个正权重")
    w = w / w.max(axis=1, keepdims=True)
    return w / w.sum(axis=1, keepdims=True)


class _Slit:
    """一个 X 列的有效样本及其不随场、行变化的积分参数。"""
    def __init__(self, w, offset, tilt, shifts):
        self.live = np.flatnonzero(w)
        self.weights = w[self.live]
        # 保留暗点位置。不同位置即使权重相同，也可能有不同的漂移。
        self.weight_key = w.tobytes()
        self.anchor = int(np.argmax(self.weights))
        self.base = offset[self.live]
        self.tilt_delta = tilt[self.live] - tilt[self.live[self.anchor]]
        self.shifts = shifts[self.live]
        self.motion = self._spread(self.shifts)

    def _spread(self, xy):
        w = self.weights
        return float(np.sqrt(w @ np.sum((xy-w@xy)**2, axis=1)))

    def optical_spread(self, coeff, na):
        # 近轴 Z4 仅作诊断。实际传播由 Optics 使用完整波前。
        focus_shift = z4_focus_scale(na)*coeff[:, 3]
        xy = self.shifts + (2/na)*coeff[:, 1:3]
        return float(self.weights @ focus_shift), focus_shift, self._spread(xy)


def _expose(c, plan, index, progress, cancel, mask):
    _check(cancel)
    if progress:
        progress(0., "准备狭缝曝光")
    if "_signature" in plan:
        import litho.scanning.scan as scan
        if plan["_signature"] != scan._signature(c,scan.options(c)):
            raise ValueError("输入与原曝光点阵不匹配，请根据当前方案重新计算规划与曝光点阵")
    if plan.get("grid") == "plan":
        raise ValueError("请传入 13×19 曝光点阵，不能直接使用 17×65 规划点阵")
    inside = np.asarray(plan["valid"], bool)
    pos = np.asarray(plan["pos"], float)
    nce = np.asarray(plan["nce"], float)
    if (inside.ndim != 3 or not inside.size or pos.ndim != 1 or not pos.size
            or nce.shape != inside.shape+pos.shape
            or not np.isfinite(pos).all() or np.any(abs(pos) > 1)):
        raise ValueError("扫描点阵或狭缝位置无效")
    nx = inside.shape[-1]
    weights_by_x = _column_weights(plan, nx, len(pos))
    flat = inside.ravel()
    local_mode = index is not None
    if local_mode:
        index = integer(index)
        if not 0 <= index < flat.size or not flat[index]:
            raise ValueError("请在晶圆有效区域内选择曝光点")
        points = [index]
        step = 0.
    else:
        points = np.flatnonzero(flat)
        step = float(c.get("scan12c", {}).get("focus_step", .1))
        if not np.isfinite(step) or step < 0:
            raise ValueError("离焦缓存步长须为非负有限数")
    if not len(points):
        raise ValueError("晶圆内没有有效曝光点")
    na = float(c.get("na", .33))
    if not 0 < na <= 1:
        raise ValueError("数值孔径须大于 0 且不超过 1")
    setting = float(c.get("focus", 0))
    tilt = pos*float(c.get("scan_tilt", 0))
    offset = setting + tilt
    if not np.isfinite(offset).all():
        raise ValueError("设定离焦与扫描倾斜须为有限数")
    shifts = pos[:, None]*np.array([c.get("drift_x", 0), c.get("drift_y", 0)])
    if not np.isfinite(shifts).all():
        raise ValueError("横向漂移须为有限数")
    # 按原点阵的列号选取，片外占位不参与积分或工作量估计。
    counts = np.bincount(np.asarray(points) % nx, minlength=nx)
    slits = {x: _Slit(weights_by_x[x], offset, tilt, shifts) for x in np.flatnonzero(counts)}
    jobs = sum(int(counts[x])*len(slit.live) for x, slit in slits.items())
    etc = plan.get("etc")
    static_pose = coating_pose(c, getattr(etc, "static", None))
    # 曝光点阵为场内 X，不能使用晶圆绝对坐标或规划点阵的列间距。
    axis = np.linspace(-12., 12., nx) if nx > 1 else np.zeros(1)
    if nx == 1 and static_pose is not None:
        axis[0] = c.get("_field_x_mm", 0.)
    dynamic = None
    if etc is None:
        if nx != 13 and c.get("aberration_on", True) and c.get("arc_delta") is not None:
            raise ValueError("弧场增量须对应曝光域 13 列")
        # 只追迹本次曝光使用的列和亮点。
        waves = {x: _wave(c, [axis[x]], pos[slit.live], cancel=cancel)[0]
                 for x, slit in slits.items()}
    else:
        wave = np.asarray(etc.wave, float)
        if nx != 13 or wave.shape != (13, len(pos), 64):
            raise ValueError("物镜波前须对应曝光域 13 列 × 狭缝样本数 × 64")
        waves = {x: wave[x, slit.live] for x, slit in slits.items()}
        if not all(np.isfinite(v).all() for v in waves.values()):
            raise ValueError("物镜波前须为有限数")
        dynamic = _command_sampler(plan, inside.shape, len(pos))
    if not dynamic:
        diagnostics = {x: (waves[x][:, 1:].tobytes(), *slit.optical_spread(waves[x], na))
                       for x, slit in slits.items()}
    mask = np.asarray(layout.raster(c) if mask is None else mask)
    if mask.ndim != 2 or not mask.size or mask.shape[0] != mask.shape[1]:
        raise ValueError("曝光掩模须为非空方阵")
    mask = mask.astype(complex if np.iscomplexobj(mask) else float, copy=False)
    c, measurement_mask, target, guard = measurement_inputs(c, mask)
    large_map = mask.shape[0] >= 2048 and not local_mode
    if large_map and progress:
        progress(0., f"大网格扫描曝光 · {len(points)} 个有效点，共 {jobs} 个狭缝样本，重复工况可复用。")
    if not local_mode and c.get("pattern") == "custom" and len(points)>1:
        c = dict(c, _target_distances=(measurement_mask, resist._target_distances(measurement_mask)))
        _check(cancel)
    # 延迟到第一条正权样本，避免在中心场或未叠加指令的姿态上额外定标。
    intensity = None
    note = ("逐点精算" if not step else f"规划残差按 {step:g} nm 就近量化，误差为最大离焦偏差，非线宽误差")
    note += "。离焦含设定焦移和扫描倾斜，轴向虚化为加权标准差，单样本不可估计。"
    note += "外加漂移单列。等效横向波动含 Z2/Z3，等效离焦与轴向虚化按 f + 4√3 Z4/NA² 统计。"
    if static_pose is not None:
        note += "动态镀膜按场内 X、缝位置和五镜实际姿态逐样本重新计算投影瞳和清场功率。"
    if c.get("stochastic_on", False):
        note += "各点共用随机种子。"
    keys = ("cd", "ler", "lwr", "epe")
    if not local_mode:
        out = {k: np.full(flat.size, np.nan) for k in (*keys, "focus", "blur", "error",
                                                        "motion", "effective_focus","effective_motion","effective_blur")}
        out.update(valid=np.zeros(flat.size, bool), reason=np.full(flat.size, "片外", object))
        # 与目标汇总共用扁平索引，片外和失印保留 NaN，方向之间不共享数组。
        directional = out["directional"] = {
            d: {k: out[k].copy() for k in (*keys, "valid", "reason")} for d in ("H", "V")
        }
        if guard is not None:
            out["sraf_peak"] = np.full(flat.size, np.nan)
    if etc is not None:
        note += ("动态" if dynamic else "静态") + "物镜指令参与传播。关闭输入波像差仍保留主动校正。"
    cache = {} if etc is None else OrderedDict()
    # 动态键含整个缝内波前，仅保留近期测量，局部精算不建立全片状态表。
    max_samples = max(len(slit.live) for slit in slits.values())
    sample_bytes = 512 + (30*8 if static_pose is not None else 0)
    limit = min(2048, (8 << 20)//(1024+sample_bytes*max_samples)) if etc is not None else None
    unique = 0
    rows = nce.reshape(-1, len(pos))
    for done, i in enumerate(points, 1):
        _check(cancel)
        column = i % nx
        slit = slits[column]
        weights, anchor = slit.weights, slit.anchor
        residual = rows[i, slit.live]
        if not np.isfinite(residual).all():
            raise ValueError(f"采样点 {i} 的规划残差含非有限值")
        focus = residual + slit.base
        # 公共焦移不影响虚化，先取差再统计，避免大焦移掩盖小变化。
        delta = residual-residual[anchor]+slit.tilt_delta
        shift = weights @ delta
        mean = float(focus[anchor]+shift)
        blur = float(np.sqrt(weights @ ((delta-shift)**2))) if len(weights) > 1 else np.nan
        if step:
            # 步长小于浮点分辨率时保留原值，避免除法溢出或反向增大误差。
            with np.errstate(over="ignore", under="ignore"):
                bins = residual/step
                approx = np.rint(bins)*step
                unresolved = (abs(bins) >= 2**52) | ~np.isfinite(approx)
                approx[unresolved] = residual[unresolved]
            approx[approx == 0] = 0.  # 合并浮点正负零
            error = float(np.max(abs(approx-residual)))
            sampled = slit.base + approx
        else:
            sampled, error = focus, 0.
        coeff = waves[column]
        rigid = None
        if not dynamic:
            optical_key, correction, z4_trace, lateral = diagnostics[column]
        else:
            delta_wave, rigid = dynamic(i, column, slit.live)
            if delta_wave is not None:
                coeff = coeff+delta_wave
                if not np.isfinite(coeff).all():
                    raise ValueError("动态物镜波前须为有限数")
            correction, z4_trace, lateral = slit.optical_spread(coeff, na)
            # 与 Optics 一样忽略活塞。
            optical_key = coeff[:, 1:].tobytes()
        key = slit.weight_key, optical_key, sampled.tobytes()
        if static_pose is not None:
            # 权重键已含暗点位置，故唯一确定实际缝坐标。刚体镜姿可能在
            # 波前灵敏度的零空间中变化，不能只按波前或量化离焦复用。
            poses = (np.broadcast_to(static_pose, (len(weights), 30)) if rigid is None
                     else static_pose + rigid*SCALES[:30])
            key += (column, None if rigid is None else poses.tobytes())
        delta_eff = delta+(z4_trace-z4_trace[anchor])
        axial = float(np.sqrt(weights@((delta_eff-weights@delta_eff)**2))) if len(weights)>1 else np.nan
        if key not in cache:
            unique += 1
            pupils = [None]*len(weights)
            if static_pose is not None:
                pupils = [(float(axis[column]), float(pos[k]), pose.tobytes())
                          for k, pose in zip(slit.live, poses)]
            if intensity is None:
                intensity, model = _corrected_engine(
                    c, mask, cancel, batch=etc is not None and not local_mode, first_pupil=pupils[0])
                if dynamic or static_pose is not None:
                    beams = len(model.beams)
                    mode = "动态物镜" if dynamic else "静态物镜"
                    message = (f"{mode} {len(points)} 点，共 {jobs} 样本 × {beams} 光源方向，"
                               f"最多 {jobs*beams} 次方向传播")
                    if static_pose is not None:
                        message += "，动态镀膜逐样本追迹"
                    if static_pose is not None and not local_mode:
                        message += "，全片计算可能耗时较长"
                        _log.warning(message)
                    else:
                        _log.info(message)
                    if progress:
                        progress(0., message)
            image = np.zeros((model.m, model.m), float)
            for j, (z, weight) in enumerate(zip(sampled, weights)):
                _check(cancel)
                image += weight*intensity(coeff[j, 1:].tobytes(), *slit.shifts[j],
                                          float(z), pupils[j])
                if large_map and progress:
                    fraction = (done-1+(j+1)/(len(weights)+1))/len(points)
                    progress(fraction, f"晶圆曝光 {done}/{len(points)} · 狭缝样本 {j+1}/{len(weights)}")
                if local_mode and progress:
                    progress((j+1)/(len(weights)+1), f"积分狭缝样本 {j+1}/{len(weights)}")
            image = model._expand(image)
            _check(cancel)
            developed = resist.develop(c, image, c.get("dose", 40))
            metrics = resist.measure(c, measurement_mask, developed)
            values = {}
            if guard is not None:
                peak = values["sraf_peak"] = sraf_peak(developed, guard)
                if peak > SRAF_LIMIT:
                    # 保留实测 CD 等供诊断，任何方向均不能以主图可测绕过辅助区限制。
                    warning = f"SRAF 辅助区峰比 {peak} 超过 {SRAF_LIMIT:g}"
                    for item in metrics.values():
                        reason = item.get("reason")
                        item.update(valid=False, reason=warning + ("，" + reason if reason else ""))
            m = metrics[target]
            values.update((k, float(m[k])) for k in keys)
            values.update(valid=bool(m["valid"]), reason=m.get("reason", ""))
            if local_mode:
                _check(cancel)
                summary = f"局部曝光完成，点 {i}，有效样本 {len(weights)}，离焦 {mean:.6g} nm"
                if guard is not None and peak <= SRAF_LIMIT:
                    summary += f" · SRAF 辅助区峰比 {peak:.6g}"
                if values["reason"]:
                    summary += " · " + values["reason"]
                report = rcwa_report(model)
                if report:
                    summary += " · " + report
                _log.info("%s，测量%s", summary, "有效" if values["valid"] else "无效")
                if progress:
                    progress(1., summary)
                return dict(values, image=image, developed=developed, metrics=metrics,
                            focus=mean, blur=blur, error=0., focuses=rows[i]+offset,
                            motion=slit.motion, effective_focus=mean+correction,
                            effective_motion=lateral, effective_blur=axial,
                            weights=weights_by_x[column], note=note, rcwa_report=report)
            # 复用同一次显影、计量及 SRAF 判定，不能用可测方向替代目标判据。
            cache[key] = values, {d: metrics.get(d) for d in directional}
            if limit and len(cache) > limit:
                cache.popitem(last=False)
        elif limit:
            cache.move_to_end(key)
        values, measured = cache[key]
        for k, v in values.items():
            out[k][i] = v
        for d, arrays in directional.items():
            item = measured[d]
            if item is None:
                arrays["reason"][i] = "未返回该方向计量"
                continue
            for k in keys:
                arrays[k][i] = item[k]
            arrays["valid"][i] = item["valid"]
            arrays["reason"][i] = item.get("reason", "")
        out["effective_motion"][i] = lateral
        out["effective_blur"][i] = axial
        out["motion"][i] = slit.motion
        out["effective_focus"][i] = mean+correction
        out["focus"][i], out["blur"][i], out["error"][i] = mean, blur, error
        if progress and done % max(1, len(points)//500) == 0 and done < len(points):
            progress(done/len(points), f"晶圆曝光 {done}/{len(points)}，独立显影 {unique}")
    _check(cancel)
    out["stats"] = dict(points=len(points), unique=unique, images=intensity.cache_info().misses,
                        max_error=float(np.nanmax(out["error"])), step=step)
    out["note"] = note
    out["rcwa_report"] = rcwa_report(model)
    stats = out["stats"]
    summary = (f"晶圆曝光完成，片内 {len(points)} 点，测量有效 {out['valid'].sum()} 点，"
               f"独立显影 {unique} 次，光学计算 {stats['images']} 次，"
               f"最大离焦偏差 {stats['max_error']:.6g} nm")
    for d, arrays in directional.items():
        valid = arrays["valid"]
        count = int(valid.sum())
        message = f"{d} 向有效 {count}/{len(points)} 点"
        if not count:
            reasons, counts = np.unique(arrays["reason"][flat], return_counts=True)
            main = reasons[counts.argmax()] or "未提供原因"
            message += f"，无有效方向指标（CD、LER、LWR、EPE），主要原因是{main}"
        else:
            missing = [k.upper() for k in keys if not np.isfinite(arrays[k][valid]).any()]
            if missing:
                message += f"，无可用的 {'、'.join(missing)}"
        out["note"] += message + "。"
        summary += " · " + message
    if not out["valid"].any():
        message = "所选目标无有效计量，请检查分方向原因及曝光工况。"
        out["note"] += message
        summary += " · " + message
    if guard is not None:
        peaks = out["sraf_peak"]
        unsafe = stats["sraf_unsafe"] = int(np.count_nonzero(peaks > SRAF_LIMIT))
        message = (f"SRAF 辅助区峰比最高 {np.nanmax(peaks):.6g}，"
                   f"{unsafe}/{len(points)} 点超过 {SRAF_LIMIT:g}，超限点计为无效。")
        out["note"] += message
        summary += " · " + message
    if out["rcwa_report"]:
        summary += " · " + out["rcwa_report"]
    _log.info("%s，缓存步长 %.6g nm", summary, step)
    if progress:
        progress(1., summary)
    return out


def run(c, plan, progress=None, cancel=None, mask=None):
    """全片地图，含片外占位，C 顺序展平。"""
    return _expose(c, plan, None, progress, cancel, mask)


def local(c, plan, index, progress=None, cancel=None, mask=None):
    """按全片扁平索引精算一个点，不量化离焦。"""
    return _expose(c, plan, index, progress, cancel, mask)

