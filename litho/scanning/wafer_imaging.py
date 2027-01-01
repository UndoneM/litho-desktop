"""扫描曝光 晶圆曝光。按空间位置配对狭缝波前和规划残差，积分强度后显影。"""
import logging
from collections import OrderedDict
from functools import lru_cache
from operator import index as integer

import numpy as np
from scipy import fft

import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.imaging.zernike as zernike


_log = logging.getLogger(__name__)


def _check(cancel):
    if cancel and cancel():
        raise InterruptedError("晶圆曝光已取消")


def _profiles(c, pos, columns):
    """公共波前、纵向场差和可选的 13 列弧场增量，均按小区中心插值。"""
    def sample(rows):
        t = np.clip((pos+1)*len(rows)/2-.5, 0, len(rows)-1)
        lo = t.astype(int)
        part = (t-lo).reshape((-1,) + (1,)*(rows.ndim-1))
        return rows[lo]*(1-part) + rows[np.minimum(lo+1, len(rows)-1)]*part

    base = zernike.fields(dict(c, scan_on=False, slit_map_on=False, field_coeff=[]))[0][2]
    wave = np.tile(base, (len(pos), 1))
    if c.get("aberration_on", True):
        rows = np.asarray(c.get("field_coeff", []), float)
        if rows.size:
            if rows.ndim != 2 or rows.shape[1] != 64 or not np.isfinite(rows).all():
                raise ValueError("多场波像差每行须为 64 个有限数")
            wave += sample(rows)
    grid = wave[:, None, :]
    if c.get("aberration_on", True) and c.get("arc_delta") is not None:
        delta = np.asarray(c["arc_delta"], float)
        if (columns != 13 or delta.shape != (c.get("scan_count", 5), 13, 64)
                or not delta.size or not np.isfinite(delta).all()):
            raise ValueError("弧场增量须为 曝光成像 扫描点数 × 13 × 64 的有限数组")
        grid = grid + sample(delta)

    # 同一光学状态共用编号。无横向场差时，所有列共用同一条狭缝。
    states, profiles = {}, []
    for column in grid.transpose(1, 0, 2):
        ids = []
        for h, coeff in zip(pos, column):
            key = (tuple(coeff), h*c.get("drift_x", 0), h*c.get("drift_y", 0))
            ids.append(states.setdefault(key, len(states)))
        profiles.append(tuple(ids))
    return list(states), profiles


def _engine(c, mask, states, cancel):
    """缓存限于一次运行，避免跨配置污染。只留一个含 FFT 工作区的成像器。"""
    @lru_cache(maxsize=1)
    def model(state):
        coeff, dx, dy = states[state]
        # 曝光成像 双点中仅启用 +0.5 处，精确施加该点横向漂移。
        # 波前已插值，倾斜已并入绝对离焦，不再做第二次扫描平均。
        cfg = dict(c, scan_on=bool(dx or dy), slit_map_on=False, scan_count=2,
                   profile="custom", weights=[0, 1],
                   coeff=list(coeff), field_coeff=[], scan_tilt=0,
                   drift_x=2*dx, drift_y=2*dy)
        return optics.Optics(cfg, mask, cancel=cancel)

    @lru_cache(maxsize=max(1, (96 << 20)//mask.nbytes))
    def intensity(state, focus):
        return model(state).image(focus)

    return intensity


def _corrected_engine(c, mask, cancel):
    """共用光路，在无混叠小网格缓存单样本强度，积分后只展开一次。"""
    model = optics.Optics(dict(c, scan_on=False, slit_map_on=False, aberration_on=False),
                          mask, cancel=cancel)
    m = model.m
    count = len(model.beams)
    channels = model._path(0)[7].shape[0]
    # 常规尺寸合并各源的通光级次，一批 FFT。大瞳或密集源退回逐源传播，
    # 避免分配 源数 × 偏振 × 网格 或 64 × 全部级次 的大数组。
    batch = count*m*m*channels <= (1 << 19) and count*len(model.freq)**2 <= 160000
    if batch:
        paths = []
        for k in range(count):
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

    @lru_cache(maxsize=min(2048, (24 << 20)//(8*m*m+1024)))
    def power(coeff_bytes, dx, dy, focus):
        _check(cancel)
        coeff = np.frombuffer(coeff_bytes, dtype=float)
        if not batch:
            # _power 的相位缓存按场序号索引，同一波前内可跨焦面复用。
            params = ((0., *coeff), dx, dy, 0.)
            if params not in model.fields:
                model._remaining += sum(a.nbytes+320 for a in model._phases.values())
                model._phases.clear()
                model.fields = {params: 1.}
            total = np.zeros((m, m))
            correction = np.zeros_like(total) if count > 16 else None
            for k, weight in enumerate(model.beams[:, 2]):
                total = optics._accumulate(total, weight*model._power(k, focus), correction)
            return total
        phase = np.einsum("i,ij->j", coeff, basis) + slope*focus
        if dx or dy:
            phase += scale*(ix*dx+iy*dy)
        grid = np.zeros((channels, count, m, m), complex)
        grid[:, beam, row, col] = vec*(amp*np.exp(1j*phase))
        field = fft.fft2(grid, overwrite_x=True)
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
            return None
        t, q, nodes = trajectory(field)
        time = times[field, point//shape[2], column, live]
        if not np.isfinite(time).all():
            raise ValueError("动态物镜曝光时刻无效")
        u = np.interp(time, t, nodes)
        lo = u.astype(int)
        values = q[lo]+(u-lo)[:, None]*(q[np.minimum(lo+1, len(t)-1)]-q[lo])
        response = sensitivity[column] if len(live) == nt else sensitivity[column, live]
        return np.einsum("sjk,sk->sj", response, values)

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
        focus_shift = (4*np.sqrt(3)/na**2)*coeff[:, 3]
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
    dynamic = None
    if etc is None:
        states, profiles = _profiles(c, pos, nx)
        diagnostics = {}
        for x, slit in slits.items():
            full = profiles[x % len(profiles)]
            profile = tuple(full[j] for j in slit.live)
            coeff = np.asarray([states[j][0] for j in profile])
            diagnostics[x] = profile, *slit.optical_spread(coeff, na)
    else:
        wave = np.asarray(etc.wave, float)
        if nx != 13 or wave.shape != (13, len(pos), 64):
            raise ValueError("物镜波前须对应曝光域 13 列 × 狭缝样本数 × 64")
        waves = {x: wave[x, slit.live] for x, slit in slits.items()}
        if not all(np.isfinite(v).all() for v in waves.values()):
            raise ValueError("物镜波前须为有限数")
        dynamic = _command_sampler(plan, inside.shape, len(pos))
    mask = np.asarray(layout.raster(c) if mask is None else mask)
    if mask.ndim != 2 or not mask.size or mask.shape[0] != mask.shape[1]:
        raise ValueError("曝光掩模须为非空方阵")
    mask = mask.astype(complex if np.iscomplexobj(mask) else float, copy=False)
    # 传播保留相位，显影测量仅用振幅确定目标区域。
    measurement_mask = np.abs(mask) if np.iscomplexobj(mask) else mask
    if c.get("mask_reference"):
        measurement_mask,_=layout.reference(c,measurement_mask)
        c=dict(c,pattern=c["mask_reference"]["pattern"])
    large_map = mask.shape[0] >= 2048 and not local_mode
    if large_map and progress:
        progress(0., f"大网格扫描曝光 · {len(points)} 个有效点，共 {jobs} 个狭缝样本，重复工况可复用。")
    if not local_mode and c.get("pattern") == "custom" and len(points)>1:
        c = dict(c, _target_distances=(measurement_mask, resist._target_distances(measurement_mask)))
        _check(cancel)
    if etc is None:
        intensity = _engine(c, mask, states, cancel)
    else:
        intensity, model = _corrected_engine(c, mask, cancel)
        if dynamic:
            message = (f"动态物镜 {len(points)} 点，共 {jobs} 样本 × "
                       f"{len(model.beams)} 光源方向，最多 {jobs*len(model.beams)} 次方向传播")
            _log.info(message)
            if progress:
                progress(0., message)
    target = c.get("target", "both")
    if target == "both":
        target = "all"
    if target not in ("H", "V", "all"):
        raise ValueError("测量方向须为 H、V 或 both")
    note = ("逐点精算" if not step else f"规划残差按 {step:g} nm 就近量化，误差为最大离焦偏差，非线宽误差")
    note += "。离焦含设定焦移和扫描倾斜，轴向虚化为加权标准差，单样本不可估计。"
    note += "外加漂移单列。等效横向波动含 Z2/Z3，等效离焦及轴向虚化含 Z4。"
    if c.get("stochastic_on", False):
        note += "各点共用随机种子。"
    keys = ("cd", "ler", "lwr", "epe")
    if not local_mode:
        out = {k: np.full(flat.size, np.nan) for k in (*keys, "focus", "blur", "error",
                                                        "motion", "effective_focus","effective_motion","effective_blur")}
        out.update(valid=np.zeros(flat.size, bool), reason=np.full(flat.size, "片外", object))
    if etc is not None:
        note += ("动态" if dynamic else "静态") + "物镜指令参与传播。关闭输入波像差仍保留主动校正。"
    cache = {} if etc is None else OrderedDict()
    # 动态键含整个缝内波前，仅保留近期测量，局部精算不建立全片状态表。
    max_samples = max(len(slit.live) for slit in slits.values())
    limit = min(2048, (8 << 20)//(1024+512*max_samples)) if etc is not None else None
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
        if etc is None:
            profile, correction, z4_trace, lateral = diagnostics[column]
            optical_key = profile
        else:
            coeff = waves[column]
            delta_wave = dynamic(i, column, slit.live) if dynamic else None
            if delta_wave is not None:
                coeff = coeff+delta_wave
                if not np.isfinite(coeff).all():
                    raise ValueError("动态物镜波前须为有限数")
            correction, z4_trace, lateral = slit.optical_spread(coeff, na)
            # 与 Optics 一样忽略活塞。
            optical_key = coeff[:, 1:].tobytes()
        key = slit.weight_key, optical_key, sampled.tobytes()
        delta_eff = delta-(z4_trace-z4_trace[anchor])
        axial = float(np.sqrt(weights@((delta_eff-weights@delta_eff)**2))) if len(weights)>1 else np.nan
        if key not in cache:
            unique += 1
            image = np.zeros(mask.shape if etc is None else (model.m, model.m), float)
            for j, (z, weight) in enumerate(zip(sampled, weights)):
                _check(cancel)
                if etc is None:
                    image += weight*intensity(profile[j], float(z))
                else:
                    image += weight*intensity(coeff[j, 1:].tobytes(), *slit.shifts[j], float(z))
                if large_map and progress:
                    fraction = (done-1+(j+1)/(len(weights)+1))/len(points)
                    progress(fraction, f"晶圆曝光 {done}/{len(points)} · 狭缝样本 {j+1}/{len(weights)}")
                if local_mode and progress:
                    progress((j+1)/(len(weights)+1), f"积分狭缝样本 {j+1}/{len(weights)}")
            if etc is not None:
                image = model._expand(image)
            _check(cancel)
            developed = resist.develop(c, image, c.get("dose", 40))
            metrics = resist.measure(c, measurement_mask, developed)
            m = metrics[target]
            values = {k: float(m[k]) for k in keys}
            values.update(valid=bool(m["valid"]), reason=m.get("reason", ""))
            if local_mode:
                _check(cancel)
                summary = f"局部曝光完成，点 {i}，有效样本 {len(weights)}，离焦 {mean:.6g} nm"
                _log.info("%s，测量%s", summary, values["reason"] or "完成")
                if progress:
                    progress(1., summary)
                return dict(values, image=image, developed=developed, metrics=metrics,
                            focus=mean, blur=blur, error=0., focuses=rows[i]+offset,
                            motion=slit.motion, effective_focus=mean-correction,
                            effective_motion=lateral, effective_blur=axial,
                            weights=weights_by_x[column], note=note)
            cache[key] = values
            if limit and len(cache) > limit:
                cache.popitem(last=False)
        elif limit:
            cache.move_to_end(key)
        for k, v in cache[key].items():
            out[k][i] = v
        out["effective_motion"][i] = lateral
        out["effective_blur"][i] = axial
        out["motion"][i] = slit.motion
        out["effective_focus"][i] = mean-correction
        out["focus"][i], out["blur"][i], out["error"][i] = mean, blur, error
        if progress and done % max(1, len(points)//500) == 0 and done < len(points):
            progress(done/len(points), f"晶圆曝光 {done}/{len(points)}，独立显影 {unique}")
    _check(cancel)
    out["stats"] = dict(points=len(points), unique=unique, images=intensity.cache_info().misses,
                        max_error=float(np.nanmax(out["error"])), step=step)
    out["note"] = note
    stats = out["stats"]
    summary = (f"晶圆曝光完成，片内 {len(points)} 点，测量有效 {out['valid'].sum()} 点，"
               f"独立显影 {unique} 次，光学计算 {stats['images']} 次，"
               f"最大离焦偏差 {stats['max_error']:.6g} nm")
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

