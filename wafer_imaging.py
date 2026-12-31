"""扫描曝光 晶圆曝光。按空间位置配对狭缝波前和规划残差，积分强度后显影。"""
import logging
from functools import lru_cache
from operator import index as integer

import numpy as np

import layout
import optics
import resist
import zernike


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

    base = zernike.fields(dict(c, scan_on=False, field_coeff=[]))[0][2]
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
        cfg = dict(c, scan_on=bool(dx or dy), scan_count=2, profile="custom", weights=[0, 1],
                   coeff=list(coeff), field_coeff=[], scan_tilt=0,
                   drift_x=2*dx, drift_y=2*dy)
        return optics.Optics(cfg, mask, cancel=cancel)

    @lru_cache(maxsize=max(1, (96 << 20)//mask.nbytes))
    def intensity(state, focus):
        return model(state).image(focus)

    return intensity


def _expose(c, plan, index, progress, cancel, mask):
    _check(cancel)
    if progress:
        progress(0., "准备狭缝曝光")
    inside = np.asarray(plan["valid"], bool)
    pos = np.asarray(plan["pos"], float)
    w = np.asarray(plan["weights"], float)
    nce = np.asarray(plan["nce"], float)
    if (inside.ndim != 3 or not inside.size or pos.ndim != 1 or not pos.size
            or w.shape != pos.shape or nce.shape != inside.shape+pos.shape
            or not np.isfinite(pos).all() or np.any(abs(pos) > 1)
            or not np.isfinite(w).all() or w.min() < 0 or w.max() <= 0):
        raise ValueError("扫描点阵、狭缝位置或曝光权重无效")
    w = w/w.max()
    w /= w.sum()
    live = w > 0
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
    states, profiles = _profiles(c, pos[live], inside.shape[-1])
    # 网页 扫描曝光 的近轴 Z4 仅作诊断。实际传播由 Optics 使用完整波前。
    na = float(c.get("na", .33))
    if not 0 < na <= 1:
        raise ValueError("数值孔径须大于 0 且不超过 1")
    weights = w[live]
    diagnostics = {}
    for profile in profiles:
        coeff, dx, dy = zip(*(states[j] for j in profile))
        shifts = np.column_stack((dx, dy))
        motion = np.sqrt(weights @ np.sum((shifts-weights @ shifts)**2, axis=1))
        z4 = weights @ np.asarray(coeff)[:, 3]
        diagnostics[profile] = float(motion), float(4*np.sqrt(3)*z4/na**2)
    setting = float(c.get("focus", 0))
    tilt = pos*float(c.get("scan_tilt", 0))
    offset = setting + tilt
    if not np.isfinite(offset).all():
        raise ValueError("设定离焦与扫描倾斜须为有限数")
    mask = np.asarray(layout.raster(c) if mask is None else mask)
    if mask.ndim != 2 or not mask.size or mask.shape[0] != mask.shape[1]:
        raise ValueError("曝光掩模须为非空方阵")
    mask = mask.astype(complex if np.iscomplexobj(mask) else float, copy=False)
    # 传播保留相位，显影测量仅用振幅确定目标区域。
    measurement_mask = np.abs(mask) if np.iscomplexobj(mask) else mask
    if c.get("mask_reference"):
        measurement_mask,_=layout.reference(c,measurement_mask)
        c=dict(c,pattern=c["mask_reference"]["pattern"])
    intensity = _engine(c, mask, states, cancel)
    target = c.get("target", "both")
    if target == "both":
        target = "all"
    if target not in ("H", "V", "all"):
        raise ValueError("测量方向须为 H、V 或 both")
    note = ("逐点精算" if not step else f"规划残差按 {step:g} nm 就近量化，误差为最大离焦偏差，非线宽误差")
    note += "。离焦含设定焦移和扫描倾斜，轴向虚化为加权标准差，单样本不可估计。"
    note += "运动虚化为横向漂移的二维均方根偏差，等效离焦含近轴 Z4 修正。"
    if c.get("stochastic_on", False):
        note += "各点共用随机种子。"
    keys = ("cd", "ler", "lwr", "epe")
    if not local_mode:
        out = {k: np.full(flat.size, np.nan) for k in (*keys, "focus", "blur", "error",
                                                        "motion", "effective_focus")}
        out.update(valid=np.zeros(flat.size, bool), reason=np.full(flat.size, "片外", object))
    cache = {}
    rows = nce.reshape(-1, len(w))
    base = offset[live]
    anchor = int(np.argmax(weights))
    tilt_delta = tilt[live]-tilt[live][anchor]
    for done, i in enumerate(points, 1):
        _check(cancel)
        residual = rows[i, live]
        if not np.isfinite(residual).all():
            raise ValueError(f"采样点 {i} 的规划残差含非有限值")
        focus = residual + base
        # 公共焦移不影响虚化，先取差再统计，避免大焦移掩盖小变化。
        delta = residual-residual[anchor]+tilt_delta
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
            sampled = base + approx
        else:
            sampled, error = focus, 0.
        profile = profiles[i % len(profiles)]
        motion, correction = diagnostics[profile]
        key = profile, sampled.tobytes()
        if key not in cache:
            image = np.zeros(mask.shape, float)
            for j, (state, z, weight) in enumerate(zip(profile, sampled, weights)):
                _check(cancel)
                image += weight*intensity(state, float(z))
                if local_mode and progress:
                    progress((j+1)/(len(weights)+1), f"积分狭缝样本 {j+1}/{len(weights)}")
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
                            motion=motion, effective_focus=mean-correction,
                            weights=w, note=note)
            cache[key] = values
        for k, v in cache[key].items():
            out[k][i] = v
        out["motion"][i] = motion
        out["effective_focus"][i] = mean-correction
        out["focus"][i], out["blur"][i], out["error"][i] = mean, blur, error
        if progress and done % max(1, len(points)//500) == 0 and done < len(points):
            progress(done/len(points), f"晶圆曝光 {done}/{len(points)}，独立显影 {len(cache)}")
    _check(cancel)
    out["stats"] = dict(points=len(points), unique=len(cache), images=intensity.cache_info().misses,
                        max_error=float(np.nanmax(out["error"])), step=step)
    out["note"] = note
    stats = out["stats"]
    summary = (f"晶圆曝光完成，片内 {len(points)} 点，测量有效 {out['valid'].sum()} 点，"
               f"独立显影 {len(cache)} 次，光学计算 {stats['images']} 次，"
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

