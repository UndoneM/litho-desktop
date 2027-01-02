"""成像 ETC 的局部焦面查表和逐场取舍。长度为晶圆侧 nm。

用中心列静态波前建立狭缝积分的 CD/EPE 曲线，再按每个晶圆点自己的
过缝权重计算等效离焦 MA 和 MSD。动态高阶像差留给晶圆曝光复核。
"""
import numpy as np

from litho.imaging import jones, layout, optics, process, resist
from litho.scanning.objective_matrix import SCALES


SRAF_LIMIT = .9


def coating_pose(c, static):
    """动态镀膜的静态工作点。基准为物理量，ETC 指令以标称行程为单位。"""
    if not (c.get("dynamic_coating") and c.get("tmm_on") and jones._measured_map(c) is None):
        return None
    from litho.imaging.mirror_trace import _vector

    pose = _vector(c.get("mirror_pose", np.zeros(30)))
    if static is not None:
        pose = _vector(pose + _vector(static)*SCALES[:30])
    return pose


def measurement_inputs(c, mask):
    """传播用实际掩模，计量用原图，安全检查只覆盖仍存在的辅助条及其周期邻域。"""
    target = np.abs(mask) if np.iscomplexobj(mask) else mask
    guard = None
    if c.get("mask_reference"):
        target, bars = layout.reference(c, target)
        c = dict(c, pattern=c["mask_reference"]["pattern"])
        if bars.any():
            from scipy.ndimage import maximum_filter
            guard = maximum_filter(bars, size=3, mode="wrap")

    direction = c.get("target", "both")
    if c.get("image_etc_on") and direction != "all":
        # ETC 查表和曝光复核均按原图方向测量。旧版独立晶圆曝光允许显式查询缺失方向。
        directions = process._directions(c)
        direction = directions[0] if len(directions) == 1 else "all"
    elif direction == "both":
        direction = "all"
    if direction not in ("H", "V", "all"):
        raise ValueError("测量方向须为 H、V 或 both")
    return c, target, direction, guard


def sraf_peak(developed, guard):
    """复用已显影的确定性潜像。开启光子抽样时 reference 仍包含无噪声的扩散剂量。"""
    field = developed.get("reference", developed["latent"])
    ratio = float(field.max(where=guard, initial=0.)) / developed["threshold"]
    if not np.isfinite(ratio):
        raise ValueError("SRAF 辅助区峰值超出数值范围")
    return ratio


def rcwa_report(model):
    """所有源完成传播后只汇总一次，不让结果持有光路、线程回调或逐阶数组。"""
    reports = getattr(model.electromagnetic, "reports", None)
    if not reports:
        return ""
    from litho.imaging.em_response import format_reports
    return format_reports(reports)


def _number(c, name, default):
    value = c.get(name, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or value < 0):
        raise ValueError(f"{name} 须为非负有限数")
    return float(value)


def _curve(c, wave, offset, weights, report, cancel):
    span = _number(c, "image_etc_span", 60.)
    steps = _number(c, "image_etc_steps", 9)
    if not span or not steps.is_integer() or not 3 <= steps <= 41:
        raise ValueError("image_etc_span 须为正，image_etc_steps 须为 3 至 41 的整数")
    wc = _number(c, "image_cd_weight", 1.)
    we = _number(c, "image_epe_weight", 1.)
    wf = _number(c, "image_focus_weight", .05)
    ws = _number(c, "image_msd_weight", 0.)
    if not (wc or we or wf or ws):
        raise ValueError("成像 ETC 至少需要一个正权重")
    target = _number(c, "cd", 20.)
    if not target:
        raise ValueError("目标 CD 须为正")

    report(0., "成像 ETC · 准备中心列版图与狭缝积分")
    mask = layout.raster(c)
    # 波前已按等距缝内子样本合成，包含追迹、弧场与静态指令。Optics 自动
    # 施加横向漂移和扫描倾斜。横轴为等效离焦，减去倾斜与正 Z4 焦移的加权均值，
    # 得到传给 Optics 的物理离焦。完整波前在非近轴传播中只施加一次。
    cfg = dict(c, _trace_applied=True, aberration_on=True, coeff=[0.]*64,
               field_coeff=wave.tolist(), arc_delta=None, scan_on=True,
               scan_count=len(weights), profile="custom", weights=weights.tolist(),
               slit_map_on=False)
    model = optics.Optics(cfg, mask, cancel=cancel)
    cfg, measurement, direction, guard = measurement_inputs(cfg, mask)
    if cfg.get("pattern") == "custom":
        cfg["_target_cache"] = {}
        if direction == "all":
            cfg["_target_distances"] = measurement, resist._target_distances(measurement)
        # 自绘图元可能宽度不同。以原稿 0.5 等值线按同一计量方向、截面数求均宽。
        design = resist.measure(cfg, measurement, dict(latent=measurement, threshold=.5))[direction]
        if design["valid"]:
            target = design["cd"]

    axis = np.linspace(-span, span, int(steps))
    cd, epe = np.full_like(axis, np.nan), np.full_like(axis, np.nan)
    peaks = np.empty_like(axis) if guard is not None else None
    reason = ""
    for i, focus in enumerate(axis):
        report(i/steps, f"成像 ETC · 焦面 {i+1}/{len(axis)}")
        image = model.image(float(focus-offset))
        developed = resist.develop(cfg, image, c.get("dose", 40.))
        if guard is not None:
            peaks[i] = sraf_peak(developed, guard)
        item = resist.measure(cfg, measurement, developed)[direction]
        if item["valid"]:
            cd[i], epe[i] = item["cd"], item["epe"]
        elif abs(focus) <= span/(steps-1)+1e-10:
            reason = item.get("reason", "")
        del image, developed

    valid = np.isfinite(cd) & np.isfinite(epe)
    if peaks is not None:
        valid &= peaks <= SRAF_LIMIT
    # CD、EPE 以 1 nm 为单位，焦移以查表半宽为单位。失印点须劣于所有有效点。
    image_loss = wc*(cd-target)**2 + we*epe**2
    loss = image_loss + wf*(axis/span)**2
    note = ("CD/EPE 取中心列静态狭缝积分查表。MA、MSD 分别按每个晶圆点过缝时的实际光强加权，"
            "动态高阶像差需曝光复核。")
    best = np.nan
    if valid.any():
        loss[~valid] = 2*loss[valid].max()+1
        image_loss[~valid] = loss[~valid]
        # 对称焦面舍入误差不应翻转轨迹；同损失优先小焦移、接近设定焦移。
        tied = np.flatnonzero(np.isclose(loss, loss.min(), rtol=1e-12, atol=1e-14) & valid)
        best = float(min(axis[tied], key=lambda z: (abs(z), abs(z-c.get("focus", 0.)))))
        if abs(best) == span:
            note += "最优采样位于查表边界。"
    else:
        note = ("无同时满足计量和 SRAF 安全限制的焦面，保留几何方案。"
                if peaks is not None else "查表焦面均无有效 CD/EPE，保留几何方案。")
        if reason:
            note += f"中心附近计量失败（{reason}）。"
    table = dict(focus_nm=axis, cd_nm=cd, epe_nm=epe, valid=valid, loss=loss, image_loss=image_loss,
                 quality_weights=dict(cd=wc,epe=we,ma=wf,msd=ws),
                 direction=direction, target_cd_nm=target, target_focus_nm=best,
                 rcwa_report=rcwa_report(model))
    if peaks is not None:
        table["sraf_peak"] = peaks
        unsafe = table["sraf_unsafe"] = int(np.count_nonzero(peaks > SRAF_LIMIT))
        note += (f"SRAF 辅助区及一像素邻域的确定性峰比最高 {peaks.max():.6g}，"
                 f"已排除 {unsafe}/{len(axis)} 个超过 {SRAF_LIMIT:g} 的焦面。")
    table["note"] = note
    return table


class Objective:
    """各点先独立算过缝矩，再按片内空间点等权汇总。"""

    def __init__(self, c, wave, offset, weights, report, cancel, *, static=None):
        # wave 已含静态指令的几何响应。仅将实际镜姿传给中心列的镀膜瞳，
        # 各正权缝内位置由 Optics 积分。此时尚未求解各场动态指令。
        pose = coating_pose(c, static)
        if pose is not None:
            c = dict(c, mirror_pose=pose.tolist(), _field_x_mm=0.)
            c.pop("_slit_pos", None)
        self.table = _curve(c, wave, offset, weights, report, cancel)
        if pose is not None:
            self.table["note"] += "中心列镀膜按静态镜姿查表，逐场动态镜姿留待晶圆曝光复核。"
        self.target = self.table["target_focus_nm"] if self.table["valid"].any() else None
        self.totals = np.zeros((2, 8))
        self.count = self.changed = self.rejected = self.unresolved = 0
        self.protected = self.moment_fields = 0
        self.ma_weight = self.table["quality_weights"]["ma"]
        self.msd_weight = self.table["quality_weights"]["msd"]
        # 保留原几何候选与目标焦面候选。再按 MA/MSD 相对权重拟合形状。
        # CD/EPE 对 MA 的局部约束仍用原目标焦面表达。无 MA 权重时锚定公共焦移。
        self.ratio = float(np.clip(self.msd_weight/max(self.ma_weight,1.e-12),.001,1000.))

    def _score(self, solution, weights):
        from .scan import _stats
        focus = solution.effective
        mean, sd = _stats(focus,weights)
        # 单个受光样本没有可辨的缝内波动，不对这些点奖励或惩罚 MSD。
        variance = np.where(np.isfinite(sd),sd*sd,0.)
        axis, loss = self.table["focus_nm"], self.table["loss"]
        # 窗外不外推 CD/EPE；随超界距离加罚，防止把边界最佳值无限延拓。
        outside = np.maximum(0., abs(mean)/axis[-1]-1.)
        lateral = np.interp(mean,axis,self.table["image_loss"]) + outside*(1.+loss.max())
        ma = self.ma_weight*(mean/axis[-1])**2
        msd = self.msd_weight*variance/axis[-1]**2
        return np.array([(lateral+ma+msd).sum(), np.sum(solution.geom**2*weights),
                         np.sum(focus**2*weights), mean@mean, variance.sum(),
                         lateral.sum(), ma.sum(), msd.sum()])

    def _covered(self, solution, weights):
        """两个插值端点均可测；不能用已知失印点换取更小的全场平均损失。"""
        mean = np.sum(solution.effective*weights,axis=1)
        axis, valid = self.table["focus_nm"], self.table["valid"]
        eps = min(1.e-8, (axis[1]-axis[0])*1.e-6)
        lo=np.searchsorted(axis,mean+eps,side="right")-1
        hi=np.searchsorted(axis,mean-eps,side="left")
        return ((lo>=0)&(hi<len(axis))&valid[np.maximum(lo,0)]&valid[np.minimum(hi,len(axis)-1)])

    def _safe(self, candidate, weights):
        peaks = self.table.get("sraf_peak")
        if peaks is None:
            return True
        # 即使目标焦面安全，行程限幅也可能令个别点落入超限区。窗外无法确认，拒绝外推。
        mean = np.sum(candidate.effective*weights, axis=1)
        axis = self.table["focus_nm"]
        # 直接插值峰比会低估弯曲的峰值曲线。只接受安全采样点或两端都安全的区间。
        # 留出拟合舍入余量，避免恰好落在采样点的解误用相邻焦面。
        eps = min(1e-8, (axis[1]-axis[0])*1e-6)
        lo = np.searchsorted(axis, mean+eps, side="right") - 1
        hi = np.searchsorted(axis, mean-eps, side="left")
        return (np.all(lo >= 0) and np.all(hi < len(axis))
                and np.all(peaks[lo] <= SRAF_LIMIT) and np.all(peaks[hi] <= SRAF_LIMIT))

    def select(self, baseline, candidate, weights, extra=()):
        original = self._score(baseline, weights)
        self.count += len(baseline.geom)
        support=np.count_nonzero(weights,axis=-1)
        self.unresolved += int(np.count_nonzero(np.broadcast_to(support,(len(baseline.geom),))<=1))
        self.totals[0] += original
        chosen, score = baseline, original
        rejected = protected = False
        for proposal in (candidate,*extra):
            if proposal is None:
                continue
            trial = self._score(proposal, weights)
            if not trial[0] < score[0] - 1e-12*max(1.,score[0]):
                continue
            if not self._safe(proposal, weights):
                rejected=True
                continue
            if np.any(self._covered(baseline,weights)&~self._covered(proposal,weights)):
                protected=True
                continue
            chosen,score=proposal,trial
        self.rejected+=int(rejected)
        self.protected+=int(protected)
        self.changed+=int(chosen is not baseline)
        self.moment_fields+=int(chosen is not baseline and chosen is not candidate)
        self.totals[1]+=score
        return chosen

    def result(self):
        def summary(row):
            loss,geom,focus,ma,_,image_cost,ma_cost,msd_cost = row/self.count if self.count else (np.nan,)*8
            resolved=self.count-self.unresolved
            return dict(loss=float(loss), nce_rms_nm=float(np.sqrt(geom)),
                        focus_rms_nm=float(np.sqrt(focus)),ma_rms_nm=float(np.sqrt(ma)),
                        msd_rms_nm=float(np.sqrt(row[4]/resolved)) if resolved else np.nan,
                        image_cost=float(image_cost), ma_cost=float(ma_cost), msd_cost=float(msd_cost))
        result = dict(self.table, baseline=summary(self.totals[0]), optimized=summary(self.totals[1]),
                      changed_fields=self.changed, points=self.count, unresolved_points=self.unresolved,
                      moment_fields=self.moment_fields, protected_fields=self.protected)
        if self.protected:
            result["note"]+=f"{self.protected} 场有候选使原可测点落入失印或表外区间，已排除。"
        if self.unresolved:
            result["note"]+=f"{self.unresolved} 个点仅一次受光，MSD 不参与评分。"
        if "sraf_peak" in result:
            result["sraf_rejected_fields"] = self.rejected
            if self.rejected:
                result["note"] += f"{self.rejected} 场候选解落入含超限焦面的区间或超出查表范围，保留几何方案。"
        return result
