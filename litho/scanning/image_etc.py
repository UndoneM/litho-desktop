"""成像 ETC 的局部焦面查表和逐场取舍。长度为晶圆侧 nm。

只对中心列静态波前传播一次焦面序列。查表自变量是狭缝加权的等效
离焦；各场的动态 Z4 随实际指令重新求值，高阶动态像差留给晶圆曝光复核。
"""
import numpy as np

from litho.imaging import layout, optics, resist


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
    if not (wc or we or wf):
        raise ValueError("成像 ETC 至少需要一个正权重")
    target = _number(c, "cd", 20.)
    if not target:
        raise ValueError("目标 CD 须为正")
    direction = c.get("target", "both")
    if direction == "both":
        direction = "all"
    if direction not in ("H", "V", "all"):
        raise ValueError("测量方向须为 H、V 或 both")

    report(0., "成像 ETC · 准备中心列版图与狭缝积分")
    mask = layout.raster(c)
    # 波前已按等距缝内子样本合成，包含追迹、弧场与静态指令。Optics 自动
    # 施加横向漂移和扫描倾斜。仅转换查表横轴，保留完整 Z4 参与非近轴传播。
    cfg = dict(c, _trace_applied=True, aberration_on=True, coeff=[0.]*64,
               field_coeff=wave.tolist(), arc_delta=None, scan_on=True,
               scan_count=len(weights), profile="custom", weights=weights.tolist(),
               slit_map_on=False)
    model = optics.Optics(cfg, mask, cancel=cancel)
    measurement = np.abs(mask) if np.iscomplexobj(mask) else mask
    if c.get("mask_reference"):
        measurement, _ = layout.reference(c, measurement)
        cfg["pattern"] = c["mask_reference"]["pattern"]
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
    reason = ""
    for i, focus in enumerate(axis):
        report(i/steps, f"成像 ETC · 焦面 {i+1}/{len(axis)}")
        image = model.image(float(focus-offset))
        developed = resist.develop(cfg, image, c.get("dose", 40.))
        item = resist.measure(cfg, measurement, developed)[direction]
        if item["valid"]:
            cd[i], epe[i] = item["cd"], item["epe"]
        elif abs(focus) <= span/(steps-1)+1e-10:
            reason = item.get("reason", "")
        del image, developed

    valid = np.isfinite(cd) & np.isfinite(epe)
    # CD、EPE 以 1 nm 为单位，焦移以查表半宽为单位。失印点须劣于所有有效点。
    loss = wc*(cd-target)**2 + we*epe**2 + wf*(axis/span)**2
    note = "中心列静态波前查表，按各点实际等效平均离焦估算，动态高阶像差需曝光复核。"
    best = np.nan
    if valid.any():
        loss[~valid] = 2*loss[valid].max()+1
        # 对称焦面舍入误差不应翻转轨迹；同损失优先小焦移、接近设定焦移。
        tied = np.flatnonzero(np.isclose(loss, loss.min(), rtol=1e-12, atol=1e-14) & valid)
        best = float(min(axis[tied], key=lambda z: (abs(z), abs(z-c.get("focus", 0.)))))
        if abs(best) == span:
            note += "最优采样位于查表边界。"
    else:
        note = "查表焦面均无有效 CD/EPE，保留几何方案。"
        if reason:
            note += f"中心附近计量失败（{reason}）。"
    return dict(focus_nm=axis, cd_nm=cd, epe_nm=epe, valid=valid, loss=loss,
                target_cd_nm=target, target_focus_nm=best, note=note)


class Objective:
    """按片内点等权汇总，比较时只保留当前场的两组可行解。"""

    def __init__(self, c, wave, offset, weights, report, cancel):
        self.table = _curve(c, wave, offset, weights, report, cancel)
        self.target = self.table["target_focus_nm"] if self.table["valid"].any() else None
        self.totals = np.zeros((2, 3))
        self.count = self.changed = 0

    def _score(self, solution, weights):
        focus = solution.effective
        mean = np.sum(focus*weights, axis=1)
        axis, loss = self.table["focus_nm"], self.table["loss"]
        # 窗外不外推 CD/EPE；随超界距离加罚，防止把边界最佳值无限延拓。
        outside = np.maximum(0., abs(mean)/axis[-1]-1.)
        estimate = np.interp(mean, axis, loss) + outside*(1.+loss.max())
        return np.array([estimate.sum(), np.sum(solution.geom**2*weights),
                         np.sum(focus**2*weights)])

    def select(self, baseline, candidate, weights):
        original = self._score(baseline, weights)
        self.count += len(baseline.geom)
        self.totals[0] += original
        if candidate is not None:
            trial = self._score(candidate, weights)
            if trial[0] < original[0] - 1e-12*max(1., original[0]):
                self.changed += 1
                self.totals[1] += trial
                return candidate
        self.totals[1] += original
        return baseline

    def result(self):
        def summary(row):
            loss, geom, focus = row/self.count if self.count else (np.nan,)*3
            return dict(loss=float(loss), nce_rms_nm=float(np.sqrt(geom)),
                        focus_rms_nm=float(np.sqrt(focus)))
        return dict(self.table, baseline=summary(self.totals[0]), optimized=summary(self.totals[1]),
                    changed_fields=self.changed, points=self.count)
