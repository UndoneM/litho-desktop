"""同一曝光点的两次定阶 RCWA 成像。只在显式请求复核时调用。"""
import numpy as np

from litho.core import config, precision
from litho.imaging import layout, process, source


def plan(c, low, high):
    """只检查两阶及固定照明的覆盖范围，不光栅化或求解。"""
    if not c.get("em_on"):
        raise ValueError("请先在模型设置中启用 RCWA 掩模求解。")
    precision.validate_rcwa(c)
    for h in (low, high):
        precision.validate_rcwa(dict(c, rcwa_order=h))
    method = c.get("rcwa_method", "full")
    points = source.samples(c)
    required = max(1, int(precision.solver_orders(c, points).max()))
    period_name = "全域" if method == "full" else "局部"
    if required >= precision.MAX_ORDER:
        raise ValueError(f"{period_name}通光至少需要 h={required}，已达到或超过 h={precision.MAX_ORDER} "
                         "上限，无法再增阶。请缩小求解周期。")
    if low >= precision.MAX_ORDER:
        raise ValueError(f"基准已达 h={precision.MAX_ORDER} 上限。请选择较低的基准阶再复核。")
    if high <= low:
        raise ValueError("复核阶必须高于基准阶。")
    if low < required:
        raise ValueError(f"基准 h={low} 未覆盖全部光源，{period_name}通光至少需要 h={required}。"
                         "请提高基准阶和复核阶。")
    scope = "全域周期 RCWA"
    if method != "full":
        from litho.imaging.rcwa_tiles import tile_geometry
        n = c.get("n", 256)
        side, _, blocks = tile_geometry(c, n)
        period = c.get("size", 256.) * side / n
        scope = f"{precision.RCWA_METHODS[method]} · 局部周期 {period:.5g} nm · 每源 {blocks**2} 块"
        if method == "hybrid":
            scope += f" · 只增阶选中块（预算 {c.get('rcwa_fraction', .3):.1%}），未选区未复核"
        scope += "。局部增阶不能验证跨块耦合或全域精度"
    return dict(required=required, beams=len(points), scope=scope)


def _measurement(c, result, goal, beams):
    # 分区的 spectrum_order 是合成全域谱半宽，实际局部截断要读 order。
    h = c["rcwa_order"]
    reports = result.get("rcwa_reports", {})
    if set(reports) != set(range(beams)):
        raise ValueError(f"h={h} 的逐源阶数记录不完整，无法复核。")
    if all(r["order"] == 0 or r["backend"] == "均匀层解析解" for r in reports.values()):
        raise ValueError("仅有均匀层解析解，没有实际 RCWA 模态可增阶复核。")
    if any(r["adaptive"] or r["min_order"] != h or r["order"] != h for r in reports.values()):
        raise ValueError(f"实际求解阶数与指定固定阶 h={h} 不符，无法复核。")

    valid = bool(result["found"])
    passed = bool(result["passed"][0, 0])
    reason = ""
    status = "合格" if passed else "超差"
    if not valid:
        cached = process.cached_metrics(result, 0, 0)
        if cached is None:
            _, _, by = process.evaluate(c, result["images"][0], c["dose"], goal)
        else:
            _, by = cached
        failures = [by[k]["reason"] for k in process._directions(c) if not by[k]["valid"]]
        reason = "、".join(dict.fromkeys(failures)) or "目标无法计量"
        status = "失印" if "断线或未曝光" in reason else "不可测"
    if "sraf_peak" in result and result["sraf_peak"][0, 0] > .9:
        reason = " · ".join(filter(None, (reason, "辅助区峰值超过阈值的 90%")))
    if "strict_tiles" in reports[0]:
        tiles = f"每源局部 RCWA {reports[0]['strict_tiles']}/{reports[0]['total_tiles']} 块"
        reason = " · ".join(filter(None, (tiles, reason)))
    return dict(h=h, cd=float(result["cd"][0, 0]), epe=float(result["epe"][0, 0]),
                valid=valid, passed=passed, status=status, reason=reason)


def compare(c, low, high, *, mask=None, target_mask=None, assist_mask=None,
            progress=None, cancel=None):
    """在指定离焦和剂量复算最终像。返回高阶减基准的全图差和工艺计量。

    默认使用当前版图。优化结果应传入结果配置、实际掩模、原设计和辅助区。
    随机抽样、剂量搜索、扫焦和自适应增阶均关闭，保留狭缝积分。
    """
    def check():
        if cancel is not None and cancel():
            raise InterruptedError("已取消 RCWA 增阶复核")

    check()
    cfg = config.snapshot(c)
    cfg.update(stochastic_on=False, focus_span=0., focus_steps=1, dose_mode="fixed")
    cfg.setdefault("dose", 40.)
    precision.validate(cfg)
    info = plan(cfg, low, high)
    check()
    actual = layout.raster(cfg) if mask is None else np.array(mask, copy=True)
    check()
    goal, bars = actual, None
    if cfg.get("mask_reference"):
        if target_mask is None or assist_mask is None:
            goal, bars = layout.reference(cfg, actual)
        cfg["pattern"] = cfg["mask_reference"]["pattern"]
    if target_mask is not None:
        goal = np.array(target_mask, copy=True)
    if assist_mask is not None:
        bars = np.array(assist_mask, dtype=bool, copy=True)
    if not np.any(actual) or not np.any(goal):
        raise ValueError("实际掩模与计量目标均须有反射区域。")
    cfg["rcwa_adaptive"] = False

    def solve(index, h):
        def notify(fraction, message):
            if progress is not None:
                progress((index + .98*fraction)/2, f"固定 h={h} · {message}")
            check()

        check()
        trial = dict(cfg, rcwa_order=int(h))
        result = process.run(trial, actual, notify, cancel, target_mask=goal, assist_mask=bars)
        check()
        return _measurement(trial, result, goal, info["beams"]), result["images"][0]

    base, reference = solve(0, low)
    trial, image = solve(1, high)
    check()
    delta = image - reference
    info.update(base=base, trial=trial, dcd=trial["cd"]-base["cd"],
                depe=trial["epe"]-base["epe"], delta=delta,
                rms=float(np.sqrt(np.mean(delta**2))), peak=float(np.max(np.abs(delta))),
                changed=base["status"] != trial["status"])
    if progress is not None:
        progress(1., "RCWA 增阶复核完成")
    check()
    return info
