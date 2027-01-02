"""狭缝积分的只读导出。几何与衍射是独立估计，均沿用计算时的权重和分项顺序。"""
import csv
import math

import numpy as np


def _finite(value):
    """只在预算副本中将不可测值转为 JSON null，CSV writer 会将其写成空格子。"""
    if isinstance(value, (np.ndarray, np.generic)):
        return _finite(value.tolist())
    if isinstance(value, dict):
        return {key: _finite(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def prepare(result, focus):
    """返回按方法索引的完整报告和摘要，不在导出线程重做衍射计算。"""
    geometry = result.get("slit_budget")
    optical = result.get("slit_optical")
    if geometry is not None and geometry["focus_nm"] != focus:
        from litho.imaging.slit_budget import at_focus
        geometry = at_focus(geometry, focus)

    reports, summary = {}, {}
    for report in (geometry, optical):
        if report is None:
            continue
        method = report["method"]
        mean, sigma, combined = report["mean_nm"], report["sigma_nm"], report["combined_nm"]
        # combined 的 XY 已各含一次运动抖动。Z 按当前焦面减去最佳焦面计。
        metrics = dict(focus_nm=report["focus_nm"], is_current_focus=report["focus_nm"] == focus,
                       mean_nm=mean, sigma_nm=sigma, combined_nm=combined,
                       overlay_xy_nm=math.hypot(*mean[:2]), defocus_nm=mean[2],
                       sigma_xy_nm=math.hypot(*sigma[:2]),
                       horizontal_blur_nm=math.hypot(*combined[:2]), vertical_blur_nm=combined[2])
        if method == "optical":
            metrics.update(span_nm=report["span_nm"], steps=report["steps"])
        if "within_nm" in report:
            metrics.update(within_nm=report["within_nm"],spot_nm=report["spot_nm"])
        reports[method] = _finite(dict(report, **metrics))
        summary[method] = {key: reports[method][key] for key in metrics}
    return reports, summary


def write_tables(folder, reports, focus, check):
    """逐点总量和逐项统计各一张表。各分项逐点 XYZ 见 slit_budget.json。"""
    common = ["method", "focus_nm", "selected_focus_nm", "is_current_focus"]
    with (folder / "slit_points.csv").open("w", newline="", encoding="utf-8-sig") as points, \
         (folder / "slit_contributions.csv").open("w", newline="", encoding="utf-8-sig") as parts:
        point_table, part_table = csv.writer(points), csv.writer(parts)
        point_table.writerow([*common, "y_mm", "weight", "x_nm", "y_nm", "defocus_z_nm",
                              "best_focus_nm", "status"])
        part_table.writerow([*common, "group", "name", "mean_x_nm", "mean_y_nm", "mean_z_nm",
                             "sigma_x_nm", "sigma_y_nm", "sigma_z_nm", "variance_x_nm2",
                             "variance_y_nm2", "variance_z_nm2","within_x_nm2","within_y_nm2"])
        for method, report in reports.items():
            prefix = [method, report["focus_nm"], focus, report["is_current_focus"]]
            for y, weight, xyz, best, status in zip(report["y_mm"], report["weights"],
                    report["xyz_nm"], report["best_nm"], report["status"], strict=True):
                check()
                point_table.writerow([*prefix, y, weight, *xyz, best, status])
            # modes 是波前分解的明细，不能重复计入 parts 的有符号方差贡献。
            for group in ("parts", "modes"):
                for part in report.get(group, ()):
                    check()
                    part_table.writerow([*prefix, group, part["name"], *part["mean_nm"],
                                         *part["sigma_nm"], *part["variance_nm2"],
                                         *part.get("within_variance_nm2",[None,None])])
