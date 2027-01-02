"""RCWA 通光复谱的逐源判定。权重属于当前曝光，不能随掩模响应一起缓存。"""
from math import fsum
import numpy as np

from litho.core import precision


CAUSES = {
    "solver": "增阶失败，已回退到上一有效解",
    "guard": "未覆盖掩模显著频谱峰",
    "budget": "主峰后有效增阶不足两次",
    "tol": "末次有效变化超过容差",
    "streak": "尚未连续两次达标",
}


def percentage(x):
    if 0 < x < .00005:
        return "<0.01%"
    if .99995 < x < 1:
        return ">99.99%"
    return f"{x:.2%}"


def preflight(c, beams, orders=None):
    """不求解掩模。忽略主峰与重复周期时，逐源至少需两个额外阶次。"""
    if orders is None:
        orders = precision.solver_orders(c, beams)
    need = np.maximum(orders, 1) + 2
    short = need > c.get("rcwa_order", 3)
    weights = np.asarray(beams)[:, 2]
    return dict(minimum_limit=int(need.max()), short_count=int(short.sum()),
                short_weight=fsum(weights[short])/fsum(weights))


def budget_text(budget, count):
    h = budget["minimum_limit"]
    text = (f"至少 {budget['short_count']}/{count} 个源无法完成两次增阶"
            f"（照明权重 {percentage(budget['short_weight'])}）。" if budget["short_count"] else "")
    if h > precision.MAX_ORDER:
        return text + f"两次增阶至少需 h = {h}，已超上限。请缩小求解周期。"
    return text + f"让全部源有两次增阶机会至少需 h = {h}，实际还受版图频谱影响。"


def add_check(stats, record):
    """局部周期只保留逐源统计，避免随分区数量积累逐阶数据。"""
    for k in ("peak_order", "guard_order", "minimum_limit"):
        stats[k] = max(stats.get(k, 0), record.get(k, 0))
    err = record["effective_error"]
    if err is not None:
        stats["effective_error"] = max(stats["effective_error"] or 0., err)
    if record["converged"]:
        return
    if record["reason"] == "solver_failed":
        why = "solver"
    elif record["order"] < record["guard_order"]:
        why = "guard"
    elif record["valid_steps"] < 2:
        why = "budget"
    elif err is not None and err > stats["tolerance"]:
        why = "tol"
    else:
        why = "streak"
    causes = stats["causes"]
    causes[why] = causes.get(why, 0) + 1


def label(stats):
    if stats.get("strict_tiles") == 0 or stats.get("backend") == "均匀层解析解":
        status, cause = "analytic", "均匀层解析解，无需对结构模态增阶"
    elif not stats["adaptive"]:
        status, cause = "fixed", "固定阶，未做增阶判定"
    elif stats["converged"] is True:
        status = "confirmed"
        cause = "通光复谱达标" if stats["method"] == "full" else "所算严格块复谱均达标"
    else:
        status = "unconfirmed"
        causes = stats["causes"]
        cause = "、".join(text for key, text in CAUSES.items() if key in causes) or "缺少逐阶证据"
    stats.update(status=status, cause=cause)


def summarize(reports):
    """完整照明才给总体结论。逐源只计一次，任何严格块未通过则该源未确认。"""
    if not reports:
        return None
    first = next(iter(reports.values()))
    n = first.get("source_count")
    if n != len(reports) or any(i not in reports for i in range(n)):
        return None
    weights = [r["weight"] for r in reports.values()]
    if not np.isfinite(weights).all() or min(weights) <= 0 or abs(fsum(weights)-1.) > 1.e-10:
        raise ValueError("RCWA 照明权重须为正且总和为 1")
    ok, bad, other, errors = [], [], [], []
    for i, r in reports.items():
        (ok if r["status"] == "confirmed" else bad if r["status"] == "unconfirmed" else other).append(i)
        if r["effective_error"] is not None:
            errors.append(i)
    def power(indices):
        return fsum(reports[i]["weight"] for i in indices)/fsum(weights)
    method = first["method"]
    prefix = "严格块" if method != "full" else "通光"
    h = first["limit"]
    failed_power = power(bad)
    biggest = max(bad, key=lambda i:reports[i]["weight"], default=None)
    worst = max(errors, key=lambda i:reports[i]["effective_error"], default=None)
    minimum = max(r.get("minimum_limit", 0) for r in reports.values())
    if bad:
        state = "unconfirmed"
        headline = (f"{len(bad)}/{n} 个源未确认收敛，涉及照明权重 {percentage(failed_power)}")
        advice = (f"先看源 {biggest+1}，它占照明权重 {percentage(reports[biggest]['weight'])}。"
                  f"{reports[biggest]['cause']}。")
        if any("solver" in reports[i]["causes"] for i in bad):
            advice += "有增阶求解失败，先用相同参数在 CPU 复核。"
        if minimum > precision.MAX_ORDER:
            advice += f"版图频谱至少需要 h = {minimum} 才有机会判定，超出上限。可缩小求解周期后复核。"
        elif minimum > h:
            advice += f"至少要把阶数上限提高到 {minimum} 才有机会确认全部源，仍需检查实际残差。"
        elif h < precision.MAX_ORDER:
            advice += "可提高阶数上限，检查超差方向的复谱变化。"
        else:
            advice += "已到阶数上限，可缩小求解周期复核。"
    elif other:
        state = "unchecked"
        headline = ("固定阶求解，未做增阶判定" if first["status"] == "fixed"
                    else "仅解析背景，无需增阶判定")
        advice = ("启用自适应增阶后重算，或在「收敛检查」中比较两阶结果。"
                  if first["status"] == "fixed" else "解析背景没有可比较的增阶记录。")
    else:
        state = "confirmed"
        headline = f"{n}/{n} 个源的{prefix}复谱均达标"
        advice = "谱变化小不能直接保证 CD 或 EPE 精度，请用「收敛检查」比较两阶的实际成像。"
    if method != "full":
        advice += "仅判定已求解的严格块，不评估拼接误差或其余区域的近似。"
    return dict(status=state, headline=headline, advice=advice, method=method,
                source_count=n, limit=h, tolerance=first["tolerance"],
                confirmed_count=len(ok), unconfirmed_count=len(bad), unchecked_count=len(other),
                confirmed_weight=power(ok), unconfirmed_weight=failed_power, unchecked_weight=power(other),
                largest_unconfirmed_index=biggest, worst_index=worst,
                max_effective_error=None if worst is None else reports[worst]["effective_error"],
                minimum_limit=minimum or None)
