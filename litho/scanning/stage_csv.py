"""匀速扫描的双台六次多项式指令表。"""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from litho.scanning.stage_path import stage_coefficients


_AXES = (("X", "mm"), ("Y", "mm"), ("Z", "nm"),
         ("P", "µrad"), ("R", "µrad"), ("Yaw", "µrad"))
_HEADER = ("field_id", "segment_id", "stage", "axis", "unit",
           "y_start_mm", "y_end_mm", "t_start_ms", "t_end_ms",
           "c0", "c1", "c2", "c3", "c4", "c5", "c6", "1/n")


def _field_rows(result, i, field, check):
    n = len(result["curves"][i])
    coeff = np.asarray(stage_coefficients(result, i), dtype=float)
    if not n or coeff.shape != (n, 7, 12) or not np.isfinite(coeff).all():
        raise ValueError(f"第 {i+1} 场双台系数须为 {n}×7×12 个有限数")
    y = np.linspace(field.entry, field.exit, n+1)
    t = np.linspace(field.start, field.end, n+1)
    if (not np.isfinite([y, t]).all() or np.any(np.diff(t) <= 0)
            or np.any(np.diff(y) == 0)):
        raise ValueError(f"第 {i+1} 场扫描范围或时间无效")
    inverse_n = format(1 / n, ".17g")
    for j, segment in enumerate(coeff):
        check()
        bounds = (y[j], y[j+1], t[j], t[j+1])
        for stage, block in (("WS", segment[:, :6]), ("RS", segment[:, 6:])):
            for (axis, unit), values in zip(_AXES, block.T):
                yield (i+1, j+1, stage, axis, unit, *bounds, *values.tolist(), inverse_n)


def write_coefficients(path, result, progress=None, cancel=None):
    """按场、段、台、轴导出指令，场号和场内段号从 1 起，末列为本场段数的倒数。

    每场从 entry 到 exit 等分 n 段，含前后匀速缓冲，不含转场和稳定等待。
    y 为晶圆侧场内局部坐标 (mm)，t 为全程绝对时间 (ms)。反扫时 y 递减，
    τ = (y-y_start)/(y_end-y_start) = (t-t_start)/(t_end-t_start) 仍从 0 到 1。
    指令 q(τ) = c0 + c1*τ + … + c6*τ**6。X、Y 为名义位置 (mm)，P、R、Yaw
    为角度 (µrad)，Z 为 z_ws、z_rs 原指令 (nm)，绘图时才取负。全场归一化进度
    为 (segment_id - 1 + τ) * (1/n)，1/n 不参与段内多项式求值。

    progress(完成比例, 消息) 按场报告。取消时抛出 InterruptedError，保留原文件。
    """
    def check():
        if cancel and cancel():
            raise InterruptedError("双台系数导出已取消")

    def report(done):
        check()
        if progress:
            progress(done / total, f"正在导出双台系数 · {done}/{total} 场")
            check()

    fields = result["fields"]
    total = len(fields)
    if not total or len(result["curves"]) != total:
        raise ValueError("扫描场不能为空，且每场须有一组曲线")
    report(0)
    dest = Path(path)
    temp = NamedTemporaryFile(dir=dest.parent, suffix=".tmp", mode="w", newline="",
                              encoding="utf-8-sig", delete=False)
    try:
        with temp as stream:
            out = csv.writer(stream)
            out.writerow(_HEADER)
            for i, field in enumerate(fields):
                out.writerows(_field_rows(result, i, field, check))
                report(i+1)
        check()
        Path(temp.name).replace(dest)
    finally:
        Path(temp.name).unlink(missing_ok=True)
