"""ETC 双台参考指令。按全程统一时钟采样连续规划，独立于绘图节点和成像网格。"""
import csv
from math import ceil, floor, isfinite, ulp
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import scan, stage_path


_HEADER = ("sample_id", "time_ms", "field_id", "phase", "segment_id", "tau",
           "X_ws_mm", "Y_ws_mm", "z_ws_nm", "P_ws_urad", "R_ws_urad", "Yaw_ws_urad",
           "X_rs_mm", "Y_rs_mm", "z_rs_nm", "P_rs_urad", "R_rs_urad", "Yaw_rs_urad",
           "frequency_hz", "扫描标识计数器", "类型")
_BLOCK = 2048


def _frequency(result, hz):
    if hz is None:
        hz = result["settings"].get("command_hz", scan.DEFAULTS["command_hz"])
    lo, hi = scan.RANGES["command_hz"]
    if not isinstance(hz, Real) or not lo <= hz <= hi or int(hz) != hz:
        raise ValueError(f"双台指令采样频率须为 {lo}～{hi} Hz 的整数")
    return int(hz)


def _ticks(ms, hz):
    # 只消去时刻换算的末位误差。不能用固定毫秒容差把非整拍的终点强行添到表中。
    ticks = ms * hz / 1000
    nearest = round(ticks)
    return nearest if abs(ticks - nearest) <= 8 * ulp(ticks) else ticks


def sample_count(result, hz=None):
    """含 t=0 和所有不晚于最后一个扫描终点的整拍。"""
    hz = _frequency(result, hz)
    fields = result["fields"]
    if not fields or not isfinite(fields[-1].end) or fields[-1].end <= 0:
        raise ValueError("缺少有效的双台扫描时长")
    return floor(_ticks(fields[-1].end, hz)) + 1


def command_types(result, i, phase, time_ms):
    """0 匀速扫描，1 减速缓冲，2 加速转场，3 匀速稳定。转场按 WS |vY| 分类。

    直接求九次转场的导数，避免稀疏采样漏过换向或反扫时颠倒加减速。
    换向、极值归右侧区间。保留旧版节点表的转场末点时取左极限。
    """
    times = np.asarray(time_ms, dtype=float)
    if phase in ("scan", "settle"):
        return np.full(times.shape, 3 if phase == "settle" else 0, dtype=np.int8)
    if phase != "transfer" or i < 1:
        raise ValueError("无效的转场或扫描阶段")
    prev, field = result["fields"][i-1:i+1]
    u = np.clip((times - prev.end) / field.transfer, 0., 1.)
    # 九次 Bézier 的速度有 9 个控制点。起末端各四个相同，中间点由积分位移确定。
    speed = result["settings"]["speed"] / 1000.
    a, b = prev.sign * speed, field.sign * speed
    dy = (field.y + field.settle) - (prev.y + prev.exit)
    mid = 9 * dy / field.transfer - 4 * (a+b)
    v = stage_path._bernstein(u, 8) @ np.array([a]*4 + [mid] + [b]*4)
    # 加速度去掉正公因子 u³(1−u)³ 后为线性函数，端点也可直接判别邻侧。
    slope = (mid-a)*(1-u) + (b-mid)*u
    tol = 64*np.finfo(float).eps*max(abs(a), abs(b), abs(mid))
    slope = np.where(np.abs(slope) <= tol, np.where(u < 1., b-mid, mid-a), slope)
    speeding = (np.signbit(v) == np.signbit(slope)) | (np.abs(v) <= tol)
    return np.where(speeding, 2, 1).astype(np.int8)


def _scan_values(c, bounds, cuts, ticks, t):
    # 分段点归右段，最后终点归末段。用与系数 CSV 相同的时刻构造 τ。
    j = np.searchsorted(cuts, ticks, side="right")
    tau = np.clip((t - bounds[j]) / (bounds[j+1] - bounds[j]), 0., 1.)
    values = c[j, 6]
    for degree in range(5, -1, -1):
        values *= tau[:, None]
        values += c[j, degree]
    return j + 1, tau, values


def _blocks(result, hz, total, cancel):
    """按阶段分块求值。区间用全局整数拍号切开，任意相邻阶段恰好拼成原时钟。"""
    wait = result["settings"]["wait"]
    fields = result["fields"]
    first = 0
    for i, f in enumerate(fields):
        scan._check(cancel)
        motion = stage_path._motion(result, i)
        # 本场全部扫描采样行对应 [scan_first, scan_stop)。使用绝对时钟边界，
        # 不把该场时长单独乘以频率取整，避免边缘场、跨场相位和末端点差一拍。
        scan_first = ceil(_ticks(f.start, hz))
        scan_stop = total if i+1 == len(fields) else ceil(_ticks(f.end, hz))
        n = scan_stop - scan_first
        if i:
            prev = fields[i-1]
            a = stage_path._edge_controls(motion.left, f.transfer, motion.span, motion.limits)
            b = stage_path._edge_controls(motion.right, -f.transfer, motion.span, motion.limits)
            stop = ceil(_ticks(f.start - wait, hz))
            for start in range(first, stop, _BLOCK):
                scan._check(cancel)
                t = np.arange(start, min(start+_BLOCK, stop)) * 1000. / hz
                u = np.clip((t-prev.end) / f.transfer, 0., 1.)
                values = stage_path._transfer_positions(motion.left, motion.right, u, a, b)
                yield start, t, i+1, "transfer", None, None, values, 0
            first = stop
        if wait:
            stop = scan_first
            controls = stage_path._settle_controls(motion.entry, motion.settle_step)
            for start in range(first, stop, _BLOCK):
                scan._check(cancel)
                t = np.arange(start, min(start+_BLOCK, stop)) * 1000. / hz
                elapsed = np.clip(f.start - t, 0., wait)
                values = stage_path._settle_positions(motion.entry, motion.settle_step, controls, elapsed)
                yield start, t, i+1, "settle", None, None, values, n
            first = stop

        c = motion.coefficients
        bounds = np.linspace(f.start, f.end, len(c)+1)
        cuts = np.array([ceil(_ticks(v, hz)) for v in bounds[1:-1]], dtype=np.int64)
        stop = scan_stop
        for start in range(first, stop, _BLOCK):
            scan._check(cancel)
            ticks = np.arange(start, min(start+_BLOCK, stop))
            t = ticks * 1000. / hz
            ids, tau, values = _scan_values(c, bounds, cuts, ticks, t)
            yield start, t, i+1, "scan", ids, tau, values, scan_stop-start
        first = stop


def write_commands(path, result, hz=None, progress=None, cancel=None):
    """将 WS 和 RS 六轴参考指令流式写入 CSV。返回行数，不含表头。

    从首场稳定段开始，每拍 t_ms = 1000 * sample_id / hz。无稳定时从扫描开始。
    转场归目标场。只有扫描阶段有段号和局部进度。Z 保留指令符号。
    扫描标识计数器包含当前拍。转场为 0，稳定段为本场扫描总拍数，扫描从 n 倒数至 1。
    """
    hz = _frequency(result, hz)
    total = sample_count(result, hz)
    if len(result["curves"]) != len(result["fields"]):
        raise ValueError("每场须有一组扫描系数")
    dest = Path(path)

    def report(done):
        if progress:
            progress(done / total, f"正在导出双台指令 · {hz:,} Hz · {done:,}/{total:,} 拍")
        scan._check(cancel)

    scan._check(cancel)
    report(0)
    temp = NamedTemporaryFile(dir=dest.parent, suffix=".tmp", mode="w", newline="",
                              encoding="utf-8-sig", delete=False)
    done = 0
    try:
        with temp as stream:
            out = csv.writer(stream)
            out.writerow(_HEADER)
            for start, times, field, phase, ids, tau, axes, count in _blocks(result, hz, total, cancel):
                if start != done or not np.isfinite(axes).all():
                    raise ValueError(f"第 {field} 场出现时钟缺口或非有限指令")
                codes = command_types(result, field-1, phase, times).tolist()
                for j, (t, row) in enumerate(zip(times.tolist(), axes.tolist(), strict=True)):
                    if j % 256 == 0:
                        scan._check(cancel)
                    remaining = count-j if phase == "scan" else count
                    out.writerow((start+j, t, field, phase, ids[j] if ids is not None else "",
                                  tau[j] if tau is not None else "", *row, hz, remaining, codes[j]))
                done += len(times)
                report(done)
            if done != total:
                raise ValueError("采样总拍数与轨迹时长不一致")
        scan._check(cancel)
        Path(temp.name).replace(dest)
        return done
    finally:
        Path(temp.name).unlink(missing_ok=True)
