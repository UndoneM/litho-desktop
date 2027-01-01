"""从 scan.run 的规划或曝光结果读取单场镜组指令，不依赖绘图或求解器。"""
import csv

import numpy as np

from litho.scanning.objective_matrix import CHANNELS, SCALES


_UNITS = ("nm", "nm", "nm", "µrad", "µrad", "µrad") * 5 + ("单位指令",) * 16


def _check_component(component):
    if component not in ("total", "dynamic", "static"):
        raise ValueError("component 应为 total、dynamic 或 static")


def _validate_series(times, values):
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or np.any(times[1:] <= times[:-1])):
        raise ValueError("时间须为非空、严格递增的一维有限数列")
    if values.shape != (len(times), len(CHANNELS)) or not np.isfinite(values).all():
        raise ValueError("镜组指令须为与时间对应的 N×46 个有限数")
    return times, values


def build_series(result, field_index, component="total"):
    """返回零基场序的绝对时间 (N,) ms 和指令 (N, 46)，均独立于原结果。

    保留该场匀速扫描的首尾节点，不含转场和稳定段。M1、M2、M3、M4、M6
    各为 Tx/Ty/Tz (nm)、Rx/Ry/Rz (µrad)，随后为 DM01–16 单位指令。
    total 为静态基准加动态增量，未启用的分量为零。
    """
    _check_component(component)
    paths = result["trajectory"]
    if isinstance(field_index, (bool, np.bool_)) or not isinstance(field_index, (int, np.integer)):
        raise TypeError("场序须为整数")
    if not 0 <= field_index < len(paths):
        raise IndexError("场序越界")
    times = paths[field_index][:, 0].copy()
    values = np.zeros((len(times), len(CHANNELS)))
    commands = result["commands"][field_index]
    etc = result["etc"]
    # commands 只含增量。行程倍率和 DM 增益已用于求解，不参与指令换算。
    if component != "static" and commands is not None:
        if np.shape(commands) != values.shape:
            raise ValueError("动态指令须与扫描轨迹逐行对应且有 46 列")
        np.multiply(commands, SCALES, out=values)
    if component != "dynamic" and etc is not None:
        if np.shape(etc.static) != (30,):
            raise ValueError("五镜静态指令须为 30 项")
        values[:, :30] += etc.static * SCALES[:30]
    return _validate_series(times, values)


def sample_at(times, values, ms):
    """按绝对时间 ms 线性插值，超出本场时取最近端点，返回独立的 (46,) 数组。"""
    times, values = _validate_series(times, values)
    ms = float(ms)
    if not np.isfinite(ms):
        raise ValueError("采样时刻须为有限数")
    right = times.searchsorted(ms)
    if right == len(times):
        return values[-1].copy()
    if right == 0 or times[right] == ms:
        return values[right].copy()
    left = right - 1
    weight = (ms - times[left]) / (times[right] - times[left])
    return (1 - weight) * values[left] + weight * values[right]


def save_csv(path, times, values, component):
    """写入绝对时间及 46 列已换算的指令，表头标明通道、单位和分量。"""
    _check_component(component)
    times, values = _validate_series(times, values)
    labels = [f"{name}_{unit}_{component}" for name, unit in zip(CHANNELS, _UNITS)]
    with open(path, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["absolute_time_ms", *labels])
        writer.writerows([t, *row] for t, row in zip(times, values))
