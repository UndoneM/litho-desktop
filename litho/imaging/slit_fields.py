"""按原扫描顺序提取单位权重的单场曝光配置。"""
import numpy as np

from . import zernike
from .focus_drift import measured_pupil


def column_x_mm(c):
    """普通曝光的狭缝列坐标。显式 _field_x_mm 只覆盖镀膜瞳的横坐标。"""
    return (c.get("slit_column", 7)-7)*2. if c.get("slit_map_on") else 0.


def field_resolved(c):
    """动态镀膜需要逐点定标。显式场瞳或启用的实测 Jones 图优先。"""
    return bool(c.get("dynamic_coating") and c.get("tmm_on")
                and c.get("scan_on", True) and "_slit_pos" not in c
                and not measured_pupil(c))


def trace_enabled(c):
    return c.get("trace_on", False) and not c.get("_trace_applied")


def trace_coeff(c, pos):
    """Optics 在 zernike.fields 之外追加的 64 项 OPD（nm），含活塞。"""
    if not trace_enabled(c):
        return np.zeros(64)
    from .mirror_trace import wave_delta
    return wave_delta(c, column_x_mm(c), pos)


def field_config(c, index):
    """取 zernike.fields(c) 的零基行（含暗点），供 Optics 以原绝对焦面曝光。

    返回浅拷贝。重组时在图像外乘该行原归一权重，无需再加扫描离焦。
    """
    rows = zernike.fields(c)
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise TypeError("狭缝场点索引须为整数")
    if not 0 <= index < len(rows):
        raise IndexError(f"狭缝场点索引须为 0 至 {len(rows)-1}")
    pos, _, coeff = rows[index]
    # 先按原点数重采样，再固定波前。扫描位置独立于可能已指定的镀膜瞳位置。
    single = dict(c, scan_on=False, coeff=coeff, field_coeff=[],
                  _slit_field_pos=c.get("_slit_field_pos", pos))
    if field_resolved(c):
        single.update(_field_x_mm=c.get("_field_x_mm", column_x_mm(c)), _slit_pos=pos)
    return single
