"""理想无限周期一维二值振幅光栅的单轴衍射级次。"""
import math
import operator

import numpy as np

import litho.imaging.order_axes as order_axes


_BLOCK = 2048  # 每块照明方向数


def _index(value, low, high, name):
    try:
        index = operator.index(value)
    except TypeError:
        raise ValueError(f"{name}须为整数") from None
    if isinstance(value, (bool, np.bool_)) or not low <= index <= high:
        raise ValueError(f"{name}须为 {low} 至 {high} 的整数")
    return index


def solve(data, axis, pitch, cd, limit, beam=None, cancel=None):
    """按原照明点序号、再按 m 升序返回几何位置和未做清场归一的功率。

    cd 为每周期的透光宽度。coeff 只列一次各级有符号振幅。
    单选照明方向时保留原序号，权重改为 1。取消时抛出 InterruptedError。
    """
    op = data.op
    nx, ny = order_axes.normal(axis)
    pitch, cd = float(pitch), float(cd)
    if not math.isfinite(pitch) or pitch <= 0 or not 0 <= cd <= pitch:
        raise ValueError("周期须为有限正数，透光宽度须在 0 与周期之间")
    limit = _index(limit, 1, 8, "最大级次")
    first, stop = 0, len(op.beams)
    if beam is not None:
        first = _index(beam, 0, stop-1, "照明点序号")
        stop = first + 1

    m = np.arange(-limit, limit+1, dtype=np.int32)
    duty = cd / pitch
    phase = m * duty
    coeff = duty * np.sinc(phase)
    # 消光级保留几何位置，去掉 sin(kπ) 的浮点残差。
    coeff[(phase != 0) & (phase == np.rint(phase))] = 0.
    power = coeff**2
    shift = m * (op.size / op.F / pitch)  # F = size * NA / λ

    shape = (stop-first, len(m))
    result = {key: np.empty(shape, dtype=dtype) for key, dtype in (
        ("u", float), ("v", float), ("mx", m.dtype), ("my", m.dtype),
        ("beam", np.int32), ("inside", bool), ("before", float), ("after", float))}

    for start in range(first, stop, _BLOCK):
        if cancel is not None and cancel():
            raise InterruptedError("严格衍射级次计算已取消")
        end = min(start+_BLOCK, stop)
        rows = slice(start-first, end-first)
        sx, sy, weights = op.beams[start:end].T
        result["beam"][rows] = np.arange(start, end)[:, None]
        result["mx"][rows] = m
        result["my"][rows] = 0
        u, v = result["u"][rows], result["v"][rows]
        u[:] = sx[:, None] + nx*shift
        v[:] = sy[:, None] + ny*shift
        inside = result["inside"][rows]
        inside[:] = u*u + v*v <= 1 + 3e-12
        before, after = result["before"][rows], result["after"][rows]
        before[:] = weights[:, None]*power if beam is None else power
        after.fill(0.)
        if inside.any():
            after[inside] = before[inside] * op._amp(u[inside], v[inside])**2

    if cancel is not None and cancel():
        raise InterruptedError("严格衍射级次计算已取消")
    return {key: values.ravel() for key, values in result.items()} | {"coeff": coeff}
