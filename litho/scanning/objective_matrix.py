"""物镜标定数据。每个矩阵把镜组指令增量映射为晶圆侧 Fringe 波像差增量。"""
import numpy as np


CHANNELS = tuple(f"M{m}_{k}" for m in (1, 2, 3, 4, 6)
                 for k in ("Tx", "Ty", "Tz", "Rx", "Ry", "Rz")) + tuple(
                     f"DM{i:02d}" for i in range(1, 17))
SCALES = np.array([100., 100., 50., 2., 2., 5.]*5 + [1.]*16)
SCALES.setflags(write=False)
UNITS = ("normalized", "physical")
_X = np.arange(-12., 13., 2.)
_Y = np.arange(-2, 3)*.4


def _values(values):
    try:
        a = np.asarray(values)
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError("物镜矩阵必须是规则的数值表") from e
    if (a.ndim not in (2, 4) or a.shape[:-2] not in ((), (5, 13))
            or a.shape[-2] != 64 or a.shape[-1] not in (30, 46)):
        raise ValueError("物镜矩阵需要 64×30 或 64×46，逐场为 5×13×64×30 或 5×13×64×46")
    if a.dtype.kind not in "fiu":
        raise ValueError("物镜矩阵仅接受实数")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("物镜矩阵存在非有限值")
    return a


def convert(values, src, dst):
    """physical 对应 nm/nm、nm/μrad，DM 的单位始终是 nm/单位指令。"""
    if src not in UNITS or dst not in UNITS:
        raise ValueError("物镜矩阵单位应为 normalized 或 physical")
    a = _values(values)
    if src == dst:
        return a.copy()
    with np.errstate(over="raise", invalid="raise"):
        try:
            scale = SCALES[:a.shape[-1]]
            return a*scale if src == "physical" else a/scale
        except FloatingPointError as exc:
            raise ValueError("物镜矩阵换算后超出浮点范围，请检查单位") from exc


def matrix(spec):
    """读取原单位，拒绝静默转置、缺列或缺少单位的工程。"""
    if (not isinstance(spec, dict) or set(spec) != {"units", "values"}
            or spec.get("units") not in UNITS):
        raise ValueError("物镜矩阵须含 units（normalized 或 physical）和 values")
    data = spec["values"]
    # np.asarray can silently promote a single JSON boolean to 0 or 1.
    a = _values(data)
    if isinstance(data, (list, tuple)):
        # Object dtype preserves mixed bool/number values during validation.
        obj = np.asarray(data, dtype=object)
        if any(type(v) is bool or isinstance(v, np.bool_) for v in obj.flat):
            raise ValueError("物镜矩阵中不能包含布尔值")
    # Normal equations use products of responses. Fail before a huge entry
    # can turn a finite calibration into NaNs during least squares.
    if np.max(np.abs(a)) > 1.e70:
        raise ValueError("物镜灵敏度过大，超出求解器数值范围，请核对输入单位")
    return a


def validate(spec):
    if spec is not None:
        matrix(spec)
    return spec


def make(values, units="normalized"):
    a = matrix(dict(values=values, units=units))
    return {"units": units, "values": a.tolist()}


def nominal(dm_gain=.15):
    """内置连续模型在五行十三列上的样本。默认求解不经过这张离散表。"""
    from litho.scanning.etc_optics import _rigid, _dm
    a = np.zeros((5, 13, 64, 46))
    a[:, :, 1:, :30] = _rigid(_X, _Y).swapaxes(0, 1)
    a[:, :, 3, 30:] = _dm(_X, _Y, dm_gain).swapaxes(0, 1)
    return a


def normalized(spec):
    """生成独立工作副本。活塞行原样保存在标定表，但不作为补偿目标。"""
    a = convert(matrix(spec), spec["units"], "normalized")
    a[..., 0, :] = 0.
    return a


def evaluate(values, x_mm, pos):
    """(Y, X, Z, 执行器) → (X, 狭缝采样点, Z, 执行器)，节点外取最近值。"""
    x_mm, pos = np.asarray(x_mm), np.asarray(pos)
    if values.ndim == 2:
        return np.broadcast_to(values, (x_mm.size, pos.size) + values.shape)
    # Interpolate X first so only five complete rows are live at once.
    def blend(rows, a):
        a = np.clip(a, 0, len(rows)-1)
        out = np.empty((a.size,) + rows.shape[1:])
        for dest, t in zip(out, a):
            i = int(t)
            f = t-i
            if f == 0:
                dest[:] = rows[i]
            else:
                dest[:] = rows[i]*(1-f) + rows[i+1]*f
        return out
    x_grid = blend(values.swapaxes(0, 1), x_mm/2+6)
    return blend(x_grid.swapaxes(0, 1), pos/.4+2).swapaxes(0, 1)


def describe(spec):
    if spec is None:
        return "内置灵敏度"
    shape = np.shape(spec["values"])
    area = "全场共用" if len(shape)==2 else "5×13 场"
    scale = "物理单位" if spec["units"]=="physical" else "标称行程"
    return f"自定义灵敏度 · {area} · 64×{shape[-1]} · {scale}"
