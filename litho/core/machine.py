"""12 A/B 实测数据的本地 CSV 接口。parse 返回计算单位，apply 一次应用选中的数据。"""
from copy import deepcopy
import csv
import math

import numpy as np
from scipy.ndimage import map_coordinates

import litho.imaging.source as source
import litho.imaging.zernike as zernike


NAMES = {"pupil": "瞳振幅", "wave": "波像差", "source": "照明", "scan": "扫描光强"}
_INTENSITY = {"relative": "相对光强", "%": "光强百分比", "W/m2": "W/m²", "mW/cm2": "mW/cm²"}
UNITS = {
    "pupil": {"amplitude": "振幅 0–1", "amplitude_pct": "振幅 %",
              "intensity": "强度 0–1", "intensity_pct": "强度 %"},
    "wave": {"nm": "nm", "pm": "pm", "um": "μm", "waves": "波长倍数 λ"},
    "source": _INTENSITY,
    "scan": _INTENSITY,
}
_Z = [f"z{i}" for i in range(1, 65)]
_ALIASES = {"μm": "um", "µm": "um", "λ": "waves", "W/m²": "W/m2", "mW/cm²": "mW/cm2"}


def _centers(n):
    return (2*np.arange(n)+1-n)/n


def _csv(kind, values):
    """以计算单位回写。扫描权重已含驻留时间。"""
    lines = [f"# kind={kind}", f"# unit={next(iter(UNITS[kind]))}"]
    if kind == "wave":
        lines += ["# basis=Fringe_RMS", "y," + ",".join(_Z).upper()]
        values = np.column_stack((_centers(len(values)), values))
    elif kind == "source":
        lines.append("sx,sy,w")
    elif kind == "scan":
        lines.append("y,intensity")
        values = np.column_stack((_centers(len(values)), values))
    lines.extend(",".join(str(float(v)) if v else "0" for v in row) for row in values)
    return "\n".join(lines) + "\n"


def template(kind):
    """示例只说明格式，不读取项目数据。"""
    if kind == "pupil":
        data = [[0, .95, 0], [.95, 1, .95], [0, .95, 0]]
    elif kind == "wave":
        data = np.zeros((5, 64))
        data[:, 3] = [-.04, -.02, 0, .02, .04]
    elif kind == "source":
        data = [[-.5, 0, 1], [.5, 0, 1]]
    elif kind == "scan":
        data = [.5, 1, 1, 1, .5]
    else:
        raise ValueError("未知机台数据类型")
    return "# 格式示例，请替换为实测数据\n" + _csv(kind, data)


def current(kind, c):
    """读出当前模型的输入，包含开关关闭时暂存的波像差、扫描和瞳图。"""
    if kind == "pupil":
        return _csv(kind, c["pupil_map"]) if c.get("pupil_map") else ""
    if kind == "source":
        return _csv(kind, source.samples(c))
    if kind == "wave":
        common = np.asarray(c.get("coeff", [0.]*64), float)
        rows = np.asarray(c.get("field_coeff") or [[0.]*64], float)
        if rows.ndim != 2 or rows.shape[1] != 64 or common.shape != (64,):
            raise ValueError("每场需要 64 项系数")
        return _csv(kind, rows + common)
    if kind == "scan":
        fs = zernike.fields(dict(c, scan_on=True, aberration_on=False))
        return _csv(kind, [w for _, w, _ in fs])
    raise ValueError("未知机台数据类型")


class MissingUnit(ValueError):
    """允许对话框在保留原内容的同时询问无单位文件的量纲。"""


def _rows(kind, text, unit):
    if kind not in NAMES:
        raise ValueError("未知机台数据类型")
    meta = {}
    rows = []
    header = []
    for i, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = line.strip(" \r")
        if not line:
            continue
        if line.startswith("#"):
            key, sep, val = line[1:].partition("=")
            if sep:
                key, val = key.strip().lower(), val.strip()
                if key not in ("kind", "unit", "basis") or key in meta or not val:
                    raise ValueError(f"第 {i} 行声明未知、重复或为空，请核对模板")
                meta[key] = val
            continue
        try:
            cells = next(csv.reader([line], delimiter="\t" if "\t" in line else ",", strict=True))
        except csv.Error as exc:
            raise ValueError(f"第 {i} 行分隔符或引号错误") from exc
        first = cells[0].strip().lower()
        if not rows and not header and first in ("x", "sx", "y", "z1", "intensity", "w"):
            header = [s.strip().lower() for s in cells]
            continue
        if (header and len(cells) != len(header)) or (rows and len(cells) != len(rows[0])):
            raise ValueError(f"第 {i} 行列数与表头或首行不一致")
        try:
            row = np.asarray(cells, dtype=float)
        except ValueError as exc:
            raise ValueError(f"第 {i} 行有空值或非数值，请核对表头和分隔符") from exc
        if not np.isfinite(row).all():
            raise ValueError(f"第 {i} 行含非有限数值")
        rows.append(row)
    if meta.get("kind", kind) != kind:
        raise ValueError(f"文件类型与「{NAMES[kind]}」不符")
    if "basis" in meta and (kind != "wave" or meta["basis"].lower() != "fringe_rms"):
        raise ValueError("波像差仅支持 Fringe RMS 归一化")
    unit = _ALIASES.get(unit, unit)
    declared = _ALIASES.get(meta.get("unit"), meta.get("unit"))
    if unit and declared and unit != declared:
        raise ValueError("所选单位与文件 # unit= 声明冲突")
    unit = declared or unit
    if not rows:
        raise ValueError("没有数据行")
    if not unit:
        raise MissingUnit("请声明 # unit= 或手动选择输入单位")
    if unit not in UNITS[kind]:
        raise ValueError(f"{NAMES[kind]}单位无效，可用 " + "、".join(UNITS[kind]))
    return np.stack(rows), header, unit


def _check_y(y):
    if not np.allclose(y, _centers(len(y)), rtol=0, atol=1e-6):
        raise ValueError("y 须按 −1 到 +1 等分区间中心递增，例如两场为 −0.5、0.5")


def _weights(v, unit):
    if v.min() < 0 or v.max() <= 0:
        raise ValueError("光强须非负且至少一项为正")
    if unit == "%" and v.max() > 100:
        raise ValueError("光强百分比须在 0 到 100 之间")
    # 同一列的绝对单位在归一化中约去。先缩放以避免大数求和溢出。
    return v/v.max()


def parse(kind, text, unit=None, wavelength=13.5):
    """读取 UTF-8 CSV 或制表符文本。无单位声明时调用方需明确指定单位。"""
    a, header, unit = _rows(kind, text, unit)
    n, cols = a.shape
    if kind == "pupil":
        if header or min(a.shape) < 2:
            raise ValueError("瞳图需要无表头、至少 2 行 2 列的振幅或强度矩阵")
        limit = 100 if unit.endswith("_pct") else 1
        if a.min() < 0 or a.max() > limit or a.max() == 0:
            raise ValueError(f"瞳图须在 0 到 {limit} 之间且不能全零")
        a /= limit
        return np.sqrt(a) if unit.startswith("intensity") else a

    if kind == "source":
        if cols != 3 or (header and (header[:2] not in (["sx", "sy"], ["x", "y"])
                                    or header[2] not in ("w", "intensity"))):
            raise ValueError("照明需要三列 sx,sy,w，坐标以瞳半径为单位")
        _weights(a[:, 2], unit)
        return source.samples(dict(source="custom", source_points=a))

    if n > 4096:
        raise ValueError("扫描场数不能超过 4096")
    if kind == "wave":
        if cols not in (64, 65) or (header and header != (["y"] if cols == 65 else []) + _Z):
            raise ValueError("每行需要 Z1 至 Z64 共 64 项，可在首列加 y")
        if cols == 65:
            _check_y(a[:, 0])
            a = a[:, 1:]
        factor = {"nm": 1., "um": 1000., "pm": .001, "waves": wavelength}[unit]
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("波长必须为有限正数，单位 nm")
        with np.errstate(over="ignore"):
            a *= factor
        if not np.isfinite(a).all():
            raise ValueError("波像差换算到 nm 后溢出")
        return a

    if cols not in (1, 2, 3) or header not in ([], ["w"], ["intensity"], ["y", "intensity"],
                                                 ["y", "w"], ["y", "intensity", "dwell_ms"]):
        raise ValueError("扫描需要光强单列或 y,intensity，可追加 dwell_ms")
    if cols > 1:
        _check_y(a[:, 0])
    w = _weights(a[:, int(cols > 1)], unit)
    if cols == 3:
        dwell = a[:, 2]
        if dwell.min() <= 0:
            raise ValueError("驻留时间 dwell_ms 必须大于零")
        w *= dwell/dwell.max()
        if w.max() == 0:
            raise ValueError("曝光权重计算下溢，请检查光强和驻留时间")
    return w/w.sum()


def pupil_amplitude(p, x, y):
    """与 Optics._amp 相同的端点网格和双线性插值。"""
    return map_coordinates(p, [(y+1)*(len(p)-1)/2, (x+1)*(p.shape[1]-1)/2],
                           order=1, mode="nearest")


def apply(c, data, *, apo_on=False):
    """data 是各选中页 parse 的结果。单场公共波前与多场绝对波前互相替换。"""
    out = deepcopy(c)
    if "pupil" in data:
        out.update(pupil_map=data["pupil"].tolist(), pupil_on=True, apo_on=apo_on)
    if "source" in data:
        out.update(source="custom", source_points=data["source"].tolist())
    if "wave" in data:
        a = data["wave"]
        out.update(aberration_on=True, coeff=a[0].tolist() if len(a) == 1 else [0.]*64,
                   field_coeff=a.tolist() if len(a) > 1 else [])
    if "scan" in data:
        for key in ('slit_map_on','slit_map','slit_column'):
            out.pop(key, None)
        out.update(profile="custom", weights=data["scan"].tolist())

    nw = len(data.get("wave", ()))
    ns = len(data.get("scan", ()))
    if nw > 1 or ns:
        n = ns or nw
        if nw > 1 and ns and nw != ns:
            raise ValueError("多场波像差与扫描光强的场数必须一致")
        if n != c.get("scan_count", 5):
            if c.get("arc_delta") is not None:
                raise ValueError("外部弧场数据已固定场数")
            if "wave" not in data and len(c.get("field_coeff", [])) > 1:
                raise ValueError("已有多场波像差，请同时导入对应场数的波像差")
            if not ns and c.get('slit_map_on'):
                raise ValueError('已有逐点光强。请先在主面板调整积分点数，再导入同样行数的波像差。')
            if not ns and c.get("profile") == "custom":
                raise ValueError("已有自定义扫描权重，请同时导入对应场数的扫描光强")
        out.update(scan_on=True, scan_count=n)
    if "wave" in data or "scan" in data:
        zernike.fields(out)

    # 提交前排除所有照明方向均被遮挡的组合。
    if ("source" in data or "pupil" in data) and out.get("pupil_on", True) and out.get("pupil_map"):
        p = np.asarray(out["pupil_map"], float)
        x, y, w = source.samples(out).T
        amp = pupil_amplitude(p, x, y)
        if out.get("apo_on", True):
            amp *= 1 - (1-out.get("apo_edge", .95))*np.minimum(1, x*x+y*y)
        if not w @ (amp**2) > 0:
            raise ValueError("当前瞳图遮挡了所有照明方向，无法做全亮场归一化")
    return out
