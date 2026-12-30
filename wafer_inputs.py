"""扫描曝光 实测数据。只生成 scan12c 增量，拟合与扫描均由 scan 负责。"""
import csv
from pathlib import Path
import re

import numpy as np


_UNITS = {"m": 1e9, "mm": 1e6, "um": 1e3, "nm": 1}
_COLUMNS = {"xyz": ("x", "y", "z"), "poly": ("i", "j", "c"),
            "layout": ("x", "y"), "grid": ("x", "y", "dx", "dy"),
            "slit": ("weights",)}
_ALIASES = {"cx": "x", "cy": "y", "height": "z", "weight": "weights",
            "w": "weights", "intensity": "weights", "surface": "matrix",
            "高度": "z", "权重": "weights", "相对强度": "weights"}


def template_csv(kind):
    """示例可直接导入。散点覆盖默认四阶拟合所需的独立测点。"""
    if kind in ("xyz", "surface"):
        return "x_mm,y_mm,z_nm\n" + "".join(
            f"{x},{y},{2 + x/25 - y/50 + (x*x+y*y)/1250:g}\n"
            for y in range(-100, 101, 50) for x in range(-100, 101, 50))
    examples = {
        "matrix": "matrix_nm\n10,6,4,6,10\n8,3,1,3,8\n6,2,0,2,6\n7,3,1,3,7\n9,5,3,5,9\n",
        "poly": "i,j,c_nm\n0,0,2\n1,0,5\n0,2,12\n",
        "grid": "x_mm,y_mm,dx_nm,dy_nm\n-90,-90,-2,-1\n90,-90,2,-1\n"
                "90,90,2,1\n-90,90,-2,1\n0,0,0,0\n",
        "layout": "cx_mm,cy_mm\n-26,0\n0,0\n26,0\n26,33\n0,33\n-26,33\n",
        "slit": "weight\n0.3\n0.8\n1\n0.8\n0.3\n",
    }
    if kind not in examples:
        raise ValueError("未知模板类型")
    return examples[kind]


def _normalize(s):
    return str(s).strip().lower().replace("μ", "u").replace("µ", "u")


def _label(s):
    key = _normalize(s)
    match = re.fullmatch(r"(.+?)\s*(?:_|\[|\(|/|\s)\s*(nm|um|mm|m)\s*[\])]?", key)
    key, unit = match.groups() if match else (key, None)
    return _ALIASES.get(key, key), unit


def _scale(unit, target):
    try:
        return _UNITS[_normalize(unit)] / _UNITS[target]
    except KeyError:
        raise ValueError(f"不支持单位 {unit}，请选择 m、mm、μm 或 nm") from None


def _real(a):
    a = np.asarray(a)
    if a.ndim > 2 or not a.size or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("请输入非空、有限的实数向量或矩阵")
    return np.atleast_2d(a.astype(float))


def _csv(path):
    raw = path.read_bytes()
    try:
        data = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        data = raw.decode("gb18030")
    header, rows = [], []
    for number, line in enumerate(data.splitlines(), 1):
        line = line.strip().replace("，", ",")
        if not line or line.startswith("#"):
            continue
        sep = next((c for c in ",;\t" if c in line), None)
        cells = next(csv.reader([line], delimiter=sep, skipinitialspace=True)) if sep else line.split()
        try:
            row = list(map(float, cells))
        except ValueError:
            if not rows and not header and all(c.strip() for c in cells):
                header = cells
                continue
            raise ValueError(f"第 {number} 行含空值或非数字") from None
        if rows and len(row) != len(rows[0]):
            raise ValueError(f"第 {number} 行列数不一致")
        rows.append(row)
    a = _real(rows)
    if not header:
        return {"data": a}
    if len(header) == 1:
        return {header[0]: a}
    if len(header) != a.shape[1] or len(set(header)) != len(header):
        raise ValueError("表头重复或与数据列数不符")
    return dict(zip(header, a.T))


def _mat(path):
    with path.open("rb") as stream:
        prefix = stream.read(128)
    if not prefix.startswith((b"MATLAB 7.3 MAT-file", b"\x89HDF")):
        from scipy.io import loadmat
        return {k: v for k, v in loadmat(str(path), appendmat=False).items()
                if not k.startswith("__")}
    else:
        import h5py
        with h5py.File(path, "r") as f:
            # MATLAB v7.3 的 HDF5 维度次序与 NumPy 相反。
            return {k: v[()].T for k, v in f.items()
                    if isinstance(v, h5py.Dataset) and not k.startswith("#")}


def _read(path, mode, xy_unit="mm", z_unit="nm"):
    path = Path(path)
    try:
        raw = _mat(path) if path.suffix.lower() == ".mat" else _csv(path)
    except Exception as exc:
        raise ValueError(f"无法读取 {path.name}，请检查文件格式和编码：{exc}") from exc
    is_mat = path.suffix.lower() == ".mat"
    if is_mat and len(raw) == 1:
        name, value = next(iter(raw.items()))
        key, unit = _label(name)
        if key not in {*_COLUMNS, "z", "matrix", "weights", "data"}:
            raw = {"matrix_" + unit if unit and mode in ("matrix", "auto") else "data": value}
    values, units = {}, {}
    for name, value in raw.items():
        key, unit = _label(name)
        if key in values:
            raise ValueError(f"重复字段 {key}")
        values[key], units[key] = value, unit

    if mode == "auto":
        if {"i", "j", "c"} <= values.keys() or "poly" in values:
            mode = "poly"
        elif "matrix" in values or ("z" in values and "x" not in values):
            mode = "matrix"
        elif "data" in values:
            mode = "xyz" if _real(values["data"]).shape[1] == 3 else "matrix"
        else:
            mode = "xyz"

    cols = _COLUMNS.get(mode, ())
    if cols and all(k in values for k in cols):
        if not is_mat and len(cols) != len(values):
            raise ValueError("?????????? " + ", ".join(cols))
        arrays = [_real(values[k]) for k in cols]
        if mode in ("xyz", "grid") and min(arrays[2].shape) > 1:
            x, y, z = arrays[:3]
            if min(x.shape) == min(y.shape) == 1 and (y.size, x.size) == z.shape:
                arrays[:2] = np.meshgrid(x.ravel(), y.ravel())
            if any(v.shape != z.shape for v in arrays):
                raise ValueError("坐标轴与测量矩阵的行列数不匹配")
        elif any(min(v.shape) > 1 for v in arrays):
            raise ValueError("各字段应为行向量或列向量")
        if len({v.size for v in arrays}) != 1:
            raise ValueError("各字段的测点数不同")
        a = np.column_stack([v.ravel() for v in arrays])
    else:
        candidates = [mode, "data"]
        if mode == "matrix":
            candidates.append("z")
        key = next((k for k in candidates if k in values), None)
        if key is None or (not is_mat and len(values) != 1):
            raise ValueError("请核对字段或单位，需要 " + (", ".join(cols) or "matrix"))
        a = _real(values[key])
        if mode == "matrix":
            return mode, _real(a * _scale(units[key] or z_unit, "nm"))
        if mode == "slit" and min(a.shape) == 1:
            a = a.reshape(-1, 1)
        if a.shape[1] != len(cols):
            raise ValueError(f"需要 {len(cols)} 列数据")
        if units[key]:
            raise ValueError("多列数值表请按列注明单位")
        units = {}

    for idx, col in enumerate(cols):
        if col in ("x", "y"):
            a[:, idx] *= _scale(units.get(col) or xy_unit, "mm")
        elif col in ("z", "dx", "dy", "c"):
            a[:, idx] *= _scale(units.get(col) or z_unit, "nm")
        elif units.get(col):
            raise ValueError(f"{col} 应为无量纲数值")
    return mode, _real(a)


def _text(a):
    return "\n".join(",".join(str(float(x)) for x in row) for row in a)


def load_surface(path, *, mode="auto", xy_unit="mm", z_unit="nm"):
    if mode not in ("auto", "xyz", "matrix", "poly"):
        raise ValueError("面形格式应为 auto、xyz、matrix 或 poly")
    mode, a = _read(path, mode, xy_unit, z_unit)
    if mode == "matrix":
        if min(a.shape) < 2 or max(a.shape) > 201 or abs(a).max() > 500:
            raise ValueError("高度矩阵需 2 至 201 行和列，高度限 ±500 nm")
        return {"surface": mode, mode: _text(a), "bow": 0.0}
    if abs(a[:, 2]).max() > 1e8:
        raise ValueError("面形高度或系数限 ±10⁸ nm，请核对单位")
    if mode == "poly":
        powers = a[:, :2]
        if np.any(powers < 0) or np.any(powers % 1) or np.any(powers.sum(axis=1) > 6):
            raise ValueError("多项式指数须为非负整数，总阶不超过 6")
        _unique(a)
    return {"surface": mode, mode: _text(a)}


def _unique(a):
    if len(np.unique(a[:, :2], axis=0)) != len(a):
        raise ValueError("前两列存在重复坐标或重复指数")


def load_layout(path, *, xy_unit="mm"):
    _, a = _read(path, "layout", xy_unit)
    _unique(a)
    return {"extent": "custom", "centers": a.tolist()}


def load_grid(path, *, xy_unit="mm", z_unit="nm"):
    _, a = _read(path, "grid", xy_unit, z_unit)
    _unique(a)
    return {"grid": a.tolist()}


def grid_offsets(grid, x, y):
    """按晶圆坐标查询面内偏移，不参与离焦补偿。"""
    from matplotlib.tri import Triangulation, LinearTriInterpolator

    a = _real(grid)
    if a.shape[1] != 4:
        raise ValueError("栅格需要 X、Y、ΔX、ΔY 四列")
    _unique(a)
    x, y = np.broadcast_arrays(x, y)
    q = np.column_stack((x.ravel(), y.ravel()))
    xy, offsets = a[:, :2], a[:, 2:]
    result = np.full((len(q), 2), np.nan)
    if len(a) >= 3 and np.linalg.matrix_rank(xy - xy[0]) == 2:
        try:
            mesh = Triangulation(*xy.T)
            for i, v in enumerate(offsets.T):
                result[:, i] = LinearTriInterpolator(mesh, v)(*q.T).filled(np.nan)
        except RuntimeError:
            result.fill(np.nan)
    # ????????????????????????
    for i in np.flatnonzero(~np.isfinite(result).all(axis=1)):
        result[i] = offsets[np.argmin(np.hypot(*(xy-q[i]).T))]
    return tuple(v.reshape(x.shape) for v in result.T)


def load_slit(path):
    _, a = _read(path, "slit")
    if not 1 <= a.size <= 41 or a.min() < 0 or a.max() <= 0:
        raise ValueError("请提供 1 至 41 个非负狭缝权重，至少一项为正")
    return {"profile": "custom", "samples": int(a.size), "weights": _text(a.T)}
