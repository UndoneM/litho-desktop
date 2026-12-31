"""扫描曝光 实测数据。只生成 scan12c 增量，拟合与扫描均由 scan 负责。"""
import base64
import csv
from pathlib import Path
import re

import numpy as np


_XYZ_FORMAT = "xyz-f64le-base64"
_XYZ_TEXT_LIMIT = 2000
_XYZ_CACHE_LIMIT = 2_000_000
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
    return np.atleast_2d(a.astype(float, copy=False))


def _cells(line):
    line = line.strip().replace("，", ",")
    sep = next((c for c in ",;\t" if c in line), None)
    return (next(csv.reader([line], delimiter=sep, skipinitialspace=True))
            if sep else line.split())


def _numeric_block(lines, start, delimiter, report):
    # 常规表格交给 NumPy。混合分隔符、引号和错误行沿用逐行解析。
    try:
        return np.loadtxt(lines, delimiter=delimiter, ndmin=2, comments=None)
    except ValueError:
        rows = []
        for number, line in enumerate(lines, start):
            if number % 4096 == 0:
                report()
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row = list(map(float, _cells(line)))
            except ValueError:
                raise ValueError(f"第 {number} 行含空值或非数字") from None
            if rows and len(row) != len(rows[0]):
                raise ValueError(f"第 {number} 行列数不一致")
            rows.append(row)
        return np.asarray(rows, dtype=float)


def _csv(path, report):
    size = path.stat().st_size
    header, blocks = [], []
    number = 0
    delimiter = None
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            # 保持整行解码，避免为每个测点创建 bytes 后再拼接。
            if not chunk.endswith(b"\n"):
                chunk += stream.readline()
            report(.75 * stream.tell() / size, "读取测量数据")
            try:
                lines = chunk.decode("utf-8-sig").splitlines()
            except UnicodeDecodeError:
                lines = chunk.decode("gb18030").splitlines()
            start = number + 1
            number += len(lines)
            if not blocks:
                for i, line in enumerate(lines):
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    cells = _cells(line)
                    try:
                        list(map(float, cells))
                    except ValueError:
                        if not header and all(c.strip() for c in cells):
                            header = cells
                            continue
                        raise ValueError(f"第 {start+i} 行含空值或非数字") from None
                    delimiter = next((c for c in ",;\t" if c in line), None)
                    lines = lines[i:]
                    start += i
                    break
                else:
                    continue
            block = _numeric_block(lines, start, delimiter, report)
            if block.size:
                if blocks and block.shape[1] != blocks[0].shape[1]:
                    raise ValueError(f"第 {start} 行列数不一致")
                blocks.append(block)
    a = _real(np.concatenate(blocks) if blocks else [])
    if not header:
        return {"data": a}, a
    if len(header) == 1:
        return {header[0]: a}, a
    if len(header) != a.shape[1] or len(set(header)) != len(header):
        raise ValueError("表头重复或与数据列数不符")
    return dict(zip(header, a.T)), a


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


def _read(path, mode, xy_unit="mm", z_unit="nm", report=lambda *args: None):
    path = Path(path)
    is_mat = path.suffix.lower() == ".mat"
    try:
        if is_mat:
            raw = _mat(path)
        else:
            raw, table = _csv(path, report)
    except InterruptedError:
        raise
    except Exception as exc:
        raise ValueError(f"无法读取 {path.name}，请检查文件格式和编码：{exc}") from exc
    report(.8, "检查字段和单位")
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

    auto = mode == "auto"
    if auto:
        if {"i", "j", "c"} <= values.keys() or "poly" in values:
            mode = "poly"
        elif "matrix" in values or ("z" in values and "x" not in values):
            mode = "matrix"
        elif "data" in values:
            mode = "xyz" if np.atleast_2d(values["data"]).shape[1] == 3 else "matrix"
        else:
            mode = "xyz"

    cols = _COLUMNS.get(mode, ())
    default_xy, default_z = "mm", "nm"
    if cols and all(k in values for k in cols):
        if not is_mat and len(cols) != len(values):
            raise ValueError("请核对列数，需要 " + ", ".join(cols))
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
        # CSV 已按表头顺序验证并拼接，通常无需再次复制所有列。
        if not is_mat and len(cols) > 1 and tuple(values) == cols:
            a = table
        else:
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
            unit = units[key] or (default_z if z_unit is None else z_unit)
            return mode, _real(a * _scale(unit, "nm"))
        if mode == "slit" and min(a.shape) == 1:
            a = a.reshape(-1, 1)
        if a.shape[1] != len(cols):
            raise ValueError(f"需要 {len(cols)} 列数据")
        if units[key]:
            raise ValueError("多列数值表请按列注明单位")
        units = {}
        if mode == "xyz":
            # 无头 XYZ 默认使用米。仅自动模式兼容坐标达到整米且高度超限的旧小表。
            legacy = (auto and xy_unit is None and z_unit is None
                      and len(a) <= _XYZ_TEXT_LIMIT and abs(a[:, :2]).max() >= 1
                      and abs(a[:, 2]).max() > .1)
            if not legacy:
                default_xy = default_z = "m"

    if xy_unit is None:
        xy_unit = default_xy
    if z_unit is None:
        z_unit = default_z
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


def _pack_xyz(a):
    data = np.ascontiguousarray(a, dtype="<f8")
    return {"format": _XYZ_FORMAT, "count": len(data),
            "data": base64.b64encode(data).decode("ascii")}


def xyz_count(value):
    """读取测点数。紧凑格式只检查元数据和编码长度。"""
    if isinstance(value, dict):
        count = value.get("count")
        data = value.get("data")
        if (value.get("format") != _XYZ_FORMAT or type(count) is not int or count <= 0
                or not isinstance(data, str) or len(data) != count * 32):
            raise ValueError("XYZ 数据格式或长度错误")
        return count
    if not isinstance(value, str):
        raise ValueError("需要 XYZ 文本或紧凑数据")
    return sum(1 for _ in _xyz_lines(value))


def _xyz_lines(value):
    first = True
    for line in value.splitlines():
        line = line.strip()
        if not line:
            continue
        if first:
            first = False
            if re.fullmatch(r"x[，,\s]+y[，,\s]+z", line, re.I):
                continue
        yield line


_last_xyz = None


def _decoded_xyz(data, count):
    # 单项缓存直接比较不可变字符串，避免首次查询为大字符串计算哈希。
    global _last_xyz
    cached = _last_xyz
    if cached is not None and cached[0] == data:
        return cached[1]
    raw = base64.b64decode(data, validate=True)
    _real(np.frombuffer(raw, dtype="<f8").reshape(count, 3))
    if count <= _XYZ_CACHE_LIMIT:
        _last_xyz = data, raw
    return raw


def xyz_array(value):
    """解包为 n×3 float64，单位依次为 mm、mm、nm。"""
    if isinstance(value, dict):
        count = xyz_count(value)
        raw = _decoded_xyz(value["data"], count)
        return np.frombuffer(raw, dtype="<f8").reshape(count, 3)
    if not isinstance(value, str):
        raise ValueError("需要 XYZ 文本或紧凑数据")
    rows = [re.split(r"\s*[,，]\s*|\s+", line) for line in _xyz_lines(value)]
    a = _real(np.asarray(rows, dtype=float))
    if a.shape[1] != 3:
        raise ValueError("XYZ 需要 3 列数据")
    return a


def load_surface(path, *, mode="auto", xy_unit=None, z_unit=None,
                 cancel=None, progress=None):
    """无头 XYZ 默认 m/m，有字段名的旧表默认 mm/nm，表头单位优先。
    progress(fraction, msg) 报告进度，cancel() 为真时抛出 InterruptedError。
    """
    def report(fraction=None, msg=None):
        if cancel is not None and cancel():
            raise InterruptedError("面形导入已取消")
        if fraction is not None and progress is not None:
            progress(fraction, msg)

    report(0., "开始读取面形")
    result = _surface_data(path, mode, xy_unit, z_unit, report)
    report(1., "面形导入完成")
    return result


def _surface_data(path, mode, xy_unit, z_unit, report):
    if mode not in ("auto", "xyz", "matrix", "poly"):
        raise ValueError("面形格式应为 auto、xyz、matrix 或 poly")
    mode, a = _read(path, mode, xy_unit, z_unit, report)
    report(.9, "整理面形数据")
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
    elif len(a) > _XYZ_TEXT_LIMIT:
        return {"surface": "xyz", "xyz": _pack_xyz(a)}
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
    # 凸包外或三角剖分失败时取最近测点。
    for i in np.flatnonzero(~np.isfinite(result).all(axis=1)):
        result[i] = offsets[np.argmin(np.hypot(*(xy-q[i]).T))]
    return tuple(v.reshape(x.shape) for v in result.T)


def load_slit(path):
    _, a = _read(path, "slit")
    if not 1 <= a.size <= 41 or a.min() < 0 or a.max() <= 0:
        raise ValueError("请提供 1 至 41 个非负狭缝权重，至少一项为正")
    return {"profile": "custom", "samples": int(a.size), "weights": _text(a.T)}
