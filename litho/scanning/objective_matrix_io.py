"""物镜响应矩阵交换文件。NPY 不保存单位，读取时由调用方指定。"""
import csv
import io
import math
from pathlib import Path
import re
import zlib

import numpy as np

import litho.scanning.objective_matrix as om


_MAX_BYTES = 16 * 1024 * 1024
_TEXT = {".csv": ",", ".tsv": "\t", ".txt": "\t"}
_FIELD = ("Y_norm", "X_mm")
_MAT_NUMERIC = {"single", "double", "int8", "uint8", "int16", "uint16",
                "int32", "uint32", "int64", "uint64"}


def _units(value):
    if value not in ("normalized", "physical"):
        raise ValueError("矩阵单位 units 必须是 normalized 或 physical")
    return value


def _shape(shape):
    if (shape[:-2] not in ((), (5, 13)) or len(shape) < 2
            or shape[-2] not in (63, 64) or shape[-1] not in (30, 46)):
        raise ValueError(f"矩阵形状 {shape} 无效，应为 (63或64, 30或46)，逐场时前两维为 (5, 13)")


def _coords(block):
    y, x = divmod(block, 13)
    return 2 * (y - 2) / 5, 2 * x - 12


def _write_text(path, a, units):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=_TEXT[path.suffix.lower()])
        writer.writerow([f"# units={units}"])
        writer.writerow([*(_FIELD if a.ndim == 4 else ()), "Z", *om.CHANNELS[:a.shape[-1]]])
        for block, rows in enumerate(a.reshape(-1, 64, a.shape[-1])):
            prefix = _coords(block) if a.ndim == 4 else ()
            for z, row in enumerate(rows, 1):
                writer.writerow([*prefix, f"Z{z}", *row.tolist()])


def _read_text(stream, units):
    rows = []
    labels = []
    header = declared = None
    for line_no, raw in enumerate(stream, 1):
        if len(raw) > 16384:
            raise ValueError(f"第 {line_no} 行过长")
        line = raw.decode("utf-8-sig").strip(" \r\n")
        if not line.strip():
            continue
        if re.match(r"^#?\s*units?\b", line, re.I):
            match = re.fullmatch(r"#?\s*units?\s*[=:,;\t]\s*(\w+)[,;\t ]*", line, re.I)
            if not match or rows or declared:
                raise ValueError(f"第 {line_no} 行单位声明无效或重复")
            declared = _units(match[1].lower())
            continue
        if line.startswith("#"):
            continue
        sep = next((s for s in ",;\t" if s in line), None)
        cells = ([v.strip() for v in next(csv.reader([line], delimiter=sep, strict=True))]
                 if sep else line.split())
        if not rows and header is None and any(v.startswith(("M", "DM")) for v in cells):
            header = tuple(cells)
            continue
        if len(rows) >= 65 * 64:
            raise ValueError("矩阵超过 65 场 × 64 行")
        n = next((n for n in (30, 46) if len(cells) in (n, n+1, n+3)), None)
        if n is None or (rows and len(cells) != len(rows[0]) + len(labels[0][1])):
            raise ValueError(f"第 {line_no} 行应有 30 或 46 个响应值，标签列数须一致")
        try:
            rows.append(list(map(float, cells[-n:])))
        except ValueError:
            raise ValueError(f"第 {line_no} 行含空值或非实数") from None
        labels.append((line_no, cells[:-n]))

    if len(rows) not in (63, 64, 65 * 63, 65 * 64):
        raise ValueError(f"共 {len(rows)} 行，应为 1 或 65 块，每块 63 或 64 行")
    fields = len(rows) > 64
    height = len(rows) // (65 if fields else 1)
    prefix = {0: (), 1: ("Z",), 3: (*_FIELD, "Z")}[len(labels[0][1])]
    if header is not None and header != prefix + om.CHANNELS[:len(rows[0])]:
        raise ValueError("表头标签或通道顺序错误，请核对 Y_norm、X_mm、Z 和镜面通道")
    for i, (line_no, label) in enumerate(labels):
        block, z = divmod(i, height)
        if label and label[-1].upper() != f"Z{65-height+z}":
            raise ValueError(f"第 {line_no} 行 Z 标签顺序错误")
        if len(label) == 3 and (not fields or tuple(map(float, label[:2])) != _coords(block)):
            raise ValueError(f"第 {line_no} 行逐场坐标错误，应按 Y 外层、X 内层排列")
    a = np.asarray(rows)
    return (a.reshape(5, 13, height, -1) if fields else a), declared or units


def _read_npy(stream):
    # 先限制头和数组尺寸，避免按文件中声明的巨大维度分配内存。
    fmt = np.lib.format
    version = fmt.read_magic(stream)
    if version not in ((1, 0), (2, 0), (3, 0)):
        raise ValueError("不支持的 NPY 版本")
    reader = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    shape, _, dtype = reader(stream)
    _shape(shape)
    if dtype.kind not in "iuf":
        raise ValueError("NPY 只允许实数矩阵，禁止对象和 pickle")
    if stream.tell() + int(np.prod(shape)) * dtype.itemsize != stream.getbuffer().nbytes:
        raise ValueError("NPY 数据长度与矩阵形状不符")
    stream.seek(0)
    return np.load(stream, allow_pickle=False)


def _read_hdf(stream, units):
    import h5py
    with h5py.File(stream, "r") as f:
        def dataset(name):
            if not isinstance(f.get(name, getlink=True), h5py.HardLink):
                raise ValueError(f"MAT 缺少本地数据集 {name}")
            d = f[name]
            if not isinstance(d, h5py.Dataset) or d.is_virtual or d.external:
                raise ValueError(f"MAT {name} 必须为本地数据集")
            if d.chunks and math.prod(d.chunks) * d.dtype.itemsize > _MAX_BYTES:
                raise ValueError(f'MAT {name} 数据块超过 16 MiB')
            return d

        s = dataset("S")
        _shape(s.shape[::-1])
        if s.dtype.kind not in "iuf" or s.attrs.get("MATLAB_class") in (b"logical", b"char"):
            raise ValueError("MAT S 必须为实数矩阵")
        if f.get("units", getlink=True) is not None:
            u = dataset("units")
            if u.size > 32 or u.dtype.kind not in "uiS" or u.dtype.itemsize > 32:
                raise ValueError("MAT units 应为短字符串")
            chars = u[()].T.ravel()
            units = (b"".join(chars).decode("ascii") if u.dtype.kind == "S"
                     else "".join(chr(int(c)) for c in chars))
        return s[()].T, units.strip()


def _limit_mat5(stream, header):
    # MATLAB v5 stores each compressed variable in a separate, unpadded
    # miCOMPRESSED element. Bound inflation before SciPy reads any variable.
    endian = {b"IM": "little", b"MI": "big"}.get(header[126:128])
    if not endian or header[124:126] not in (b"\x00\x01", b"\x01\x00"):
        return
    remaining = _MAX_BYTES
    while tag := stream.read(8):
        kind = int.from_bytes(tag[:4], endian)
        size = int.from_bytes(tag[4:], endian)
        if len(tag) != 8 or size > _MAX_BYTES:
            raise ValueError("MAT 数据块长度无效")
        if kind == 15:
            compressed = stream.read(size)
            decoder = zlib.decompressobj()
            remaining -= len(decoder.decompress(compressed, remaining + 1))
            if not decoder.eof or remaining < 0:
                raise ValueError("MAT 压缩数据不完整或解压超过 16 MiB")
        else:
            remaining -= size
            if remaining < 0:
                raise ValueError("MAT 数据超过 16 MiB")
            stream.seek(size, 1)


def _read_mat(stream, units):
    from scipy.io import loadmat, whosmat

    header = stream.read(128)
    if header.startswith((b"MATLAB 7.3 MAT-file", b"\x89HDF")):
        stream.seek(0)
        return _read_hdf(stream, units)
    _limit_mat5(stream, header)
    stream.seek(0)
    found = set()
    for name, shape, kind in whosmat(stream):
        if name not in ("S", "units"):
            continue
        if name in found:
            raise ValueError(f"MAT 变量 {name} 重复")
        found.add(name)
        if name == "S":
            _shape(shape)
            if kind not in _MAT_NUMERIC:
                raise ValueError("MAT S 必须为实数矩阵")
        elif kind != "char" or shape not in ((), (1,)):
            raise ValueError("MAT units 应为字符串")
    if "S" not in found:
        raise ValueError("MAT 缺少变量 S")
    stream.seek(0)
    data = loadmat(stream, variable_names=["S", "units"])
    if "units" in data:
        units = data["units"].item().strip()
    return data["S"], units


def _path(path):
    path = Path(path)
    if path.suffix.lower() not in (*_TEXT, ".npy", ".mat"):
        raise ValueError("请选择 CSV、TSV、TXT、NPY 或 MAT 文件")
    return path


def load(path, units="normalized"):
    """文件单位优先。每块仅有 Z2–Z64 时自动补零活塞行。"""
    path = _path(path)
    _units(units)
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError("矩阵文件过大，最大 16 MiB")
    with path.open("rb") as f:
        stream = io.BytesIO(f.read(_MAX_BYTES + 1))
    if stream.getbuffer().nbytes > _MAX_BYTES:
        raise ValueError("矩阵文件过大，最大 16 MiB")
    try:
        suffix = path.suffix.lower()
        if suffix == ".npy":
            a = _read_npy(stream)
        elif suffix == ".mat":
            a, units = _read_mat(stream, units)
        else:
            a, units = _read_text(stream, units)
    except Exception as exc:
        raise ValueError(f"无法读取矩阵 {path.name}，请检查格式和编码：{exc}") from exc
    _shape(a.shape)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("矩阵只允许有限实数")
    if a.shape[-2] == 63:
        a = np.insert(a, 0, 0, axis=-2)
    return om.make(a, _units(units))


def save(path, spec):
    """按文件扩展名导出，保持原单位和通道数。"""
    path = _path(path)
    a = om.matrix(spec)
    units = _units(spec["units"])
    suffix = path.suffix.lower()
    if suffix == ".npy":
        with path.open("wb") as stream:
            np.save(stream, a, allow_pickle=False)
    elif suffix == ".mat":
        from scipy.io import savemat
        savemat(str(path), {"S": a, "units": units}, appendmat=False)
    else:
        _write_text(path, a, units)
