"""GDSII 预览读取。调用方须对有提示的库禁用编辑、曝光和另存。"""
import math
import mmap
from pathlib import Path
import struct
import warnings

import gdstk


def _check_records(path):
    """仅在有警告时检查记录头。gdstk 可能只报告最后一种问题。"""
    names = {0x15: "NODE", 0x2A: "NODETYPE", 0x26: "ELFLAGS", 0x2F: "PLEX"}
    found = set()
    header = struct.Struct(">HBB")
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = 0
        while pos + 4 <= len(data):
            size, kind, dtype = header.unpack_from(data, pos)
            if size < 4 or size % 2 or pos + size > len(data):
                raise ValueError("GDS 记录长度错误")
            if kind == 0x1A:  # STRANS：允许镜像，拒绝绝对倍率、绝对角度和保留位。
                if size != 6 or dtype != 1 or struct.unpack_from(">H", data, pos + 4)[0] & 0x7FFF:
                    raise ValueError("不支持的 STRANS 变换（绝对倍率、绝对角度或无效标志），无法可靠预览")
            elif kind in names:
                found.add(names[kind])
            elif kind == 0x04 and size == 4 and dtype == 0:
                return sorted(found)  # ENDLIB 后可有填充
            pos += size
    raise ValueError("GDS 文件缺少有效的 ENDLIB")


def _remove_missing(library):
    """只修改本次读取的内存库，不展开阵列或递归遍历层级。"""
    count = instances = 0
    examples = []
    for cell in library.cells:
        missing = []
        for ref in cell.references:
            target = ref.cell
            if isinstance(target, gdstk.Cell):
                continue
            missing.append(ref)
            instances += max(1, ref.repetition.size)
            if len(examples) < 4 and target not in examples:
                examples.append(target)
        if missing:
            count += len(missing)
            cell.remove(*missing)
    if count:
        names = "、".join(str(name)[:64] for name in examples)
        return f"已跳过 {count} 条未解析引用（共 {instances} 个实例，缺失单元如 {names}）"
    return ""


def load_preview(path):
    """返回 (以 nm 为单位的新库, 中文提示)。提示非空时仅可用于只读预览。"""
    path = Path(path)
    with path.open("rb") as stream:
        if stream.read(4) != b"\x00\x06\x00\x02":
            raise ValueError("缺少 GDSII 文件头")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        library = gdstk.read_gds(path, unit=1e-9)

    if library.unit != 1e-9 or not math.isfinite(library.precision) or library.precision <= 0:
        raise ValueError("GDS 数据库单位无效")
    cells = library.cells
    if len({cell.name for cell in cells}) != len(cells):
        raise ValueError("GDS 中存在重名的单元，请先消除重名")

    notice = ""
    if caught:
        records = _check_records(path)
        reasons = []
        missing = _remove_missing(library)
        if missing:
            reasons.append(missing)
        if records:
            reasons.append("读取器不支持的记录包括 " + "、".join(records))
        messages = {str(item.message) for item in caught}
        if "Unsupported record in file." in messages and not records:
            reasons.append("文件含不支持的 GDS 记录")
        if "Missing reference." in messages and not missing:
            reasons.append("读取器报告缺失单元引用")
        for message in sorted(messages - {"Unsupported record in file.", "Missing reference."})[:3]:
            reasons.append("GDS 读取警告：" + message[:160])
        notice = "仅限只读预览。" + "。".join(reasons) + "。图形可能不完整或位置、尺寸有误。"

    if not library.top_level() or not library.layers_and_datatypes():
        raise ValueError("没有可用的顶层单元或图形层")
    return library, notice
