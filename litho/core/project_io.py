"""桌面配置与网页 CAD 独立矢量版图的只读导入。"""
import json
import math
from pathlib import Path

import litho.core.config as config
from litho.core import precision
import litho.imaging.layout as layout
import litho.scanning.scan as scan
import litho.imaging.source as source
import litho.imaging.zernike as zernike


# V1.1–V1.3 的完整保存字段。不能用新版 defaults 的子集猜测旧格式。
_LEGACY = frozenset("""
    pattern size n cd gap length count focus focus_span focus_steps dose dose_mode
    dose_min dose_max dose_steps target tolerance wavelength na mag polarization
    source source_count outer inner pole radius aberration_on scan_on scan_count
    profile drift_x drift_y scan_tilt jitter_on jitter mask3d_on mask_height angle
    mask_axis apo_on apo_edge pupil_on flare_on flare flare_sigma oob_on oob
    resist_on blur threshold contrast stochastic_on absorption seed smo_on
    smo_expand opc_on sraf_on rounds opt_df opt_de coeff field_coeff weights
    layout source_points
""".split())
_V14 = _LEGACY | {"mask_rule", "mask_min_width", "mask_min_gap", "mask_min_bar"}
_OPTIONAL = precision.OPTIONAL | {"slit_map_on", "slit_map", "slit_column", "slit_width", "scan12c", "reticle", "pupil_map", "arc_delta", "mask_reference",
                                   "opc_method", "ilt_steps", "ilt_step", "curve_radius"}
_MAX_BYTES = 256 * 1024**2


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 字段重复：{key}")
        result[key] = value
    return result


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("配置中不能包含非有限数值")
    return value


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _web_layout(data, current):
    if set(data) - {"size114", "rects", "raster116"}:
        raise ValueError("仅支持网页 CAD 单独保存的矢量版图，请勿导入曝光配置或优化结果")
    if data.get("raster116") is not None:
        raise ValueError("网页位图层无法无损导入，请单独保存纯矢量版图")
    side = data.get("size114")
    if not _number(side) or side not in (256, 512, 768, 1024):
        raise ValueError("网页版图必须指定 256、512、768 或 1024 nm 的边长 size114")
    rows = data.get("rects")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 512:
        raise ValueError("网页矢量版图应含 1 至 512 个图元")
    # cad73.valid 与 layout.paint 同用晶圆 nm、中心坐标、向上为正 Y。
    # 保留原图元，避免先栅格化造成亚像素坐标和曲线丢失。
    for i, row in enumerate(rows, 1):
        if (not isinstance(row, list) or len(row) not in (4, 5)
                or not all(map(_number, row[:4]))
                or len(row) == 5 and row[4] not in ("ellipse", "triangle")):
            raise ValueError(f"网页图元 {i} 格式无效，仅支持矩形、椭圆、三角形")
        x, y, w, h, _ = layout.normalize(row)
        if abs(x) + w/2 > side/2 or abs(y) + h/2 > side/2:
            raise ValueError(f"网页图元 {i} 超出版图边界，不能无损转换")
    result = dict(current, pattern="custom", size=side, layout=rows)
    result.pop("mask_reference", None)
    return result


def _desktop(data):
    keys = data.keys() - _OPTIONAL
    latest = config.defaults().keys() - _OPTIONAL
    if keys not in (_LEGACY, _V14, latest, latest | {"smo_expand"}):
        raise ValueError("未知文件格式或桌面配置不完整，请选择完整桌面配置或网页独立矢量版图")
    if "smo_expand" in data and type(data["smo_expand"]) is not bool:
        raise ValueError("smo_expand 须为布尔值")
    return data


def _vector(values, length):
    return isinstance(values, list) and len(values) == length and all(map(_number, values))


def _check_reference(ref, axis):
    if not isinstance(ref, dict) or ref.keys() != {"ink", "sraf", "pattern"}:
        raise ValueError("mask_reference 须包含原目标 ink、辅助层 sraf 和原始 pattern")
    if ref["pattern"] not in ("HV", "H", "V", "dot", "custom"):
        raise ValueError("mask_reference.pattern 不是有效的原始图案")
    for name in ("ink", "sraf"):
        layer = ref[name]
        # unpack_ink 将 None 视作空图层，但参考数据必须显式提供两张位图。
        if (not isinstance(layer, dict) or layer.keys() != {"n", "size", "data"}
                or not _number(layer["n"]) or not _number(layer["size"])
                or not isinstance(layer["data"], str)):
            raise ValueError(f"mask_reference.{name} 须为 pack_ink 位图")
        try:
            layout.unpack_ink(layer, axis)
        except ValueError as exc:
            raise ValueError(f"mask_reference.{name} 位图无效") from exc


def _check_layout(c):
    data = c["layout"]
    if isinstance(data, dict) and (not data or data.keys() - {"shapes", "ink"}):
        raise ValueError("未知桌面版图层")
    # 只验证编码与几何，不为每个整版实例分配完整曝光网格。
    axis = layout.grid(c)[0][:1]
    layout.layers(c, axis)
    if "mask_reference" in c:
        _check_reference(c["mask_reference"], axis)
    reticle = c.get("reticle", {})
    if not isinstance(reticle, dict) or not isinstance(reticle.get("blocks", []), list):
        raise ValueError("reticle 须为整版配置对象，blocks 须为实例列表")
    for key in ("side", "width_mm", "height_mm", "span", "x", "y"):
        if key in reticle and not _number(reticle[key]):
            raise ValueError(f"整版参数 {key} 须为有限数值")
    for block in reticle.get("blocks", []):
        if (not isinstance(block, dict) or not all(_number(block.get(k)) for k in ("x", "y", "mag"))
                or block["mag"] <= 0 or not isinstance(block.get("ink"), dict)
                or not _number(block["ink"].get("size"))):
            raise ValueError("整版实例坐标、倍率或位图无效")
        layout.unpack_ink(block["ink"], axis)


def _validate(c):
    # validate 自行深复制，并负责旧版参数迁移。导入桌面文件时不继承当前设置。
    c = config.validate(c)
    if not _vector(c["coeff"], 64):
        raise ValueError("公共波像差须为 64 个有限数值")
    for key, width in (("field_coeff", 64), ("source_points", 3)):
        rows = c[key]
        if not isinstance(rows, list) or not all(_vector(row, width) for row in rows):
            raise ValueError(f"{key} 每行须为 {width} 个有限数值")
    if not isinstance(c["weights"], list) or not all(map(_number, c["weights"])):
        raise ValueError("扫描权重须为有限数值列表")
    zernike.fields(c)
    # optimize.run 的均匀自由搜索从候选池独立起步，无需已有源点。
    independent = (c["source"] == "custom" and not c["source_points"]
                   and c["smo_on"] and c.get("smo_mode") in ("grid", "annulus")
                   and c.get("smo_seed") == "uniform")
    if not independent:
        source.samples(c)
    if c["dose_mode"] == "range" and c["dose_min"] >= c["dose_max"]:
        raise ValueError("剂量上限需大于下限")

    _check_layout(c)
    if "scan12c" in c:
        if not isinstance(c["scan12c"], dict):
            raise ValueError("scan12c 须为扫描配置对象")
        scan.options(c)
    pupil = c.get("pupil_map")
    if pupil is not None and pupil != []:
        if (not isinstance(pupil, list) or not isinstance(pupil[0], list) or not pupil[0]
                or not all(_vector(row, len(pupil[0])) and min(row) >= 0 for row in pupil)):
            raise ValueError("瞳振幅须为非负有限二维表")
    delta = c.get("arc_delta")
    if delta is not None and (
            not isinstance(delta, list) or len(delta) != c["scan_count"]
            or not all(isinstance(field, list) and len(field) == 13
                       and all(_vector(row, 64) for row in field) for field in delta)):
        raise ValueError("弧场增量须为扫描点数 × 13 × 64 的有限数组")
    return c


def load_config(path: Path, current: dict) -> dict:
    """读取 UTF-8 JSON。仅网页矢量版图继承 current，任何情况下均不修改 current。"""
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError("配置超过 256 MB，请分开导入数据")
    try:
        with path.open(encoding="utf-8-sig") as stream:
            data = json.load(stream, object_pairs_hook=_object, parse_float=_finite_float,
                             parse_constant=_finite_float)
        if not isinstance(data, dict):
            raise ValueError("配置应为 JSON 对象，不能从裸图元列表推断版图尺寸")
        if "rects" in data or "size114" in data or "raster116" in data:
            return _validate(_web_layout(data, current))
        return _validate(_desktop(data))
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("配置数据类型、数值范围或嵌套层数无效") from exc
