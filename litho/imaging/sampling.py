"""晶圆侧采样预检。仅检查配置和几何，不执行光学传播。"""
import math

import numpy as np

import litho.imaging.layout as layout
from litho.core.config import GRID_SIZES
import litho.imaging.source as source


def required_grid(c, size=None):
    """Smallest supported FFT grid that passes the optical bandwidth test."""
    side = float(c.get("size", 256.) if size is None else size)
    limit = 4 * (side*float(c.get("na", .33))/float(c.get("wavelength", 13.5)))
    return next((n for n in GRID_SIZES if limit < n-1e-10), None)


def grid_hint(c, size=None):
    """Constant-time UI hint. This does not allocate a grid or traverse a layout."""
    side = float(c.get("size", 256.) if size is None else size)
    n = c.get("n", 256)
    required = required_grid(c, side)
    if required is None:
        bound = GRID_SIZES[-1]*c.get("wavelength", 13.5)/(4*c.get("na", .33))
        return f"超出光学采样范围。{GRID_SIZES[-1]}² 网格下边长须小于 {bound:.6g} nm，请缩小窗口。"
    if n < required:
        return f"光学采样不足，计算网格至少选 {required}²。"
    if c.get("pattern") == "custom":
        if side > 4096:
            return "请核对最细线宽及间隙，必要时缩小窗口。"
        return ""
    widths = [("CD", float(c.get("cd", 20.)))]
    if c.get("count", 3)>1 and c.get("gap", 24.)>0:
        widths.append(("间隙", float(c.get("gap", 24.))))
    key, width = min(widths, key=lambda x:x[1])
    pixels = width*n/side
    if pixels >= 8:
        return ""
    wanted = next((k for k in GRID_SIZES if width*k >= 8*side), None)
    recommendation = f"建议用 {wanted}² 复核。" if wanted else f"若要每个{key}至少 8 格，建议缩小窗口。"
    risk = "可能漏绘或并线。" if pixels < 1 else "边缘量化可能影响测量。"
    return f"{key} 仅 {pixels:.4g} 格，{risk}{recommendation}"


def _geometry(c):
    """返回紧包围盒到视场中心的最大轴向距离及可直接测得的特征尺寸。"""
    if c.get("pattern", "HV") != "custom":
        # 直接计算几何范围，避免为大圆点阵列生成全部图元。
        kind = c.get("pattern", "HV")
        if kind not in ("H", "V", "HV", "dot"):
            raise ValueError("版图类型无效")
        count = layout.integer(c.get("count", 3), 256 if kind == "dot" else 4096)
        gap = layout.number(c.get("gap", 24))
        if gap < 0:
            raise ValueError("间隙不能为负")
        cd = layout.number(c.get("cd", 20), True)
        features = {"CD": cd}
        if count > 1 and gap > 0:
            features["间隙"] = gap
        span = count*cd + (count-1)*gap
        length = cd if kind == "dot" else layout.number(c.get("length", 110), True)
        extent = max(span, length)/2
        if kind == "HV":
            size = layout.number(c.get("size", 256), True)
            extent += size/4
            if length > .45*size or span > .46*size:
                warning = (f"HV 超限：线长需 ≤ {size*.45:g} nm，组宽需 ≤ {size*.46:g} nm，"
                           "请扩大视场或缩短线长、减少数量。")
                return extent, features, warning
        return extent, features, ""
    extent = 0.
    features = {}
    data = c.get("layout", [])
    ink = data.get("ink") if isinstance(data, dict) else None
    # 在位图原网格找非空范围，避免重采样后漏掉视场外的笔迹。
    axis = layout.grid(ink)[0] if isinstance(ink, dict) else np.empty(0)
    if ink is not None and not isinstance(ink, dict):
        raise ValueError("位图层格式错误")
    rows, bits = layout.layers(c, axis)
    if bits.any():
        pitch = float(ink["size"])/len(axis)
        for dim in (0, 1):
            occupied = np.flatnonzero(bits.any(axis=dim))
            extent = max(extent, abs(axis[occupied[0]]) + pitch/2,
                         abs(axis[occupied[-1]]) + pitch/2)
    widths = [min(row[2:4]) for row in rows if not isinstance(row, dict)]
    if widths:
        features["图元短边"] = min(widths)
    if "cd" in c:
        features["目标 CD"] = layout.number(c["cd"], True)
    for row in rows:
        if isinstance(row, dict):
            extent = max(extent, max(abs(v) for point in row["points"] for v in point))
        else:
            x, y, w, h, _ = row
            extent = max(extent, abs(x)+w/2, abs(y)+h/2)
    return extent, features, ""


def _memory(c, n):
    plane = 8*n*n
    span = layout.number(c.get("focus_span", 80))
    nf = layout.integer(c.get("focus_steps", 9), 10**9) if span else 1
    mib = plane / (1 << 20)
    lines = [f"内存估算：单张双精度强度图 {mib:.4g} MiB，复振幅图 {2*mib:.4g} MiB，"
             f"工艺窗口 {nf} 个焦面共 {nf*mib:.5g} MiB（仅强度栈，不含缓存与临时数组）。"
             "内存紧张时减少焦面数或缩小扫描范围至单焦面。"]
    try:
        count = len(source.samples(c))
    except (ValueError, TypeError, OverflowError) as exc:
        lines.append(f"光源配置异常，无法估算逐源内存：{exc}")
    else:
        lines.append(f"逐源输出：实际 {count} 个方向，components() 需 {count*mib:.5g} MiB。"
                     "只需总强度时用 image() 逐源累加。")
    return lines


def _boundary(c, size, extent, wavelength, na):
    if not extent:
        return "场边界：自定义版图为空，请先添加图形。"
    margin = size/2 - extent
    if margin <= 0:
        risk = "图形越界，标准版图将被拒绝，自定义版图存在裁切" if margin < 0 else "图形触边，周期副本可能相接"
    else:
        # 理想圆瞳第一暗环与高斯扩散均为量级参考，不能保证隔离。
        airy = .61*wavelength/na
        jitter = layout.number(c.get("jitter", 0)) if c.get("jitter_on", True) else 0.
        blur = layout.number(c.get("blur", 2)) if c.get("resist_on", True) else 0.
        sigma = math.hypot(jitter, blur)
        if c.get("flare_on", True) and layout.number(c.get("flare", .03)) > 0:
            sigma = math.hypot(sigma, layout.number(c.get("flare_sigma", 60)))
        scale = max(airy, 3*sigma)
        risk = ("留白偏小，周期副本可能干扰" if margin < scale else "留白达到参考尺度")
        risk += f"（理想圆瞳首暗环与启用的高斯核 3σ 取较大值 {scale:.4g} nm，仅供参考）"
    return (f"场边界：最小留白 {margin:.5g} nm，{risk}。"
            "孤立图形请保持像素间距和图形位置不变，扩大视场并同比增加 n，比较对应图形 CD（HV 组中心随视场移动，可先转自定义坐标）。")


def diagnostics(c):
    """返回中文诊断列表。频谱为引擎硬约束，几何采样和留白为收敛检查建议。"""
    if not isinstance(c, dict):
        return ["请提供字典形式的采样配置。"]
    try:
        n = layout.integer(c.get("n", 256), 4096)
        size = layout.number(c.get("size", 256), True)
        wavelength = layout.number(c.get("wavelength", 13.5), True)
        na = layout.number(c.get("na", .33), True)
        if n < 2 or na > 1 or not size/n:
            raise ValueError("要求 n ≥ 2、0 < NA ≤ 1 且像素间距为正")
        pitch = size/n
        # 强度频率是同一照明方向下两通光级次之差，不再叠加光源半径。
        limit = 4*(size*na/wavelength)
        minimum = max(2, math.floor(limit + 1e-10) + 1)
        if not limit:
            raise ValueError("频谱尺度过小")
        status = "频谱混叠风险，计算将被拒绝" if limit >= n-1e-10 else "满足强度频谱采样条件"
        lines = [f"{status}：像素间距 {pitch:.5g} nm，Nyquist 频率 {0.5/pitch:.5g} nm⁻¹，"
                 f"强度截止上限 {2*na/wavelength:.5g} nm⁻¹。要求 n > 4L·NA/λ，"
                 f"当前视场至少 n={minimum}，不足时增大 n 或缩小视场。"]
    except (ValueError, TypeError, OverflowError) as exc:
        return [f"请检查网格 n、视场 size、波长和 NA：{exc}"]
    try:
        extent, features, warning = _geometry(c)
        if warning:
            lines.append(warning)
        for name, width in features.items():
            pixels = width/pitch
            advice = "可加倍 n 复核收敛"
            if pixels < 8:
                reason = "不足一像素，可能漏绘或并线" if pixels < 1 else "边缘量化可能影响测量"
                advice = f"{reason}，建议 n ≥ {math.ceil(8*size/width)}（经验目标 8 像素），或缩小视场"
            lines.append(f"CD 采样：{name} {width:g} nm 对应 {pixels:.5g} 像素，{advice}。")
        if c.get("pattern") == "custom":
            lines.append("自定义版图请按实际最窄线和间隙复核 CD 采样，目标值和图元短边不能代表局部最小尺寸。")
        lines.append(_boundary(c, size, extent, wavelength, na))
    except (ValueError, TypeError, OverflowError) as exc:
        lines.append(f"CD 采样与场边界检查异常：{exc}。请核对图形尺寸和视场。")
    try:
        lines.extend(_memory(c, n))
    except (ValueError, TypeError, OverflowError) as exc:
        lines.append(f"内存估算异常，请核对焦面配置：{exc}")
    return lines
