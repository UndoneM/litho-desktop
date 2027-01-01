"""晶圆侧全局采样网格与单块计算。数组 [y,x]，行沿 +Y。"""
import math
from operator import index as integer

import numpy as np
from scipy.ndimage import distance_transform_edt

from litho.cad.gds_navigation import navigation_bounds
from litho.cad.gds_window import WindowIndex
from litho.cad.gds_worker import read_library
from litho.core import config, precision
from litho.imaging import layout, resist, source
from litho.imaging.optics import Optics


def check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("离线批次已取消")


def _ceil(x):
    # GDS 单位换算和正交旋转可能在整数边界多出几个 ulp。
    nearest = round(x)
    return nearest if nearest > 0 and abs(nearest-x) <= 8*math.ulp(x) else math.ceil(x)


def check_physics(c):
    """准备和续算使用同一规则，包括旧版本已生成的批次。"""
    reasons = []
    if c.get("edge_roughness_on"):
        reasons.append("边缘粗糙度（edge_roughness_on）会逐窗生成位移场，跨块边缘不连续")
    if c.get("defect_on"):
        reasons.append("膜内缺陷（defect_on）相对每个窗口中心定位，同一缺陷会在多块重复计算")
    if reasons:
        raise ValueError("整芯片分块批次暂不支持以下选项。" + "。".join(reasons)
                         + "。请关闭上述选项后重新准备批次，或改用单窗口曝光。")

    # 与 Jones 瞳的优先级一致，仅在实际使用六镜动态处方时检查适用范围。
    if c.get("dynamic_coating") and c.get("tmm_on"):
        measured = c.get("jones_on") and c.get("jones_map") is not None and len(c["jones_map"])
        if not measured and (c.get("mag", 4.) != 4. or c.get("na", .33) > .33):
            raise ValueError("动态镀膜仅支持四倍缩小（mag=4）且 NA ≤ 0.33 的公开六镜处方。")


def settings(values, core, halo):
    check_physics(values)
    core = layout.number(core, True)
    halo = layout.number(halo)
    if halo < 0:
        raise ValueError("halo_nm 必须非负")
    # 输入 size/n 决定采样间距。传播器允许非 UI 预设边长的方阵。
    n = layout.integer(values.get("n", 256), 4096)
    pitch = layout.number(values.get("size", 256.), True) / n
    if pitch <= 0 or not math.isfinite((core + 2*halo)/pitch):
        raise ValueError("分块采样范围无效")
    pixels = _ceil(core / pitch)
    dx = core / pixels
    pad = _ceil(halo / dx)
    side = pixels + 2*pad
    if not 2 <= side <= 4096:
        raise ValueError(f"含 halo 的计算网格为 {side}，请调整分块或采样间距至 2–4096 格")
    raw = {k: v for k, v in values.items()
           if k not in ("layout", "mask_reference", "reticle", "scan12c")
           and not k.startswith("_")}
    c = config.validate(dict(raw, n=256, size=256., pattern="custom", dose_mode="fixed"))
    c.update(n=side, size=side*dx)
    if 4*c["size"]*c["na"]/c["wavelength"] >= side-1e-10:
        raise ValueError("光学采样不足，请减小输入 size/n")
    beams = source.samples(c)
    if c["em_on"]:
        precision.check_coverage(c, beams)
    return dict(config=c, core_nm=core, halo_nm=halo, effective_halo_nm=pad*dx,
                core_px=pixels, halo_px=pad, pixel_nm=dx)


def open_index(path, top, report):
    library = read_library(path)
    cells = {cell.name: cell for cell in library.cells}
    if len(cells) != len(library.cells):
        raise ValueError("GDS 单元重名")
    if top is None:
        tops = library.top_level()
        if len(tops) != 1:
            raise ValueError("多个顶层单元，请指定 top：" + "、".join(t.name for t in tops[:12]))
        top = tops[0].name
    if top not in cells:
        raise ValueError(f"找不到 GDS 单元 {top}")
    return top, WindowIndex(cells[top], progress=report, _from_gds=True)


def plan(job, index, layer):
    available = index._root.specs
    if layer is None:
        specs = available
    elif isinstance(layer, (int, np.integer)):
        specs = {p for p in available if p[0] == layer}
    else:
        if isinstance(layer, str):
            layer = tuple(int(v) for v in layer.split("/"))
            if len(layer) == 1:
                return plan(job, index, layer[0])
        a, b = layer
        specs = {(integer(a), integer(b))}
    bounds = navigation_bounds(index, specs)
    if bounds is None:
        raise ValueError("所选单元和图层没有图形")
    x, y, u, v = (z / job["config"]["mag"] for z in bounds)
    if x >= u or y >= v:
        raise ValueError("所选版图范围为空")
    dx, k = job["pixel_nm"], job["core_px"]
    w, h = _ceil((u-x)/dx), _ceil((v-y)/dx)
    nx, ny = (w+k-1)//k, (h+k-1)//k
    if nx*ny > 2**63 - 3:
        raise ValueError("分块数过大")
    job.update(layers=[list(pair) for pair in sorted(specs)],
               bounds_nm=[x, y, u, v], width_px=w, height_px=h,
               nx=nx, ny=ny, total=nx*ny, preview_stride=max(1, (max(w, h)+1535)//1536))


def region(job, number):
    row, col = divmod(number, job["nx"])
    k = job["core_px"]
    i, j = col*k, row*k
    w = min(k, job["width_px"]-i)
    h = min(k, job["height_px"]-j)
    return i, j, w, h


def _errors(mask, printed, crop, dx):
    """自绘版图的栅格 EPE。窗口外若可能更近，只报告保守下界。"""
    delta = mask[crop] ^ printed
    count = int(delta.sum())
    if not count:
        return dict(mismatch_px=0, missing_px=0, extra_px=0,
                    epe_nm=0., limited=False, peak_px=None)
    # 到窗口外第一排未观测点的距离是未知边界的下界。
    pos = np.arange(len(mask))
    edge = np.minimum(pos+1, len(mask)-pos)
    missing = int(np.count_nonzero(delta & mask[crop]))
    best = upper = 0.
    peak = None
    for flag, size in ((True, missing), (False, count-missing)):
        if not size:
            continue
        field = mask if flag else ~mask
        if field.all():
            distance = np.full(delta.shape, np.inf)
        else:
            distance = distance_transform_edt(field)[crop]
        distance[~(delta & field[crop])] = 0.
        upper = max(upper, distance.max())
        np.minimum(distance, edge[crop[0]][:, None], out=distance)
        np.minimum(distance, edge[crop[1]], out=distance)
        if distance.max() > best:
            row, col = np.unravel_index(distance.argmax(), distance.shape)
            peak = [int(col), int(row)]
            best = distance[row, col]
        del distance
    return dict(mismatch_px=count, missing_px=missing, extra_px=count-missing,
                epe_nm=float(best*dx), limited=bool(upper > best), peak_px=peak)


def simulate(job, index, number, cancel):
    i, j, w, h = region(job, number)
    c = job["config"]
    dx, pad, core = job["pixel_nm"], job["halo_px"], job["core_nm"]
    left, bottom, right, top = job["bounds_nm"]
    x, y = left+i*dx, bottom+j*dx
    mag = c["mag"]
    center = ((x+core/2)*mag, (y+core/2)*mag)
    # 先以同一原点换算全局像素坐标，再减整数偏移，保持交叠区采样相位。
    origin = np.array([left, bottom])
    offset = np.array([i-pad, j-pad])
    axis = np.arange(c["n"]) + .5
    mask = np.zeros((c["n"], c["n"]), bool)
    # paint 按采样中心裁剪。无需全片展平或布尔裁切，空窗也执行相同物理模型。
    polygons = index.polygons(job["layers"], center, c["size"]*mag)
    for k, poly in enumerate(polygons):
        if k % 512 == 0:
            check(cancel)
        points = (poly.points/mag - origin)/dx - offset
        layout.paint(mask, axis, {"points": points})
    check(cancel)
    if c["stochastic_on"]:
        # 同块重试复现，块号不截断为 32 位。
        c = dict(c, seed=(number << 32) | c["seed"])
    image = Optics(c, mask, cancel=cancel).image(c["focus"])
    check(cancel)
    developed = resist.develop(c, image, c["dose"])
    check(cancel)
    crop = np.s_[pad:pad+h, pad:pad+w]
    binary = developed["binary"][crop]
    stats = _errors(mask, binary, crop, dx)
    peak = stats.pop("peak_px")
    limit = c["epe_limit"] or c["cd"]*c["tolerance"]
    stats.update(tile=number, bounds_nm=[x, y, min(x+w*dx, right), min(y+h*dx, top)],
                 peak_nm=None if peak is None else [x+(peak[0]+.5)*dx, y+(peak[1]+.5)*dx],
                 hotspot=stats["epe_nm"] > limit)
    return stats, dict(mask=mask[crop], image=image[crop].astype(np.float32),
                       resist=developed["resist"][crop].astype(np.float32), binary=binary)
