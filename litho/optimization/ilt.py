"""周期实振幅 ILT 和曲线 OPC。仅生成主图候选，验收由 optimize.run 完成。

邻边带内做投影梯度下降，固定辅助层、ROI 外和远离边界的像素。
曲线模式在晶圆侧按指定尺度做扩散和等值线投影（近似平均曲率流）。
半径是平滑尺度，不保证栅格轮廓有硬性最小曲率半径。
"""
import heapq

import numpy as np
from scipy import ndimage as ndi

from . import adjoint, mask_rules


def _raster(field, level):
    """双线性等值线回栅格。每行在像素中心上下 1/4 px 处积分亮区长度。

    从整像素覆盖出发，按水平交点的位置给相邻像素补偿半格内的覆盖。
    每条扫描线在周期接缝处也求交，无需给孔洞或跨界轮廓指定绕向。
    """
    coverage = np.zeros_like(field)
    for side in (-1, 1):
        line = .75*field + .25*np.roll(field, side, axis=0)
        bright = line >= level
        coverage += bright
        y, x = np.nonzero(bright != np.roll(bright, -1, axis=1))
        right = (x+1) % field.shape[1]
        left_value = line[y, x]
        offset = (level-left_value)/(line[y, right]-left_value) - .5
        # 穿过左半段则修正左像素，穿过右半段则修正右像素。
        col = np.where(offset < 0, x, right)
        np.add.at(coverage, (y, col), np.where(bright[y, x], offset, -offset))
    return coverage >= 1.


def anchored(original, trial):
    """周期八连通检查。主图逐个保留，防止新增孤岛、断开或吞并邻线。"""
    labels = np.zeros(original.shape, np.int32)
    count = 0
    for count, (rows, cols, view) in enumerate(mask_rules._components(original), 1):
        box = np.ix_(rows, cols)
        labels[box] = np.where(view, count, labels[box])
    seen = set()
    for rows, cols, view in mask_rules._components(trial):
        ids = labels[np.ix_(rows, cols)]
        overlap = ids[view & (ids > 0)]
        if not overlap.size or overlap[0] in seen or not (overlap == overlap[0]).all():
            return False
        seen.add(overlap[0])
    if len(seen) != count:
        return False
    # 主图内部不单独挖孔。已有孔洞或跨界暗区仍可沿边界扩缩。
    if (original & ~trial).any():
        for rows, cols, view in mask_rules._components(~trial):
            if not (view & ~original[np.ix_(rows, cols)]).any():
                return False
    return True


def _faces(mask, region, delta, strict, check):
    """将连续解投影为少量整边位移，避免微小阶梯违反肩宽限制。"""
    eligible = mask
    if strict:
        eligible = np.zeros_like(mask)
        for rows, cols, view in mask_rules._components(mask):
            if view.all():
                eligible[np.ix_(rows, cols)] = True

    def moves():
        edges = mask_rules._edges(mask, eligible, delta)
        for i, (trans, side, y, x, length, inner) in enumerate(edges):
            if i % 256 == 0:
                check()
            signal = delta.T if trans else delta
            columns = (x + np.arange(length)) % signal.shape[1]
            outer = signal[(y+side) % len(signal), columns]
            allowed = region.T if trans else region
            shift = float((inner + outer).mean())
            if not allowed[(y + (side if shift > 0 else 0)) % len(signal), columns].all():
                continue
            if abs(shift) > 1e-6:
                yield abs(shift)*length, trans, side, y, x, length, shift > 0

    for _, trans, side, y, x, length, grow in heapq.nlargest(8, moves()):
        a = mask_rules._patch(mask, trans, side, y, x, length, 1, grow)
        if a is not None and not ((a != mask) & ~region).any():
            yield a


def _coarsen(trial, pitch):
    """按块内多数面积回栅格。步长至少为最小肩宽，余量均摊到各块。"""
    n = len(trial)
    count = n//pitch
    bounds = np.rint(np.linspace(0, n, count+1)).astype(int)
    sizes = np.diff(bounds)
    totals = np.add.reduceat(trial, bounds[:-1], axis=0)
    totals = np.add.reduceat(totals, bounds[:-1], axis=1)
    blocks = 2*totals >= sizes[:, None]*sizes
    return np.repeat(np.repeat(blocks, sizes, axis=0), sizes, axis=1)


def proposals(c, main, goal, roi, bars, px, scale, check, info, cancel=None, shoulder=1):
    """光源由调用方冻结在本阶段起点。连续解与代理损失均不能直接入选。"""
    from .optimize import _smooth

    steps = int(c.get("ilt_steps", 6))
    rate = float(c.get("ilt_step", .15))
    curve = c["opc_method"] == "curve"
    name = "曲线OPC" if curve else "ILT"
    rule = c.get("mask_rule", "regular")
    backend = c.get("compute_backend", "cpu")
    mask = main >= .5
    region = np.zeros_like(mask)
    region[roi] = True
    if bars.any():
        region &= ~ndi.maximum_filter(bars, 5, mode="wrap")
    reach = max(1, round(.12*scale/px))
    band = (ndi.maximum_filter(mask, 2*reach+1, mode="wrap")
            != ndi.minimum_filter(mask, 2*reach+1, mode="wrap"))
    active = (band | (main != mask)) & region
    del band, region
    if not active.any():
        return

    field = main.astype(float, copy=True)
    sigma = max(.6, .035*scale/px)
    if curve:
        radius = float(c.get("curve_radius", 4.))/px
        sigma = max(sigma, .5*radius)
    previous = np.inf
    for k in range(steps):
        check()
        info(f"薄掩模伴随 {k+1}/{steps} · 忽略阴影及 RCWA，软胶响应，二值化后按原配置复核")
        loss, gradient = adjoint.loss_gradient(c, np.maximum(field, bars), goal, cancel=cancel)
        check()
        if (np.shape(gradient) != main.shape or np.iscomplexobj(gradient)
                or not np.isfinite(gradient).all() or np.ndim(loss) or np.iscomplexobj(loss)
                or not np.isfinite(loss)):
            raise ValueError("伴随损失或实振幅梯度无效")
        # 只在可移动方向归一化，避免大片饱和像素控制边缘步长。
        gradient = _smooth(np.where(active, gradient, 0.).astype(float, copy=False), sigma, backend)
        gradient[~active | ((field <= 0) & (gradient > 0))
                 | ((field >= 1) & (gradient < 0))] = 0.
        peak = max(abs(gradient.min()), abs(gradient.max()))
        if not peak:
            if not k:
                return
            break
        if loss > previous:
            rate *= .5
        previous = loss
        gradient /= peak
        field -= rate*gradient
        np.clip(field, 0., 1., out=field)
        del gradient

    check()
    if curve:
        # 高斯热核扩散后取等值线，抑制高曲率尖角。
        smooth = _smooth(field, radius, backend)
        contour = _raster(smooth, .5)
    else:
        smooth = field
    if rule != "strict":
        for level in (.5, .35, .65, .2, .8):
            check()
            if curve:
                trial = contour if level == .5 else _raster(smooth, level)
            else:
                trial = ndi.median_filter(smooth >= level, 3, mode="wrap")
            yield f"{name} 等值线 {level:g}", np.where(active, trial, main)
            if rule == "regular" and 1 < shoulder <= len(main)//2:
                check()
                snapped = _coarsen(trial, shoulder)
                yield f"{name} 肩宽投影 {level:g}", np.where(active, snapped, main)
    if rule != "free":
        check()
        # 等值线位移给出整边移动方向，连续解保留不足一像素的修正信号。
        delta = (.5*(smooth + contour) if curve else smooth) - main
        for trial in _faces(mask, active, delta, rule == "strict", check):
            yield f"{name} 整边投影", trial.astype(float)
