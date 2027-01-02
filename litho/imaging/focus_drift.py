"""从原始空中像计算有限视窗内的光强一阶矩。+Y 对应数组行号增加。"""
import numpy as np


def centroid_nm(image, size):
    """像素中心坐标以视窗中心为原点。无光时不报告伪零位移。"""
    a = np.asarray(image)
    n = len(a)
    if not n or a.shape != (n, n):
        raise ValueError("空中像须为正方形")
    x = (np.arange(n) - (n - 1) / 2) * (size / n)
    rows = a.sum(axis=1, dtype=np.float64)
    energy = rows.sum()
    if not np.isfinite(energy) or energy <= 0:
        return np.full(2, np.nan)
    return np.array([a.sum(axis=0, dtype=np.float64) @ x, rows @ x]) / energy


def measure(images, size, cancel):
    values = []
    for image in images:
        if cancel():
            raise InterruptedError
        values.append(centroid_nm(image, size))
    return np.asarray(values)


def reference(focus, nominal):
    return int(np.argmin(np.abs(np.asarray(focus) - nominal)))


def h_probe(c):
    """标准 H 组最下方线的中截面。跳过自绘和重新指定目标的版图。"""
    if c.get("pattern") not in ("H","HV") or c.get("mask_reference"):
        return None
    from .layout import standard
    x,y,_,width,_ = standard(c)[0]
    n, size = c["n"], c["size"]
    dx = size/n
    center = (n-1)/2
    col, row = center+x/dx, center+y/dx
    guard = min(width,(width+c["gap"])/2) if c["count"] > 1 else width
    a,b = int(np.ceil(row-guard/dx)),int(np.floor(row+guard/dx))
    if a<0 or b>=n or b-a<3 or width/dx<2 or not 0<=col<=n-1:
        return None
    return col,row,a,b,y


def h_center(c, image, probe):
    """固定配置剂量，取扩散后潜像两侧阈值交点的中点。"""
    from . import resist
    col,row,a,b,y = probe
    dx = c["size"]/len(image)
    sigma = c["blur"]/dx if c["resist_on"] else 0.
    i = int(col)
    if sigma <= 8:
        # 与 resist._diffuse 的周期高斯核使用相同半径，只扩散必要的邻列。
        pad = int(4*sigma+.5)
        slab = image[:, np.arange(i-pad,i+pad+2)%len(image)]
        field = resist._diffuse(np.maximum(slab,0.)*c["dose"],sigma)
        left,right = field[:,pad],field[:,pad+1]
    else:
        field = resist._diffuse(np.maximum(image,0.)*c["dose"],sigma)
        left,right = field[:,i],field[:,(i+1)%len(image)]
    line = left*(1-(col-i))+right*(col-i)
    try:
        edges = resist._trace(line[None,:],c["threshold"],slice(None),a,b,row,dx)
    except resist._Failure:
        return np.nan
    return y+float(edges.mean())


def measured_pupil(c):
    table = c.get("jones_map")
    return bool(c.get("jones_on", True) and table is not None and len(table))


def compare(c, mask, focus, *, progress, cancel):
    """只切换六镜投影膜系，固定曝光时的实际掩模、最终光源及传播模型。"""
    from .optics import Optics
    if not c.get("tmm_on") or measured_pupil(c):
        raise ValueError("仅在六镜投影镀膜实际参与成像时可以关闭它做对照。")
    cfg = dict(c, tmm_on=False)
    # 启用 TMM 时 scalar 也按非偏振矢量传播。关闭镀膜不能同时改变传播模型。
    if c.get("polarization", "scalar") == "scalar":
        cfg["polarization"] = "unpolarized"
    op = Optics(cfg, mask, cancel=cancel)
    centers = []
    probe = h_probe(cfg)
    lines = []
    for i, z in enumerate(focus):
        if cancel():
            raise InterruptedError
        progress(i / len(focus), f"穿焦对照 · 仅关闭六镜投影镀膜 · 焦面 {i+1}/{len(focus)}")
        image = op.image(float(z))
        centers.append(centroid_nm(image, cfg["size"]))
        if probe is not None:
            lines.append(h_center(cfg,image,probe))
    result = dict(centroid_no_tmm_nm=np.asarray(centers))
    if lines:
        result["h_no_tmm_nm"]=np.asarray(lines)
    return result


def describe(focus, centroids):
    delta = centroids[-1] - centroids[0]
    if not np.isfinite(delta).all():
        return "端点光强不足，重心不可用"
    delta = np.where(abs(delta) < .0005, 0., delta)
    return (f"离焦 {focus[0]:+g} → {focus[-1]:+g} nm，空中像重心变化 "
            f"ΔX {delta[0]:+.3f} nm，ΔY {delta[1]:+.3f} nm")
