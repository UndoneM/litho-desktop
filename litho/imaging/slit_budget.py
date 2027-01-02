"""狭缝位置误差预算。各坐标以晶圆侧 nm 计，Z 采用当前焦面减当地最佳焦面。"""
from functools import lru_cache
import math

import numpy as np

from . import slit_fields, zernike


def _check(cancel):
    if cancel():
        raise InterruptedError("已取消光学虚化计算")


def _base(c):
    fields = zernike.fields(c)
    p, w, injected = (np.asarray(a, float) for a in zip(*fields))
    w /= w.sum()
    width = float(c.get("slit_width", 2.5))
    jitter = float(c.get("jitter", 0.)) if c.get("jitter_on", True) else 0.
    info = dict(y_mm=p*(width/2), x_mm=slit_fields.column_x_mm(c), weights=w,
                jitter_nm=jitter, notes=[], kernel_notes=[])
    if np.count_nonzero(w) == 1:
        info["notes"].append("只有一个正权点，点间标准差为零，无法据此判断未采样的缝内变化。")
    if c.get("flare_on", True):
        fraction = c.get("flare",.03)
        halo = c.get("flare_sigma",60.)
        info["kernel_notes"].append(
            f"杂散光占 {fraction:.3%}，晕核每轴 σ = {halo:g} nm。无限平面上混合核每轴等效 σ = "
            f"{math.sqrt(fraction)*halo:.4g} nm，宽尾不等于线位变化。")
    if c.get("oob_on", True):
        info["kernel_notes"].append(f"带外均匀背景比例参数 {c.get('oob',.01):g}，会降低对比度，不定义横向位移核宽。")
    if c.get("resist_on", True):
        info["kernel_notes"].append(f"胶扩散每轴 σ = {c.get('blur',2.):g} nm，发生在空中像之后。剂量、阈值和随机显影不计入光学位置预算。")
    return p, injected, info


def _center(x, w):
    # 不丢弃有光但测量失效的点。NaN 只传播到相应分量。
    a = x[w>0]
    # 先去除公共平移，再做中心化。大离焦或单权点时避免赝方差。
    d = a-a[0]
    avg = w[w>0] @ d
    return a[0]+avg, d-avg


def _summarize(r, xyz, parts, modes=()):
    w = r["weights"]
    active = w[w>0]
    mean, residual = _center(xyz, w)
    weighted = active[:,None]*residual
    cov = residual.T @ weighted
    sd = np.sqrt(np.maximum(cov.diagonal(),0.))
    shake = np.array([r["jitter_nm"], r["jitter_nm"], 0.])
    for row in [*parts,*modes]:
        mu, d = _center(row["xyz_nm"],w)
        row.update(mean_nm=mu, sigma_nm=np.sqrt(active @ (d*d)),
                   variance_nm2=(d*weighted).sum(axis=0))
    points=np.zeros_like(xyz)
    points[w==0]=np.nan
    parts.append(dict(name="独立运动抖动", mean_nm=np.zeros(3), sigma_nm=shake,
                      xyz_nm=points, variance_nm2=shake**2,
                      within_variance_nm2=np.zeros(2)))
    r.update(xyz_nm=xyz, mean_nm=mean, sigma_nm=sd, cov_nm2=cov,
             combined_nm=np.hypot(sd,shake), parts=parts, modes=list(modes))
    return r


@lru_cache(maxsize=1)
def _gram():
    """单位 NA，逐轴去场内质心后的斜率内积。最高 n=14，用面积高斯求积。"""
    values = [zernike.rays(row,na=1.,samples=16) for row in np.eye(64)]
    w = values[0][2]
    g = np.asarray([pair[:2] for pair in values]).transpose(1,0,2)
    g -= zernike.sensitivity(1.)[:2,:,None]
    g[:,:3] = 0.  # 活塞和倾斜均不展宽单点
    mat = np.einsum("din,djn->dij",g*w,g)
    mat[abs(mat)<1.e-11]=0.
    return mat


def geometry(c, cancel=lambda:False):
    """满圆、均匀照明瞳，逐点几何质心及最小均方弥散焦移。"""
    p, injected, r = _base(c)
    w, na = r["weights"], float(c.get("na",.33))
    r.update(method="geometry",focus_nm=0.,na=na,
             status=["满瞳近轴" if v else "暗点 · 不计入" for v in w])
    common = np.zeros_like(injected)
    if c.get("aberration_on",True):
        common[:] = c.get("coeff", np.zeros(64))
    trace = np.zeros_like(injected)
    if slit_fields.trace_enabled(c):
        for i,t in enumerate(p):
            _check(cancel)
            if w[i]:
                trace[i]=slit_fields.trace_coeff(c,t)
    _check(cancel)
    drift = p[:,None]*np.array([c.get(key,0.) for key in ("drift_x","drift_y","scan_tilt")])
    sens = zernike.sensitivity(na)
    # xyz() 的 Z 是消除弥散应施加的补偿量。离焦以其相反数计入。
    sens[2] *= -1
    ramp = np.zeros_like(injected)
    ramp[:,3] = drift[:,2]/sens[2,3]
    total_wave = injected+trace+ramp
    gram = _gram()/na**2
    # 各项分摊场内总方差。记录与单位离焦的内积，滑块切面无需重新追迹。
    projection = np.einsum("ni,dij->ndj",total_wave,gram)
    proj_f = gram[:,3,:]/sens[2,3]
    def term(name, a, xyz=None):
        values = a@sens.T if xyz is None else xyz.copy()
        values[w==0] = np.nan
        return dict(name=name, xyz_nm=values,
                    within_variance_nm2=np.einsum("ni,ndi,n->d",a,projection,w),
                    within_rate_nm=proj_f @ (w @ a))
    parts=[term("设定焦面",np.zeros_like(injected)),term("公共波像差",common),
           term("狭缝波像差增量",injected-common),term("镜姿追迹增量",trace),
           term("扫描平移与轴向斜率",ramp,drift)]
    modes=[]
    for j in np.flatnonzero(np.any(injected!=0,axis=0)):
        a = injected[:,j]
        values=a[:,None]*sens[:,j]
        values[w==0]=np.nan
        modes.append(dict(name=f"Z{j+1}",xyz_nm=values,coeff_nm=a.copy(),
                          within_variance_nm2=(w*a)@projection[:,:,j],
                          within_rate_nm=proj_f[:,j]*(w@a)))
    xyz = (injected+trace) @ sens.T + drift
    xyz[w==0] = np.nan
    r["best_nm"]=-xyz[:,2].copy()
    r["notes"].append("均匀满圆瞳近轴估算。镜姿追迹按实际开关单列。Z 项拆分只含公共和各点注入值，已在上表统计，请勿重复累加。")
    r["notes"].append("公共偏移可以改变平均位置而不产生点间虚化。像散等也可展宽单场光斑而不移动质心。请用衍射复算查看实际照明、镀膜与版图的影响。")
    _summarize(r,xyz,parts,modes)
    r["within_base_nm2"]=sum(row["within_variance_nm2"] for row in parts)
    r["within_rate_nm"]=sum(row["within_rate_nm"] for row in parts[:-1])
    return at_focus(r,float(c.get("focus",0.)))


def at_focus(report,focus):
    """仅几何法可按轴向位移重标。返回新快照，不累积浮点误差。"""
    f = float(focus)
    if report["method"]!="geometry" or not np.isfinite(f):
        raise ValueError("仅几何诊断支持重设有限焦面。")
    r = dict(report,focus_nm=f,xyz_nm=report["xyz_nm"].copy(),mean_nm=report["mean_nm"].copy())
    r["xyz_nm"][:,2]=f-r["best_nm"]
    w=r["weights"]
    r["mean_nm"][2] = f - w[w>0]@r["best_nm"][w>0]
    def update(row):
        if "within_rate_nm" not in row:
            return dict(row)
        base = row.get("within_zero_nm2",row["within_variance_nm2"])
        return dict(row,within_zero_nm2=base,within_variance_nm2=base+f*row["within_rate_nm"])
    r["modes"]=[update(row) for row in report["modes"]]
    r["parts"]=[update(row) for row in report["parts"]]
    defocus=np.array([0.,0.,f])
    shift = np.broadcast_to(defocus,r["xyz_nm"].shape).copy()
    shift[w==0]=np.nan
    d2=(f*r["na"]/2)**2
    r["parts"][0].update(xyz_nm=shift,mean_nm=defocus,within_variance_nm2=f*r["within_rate_nm"]+d2)
    var = r["within_base_nm2"]+2*f*r["within_rate_nm"]+d2
    r["within_nm"]=np.sqrt(np.maximum(var,0.))
    r["spot_nm"]=np.hypot(r["within_nm"],r["combined_nm"][:2])
    return r


def brief(report):
    def number(x):
        return ("0" if abs(x)<1.e-11 else f"{x:.4g}") if np.isfinite(x) else "—"
    mu,s=report["mean_nm"],report["sigma_nm"]
    return ("平均偏移 X/Y 与离焦 Z " + " / ".join(map(number,mu))+
            " nm · 点间 σX/Y/Z "+" / ".join(map(number,s))+
            f" nm · 点间水平 {number(np.hypot(*s[:2]))} nm"
            f" · 含抖动水平 {number(np.hypot(*report['combined_nm'][:2]))} nm")


def analyze(c,mask,focus,span,steps,original=None,*,progress,cancel):
    from .slit_optical import calculate
    return calculate(c,mask,focus,span,steps,progress,cancel,original)
