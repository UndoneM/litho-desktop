"""逐点衍射复算。只保留小型统计量，不保留每个场和每个步骤的光强栈。"""
import numpy as np

from . import focus_drift, optics, slit_fields, source, zernike
from . import slit_metrology as metrology


def _symmetric_source(c):
    beams = source.samples(c)
    # 已经中心对称的照明保留原积分顺序。
    from collections import Counter
    points=Counter(map(tuple, np.round(beams,13)))
    if all(points[-x,-y,w]==count for (x,y,w),count in points.items()):
        return {}
    return dict(source="custom",source_points=np.vstack((beams,beams*[-1.,-1.,1.])).tolist())


def _recipe(c):
    """顺序差分。投影膜系最后加入，使该项与关闭投影镀膜的对照严格同条件。"""
    measured=focus_drift.measured_pupil(c)
    base=dict(c,polarization="scalar",jones_on=False,jones_map=[],source_jones=[],
              em_on=False,tmm_on=False,mask3d_on=False,trace_on=False,
              aberration_on=False,apo_on=False,pupil_on=False,jitter_on=False,
              edge_roughness_on=False,defect_on=False,flare_on=False,oob_on=False,
              drift_x=0.,drift_y=0.,scan_tilt=0.,field_coeff=[],coeff=[0.]*64)
    symmetric=_symmetric_source(c)
    base.update(symmetric)
    stages=[("参考光路与焦面",base)]
    def add(label, **updates):
        stages.append((label,dict(stages[-1][1],**updates)))

    if symmetric:
        add("照明不对称",source=c["source"],source_points=c.get("source_points",[]))
    pol=c.get("polarization","scalar")
    if pol=="scalar" and (c.get("em_on") or c.get("jones_on") or c.get("tmm_on")):
        pol="unpolarized"
    if pol!="scalar" or c.get("jones_on"):
        add("矢量传播与偏振",polarization=pol,jones_on=c.get("jones_on",False),
            source_jones=c.get("source_jones",[]))
    if c.get("edge_roughness_on"):
        add("掩模边缘粗糙度",edge_roughness_on=True)
    if c.get("em_on"):
        add("掩模 RCWA",em_on=True)
    elif c.get("mask3d_on",True):
        add("掩模几何阴影",mask3d_on=True)
    if c.get("defect_on"):
        add("掩模膜内缺陷",defect_on=True)
    if c.get("apo_on",True):
        add("切趾",apo_on=True)
    if c.get("pupil_on",True) and c.get("pupil_map") is not None and len(c["pupil_map"]):
        add("实测瞳振幅",pupil_on=True)
    if c.get("aberration_on",True):
        if np.any(c.get("coeff",[])):
            add("公共波像差",aberration_on=True,coeff=c["coeff"])
        if np.any(c.get("field_coeff",[])):
            add("狭缝波像差增量",aberration_on=True,field_coeff=c["field_coeff"])
    if slit_fields.trace_enabled(c):
        add("镜姿追迹增量",trace_on=True)
    if c.get("drift_x") or c.get("drift_y"):
        add("扫描平移",drift_x=c.get("drift_x",0.),drift_y=c.get("drift_y",0.))
    if c.get("scan_tilt"):
        add("扫描轴向斜率",scan_tilt=c["scan_tilt"])
    if c.get("jitter_on",True) and c.get("jitter",0.):
        add("抖动卷积对配准的影响",jitter_on=True)
    if c.get("flare_on",True):
        add("杂散光",flare_on=True)
    if c.get("oob_on",True):
        add("带外背景",oob_on=True)
    if measured:
        add("实测 Jones 瞳",jones_map=c["jones_map"])
    elif c.get("tmm_on"):
        add("六镜投影镀膜",tmm_on=True)
    return stages


def _periods(ref):
    """按可观测的非零谐波最大公约数判断轴向纯平移的等价周期。"""
    spec=ref.conjugate
    if spec is None:
        return np.full(2,np.nan)
    periods=[]
    for axis in (0,1):
        # reference grid is a real FFT with only positive horizontal frequencies.
        power=sum(np.einsum("ij,ij->"+"ji"[axis],v,v,dtype=float) for v in (spec.real,spec.imag))
        bins=np.flatnonzero(power>power.max()*1.e-12)
        if axis==1:
            bins=np.minimum(bins,ref.n-bins)
        k=int(np.gcd.reduce(bins,initial=0))
        periods.append(ref.n*ref.pitch/k if k else np.nan)
    return np.asarray(periods)


def _hint(c):
    """仅用于在相同的周期峰间选支，不取代所测位移。"""
    p=c["_slit_field_pos"]
    a=np.asarray(c["coeff"] if c["aberration_on"] else np.zeros(64))
    a=a+slit_fields.trace_coeff(c,p)
    return a[1:3]*2/c.get("na",.33)+p*np.array([c["drift_x"],c["drift_y"]])


def _groups(cfg,weights):
    """同阶段只合并完全等价的光学场，保留原权重和散点行号。"""
    rows = zernike.fields(cfg)
    grouped={}
    resolved=slit_fields.field_resolved(cfg)
    for k in np.flatnonzero(weights>0):
        p,_,a=rows[k]
        key=(tuple(a[1:]),p if resolved or slit_fields.trace_enabled(cfg) or any(
            cfg[name] for name in ("drift_x","drift_y","scan_tilt")) else None)
        grouped.setdefault(key,[]).append(int(k))
    return list(grouped.values())


def _run_one(single,mask,focus,axis,ref,periods,tick,cancel):
    engine=optics.Optics(single,mask,cancel=cancel)
    hint=_hint(single)
    template=metrology.aligned_template(ref,hint)
    scores=[]
    polarity=[]
    for j,z in enumerate(axis):
        tick(j)
        image=engine.image(float(z))
        scores.append(metrology.sharpness(image))
        polarity.append(np.einsum("ij,ij->",template,image,dtype=float) if template is not None else 0.)
        del image
    # 锐度是平方量，反相图案也可能有高峰。只接受与已知平移后参考图同极性的峰。
    polarity=np.asarray(polarity)
    valid=polarity>max(0.,polarity.max()*1e-9)
    signed=np.where(valid,scores,-np.asarray(scores))
    best,status=metrology.best_focus(axis,signed)
    if not valid.any():
        best,status=np.nan,"参考无纹理或扫焦范围内无同相峰"
    if not np.isfinite(best) and "不唯一" in status:
        # 对称峰恰好落在两个相邻采样点之间时补一个中点，再判别唯一性。
        peaks=np.flatnonzero(np.isclose(signed,max(signed),rtol=1e-12,atol=0))
        if len(peaks)==2 and peaks[1]==peaks[0]+1:
            middle=float(np.mean(axis[peaks]))
            at_mid=engine.image(middle)
            if np.einsum("ij,ij->",template,at_mid,dtype=float)>0:
                score=metrology.sharpness(at_mid)
                best,status=metrology.best_focus(np.r_[axis,middle],np.r_[signed,score])
    if np.isfinite(best):
        k=int(signed.argmax())
        if not valid[k-1:k+2].all():
            best,status=np.nan,"峰值邻域反相，需加密扫焦"
        else:
            peaks=(valid[1:-1]&valid[:-2]&valid[2:]&
                   (signed[1:-1]>signed[:-2])&(signed[1:-1]>=signed[2:]))
            if np.count_nonzero(peaks)>1:
                status+=" · 多个同相峰，已取最高峰"
            if not valid.all():
                status+=" · 已排除反相"
    im=engine.image(focus)
    xy=metrology.offset_nm(ref,im,origin_nm=hint)
    if template is not None and np.einsum("ij,ij->",template,im,dtype=float)<=0:
        xy[:]=np.nan
        status+=" · 当前图案反相或无相关"
    for j,ax in enumerate("XY"):
        if not np.isfinite(xy[j]):
            status+=" · "+ax+" 无法配准"
        elif np.isfinite(periods[j]):
            cycles=np.rint((hint[j]-xy[j])/periods[j])
            xy[j]+=cycles*periods[j]
            if cycles or abs(hint[j])>periods[j]/2:
                status+=" · "+ax+" 已按倾斜和扫描量选取等价周期"
            if abs(xy[j]-hint[j])>.42*periods[j]:
                status+=" · "+ax+" 接近半周期，请检查配准"
    em=engine.electromagnetic
    failed=bool(em and em.em and any(v["failed"] for v in em.reports.values()))
    return np.r_[xy,focus-best],status,im,failed,scores,best,valid



def calculate(c,mask,focus,span,steps,progress,cancel,original=None):
    from .slit_budget import _base, _check, _summarize
    _check(cancel)
    if not (np.isfinite(focus) and np.isfinite(span) and span>0 and int(steps)==steps
            and 3<=steps<=81 and int(steps)%2==1):
        raise ValueError("请选择有限焦面、正扫焦半宽和 3 到 81 的奇数采样点数。")
    axis=np.linspace(-span,span,int(steps))
    _,_,r=_base(c)
    w=r["weights"]
    r.update(method="optical",focus_nm=float(focus),span_nm=float(span),steps=int(steps),
             scan_axis_nm=axis,sharpness=np.full((len(w),len(axis)),np.nan),
             in_phase=np.zeros((len(w),len(axis)),bool),
             status=["暗点 · 不计入"]*len(w),best_nm=np.full(len(w),np.nan))
    stages=_recipe(c)
    progress(0.,"准备同版图的对称照明参考像")
    ref_cfg=dict(stages[0][1],scan_on=False)
    ref=metrology.make_reference(optics.Optics(ref_cfg,mask,cancel=cancel).image(0.),c.get("size",256.))
    periods=r["period_nm"]=_periods(ref)
    groups=[_groups(cfg,w) for _,cfg in stages]
    total=sum(map(len,groups))*len(axis)
    parts=[]
    done=0
    previous=np.zeros((len(w),3))
    previous[w==0]=np.nan
    combined=np.zeros_like(mask,dtype=float)
    centroid=np.full((len(w),2),np.nan)
    raw_center=None
    any_failure=False
    missed=[]
    for s,((title,cfg),sets) in enumerate(zip(stages,groups)):
        measured=np.full_like(previous,np.nan)
        last=s==len(stages)-1
        for ids in sets:
            k=ids[0]
            single=slit_fields.field_config(cfg,k)
            def tick(j):
                _check(cancel)
                if j==0 or (done+j)%max(1,total//200)==0:
                    progress((done+j)/total,f"逐点衍射 · {s+1}/{len(stages)} {title} · 缝内第 {k+1} 点 · 焦面 {j+1}/{len(axis)}")
            try:
                q,note,im,failed,scores,best,valid=_run_one(single,mask,focus,axis,ref,periods,tick,cancel)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                if last:
                    raise
                missed.append(f"{title} 第 {k+1} 点无法计量，{exc}")
                done+=len(axis)
                continue
            measured[ids]=q
            any_failure |= failed
            if last or s==len(stages)-2:
                centroid[ids]=focus_drift.centroid_nm(im,c.get("size",256.))
            if last:
                combined+=float(w[ids].sum())*im
                r["best_nm"][ids]=best
                r["sharpness"][ids]=scores
                r["in_phase"][ids]=valid
                for k0 in ids:
                    r["status"][k0]=note
            del im
            done+=len(axis)
        # 缺测值仅影响对应方向和相邻差分项，不能用零代替。
        parts.append(dict(name=title,xyz_nm=measured-previous))
        if s==len(stages)-2:
            raw_center=centroid.copy()
        previous=measured
    _check(cancel)
    if original is None:
        original=optics.Optics(c,mask,cancel=cancel).image(focus)
    if original.shape!=combined.shape:
        raise ValueError("原始空中像与复算网格不一致。")
    diff=float(np.max(abs(combined-original)))
    r["reconstruction_error"]=diff
    r["field_centroids_nm"]=centroid
    r["integrated_centroid_nm"]=focus_drift.centroid_nm(combined,c.get("size",256.))
    if raw_center is not None and stages[-1][0]=="六镜投影镀膜":
        delta=centroid-raw_center
        r["coating_centroid_delta_nm"]=delta
        dy=w[w>0]@delta[w>0,1]
        if np.isfinite(dy):
            r["notes"].append(f"仅开关投影镀膜，逐点空中像重心的加权 Y 变化为 {dy:+.5g} nm。"
                              "重心受亮度及形变影响，与整幅图案的配准位移可以不同。")
    if diff>1e-7*max(1.,float(np.max(abs(original)))):
        raise ValueError(f"逐点重组与原空中像不符，最大绝对差 {diff:.3g}。请核对焦面与参数。")
    r["notes"].append(f"原权重重组与本次积分空中像的最大光强绝对差 {diff:.3g}。逐点按曝光权重统计，不额外乘一次镀膜透过率。")
    r["notes"].append("XY 表示图案的等效刚性平移。图案变形、失焦反相或周期重复可能改变配准峰。它只估计本层对套刻的影响。")
    if np.any(periods<c.get("size",256.)*.99999):
        r["notes"].append("检测到重复图形。等价周期峰按 Z2、Z3 与已知扫描平移就近选取，不能通过图像独立判别整周期误差。")
    if any("多个同相峰" in note for note in r["status"]):
        r["notes"].insert(0,"多个焦面附近存在清晰度峰，请在目标范围内加密复核。")
    if any_failure:
        r["notes"].insert(0,"部分 RCWA 响应尚未确认收敛。建议增阶后复核。")
    if not np.isfinite(previous[w>0]).all():
        r["notes"].insert(0,"部分正权点缺测，相关轴的汇总留空。请看逐点状态，遇扫焦边界可增大半宽。")
    elif any(not np.isfinite(p["xyz_nm"][w>0]).all() for p in parts):
        r["notes"].insert(0,"中间对照有不可辨分量，对应分项留空。总量取自完整模型。")
    if missed:
        r["notes"].extend(missed[:3])
    r["notes"].append("按已知 Z2、Z3 与扫描量预对齐，排除与参考图反相的样本。清晰度为周期梯度能量除以光强平方和。逐点最佳焦面取同相峰插值，与按显影线宽优化的焦面可以不同。")
    r["notes"].append("抖动有两种读数。卷积行是模糊后图案配准和清晰度的变化。独立运动行是已知随机平移宽度，仅合入一次。")
    progress(1.,"完成逐点衍射和分项核对")
    return _summarize(r,previous,parts)
