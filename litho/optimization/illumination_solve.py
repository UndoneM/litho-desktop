"""Free-source proposals on the two web pupil lattices.

Each candidate is re-evaluated by the caller with the full exposure model.
Coordinates refer to the source, not to the image-side pupil transmission.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as ndi

import litho.imaging.source as source
import litho.imaging.resist as resist


def basis(mode):
    if mode == "grid":
        y,x = np.mgrid[-9:10,-9:10]
        return np.column_stack((x.ravel(),y.ravel()))[(x*x+y*y<=81).ravel()]/9
    if mode == "annulus":
        return source.facets()[:,:2]
    raise ValueError("未知自由照明搜索范围")


def weights_on(xy, points):
    """Assign warm-start energy to its closest allowed direction."""
    indices=cKDTree(xy).query(points[:,:2])[1]
    w=np.bincount(indices,weights=points[:,2],minlength=len(xy))
    return w/w.sum()


def rows(xy,w):
    positive=w>0
    return np.column_stack((xy[positive],w[positive]/w[positive].sum()))


def start(c,xy):
    seed=c.get("smo_seed","uniform")
    if seed not in ("preset","uniform"):
        raise ValueError("起始照明设置无效")
    if seed=="preset":
        raw=np.asarray(c.get("source_points",[]),float) if c.get("source")=="custom" else None
        if raw is None or (raw.size and not (raw.ndim==2 and raw.shape[1]==3 and np.all(raw[:,2]==0))):
            return rows(xy,weights_on(xy,source.samples(c)))
    return rows(xy,np.ones(len(xy)))


def simplex(v):
    ordered=np.sort(v)[::-1]
    bias=(np.cumsum(ordered)-1)/np.arange(1,len(v)+1)
    w=np.maximum(v-bias[np.flatnonzero(ordered>bias)[-1]],0)
    return w/w.sum()


def _training_pixels(goal,roi,px,budget=6144):
    # Stratify by boundary and interior. Multiplicity weights preserve area.
    inside=np.zeros_like(goal,dtype=bool)
    inside[roi]=True
    edge=np.zeros_like(inside)
    corners=np.zeros_like(edge)
    for dy in (-1,1):
        row=np.roll(goal,dy,0)
        edge|=row!=goal
        for dx in (-1,1):
            edge|=np.roll(goal,dx,1)!=goal
            corners|=goal & ~row & ~np.roll(goal|row,dx,1)
    penalty=np.where(edge,2.,1.)
    if corners.any():
        r=min(len(goal),int(np.ceil(8/px)))
        # Periodic neighbourhood of convex corners, only up to 8 nm.
        wide=np.pad(~corners,r,mode="wrap")
        near=ndi.distance_transform_edt(wide)[r:r+len(goal),r:r+len(goal)]*px<=8
        penalty[near]=4
    if inside.sum()<=budget:
        ii=np.flatnonzero(inside)
        return ii,penalty.ravel()[ii]
    idx=[];values=[]
    rng=np.random.default_rng(73)
    for group,cap in ((edge,budget//3),(~edge,budget-budget//3)):
        members=np.flatnonzero(inside & group)
        if not members.size:continue
        subset=members if len(members)<=cap else np.sort(rng.choice(members,cap,replace=False))
        idx.append(subset)
        values.append(penalty.ravel()[subset]*(len(members)/len(subset)))
    return np.concatenate(idx),np.concatenate(values)


def _objective(w,A,transmission,target,penalty,levels):
    # Optics normalizes the intensity by full-clear throughput. Its derivative
    # must also be taken when apodization or a measured pupil map is active.
    denom=float(w@transmission)
    if denom<=1e-14:return np.inf,None
    image=np.einsum("i,ij->j",w,A)/denom
    grad=np.zeros_like(image)
    loss=0.
    for factor in levels:
        delta=image*factor-1
        err=np.where(target,np.minimum(delta-.01,0.),np.maximum(delta+.01,0.))
        e=penalty*err
        loss+=.5*np.sum(e*err)
        grad+=e*factor
    g=(np.einsum("ij,j->i",A,grad)-transmission*np.sum(image*grad))/denom
    return float(loss),g


def proposals(c,xy,points,mask,goal,roi,make,focuses,doses,check,log):
    check()
    if not np.ptp(mask):return
    px=c.get("size",256)/len(mask)
    ii,importance=_training_pixels(goal,roi,px)
    check()
    engine=make(mask,rows(xy,np.ones(len(xy))))
    transmit=engine._amp(*xy.T)**2/engine.clear
    valid=transmit>0
    w=weights_on(xy,points)
    if not np.any(w[valid]):raise ValueError("起始照明方向没有有效透射")
    # Each row has the same clear-field normalization. Never normalize
    # each direction independently, especially near a pupil stop.
    A=np.empty((len(xy),len(focuses)*len(ii)))
    threshold=c.get("threshold",12)
    # Each direction includes full-resolution synthesis and development.
    interval=1 if len(mask)>=2048 else 4 if len(mask)>=1024 else 32
    for j,z in enumerate(focuses):
        col=slice(j*len(ii),(j+1)*len(ii))
        for k in range(len(xy)):
            check()
            image=engine._expand(engine._power(k,z))
            check()
            A[k,col]=resist.develop(c,image,1.)["latent"].ravel()[ii]
            check()
            if k%interval==0 or k+1==len(xy):
                log(f"逐方向曝光 · 焦面 {j+1}/{len(focuses)} · 方向 {k+1}/{len(xy)}")
    target=np.tile(goal.ravel()[ii],len(focuses))
    importance=np.tile(importance,len(focuses))
    importance/=importance.sum()*len(doses)
    levels=np.asarray(doses)/threshold
    steps=int(c.get("smo_steps",60))
    if not 1<=steps<=300:raise ValueError("光源内迭代次数应在 1 到 300 之间")
    current=w.copy()
    value,g=_objective(w,A,transmit,target,importance,levels)
    rate=1.
    log(f"投影梯度 · 每焦面 {len(ii)} 个拟合像素 · 初始损失 {value:.6g}")
    for step in range(steps):
        check()
        for attempt in range(30):
            trial=simplex(w-rate*g)
            slope=float((trial-w)@g)
            if slope>=-1e-15:break
            next_value,ng=_objective(trial,A,transmit,target,importance,levels)
            if next_value<=value+.1*slope:
                w,g,value=trial,ng,next_value
                rate*=1.6
                break
            rate*=.5
        else:break
        if slope>=-1e-15:break
        if step%10==9 or step+1==steps:
            log(f"投影梯度 {step+1}/{steps} · 损失 {value:.6g} · {np.count_nonzero(w)} 个正权方向")
    if np.allclose(current,w,atol=1e-13,rtol=0):return
    for alpha in (1.,.75,.5,.25,.1,.03):
        check()
        yield f"自由照明 {alpha:.0%}",rows(xy,alpha*w+(1-alpha)*current)
