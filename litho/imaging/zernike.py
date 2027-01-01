"""晶圆侧 nm。满圆瞳、单位 RMS Fringe。场增量加到公共系数上。"""
import numpy as np
import litho.imaging.slit_profile as slit_profile
from scipy.special import eval_jacobi
from scipy.optimize import lsq_linear

MODES = tuple((2*g-k, m) for g in range(8) for k in range(g,-1,-1)
              for m in ((k,-k) if k else (0,)))
NORM = np.sqrt([(n+1)*(2 if m else 1) for n,m in MODES])


def _array(a, shape=None):
    a = np.asarray(a, dtype=float)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f"需要有限数值，期望形状 {shape}")
    return a


def _positive(v):
    v = float(v)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("波长、孔径和尺度必须为有限正数")
    return v


def wave(rho, theta, coeff):
    """角度为弧度。瞳外返回零，振幅遮罩由调用方处理。"""
    a = _array(coeff,(64,))
    r,t = np.broadcast_arrays(np.asarray(rho,float), np.asarray(theta,float))
    out = np.zeros_like(r)
    if not a.any():
        return out
    use = (r>=0) & (r<=1+1e-14)
    r,t = r[use],t[use]
    u = 2*r*r-1
    w = np.zeros_like(r)
    for i in np.flatnonzero(a):
        n,m = MODES[i]
        k = abs(m)
        b = eval_jacobi((n-k)//2,0,k,u)
        if k:
            b *= r**k * (np.cos(k*t) if m>0 else np.sin(k*t))
        w += a[i]*NORM[i]*b
    out[use] = w
    return out


def resample(rows, count):
    """按等宽小区中心插值，端点常值延拓。"""
    rows = _array(rows)
    if rows.ndim != 2 or not len(rows):
        raise ValueError("需要非空二维数组")
    if len(rows)==count:
        return rows.copy()
    p = (np.arange(count)+.5)*len(rows)/count-.5
    return np.column_stack([np.interp(p,np.arange(len(v)),v) for v in rows.T])


def fields(c):
    scan = c.get("scan_on",True)
    n = c.get("scan_count",5) if scan else 1
    if not isinstance(n,(int,np.integer)) or not 1<=n<=4096:
        raise ValueError("扫描点数须为 1 至 4096 的整数")
    y = (2*np.arange(n)+1-n)/n
    profile = c.get("profile","gauss") if scan else "flat"
    if scan and c.get('slit_map_on'):
        col = c.get('slit_column', 7)
        if type(col) is not int or not 1 <= col <= 13:
            raise ValueError('曝光列号须为 1 至 13 的整数。')
        w = slit_profile.validate_map(c.get('slit_map'), n)[:, col-1]
        w = w/w.max()
    elif profile=="custom":
        w = _array(c.get("weights",[]),(n,))
        if np.min(w)<0 or np.max(w)<=0:
            raise ValueError("扫描权重须非负且至少一项为正")
        w = w/w.max()
    elif profile=="gauss":
        w = np.exp(-2*y*y)
    elif profile=="trap":
        w = np.minimum(1,2-2*abs(y))
    elif profile=="flat":
        w = np.ones(n)
    else:
        raise ValueError("未知扫描权重类型")
    a = np.zeros((n,64))
    if c.get("aberration_on",True):
        a += _array(c.get("coeff",[0]*64),(64,))
        rows = c.get("field_coeff",[])
        if len(rows):
            a += resample(_array(rows,(len(rows),64)),n)
        _array(a)
    return list(zip(y.tolist(),(w/w.sum()).tolist(),a.tolist()))


def sensitivity(na=.33):
    """满瞳平均斜率与近轴最小均方弥散所需的晶圆焦移（向物镜为正）。

    纯 Z4 时等效离焦为 f + 4√3 Z4/NA²，第三行给出使其归零的 f。
    """
    na = _positive(na)
    m = np.array([m for _,m in MODES])
    s = np.array([(m==1)/na,(m==-1)/na,-4*(m==0)/na**2])*NORM
    s[:,0] = 0
    return s


def xyz(coeff,na=.33):
    return sensitivity(na) @ _array(coeff,(64,))


def inverse(target,na=.33,last=4):
    """仅 Z2–Z4 时唯一，扩展到 Zlast 时给出最小 RMS 等效解。"""
    if not 4<=last<=64:
        raise ValueError("末项须在 Z4 至 Z64")
    a = np.zeros(64)
    a[1:last] = np.linalg.lstsq(sensitivity(na)[:,1:last],_array(target,(3,)),rcond=None)[0]
    return a


def rays(coeff,na=.33,focus=0.,samples=24):
    """径向高斯求积、角向等距。返回落点 X、Y 和面积权重。"""
    na = _positive(na)
    a = _array(coeff,(64,))
    if samples<16:
        raise ValueError("径向求积至少 16 点")
    u,w = np.polynomial.legendre.leggauss(samples)
    t = np.arange(4*samples)*np.pi/(2*samples)
    z = np.sqrt((1+u[:,None])/2)*np.exp(1j*t)
    grad = float(_array(focus,()))*na*z
    for i in np.flatnonzero(a):
        n,m = MODES[i]
        k = abs(m)
        j = (n-k)//2
        b = eval_jacobi(j,0,k,u[:,None])
        p = z**k
        d = k*z**(k-1) if k else 0j
        part = np.real if m>=0 else np.imag
        g = b*(part(d)+1j*part(1j*d))
        if j:
            g = g + 2*(j+k+1)*eval_jacobi(j-1,1,k+1,u[:,None])*part(p)*z
        grad += a[i]*NORM[i]*g/na
    return grad.real.ravel(),grad.imag.ravel(),np.repeat(w/(2*len(t)),len(t))


def psf(coeff,na=.33,wavelength=13.5,focus=0.,n=256,shift=(0.,0.)):
    """标量方向余弦周期 FFT，返回能量和为 1 的图与像素间距。"""
    na,wl = _positive(na),_positive(wavelength)
    if not isinstance(n,(int,np.integer)) or not 32<=n<=4096:
        raise ValueError("FFT 边长须为 32 至 4096 的整数")
    a = _array(coeff,(64,)).copy()
    a[0] = 0
    radius = n/6
    h = int(radius)
    y,x = np.mgrid[-h:h+1,-h:h+1]
    r = np.hypot(x,y)/radius
    if na>1:
        raise ValueError("真空标量模型要求 NA ≤ 1")
    a[1:3] += _array(shift,(2,))*na/2
    t = (na*r)**2
    defocus = t/(1+np.sqrt(np.maximum(0,1-t)))
    opd = wave(r,np.arctan2(y,x),a)+float(_array(focus,()))*defocus
    cycles = opd/wl - (x+y)*(.5 if n%2==0 else 0)/n
    pupil = np.zeros((n,n),complex)
    sl = slice(n//2-h,n//2+h+1)
    pupil[sl,sl] = (r<=1)*np.exp(2j*np.pi*cycles)
    im = abs(np.fft.fftshift(np.fft.fft2(pupil)))**2
    return im/im.sum(),wl*radius/(na*n)


# 网页六镜教学足迹，非设备参数。仅保留 X 倾斜和轴对称弯曲。
S = np.array([.44,.72,.76,.50,.53,.65])
D = np.array([-.46,-.1,.04,.30,-.32,.08])


def mirror(h, controls):
    t,b = _array(controls,(6,2)).T
    a = np.zeros(64)
    a[1] = S @ (t+2*b*h*D)
    a[3] = (S*S) @ b/np.sqrt(3)
    return a


def optimize_arc(coords, rows, weights=None, limit=1., active=range(6)):
    """按场坐标 H 拟合公共镜控量，最小化加权去活塞 RMS。"""
    h = _array(coords,(len(rows),))
    a = _array(rows,(len(rows),64))
    w = np.ones(len(h)) if weights is None else _array(weights,h.shape)
    if not len(h) or np.min(w)<0 or w.max()<=0:
        raise ValueError("请提供有效场权重")
    q = np.sqrt(w/w.max())[:,None]
    design = np.zeros((len(h),2,6,2))
    design[:,0,:,0] = S
    design[:,0,:,1] = 2*h[:,None]*S*D
    design[:,1,:,1] = S*S/np.sqrt(3)
    idx = list(active)
    if not idx or len(set(idx))!=len(idx) or min(idx)<0 or max(idx)>5:
        raise ValueError("镜号索引须为互异的 0 至 5")
    mat = design[:,:,idx,:].reshape(len(h),2,-1)
    lim = _positive(limit)
    result = lsq_linear((mat*q[:,:,None]).reshape(2*len(h),-1),
                        (-a[:,[1,3]]*q).ravel(),bounds=(-lim,lim),method="bvls")
    if not result.success:
        raise ValueError("镜面拟合未收敛")
    ctrl = np.zeros((6,2))
    ctrl[idx] = result.x.reshape(-1,2)
    return ctrl,a+np.array([mirror(v,ctrl) for v in h])


def arc_weights(c):
    """Per-column dose fractions over the full slit, ordered Y by X."""
    n = c.get('scan_count', 5)
    if c.get('slit_map_on'):
        a = slit_profile.validate_map(c.get('slit_map'), n)
        w = a/a.max(axis=0)
        return w/w.sum(axis=0)
    w = [item[1] for item in fields(dict(c,scan_on=True,aberration_on=False))]
    return np.broadcast_to(np.asarray(w)[:,None], (n,13))


def arc_grid(c, controls=None):
    """网页弧缝半径 32 mm，返回晶圆 nm 坐标和每点系数。

    可选 arc_delta 为 (扫描点数,13,64) 的外部增量。缺省沿列复制，
    不引入任何虚构的横向场差。H 取扫描方向局部位置。
    """
    fs = fields(dict(c,scan_on=True,aberration_on=True))
    h,w,a = map(np.asarray,zip(*fs))
    x = np.arange(-12,13,2)*1.e6
    y = 32.e6-np.sqrt((32.e6)**2-x*x)+_positive(c.get("slit_width",2.5))*5e5*h[:,None]
    grid = np.broadcast_to(a[:,None,:],(len(h),13,64)).copy()
    if c.get("arc_delta") is not None:
        grid += _array(c["arc_delta"],grid.shape)
    if controls is not None:
        grid += np.array([mirror(v,controls) for v in h])[:,None,:]
    return np.broadcast_to(x,y.shape),y,h,w,grid

