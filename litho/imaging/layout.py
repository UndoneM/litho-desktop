"""晶圆侧二值振幅版图。中心点采样，无抗锯齿，亚像素图形可能消失。
layout 为矢量列表，或 {"shapes":列表,"ink":pack_ink(...)返回值}。
矩形 [x,y,w,h]，可追加 ellipse、triangle；多边形 {"points":[[x,y],...]}。
位图按物理尺寸保留，超出视场裁切；所有图元取并集。
"""
import base64
import math
import numpy as np


def number(value, positive=False):
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("版图参数需为有限数值") from None
    if not math.isfinite(x) or (positive and x <= 0):
        raise ValueError("尺寸必须为正，坐标必须有限")
    return x


def integer(value, limit):
    x = number(value, True)
    if x > limit or not x.is_integer():
        raise ValueError(f"需要 1 至 {limit} 的整数")
    return int(x)


def grid(c):
    n = integer(c.get("n", 256), 4096)
    size = number(c.get("size", 256), True)
    if size / n == 0:
        raise ValueError("视场太小")
    return (np.arange(n) - (n - 1)/2) * (size/n), size


def pack_ink(bits, size):
    bits = np.asarray(bits, bool)
    n = len(bits)
    if bits.shape != (n, n):
        raise ValueError("位图需为方阵")
    return dict(n=integer(n, 4096), size=number(size, True),
                data=base64.b64encode(np.packbits(bits)).decode("ascii"))


def unpack_ink(layer, axis):
    out = np.zeros((len(axis), len(axis)), bool)
    if layer is None:
        return out
    try:
        m = integer(layer["n"], 4096)
        size = number(layer["size"], True)
        data = layer["data"]
        length = (m*m+7)//8
        if len(data) != 4*((length+2)//3):
            raise ValueError
        raw = base64.b64decode(data, validate=True)
        if len(raw) != length:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("位图层格式错误") from None
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), count=m*m).reshape(m,m)
    valid = np.flatnonzero((axis >= -size/2) & (axis < size/2))
    idx = np.floor((axis[valid]/size + .5)*m).astype(int).clip(0,m-1)
    out[np.ix_(valid, valid)] = bits[np.ix_(idx, idx)]
    return out


def ink_span(layer):
    """覆盖原始非空像素外沿的最小居中边长，预览可能漏掉细线。"""
    axis,size = grid(layer)
    bits = unpack_ink(layer,axis)
    span = 0
    for dim in (0,1):
        indices = np.flatnonzero(bits.any(axis=dim))
        if len(indices):
            span = max(span,len(axis)-2*indices[0],2*(indices[-1]+1)-len(axis))
    return size * int(span) / len(axis)


def normalize(row):
    if isinstance(row, dict):
        pts = row.get("points")
        if not isinstance(pts, (tuple,list)) or not 3 <= len(pts) <= 4096:
            raise ValueError("多边形需 3 至 4096 个顶点")
        if any(not isinstance(p,(tuple,list)) or len(p)!=2 for p in pts):
            raise ValueError("顶点需为 [x,y]")
        return {"points":[[number(x),number(y)] for x,y in pts]}
    if not isinstance(row,(list,tuple)) or len(row) not in (4,5):
        raise ValueError("图形需为 [中心X,中心Y,宽,高,可选类型]")
    x,y,w,h = row[:4]
    kind = row[4] if len(row)==5 else "rect"
    if kind not in ("rect","ellipse","triangle"):
        raise ValueError("未知图形类型")
    return [number(x),number(y),number(w,True),number(h,True),kind]


def layers(c, axis):
    data = c.get("layout", [])
    if isinstance(data, list):
        data = {"shapes":data}
    if not isinstance(data,dict) or not isinstance(data.get("shapes",[]),list):
        raise ValueError("自绘版图格式错误")
    return [normalize(r) for r in data.get("shapes",[])], unpack_ink(data.get("ink"),axis)


def standard(c):
    kind = c.get("pattern","HV")
    size = number(c.get("size",256),True)
    cd = number(c.get("cd",20),True)
    gap = number(c.get("gap",24))
    count = integer(c.get("count",3),4096)
    length = number(c.get("length",110),True) if kind!="dot" else cd
    if kind not in ("H","V","HV","dot") or gap < 0:
        raise ValueError("版图类型无效或间隔为负")
    span = cd*count + gap*(count-1)
    if kind=="HV" and (length > size*.45 or span > size*.46):
        raise ValueError(f"HV 超限：H 长度应 ≤ {size*.45:g} nm，V 组总宽应 ≤ {size*.46:g} nm（当前 {span:g} nm）")
    if max(span,length)>size:
        raise ValueError("图案超出视场，请增大边长或缩小图案")
    centers = [(i-(count-1)/2)*(cd+gap) for i in range(count)]
    if kind=="dot":
        if count>256:
            raise ValueError("圆点阵列每边最多 256 个")
        return [[x,y,cd,cd,"ellipse"] for y in centers for x in centers]
    shift = size/4 if kind=="HV" else 0
    rows = []
    if "H" in kind:
        rows.extend([ -shift,y,length,cd,"rect"] for y in centers)
    if "V" in kind:
        rows.extend([shift+x,0,cd,length,"rect"] for x in centers)
    return rows


def _paint_polygon(out, axis, vertices):
    pts = np.asarray(vertices)
    x,y = pts.T
    u,v = np.roll(pts,-1,axis=0).T
    lo,hi = axis.searchsorted([y.min(),y.max()])
    if lo == hi:
        return
    if hi-lo == 1:
        # 仅一行时直接配对，省去分块和交点计数。
        a = axis[lo]
        k = (y>a)!=(v>a)
        cross = x[k]+(a-y[k])/(v[k]-y[k])*(u[k]-x[k])
        for l,r in axis.searchsorted(np.sort(cross)).reshape(-1,2):
            out[lo,l:r] = 1
        return
    # 分块限制行×边的临时数组，以及奇偶填充时的行×列缓冲区。
    block = max(1, min(65536 // len(pts), 1048576 // len(axis)))
    for start in range(lo,hi,block):
        stop = min(start+block,hi)
        a = axis[start:stop,None]
        rows,k = np.nonzero((y>a)!=(v>a))
        if not len(rows):
            continue
        # 只计算相交边。保留原始边方向和除、乘次序，避免采样点处舍入改变。
        cross = x[k]+(axis[start+rows]-y[k])/(v[k]-y[k])*(u[k]-x[k])
        cols = axis.searchsorted(cross)
        if np.bincount(rows).max() == 2:
            # 闭合轮廓每行交点数为偶数，非空行此时恰有一对。
            i = start + rows[::2]
            left,right = np.sort(cols.reshape(-1,2), axis=1).T
            if (right-left).max() <= 1:
                hit = left < right
                out[i[hit],left[hit]] = 1
            else:
                for j,l,r in zip(i,left,right):
                    out[j,l:r] = 1
            continue
        # 每个交点从其左插入列开始翻转奇偶性。同列的重复交点必须逐次翻转。
        left,right = cols.min(),cols.max()
        if left < right:
            parity = np.zeros((stop-start,right-left+1), np.uint8)
            np.bitwise_xor.at(parity, (rows,cols-left), 1)
            np.bitwise_xor.accumulate(parity, axis=1, out=parity)
            out[start:stop,left:right][parity[:,:-1].view(bool)] = 1


def paint(out, axis, row):
    """矩形左闭右开、下闭上开；多边形采用奇偶填充。"""
    if isinstance(row,dict):
        # GDS 轴对齐矩形常以四点多边形输入。用原始端点切片，避免逐行求交或重算边界。
        vertices = row["points"]
        if len(vertices) == 4:
            (x0,y0),(x1,y1),(x2,y2),(x3,y3) = vertices
            if ((x0 == x1 and x2 == x3 and y0 == y3 and y1 == y2) or
                    (y0 == y1 and y2 == y3 and x0 == x3 and x1 == x2)):
                l,r = axis.searchsorted(sorted((x0,x2)))
                b,t = axis.searchsorted(sorted((y0,y2)))
                out[b:t,l:r] = 1
                return
        _paint_polygon(out, axis, vertices)
        return
    x,y,w,h,kind = row
    b,t = axis.searchsorted([y-h/2,y+h/2])
    l,r = axis.searchsorted([x-w/2,x+w/2])
    if kind != "rect":
        t = axis.searchsorted(y+h/2, side="right")
        r = axis.searchsorted(x+w/2, side="right")
    if b==t or l==r:
        return
    region = out[b:t,l:r]
    if kind=="rect":
        region[:] = 1
    else:
        dy = (axis[b:t,None]-y)/h*2
        dx = (axis[l:r]-x)/w*2
        inside = dx*dx+dy*dy <= 1 if kind=="ellipse" else abs(dx) <= (1-dy)/2
        region[inside] = 1


def raster(c):
    axis,_ = grid(c)
    if c.get("pattern","HV")=="custom":
        rows, out = layers(c,axis)
    else:
        rows = standard(c)
        out = np.zeros((len(axis),len(axis)),bool)
    for row in rows:
        paint(out,axis,row)
    return out.astype(np.float64)


def reference(c,actual):
    """Keep an immutable measurement target separate from the editable mask."""
    ref=c.get("mask_reference")
    if not ref:
        return actual,np.zeros_like(actual,dtype=bool)
    axis,side=grid(c)
    for layer in (ref["ink"],ref["sraf"]):
        if side < layer["size"] and ink_span(layer)>side:
            raise ValueError("缩小会裁切原目标或辅助层，请恢复原图幅。")
    target=unpack_ink(ref["ink"],axis)
    bars=unpack_ink(ref["sraf"],axis) & (actual>=.5)
    if not target.any():raise ValueError("原目标超出复测窗口，请恢复原图幅。")
    return target.astype(float),bars


def replay(record):
    c=record["c"]
    size=c["size"]
    ref=dict(ink=pack_ink(record["goal"]>=.5,size),sraf=pack_ink(record["sraf"],size),pattern=c["pattern"])
    return dict(c,pattern="custom",layout={"ink":pack_ink(record["mask"]>=.5,size)},mask_reference=ref)
