"""晶圆侧版图编辑器。矢量用 nm 保存，图片、文字和笔迹共用二值位图层。"""
from copy import deepcopy
import math
import os
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetrics, QImage, QImageReader,
                           QPainter, QPainterPath, QPen, QPolygonF, QKeySequence, QShortcut)
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QLineEdit,
    QTabWidget, QSpinBox, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget)
import litho.core.config as config
import litho.imaging.layout as layout
import litho.imaging.sampling as sampling


def spin(value, low, high):
    s = QDoubleSpinBox()
    s.setDecimals(6)
    s.setRange(low, high)
    s.setValue(value)
    return s


def path(row):
    p = QPainterPath()
    if isinstance(row,dict):
        p.addPolygon(QPolygonF([QPointF(*pt) for pt in row["points"]]))
        p.closeSubpath()
    else:
        x,y,w,h,kind = row
        box = QRectF(x-w/2,y-h/2,w,h)
        if kind=="rect":
            p.addRect(box)
        elif kind=="ellipse":
            p.addEllipse(box)
        else:
            p.moveTo(box.topLeft())
            p.lineTo(box.topRight())
            p.lineTo(x,y+h/2)
            p.closeSubpath()
    return p


def transform(row, box):
    if isinstance(row,dict):
        old = path(row).boundingRect()
        if old.isEmpty():
            raise ValueError("多边形宽高需为正")
        return {"points":[[box.left()+(x-old.left())*box.width()/old.width(),
                           box.top()+(y-old.top())*box.height()/old.height()]
                          for x,y in row["points"]]}
    return [box.center().x(),box.center().y(),box.width(),box.height(),row[4]]


def ensure_font():
    if not QFontDatabase.families() and os.name == "nt":
        QFontDatabase.addApplicationFont(os.path.join(os.environ.get("WINDIR","C:/Windows"),"Fonts","msyh.ttc"))


def text_image(text):
    ensure_font()
    font = QFont("Microsoft YaHei")
    font.setPixelSize(128)
    rect = QFontMetrics(font).boundingRect(text).adjusted(-4,-4,4,4)
    image = QImage(rect.size(),QImage.Format.Format_RGB32)
    image.fill(Qt.white)
    with QPainter(image) as p:
        p.setFont(font)
        p.setPen(Qt.black)
        p.drawText(-rect.left(),-rect.top(),text)
    return image


def threshold_image(image,n,pixels,level,bright):
    if image.isNull():
        raise ValueError("无法读取图片")
    src = image.scaled(pixels,pixels,Qt.KeepAspectRatio,Qt.SmoothTransformation)
    w,h = src.width(),src.height()
    canvas = QImage(w,h,QImage.Format.Format_RGB32)
    canvas.fill(Qt.black if bright else Qt.white)
    with QPainter(canvas) as p:
        p.drawImage(0,0,src)
    gray = canvas.convertToFormat(QImage.Format.Format_Grayscale8)
    data = np.frombuffer(gray.constBits(),np.uint8).reshape(h,gray.bytesPerLine())[:,:w]
    result = np.zeros((n,n),bool)
    x,y = (n-w)//2,(n-h)//2
    result[y:y+h,x:x+w] = (data[::-1]>=level) if bright else (data[::-1]<level)
    return result


SHAPE_NAMES = dict(rect="矩形",triangle="三角形",ellipse="椭圆")
TOOLS = ["选择 / 移动","矩形","椭圆","圆","三角形","多边形","画笔","橡皮","测距","平移"]


def bounds(rows):
    box = QRectF()
    for row in rows:
        box = box.united(path(row).boundingRect())
    return box


def shifted(row, dx, dy):
    if isinstance(row, dict):
        return {"points": [[x+dx, y+dy] for x,y in row["points"]]}
    x,y,*rest = row
    return [x+dx, y+dy, *rest]


def oriented(row, center, angle=0, mirror=None):
    """按晶圆坐标逆时针旋转。正交变换保留矩形和椭圆解析表示。"""
    rad = math.radians(angle)
    a,b = math.cos(rad), math.sin(rad)
    if angle % 90 == 0:
        a,b = round(a),round(b)

    def point(x,y):
        u,v = x-center.x(), y-center.y()
        if mirror == "x":
            u = -u
        if mirror == "y":
            v = -v
        return [center.x()+a*u-b*v, center.y()+b*u+a*v]

    if isinstance(row,dict):
        pts = row["points"]
    else:
        x,y,w,h,kind = row
        if kind == "triangle":
            if angle % 360 == 0 and mirror != "y":
                return [*point(x,y), w,h,kind]
            pts = [(x-w/2,y-h/2),(x+w/2,y-h/2),(x,y+h/2)]
        elif angle % 90 == 0 or (kind == "ellipse" and w == h):
            if angle % 180:
                w,h = h,w
            return [*point(x,y),w,h,kind]
        elif kind == "rect":
            pts = [(x+i*w/2,y+j*h/2) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        else:
            pts = [(x+w/2*math.cos(i*math.tau/512),y+h/2*math.sin(i*math.tau/512))
                   for i in range(512)]
    return {"points":[point(x,y) for x,y in pts]}


def paint_vectors(out,axis,rows):
    # Batch matching pixel footprints. Keep the same edge rules and floating
    # point operation order as layout.paint. Limit temporary array sizes.
    if len(rows)<256:
        for row in rows:
            layout.paint(out,axis,row)
        return
    groups = {"rect":[],"ellipse":[],"triangle":[]}
    for row in rows:
        if isinstance(row,dict):
            layout.paint(out,axis,row)
        else:
            groups[row[4]].append(row)
    for kind,group in groups.items():
        if not group:
            continue
        x,y,w,h = np.array([r[:4] for r in group],dtype=np.float64).T
        side = "left" if kind=="rect" else "right"
        left,bottom = axis.searchsorted([x-w/2,y-h/2])
        right,top = axis.searchsorted([x+w/2,y+h/2],side=side)
        sizes = {}
        for i,(l,b,r,t) in enumerate(zip(left.tolist(),bottom.tolist(),right.tolist(),top.tolist())):
            if l==r or b==t:
                continue
            if kind=="rect":
                out[b:t,l:r] = True
            else:
                sizes.setdefault((r-l,t-b),[]).append(i)
        for (nx,ny),indices in sizes.items():
            if len(indices)<8 or nx*ny>65536:
                for i in indices:
                    layout.paint(out,axis,group[i])
                continue
            batch = 262144//(nx*ny)
            for start in range(0,len(indices),batch):
                ids = np.asarray(indices[start:start+batch])
                cols = left[ids,None]+np.arange(nx)
                lines = bottom[ids,None]+np.arange(ny)
                dx = ((axis[cols]-x[ids,None])/w[ids,None]*2)[:,None,:]
                dy = ((axis[lines]-y[ids,None])/h[ids,None]*2)[:,:,None]
                inside = dx*dx+dy*dy<=1 if kind=="ellipse" else abs(dx)<=(1-dy)/2
                for l,b,mask in zip(left[ids].tolist(),bottom[ids].tolist(),inside):
                    out[b:b+ny,l:l+nx] |= mask


class Canvas(QWidget):
    margin = 30

    def __init__(self,d):
        super().__init__()
        self.d = d
        self.setMinimumSize(370,370)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.vertices = []
        self.image = QImage()
        self._mask_paths = self._mask_boxes = None
        self.zoom = 1.
        self.offset = QPointF()
        self.reset()

    def reset(self):
        self.start = self.pan = self.marquee = self.measure = None
        self._background = None
        self.drag_delta = None
        self.preview = []
        self.vertices.clear()
        self.update()

    def shape(self,i):
        cached = self._mask_paths[i]
        if cached is None:
            cached = self._mask_paths[i] = path(self.d.rows[i])
        return cached

    def candidate_box(self,i,row):
        if isinstance(row,dict):
            return self.shape(i).controlPointRect().getCoords()
        # Cover both QRectF's origin + span and the triangle's center + half span.
        x,y,w,h,_ = row
        l,b = x-w/2,y-h/2
        return l,b,max(l+w,x+w/2),max(b+h,y+h/2)

    def candidates(self, left, bottom, right, top):
        # Conservative filter only. Qt still decides exact hits and intersections.
        if self._mask_boxes is None:
            self._mask_boxes = np.array([self.candidate_box(i,r) for i,r in
                                         enumerate(self.d.rows)]).reshape(-1,4).T.copy()
        x0,y0,x1,y1 = self._mask_boxes
        return np.flatnonzero((x1 >= left) & (x0 <= right) &
                              (y1 >= bottom) & (y0 <= top)).tolist()

    def visible_mask_indices(self, k, o):
        # Include the antialiased outline and the wider selection pen.
        left, right = (-o.x()-2)/k, (self.width()-o.x()+2)/k
        bottom, top = (o.y()-self.height()-2)/k, (o.y()+2)/k
        half = self.d.size/2
        if left <= -half and bottom <= -half and right >= half and top >= half:
            return range(len(self.d.rows))
        return self.candidates(left,bottom,right,top)

    def pixels(self):
        # Indexed8 scanlines can have padding when the grid is not a multiple of 4.
        im = self.image
        return np.frombuffer(im.bits(),np.uint8).reshape(im.height(),im.bytesPerLine())[:,:im.width()]

    def refresh(self, ink_only=False, *, keep_paths=False, dirty=None):
        d = self.d
        self._background = None
        if not ink_only and not keep_paths:
            self._mask_paths = [None]*len(d.rows)
            self._mask_boxes = None
        if self.image.width() != d.n:
            self.image = QImage(d.n,d.n,QImage.Format.Format_Indexed8)
            self.image.setColorTable([QColor("#11283e").rgb(),QColor("#51dbc3").rgb()])
        if not ink_only:
            self._vectors = None
            if not d.mask and d.rows:
                self._vectors = np.zeros_like(d.ink)
                paint_vectors(self._vectors,d.axis,d.rows)
        region = dirty if dirty is not None else np.s_[:,:]
        dest = self.pixels()[region]
        ink = d.ink[region]
        if not d.mask:
            old = np.count_nonzero(dest) if dirty is not None else 0
        if self._vectors is None:
            dest[:] = ink
        else:
            np.logical_or(ink,self._vectors[region],out=dest)
        if d.mask:
            d.info.setText(f"{len(d.rows)} 个掩模图元   ·   墨迹像素步长 {d.dx:g} nm   ·   输入坐标相对橙框中心")
        else:
            self._lit = (self._lit if dirty is not None else 0) + np.count_nonzero(dest) - old
            d.info.setText(f"{len(d.rows)} 个图元   亮区面积占比 {self._lit/d.ink.size:.2%}   像素步长 {d.dx:g} nm")
        self.update()

    def scale(self):
        return (min(self.width(),self.height())-2*self.margin-4)*self.zoom/self.d.size

    def origin(self):
        return QPointF(self.width()/2,self.height()/2)+self.offset

    def fit(self):
        self.zoom = 1.
        self.offset = QPointF()
        self.update()

    def zoom_at(self,factor,anchor=None):
        if anchor is None:
            anchor = QPointF(self.width()/2,self.height()/2)
        anchor = QPointF(anchor)
        old = self.zoom
        self.zoom = min(128. if self.d.mask else 32768.,max(.25,old*factor))
        self.offset += (anchor-self.origin())*(1-self.zoom/old)
        self.update()

    def zoom_selection(self):
        box = self.d.selection_box
        if box is None or box.isEmpty():
            self.d.info.setText("请先选择要放大的矢量图元")
            return
        self.zoom_at(.8*self.d.size/max(box.width(),box.height())/self.zoom)
        self.offset = QPointF(-box.center().x(),box.center().y())*self.scale()
        self.update()

    def wheelEvent(self,e):
        self.zoom_at(1.25**(e.angleDelta().y()/120),e.position())
        e.accept()

    def rulers(self,p,k,o):
        m = self.margin
        p.fillRect(0,0,self.width(),m,QColor("#e6f1f6"))
        p.fillRect(0,m,m,self.height()-m,QColor("#e6f1f6"))
        p.setPen(QColor("#163853"))
        p.drawText(0,0,m,m,Qt.AlignCenter,"nm")
        power = 10**math.floor(math.log10(82/k))
        step = next(i*power for i in (1,2,5,10) if i*power*k >= 81.99)
        for vertical,length,base in [(False,self.width(),o.x()),(True,self.height(),o.y())]:
            for i in range(math.ceil((m-base)/(step*k)),math.floor((length-base)/(step*k))+1):
                u = round(base+i*step*k)
                if vertical:
                    p.drawLine(m-6,u,m,u)
                    p.save()
                    p.translate(12,u)
                    p.rotate(-90)
                    p.drawText(-40,-10,80,20,Qt.AlignCenter,f"{-i*step:g}")
                    p.restore()
                else:
                    p.drawLine(u,m-6,u,m)
                    p.drawText(u-40,0,80,m-5,Qt.AlignCenter,f"{i*step:g}")

    def draw_base(self,p,k,o,box,visible):
        p.fillRect(self.rect(),QColor("#cddde6"))
        p.save()
        p.translate(o)
        p.scale(k,-k)
        p.setClipRect(box)
        p.drawImage(box,self.image)
        if self.d.mask:
            # Preserve vector edges even at scales finer than the ink grid.
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor("#73e1d3"),0))
            p.setBrush(QColor("#51dbc3"))
            paths = self._mask_paths
            for i in visible:
                p.drawPath(paths[i] if paths[i] is not None else self.shape(i))
        p.restore()

    def paintEvent(self,event):
        d = self.d
        k,o = self.scale(),self.origin()
        half = d.size/2
        box = QRectF(-half,-half,d.size,d.size)
        visible = self.visible_mask_indices(k,o) if d.mask else ()
        with QPainter(self) as p:
            # Cache only the static layer during a gesture. Never rescale a frame.
            if d.mask and self.start is not None and len(visible)>1024 and d.tool.currentIndex() not in (6,7):
                ratio = self.devicePixelRatioF()
                key = (self.size(),ratio,k,o)
                if self._background is None or self._background[0] != key:
                    image = QImage(math.ceil(self.width()*ratio),math.ceil(self.height()*ratio),
                                   QImage.Format.Format_RGB32)
                    image.setDevicePixelRatio(ratio)
                    with QPainter(image) as base:
                        self.draw_base(base,k,o,box,visible)
                    self._background = key,image
                p.drawImage(0,0,self._background[1])
            else:
                self.draw_base(p,k,o,box,visible)
            p.save()
            p.translate(o)
            p.scale(k,-k)
            p.setClipRect(box)
            if d.mesh.isChecked():
                step = d.step.value()
                stride = step*max(1,math.ceil(9/(k*step)))
                for vertical,base,length in [(True,o.x(),self.width()),(False,o.y(),self.height())]:
                    for i in range(math.ceil(-base/(k*stride)),math.floor((length-base)/(k*stride))+1):
                        a = i*stride
                        p.setPen(QPen(QColor(170,200,235,55 if i else 180),0))
                        if vertical:
                            p.drawLine(QPointF(a,-half),QPointF(a,half))
                        else:
                            p.drawLine(QPointF(-half,-a),QPointF(half,-a))
            p.setPen(QPen(QColor("#ffc45b"),2/k))
            p.setRenderHint(QPainter.Antialiasing)
            if self.preview:
                for row in self.preview:
                    p.drawPath(path(row))
                rect = bounds(self.preview)
            else:
                rect = d.selection_box
                if d.selection:
                    p.save()
                    if self.drag_delta is not None:
                        delta = self.drag_delta
                        p.translate(delta)
                        rect = rect.translated(delta)
                        visible = self.visible_mask_indices(k,o+QPointF(delta.x()*k,-delta.y()*k))
                    elif not d.mask:
                        visible = self.visible_mask_indices(k,o)
                    indices = (d.selection if len(visible)==len(d.rows) else
                               (i for i in visible if i in d.selected_indices))
                    paths = self._mask_paths
                    for i in indices:
                        p.drawPath(paths[i] if paths[i] is not None else self.shape(i))
                    p.restore()
            if self.vertices:
                p.drawPolyline(QPolygonF([QPointF(*pt) for pt in self.vertices]))
                for pt in self.vertices:
                    p.drawEllipse(QPointF(*pt),3/k,3/k)
            if self.measure:
                p.drawLine(*self.measure)
                for pt in self.measure:
                    p.drawEllipse(pt,3/k,3/k)
            p.setPen(QPen(QColor("#ffe5a5"),1/k,Qt.DashLine))
            if self.marquee is not None:
                p.fillRect(self.marquee,QColor(56,200,245,45))
                p.drawRect(self.marquee)
            if rect is not None:
                p.drawRect(rect)
            p.restore()
            if rect is not None or self.measure:
                if self.measure:
                    pt,end = self.measure
                    delta = end-pt
                    label = f"ΔX {delta.x():.6g}   ΔY {delta.y():.6g}   距离 {math.hypot(delta.x(),delta.y()):.7g} nm"
                else:
                    pt = rect.bottomLeft()
                    label = f"{rect.width():.7g} × {rect.height():.7g} nm"
                w = p.fontMetrics().horizontalAdvance(label)+14
                x = max(self.margin,min(self.width()-w,int(o.x()+pt.x()*k)))
                y = max(self.margin,min(self.height()-24,int(o.y()-pt.y()*k)-26))
                p.fillRect(x,y,w,24,QColor("#fff1cd"))
                p.setPen(QColor("#153754"))
                p.drawText(x,y,w,24,Qt.AlignCenter,label)
            self.rulers(p,k,o)
            p.setPen(QColor("#154366"))
            p.drawText(self.width()-100,self.height()-23,96,20,Qt.AlignRight,f"{self.zoom*100:.0f}%")

    def pos_nm(self,e,snap=True):
        d = self.d
        q = (e.position()-self.origin())/self.scale()
        def coord(v):
            if snap and d.snap.isChecked():
                v = round(v/d.step.value())*d.step.value()
            return min(d.size/2,max(-d.size/2,v))
        return QPointF(coord(q.x()),coord(-q.y()))

    def mousePressEvent(self,e):
        self.setFocus()
        d = self.d
        t = d.tool.currentIndex()
        if e.button()==Qt.MiddleButton or (e.button()==Qt.LeftButton and t==9):
            self.pan = e.position()-self.offset
            return
        if e.button()==Qt.RightButton:
            self.finish_polygon()
            return
        if e.button()!=Qt.LeftButton or min(e.position().x(),e.position().y())<self.margin:
            return
        if max(abs(v) for v in (e.position()-self.origin()).toTuple()) > d.size*self.scale()/2:
            return
        q = self.pos_nm(e)
        if t==5:
            if len(self.vertices)>=4096:
                d.info.setText("多边形最多 4096 个顶点，请右键结束")
                return
            self.vertices.append([q.x(),q.y()])
            self.update()
            return
        if t==0:
            hit = self.pos_nm(e,False)
            possible = self.candidates(hit.x(),hit.y(),hit.x(),hit.y())
            idx = next((i for i in reversed(possible) if self.shape(i).contains(hit)),-1)
            multi = bool(e.modifiers() & (Qt.ControlModifier|Qt.ShiftModifier))
            if idx<0:
                self.base_selection = set(d.selection) if multi else set()
                self.start = hit
                self.marquee = QRectF(hit,hit)
                return
            if multi:
                d.select(set(d.selection) ^ {idx})
                return
            if idx not in d.selected_indices:
                d.select([idx])
        if t in (6,7) and not d.can_edit_ink():
            return
        self.start = q
        if t in (6,7):
            d.remember()
            d.native_ink = None
            self.stroke(q)
        elif t==8:
            self.measure = (q,q)
            self.update()

    def finish_polygon(self):
        if len(self.vertices)>=3:
            self.d.add({"points":self.vertices.copy()})
        self.reset()

    def stroke(self,q):
        d = self.d
        a = self.start
        radius = max(d.dx/2,d.diameter.value()/2)
        # 线段距离判定，快速拖动时笔迹连续。
        x0,x1 = sorted([a.x(),q.x()])
        y0,y1 = sorted([a.y(),q.y()])
        l,r = d.axis.searchsorted([x0-radius,x1+radius])
        b,t = d.axis.searchsorted([y0-radius,y1+radius])
        r,t = min(d.n,r+1),min(d.n,t+1)
        x = d.axis[l:r]-a.x()
        y = d.axis[b:t,None]-a.y()
        u,v = q.x()-a.x(),q.y()-a.y()
        f = np.clip((x*u+y*v)/(u*u+v*v),0,1) if u or v else 0
        mask = (x-f*u)**2+(y-f*v)**2 <= radius**2
        on = d.tool.currentIndex()==6
        d.ink[b:t,l:r][mask] = on
        for pt in (a,q):
            j,i = [min(d.n-1,max(0,int(z/d.dx+d.n/2))) for z in (pt.x(),pt.y())]
            d.ink[i,j] = on
            l,r = min(l,j),max(r,j+1)
            b,t = min(b,i),max(t,i+1)
        self.start = q
        self.refresh(ink_only=True,dirty=np.s_[b:t,l:r])

    def mouseMoveEvent(self,e):
        if self.pan is not None:
            self.offset = e.position()-self.pan
            self.update()
            return
        d = self.d
        q = self.pos_nm(e)
        d.coords.setText(f"X {q.x():.8g}   Y {q.y():.8g} nm")
        if self.start is None:
            return
        t = d.tool.currentIndex()
        if t in (6,7):
            self.stroke(q)
        elif t==8:
            self.measure = (self.start,q)
        elif self.marquee is not None:
            self.marquee = QRectF(self.start,self.pos_nm(e,False)).normalized()
        elif t==0:
            self.drag_delta = q-self.start
        elif 1<=t<=4:
            if t==3:
                dx,dy = (q-self.start).toTuple()
                side = min(abs(dx),abs(dy))
                q = self.start+QPointF(math.copysign(side,dx),math.copysign(side,dy))
            box = QRectF(self.start,q).normalized()
            self.preview = [transform([0,0,1,1,["","rect","ellipse","ellipse","triangle"][t]],box)]
        self.update()

    def mouseReleaseEvent(self,e):
        if self.pan is not None:
            self.offset = e.position()-self.pan
            self.pan = None
            self.update()
            return
        if self.start is None or e.button()!=Qt.LeftButton:
            return
        self.mouseMoveEvent(e)
        d = self.d
        if self.measure:
            self.start = None
            self._background = None
            return
        if self.marquee is not None:
            possible = self.candidates(*self.marquee.getCoords())
            hits = {i for i in possible if self.shape(i).intersects(self.marquee)}
            d.select(self.base_selection | hits)
        elif self.drag_delta is not None:
            d.move_by(*self.drag_delta.toTuple())
        elif self.preview:
            d.add(self.preview[0])
        self.reset()


class Editor(QDialog):
    def __init__(self,parent,c,mask=False):
        super().__init__(parent)
        ensure_font()
        if os.name == "nt":
            self.setFont(QFont("Microsoft YaHei",9))
        self.setWindowTitle("计算光刻研究工具 · 版图编辑器")
        self.mask = mask
        self.c = deepcopy(c)
        self.axis,self.size = layout.grid(c)
        self.n = len(self.axis)
        self.dx = self.size/self.n
        self.rows,self.ink = layout.layers(c,self.axis)
        self.track_ink(self.c.get("layout"))
        self.history, self.future = [], []
        self.selection = []
        self.canvas = Canvas(self)
        self.info,self.coords = QLabel(),QLabel()
        self.title = QLabel()
        self.setStyleSheet("""
            QDialog {background:#f4f8fb; color:#133653}
            QLabel,QCheckBox {color:#163951}
            QPushButton,QComboBox,QAbstractSpinBox {background:white; color:#143853;
                border:1px solid #bed1dc; border-radius:4px; padding:5px}
            QPushButton:hover,QPushButton:focus {border-color:#008d99; background:#def6f6}
            QPushButton:disabled {color:#93a9b8}
            QPushButton[primary="true"] {background:#007f89; color:white}
            QTabWidget::pane {border:1px solid #bed1dc; background:#f9fcfe}
            QTabBar::tab {padding:7px 12px; color:#264762}
            QTabBar::tab:selected {background:#d2f2f1; color:#006570}
        """)
        main = QVBoxLayout(self)
        top = QHBoxLayout()
        main.addLayout(top)
        self.tool = QComboBox()
        self.tool.addItems(TOOLS)
        self.tool.currentIndexChanged.connect(self.canvas.reset)
        top.addWidget(QLabel("工具"))
        top.addWidget(self.tool)

        def button(line,name,fn,shortcut=None,primary=False):
            btn = QPushButton(name)
            btn.setProperty("primary",primary)
            btn.setAutoDefault(False)
            btn.clicked.connect(lambda checked=False:fn())
            if shortcut:
                key = QShortcut(QKeySequence(shortcut),btn)
                key.activated.connect(btn.click)
                btn.setToolTip(shortcut)
            line.addWidget(btn)
            return btn

        button(top,"完成多边形",self.canvas.finish_polygon)
        top.addSpacing(8)
        self.back = button(top,"撤销",self.undo,"Ctrl+Z")
        self.forward = button(top,"重做",self.redo,"Ctrl+Y")
        top.addStretch()
        button(top,"缩小",lambda:self.canvas.zoom_at(.8))
        button(top,"放大",lambda:self.canvas.zoom_at(1.25))
        button(top,"适合窗口",self.canvas.fit,"Home")
        top.addSpacing(8)
        self.whole = button(top,"整版 GDS", self.load_reticle, primary=True)
        self.gds = button(top,"GDS 版图",self.load_gds)
        self.gds.setToolTip("快速裁窗和单层导出。浏览、修改完整掩模请用「整版 GDS」。")
        self.drc = button(top,"设计规则检查（DRC）",self.show_drc,primary=True)
        self.drc.setToolTip("设计规则检查（DRC，Design Rule Check）按晶圆侧像素初筛线宽（CD）、净间距（Space）等。")
        for control in (self.whole,self.gds,self.drc):
            control.setVisible(not mask)
        body = QHBoxLayout()
        main.addLayout(body,1)
        body.addWidget(self.canvas,1)
        side = QVBoxLayout()
        body.addLayout(side)
        side.addWidget(self.title)
        if not mask:
            line = QHBoxLayout()
            side.addLayout(line)
            self.resize_button = button(line,"物理边长与计算网格",self.resize_dialog)
            button(line,"放大选区",self.canvas.zoom_selection).setToolTip(
                "仅缩放视图。橙色轮廓为矢量边界，亮区为实际网格采样。")
        self._pick_kinds = None
        self.pick = QComboBox()
        self.pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.pick.currentIndexChanged.connect(self.selected)
        side.addWidget(self.pick)
        line = QHBoxLayout()
        side.addLayout(line)
        button(line,"全选",lambda:self.select(range(len(self.rows))),"Ctrl+A")
        button(line,"复制",self.duplicate,"Ctrl+D")
        button(line,"删除",self.remove,"Delete")
        tabs = QTabWidget()
        side.addWidget(tabs,1)
        self.tabs = tabs

        def page(name):
            w = QWidget()
            tabs.addTab(w,name)
            return QVBoxLayout(w)

        def buttons(parent,*pairs):
            line = QHBoxLayout()
            parent.addLayout(line)
            for name,fn in pairs:
                button(line,name,fn)

        def checks(parent,*names):
            line = QHBoxLayout()
            parent.addLayout(line)
            boxes = [QCheckBox(s) for s in names]
            for b in boxes:
                line.addWidget(b)
            return boxes

        geo = page("精确绘制")
        geo.addWidget(QLabel("选区包围框  ·  nm"))
        fields = QFormLayout()
        geo.addLayout(fields)
        self.fields = []
        for label in ("中心 X","中心 Y","宽度","高度"):
            field = spin(0 if len(self.fields)<2 else 20,-self.size if len(self.fields)<2 else .000001,self.size)
            fields.addRow(label,field)
            self.fields.append(field)
        button(geo,"应用到选区",self.apply_box,primary=True)
        self.kind = QComboBox()
        for name,key in [("矩形","rect"),("椭圆","ellipse"),("三角形","triangle")]:
            self.kind.addItem(name,key)
        line = QHBoxLayout()
        geo.addLayout(line)
        line.addWidget(self.kind)
        button(line,"按上方坐标新增",self.create_box)
        geo.addSpacing(8)
        geo.addWidget(QLabel("批量对齐  ·  以选区边界与中心为准"))
        for group in [[("左","left"),("水平居中","cx"),("右","right")],
                      [("上","top"),("垂直居中","cy"),("下","bottom")]]:
            buttons(geo,*[(name,lambda k=key:self.align(k)) for name,key in group])
        geo.addStretch()

        batch = page("变换阵列")
        form = QFormLayout()
        batch.addLayout(form)
        self.angle = spin(90,-360,360)
        form.addRow("逆时针 °",self.angle)
        buttons(batch,("旋转",lambda:self.rotate(self.angle.value())),
                ("左右镜像",lambda:self.mirror("x")),("上下镜像",lambda:self.mirror("y")))
        warning = QLabel("绕选区中心变换。斜转非圆椭圆将近似为 512 边形。")
        warning.setWordWrap(True)
        batch.addWidget(warning)
        form = QFormLayout()
        batch.addLayout(form)
        self.pitch_x,self.pitch_y = [spin(32,-self.size,self.size) for _ in range(2)]
        self.pitch_x.setToolTip("阵列每增加一列，整组选区沿 X 方向平移 ΔX，向右为正。")
        self.pitch_y.setToolTip("阵列每增加一行，整组选区沿 Y 方向平移 ΔY，向上为正。")
        form.addRow("列步长 ΔX / nm",self.pitch_x)
        form.addRow("行步长 ΔY / nm",self.pitch_y)
        button(batch,"按 ΔX、ΔY 平移选区",lambda:self.move_by(self.pitch_x.value(),self.pitch_y.value()))
        self.columns,self.lines = QSpinBox(),QSpinBox()
        form = QFormLayout()
        batch.addLayout(form)
        for label,field,value in [("列数",self.columns,2),("行数",self.lines,1)]:
            field.setRange(1,1024)
            field.setValue(value)
            form.addRow(label,field)
        button(batch,"生成阵列（含原件）",self.array,primary=True)
        batch.addStretch()

        imports = page("位图与图案")
        self.extent = spin(.75*self.size,self.dx,self.size)
        self.level = spin(128,1,255)
        self.level.setDecimals(0)
        form = QFormLayout()
        imports.addLayout(form)
        form.addRow("导入长边 nm",self.extent)
        form.addRow("灰度阈值",self.level)
        self.bright,self.replace = checks(imports,"图片取亮部","替换全部")
        buttons(imports,("导入图片",self.photo),("添加文字",self.letters))
        button(imports,"载入当前参数图案",self.load_standard).setToolTip(
            "线组的节距（Pitch）= 线宽（CD）+ 净间距（Space）。圆点阵列的 CD 指直径。")
        buttons(imports,("清空位图",self.erase),("清空全部",lambda:self.erase(True)))
        note = QLabel("位图与矢量取并集。橡皮只擦位图。图片文字居中二值化，亚像素细节可能丢失。")
        note.setWordWrap(True)
        imports.addWidget(note)
        imports.addStretch()

        grid = QHBoxLayout()
        main.addLayout(grid)
        self.mesh,self.snap = QCheckBox("显示网格"),QCheckBox("吸附网格")
        self.mesh.setChecked(True)
        self.mesh.toggled.connect(self.canvas.update)
        self.step = spin(4,.0001,max(.0001,self.size))
        self.step.setToolTip("绘图网格步长用于显示、吸附和方向键移动，不改变像素步长。")
        self.step.valueChanged.connect(lambda _:self.canvas.update())
        self.diameter = spin(10,self.dx,self.size)
        for w in [self.mesh,self.snap,QLabel("绘图网格步长 / nm"),self.step,QLabel("笔径 nm"),self.diameter]:
            grid.addWidget(w)
        grid.addStretch()
        grid.addWidget(self.coords)
        main.addWidget(QLabel("框选相交图元  ·  Ctrl / Shift 点选增减  ·  方向键移动一格  ·  滚轮缩放  ·  中键平移  ·  右键闭合多边形  ·  密网格抽稀显示"))
        status = QHBoxLayout()
        main.addLayout(status)
        status.addWidget(self.info,1)
        bar = QDialogButtonBox()
        bar.addButton("应用到掩模局部" if mask else "应用自定义版图",QDialogButtonBox.AcceptRole).setProperty("primary",True)
        bar.addButton("取消",QDialogButtonBox.RejectRole)
        bar.accepted.connect(self.accept)
        bar.rejected.connect(self.reject)
        status.addWidget(bar)
        self.back.setEnabled(False)
        self.forward.setEnabled(False)
        self.refresh(0 if len(self.rows)==1 else -1)
        for btn in bar.buttons():
            btn.setAutoDefault(False)
            btn.setDefault(False)
        self.resize(1070,790)

    def index(self):
        return self.selection[-1] if self.selection else -1

    def chosen(self):
        return [self.rows[i] for i in self.selection]

    def selected(self,i):
        self.select([i-1] if i>0 else [])

    def select(self,indices,*,validated_box=None):
        self.selected_indices = set(indices)
        self.selection = sorted(self.selected_indices)
        self.selection_box = None
        self.pick.blockSignals(True)
        self.pick.setItemText(0,f"已选 {len(self.selection)} 个图元" if len(self.selection)>1 else "选择矢量图元")
        self.pick.setCurrentIndex(self.index()+1 if len(self.selection)==1 else 0)
        self.pick.blockSignals(False)
        if self.selection:
            box = validated_box
            if box is None:
                box = QRectF()
                for i in self.selection:
                    box = box.united(self.canvas.shape(i).boundingRect())
            self.selection_box = box
            for f,v in zip(self.fields,[box.center().x(),box.center().y(),box.width(),box.height()]):
                f.setValue(v)
        self.canvas.update()

    def refresh(self,i):
        title = f"掩模局部 ±{self.size/2:g}" if self.mask else f"晶圆侧 {self.n}²  ±{self.size/2:.12g}"
        self.title.setText(title+" nm    +X →    +Y ↑")
        self.sync_picker()
        self.canvas.refresh()
        self.select(([i] if i>=0 else []) if isinstance(i,int) else i)

    def sync_picker(self):
        # Position-only edits and their undo/redo leave the item labels unchanged.
        kinds = [None if isinstance(r,dict) else r[4] for r in self.rows]
        if kinds == self._pick_kinds:
            return
        self._pick_kinds = kinds
        self.pick.blockSignals(True)
        self.pick.clear()
        self.pick.addItem("选择矢量图元")
        self.pick.addItems([f"{j+1}  "+SHAPE_NAMES.get(kind,"多边形")
                            for j,kind in enumerate(kinds)])
        self.pick.blockSignals(False)

    def snapshot(self):
        # 图元和配置只整体替换，位图单独按位压缩。
        tools = (self.step,self.diameter,self.extent,self.pitch_x,self.pitch_y)
        return (self.c,self.rows.copy(),np.packbits(self.ink),self.selection.copy(),
                self.native_ink,tuple(f.value() for f in tools))

    def remember(self):
        self.history.append(self.snapshot())
        self.history = self.history[-32:]
        self.future.clear()
        self.back.setEnabled(True)
        self.forward.setEnabled(False)

    def track_ink(self,data):
        # 不同格距或视场下，self.ink 仅作预览，保留原层供保存及再次换网格。
        layer = data.get("ink") if isinstance(data,dict) else None
        self.native_ink = None
        if not self.mask and layer and (layer["n"],layer["size"]) != (self.n,self.size):
            self.native_ink = layer

    def can_edit_ink(self):
        layer = self.native_ink
        if layer is None:
            return True
        span = layout.ink_span(layer)
        # 原像素边界对齐且全部落在新视场内时，可无损转入当前编辑网格。
        ratio = float(layer["size"])/int(layer["n"])/self.dx
        if not span or (span <= self.size and ratio.is_integer()
                        and (self.n-int(layer["n"])*int(ratio))%2 == 0):
            return True
        self.info.setText(f"为保留原位图，请恢复边长 {layer['size']} nm、{layer['n']}² 网格后编辑，或清空位图。")
        return False

    def resize_layout(self,size,n):
        if self.mask:
            raise ValueError("掩模局部窗口尺寸固定")
        size = layout.number(size,True)
        if not 32 <= size <= config.MAX_SIZE_NM or n not in config.GRID_SIZES:
            raise ValueError("边长或计算网格超出范围")
        if (size,n) == (self.size,self.n):
            return
        cfg = dict(self.c,size=size,n=int(n),pattern="custom")
        required = sampling.required_grid(cfg)
        if required is None or n < required:
            raise ValueError(sampling.grid_hint(cfg) or "光学采样不足")
        if size < self.size:
            if self.rows and max(map(abs,bounds(self.rows).getCoords())) > size/2 + 1e-9:
                raise ValueError("缩小会裁切矢量图元，请先移动或删除越界图元。")
            ref = cfg.get("mask_reference") or {}
            for key in ("ink","sraf"):
                if ref.get(key) and layout.ink_span(ref[key]) > size:
                    raise ValueError("缩小会裁切固定目标或辅助层。")
        layer = self.native_ink
        if layer is None and self.ink.any():
            layer = layout.pack_ink(self.ink,self.size)
        if size < self.size and layer and layout.ink_span(layer) > size:
            raise ValueError("缩小会裁切位图，请先处理边缘笔迹。")
        axis,_ = layout.grid(cfg)
        ink = layout.unpack_ink(layer,axis)
        self.remember()
        self.canvas.reset()
        self.c,self.ink = cfg,ink
        self.set_grid(axis,size)
        self.track_ink({"ink":layer})
        self.refresh(self.selection)

    def resize_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("晶圆侧曝光版图")
        form = QFormLayout(dlg)
        form.addRow(QLabel("以原点为中心调整物理范围，图形位置和尺寸保持不变。"))
        side = QLineEdit(str(self.size))
        form.addRow(f"物理边长 nm（32–{config.MAX_SIZE_NM}）",side)
        grid = QComboBox()
        for n in config.GRID_SIZES:
            grid.addItem(f"{n} × {n}",n)
        grid.setCurrentIndex(grid.findData(self.n))
        grid.setToolTip("每边的采样点数决定曝光版图的像素步长，绘图网格可单独调整。")
        form.addRow("计算网格",grid)
        hint = QLabel()
        hint.setWordWrap(True)
        hint.setMinimumWidth(380)
        form.addRow(hint)
        bar = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        form.addRow(bar)

        def preview():
            n = grid.currentData()
            try:
                size = layout.number(side.text(),True)
                if not 32 <= size <= config.MAX_SIZE_NM or n is None:
                    raise ValueError("请在范围内填写边长并选择网格。")
                cfg = dict(self.c,pattern="custom",n=n,size=size)
                warning = sampling.grid_hint(cfg)
                if size/n > self.dx:
                    warning += " 像素步长变大，细线或间隙可能消失。原位图保留。"
                hint.setText(f"像素步长 {self.dx:.8g} nm/格 → 调整后 {size/n:.8g} nm/格\n{warning}")
                required = sampling.required_grid(cfg)
                valid = required is not None and n >= required
            except ValueError as exc:
                hint.setText(str(exc))
                valid = False
            bar.button(QDialogButtonBox.Ok).setEnabled(valid)

        def apply():
            try:
                self.resize_layout(side.text(),grid.currentData())
            except ValueError as exc:
                hint.setText(str(exc))
                return
            dlg.accept()

        side.textChanged.connect(preview)
        grid.currentIndexChanged.connect(preview)
        bar.accepted.connect(apply)
        bar.rejected.connect(dlg.reject)
        preview()
        dlg.exec()
        dlg.deleteLater()

    def set_grid(self,axis,size):
        if self.size == size and len(axis) == self.n:
            return
        self.axis,self.size,self.n = axis,size,len(axis)
        self.dx = size/self.n
        for f in self.fields[:2]+[self.pitch_x,self.pitch_y]:
            f.setRange(-size,size)
        for f in self.fields[2:]:
            f.setMaximum(size)
        self.step.setMaximum(size)
        for f in (self.diameter,self.extent):
            f.setRange(self.dx,size)
        self.canvas.fit()

    def restore(self,src,dst):
        self.canvas.reset()
        if src:
            dst.append(self.snapshot())
            self.c,self.rows,bits,i,self.native_ink,values = src.pop()
            axis,size = layout.grid(self.c)
            if (size,len(axis)) != (self.size,self.n):
                self.set_grid(axis,size)
                tools = (self.step,self.diameter,self.extent,self.pitch_x,self.pitch_y)
                for f,value in zip(tools,values):
                    f.setValue(value)
            self.ink = np.unpackbits(bits,count=self.n**2).reshape(self.n,self.n).view(bool)
            self.refresh(i)
        self.back.setEnabled(bool(self.history))
        self.forward.setEnabled(bool(self.future))

    def undo(self):
        self.restore(self.history,self.future)

    def redo(self):
        self.restore(self.future,self.history)

    def load_reticle(self):
        import litho.cad.reticle_cad as reticle_cad
        self._import_gds(reticle_cad)

    def load_gds(self):
        import litho.cad.gds_ui as gds_ui
        self._import_gds(gds_ui)

    def _import_gds(self,module):
        try:
            result = module.edit(self,self.config())
            if result is None:
                return
            cfg = deepcopy(result)
            axis,size = layout.grid(cfg)
            rows,ink = layout.layers(cfg,axis)
        except (ImportError,ValueError,OSError) as exc:
            QMessageBox.warning(self,"未载入 GDS",str(exc))
            return
        self.remember()
        self.canvas.reset()
        self.c,self.rows,self.ink = cfg,rows,ink
        self.set_grid(axis,size)
        self.track_ink(cfg.get("layout"))
        self.canvas.fit()
        self.refresh(-1)

    def show_drc(self):
        try:
            import litho.cad.drc_ui as drc_ui
            drc_ui.show_drc(self,self.config())
        except (ImportError,ValueError,OSError) as exc:
            QMessageBox.warning(self,"无法检查设计规则",str(exc))

    def commit(self,rows,append=False):
        if not rows or (not append and not self.selection):
            self.info.setText("请先选择矢量图元")
            return
        if not append and rows == self.chosen():
            return
        replacements = []
        combined = QRectF()
        for row in rows:
            shape = path(row)
            box = shape.boundingRect()
            if not append:
                replacements.append(shape)
                combined = combined.united(box)
            if box.isEmpty():
                self.info.setText("图形宽和高必须大于零")
                return
            if max(abs(v) for v in box.getCoords())>self.size/2+1e-9:
                self.info.setText("图形超出视场，整批未应用")
                return
        self.remember()
        if append:
            first = len(self.rows)
            self.rows.extend(rows)
            self.refresh(range(first,len(self.rows)))
        else:
            paths = self.canvas._mask_paths
            for i,row,shape in zip(self.selection,rows,replacements,strict=True):
                self.rows[i] = row
                paths[i] = shape
            self.sync_picker()
            self.canvas._mask_boxes = None
            self.canvas.refresh(keep_paths=True)
            self.select(self.selection,validated_box=combined)

    def add(self,row,replace=False):
        if replace and len(self.selection)!=1:
            return
        try:
            item = layout.normalize(row)
        except ValueError as exc:
            self.info.setText(str(exc))
            return
        self.commit([item],append=not replace)

    def create_box(self):
        self.add([f.value() for f in self.fields]+[self.kind.currentData()])

    def apply_box(self):
        rows = self.chosen()
        old = bounds(rows)
        if old.isEmpty():
            self.info.setText("请先选择非空图元")
            return
        x,y,w,h = [f.value() for f in self.fields]
        sx,sy = w/old.width(),h/old.height()
        result = []
        for r in rows:
            b = path(r).boundingRect()
            if b.isEmpty():
                self.info.setText("选区含零尺寸图元，未应用")
                return
            box = QRectF(x-w/2+(b.left()-old.left())*sx,y-h/2+(b.top()-old.top())*sy,
                         b.width()*sx,b.height()*sy)
            result.append(transform(r,box))
        self.commit(result)

    def move_by(self,dx,dy):
        self.commit([shifted(r,dx,dy) for r in self.chosen()])

    def duplicate(self):
        rows = self.chosen()
        box = bounds(rows)
        step = self.step.value()
        for delta in (step,-step,0):
            if max(abs(v) for v in box.translated(delta,delta).getCoords())<=self.size/2:
                self.commit([shifted(r,delta,delta) for r in rows],append=True)
                return

    def array(self):
        nx,ny = self.columns.value(),self.lines.value()
        dx,dy = self.pitch_x.value(),self.pitch_y.value()
        rows = self.chosen()
        if not rows or nx*ny == 1:
            self.info.setText("请选择图元，并设置至少两行或两列")
            return
        if (nx>1 and not dx) or (ny>1 and not dy):
            self.info.setText("阵列步长不能为零")
            return
        if len(rows)*nx*ny > 10000:
            self.info.setText("单次阵列超过 10000 个图元，请减小行列数")
            return
        box = bounds(rows).translated((nx-1)*dx,(ny-1)*dy)
        if max(abs(v) for v in box.getCoords())>self.size/2+1e-9:
            self.info.setText("阵列超出视场，整批未应用")
            return
        self.commit([shifted(r,i*dx,j*dy) for j in range(ny) for i in range(nx)
                     if i or j for r in rows],append=True)

    def align(self,key):
        rows = self.chosen()
        box = bounds(rows)
        result = []
        for r in rows:
            b = path(r).boundingRect()
            # 晶圆 +Y 朝上，QRectF.bottom() 是 Y 最大值。
            delta = {"left":(box.left()-b.left(),0), "right":(box.right()-b.right(),0),
                     "top":(0,box.bottom()-b.bottom()), "bottom":(0,box.top()-b.top()),
                     "cx":(box.center().x()-b.center().x(),0),
                     "cy":(0,box.center().y()-b.center().y())}
            result.append(shifted(r,*delta[key]))
        self.commit(result)

    def rotate(self,angle):
        rows = self.chosen()
        center = bounds(rows).center()
        self.commit([oriented(r,center,angle) for r in rows])

    def mirror(self,axis):
        rows = self.chosen()
        center = bounds(rows).center()
        self.commit([oriented(r,center,mirror=axis) for r in rows])

    def remove(self):
        if self.selection:
            self.remember()
            chosen = set(self.selection)
            self.rows = [r for i,r in enumerate(self.rows) if i not in chosen]
            self.refresh(-1)

    def keyPressEvent(self,e):
        arrows = {Qt.Key_Left:(-1,0),Qt.Key_Right:(1,0),Qt.Key_Up:(0,1),Qt.Key_Down:(0,-1)}
        if e.key() in (Qt.Key_Return,Qt.Key_Enter) and self.focusWidget() in self.fields:
            self.apply_box()
        elif e.key() in arrows and self.selection:
            dx,dy = arrows[e.key()]
            self.move_by(dx*self.step.value(),dy*self.step.value())
        elif e.key()==Qt.Key_Escape and (self.canvas.vertices or self.canvas.measure or self.canvas.start is not None):
            self.canvas.reset()
        elif e.matches(QKeySequence.Redo):
            self.redo()
        else:
            super().keyPressEvent(e)

    def erase(self,all_layers=False):
        self.remember()
        self.canvas.reset()
        self.native_ink = None
        if all_layers:
            self.rows.clear()
        self.ink.fill(False)
        self.refresh(-1)

    def load_standard(self):
        prompt = "使用主窗口的线宽（CD）、净间距（Space）、数量及线长。\n圆点阵列以 CD 为直径。"
        kind,ok = QInputDialog.getItem(self,"追加参数图案",prompt,["H","V","HV","dot"],0,False)
        if ok:
            try:
                rows = layout.standard(dict(self.c,pattern=kind))
            except ValueError as exc:
                QMessageBox.warning(self,"参数超限",str(exc))
                return
            self.remember()
            self.rows.extend(rows)
            self.refresh(range(len(self.rows)-len(rows),len(self.rows)))

    def insert_image(self,image,bright=False):
        pixels = max(1,min(self.n,round(self.extent.value()/self.dx)))
        bits = threshold_image(image,self.n,pixels,int(self.level.value()),bright)
        if not bits.any():
            self.info.setText("无透光像素，请调整阈值或导入尺寸")
            return
        if not self.replace.isChecked() and not self.can_edit_ink():
            return
        self.remember()
        self.native_ink = None
        if self.replace.isChecked():
            self.rows.clear()
            self.ink.fill(False)
        self.ink |= bits
        self.refresh(-1)

    def photo(self):
        filename,_ = QFileDialog.getOpenFileName(self,"导入图片","","图片 (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)")
        if filename:
            reader = QImageReader(filename)
            reader.setAutoTransform(True)
            image = reader.read()
            if image.isNull():
                QMessageBox.warning(self,"无法读取图片",reader.errorString())
                return
            self.insert_image(image,self.bright.isChecked())

    def letters(self):
        value,ok = QInputDialog.getText(self,"文字转位图","文字（最多 100 字，使用系统字体）")
        if ok and value.strip():
            if len(value)>100:
                QMessageBox.warning(self,"文字过长","最多输入 100 字")
                return
            self.insert_image(text_image(value))

    def config(self):
        data = {"shapes":deepcopy(self.rows)}
        if self.native_ink is not None:
            data["ink"] = deepcopy(self.native_ink)
        elif self.ink.any():
            data["ink"] = layout.pack_ink(self.ink,self.size)
        return dict(self.c,pattern="custom",layout=data)


def edit(parent,c):
    dialog = Editor(parent,c)
    try:
        return dialog.config() if dialog.exec()==QDialog.Accepted else None
    finally:
        dialog.deleteLater()
