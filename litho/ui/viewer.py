"""Shared nanometre image view, profile cursor and full-size inspector."""
from PySide6 import QtWidgets as W, QtGui as G, QtCore as C
from dataclasses import dataclass, field
import zlib
import numpy as np
import pyqtgraph as pg
from litho.ui.ui_terms import METRIC_TIPS
Qt=C.Qt
CM=pg.ColorMap(np.array([0,.22,.48,.7,.88,1]),np.array([[11,24,44],[21,58,103],[15,137,161],[62,203,180],[234,222,111],[255,251,223]]))


@dataclass(frozen=True)
class _ReadOnlyKey:
    layout: tuple
    # Pin the backing allocation even during preview and source replacement.
    owner: np.ndarray = field(compare=False, repr=False)


def _readonly_key(a):
    # Window freezes published results. A new stack[i] view of the same
    # immutable plane is equivalent, but a writable base or foreign buffer
    # must still be checked for edits.
    a = np.asarray(a)
    owner = a
    while isinstance(owner, np.ndarray) and not owner.flags.writeable:
        if owner.base is None:
            return _ReadOnlyKey((a.ctypes.data, a.shape, a.strides, a.dtype), owner)
        owner = owner.base
    return None


def _content_key(a):
    a = np.asarray(a)
    key = _readonly_key(a)
    if key is not None:
        return key
    buf = memoryview(np.ascontiguousarray(a)).cast('B')
    block = 1 << 20
    return a.shape, a.dtype, tuple(zlib.crc32(buf[i:i+block]) for i in range(0, len(buf), block))


def _indices(a, high):
    # Keep normalization scratch space bounded, including for float64 fields.
    out = np.empty(a.shape, np.uint8)
    dtype = np.result_type(a.dtype, np.float32)
    if a.min() >= 0 and a.max() <= high:
        np.multiply(a, 255./high, dtype=dtype, out=out, casting='unsafe')
        return out
    for start in range(0, len(a), 32):
        rows = slice(start, start+32)
        v = np.multiply(a[rows], 255./high, dtype=dtype)
        np.clip(v, 0, 255, out=v)
        out[rows] = v
    return out


def _edges(inside):
    edge = np.zeros(inside.shape, dtype=bool)
    for a, e in ((inside, edge), (inside.T, edge.T)):
        changed = a[1:] != a[:-1]
        e[1:] |= changed
        e[:-1] |= changed
    edge &= inside
    return edge.view(np.uint8) * 255


def _half(a):
    # Area average instead of decimation so periodic lines cannot disappear.
    if any(n % 2 for n in a.shape):
        a = np.pad(a, [(0, n % 2) for n in a.shape], mode='edge')
    total = a[::2, ::2].astype(np.uint16)
    total += a[1::2, ::2]
    total += a[::2, 1::2]
    total += a[1::2, 1::2]
    total += 2
    total >>= 2
    return total.astype(np.uint8)


def _indexed(pixels, colors):
    image = pg.functions.ndarray_to_qimage(pixels, G.QImage.Format_Indexed8)
    image.setColorTable(colors)
    return image


_COLORS = [G.qRgb(*map(int, rgb)) for rgb in CM.getLookupTable(nPts=256, alpha=False)]
_GOLD = [G.qRgba(255, 183, 86, i) for i in range(256)]
# Boost thin subpixel edges, but leave the resist visible in dense regions.
_FAINT = [G.qRgba(255, 183, 86, min(175, 4*i)) for i in range(256)]


class _Raster(pg.ImageItem):
    """Full-resolution source with lazy, display-only indexed mipmaps."""
    def __init__(self, outline=False):
        super().__init__(axisOrder='row-major')
        self.outline = outline
        self.levels_cache = {}
        self.sigImageChanged.connect(self._invalidate)
        if not outline:
            self.setColorMap(CM)

    def _invalidate(self):
        self.levels_cache = {}

    def _level(self, step):
        if step not in self.levels_cache:
            if step == 1:
                pixels = _edges(self.image) if self.outline else _indices(self.image, self.levels[1])
            else:
                pixels = _half(self._level(step//2).data)
            colors = (_GOLD if step == 1 else _FAINT) if self.outline else _COLORS
            self.levels_cache[step] = _indexed(pixels, colors)
        return self.levels_cache[step]

    def _zoom_edges(self, painter, scale):
        # At high magnification a source pixel may span the entire viewport.
        # Rasterize transitions at screen resolution to keep the line thin.
        rect = self.viewRect().intersected(self.boundingRect())
        if rect.isEmpty():
            return
        h, w = self.image.shape
        def samples(start, length, n):
            count = max(1, int(np.ceil(length*scale)))
            return np.clip((start + (np.arange(count)+.5)*(length/count)).astype(int), 0, n-1)
        x = samples(rect.left(), rect.width(), w)
        y = samples(rect.top(), rect.height(), h)
        pixels = _edges(self.image[np.ix_(y, x)])
        painter.drawImage(rect, _indexed(pixels, _GOLD))

    def paint(self, painter, *args):
        if self.image is None:
            return
        if not self.outline and max(self.image.shape) < 1024:
            return super().paint(painter, *args)
        tr = painter.deviceTransform()
        scale = max(np.hypot(tr.m11(), tr.m12()), np.hypot(tr.m21(), tr.m22()))
        if self.outline and scale >= 2:
            return self._zoom_edges(painter, scale)
        step = 1
        while step*scale <= .32 and step < min(self.image.shape):
            step *= 2
        image = self._level(step)
        # Clip the final partial block instead of stretching odd-sized levels.
        painter.save()
        painter.setClipRect(self.boundingRect(), Qt.IntersectClip)
        painter.drawImage(C.QRectF(0, 0, image.width()*step, image.height()*step), image)
        painter.restore()


def plot():
    a=pg.PlotWidget(background='#ffffff')
    a.setMinimumSize(80,80)
    a.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Expanding)
    for ax in ['bottom','left']:
        a.getAxis(ax).setTextPen('#506579')
        a.getAxis(ax).setPen('#c2d2dc')
    a.getPlotItem().hideButtons()
    a.getPlotItem().setMenuEnabled(False)
    return a
class Panel(W.QFrame):
    cursor=C.Signal(float,float)
    def __init__(self,title,big=False):
        super().__init__()
        self.setObjectName('panel')
        self.data=None
        self.title=title
        lay=W.QVBoxLayout(self);lay.setContentsMargins(9,6,9,6);lay.setSpacing(4)
        self.heading=W.QBoxLayout(W.QBoxLayout.LeftToRight)
        self.heading.setSpacing(2)
        self.header=W.QLabel(title);self.header.setObjectName('caption')
        self.header.setToolTip(title)
        self.heading.addWidget(self.header)
        top=W.QHBoxLayout();top.addStretch()
        self.heading.addLayout(top)
        self.info=W.QLabel();self.info.setObjectName('muted');top.addWidget(self.info)
        for title,cb in [('复位',self.reset),('放大',self.enlarge)]:
            if big and title=='放大':continue
            btn=W.QPushButton(title);btn.setObjectName('textButton');btn.clicked.connect(cb);top.addWidget(btn)
        lay.addLayout(self.heading)
        self.view=a=plot();lay.addWidget(a,1)
        a.setBackground('#0b182c')
        for ax in ['bottom','left']:
            a.getAxis(ax).setTextPen('#a4bcd1');a.getAxis(ax).setPen('#28425a')
        a.getAxis('left').setWidth(37)
        a.setAspectLocked(True)
        self.im = _Raster()
        a.addItem(self.im)
        self.contour = _Raster(outline=True)
        a.addItem(self.contour)
        self._image_key = self._ref_key = None
        self._full_image = None
        self._preview_key = None
        self._full_levels = {}
        self.x=pg.InfiniteLine(angle=90,movable=False,pen='#ffffff60')
        self.y=pg.InfiniteLine(angle=0,movable=False,pen='#ffffff60')
        a.addItem(self.x);a.addItem(self.y)
        a.scene().sigMouseClicked.connect(self.click)
        self.readout=W.QLabel('点击图像读取坐标与强度');self.readout.setObjectName('muted');lay.addWidget(self.readout)
    def resizeEvent(self,event):
        # Give all three panel titles a full row on small displays.
        direction=W.QBoxLayout.TopToBottom if event.size().width()<310 else W.QBoxLayout.LeftToRight
        if self.heading.direction()!=direction:self.heading.setDirection(direction)
        super().resizeEvent(event)
    def preview(self, img, size, fixed=None):
        """Temporarily replace only the displayed field, keeping the full result."""
        # A dose change reuses the same immutable aerial plane. Avoid
        # hashing writable previews or re-uploading an unchanged plane.
        a = np.asarray(img)
        key = _readonly_key(a)
        if key is not None:
            if self._preview_key == (key, size, fixed):
                return
            if (self.im.image is self._full_image and self._image_key == (key, fixed)
                    and self.size_nm == size):
                return
        self._preview_key = (key, size, fixed) if key is not None else None
        high = fixed or max(float(np.max(a)), 1e-10)
        self.im.setImage(a, levels=(0, high), autoLevels=False)
        rect = C.QRectF(-size/2, -size/2, size, size)
        self.im.setRect(rect)
        if getattr(self, 'size_nm', None) != size:
            self.view.setRange(rect, padding=.025)

    def set_data(self,img,size,ref=None,unit='',fixed=None):
        self._preview_key = None
        old = getattr(self, 'size_nm', None)
        self.size_nm, self.data, self.ref, self.unit, self.fixed = size, img, ref, unit, fixed
        rect = C.QRectF(-size/2, -size/2, size, size)
        a = np.asarray(img)
        key = _content_key(a), fixed
        changed = key != self._image_key
        if changed:
            peak = float(np.max(a))
            self._peak_text=f'峰值 {peak:.4g}'
            self._high = fixed or max(peak, 1e-10)
            self._image_key = key
            self._full_levels = {}
        self.info.setText(self._peak_text)
        if changed or self.im.image is not self._full_image:
            self.im.setImage(a, levels=(0, self._high), autoLevels=False)
            self.im.levels_cache = self._full_levels
            self._full_image = self.im.image
            self.im.setRect(rect)
        else:
            # A numerically identical replacement can have a different owner.
            # Release the old stack and bind lazy paints to the current source.
            if self.im.image.base is not a and not isinstance(key[0], _ReadOnlyKey):
                self._full_image = self.im.image = a.view()
            if old != size:
                self.im.setRect(rect)
        self.contour.setVisible(ref is not None)
        if ref is not None:
            ref_key = _content_key(ref)
            if ref_key != self._ref_key:
                self.contour.setImage(np.asarray(ref) >= .5, levels=(0, 1), autoLevels=False)
            if ref_key != self._ref_key or old != size:
                self.contour.setRect(rect)
            self._ref_key = ref_key
        elif self._ref_key is not None:
            self.contour.clear()
            self.contour.levels_cache = {}
            self._ref_key = None
        if old != size:
            self.reset()
        self.mark(self.x.value(), self.y.value())
    def reset(self):
        if self.data is not None:
            d=self.size_nm
            self.view.setRange(C.QRectF(-d/2,-d/2,d,d),padding=.025)
    def click(self,e):
        if self.data is None or e.button()!=Qt.LeftButton:return
        pos=self.view.getViewBox().mapSceneToView(e.scenePos())
        if max(abs(pos.x()),abs(pos.y()))<=self.size_nm/2:
            self.mark(pos.x(),pos.y());self.cursor.emit(pos.x(),pos.y())
    def mark(self,x,y):
        if self.data is None:return
        self.x.setValue(x);self.y.setValue(y)
        n=len(self.data)
        i,j=np.clip(((np.array([y,x])/self.size_nm+.5)*n).astype(int),0,n-1)
        self.readout.setText(f'X {x:.1f}    Y {y:.1f} nm     ·     {float(self.data[i,j]):.5g} {self.unit}')
    def enlarge(self):
        if self.data is None:return
        w=W.QDialog(self);w.setWindowTitle(self.title+'   ·   滚轮缩放，拖动平移')
        w.resize(870,790);v=Panel(self.title,True)
        W.QVBoxLayout(w).addWidget(v);v.set_data(self.data,self.size_nm,self.ref,self.unit,self.fixed)
        v.cursor.connect(self.cursor.emit)
        w.exec();w.deleteLater()

class AxialSection(pg.PlotWidget):
    picked=C.Signal(float)

    def __init__(self):
        super().__init__(background='#0b182c')
        self.setMinimumSize(80,80)
        self.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Expanding)
        self.getPlotItem().hideButtons()
        self.getPlotItem().setMenuEnabled(False)
        for name in ('left','bottom'):
            axis=self.getAxis(name)
            axis.setTextPen('#a4bcd1')
            axis.setPen('#28425a')
            axis.enableAutoSIPrefix(False)
        self.setLabel('left','离焦 Z / nm',color='#a4bcd1')
        self.image=pg.ImageItem(axisOrder='row-major')
        self.image.setColorMap(CM)
        self.focus_line=pg.InfiniteLine(angle=0,pen=pg.mkPen('#ffb756',width=2))
        self.cursor_line=pg.InfiniteLine(angle=90,pen=pg.mkPen('w',style=Qt.DashLine))
        for item in (self.image,self.focus_line,self.cursor_line):
            self.addItem(item)
        self.scene().sigMouseClicked.connect(self.click)
        self.bounds=None
        self._slice = None

    def click(self,event):
        if self.bounds is None or event.button()!=Qt.LeftButton:return
        view=self.getViewBox()
        pos=view.mapSceneToView(event.scenePos())
        if view.sceneBoundingRect().contains(event.scenePos()) and self.bounds.contains(pos):
            self.picked.emit(pos.x())

    def draw_section(self,axis,size,z,values,current,cursor):
        # Map physical Z to uniformly spaced display pixel centres, even for
        # irregular focus steps. Keep all lateral samples and the original peak.
        self.focus_line.setValue(current)
        self.cursor_line.setValue(cursor)
        if (self._slice is not None and axis == self.axis and size == self.bounds.width()
                and np.array_equal(z, self._z) and np.array_equal(values, self._slice)):
            return self._peak
        # Only retain a copy of the selected section, never the whole stack.
        self._z, self._slice = z.copy(), values.copy()
        values = self._slice
        intervals=len(z)-1
        rows=intervals*max(1,(512+intervals-1)//intervals)+1
        grid=np.linspace(z[0],z[-1],rows)
        hi=np.searchsorted(z,grid).clip(1,len(z)-1)
        lo=hi-1
        weight=((grid-z[lo])/(z[hi]-z[lo]))[:,None]
        pixels=values[lo]*(1-weight)+values[hi]*weight
        peak=max(float(values.max()),1e-10)
        self.image.setImage(pixels,levels=(0,peak),autoLevels=False)
        dz=grid[1]-grid[0]
        bounds=C.QRectF(-size/2,z[0]-dz/2,size,z[-1]-z[0]+dz)
        self.image.setRect(bounds)
        if bounds!=self.bounds or axis!=self.axis:
            self.setLabel('bottom',axis+' / nm',color='#a4bcd1')
            self.setRange(bounds,padding=.012)
            self.bounds,self.axis=bounds,axis
        self._peak = peak
        return peak


class Viewer(W.QWidget):
    request_stack=C.Signal()

    def __init__(self):
        super().__init__()
        grid=W.QGridLayout(self);grid.setContentsMargins(0,6,0,0);grid.setSpacing(8)
        self.views=[Panel(x) for x in ['掩模振幅','归一化空中像','显影响应 · 金线为目标']]
        # The wrapped preview message makes the scroll area ask for a
        # height-for-width. Keep the grid's stretch and minimum sizes in
        # charge, independent of plot/table hints and changing peak text.
        for i,v in enumerate(self.views):
            v.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
            v.view.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Ignored)
            grid.addWidget(v,0,i);v.cursor.connect(self.locate);grid.setColumnStretch(i,1)
        grid.setRowStretch(0,3);grid.setRowStretch(1,2)
        bottom=W.QFrame();bottom.setObjectName('panel');box=W.QVBoxLayout(bottom);box.setContentsMargins(9,4,9,6)
        row=W.QHBoxLayout()
        self.label=W.QLabel('截面');self.label.setObjectName('caption');row.addWidget(self.label)
        self.direction=W.QComboBox();self.direction.addItems(['沿 X','沿 Y','XOZ 空中像','YOZ 空中像']);row.addWidget(self.direction)
        row.addStretch()
        self.legend=W.QLabel('<font color="#138296">━ 空中像</font>　<font color="#d17d1f">━ 显影</font>　<font color="#8395ac">┄ 目标</font>')
        row.addWidget(self.legend)
        self.scale=W.QLabel('强度 0')
        self.ramp=W.QLabel()
        self.ramp.setFixedSize(56,10)
        stops=', '.join(f'stop:{t} {color.name()}' for t,color in zip(CM.pos,CM.getColors('qcolor')))
        self.ramp.setStyleSheet(f'background:qlineargradient(x1:0,y1:0,x2:1,y2:0,{stops});')
        self.peak=W.QLabel()
        for widget in (self.scale,self.ramp,self.peak):
            row.addWidget(widget)
            widget.hide()
        box.addLayout(row)
        self.pages=W.QStackedWidget()
        box.addWidget(self.pages,1)
        self.trace=plot()
        self.trace.showGrid(x=True,y=True,alpha=.18)
        self._curves = [
            self.trace.plot(pen=pg.mkPen(color, width=1.8, style=style))
            for color, style in [('#8395ac', Qt.DashLine), ('#138296', Qt.SolidLine),
                                 ('#d17d1f', Qt.SolidLine)]
        ]
        for curve in self._curves:
            curve.curve.setCacheMode(W.QGraphicsItem.DeviceCoordinateCache)
        self._profiles = [None]*3
        self._geometry = None
        self.section=AxialSection()
        self.section.picked.connect(self.pick_section)
        empty=W.QWidget()
        self.compute=W.QPushButton('计算轴向截面')
        W.QVBoxLayout(empty).addWidget(self.compute,0,Qt.AlignCenter)
        self.compute.clicked.connect(self.request_stack.emit)
        for page in (self.trace,self.section,empty):
            self.pages.addWidget(page)
        self.stack=None
        grid.addWidget(bottom,1,0,1,2)
        self.direction.currentIndexChanged.connect(lambda _:self.locate(*self.xy))
        self.xy=(0,0)
        self.metrics=W.QTableWidget(3,5)
        self.metrics.setHorizontalHeaderLabels(['nm','CD','EPE','LER','LWR'])
        self.metrics.horizontalHeaderItem(0).setToolTip('各列单位为纳米（nm）。按 H、V 方向和全部目标分别统计。')
        self.metrics.setStyleSheet('QTableWidget{font-size:12px} QHeaderView::section{padding:4px 1px}')
        for col,key in enumerate(('cd','epe','ler','lwr'),1):
            self.metrics.horizontalHeaderItem(col).setToolTip(METRIC_TIPS[key])
        self.views[1].header.setToolTip('空中像（Aerial Image）\n晶圆面上的光强分布，尚未计入光刻胶显影响应。')
        self.metrics.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.metrics.horizontalHeader().setMinimumSectionSize(47)
        self.metrics.horizontalHeader().setSectionResizeMode(0,W.QHeaderView.Fixed)
        self.metrics.setColumnWidth(0,48)
        self.metrics.verticalHeader().setDefaultSectionSize(25)
        self.metrics.verticalHeader().hide()
        self.metrics.setMinimumSize(200,100)
        self.metrics.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Ignored)
        self.metrics.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.metrics.setAlternatingRowColors(True)
        grid.addWidget(self.metrics,1,2)
    def set_stack(self,focus,images,current_focus):
        """Stage the stack for the following update_data, which supplies XY geometry."""
        self.stack=None
        if images is None:return
        z=np.asarray(focus,dtype=float)
        if (z.ndim==1 and len(z)>1 and images.ndim==3 and len(images)==len(z)
                and np.all(np.isfinite(z)) and np.all(np.diff(z)>0)):
            self.stack=(z,images,float(current_focus))

    def pick_section(self,u):
        x,y=self.xy
        if self.direction.currentIndex()==2:self.locate(u,y)
        elif self.direction.currentIndex()==3:self.locate(x,u)

    def update_data(self,c,mask,goal,im,dev,by):
        self.goal=goal
        self.views[0].set_data(mask,c['size'],fixed=1.)
        self.views[1].set_data(im,c['size'])
        self.views[2].set_data(dev['resist'],c['size'],goal,fixed=1.)
        self.locate(*self.xy)
        for i,k in enumerate(['H','V','all']):
            r=by.get(k,{})
            for j,name in enumerate(['','cd','epe','ler','lwr']):
                value=r.get(name)
                t=('合计' if k=='all' else k) if not j else (f'{value:.3f}' if value is not None and np.isfinite(value) else '—')
                item=W.QTableWidgetItem(t);item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(r.get('reason') or (f'{t} nm\n'+METRIC_TIPS[name] if name and t!='—' else ''))
                self.metrics.setItem(i,j,item)
    def locate(self,x,y):
        mode=self.direction.currentIndex()
        axial=mode>=2
        ready=(axial and self.stack is not None and self.views[0].data is not None
               and self.stack[1].shape[1:]==self.goal.shape)
        self.legend.setVisible(not axial)
        for widget in (self.scale,self.ramp,self.peak):
            widget.setVisible(ready)
        self.pages.setCurrentIndex(1 if ready else 2 if axial else 0)
        if self.views[0].data is None:return
        n=len(self.goal);d=self.views[0].size_nm
        x,y=self.xy=np.clip([x,y],-d/2,d/2)
        for p in self.views:p.mark(x,y)
        vert=mode in (1,3)
        i=int(np.clip(((x if vert else y)/d+.5)*n,0,n-1))
        if self._geometry != (n, d):
            self._geometry = (n, d)
            self._positions = (np.arange(n)+.5)*d/n-d/2
            self._profiles = [None]*3
        u = self._positions
        self.label.setText(('X' if vert else 'Y')+f' = {u[i]:.2f} nm')
        if axial:
            if ready:
                z,images,current=self.stack
                values=images[:,:,i] if vert else images[:,i,:]
                peak=self.section.draw_section('Y' if vert else 'X',d,z,values,current,y if vert else x)
                self.peak.setText(f'{peak:.4g}')
                self.scale.setText(f'<font color="#d17d1f">━ Z {current:g} nm</font>　强度 0')
            return
        changed = False
        for j, a in enumerate((self.goal, self.views[1].data, self.views[2].data)):
            line = a[:, i] if vert else a[i, :]
            if self._profiles[j] is None or not np.array_equal(line, self._profiles[j]):
                self._profiles[j] = line.copy()
                self._curves[j].setData(u, self._profiles[j])
                changed = True
        if changed:
            self.trace.enableAutoRange()
