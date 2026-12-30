"""Shared nanometre image view, profile cursor and full-size inspector."""
from PySide6 import QtWidgets as W, QtGui as G, QtCore as C
import numpy as np
import pyqtgraph as pg
Qt=C.Qt
CM=pg.ColorMap(np.array([0,.22,.48,.7,.88,1]),np.array([[11,24,44],[21,58,103],[15,137,161],[62,203,180],[234,222,111],[255,251,223]]))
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
        top=W.QHBoxLayout()
        self.header=W.QLabel(title);self.header.setObjectName('caption')
        top.addWidget(self.header);top.addStretch()
        self.info=W.QLabel();self.info.setObjectName('muted');top.addWidget(self.info)
        for title,cb in [('复位',self.reset),('放大',self.enlarge)]:
            if big and title=='放大':continue
            btn=W.QPushButton(title);btn.setObjectName('textButton');btn.clicked.connect(cb);top.addWidget(btn)
        lay.addLayout(top)
        self.view=a=plot();lay.addWidget(a,1)
        a.setBackground('#0b182c')
        for ax in ['bottom','left']:
            a.getAxis(ax).setTextPen('#a4bcd1');a.getAxis(ax).setPen('#28425a')
        a.getAxis('left').setWidth(37)
        a.setAspectLocked(True)
        self.im=pg.ImageItem(axisOrder='row-major')
        a.addItem(self.im)
        self.im.setColorMap(CM)
        self.contour=pg.IsocurveItem(level=.5,pen=pg.mkPen('#ffb756',width=1.6),axisOrder='row-major')
        a.addItem(self.contour)
        self.x=pg.InfiniteLine(angle=90,movable=False,pen='#ffffff60')
        self.y=pg.InfiniteLine(angle=0,movable=False,pen='#ffffff60')
        a.addItem(self.x);a.addItem(self.y)
        a.scene().sigMouseClicked.connect(self.click)
        self.readout=W.QLabel('点击图像读取坐标与强度');self.readout.setObjectName('muted');lay.addWidget(self.readout)
    def set_data(self,img,size,ref=None,unit='',fixed=None):
        old=getattr(self,'size_nm',None)
        self.size_nm=size;self.data=img;self.ref=ref;self.unit=unit;self.fixed=fixed
        peak=float(np.max(img));self.info.setText(f'峰值 {peak:.4g}')
        self.im.setImage(np.asarray(img,dtype=float),levels=(0,fixed or max(peak,1e-10)),autoLevels=False)
        self.im.setRect(C.QRectF(-size/2,-size/2,size,size))
        self.contour.setVisible(ref is not None)
        if ref is not None:
            self.contour.setData(np.asarray(ref,float));self.contour.setTransform(self.im.transform())
        if old!=size:self.reset()
        self.mark(0.,0.)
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

class Viewer(W.QWidget):
    def __init__(self):
        super().__init__()
        grid=W.QGridLayout(self);grid.setContentsMargins(0,6,0,0);grid.setSpacing(8)
        self.views=[Panel(x) for x in ['掩模振幅','归一化空中像','显影响应 · 金线为目标']]
        for i,v in enumerate(self.views):
            grid.addWidget(v,0,i);v.cursor.connect(self.locate);grid.setColumnStretch(i,1)
        grid.setRowStretch(0,3);grid.setRowStretch(1,2)
        bottom=W.QFrame();bottom.setObjectName('panel');box=W.QVBoxLayout(bottom);box.setContentsMargins(9,4,9,6)
        row=W.QHBoxLayout()
        self.label=W.QLabel('截面');self.label.setObjectName('caption');row.addWidget(self.label)
        self.direction=W.QComboBox();self.direction.addItems(['沿 X','沿 Y']);row.addWidget(self.direction)
        row.addStretch();row.addWidget(W.QLabel('<font color="#138296">━ 空中像</font>　<font color="#d17d1f">━ 显影</font>　<font color="#8395ac">┄ 目标</font>'))
        box.addLayout(row)
        self.trace=plot();box.addWidget(self.trace,1);self.trace.showGrid(x=True,y=True,alpha=.18)
        grid.addWidget(bottom,1,0,1,2)
        self.direction.currentIndexChanged.connect(lambda _:self.locate(*self.xy))
        self.xy=(0,0)
        self.metrics=W.QTableWidget(3,5)
        self.metrics.setHorizontalHeaderLabels(['计量 / nm','CD','EPE','LER','LWR'])
        self.metrics.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.metrics.verticalHeader().hide()
        self.metrics.setMinimumSize(200,100)
        self.metrics.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.metrics.setAlternatingRowColors(True)
        grid.addWidget(self.metrics,1,2)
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
                item=W.QTableWidgetItem(t);item.setTextAlignment(Qt.AlignCenter);item.setToolTip(r.get('reason',''))
                self.metrics.setItem(i,j,item)
    def locate(self,x,y):
        if self.views[0].data is None:return
        n=len(self.goal);d=self.views[0].size_nm
        x,y=self.xy=np.clip([x,y],-d/2,d/2)
        for p in self.views:p.mark(x,y)
        vert=self.direction.currentIndex()
        i=int(np.clip(((x if vert else y)/d+.5)*n,0,n-1))
        u=(np.arange(n)+.5)*d/n-d/2
        self.label.setText(('X' if vert else 'Y')+f' = {u[i]:.2f} nm')
        self.trace.clear()
        for a,color in [(self.goal,'#8395ac'),(self.views[1].data,'#138296'),(self.views[2].data,'#d17d1f')]:
            self.trace.plot(u,a[:,i] if vert else a[i,:],pen=pg.mkPen(color,width=1.8,style=Qt.DashLine if a is self.goal else Qt.SolidLine))
        self.trace.enableAutoRange()

