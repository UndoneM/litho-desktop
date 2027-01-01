"""毫米整版实例与晶圆侧局部窗口。仅在提取窗口时采样。"""
from copy import deepcopy
import math
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt
import litho.imaging.layout as layout

def tile(c):
    a=layout.raster(c)
    if not a.any():raise ValueError("当前版图为空")
    return dict(ink=layout.pack_ink(a>.5,c['size']),mag=c['mag'])

def extract(c,blocks,x,y):
    axis,size=layout.grid(c)
    out=np.zeros((len(axis),len(axis)),bool)
    pitch=c['mag']/1e6
    for b in blocks:
        layer=b['ink']
        d=layer['size']*b['mag']/1e6
        if max(abs(b['x']-x),abs(b['y']-y))>=(d+size*pitch)/2:continue
        n=layout.integer(layer['n'],4096)
        coords=(np.arange(n)+.5-n/2)*(layer['size']/n)
        bits=layout.unpack_ink(layer,coords)
        def indices(delta):
            u=np.floor(((axis*pitch+delta)/d+.5)*n).astype(int)
            keep=np.flatnonzero((u>=0)&(u<n))
            return keep,u[keep]
        ix,sx=indices(x-b['x']);iy,sy=indices(y-b['y'])
        out[np.ix_(iy,ix)] |= bits[np.ix_(sy,sx)]
    if not out.any():raise ValueError("窗口没有覆盖图案。双击右侧实例，再提取局部窗口。")
    return layout.pack_ink(out,size)

class Canvas(W.QWidget):
    def __init__(self,d):
        super().__init__();self.d=d;self.setMinimumSize(450,380);self.last=None
        self.cx=self.cy=0.
    def scale(self):return min(self.width(),self.height())/self.d.span.value()
    def pos(self,x,y):
        return C.QPointF(self.width()/2+(x-self.cx)*self.scale(),self.height()/2-(y-self.cy)*self.scale())
    def wheelEvent(self,e):
        point=e.position()-self.pos(self.cx,self.cy)
        s=self.scale();self.d.span.setValue(self.d.span.value()*1.45**(-e.angleDelta().y()/120))
        delta=1/s-1/self.scale()
        self.cx+=point.x()*delta;self.cy-=point.y()*delta;self.update()
    def mousePressEvent(self,e):self.last=self.first=e.position()
    def mouseMoveEvent(self,e):
        if self.last is None:return
        v=(e.position()-self.last)/self.scale();self.last=e.position()
        self.cx-=v.x();self.cy+=v.y();self.update()
    def mouseReleaseEvent(self,e):
        if (e.position()-self.first).manhattanLength()<4:
            v=(e.position()-self.pos(self.cx,self.cy))/self.scale()
            self.d.x.setValue(self.cx+v.x());self.d.y.setValue(self.cy-v.y())
        self.last=None
    def paintEvent(self,e):
        p=G.QPainter(self);p.fillRect(self.rect(),G.QColor('#0c1c31'))
        d=self.d
        def box(x,y,w,h,color,fill=None):
            a=self.pos(x-w/2,y+h/2);b=self.pos(x+w/2,y-h/2)
            r=C.QRectF(a,b)
            if fill:p.fillRect(r,G.QColor(fill))
            p.setPen(G.QColor(color));p.drawRect(r)
            return r
        box(0,0,d.side.value(),d.side.value(),'#a2b8c8','#243a50')
        box(0,0,d.width_mm.value(),d.height_mm.value(),'#49cdb6','#123440')
        for i,b in enumerate(d.blocks):
            width=b['ink']['size']*b['mag']/1e6
            center=self.pos(b['x'],b['y'])
            if width*self.scale()<6:
                p.setPen(G.QColor('#ffc956'));p.drawEllipse(center,3,3)
            else:
                r=box(b['x'],b['y'],width,width,'#ffc956')
                if r.intersects(C.QRectF(self.rect())):
                    if i not in d.cache:
                        a=layout.unpack_ink(b['ink'],layout.grid(b['ink'])[0])
                        a=np.ascontiguousarray(a[::-1],dtype=np.uint8)*255
                        d.cache[i]=G.QImage(a.data,len(a),len(a),len(a),G.QImage.Format_Grayscale8).copy()
                    p.drawImage(r,d.cache[i])
        x,y=d.x.value(),d.y.value();s=d.c['size']*d.c['mag']/1e6
        box(x,y,s,s,'#ff876a')
        a=self.pos(x,y);p.drawLine(a-C.QPointF(9,0),a+C.QPointF(9,0));p.drawLine(a-C.QPointF(0,9),a+C.QPointF(0,9))
        p.setPen(Qt.white);p.drawText(15,25,'掩模侧  ·  +X →   +Y ↑    |    蓝绿框为图形区    橙色十字为取样中心')
        p.drawText(15,self.height()-14,f'局部窗口 {s*1000:.5g} μm    ·    {len(d.blocks)} 个实例')

class Editor(W.QDialog):
    def __init__(self,parent,c):
        super().__init__(parent);self.c=deepcopy(c);self.cache={}
        r=self.c.get('reticle',{});self.blocks=r.get('blocks',[])
        self.resize(1100,760);self.setWindowTitle('整版导航  ·  掩模侧坐标')
        h=W.QHBoxLayout(self);f=W.QFormLayout();self.canvas=Canvas(self);h.addWidget(self.canvas,1);h.addLayout(f)
        def value(title,k,default,low=-250,high=250):
            w=W.QDoubleSpinBox();w.setDecimals(8);w.setRange(low,high);w.setValue(r.get(k,default))
            w.valueChanged.connect(self.canvas.update);f.addRow(title,w);setattr(self,k,w)
        value('基板边长 / mm','side',152.4,1)
        value('图形区宽 / mm','width_mm',26*c['mag'],.001,1000)
        value('图形区高 / mm','height_mm',33*c['mag'],.001,1000)
        value('视野短边 / mm','span',175,.000001,1000)
        value('中心 X / mm','x',0);value('中心 Y / mm','y',0)
        def btn(title,cb):
            b=W.QPushButton(title);b.clicked.connect(cb);return b
        f.addRow(btn('查看整版',lambda:self.center(True)),btn('定位窗口',lambda:self.center(False)))
        f.addRow(btn('在中心放置当前局部版图',self.add))
        self.list=W.QListWidget();self.list.itemDoubleClicked.connect(self.locate);f.addRow(self.list);self.refresh()
        f.addRow(btn('移除选中实例',self.remove))
        note=W.QLabel('单击取点，拖动平移，滚轮缩放。双击列表定位。实例存为二值栅格，重叠取并集。整版仅用于定位，提取后按局部窗口周期计算，坐标轴平行，未模拟投影翻转。')
        note.setWordWrap(True);note.setMaximumWidth(310);f.addRow(note)
        f.addRow(btn('保存整版',lambda:self.finish(False)),btn('提取并用于曝光',lambda:self.finish(True)))
        f.addRow(btn('取消',self.reject))
    def center(self,full):
        self.canvas.cx=0 if full else self.x.value();self.canvas.cy=0 if full else self.y.value()
        self.span.setValue(self.side.value()*1.12 if full else self.c['size']*self.c['mag']*1.4e-6);self.canvas.update()
    def refresh(self):
        self.list.clear();self.cache.clear()
        for i,b in enumerate(self.blocks):self.list.addItem(f"{i+1:03d}    {b['x']:+.8f}   {b['y']:+.8f}")
        self.canvas.update()
    def locate(self,item):
        b=self.blocks[self.list.row(item)];self.x.setValue(b['x']);self.y.setValue(b['y']);self.center(False)
    def remove(self):
        i=self.list.currentRow()
        if i>=0:self.blocks.pop(i);self.refresh()
    def check(self,b):
        s=b['ink']['size']*b['mag']/1e6
        if abs(b['x'])*2+s>self.width_mm.value() or abs(b['y'])*2+s>self.height_mm.value():
            raise ValueError('局部实例超出有效图形区。')
    def add(self):
        try:
            b=dict(tile(self.c),x=self.x.value(),y=self.y.value());self.check(b)
            self.blocks.append(b);self.refresh();self.list.setCurrentRow(len(self.blocks)-1)
        except ValueError as e:W.QMessageBox.warning(self,'放置失败',str(e))
    def finish(self,take):
        try:
            if max(self.width_mm.value(),self.height_mm.value())>self.side.value():raise ValueError('图形区超出基板。')
            for b in self.blocks:self.check(b)
            if take:self.c.update(pattern='custom',layout={'ink':extract(self.c,self.blocks,self.x.value(),self.y.value())})
            self.c['reticle']=dict({k:getattr(self,k).value() for k in ('side','width_mm','height_mm','x','y','span')},blocks=self.blocks)
            self.accept()
        except ValueError as e:W.QMessageBox.warning(self,'请检查整版配置',str(e))

def edit(parent,c):
    d=Editor(parent,c)
    try:return d.c if d.exec() else None
    finally:d.deleteLater()
