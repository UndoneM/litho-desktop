"""GDS 整版浏览和局部编辑。所有几何运算使用掩模侧 nm。"""
from pathlib import Path
from copy import deepcopy
import math
import multiprocessing

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt

from reticle_worker import serve, BACKGROUND, COLORS, square, grid_window


def length(v):
    if abs(v) >= 1e6:
        return f"{v/1e6:.8g} mm"
    if abs(v) >= 1000:
        return f"{v/1000:.8g} µm"
    return f"{v:.8g} nm"


def button(text, fn, primary=False):
    b = W.QPushButton(text)
    b.setAutoDefault(False)
    b.setProperty("primary", primary)
    b.clicked.connect(lambda: fn())
    return b


def number(v, lo, hi, decimals=3):
    b = W.QDoubleSpinBox()
    b.setDecimals(decimals)
    b.setRange(lo, hi)
    b.setValue(v)
    b.setKeyboardTracking(False)
    return b


class Canvas(W.QWidget):
    def __init__(self, doc):
        super().__init__()
        self.doc = doc
        self.setMinimumSize(445, 400)
        self.setMouseTracking(True)
        self.cx = self.cy = 0.
        self.pitch = 250000.
        self.image = self.start = self.drag = None
        self.caption = ""
        self.setCursor(Qt.CrossCursor)

    def world(self, p):
        return (self.cx + (p.x()-self.width()/2)*self.pitch,
                self.cy - (p.y()-self.height()/2)*self.pitch)

    def pixel(self, x, y):
        return C.QPointF((x-self.cx)/self.pitch+self.width()/2,
                         (self.cy-y)/self.pitch+self.height()/2)

    def limits(self):
        x, y = self.world(C.QPointF(0, self.height()))
        u, v = self.world(C.QPointF(self.width(), 0))
        return x, y, u, v

    def rect_of(self, box):
        x, y, u, v = box
        return C.QRectF(self.pixel(x,v), self.pixel(u,y))

    def fit(self, box):
        x,y,u,v = box
        self.cx, self.cy = (x+u)/2, (y+v)/2
        self.pitch = max((u-x)/self.width(), (v-y)/self.height(), .001)*1.13
        self.changed()

    def changed(self):
        self.update()
        self.doc.schedule()

    def resizeEvent(self, event):
        if self.image:
            self.changed()

    def zoom(self, scale, pos=None):
        if pos is None:
            pos = C.QPointF(self.width()/2,self.height()/2)
        x, y = self.world(pos)
        self.pitch = min(1e9, max(.001, self.pitch/scale))
        u, v = self.world(pos)
        self.cx += x-u
        self.cy += y-v
        self.changed()

    def wheelEvent(self, e):
        self.zoom(1.65**(e.angleDelta().y()/120), e.position())
        e.accept()

    def mousePressEvent(self, e):
        self.start = self.drag = e.position()
        self.roi = (e.button()==Qt.LeftButton and self.doc.draw_roi.isChecked()
                    and not e.modifiers() & Qt.ShiftModifier)
        self.frame = self.roi or e.button()==Qt.RightButton or bool(e.modifiers() & Qt.ShiftModifier)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.drag is not None:
            v = pos-self.drag
            self.drag = pos
            if self.frame:
                self.update()
            else:
                self.cx -= v.x()*self.pitch
                self.cy += v.y()*self.pitch
                self.changed()
        x, y = self.world(pos)
        self.doc.coords.setText(f"X {x/1e6:+.9f}    Y {y/1e6:+.9f} mm")

    def mouseReleaseEvent(self, e):
        if self.start is None:
            return
        p = e.position()
        if (p-self.start).manhattanLength()<4:
            self.doc.locate(self.world(p))
        elif self.frame:
            x, y = self.world(self.start)
            u, v = self.world(p)
            box = min(x,u), min(y,v), max(x,u), max(y,v)
            if self.roi:
                self.doc.set_roi(box)
            else:
                self.doc.locate(((x+u)/2,(y+v)/2))
                self.fit(box)
        self.start = self.drag = None
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.doc.locate(self.world(e.position()))
        self.doc.focus_edit()
        self.start = self.drag = None

    def paintEvent(self, e):
        with G.QPainter(self) as p:
            p.fillRect(self.rect(),G.QColor(BACKGROUND))
            if not self.doc.bounds:
                p.setPen(G.QColor("#b3cddc"))
                p.drawText(self.rect(), Qt.AlignCenter, "打开 GDSII 文件，查看整版图形和单元层级")
                return
            if self.image:
                dest = self.rect_of(self.image_box)
                if .04 < dest.width()/self.width() < 25:
                    p.drawImage(dest, self.image)
            def mark(box, color, dashed=False):
                rect = self.rect_of(box)
                if rect.width()<3 and rect.height()<3:
                    p.setPen(G.QPen(G.QColor(color),2))
                    p.drawEllipse(rect.center(), 2, 2)
                elif rect.intersects(C.QRectF(self.rect())):
                    p.setPen(G.QPen(G.QColor(color),1.4,Qt.DashLine if dashed else Qt.SolidLine))
                    p.drawRect(rect)
            mark(self.doc.bounds,"#93adc0")
            for patch in self.doc.history:
                if patch["spec"] in self.doc.visible_specs:
                    mark(patch["box"],"#e986ff",True)
            center = self.doc.center()
            mark(square(center, self.doc.side.value()),"#ffb744")
            mark(self.doc.roi_box(),"#faffff",True)
            cursor = self.pixel(*center)
            p.setPen(G.QPen(G.QColor("#ffb744"),1))
            if self.rect().contains(cursor.toPoint()):
                p.drawLine(cursor-C.QPointF(8,0),cursor+C.QPointF(8,0))
                p.drawLine(cursor-C.QPointF(0,8),cursor+C.QPointF(0,8))
            if self.drag is not None and self.frame:
                rect = C.QRectF(self.start, self.drag).normalized()
                p.setPen(G.QPen(G.QColor("#fff4ca"), 1.5, Qt.DashLine))
                p.fillRect(rect, G.QColor(255,185,85,42))
                p.drawRect(rect)
                if self.roi:
                    w, h = rect.width()*self.pitch, rect.height()*self.pitch
                    mag = self.doc.mag.value()
                    label = (f"掩模 {length(w)} × {length(h)}    /    "
                             f"晶圆 {length(w/mag)} × {length(h/mag)}")
                    p.fillRect(4,34,p.fontMetrics().horizontalAdvance(label)+18,26,G.QColor("#173c54"))
                    p.drawText(12,52,label)
            span = self.pitch*130
            base = 10**math.floor(math.log10(span))
            span = base*max(t for t in (1,2,5) if t<=span/base)
            p.fillRect(0,0,self.width(),30,G.QColor(10,31,50,215))
            p.setPen(G.QColor("#e9f5ff"))
            p.drawText(12,20,self.caption)
            p.drawText(self.width()-88,20,"+X →  +Y ↑")
            y = self.height()-14
            p.fillRect(0,y-28,166,42,G.QColor(10,31,50,210))
            p.drawText(15,y-8,length(span))
            p.setPen(G.QPen(G.QColor("#d4edf7"),2))
            p.drawLine(15,y,15+round(span/self.pitch),y)


class Editor(W.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.c = deepcopy(c)
        self.setWindowTitle("计算光刻工具  ·  GDS 整版 CAD")
        self.resize(1240,820)
        self.result_config = self.pipe = self.process = self.busy = None
        self.history, self.redo_stack, self.saved = [], [], ()
        self.path = self.bounds = self.name = None
        self.visible_specs = {}
        self.dbu = 1.
        self.pending = False
        self.revision = 0
        self.failed_edit = None
        self.timer = C.QTimer(self, interval=18)
        self.timer.timeout.connect(self.poll)
        self.delay = C.QTimer(self, singleShot=True, interval=80)
        self.delay.timeout.connect(self.render)
        self.setStyleSheet("""
            QDialog {background:#eef4f8}
            QLabel,QCheckBox {color:#163951}
            QLabel#heading {color:#17566c;font-weight:bold}
            QComboBox,QDoubleSpinBox,QListWidget,QPushButton {color:#173753;background:#fff;
                border:1px solid #bad1df;border-radius:4px;padding:4px 6px}
            QListWidget::item:selected {background:#d6eeef;color:#13494e}
            QPushButton:hover{background:#def3f4}
            QPushButton[primary="true"]{background:#007f7d;color:white;border-color:#007f7d}
            QPushButton:disabled{background:#e3ebf0;color:#91a8b7;border-color:#d1dfe7}
            QScrollArea {border:none}
        """)
        root = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        root.addLayout(bar)
        self.load = button("打开 GDSII…", self.open, True)
        self.fit = button("整版",self.home)
        self.zoom_in = button("放大",lambda:self.canvas.zoom(2))
        self.zoom_out = button("缩小",lambda:self.canvas.zoom(.5))
        self.undo = button("撤销",lambda:self.change_history(False))
        self.redo = button("重做",lambda:self.change_history(True))
        self.save = button("整版另存为…",self.save_as,True)
        for b in (self.load,self.fit,self.zoom_in,self.zoom_out,self.undo,self.redo):
            bar.addWidget(b)
        self.meta = W.QLabel("掩模坐标  ·  支持层级阵列")
        self.meta.setToolTip("DBU 是源文件中一个坐标单位的物理长度。整版保存按此精度取整。")
        self.meta.setAlignment(Qt.AlignCenter)
        bar.addWidget(self.meta,1)
        bar.addWidget(self.save)
        body = W.QHBoxLayout()
        root.addLayout(body,1)
        self.canvas = Canvas(self)
        body.addWidget(self.canvas,1)
        side = W.QScrollArea()
        side.setFixedWidth(326)
        side.setWidgetResizable(True)
        body.addWidget(side)
        self.fields = panel = W.QWidget()
        side.setWidget(panel)
        f = W.QVBoxLayout(panel)
        f.setContentsMargins(4,2,6,2)
        f.setSpacing(6)
        def title(text):
            label = W.QLabel(text)
            label.setObjectName("heading")
            f.addWidget(label)
        def row(*widgets):
            r = W.QHBoxLayout()
            for widget in widgets:
                r.addWidget(widget if not isinstance(widget,str) else W.QLabel(widget))
            f.addLayout(r)
        title("01    源单元与显示图层")
        self.cells = W.QComboBox()
        self.cells.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cells.currentIndexChanged.connect(self.choose_cell)
        f.addWidget(self.cells)
        self.layers = W.QListWidget()
        self.layers.setFixedHeight(95)
        self.layers.itemChanged.connect(self.schedule)
        self.layers.currentRowChanged.connect(self.layer_changed)
        f.addWidget(self.layers)
        row(button("全部显示", lambda:self.select(True)),button("仅显示当前层", lambda:self.select(False)))
        title("02    按掩模坐标定位")
        self.x, self.y = (number(0, -1e6,1e6,9) for _ in range(2))
        form = W.QFormLayout()
        for label, widget in [("X / mm",self.x),("Y / mm",self.y)]:
            form.addRow(label, widget)
        f.addLayout(form)
        row(button("定位首个图形",self.first),button("跳到坐标",self.focus_edit))
        title("03    局部矢量编辑  ·  橙框")
        self.side = number(4000, .001, 1e9, 3)
        row("掩模边长 / nm",self.side)
        self.edit = button("编辑当前层", self.edit_region,True)
        f.addWidget(self.edit)
        self.changes = W.QComboBox()
        self.changes.activated.connect(self.jump_patch)
        f.addWidget(self.changes)
        title("04    提取曝光窗口  ·  白色虚线")
        self.draw_roi = button("框选曝光", self.toggle_roi)
        self.draw_roi.setCheckable(True)
        self.draw_roi.setStyleSheet("QPushButton:checked{background:#ffcd77;color:#172e46;}")
        self.focus_roi = button("查看选区",lambda:self.canvas.fit(self.roi_box()))
        row(self.draw_roi,self.focus_roi)
        self.wafer = number(c.get("size",256),.001,1e12,3)
        self.roi_h = number(c.get("size",256),.001,1e12,3)
        self.mag = number(c.get("mag",4),.001,1000,4)
        self.mag.setToolTip("只用于将 GDS 源坐标换算为晶圆尺寸，四倍掩模填 4，晶圆侧文件填 1。")
        self.mode = W.QComboBox()
        self.mode.addItems(["矢量图形", "栅格墨迹"])
        params = W.QFormLayout()
        params.addRow("晶圆宽 / nm",self.wafer)
        params.addRow("晶圆高 / nm",self.roi_h)
        params.addRow("GDS / 晶圆倍率",self.mag)
        params.addRow("合并勾选层",self.mode)
        f.addLayout(params)
        self.roi_info = W.QLabel()
        self.roi_info.setWordWrap(True)
        self.roi_info.setMaximumWidth(290)
        f.addWidget(self.roi_info)
        self.extract = button("将选区用于曝光", self.to_wafer,True)
        f.addWidget(self.extract)
        f.addStretch()
        for box in (self.x,self.y,self.wafer,self.roi_h,self.mag,self.side):
            box.valueChanged.connect(self.changed)
        self.coords = W.QLabel()
        self.coords.setMinimumWidth(285)
        self.status = W.QLabel("打开文件后，滚轮缩放，拖动平移，右键框选放大，双击进入局部。")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        bottom = W.QHBoxLayout()
        bottom.addWidget(self.status,1)
        bottom.addWidget(self.coords)
        self.cancel = button("停止并关闭源库",self.abort)
        bottom.addWidget(self.cancel)
        bottom.addWidget(button("关闭",self.reject))
        root.addLayout(bottom)
        self.changed()
        self.sync()

    def dirty(self):
        return tuple(self.history) != self.saved

    def discard(self):
        return not self.dirty() or W.QMessageBox.question(
            self, "整版改动尚未另存", "离开会丢弃尚未另存的整版改动。仍要继续吗？",
            W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No)==W.QMessageBox.Yes

    def done(self, result):
        if self.busy == "save":
            self.status.setText("正在写入副本，请等待保存完成。")
            return
        if self.discard():
            self.shutdown()
            super().done(result)

    def shutdown(self):
        self.timer.stop()
        self.delay.stop()
        if self.pipe:
            self.pipe.close()
            self.pipe = None
        if self.process and self.process.pid:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(.5)
            if not self.process.is_alive():
                self.process.close()
        self.process = self.busy = self.bounds = None
        self.pending = False

    def abort(self):
        if self.busy == "save":
            return
        self.shutdown()
        self.canvas.image = None
        self.meta.setText("未载入源文件")
        self.status.setText("已停止读取，原文件未修改。")
        self.canvas.update()
        self.sync()

    def sync(self):
        idle = not self.busy
        enabled = self.bounds is not None and self.pipe is not None
        self.load.setEnabled(idle)
        self.save.setEnabled(idle and enabled)
        self.undo.setEnabled(idle and bool(self.history) and enabled)
        self.redo.setEnabled(idle and bool(self.redo_stack) and enabled)
        self.fields.setEnabled(bool(self.pipe) and self.busy in (None, "view"))
        self.fields.setToolTip("勾选控制显示和曝光，当前行指定编辑图层。")
        self.cells.setEnabled(not self.history and not self.redo_stack and idle)
        self.cells.setToolTip("存在编辑记录时固定当前单元。请整版另存后打开副本，再切换单元。")
        self.edit.setEnabled(idle and enabled)
        self.focus_roi.setEnabled(enabled)
        self.extract.setEnabled(idle and enabled and self.roi_valid)
        self.cancel.setVisible(self.busy in ("open","cell","edit","extract") and not self.history)
        for btn in (self.fit, self.zoom_in, self.zoom_out):
            btn.setEnabled(enabled)
        self.canvas.setEnabled(enabled and self.busy in (None,"view"))

    def center(self):
        return round(self.x.value()*1e6, 3), round(self.y.value()*1e6, 3)

    def locate(self, pos):
        self.x.setValue(pos[0]/1e6)
        self.y.setValue(pos[1]/1e6)
        self.canvas.update()

    def roi_box(self):
        x,y = self.center()
        dx,dy = self.wafer.value()*self.mag.value()/2, self.roi_h.value()*self.mag.value()/2
        return x-dx, y-dy, x+dx, y+dy

    def toggle_roi(self):
        self.status.setText("左键拖出曝光矩形。中键平移，右键框选放大。" if self.draw_roi.isChecked()
                            else "单击定位，拖动平移，滚轮缩放。双击进入局部。")

    def set_roi(self, box):
        x,y,u,v = box
        if min(u-x,v-y) < .001*self.mag.value():
            self.status.setText("请框选有宽度和高度的区域。")
            return
        self.locate(((x+u)/2,(y+v)/2))
        self.wafer.setValue((u-x)/self.mag.value())
        self.roi_h.setValue((v-y)/self.mag.value())
        self.draw_roi.setChecked(False)
        self.status.setText("已框选曝光窗口。"+self.roi_info.text())

    def changed(self):
        w,h = self.wafer.value(), self.roi_h.value()
        side = max(w,h,32.)
        self.roi_valid = side <= 4096
        n = self.c.get("n",256)
        min_grid = 4*side*self.c.get("na",.33)/self.c.get("wavelength",13.5)
        if not self.roi_valid:
            msg = "选区过大。请放大并重新框选，晶圆侧最长边须 ≤ 4096 nm。"
        elif min_grid >= n - 1e-10:
            msg = f"光学采样不足，请缩小窗口或把网格调至大于 {min_grid:.2f}。"
            self.roi_valid = False
        else:
            msg = f"计算域 {side:g} nm，{side/n:.4g} nm/格。矩形外补暗。"
        self.roi_info.setText(msg)
        self.roi_info.setStyleSheet("color:#306675" if self.roi_valid else "color:#a14a11")
        self.extract.setEnabled(self.roi_valid and bool(self.bounds) and not self.busy)
        self.canvas.update()

    def home(self):
        if self.bounds:
            boxes = [self.bounds] + [patch["box"] for patch in self.history]
            self.canvas.fit(tuple(fn(b[k] for b in boxes) for k,fn in enumerate((min,min,max,max))))

    def focus_edit(self):
        if self.bounds:
            self.canvas.fit(square(self.center(), self.side.value()*1.25))

    def select(self, all_layers):
        with C.QSignalBlocker(self.layers):
            for k in range(self.layers.count()):
                self.layers.item(k).setCheckState(Qt.Checked if all_layers or k==self.layers.currentRow()
                                                 else Qt.Unchecked)
        self.schedule()

    def current_spec(self):
        item = self.layers.currentItem()
        return tuple(item.data(Qt.UserRole)) if item else None

    def layer_changed(self):
        spec = self.current_spec()
        if spec:
            self.edit.setText(f"编辑橙框内的 {spec[0]} / {spec[1]} 层")

    def first(self):
        if self.bounds and not self.busy and self.visible_specs:
            self.request("first", set(self.visible_specs))

    def choose_cell(self, i):
        if i < 0 or self.history or self.busy:
            return
        self.name = self.names[i]
        self.meta.setText("正在建立单元索引…")
        self.canvas.image = self.bounds = None
        self.pending = False
        self.delay.stop()
        self.status.setText("正在建立单元索引…")
        self.request("cell",self.name)

    def open(self):
        path,_ = W.QFileDialog.getOpenFileName(self,"打开整版 GDSII","","GDSII (*.gds *.gdsii *.str)")
        if path and self.discard():
            self.load_file(path)

    def load_file(self, path):
        self.shutdown()
        self.path = Path(path).resolve()
        self.history, self.redo_stack, self.saved = [], [], ()
        self.failed_edit = None
        self.update_changes()
        self.canvas.image = None
        self.canvas.caption = ""
        self.canvas.update()
        self.cells.clear()
        self.layers.clear()
        self.busy = "open"
        self.status.setText("正在读取完整 GDS 库…")
        self.meta.setText("正在打开文件…")
        self.sync()
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        try:
            self.process = ctx.Process(target=serve, args=(child, str(self.path)), daemon=True)
            self.process.start()
            self.timer.start()
        except Exception as exc:
            self.abort()
            self.status.setText(str(exc))
        finally:
            child.close()

    def request(self, op, *args):
        if not self.pipe or self.busy:
            return
        self.busy = op
        self.sync()
        try:
            self.pipe.send((op,args))
        except (OSError, EOFError):
            self.fail("读取进程已退出。")

    def fail(self, message):
        self.shutdown()
        self.status.setText(message)
        self.sync()

    def poll(self):
        try:
            if not self.pipe or not self.pipe.poll():
                if self.process and not self.process.is_alive():
                    self.fail("读取进程已退出，请检查可用内存与文件。")
                return
            op,data = self.pipe.recv()
        except (OSError,EOFError):
            self.fail("读取进程已退出，请检查可用内存与文件。")
            return
        prev, self.busy = self.busy, None
        if op=="fatal":
            self.fail(data)
            return
        if op=="error":
            if prev=="commit" and self.failed_edit:
                self.busy = "editing"
                W.QMessageBox.warning(self,"无法写入编辑窗口",data+"。请修改后重试。")
                self.modify(*self.failed_edit)
                self.sync()
                if self.pending and not self.busy:
                    self.delay.start()
                return
            if prev=="edit" and "2 万图元" in data:
                data = "编辑框内图形过多。请减小掩模边长后再编辑，单次最多 2 万图元、50 万顶点。"
            self.status.setText(data)
            if prev=="history":
                self.history, self.redo_stack = self.previous
                self.update_changes()
            if prev=="cell":
                self.bounds = None
                self.meta.setText("当前单元读取失败，请更换单元")
                self.pending = False
                self.canvas.update()
        elif op=="open":
            self.names, top_count, specs, self.dbu = data
            self.setWindowTitle(f"GDS 整版 CAD   ·   {self.path.name}")
            with C.QSignalBlocker(self.cells):
                self.cells.addItems([name+("  · 顶层" if k<top_count else "")
                                     for k,name in enumerate(self.names)])
            self.top_count = top_count
            with C.QSignalBlocker(self.layers):
                for k, spec in enumerate(specs):
                    item = W.QListWidgetItem(f"  {spec[0]} / {spec[1]}",self.layers)
                    item.setData(Qt.UserRole,spec)
                    pix = G.QPixmap(13,13)
                    pix.fill(G.QColor(COLORS[k%len(COLORS)]))
                    item.setIcon(G.QIcon(pix))
                    item.setCheckState(Qt.Checked)
            self.layers.setCurrentRow(0)
            self.choose_cell(0)
        elif op=="cell":
            if data is None:
                self.bounds = (-52e6,-66e6,52e6,66e6)
                self.status.setText("空单元，显示 104 × 132 mm 参考范围。")
            else:
                (x,y),(u,v) = data
                self.bounds = (x,y,u,v)
                self.status.setText("单击定位，拖动平移，右键框选放大，双击进入局部。白色虚线为曝光区。")
            x,y,u,v = self.bounds
            self.meta.setText(f"{length(u-x)} × {length(v-y)}   ·   DBU {self.dbu:g} nm")
            self.locate(((x+u)/2,(y+v)/2))
            self.home()
        elif op=="view":
            raw, caption = data
            rev, box, w,h = self.requested
            if rev==self.revision:
                self.canvas.image = G.QImage(raw,w,h,w*4,G.QImage.Format_RGB32).copy()
                self.canvas.image_box = box
                self.canvas.caption = caption
                self.canvas.update()
        elif op=="first":
            self.locate(data)
            self.focus_edit()
        elif op=="edit":
            self.busy = "editing"
            self.modify(*data)
        elif op=="commit":
            self.failed_edit = None
            self.history.append(data)
            self.redo_stack.clear()
            self.update_changes()
            self.schedule()
            self.status.setText("已更新局部图形。紫框为改动位置，请另存整版以保留修改。")
        elif op=="history":
            self.schedule()
            self.status.setText("已更新整版编辑记录。")
        elif op=="save":
            self.saved = tuple(self.history)
            self.status.setText(f"已另存完整 GDS   ·   {data}")
        elif op=="extract":
            self.status.setText("窗口提取完成。")
            self.result_config = dict(self.c, **data)
            self.result_config.pop("mask_reference", None)
            self.accept()
            return
        self.sync()
        if self.pending and not self.busy:
            self.delay.start(1)

    def schedule(self):
        if not self.bounds:
            return
        self.revision += 1
        self.pending = True
        self.visible_specs = {tuple(it.data(Qt.UserRole)): COLORS[i%len(COLORS)]
                              for i in range(self.layers.count())
                              if (it:=self.layers.item(i)).checkState()==Qt.Checked}
        self.delay.start()

    def render(self):
        if self.busy or not self.bounds:
            return
        self.pending = False
        box = self.canvas.limits()
        w,h = min(self.canvas.width(), 4096), min(self.canvas.height(),4096)
        self.requested = self.revision, box, w,h
        self.request("view", self.visible_specs, box,w,h)

    def edit_region(self):
        if not self.bounds or not self.current_spec():
            return
        if self.cells.currentIndex() >= self.top_count:
            if W.QMessageBox.question(self,"编辑共享单元",
                    "当前是子单元。另存时所有引用它的位置都会更新。只改一处请从顶层定位。继续吗？",
                    W.QMessageBox.Yes | W.QMessageBox.No,W.QMessageBox.No)!=W.QMessageBox.Yes:
                return
        self.layers.currentItem().setCheckState(Qt.Checked)
        self.status.setText("正在提取单层矢量图形…")
        center, side = grid_window(self.center(), self.side.value(), self.dbu)
        self.locate(center)
        self.side.setValue(side)
        self.request("edit",self.current_spec(),self.center(),self.side.value(),1024)

    def modify(self, cfg, spec, center):
        import cad_ui
        self.delay.stop()
        dlg = cad_ui.Editor(self, cfg, mask=True)
        dlg.setWindowTitle(f"掩模局部编辑  ·  层 {spec[0]} / {spec[1]}   ·   局部原点 "
                           f"({center[0]:.3f}, {center[1]:.3f}) nm   ·   写入精度 {self.dbu:g} nm")
        dlg.step.setValue(self.dbu)
        before = dlg.config()
        self.status.setText("橙框外的图形保留原样。")
        accepted = dlg.exec()==W.QDialog.Accepted
        self.busy = None
        if accepted:
            edited = dlg.config()
            if before["layout"] != edited["layout"] or self.failed_edit is not None:
                self.failed_edit = (edited,spec,center)
                self.request("commit",edited,spec,center)
        else:
            self.failed_edit = None
        dlg.deleteLater()

    def update_changes(self):
        self.changes.clear()
        self.changes.addItem(f"编辑记录  ·  {len(self.history)} 处")
        for k, patch in enumerate(self.history):
            x,y,u,v = patch["box"]
            layer, dtype = patch["spec"]
            self.changes.addItem(f"{k+1}   {layer}/{dtype}   {(x+u)/2e6:.6f}, {(y+v)/2e6:.6f} mm")

    def jump_patch(self, i):
        if i:
            patch = self.history[i-1]
            x,y,u,v = patch["box"]
            self.side.setValue(u-x)
            for row in range(self.layers.count()):
                item = self.layers.item(row)
                if tuple(item.data(Qt.UserRole))==patch["spec"]:
                    self.layers.setCurrentRow(row)
                    item.setCheckState(Qt.Checked)
                    break
            self.locate(((x+u)/2,(y+v)/2))
            self.focus_edit()

    def change_history(self, forward):
        self.previous = self.history.copy(), self.redo_stack.copy()
        src,dest = (self.redo_stack,self.history) if forward else (self.history,self.redo_stack)
        dest.append(src.pop())
        self.update_changes()
        self.request("history",self.history)

    def save_as(self):
        path,_ = W.QFileDialog.getSaveFileName(self,"另存整版副本",
              str(self.path.with_name(self.path.stem+"_edited.gds")), "GDSII (*.gds)")
        if not path:
            return
        if not path.lower().endswith((".gds",".gdsii")):
            path += ".gds"
        if Path(path).exists():
            self.status.setText("整版另存需要新文件名，请勿覆盖已有文件。")
            return
        self.status.setText("正在按原数据库精度保存整版副本…")
        self.request("save",path)

    def to_wafer(self):
        if not self.roi_valid or not self.visible_specs:
            self.status.setText("请检查曝光窗口并至少勾选一个图层。")
            return
        w,h = self.wafer.value(),self.roi_h.value()
        self.status.setText("正在按所选图层和倍率提取曝光图形…")
        self.request("extract",set(self.visible_specs),self.center(),max(32,w,h),
                     self.mag.value(),self.c.get("n",256),bool(self.mode.currentIndex()),w,h)


def edit(parent,c):
    dialog = Editor(parent,c)
    try:
        if dialog.exec()==W.QDialog.Accepted:
            return dialog.result_config
    finally:
        dialog.deleteLater()
