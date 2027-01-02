"""GDS 整版浏览和局部编辑。所有几何运算使用掩模侧 nm。"""
from pathlib import Path
from time import perf_counter
from litho.cad.gds_ui import exposure_grid
from litho.cad.gds_preview_ui import QuickView, Frames
from litho.cad.reticle_fullscreen import FullScreen
from copy import deepcopy
import math
import multiprocessing

import numpy as np

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt

from litho.cad.reticle_worker import serve, BACKGROUND, COLORS, square, grid_window
from litho.core.version import VERSION

TITLE = f"计算光刻研究工具 V{VERSION}  ·  GDS 整版 CAD"
EMPTY = "打开 GDSII 文件，查看整版图形和单元层级"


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
        self.beacons = []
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
        self.doc.schedule(view_only=True)

    def resizeEvent(self, event):
        if self.doc.bounds:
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

    def event(self, event):
        if (event.type() == C.QEvent.DevicePixelRatioChange
                and hasattr(self, "doc") and self.doc.bounds):
            self.changed()
        return super().event(event)

    def draw_image(self, p):
        if self.image:
            dest = self.rect_of(self.image_box)
            # Crop in source coordinates to avoid the raster engine's coordinate
            # limit after a deep wheel zoom. Keep very thin reticles visible.
            if dest.width()>0 and dest.height()>0:
                dest.setWidth(max(1., dest.width()))
                dest.setHeight(max(1., dest.height()))
                clip = dest.intersected(C.QRectF(self.rect()))
                if not clip.isEmpty():
                    sx,sy = self.image.width()/dest.width(), self.image.height()/dest.height()
                    src = C.QRectF((clip.left()-dest.left())*sx,(clip.top()-dest.top())*sy,
                                   clip.width()*sx,clip.height()*sy)
                    p.save()
                    if dest.width() * self.devicePixelRatioF() > 2 * self.image.width():
                        p.setOpacity(.52)
                    p.drawImage(clip,self.image,src)
                    p.restore()

    def paintEvent(self, e):
        with G.QPainter(self) as p:
            p.fillRect(self.rect(),G.QColor(BACKGROUND))
            if not self.doc.bounds:
                p.setPen(G.QColor("#b3cddc"))
                p.drawText(self.rect().adjusted(24,24,-24,-24), Qt.AlignCenter | Qt.TextWordWrap, self.doc.message)
                return
            self.draw_image(p)
            def mark(box, color, dashed=False):
                rect = self.rect_of(box)
                if rect.width()<3 and rect.height()<3:
                    p.setPen(G.QPen(G.QColor(color),2))
                    p.drawEllipse(rect.center(), 2, 2)
                elif rect.intersects(C.QRectF(self.rect())):
                    p.setPen(G.QPen(G.QColor(color),1.4,Qt.DashLine if dashed else Qt.SolidLine))
                    p.drawRect(rect)
            # Keep the reference outline outside the ink, especially on thin rows.
            border = self.rect_of(self.doc.bounds).adjusted(-3,-3,3,3)
            if border.intersects(C.QRectF(self.rect())):
                p.setPen(G.QPen(G.QColor("#65859b"),1,Qt.DotLine))
                p.drawRect(border)
            if self.image and self.beacons:
                p.setPen(G.QPen(G.QColor("#63e6d9"),1.5))
                for x,y in self.beacons:
                    at = self.pixel(x,y)
                    if self.rect().contains(at.toPoint()):
                        p.drawEllipse(at,6,6)
            for patch in self.doc.history:
                if patch["spec"] in self.doc.visible_specs:
                    mark(patch["box"],"#e986ff",True)
            center = self.doc.center()
            if not self.doc.preview_name:
                mark(square(center, self.doc.side.value()),"#ffb744")
                mark(self.doc.roi_box(),"#faffff",True)
            cursor = self.pixel(*center)
            p.setPen(G.QPen(G.QColor("#ffb744"),1))
            if not self.doc.preview_name and self.rect().contains(cursor.toPoint()):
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
            caption = ("正在刷新预览…" if self.doc.pending or self.doc.busy=="frame" else self.caption)
            p.drawText(12,20,p.fontMetrics().elidedText(caption,Qt.ElideRight,self.width()-110))
            if not self.doc.preview_name and not self.doc.ink_pixels and not self.doc.pending and self.doc.busy!="frame":
                area = self.rect().adjusted(28,40,-28,-48)
                p.drawText(area, Qt.AlignCenter | Qt.TextWordWrap, self.doc.hint())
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
        self.setWindowTitle(TITLE)
        self.message = EMPTY
        self.ink_pixels = self.top_count = 0
        self.notice = ""
        self.actual_specs = set()
        self.counts = {}
        self.resize(1240,820)
        self.result_config = self.pipe = self.process = self.busy = None
        self.history, self.redo_stack, self.saved = [], [], ()
        self.previous = None
        self.path = self.bounds = self.name = None
        self.visible_specs = {}
        self.dbu = 1.
        self.pending = False
        self.revision = 0
        self.generation = None
        self.quick = QuickView(self)
        self.quick.ready.connect(self._quick_ready)
        self.quick.progress.connect(self._quick_progress)
        self.meter = self._tile_rev = None
        self.frames = Frames()
        self.preview_name = None
        self.started = self.first_preview = self.first_frame = None
        self._last_tick = 0.
        self._first_cell = False
        self._visible_dirty = True
        self._preserve_preview = False
        self._frame_key = None
        self.failed_edit = None
        self.timer = C.QTimer(self, interval=10)
        self.timer.timeout.connect(self.poll)
        self.delay = C.QTimer(self, singleShot=True, interval=52)
        self.delay.setTimerType(Qt.PreciseTimer)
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
        self.diagnose = button("显示诊断",self.diagnostics)
        self.layer_fit = button("适配可见层",self.fit_layers)
        self.feature = button("定位实际图形",self.first)
        self.feature.setToolTip("在勾选层内寻找一个图形，定位到它的内部并放大。")
        self.layer_fit.setToolTip("只按勾选图层的范围缩放，排除隐藏层里的远端图形。")
        self.zoom_in = button("放大",lambda:self.canvas.zoom(2))
        self.zoom_out = button("缩小",lambda:self.canvas.zoom(.5))
        self.undo = button("撤销",lambda:self.change_history(False))
        self.redo = button("重做",lambda:self.change_history(True))
        self.save = button("整版另存为…",self.save_as,True)
        for b in (self.load,self.fit,self.zoom_in,self.zoom_out,self.undo,self.redo):
            bar.addWidget(b)
        self.meta = W.QLabel("掩模坐标  ·  支持层级阵列")
        self.meta.setToolTip("数据库单位（DBU，Database Unit）是源文件中一个坐标单位的物理长度。整版保存按此精度取整。")
        self.meta.setAlignment(Qt.AlignCenter)
        bar.addWidget(self.meta,1)
        bar.addWidget(self.diagnose)
        bar.addWidget(self.save)
        self.fullscreen = FullScreen(self,bar)
        self.warning = W.QLabel()
        self.warning.setTextFormat(Qt.PlainText)
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("background:#fff1cd;color:#814506;padding:6px")
        self.warning.hide()
        root.addWidget(self.warning)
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
        self.layers.setToolTip("图层（Layer）/ 数据类型（Datatype）。勾选控制显示和曝光，当前行指定编辑图层。")
        self.layers.itemChanged.connect(self.schedule)
        self.layers.currentRowChanged.connect(self.layer_changed)
        f.addWidget(self.layers)
        row(button("全部显示", lambda:self.select(True)),button("仅当前层", lambda:self.select(False)),self.layer_fit)
        self.display_mode = W.QComboBox()
        self.display_mode.addItems(["自动 · 兼顾速度与细节", "精细轮廓", "仅看边线"])
        self.display_mode.setToolTip("精细轮廓允许更多图形，耗时会增加。边线模式便于查看被大面积填充遮住的层。极密集区域仍可能显示分布示意。只影响预览。")
        self.display_mode.currentIndexChanged.connect(self.schedule)
        row("预览方式",self.display_mode)
        title("02    按掩模坐标定位")
        self.x, self.y = (number(0, -1e6,1e6,9) for _ in range(2))
        form = W.QFormLayout()
        for label, widget in [("X / mm",self.x),("Y / mm",self.y)]:
            form.addRow(label, widget)
        f.addLayout(form)
        row(self.feature,button("跳到坐标",self.focus_edit))
        title("03    局部矢量编辑  ·  橙框")
        self.side = number(4000, .001, 1e9, 3)
        self.side.setToolTip("橙框为掩模侧的局部编辑窗口，边界对齐源文件的数据库单位（DBU）网格。")
        row("掩模边长 / nm",self.side)
        self.edit = button("编辑当前层", self.edit_region,True)
        f.addWidget(self.edit)
        self.changes = W.QComboBox()
        self.changes.activated.connect(self.jump_patch)
        f.addWidget(self.changes)
        title("04    提取曝光窗口（ROI）  ·  白色虚线")
        self.draw_roi = button("框选曝光", self.toggle_roi)
        self.draw_roi.setCheckable(True)
        self.draw_roi.setStyleSheet("QPushButton:checked{background:#ffcd77;color:#172e46;}")
        self.focus_roi = button("查看选区",lambda:self.canvas.fit(self.roi_box()))
        row(self.draw_roi,self.focus_roi)
        self.wafer = number(c.get("size",256),.001,1e12,3)
        self.roi_h = number(c.get("size",256),.001,1e12,3)
        self.mag = number(c.get("mag",4),.001,1000,4)
        self.mag.setToolTip("倍率 = GDS 尺寸 ÷ 晶圆尺寸。四倍掩模填 4，晶圆侧文件填 1。")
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
        self.roi_info.setToolTip("像素步长为晶圆侧计算域边长除以每边的采样点数。缩放整版预览不会改变曝光采样。")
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
        # Reserve the row even while idle. Hiding it would resize the canvas
        # and enqueue yet another render after each completed frame.
        self.stage = W.QLabel("等待打开文件")
        self.stage.setFixedWidth(188)
        self.progress = W.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.setStyleSheet("QProgressBar{background:#d4e3ec;border:none;border-radius:4px} QProgressBar::chunk{background:#008985;border-radius:4px}")
        self.progress.setValue(0)
        activity = W.QHBoxLayout()
        activity.addWidget(self.stage)
        activity.addWidget(self.progress,1)
        root.addLayout(activity)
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
        else:
            self.result_config = None
            self.sync()

    def shutdown(self):
        self.previous = None
        self.quick.cancel()
        self.frames.clear()
        self.preview_name = None
        self._first_cell = False
        self._frame_key = None
        self.generation = self.meter = self._tile_rev = None
        self._show_stage("未载入源文件",0)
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

    def clear_document(self, message):
        self.shutdown()
        self.name = self.path = None
        self.message = message
        self.started = self.first_preview = self.first_frame = None
        self.notice = ""
        self.warning.hide()
        self.top_count = self.ink_pixels = 0
        self.visible_specs, self.actual_specs, self.counts = {}, set(), {}
        self.canvas.image = self.canvas.start = self.canvas.drag = None
        self.canvas.caption = ""
        self.canvas.setToolTip("")
        self.coords.clear()
        self.draw_roi.setChecked(False)
        self.cells.clear()
        self.layers.clear()
        self.edit.setText("编辑当前层")
        self.locate((0.,0.))
        self.names = []
        self.result_config = self.failed_edit = None
        self.history, self.redo_stack, self.saved = [], [], ()
        self.update_changes()
        self.setWindowTitle(TITLE)
        self.meta.setText("未载入源文件")
        self.status.setText(message)
        self.canvas.update()
        self.sync()

    def abort(self):
        if self.busy != "save" and self.discard():
            self.clear_document("已停止读取，原文件未修改。")

    def sync(self):
        idle = not self.busy
        ready = self.bounds is not None and self.pipe is not None
        enabled = ready and not self.preview_name
        writable = idle and enabled and not self.notice
        self.load.setEnabled(idle)
        self.save.setEnabled(writable)
        self.undo.setEnabled(writable and bool(self.history))
        self.redo.setEnabled(writable and bool(self.redo_stack))
        self.fields.setEnabled(bool(self.pipe) and self.busy in (None, "frame"))
        self.fields.setToolTip("勾选控制显示和曝光，当前行指定编辑图层。")
        locked = bool(self.history or self.redo_stack)
        self.cells.setEnabled(not locked and idle)
        self.cells.setToolTip("存在编辑记录时固定当前源单元（Cell）。另存后打开副本可切换单元。" if locked else
                              "源单元（Cell）列表中的顶层单元（Top Cell）按估计图形数排序。请确认所选单元确实是设计顶层。")
        self.edit.setEnabled(writable)
        self.focus_roi.setEnabled(enabled)
        self.draw_roi.setEnabled(enabled and not self.notice)
        self.extract.setEnabled(writable and self.roi_valid and bool(self.visible_specs))
        loading = self.busy in ("open","inspect","edit","extract","feature","bounds")
        self.cancel.setVisible((loading or (self.busy=="frame" and self.first_frame is None))
                               and not self.history)
        self.diagnose.setEnabled(bool(self.name) and idle)
        for btn in (self.layer_fit,self.feature):
            btn.setEnabled(enabled and idle and bool(self.visible_specs))
        for btn in (self.fit, self.zoom_in, self.zoom_out, self.canvas):
            btn.setEnabled(ready and (bool(self.preview_name) or self.busy in (None,"frame")))

    def hint(self):
        if not self.visible_specs:
            return "没有勾选图层。请在右侧选择图层。"
        if not self.actual_specs.intersection(self.visible_specs) and not self.history:
            return "当前单元在所选层上没有图形。请点“全部显示”或切换单元。"
        return "当前视野没有可见图形。请试“适配可见层”或“定位实际图形”。"

    def diagnostic_text(self):
        def region(box):
            if box is None:
                return "无"
            x,y,u,v = box
            return f"X [{length(x)}, {length(u)}]    Y [{length(y)}, {length(v)}]"
        def layers(specs):
            return "、".join(f"{l}/{t}" for l,t in sorted(specs)[:20]) + (" …" if len(specs)>20 else "") or "无"
        lines = [f"顶层 {self.top_count} 个，当前单元 {self.name}，数据库单位（DBU） {self.dbu:g} nm",
                 f"当前单元源图层（{len(self.actual_specs)}）  {layers(self.actual_specs)}",
                 f"勾选层（{len(self.visible_specs)}）  {layers(self.visible_specs)}",
                 "源单元范围  " + region(self.bounds)]
        if self.bounds:
            lines += ["当前视窗  " + region(self.canvas.limits()),
                      f"每个屏幕像素对应掩模长度约 {length(self.canvas.pitch)}",
                      "正在刷新预览…" if self.pending or self.busy=="frame" else
                      f"预览中非背景像素 {self.ink_pixels:,}    {self.canvas.caption}"]
            if not self.ink_pixels:
                lines.append(self.hint())
        else:
            lines.append(self.message)
        if self.first_frame is not None:
            early = f"快速概览 {self.first_preview:.2f} 秒，" if self.first_preview is not None else ""
            lines.append(f"从打开文件算起，{early}首个完整视图 {self.first_frame:.2f} 秒。")
        if self.notice:
            lines.append(self.notice)
        lines.append("整版预览用最小标记或密度示意显示微小结构。请放大检查轮廓。诊断仅在本机显示。")
        return "\n\n".join(lines)

    def diagnostics(self):
        dialog = W.QMessageBox(self)
        dialog.setWindowTitle("整版 GDS · 显示诊断")
        dialog.setTextFormat(Qt.PlainText)
        dialog.setText(self.diagnostic_text())
        dialog.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        dialog.exec()
        dialog.deleteLater()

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
        self.roi_n, msg = exposure_grid(self.c, side)
        self.roi_valid = self.roi_n is not None
        if self.roi_valid:
            msg += (f"计算域 {side:.9g} nm，{self.roi_n}²，像素步长 {side/self.roi_n:.4g} nm/格。"
                    "矩形外补暗。细于网格的图形可能丢失。")
        self.roi_info.setText(msg)
        self.roi_info.setStyleSheet("color:#306675" if self.roi_valid else "color:#a14a11")
        self.extract.setEnabled(self.roi_valid and bool(self.bounds) and not self.busy
                                and not self.notice and not self.preview_name and bool(self.visible_specs))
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
            self.request("feature", set(self.visible_specs))

    def fit_layers(self):
        if self.bounds and self.visible_specs and not self.busy:
            self.request("bounds",set(self.visible_specs))

    def choose_cell(self, i):
        if i < 0 or self.history or self.busy:
            return
        self.name = self.names[i]
        self.frames.clear()
        self._frame_key = None
        self._visible_dirty = True
        if not self._first_cell or self.preview_name != self.name:
            self.canvas.image = self.bounds = self.preview_name = None
        self.meta.setText("正在建立单元索引…")
        self.pending = False
        self.delay.stop()
        self.status.setText("正在建立单元索引…")
        self.ink_pixels = 0
        self.visible_specs = {}
        self.actual_specs.clear()
        if not self.preview_name:
            self.canvas.caption = ""
        self.message = "正在建立单元索引…"
        self.canvas.update()
        self.request("inspect",self.name)

    def open(self):
        path,_ = W.QFileDialog.getOpenFileName(self,"打开整版 GDSII","","GDSII (*.gds *.gdsii *.str)")
        if path and self.discard():
            self.load_file(path)

    def _show_stage(self, text, percent=None):
        limit = 0 if percent is None else 100
        if self.progress.maximum() != limit:
            self.progress.setRange(0, limit)
        if percent is not None:
            if self.progress.value() != percent:
                self.progress.setValue(percent)
            if percent:
                text += f"  {percent}%"
        if self.stage.text() != text:
            self.stage.setText(text)

    def _quick_progress(self, value):
        if self.busy == "open" and self._first_cell:
            self._show_stage("生成快速概览",value)

    def _tile(self, data):
        revision, tiles = data
        if self.busy != "frame" or revision != self.revision or revision != self.requested[0]:
            return
        _,box,w,h = self.requested
        c = self.canvas
        for left,top,(th,tw),raw in tiles:
            if not (0 <= left < left+tw <= w and 0 <= top < top+th <= h
                    and len(raw) == tw*th*4):
                continue
            if self._tile_rev != revision:
                base = G.QImage(w,h,G.QImage.Format_RGB32)
                base.fill(G.QColor(BACKGROUND))
                with G.QPainter(base) as painter:
                    painter.scale(w/c.width(),h/c.height())
                    c.draw_image(painter)
                c.image, c.image_box, c.beacons = base, box, []
                self._tile_rev = revision
            with G.QPainter(c.image) as painter:
                painter.drawImage(left,top,G.QImage(raw,tw,th,tw*4,G.QImage.Format_RGB32))
        c.update()

    def _quick_ready(self, name, bounds, image):
        if self.busy not in ("open","inspect") or not self._first_cell:
            return
        if self.name and name != self.name:
            return
        self.first_preview = perf_counter()-self.started
        self.preview_name = name
        self.bounds = self.canvas.image_box = bounds
        x,y,u,v = bounds
        self.locate(((x+u)/2,(y+v)/2))
        self.status.setText(f"快速概览已显示，用时 {self.first_preview:.2f} 秒。后台仍在读取源图形。")
        self.canvas.image = image
        self.canvas.beacons = []
        self.canvas.caption = "快速概览 · 仅示意图形分布，可平移和缩放。完成索引后自动显示细节。"
        self.canvas.fit(bounds)
        self.sync()

    def load_file(self, path):
        self.clear_document("正在读取完整 GDS 库…")
        self.path = Path(path).resolve()
        self.started = perf_counter()
        self._first_cell = True
        self.busy = "open"
        self._show_stage("读取完整 GDS 库…")
        self.quick.start(self.path)
        self.status.setText("正在读取完整 GDS 库…")
        self.meta.setText("正在打开文件…")
        self.sync()
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        try:
            self.generation = ctx.RawValue("I",0)
            self.meter = ctx.RawValue("I",0)
            self.process = ctx.Process(target=serve, args=(child, str(self.path), self.generation, self.meter), daemon=True)
            self.process.start()
            self.timer.start()
        except Exception as exc:
            self.fail(str(exc))
        finally:
            child.close()

    def request(self, op, *args):
        if not self.pipe or self.busy:
            return
        self.busy = op
        if self.meter is not None:
            self.meter.value = 0
        if op in ("inspect","frame"):
            self._tile_rev = None
            self._show_stage("建立空间索引" if op=="inspect" else "绘制当前视野",0)
        self.sync()
        try:
            self.pipe.send((op,args))
        except (OSError, EOFError):
            self.fail("读取进程已退出。")

    def fail(self, message):
        self.clear_document(message)

    def poll(self):
        if self.busy=="open" and self.quick.worker is None:
            # The GDS reader itself does not expose byte progress.
            self._show_stage("读取完整 GDS 库…")
        elif self.meter is not None and self.busy in ("inspect","frame"):
            if self.busy=="inspect":
                self._show_stage("建立空间索引",self.meter.value)
            elif self.requested[0]==self.revision:
                self._show_stage("绘制当前视野",self.meter.value)
        if self.started is not None and self.busy in ("open","inspect"):
            now = perf_counter()
            if now - self._last_tick > .2:
                stage = "正在读取 GDS 图形" if self.busy=="open" else "正在建立空间索引"
                self._last_tick = now
                if self._first_cell:
                    self.meta.setText(f"{stage}   ·   {now-self.started:.1f} 秒")
                    if self.preview_name:
                        self.status.setText(f"已在 {self.first_preview:.2f} 秒显示快速概览。完整数据就绪后可编辑和提取曝光。")
        try:
            if not self.pipe or not self.pipe.poll():
                if self.process and not self.process.is_alive():
                    self.fail("读取进程已退出，请检查可用内存与文件。")
                return
            op,data = self.pipe.recv()
        except (OSError,EOFError):
            self.fail("读取进程已退出，请检查可用内存与文件。")
            return
        if op=="tile":
            self._tile(data)
            return
        prev, self.busy = self.busy, None
        if prev in ("frame","inspect"):
            if op=="error":
                self._show_stage("加载出错",0)
            elif op=="superseded" or (prev=="frame" and self.requested[0]!=self.revision):
                self._show_stage("更新视野…",0)
            else:
                self._show_stage("预览就绪" if op=="frame" else "索引完成",100)
        if op=="error" and prev=="frame" and self.requested[0] != self.revision:
            op = "superseded"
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
                self.previous = None
                self.update_changes()
            if prev in ("inspect","frame"):
                self.canvas.image = None
                self.ink_pixels = 0
                if prev=="inspect":
                    self._first_cell = False
                    self.quick.cancel()
                    self.preview_name = None
                    self.message = data
                    self.bounds = None
                    self.meta.setText("当前单元读取失败，请更换单元")
                    self.pending = False
                else:
                    self.canvas.caption = data
                self.canvas.update()
        elif op=="open":
            self.names, self.top_count, specs, self.dbu, self.counts, self.notice = data
            self.setWindowTitle(f"{TITLE}   ·   {self.path.name}")
            self.warning.setText(self.notice)
            self.warning.setVisible(bool(self.notice))
            with C.QSignalBlocker(self.cells):
                labels = []
                for k,name in enumerate(self.names):
                    count = self.counts.get(name,-1)
                    suffix = "  · 顶层" if k<self.top_count else ""
                    if count>=0:
                        suffix += f"  · 约 {count:,} 个图形" if count else "  · 空单元"
                    labels.append(name+suffix)
                self.cells.addItems(labels)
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
        elif op=="inspect":
            self.quick.cancel()
            old_bounds = self.bounds
            keep_view = self.preview_name == self.name
            self._first_cell = False
            self.preview_name = None
            self.bounds, specs = data
            if keep_view:
                keep_view = self.bounds is not None and np.allclose(self.bounds,old_bounds,rtol=1e-10,atol=1e-5)
                if not keep_view:
                    self.canvas.image = None
            self._visible_dirty = True
            self.actual_specs = set(specs)
            if self.bounds is None:
                self.message = "当前单元为空。请在右侧切换到有图形的单元。"
                self.meta.setText("空单元")
                self.status.setText(self.message)
                self.canvas.update()
            else:
                x,y,u,v = self.bounds
                self.meta.setText(f"{length(u-x)} × {length(v-y)}   ·   DBU {self.dbu:g} nm")
                enabled = []
                active = []
                with C.QSignalBlocker(self.layers):
                    for i in range(self.layers.count()):
                        item = self.layers.item(i)
                        layer = tuple(item.data(Qt.UserRole))
                        exists = layer in self.actual_specs
                        state = "当前单元内有图形" if exists else "此层在当前源单元中为空"
                        item.setToolTip(f"图层（Layer） {layer[0]} / 数据类型（Datatype） {layer[1]}\n{state}")
                        if exists:
                            active.append(i)
                            if item.checkState()==Qt.Checked:
                                enabled.append(i)
                    if not enabled:
                        for i in active:
                            self.layers.item(i).setCheckState(Qt.Checked)
                    if active and self.layers.currentRow() not in (enabled or active):
                        self.layers.setCurrentRow((enabled or active)[0])
                self.layer_changed()
                self.status.setText("已切换至当前单元的有效图层。" if not enabled else
                    (f"库中有 {self.top_count} 个顶层，已按图形数量排序。请核对所选单元。" if self.top_count>1 else
                     "拖动平移，滚轮缩放，右键框选放大。找不到图形时点“定位实际图形”。"))
                if keep_view:
                    self._preserve_preview = True
                    self.schedule()
                else:
                    self.locate(((x+u)/2,(y+v)/2))
                    self.home()
                self.delay.stop()
                self.render()
        elif op=="bounds":
            if data is None:
                self.status.setText("勾选层中没有图形，请切换图层或单元。")
            else:
                self.canvas.fit(data)
                self.status.setText("已按勾选层范围缩放。")
        elif op=="frame":
            raw, caption, ink = data
            rev, box, w,h = self.requested
            if rev==self.revision:
                self.ink_pixels = ink
                self.canvas.image = G.QImage(raw,w,h,w*4,G.QImage.Format_RGB32).copy()
                self.canvas.image_box = box
                self.canvas.beacons = []
                if 0 < ink <= 64:
                    rgb = np.frombuffer(raw,np.uint32).reshape(h,w)
                    rows,cols = np.nonzero(rgb != G.QColor(BACKGROUND).rgb())
                    x,y,u,v = box
                    self.canvas.beacons = list(zip(x+(cols+.5)*(u-x)/w, v-(rows+.5)*(v-y)/h))
                    caption = "青色圆圈标出微小图形，点“定位实际图形”放大  ·  " + caption
                self.canvas.caption = caption
                self.canvas.setToolTip(caption)
                self.frames.put(self._frame_key,self.canvas.image,caption,ink,self.canvas.beacons)
                if self.first_frame is None and self.started is not None:
                    self.first_frame = perf_counter()-self.started
                self.canvas.update()
        elif op=="feature":
            center, box, spec = data
            self.locate(center)
            x,y,u,v = box
            self.canvas.fit(square(center,max(u-x,v-y, self.dbu)*2.4))
            self.status.setText(f"已定位到 {spec[0]} / {spec[1]} 层的图形内部。")
        elif op=="edit":
            self.busy = "editing"
            self.modify(*data)
        elif op=="commit":
            self._invalidate_edited_view()
            self.failed_edit = None
            self.history.append(data)
            self.redo_stack.clear()
            self.update_changes()
            self.schedule()
            self.status.setText("已更新局部图形。紫框为改动位置，请另存整版以保留修改。")
        elif op=="history":
            self.previous = None
            self._invalidate_edited_view()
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
        if self.pending and not self.busy and not self.delay.isActive():
            self.render()

    def schedule(self, *args, view_only=False):
        if not self.bounds or self.preview_name:
            return
        self.revision = (self.revision+1) & 0xffffffff
        if self.generation is not None:
            self.generation.value = self.revision
        self.pending = True
        if not view_only or self._visible_dirty:
            self._visible_dirty = False
            selected = {tuple(it.data(Qt.UserRole)): COLORS[i%len(COLORS)]
                        for i in range(self.layers.count())
                        if (it:=self.layers.item(i)).checkState()==Qt.Checked}
            if selected != self.visible_specs and not self._preserve_preview:
                self.canvas.image = None
                self.ink_pixels = 0
                self.canvas.beacons = []
            self._preserve_preview = False
            self.visible_specs = selected
            self.sync()
        self.canvas.update()
        # Coalesce wheel and drag events, then consume the newest viewport.
        # Returning to a cached view needs no IPC or debounce delay.
        if not self.busy and self.frames.entries and self._reuse(self._key()):
            return
        self.delay.start()

    def _key(self):
        c = self.canvas
        scale = min(c.devicePixelRatioF(),4096/max(c.width(),c.height()))
        return (c.limits(),max(1,round(c.width()*scale)),max(1,round(c.height()*scale)),
                self.display_mode.currentIndex(),tuple(self.visible_specs.items()))

    def _reuse(self, key):
        cached = self.frames.get(key)
        if cached is None:
            return False
        self.delay.stop()
        self.pending = False
        image, self.canvas.caption, self.ink_pixels, self.canvas.beacons = cached
        self._show_stage("预览就绪",100)
        self.canvas.image = G.QImage(image)
        self.canvas.image_box = key[0]
        self.canvas.setToolTip(self.canvas.caption)
        self.canvas.update()
        return True

    def render(self):
        if self.busy or not self.bounds or self.preview_name:
            return
        key = self._key()
        if self._reuse(key):
            return
        self.pending = False
        self._frame_key = key
        box,w,h,mode,_ = key
        self.requested = self.revision, box,w,h
        self.request("frame", self.visible_specs, box,w,h,mode,self.revision)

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
        import litho.cad.cad_ui as cad_ui
        self.delay.stop()
        dlg = cad_ui.Editor(self, cfg, mask=True)
        dlg.setWindowTitle(f"掩模局部编辑  ·  层 {spec[0]} / {spec[1]}   ·   局部原点 "
                           f"({center[0]:.3f}, {center[1]:.3f}) nm   ·   写入精度（DBU） {self.dbu:g} nm")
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

    def _invalidate_edited_view(self):
        # A progressive frame must never seed its unpainted tiles with
        # geometry from a different edit revision.
        self.frames.clear()
        self.canvas.image = None
        self.canvas.beacons = []
        self.canvas.caption = ""
        self.canvas.setToolTip("")
        self.ink_pixels = 0
        self.canvas.update()

    def change_history(self, forward):
        src,dest = (self.redo_stack,self.history) if forward else (self.history,self.redo_stack)
        if self.busy or not self.pipe or not src:
            return
        self.previous = self.history.copy(), self.redo_stack.copy()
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
                     self.mag.value(),self.roi_n,bool(self.mode.currentIndex()),w,h)


def edit(parent,c):
    dialog = Editor(parent,c)
    try:
        if dialog.exec()==W.QDialog.Accepted:
            return dialog.result_config
    finally:
        dialog.deleteLater()
