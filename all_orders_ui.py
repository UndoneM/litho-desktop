"""全源衍射投射。显示层只处理颜色和视口，读数始终来自原始功率格。"""
from threading import Event
from time import monotonic

import numpy as np
from scipy.ndimage import maximum_filter
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, Signal, QThread, QTimer, QPointF, QRectF, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QPen, QImage, QLinearGradient, QFontDatabase

import pupil_orders


SIDE = 801
BANDS = (("全部级次", "all"), ("直流 · (0, 0)", "dc"), ("零级带 · m = 0", "zero"),
         ("一阶 · ±1", "first"), ("负一阶 · −1", "-1"), ("正一阶 · +1", "+1"),
         ("高阶 · |m| ≥ 2", "higher"))
COLORS = ("#355da9", "#228ed1", "#12c6c3", "#89e59c", "#ffdf69", "#ff8543", "#fff3e1")
DARK = "#0c2037"
STYLE = """
QWidget#allOrders QFrame#pupilCard {background:white; border:1px solid #d3e1eb; border-radius:10px}
QWidget#allOrders QLabel#power {color:#007572; font-size:15px; font-weight:bold}
QWidget#allOrders QLabel#title {color:#173955; font-size:16px; font-weight:bold}
QWidget#allOrders QLabel#hint {color:#49647b}
QWidget#allOrders QToolButton {background:#e6f3f6; color:#134962; border:1px solid #bed8e3;
 border-radius:5px; padding:4px 9px}
QWidget#allOrders QToolButton:hover {background:#caf0eb}
QWidget#allOrders QProgressBar {background:#d8e8ef; border:0}
QWidget#allOrders QProgressBar::chunk {background:#00988f}
"""


def _label(text, name=""):
    label = Q.QLabel(text)
    label.setObjectName(name)
    return label


def _prepare(result):
    # 每级 0.05 dB，仅供着色。缩小时扩展峰值足迹，避免孤立频点消失。
    before, after = result["before"], result["after"]
    peak = float(max(before.max(), after.max()))
    maps = []
    for values in (before, after):
        db = np.full(values.shape, -np.inf)
        if peak:
            np.log10(values, out=db, where=values > 0)
            db -= np.log10(peak)
        codes = np.floor(np.clip(200*db, -2401, 0)).astype(np.int16)
        maps.append({k: -(maximum_filter(codes, size=k) if k > 1 else codes) for k in (1, 3, 7)})
    return peak, maps, (float(before.sum()), float(after.sum())), int(result["counts"].sum())


class _Task(QThread):
    progress = Signal(float, str)

    def __init__(self, owner, key, cell=None):
        super().__init__(owner)
        owner.destroyed.connect(self.stop)
        self.data = owner.data
        self.key, self.cell = key, cell
        self.result = self.error = None
        # 线程退出后 finished 可能仍在排队。保留取消标记，防止 A → B → A 串用旧结果。
        self.cancelled = Event()
        self.last = 0.

    def stop(self):
        self.cancelled.set()
        self.wait()

    def report(self, fraction, msg):
        now = monotonic()
        if now - self.last > .06:
            self.last = now
            self.progress.emit(fraction, msg)

    def run(self):
        try:
            if self.cell is None:
                result = pupil_orders.project(self.data, SIDE, *self.key,
                                              progress=self.report, cancel=self.cancelled.is_set)
                if not self.cancelled.is_set():
                    self.result = result, _prepare(result)
            else:
                col, row = self.cell
                self.result = pupil_orders.probe(self.data, 2*col/(SIDE-1)-1,
                                                 2*row/(SIDE-1)-1, SIDE, *self.key,
                                                 cancel=self.cancelled.is_set)
        except InterruptedError:
            if not self.cancelled.is_set():
                self.error = "计算已中断"
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def _palette():
    stops = np.array([QColor(c).getRgb()[:3] for c in COLORS])
    palette = np.stack([np.interp(np.linspace(0, len(ch)-1, 255), range(len(ch)), ch)
                        for ch in stops.T], axis=1).astype(int)
    return [0]+[QColor(*rgb.tolist()).rgba() for rgb in palette]


PALETTE = _palette()


def _gradient(rect):
    g = QLinearGradient(rect.topLeft(), rect.topRight())
    for i, color in enumerate(COLORS):
        g.setColorAt(i/(len(COLORS)-1), QColor(color))
    return g


class _Legend(Q.QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(110, 14)
        self.setSizePolicy(Q.QSizePolicy.Expanding, Q.QSizePolicy.Fixed)

    def paintEvent(self, event):
        with QPainter(self) as p:
            area = QRectF(0, 2, self.width(), self.height()-4)
            p.setBrush(_gradient(area))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(area, 4, 4)


class _Pupil(Q.QWidget):
    def __init__(self, panel, index):
        super().__init__()
        self.panel, self.index = panel, index
        self.setMinimumSize(210, 148)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.drag = None
        self.image = QImage()
        self.level = None

    def transform(self):
        scale = (min(self.width(), self.height())/2-25)*self.panel.zoom
        center = QPointF(self.width()/2, self.height()/2)
        return center - self.panel.offset*scale, scale

    def coords(self, pos):
        center, scale = self.transform()
        pt = (pos-center)/scale
        return pt.x(), -pt.y()

    def wheelEvent(self, event):
        steps = event.angleDelta().y()/120
        if steps:
            x, y = self.coords(event.position())
            self.panel.zoom_to(self.panel.zoom*1.25**steps, QPointF(x, -y))
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.drag = None
        self.panel._clear_probe()
        self.panel.zoom_to(1.)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = self.pressed = event.position()
            if self.panel.zoom > 1:
                self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self.drag is not None and event.buttons() & Qt.LeftButton:
            self.panel.pan(self.panel.offset-(pos-self.drag)/self.transform()[1])
            self.drag = pos
        elif not self.panel.pinned:
            self.panel.inspect(*self.coords(pos), self.index)

    def mouseReleaseEvent(self, event):
        if self.drag is not None and (self.pressed-event.position()).manhattanLength() < 4:
            if self.panel.pinned:
                self.panel._clear_probe()
            else:
                self.panel.inspect(*self.coords(event.position()), self.index)
                if self.panel.cell is not None:
                    self.panel.pinned = True
                    self.panel.readout.setText("已锁定  "+self.panel.readout.text())
        self.drag = None
        self.setCursor(Qt.CrossCursor)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(DARK))
            p.drawRoundedRect(QRectF(self.rect()), 8, 8)
            center, r = self.transform()
            cx, cy = center.x(), center.y()
            p.setBrush(QColor("#112c46"))
            p.drawEllipse(center, r, r)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#30506a"), 1, Qt.DashLine))
            p.drawEllipse(center, r/2, r/2)
            p.setPen(QPen(QColor("#37546c"), 1))
            p.drawLine(QPointF(cx-r, cy), QPointF(cx+r, cy))
            p.drawLine(QPointF(cx, cy-r), QPointF(cx, cy+r))
            p.setPen(QPen(QColor("#769cb5"), 1.2))
            p.drawEllipse(center, r, r)
            if self.panel.result is not None:
                level = 7 if r < 265 else 3 if r < 660 else 1
                if self.level != level:
                    self.image = self.panel.colour_image(self.index, level)
                    self.level = level
                half = r*SIDE/(SIDE-1)
                p.drawImage(QRectF(cx-half, cy-half, 2*half, 2*half), self.image)
            p.setPen(QColor("#b6d2e3"))
            if self.panel.zoom == 1:
                for x, y, label in ((1, 0, "+X"), (-1, 0, "−1"), (0, -1, "+Y"), (0, 1, "−1")):
                    box = QRectF(cx+x*(r+12)-13, cy+y*(r+12)-10, 26, 20)
                    p.drawText(box, Qt.AlignCenter, label)
            if self.panel.cell is not None:
                col, row = self.panel.cell
                pt = center + QPointF(2*col/(SIDE-1)-1, 1-2*row/(SIDE-1))*r
                for color, width in (("#071a2e", 3), ("#ffffff", 1.4)):
                    p.setPen(QPen(QColor(color), width))
                    p.drawEllipse(pt, 7, 7)
            if self.panel.result is None:
                p.setPen(QColor("#d3ebf6"))
                p.drawText(self.rect(), Qt.AlignCenter, self.panel.placeholder)


class AllOrders(Q.QWidget):
    """两图共用同一归一坐标、功率峰值和筛选条件。"""

    def __init__(self, data, parent=None):
        super().__init__(parent)
        if Q.QApplication.platformName() == "offscreen" and not QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        self.setObjectName("allOrders")
        self.setStyleSheet(STYLE)
        self.data = data
        self.active = self.closed = False
        self.job = self.result = self.cell = self.key = None
        self.zoom, self.offset = 1., QPointF()
        self.placeholder = "等待计算"
        self.delay = QTimer(self, singleShot=True, interval=160)
        self.delay.timeout.connect(self._launch)
        self.hover = QTimer(self, singleShot=True, interval=130)
        self.hover.timeout.connect(self._launch)
        self.want_probe = False
        root = Q.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(7)
        controls = Q.QGridLayout()
        root.addLayout(controls)
        row = Q.QHBoxLayout()
        self.filters = row
        controls.addLayout(row, 0, 0)
        self.controls = controls
        self.band, self.axis = Q.QComboBox(), Q.QComboBox()
        for label, code in BANDS:
            self.band.addItem(label, code)
        self.band.setToolTip("直流只取 FFT 原点。其余级带按选定轴的 f × 节距就近取整，半整数向外。")
        self.axis.addItems(["X · 竖线", "Y · 横线"])
        self.pitch = Q.QDoubleSpinBox()
        self.pitch.setDecimals(3)
        self.pitch.setRange(.001, 1e6)
        self.pitch.setValue(44.)
        self.pitch.setKeyboardTracking(False)
        self.pitch.setSuffix(" nm")
        for text, widget in (("级次", self.band), ("分带方向", self.axis), ("参考节距", self.pitch)):
            row.addWidget(_label(text))
            row.addWidget(widget)
        row.addStretch()
        self.zoom_row = row = Q.QHBoxLayout()
        controls.addLayout(row, 0, 1, Qt.AlignRight)
        self.zoom_label = _label("1×")
        row.addWidget(self.zoom_label)
        for text, factor in (("−", .5), ("＋", 2.), ("复位", 0)):
            button = Q.QToolButton()
            button.setText(text)
            button.clicked.connect(lambda checked=False, f=factor: self.zoom_to(self.zoom*f))
            row.addWidget(button)
        op = data.op
        self.source_info = f"光源点 {len(op.beams):,}   ·   {SIDE} × {SIDE} 采样格"
        self.summary = _label(self.source_info)
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        controls.addWidget(self.summary, 1, 0, 1, 2)
        self.retry = Q.QPushButton("重新计算")
        self.retry.clicked.connect(self.activate)
        self.retry.hide()
        root.addWidget(self.retry, 0, Qt.AlignLeft)
        self.progress = Q.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(3)
        self.progress.hide()
        root.addWidget(self.progress)

        charts = Q.QHBoxLayout()
        charts.setSpacing(10)
        root.addLayout(charts, 1)
        self.views, self.totals = [], []
        for i, (title, caption) in enumerate((
                ("入瞳", "圆瞳内入射相对功率  ·  光源权重 × 频点功率"),
                ("出瞳", "经过瞳振幅后的相对功率  ·  入射功率 × |A|²"))):
            frame = Q.QFrame()
            frame.setObjectName("pupilCard")
            charts.addWidget(frame, 1)
            card = Q.QVBoxLayout(frame)
            card.setSpacing(5)
            header = Q.QHBoxLayout()
            card.addLayout(header)
            header.addWidget(_label(title, "title"))
            header.addStretch()
            total = _label("总功率  —", "power")
            header.addWidget(total)
            self.totals.append(total)
            note = _label(caption, "hint")
            note.setWordWrap(True)
            card.addWidget(note)
            view = _Pupil(self, i)
            self.views.append(view)
            card.addWidget(view, 1)

        row = Q.QHBoxLayout()
        root.addLayout(row)
        row.addWidget(_label("动态范围"))
        self.range_db = Q.QSpinBox()
        self.range_db.setRange(10, 120)
        self.range_db.setSingleStep(5)
        self.range_db.setValue(60)
        self.range_db.setSuffix(" dB")
        self.range_db.setKeyboardTracking(False)
        self.range_db.setToolTip("两图共用峰值。低于下限的格点隐藏，原始功率与总和保持不变。")
        row.addWidget(self.range_db)
        self.low = _label("−60 dB")
        self.high = _label("0 dB  ·  共同峰值 —")
        row.addSpacing(10)
        row.addWidget(self.low)
        row.addWidget(_Legend(), 1)
        row.addWidget(self.high)
        self.readout = _label("", "power")
        self.details = _label("", "hint")
        self.details.setTextFormat(Qt.PlainText)
        for label in (self.readout, self.details):
            label.setWordWrap(True)
            root.addWidget(label)
        self._clear_probe()
        pupil = "已启用" if op.pupil is not None else "未启用"
        note = _label(
            "有效曝光掩模频谱（含已启用的掩模三维修正）按全源加权。归一化瞳坐标 +Y 向上，图示为衍射功率，非光源形状或实机瞳面几何。\n"
            f"两图未做清场归一。出瞳总功率除以清场功率 {op.clear:.6g} 即为归一值。"
            "瞳相位影响成像干涉，不改变图中功率。\n"
            f"切趾边缘振幅 {op.edge:.5g}   ·   实测瞳振幅 {pupil}   ·   "
            "滚轮缩放，拖动平移，双击复位，单击锁定或解锁。", "hint")
        note.setWordWrap(True)
        root.addWidget(note)
        self.band.currentIndexChanged.connect(self._request)
        self.axis.currentIndexChanged.connect(self._request)
        self.pitch.valueChanged.connect(self._request)
        self.range_db.valueChanged.connect(self._recolour)
        self._request()
        self._arrange(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange(self.width() < 810)

    def _arrange(self, compact):
        if compact != getattr(self, "_compact", False):
            self._compact = compact
            self.controls.removeItem(self.filters)
            self.controls.removeItem(self.zoom_row)
            self.controls.addLayout(self.filters, 0, 0, 1, 2 if compact else 1)
            self.controls.removeWidget(self.summary)
            self.controls.addLayout(self.zoom_row, int(compact), 1, Qt.AlignRight)
            self.controls.addWidget(self.summary, 1, 0, 1, 1 if compact else 2)

    def set_reference(self, axis, pitch):
        with QSignalBlocker(self.axis), QSignalBlocker(self.pitch):
            self.axis.setCurrentIndex(axis)
            self.pitch.setValue(pitch)
        self._request()

    def activate(self):
        if self.key is None and not self.closed:
            self.active = True
            self._request()
            self.delay.stop()
            self._launch()

    def shutdown(self):
        self.closed = True
        self.delay.stop()
        self._cancel_probe()
        if self.job is not None:
            self.job.stop()
            self.job.deleteLater()
            self.job = None

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)

    def _request(self):
        band = self.band.currentData()
        by_axis = band not in ("all", "dc")
        self.axis.setEnabled(by_axis)
        self.pitch.setEnabled(by_axis)
        key = (band, self.axis.currentIndex(), self.pitch.value()) if by_axis else (band, 0, 44.)
        if not self.active or self.closed or key == self.key:
            return
        self.key = key
        if self.job is not None:
            self.job.cancelled.set()
        self.result = self.maps = None
        self.placeholder = "计算中…"
        self.retry.hide()
        self.progress.setValue(0)
        self.progress.show()
        self.summary.setText(self.source_info+"   ·   正在计算…")
        self.high.setText("0 dB  ·  共同峰值 —")
        for label in self.totals:
            label.setText("总功率  —")
        self._clear_probe()
        self.delay.start()

    def _launch(self):
        if self.closed or self.key is None or self.job or self.delay.isActive():
            return
        if self.result is not None:
            if not self.want_probe or self.hover.isActive():
                return
            self.want_probe = False
        self.job = _Task(self, self.key, self.cell)
        self.job.progress.connect(self._report)
        self.job.finished.connect(self._finished)
        self.job.start()

    def _report(self, fraction, msg):
        if (self.job is not None and self.job is self.sender()
                and not self.job.cancelled.is_set() and self.job.key == self.key):
            self.progress.setValue(round(fraction*1000))
            self.summary.setText(f"{self.source_info}   ·   {msg}   {fraction:.0%}")

    def _finished(self):
        job = self.sender()
        if self.closed or job is not self.job:
            return
        self.job = None
        job.deleteLater()
        if job.cancelled.is_set() or job.key != self.key:
            self._launch()
            return
        if job.cell is not None:
            if job.cell == self.cell:
                self._show_sources(job.result, job.error)
            self._launch()
            return
        self.progress.hide()
        if job.error:
            self.retry.show()
            self.placeholder = "计算失败"
            self.summary.setText("投射失败 · "+job.error)
            self.key = None
            self._redraw()
            return
        self.result, (peak, self.maps, totals, pairs) = job.result
        for label, power in zip(self.totals, totals):
            label.setText(f"总功率  {power:.8g}")
        self.high.setText(f"0 dB  ·  共同峰值 {peak:.6g}" if peak else "无非零功率")
        occupied = np.count_nonzero(self.result["counts"])
        self.summary.setText(f"{self.source_info}   ·   入瞳非零点 {occupied:,}   ·   "
                             f"光源与频点贡献 {pairs:,} 对")
        self._recolour()

    def _recolour(self):
        self.low.setText(f"−{self.range_db.value()} dB")
        for view in self.views:
            view.level = None
        self._redraw()

    def colour_image(self, index, level):
        span = self.range_db.value()*20
        # 仅在 2402 个 dB 级上换算颜色，避免为整幅图创建浮点临时数组。
        codes = np.arange(2402)
        lut = np.where(codes > span, 0, 255-codes*254//span).astype(np.uint8)
        pixels = np.ascontiguousarray(lut[self.maps[index][level][::-1]])
        image = QImage(pixels.data, SIDE, SIDE, SIDE, QImage.Format_Indexed8).copy()
        image.setColorTable(PALETTE)
        return image

    def _redraw(self):
        for view in self.views:
            view.update()

    def zoom_to(self, zoom, anchor=None):
        previous = self.zoom
        self.zoom = min(32., max(1., zoom))
        self.zoom_label.setText(f"{self.zoom:.2f}×" if self.zoom % 1 else f"{self.zoom:g}×")
        offset = self.offset
        if anchor is not None:
            offset = anchor+(offset-anchor)*(previous/self.zoom)
        self.pan(offset)

    def pan(self, offset):
        limit = 1-1/self.zoom
        self.offset = QPointF(*(max(-limit, min(limit, x)) for x in (offset.x(), offset.y())))
        self._redraw()

    def _cancel_probe(self):
        self.hover.stop()
        self.want_probe = False
        if self.job is not None and self.job.cell is not None:
            self.job.cancelled.set()

    def _clear_probe(self):
        self._cancel_probe()
        self.pinned = False
        self.cell = None
        self.readout.setText("移动鼠标查看两侧同一瞳坐标的功率")
        self.details.setText("停留查看主要贡献。缩小时扩展亮点以保留峰值，读数取原始采样格。")
        self.details.setToolTip("")
        self._redraw()

    def inspect(self, u, v, index=0):
        if self.result is None or self.closed:
            return
        col, row = (round((1+x)*(SIDE-1)/2) for x in (u, v))
        if not (0 <= col < SIDE and 0 <= row < SIDE):
            self._clear_probe()
            return
        # 与当前图的峰值扩展范围一致，空格上优先读取可见亮点。
        snapped = False
        level = self.views[index].level or 1
        if level > 1 and not self.result["counts"][row, col]:
            code = self.maps[index][level][row, col]
            if code <= 20*self.range_db.value():
                d = level//2
                x0, y0 = max(0, col-d), max(0, row-d)
                field = self.result[("before", "after")[index]][y0:row+d+1, x0:col+d+1]
                dy, dx = np.unravel_index(field.argmax(), field.shape)
                col, row = int(x0+dx), int(y0+dy)
                snapped = True
        if (col, row) == self.cell:
            return
        self._cancel_probe()
        self.cell = col, row
        n = self.result["counts"][row, col]
        a, b = (self.result[k][row, col] for k in ("before", "after"))
        x, y = (2*i/(SIDE-1)-1 for i in self.cell)
        prefix = "吸附  " if snapped else ""
        self.readout.setText(prefix+f"u {x:+.4f}    v {y:+.4f}     ·     入瞳 {a:.7g}    出瞳 {b:.7g}     ·     {n:,} 对贡献")
        self.details.setToolTip("")
        self.want_probe = bool(n)
        if n:
            self.details.setText("正在查询贡献…")
            self.hover.start()
        else:
            self.details.setText("此格无入射功率" if x*x+y*y <= 1 else "圆瞳外")
        self._redraw()

    def _show_sources(self, sources, error):
        if error or not sources:
            self.details.setText(error or "未找到贡献")
            return
        lines = [f"光源 #{s['source']+1}   FFT 索引 ({s['i']:+d}, {s['j']:+d})   "
                 f"落点 ({s['u']:+.5f}, {s['v']:+.5f})   入 {s['before']:.6g}   出 {s['after']:.6g}"
                 for s in sources]
        self.details.setText("首要贡献   "+lines[0]+("   ·   悬停此行查看更多" if len(lines)>1 else ""))
        self.details.setToolTip("\n".join(lines))
