"""全源标量 FFT 投射。显示层只处理颜色和视口，读数始终来自原始功率格。"""
from threading import Event
from time import monotonic

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, Signal, QThread, QTimer, QPointF, QRectF, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QPen, QImage, QLinearGradient, QFontDatabase

import litho.imaging.order_axes as order_axes
import litho.imaging.pupil_orders as pupil_orders


SIDE = 801
BANDS = (("全部级次", "all"), ("直流 · (0, 0)", "dc"), ("零级带 · m = 0", "zero"),
         ("一阶 · ±1", "first"), ("负一阶 · −1", "-1"), ("正一阶 · +1", "+1"),
         ("二阶 · ±2", "second"), ("负二阶 · −2", "-2"), ("正二阶 · +2", "+2"),
         ("高阶 · |m| ≥ 2", "higher"), ("其余 · |m| ≥ 3", "other"))
ORDER_NAMES = ("−2", "−1", "0", "+1", "+2", "其余")
PUPIL_TITLES = ("入瞳（Entrance Pupil）", "出瞳（Exit Pupil）")
ORDER_CODES = ("-2", "-1", "zero", "+1", "+2", "other")
ORDER_COLORS = ("#76a6ff", "#41e5ce", "#ffd16b", "#ff868c", "#c99aff", "#acbec9")
ORDER_PALETTE = [0] + [QColor(c).rgba() for c in ORDER_COLORS + ("#ffffff",)]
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


def field(row, label, widget, tip, *, inline=False):
    """Keep a parameter and its help together, even in narrow readers."""
    title = _label(label)
    title.setBuddy(widget)
    title.setToolTip(tip)
    widget.setAccessibleName(label)
    widget.setToolTip(tip)
    if not inline:
        title.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        column = Q.QVBoxLayout()
        column.setSpacing(2)
        row.addLayout(column)
        row = column
    row.addWidget(title)
    row.addWidget(widget)


def band_fields(row, axis, pitch):
    field(row, "分带方向（Axis）", axis, order_axes.HINT)
    pitch.setSuffix(" nm")
    field(row, "参考节距（Pitch）", pitch,
          "参考节距（Pitch）是沿线条法向测量的相邻线中心距。规则线阵的节距 = 线宽（CD）+ 净间距（Space）。\n"
          "调整参考节距只改变频谱分带和级次标记的位置，不改变版图或曝光参数。")


def _peak_offsets(values, width):
    # 先沿 X 再沿 Y 找真实功率最大格。并列时取行优先的首格，颜色与探针共用。
    d = width//2

    def columns(a):
        padded = np.pad(a, ((0, 0), (d, d)), mode="edge")
        windows = sliding_window_view(padded, width, axis=1)
        # 限制 argmax 展开滑窗时的临时内存。
        x = np.empty(a.shape, dtype=np.int32)
        for start in range(0, len(a), 48):
            x[start:start+48] = windows[start:start+48].argmax(axis=2)
        x += np.arange(a.shape[1], dtype=np.int32) - d
        return np.maximum(x, 0, out=x)

    x = columns(values)
    y = columns(np.take_along_axis(values, x, axis=1).T).T
    # 801 边长、最大偏移 7 格，存相对索引即可。
    indices = y*values.shape[1] + np.take_along_axis(x, y, axis=0)
    return (indices.ravel() - np.arange(values.size, dtype=np.int32)).astype(np.int16).reshape(values.shape)


def _prepare(result):
    before, after = result["before"], result["after"]
    peak = float(max(before.max(), after.max()))
    maps = []
    for values, groups in zip((before, after), result["groups"]):
        # 单一带或过半主导带用固定色。无过半带的混合格用白色。
        order = groups.argmax(axis=0).astype(np.uint8) + 1
        order[groups.max(axis=0) <= groups.sum(axis=0)*.5] = 7
        order[values == 0] = 0
        # 每级 0.05 dB，仅供着色。仅保留当前投射的缩图偏移。
        db = np.full(values.shape, -np.inf)
        if peak:
            np.log10(values, out=db, where=values > 0)
            db -= np.log10(peak)
        # 容忍对数运算在显示下限处的舍入误差。
        codes = np.ceil(np.clip(-200*db, 0, 2401) - 1e-9).astype(np.uint16)
        maps.append((codes, order, {k: _peak_offsets(values, k) for k in (3, 7, 15)}))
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
                                              progress=self.report, cancel=self.cancelled.is_set,
                                              classify=True)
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
        self.level = self.markers = None
        self.hit_markers = ()
        self.overlay_key = self.overlay = None

    def transform(self):
        scale = self.panel.fit_scale()*self.panel.zoom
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
                if self.panel.cell is not None or self.panel.marker is not None:
                    self.panel.pinned = True
                    self.panel._update_readout()
        self.drag = None
        self.setCursor(Qt.CrossCursor)

    def _draw_outside(self, painter, center, scale):
        # 只缓存当前视口的透明层。以屏幕像素批量画叉，避免为密集光源逐个创建 Qt 对象。
        key = (self.size(), center, scale)
        if key != self.overlay_key:
            w, h = self.width(), self.height()
            points = self.panel.outside_points
            x = np.rint(center.x() + points[:, 0]*scale).astype(np.int32)
            y = np.rint(center.y() - points[:, 1]*scale).astype(np.int32)
            visible = (x >= -4) & (x < w+4) & (y >= -4) & (y < h+4)
            pixels = np.zeros((h+16, w+16), dtype=np.uint8)
            # 各带独立绘制。重叠时反查仍保留所有光源和带次。
            for m in range(-2, 3):
                hit = visible & (points[:, 2] == m)
                xx, yy = x[hit]+8, y[hit]+8
                for d in range(-3, 4):
                    pixels[yy+d, xx+d] = m+3
                    pixels[yy-d, xx+d] = m+3
            image = QImage(pixels.data, w+16, h+16, w+16, QImage.Format_Indexed8)
            image.setColorTable(ORDER_PALETTE)
            self.overlay = image.copy(8, 8, w, h)
            self.overlay_key = key
        painter.drawImage(0, 0, self.overlay)

    def _draw_isolated(self, p, center, scale):
        # Make isolated orders legible on a large, mostly empty pupil. Use
        # their original grid positions, never the neighbourhood peak offsets.
        self.hit_markers = ()
        if self.panel.mode.currentIndex() or self.panel.result is None:
            self.markers = []
            return
        codes, groups, _ = self.panel.maps[self.index]
        if self.markers is None:
            shown = codes <= 20*self.panel.range_db.value()
            if not 0 < np.count_nonzero(shown) <= 12:
                self.markers = []
            else:
                self.markers = [(int(x), int(y), int(groups[y, x]))
                                for y, x in zip(*np.nonzero(shown))]
        if not self.markers:
            return
        points = [center + QPointF(2*x/(SIDE-1)-1, 1-2*y/(SIDE-1))*scale
                  for x, y, _ in self.markers]
        # Dense clusters must keep the exact peak image and probe behaviour.
        if any((b-a).manhattanLength() < 22 for i, a in enumerate(points) for b in points[i+1:]):
            return
        p.save()
        self.hit_markers = self.markers
        boxes = [QRectF(pt.x()-8, pt.y()-8, 16, 16) for pt in points]
        for pt, (_, _, code) in zip(points, self.markers):
            if not self.rect().contains(pt.toPoint()):
                continue
            tint = QColor.fromRgba(ORDER_PALETTE[code])
            p.setPen(QPen(QColor(DARK), 1.1))
            p.setBrush(tint)
            p.drawEllipse(pt, 4.3, 4.3)
            if not 1 <= code <= 5 or sum(1 for _, _, k in self.markers if code == k) > 1:
                continue
            for dx, dy in ((0, -19), (0, 19), (23, 0), (-23, 0)):
                rect = QRectF(pt.x()+dx-12, pt.y()+dy-9, 24, 18)
                if (not QRectF(self.rect()).contains(rect) or
                        any(b.intersects(rect) for b in boxes)):
                    continue
                p.setBrush(QColor(DARK))
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(rect, 3, 3)
                p.setPen(tint)
                p.drawText(rect, Qt.AlignCenter, ORDER_NAMES[code-1])
                boxes.append(rect)
                break
        p.restore()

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
                level = 15 if r < 125 else 7 if r < 265 else 3 if r < 660 else 1
                if self.level != level:
                    self.image = self.panel.colour_image(self.index, level)
                    self.level = level
                half = r*SIDE/(SIDE-1)
                p.drawImage(QRectF(cx-half, cy-half, 2*half, 2*half), self.image)
                self._draw_isolated(p, center, r)
            p.setPen(QColor("#b6d2e3"))
            if self.index == 0 and len(self.panel.outside_points):
                self._draw_outside(p, center, r)
            if self.panel.zoom == 1 and len(self.panel.outside_points):
                p.drawText(QRectF(8, 3, 95, 20), Qt.AlignLeft | Qt.AlignVCenter, "+Y ↑   +X →")
            elif self.panel.zoom == 1:
                for x, y, label in ((1, 0, "+X"), (-1, 0, "−1"), (0, -1, "+Y"), (0, 1, "−1")):
                    box = QRectF(cx+x*(r+12)-13, cy+y*(r+12)-10, 26, 20)
                    p.drawText(box, Qt.AlignCenter, label)
            pt = None
            if self.panel.cell is not None:
                col, row = self.panel.cell
                pt = center + QPointF(2*col/(SIDE-1)-1, 1-2*row/(SIDE-1))*r
            elif self.index == 0 and self.panel.marker is not None:
                u, v = self.panel.outside_points[self.panel.marker, :2]
                pt = center + QPointF(u, -v)*r
            if pt is not None:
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
        self.outside_points = np.empty((0, 6))
        self.extent = (1., 1.)
        self.marker = None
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
        controls.setColumnStretch(0, 1)
        root.addLayout(controls)
        row = Q.QHBoxLayout()
        controls.addLayout(row, 0, 0, 1, 2)
        self.band, self.axis = Q.QComboBox(), Q.QComboBox()
        for label, code in BANDS:
            self.band.addItem(label, code)
        self.axis.addItems(order_axes.LABELS)
        self.axis.setSizeAdjustPolicy(Q.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.axis.setMinimumWidth(112)
        self.pitch = Q.QDoubleSpinBox()
        self.pitch.setDecimals(3)
        self.pitch.setRange(.001, 1e6)
        self.pitch.setValue(44.)
        self.pitch.setKeyboardTracking(False)
        field(row, "衍射级次（Order）", self.band,
              "直流（DC）只取频谱原点 (0,0)。零级带按法向频率分组，还包含邻频。\n"
              "选 X 时，Y 方向的一级也可能计入零级带。选二维分格可将它们分开。")
        band_fields(row, self.axis, self.pitch)
        row.addStretch()
        row = Q.QHBoxLayout()
        controls.addLayout(row, 1, 1, Qt.AlignRight)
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
        controls.addWidget(self.summary, 1, 0)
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
                ("入瞳", "圆瞳内 · 光源权重 × 频点功率"),
                ("出瞳", "通过瞳面 · 入射功率 × |A|²"))):
            frame = Q.QFrame()
            frame.setObjectName("pupilCard")
            charts.addWidget(frame, 1)
            card = Q.QVBoxLayout(frame)
            card.setSpacing(5)
            header = Q.QHBoxLayout()
            card.addLayout(header)
            heading = _label(title, "title")
            heading.setToolTip(PUPIL_TITLES[i])
            header.addWidget(heading)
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
        self.outside = Q.QCheckBox("瞳外级次 −2 至 +2")
        self.outside.setToolTip("按参考节距沿所选轴平移光源坐标 m × λ / (NA × 节距)。"
                                "只标出单位圆外的几何中心，实际衍射振幅可能为零。")
        row.addWidget(self.outside)
        self.outside_note = _label("入瞳 × 为参考节距的几何中心，振幅可能为零，不计入功率或成像。", "hint")
        self.outside_note.setWordWrap(True)
        row.addWidget(self.outside_note, 1)
        row = Q.QHBoxLayout()
        root.addLayout(row)
        self.mode = Q.QComboBox()
        self.mode.addItems(["级次色", "功率图"])
        self.mode.setToolTip("按衍射级次（Order）或相对功率（Power，dB）着色。")
        row.addWidget(self.mode)
        self.chips = {}
        for name, code, color in zip(ORDER_NAMES, ORDER_CODES, ORDER_COLORS):
            chip = Q.QPushButton(name)
            chip.setCheckable(True)
            chip.setAutoDefault(False)
            chip.setStyleSheet(f"""
                QPushButton {{background:{color}; color:{DARK}; font-size:15px; font-weight:bold;
                    border:2px solid transparent; border-radius:5px; padding:3px 4px; min-width:26px}}
                QPushButton:hover {{border-color:#54738c}}
                QPushButton:checked {{border-color:{DARK}; text-decoration:underline}}
            """)
            chip.setToolTip("单击只看" + (" |m| ≥ 3" if code == "other" else " m = "+name) + "，再点恢复全部")
            chip.clicked.connect(lambda checked, c=code: self.band.setCurrentIndex(
                self.band.findData(c if checked else "all")))
            self.chips[code] = chip
            row.addWidget(chip, 1)
        mixed = _label("● 混合")
        mixed.setStyleSheet(f"background:{DARK}; color:white; border-radius:5px; padding:5px")
        self.mixed = mixed
        row.addWidget(mixed)
        self.caption = _label("", "hint")
        self.caption.setWordWrap(True)
        root.addWidget(self.caption)
        row = Q.QHBoxLayout()
        root.addLayout(row)
        self.range_db = Q.QSpinBox()
        self.range_db.setRange(10, 120)
        self.range_db.setSingleStep(5)
        self.range_db.setValue(60)
        self.range_db.setSuffix(" dB")
        self.range_db.setKeyboardTracking(False)
        self.range_db.setSizePolicy(Q.QSizePolicy.Fixed, Q.QSizePolicy.Fixed)
        field(row, "动态范围", self.range_db,
              "动态范围（Dynamic Range）以两图的共同峰值为 0 dB。低于下限的格点隐藏，原始功率与总和保持不变。",
              inline=True)
        self.low = _label("−60 dB")
        self.high = _label("0 dB  ·  共同峰值 —")
        row.addSpacing(10)
        row.addWidget(self.low)
        self.gradient = _Legend()
        row.addWidget(self.gradient, 1)
        self.high.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.high)
        db_note = _label("dB = 10 × log10(格功率 / 共同峰值)。60 dB 下限为峰值的百万分之一。"
                         "只影响显示。", "hint")
        db_note.setWordWrap(True)
        root.addWidget(db_note)
        self.readout = _label("", "power")
        self.breakdown = _label("", "hint")
        self.details = _label("", "hint")
        self.details.setTextFormat(Qt.PlainText)
        for label in (self.readout, self.breakdown, self.details):
            label.setWordWrap(True)
            root.addWidget(label)
        self._clear_probe()
        pupil = "已启用" if op.pupil is not None else "未启用"
        explanation = (
            f"版图标量 FFT 按全源加权，{getattr(data, 'shadow_note', '沿用输入频谱')}。两图只统计圆瞳内的频点，+Y 向上。\n"
            f"未筛选时，出瞳总功率除以标量清场功率 {op.clear:.6g} 可与单点页全源加权出瞳比较。"
            "瞳相位影响成像干涉，不改变图中功率。\n"
            f"切趾边缘振幅 {op.edge:.5g}   ·   实测瞳振幅 {pupil}   ·   "
            "缩图按各侧原始格功率取邻域最大值，并列时按行列索引从小到大取首格。"
            "放大或筛选可分辨被覆盖的弱点。")
        note = _label(f"全源标量 FFT · 不含 RCWA 或投影 Jones/TMM · +Y 向上 · 未归一（清场 {op.clear:.6g}） · 悬停查看计算说明\n"
                      "滚轮缩放，拖动平移，双击复位，单击锁定或解锁。", "hint")
        note.setToolTip(explanation)
        note.setWordWrap(True)
        root.addWidget(note)
        self.band.currentIndexChanged.connect(self._request)
        self.axis.currentIndexChanged.connect(self._request)
        self.pitch.valueChanged.connect(self._request)
        self.range_db.valueChanged.connect(self._recolour)
        self.mode.currentIndexChanged.connect(self._recolour)
        self.outside.toggled.connect(self._set_outside)
        self._recolour()
        self._request()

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
        for code, chip in self.chips.items():
            chip.setChecked(code == band)
        by_axis = band != "dc"
        self.axis.setEnabled(by_axis)
        self.pitch.setEnabled(by_axis)
        key = (band, self.axis.currentIndex(), self.pitch.value()) if by_axis else (band, 0, 44.)
        if not self.active or self.closed or key == self.key:
            return
        self.key = key
        if self.job is not None:
            self.job.cancelled.set()
        self.result = self.maps = None
        for view in self.views:
            view.markers = None
            view.hit_markers = ()
        if self.outside.isChecked():
            self._set_outside()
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
        if self.outside.isChecked():
            self._set_outside()
        for label, power in zip(self.totals, totals):
            label.setText(f"总功率  {power:.8g}")
        self.high.setText(f"0 dB  ·  共同峰值 {peak:.6g}" if peak else "无非零功率")
        occupied = np.count_nonzero(self.result["counts"])
        self.summary.setText(f"{self.source_info}   ·   入瞳非零点 {occupied:,}   ·   "
                             f"光源与频点贡献 {pairs:,} 对")
        self._recolour()

    def _recolour(self):
        orders = self.mode.currentIndex() == 0
        self.gradient.setVisible(not orders)
        self.high.setSizePolicy(Q.QSizePolicy.Expanding if orders else Q.QSizePolicy.Preferred,
                                Q.QSizePolicy.Preferred)
        self.mixed.setVisible(orders)
        self.caption.setText("点色块筛选，再点恢复。其余 |m| ≥ 3。"
                             + ("混合格取功率过半带，否则为白色。颜色不表示强弱。"
                                if orders else "功率图按 dB 着色，蓝色弱、亮白色强。"))
        self.low.setText(f"−{self.range_db.value()} dB")
        if self.cell is not None:
            self._update_readout()
        for view in self.views:
            view.level = view.markers = None
            view.hit_markers = ()
        self._redraw()

    def colour_image(self, index, level):
        span = self.range_db.value()*20
        codes, order, peaks = self.maps[index]
        if self.mode.currentIndex() == 0:
            pixels = np.where(codes <= span, order, np.uint8(0))
            palette = ORDER_PALETTE
        else:
            levels = np.arange(2402)
            lut = np.where(levels > span, 0, 255-levels*254//span).astype(np.uint8)
            pixels = lut[codes]
            palette = PALETTE
        if level > 1:
            indices = np.arange(pixels.size, dtype=np.int32).reshape(pixels.shape)
            indices += peaks[level]
            pixels = pixels.ravel()[indices]
        pixels = np.ascontiguousarray(pixels[::-1])
        image = QImage(pixels.data, SIDE, SIDE, SIDE, QImage.Format_Indexed8).copy()
        image.setColorTable(palette)
        return image

    def _redraw(self):
        for view in self.views:
            view.update()

    def _set_outside(self):
        self._clear_probe()
        self.views[0].overlay_key = self.views[0].overlay = None
        points = np.empty((0, 6))
        if self.outside.isChecked() and self.result is not None:
            band, axis, pitch = self.key
            op = self.data.op
            c = {"na": op.na, "wavelength": op.size*op.na/op.F}
            points = pupil_orders.outside_points(c, op.beams, axis, pitch)
            allowed = {"dc": (0,), "zero": (0,), "first": (-1, 1), "second": (-2, 2),
                       "higher": (-2, 2), "other": (), "-2": (-2,), "+2": (2,),
                       "-1": (-1,), "+1": (1,)}
            if band != "all":
                points = points[np.isin(points[:, 2], allowed[band])]
        self.outside_points = points
        self.extent = tuple(np.abs(points[:, :2]).max(axis=0, initial=1.).tolist())
        self.zoom_to(1.)
        if self.outside.isChecked() and self.result is not None:
            self.readout.setText(f"瞳外几何中心 {len(points):,} 个 · 悬停查看叉号或瞳内功率。"
                                 if len(points) else "当前筛选下，−2 至 +2 级没有瞳外几何中心。")

    def fit_scale(self):
        width = min(view.width() for view in self.views)
        height = min(view.height() for view in self.views)
        return min((width/2-25)/self.extent[0], (height/2-25)/self.extent[1])

    def zoom_to(self, zoom, anchor=None):
        previous = self.zoom
        self.zoom = min(32., max(1., zoom))
        self.zoom_label.setText(f"{self.zoom:.2f}×" if self.zoom % 1 else f"{self.zoom:g}×")
        offset = self.offset
        if anchor is not None:
            offset = anchor+(offset-anchor)*(previous/self.zoom)
        self.pan(offset)

    def pan(self, offset):
        limits = [(1-1/self.zoom)*extent for extent in self.extent]
        self.offset = QPointF(*(max(-limit, min(limit, x))
                                for x, limit in zip((offset.x(), offset.y()), limits)))
        self._redraw()

    def _cancel_probe(self):
        self.hover.stop()
        self.want_probe = False
        if self.job is not None and self.job.cell is not None:
            self.job.cancelled.set()

    def _clear_probe(self):
        self._cancel_probe()
        self.pinned = False
        self.marker = self.cell = None
        self.readout.setText("移动鼠标查看两侧同一瞳坐标的功率")
        self.breakdown.setText("缩图显示邻域最强格，弱点可能被覆盖。放大或按级次筛选可分辨。")
        axis = self.axis.currentIndex()
        guide = ("V 线条 │  正级次向右 →", "H 线条 ─  正级次向上 ↑",
                 "+45° 线条 ↗  正级次朝左上 ↖", "−45° 线条 ↘  正级次朝右上 ↗")[axis]
        self.details.setText(guide + "。沿法向投影频率分带。悬停查看光源、带次 m 和 FFT 索引。"
                             if self.axis.isEnabled() else "直流只取频谱中心 (0, 0)，与线条方向无关。")
        if self.band.currentData() == "zero":
            self.breakdown.setText("零级带包含直流，还包含法向频率绝对值小于 "
                                   f"{.5/self.pitch.value():.6g} (1/nm) 的其他分量。")
        elif self.band.currentData() == "dc":
            self.breakdown.setText("直流只取掩模频谱的原点。每个照明方向各有一个直流落点。")
        self.details.setToolTip("")
        self._redraw()

    def _hit_outside(self, u, v):
        points = self.outside_points
        # 命中半径以屏幕像素计，缩放后仍可选中同一叉号。
        scale = self.views[0].transform()[1]
        distance = ((points[:, 0]-u)**2 + (points[:, 1]-v)**2)*scale**2
        hits = np.flatnonzero(distance <= 25.)
        if not len(hits):
            return False
        self._cancel_probe()
        self.cell = None
        nearest = hits[distance[hits].argmin()]
        # 完全重合时优先报告最上层的颜色，同时列明其他带次。
        tied = hits[distance[hits] == distance[nearest]]
        self.marker = int(tied[points[tied, 2].argmax()])
        self._update_readout()
        orders = "、".join(ORDER_NAMES[int(m)+2] for m in np.unique(points[hits, 2]))
        self.breakdown.setText(f"附近 {len(hits):,} 个几何中心 · m = {orders}。"
                               "叉号表示参考节距的预测位置，实际振幅可能为零。")
        self.details.setText("沿分带轴移动 m × λ / (NA × 节距)，单位瞳外不通光。此处无 FFT 功率读数。")
        self.details.setToolTip("")
        self._redraw()
        return True

    def inspect(self, u, v, index=0):
        if self.result is None or self.closed:
            return
        col, row = (round((1+x)*(SIDE-1)/2) for x in (u, v))
        in_grid = 0 <= col < SIDE and 0 <= row < SIDE
        # 瞳缘附近的叉号可能覆盖真实频点。在瞳内直接命中功率格时优先反查该格。
        if index == 0 and len(self.outside_points):
            on_power = in_grid and u*u+v*v <= 1 and self.result["counts"][row, col]
            if not on_power and self._hit_outside(u, v):
                return
        self.marker = None
        if not in_grid:
            self._clear_probe()
            return
        # 即使光标下原格非空，也必须跟随屏幕显示的邻域峰值。
        original = col, row
        level = self.views[index].level or 1
        codes, _, peaks = self.maps[index]
        if level > 1:
            y_peak, x_peak = divmod(row*SIDE + col + int(peaks[level][row, col]), SIDE)
            if codes[y_peak, x_peak] <= 20*self.range_db.value():
                col, row = x_peak, y_peak
        markers = self.views[index].hit_markers
        if markers and codes[row, col] > 20*self.range_db.value():
            x0, y0 = (1+u)*(SIDE-1)/2, (1+v)*(SIDE-1)/2
            distance, x, y = min(((x0-a)**2+(y0-b)**2, a, b) for a,b,_ in markers)
            if distance*(self.views[index].transform()[1]*2/(SIDE-1))**2 <= 4.3**2:
                col, row = x, y
        changed = (col, row) != self.cell
        self.cell = col, row
        self.probe_side = index
        self.snapped = original != self.cell
        self._update_readout()
        if not changed:
            return
        self._cancel_probe()
        n = self.result["counts"][row, col]
        self.breakdown.setText(self._bands_at(col, row) if n else "—")
        self.details.setToolTip("")
        self.want_probe = bool(n)
        if n:
            self.details.setText("正在查询贡献…")
            self.hover.start()
        else:
            x, y = (2*i/(SIDE-1)-1 for i in self.cell)
            self.details.setText("此格无入射功率" if x*x+y*y <= 1 else "圆瞳外")
        self._redraw()

    def _update_readout(self):
        prefix = "已锁定  " if self.pinned else ""
        if self.marker is not None:
            x, y, m, beam, sx, sy = self.outside_points[self.marker]
            self.readout.setText(prefix + f"瞳外 m = {ORDER_NAMES[int(m)+2]}  ·  u {x:+.5f}  v {y:+.5f}  ·  "
                                 f"光源 #{int(beam)+1} ({sx:+.5f}, {sy:+.5f})")
            return
        col, row = self.cell
        n = self.result["counts"][row, col]
        a, b = (self.result[k][row, col] for k in ("before", "after"))
        x, y = (2*i/(SIDE-1)-1 for i in self.cell)
        if self.snapped:
            prefix += "缩图吸附  "
        codes = self.maps[self.probe_side][0]
        if (a, b)[self.probe_side] and codes[row, col] > 20*self.range_db.value():
            prefix += "弱点低于下限  "
        self.readout.setText(prefix + f"u {x:+.4f}  v {y:+.4f} · 入瞳 {a:.7g}  出瞳 {b:.7g} · {n:,} 对贡献")

    def _bands_at(self, col, row):
        groups = self.result["groups"][:, :, row, col]
        active = np.flatnonzero(groups.any(axis=0))
        names = ["m = "+name for name in ORDER_NAMES[:-1]] + ["其余 |m| ≥ 3"]
        if len(active) == 1:
            return "所属带   " + names[active[0]]

        def summary(values):
            if not values.any():
                return "无功率"
            k = values.argmax()
            return names[k]+" 主导" if values[k] > values.sum()*.5 else "无过半带"

        parts = [f"{ORDER_NAMES[k]}\u00a0{groups[0, k]:.4g}/{groups[1, k]:.4g}" for k in active]
        return (f"混合格 · 入瞳 {summary(groups[0])}，出瞳 {summary(groups[1])}   "
                "各带功率（入/出）  " + "   ·   ".join(parts))

    def _show_sources(self, sources, error):
        if error or not sources:
            self.details.setText(error or "未找到贡献")
            return
        lines = []
        for s in sources:
            m = pupil_orders.order_of(self.data, s["i"], s["j"], *self.key[1:])
            signed = f"{m:+d}" if m else "0"
            lines.append(f"光源 #{s['source']+1}   m = {signed}   FFT 索引 ({s['i']:+d}, {s['j']:+d})   "
                         f"落点 ({s['u']:+.5f}, {s['v']:+.5f})   入 {s['before']:.6g}   出 {s['after']:.6g}")
        more = f"   ·   悬停此行看前 {len(lines)} 对" if len(lines) > 1 else ""
        self.details.setText("按出瞳优先   "+lines[0]+more)
        self.details.setToolTip("\n".join(lines))
