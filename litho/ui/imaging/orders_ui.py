"""理想光栅、版图标量频谱与逐源电磁衍射。"""
from copy import deepcopy

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QRectF, QPointF, QSignalBlocker, Signal
from PySide6.QtGui import QFontDatabase, QColor, QImage, QPainter, QPen

import litho.imaging.optics as optics
import litho.imaging.order_axes as order_axes
from litho.ui.imaging.order_modes_ui import GridPanel, RcwaPanel, StrictPanel
import litho.imaging.source as source
from litho.ui.imaging.all_orders_ui import AllOrders, ORDER_COLORS, ORDER_NAMES, band_fields, field


class Spectrum:
    """标量 FFT 诊断，数组 [fy, fx]，正指数分析。保留未施加阴影的 RCWA 输入。"""

    def __init__(self, c, mask, progress=None, cancel=None):
        # 频带统计要求所有源共用一个掩模谱。独立求解时才能引入逐源 Jones 矩阵。
        diagnostic = dict(c, polarization="scalar", em_on=False, jones_on=False,
                          tmm_on=False, trace_on=False, source_jones=[], jones_map=[],
                          defect_on=False)
        self.shadow_note = "已启用几何阴影" if diagnostic.get("mask3d_on", True) else "未启用几何阴影"
        if c.get("defect_on"):
            self.shadow_note += " · 标量共用谱不含逐源膜内缺陷"
        if c.get("edge_roughness_on"):
            self.shadow_note += " · 含粗糙边缘"
        op = self.op = optics.Optics(diagnostic, mask, cancel=cancel, collect_power=True)
        self.rcwa_input = None
        if c.get("em_on", False):
            self.rcwa_input = deepcopy(c), np.array(mask, copy=True)
            op._check()
        self.power = op.full_power
        del op.full_power
        self.total = self.power.sum()
        self._profiles = {}
        self.h = len(op.freq) // 2
        self.center = op.n // 2
        self.incident = np.abs(op.spec) ** 2
        self.average = np.zeros_like(self.incident)
        self.offsets = op.freq / op.F
        beams = op.beams
        weights = beams[:, 2]
        if weights.min() <= weights.max()*np.finfo(float).eps:
            beams = beams[np.argsort(weights, kind="stable")]
        for k, (x, y, weight) in enumerate(beams):
            op._check()
            self._accumulate(self.average, x, y, weight)
            if progress is not None and (k % max(1, len(op.beams)//150) == 0 or k+1==len(op.beams)):
                progress((k+1)/len(op.beams), f"计算通光频谱 · 照明点 {k+1}/{len(op.beams)}")
        self.average_total = self.average.sum()
        op.cancel = None

    def _accumulate(self, result, sx, sy, weight):
        op = self.op
        # Bound the temporary mesh to the actual pupil and keep work cancellable.
        x, y = sx+self.offsets, sy+self.offsets
        start, end = np.searchsorted(x, (-1-3e-12, 1+3e-12))
        lo, hi = np.searchsorted(y, (-1-3e-12, 1+3e-12))
        if start >= end:
            return
        cols = slice(start, end)
        xx = x[cols]
        for row in range(lo, hi, 128):
            op._check()
            rows = slice(row, min(row+128, hi))
            yy = y[rows, None]
            inside = yy**2 + xx**2 <= 1+3e-12
            if op.pupil is None:
                amp = 1-(1-op.edge)*np.minimum(1, xx**2+yy**2)
                result[rows, cols] += np.where(inside, weight*(self.incident[rows,cols]*amp**2/op.clear), 0.)
            else:
                r,k = np.nonzero(inside)
                result[row+r,start+k] += weight*(self.incident[row+r,start+k]*op._amp(xx[k],y[row+r])**2/op.clear)

    def transmit(self, sx, sy):
        result = np.zeros_like(self.incident)
        self._accumulate(result,sx,sy,1.)
        return result

    def _profile(self, power, axis):
        if axis < 2:
            return power.sum(axis=axis)
        # 逐行平移累加 i+j。反转列后对应 j−i，无需二维级次索引。
        rows, cols = power.shape
        profile = np.zeros(rows + cols - 1)
        for j, row in enumerate(power[:, ::-1] if axis == 2 else power):
            profile[j:j+cols] += row
        return profile

    def bands(self, power, axis, pitch):
        # 只缓存固定频谱的一维投影，不保留拖动前的探针数组。
        if power is self.power or power is self.average:
            key = (power is self.power, axis)
            if key not in self._profiles:
                self._profiles[key] = self._profile(power, axis)
            profile = self._profiles[key]
        else:
            profile = self._profile(power, axis)
        rows, cols = power.shape
        # 偶数 FFT 负侧多一格，反转列时零点也需反转。
        if axis < 2:
            zero = len(profile)//2
        else:
            zero = rows//2 + ((cols-1)//2 if axis == 2 else cols//2)
        f = np.arange(len(profile)) - zero
        # 对角线上的每个点与 (0, j±i) 同带。
        i, j = (f, 0) if axis == 0 else (0, f)
        m = order_axes.indices(i, j, axis, pitch, self.op.size)
        index = np.select([m == i for i in (0, -1, 1, -2, 2)], range(5), 5)
        return np.bincount(index, profile, minlength=6)


INK, TEAL, AMBER = "#143653", "#008887", "#bc570e"
NAMES = ("0", "−1", "+1", "−2", "+2", "|m| ≥ 3")
ORDERS = np.array([0, -1, 1, -2, 2])
STYLE = """
QDialog#orders {background:#f0f6fa}
QDialog#orders QWidget {color:#153754; font: 13px "Microsoft YaHei UI"}
QDialog#orders QFrame#card {background:white; border:1px solid #d2e2ea; border-radius:8px}
QDialog#orders QLabel#heading {font-size:16px; font-weight:bold}
QDialog#orders QLabel#metric {color:#007976; font-weight:bold}
QDialog#orders QAbstractSpinBox, QDialog#orders QComboBox, QDialog#orders QPushButton {
 background:white; border:1px solid #bbd2df; border-radius:4px; padding:4px 7px}
QDialog#orders QPushButton:hover {background:#dcf7f6; border-color:#008887}
QDialog#orders QTableWidget {background:white; alternate-background-color:#f0f8fa;
 gridline-color:#e1edf2; border:0}
QDialog#orders QHeaderView::section {background:#e0f2f5; padding:4px; border:0}
"""


def _label(value="", name=""):
    label = Q.QLabel(value)
    label.setObjectName(name)
    return label


def _spin(lo, hi, value, step, decimals=4):
    spin = Q.QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setRange(lo, hi)
    spin.setValue(value)
    spin.setSingleStep(step)
    spin.setKeyboardTracking(False)
    return spin


def _card(layout, stretch=0):
    frame = Q.QFrame()
    frame.setObjectName("card")
    layout.addWidget(frame, stretch)
    body = Q.QVBoxLayout(frame)
    body.setContentsMargins(9, 6, 9, 6)
    body.setSpacing(4)
    return body


def _heat(values, peak):
    """相对峰值功率 −60 至 0 dB，低于下限留白。"""
    t = np.linspace(0, 1, 256)
    colors = np.array([[246, 250, 253], [163, 223, 227], [4, 161, 162],
                       [21, 86, 140], [13, 36, 77]])
    palette = np.stack([np.interp(4*t, range(5), ch) for ch in colors.T], axis=1)
    db = np.log10(np.maximum(values / (peak or 1), 1e-6))
    rgb = np.ascontiguousarray(palette[((db + 6) * 42.5).clip(0, 255).astype('u1')], dtype='u1')
    h, w = values.shape
    return QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888).copy()


class Plot(Q.QWidget):
    probe = Signal(float, float)
    inspect = Signal(int, int)

    def __init__(self, data, pupil):
        super().__init__()
        self.data, self.pupil = data, pupil
        self.setMinimumSize(300, 210)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.show_outside = True
        self.full = False
        self.image = QImage()
        self.last_mode = None

    def refresh(self, source, axis, pitch, mode, transmitted):
        self.source = np.array(source)
        self.axis, self.pitch = axis, pitch
        d = self.data
        self.full = not self.pupil and mode == 1
        if not self.pupil and (mode != self.last_mode or mode == 2):
            self.last_mode = mode
            values = (d.incident, d.power, transmitted, d.average)[mode]
            # 一次按最终块宽取峰值，避免完整 FFT 的半幅临时数组。
            self.block = 1
            while len(values) > 256*self.block:
                self.block *= 2
            if self.block > 1:
                starts = np.arange(0, len(values), self.block)
                values = np.maximum.reduceat(values, starts, axis=1)
                values = np.maximum.reduceat(values, starts, axis=0)
            self.peak = float(values.max())
            self.image = _heat(values[::-1], self.peak)
        self.update()

    def set_show_outside(self, enabled):
        self.show_outside = enabled
        self.update()

    def geometry_units(self):
        d = self.data
        half = min(self.width() / 2 - 68, self.height() / 2 - 28)
        if self.pupil:
            # 为单位瞳内任一源点的 ±2 级留边。拖动探针时比例保持不变。
            delta = d.op.size / self.pitch / d.op.F
            extent = max(1.2, 1.1*(1 + 2*delta)) if self.show_outside else 1.2
        else:
            extent = (d.center + .5 if self.full else d.h + .5) / d.op.F
        return QPointF(self.width()/2, self.height()/2), half / extent, extent

    def mouseMoveEvent(self, event):
        origin, scale, extent = self.geometry_units()
        pos = (event.position() - origin) / scale
        x, y = pos.x(), -pos.y()
        if self.pupil:
            if event.buttons() & Qt.LeftButton:
                self.probe.emit(x, y)
                return
            x, y = np.array([x, y]) - self.source
        i, j = np.rint(np.array([x, y]) * self.data.op.F).astype(int)
        self.inspect.emit(int(i), int(j))

    def mousePressEvent(self, event):
        self.mouseMoveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        d = self.data
        origin, scale, extent = self.geometry_units()
        half = extent * scale
        p.translate(origin)
        step = scale / d.op.F
        shift = QPointF(self.source[0], -self.source[1]) * scale
        center = QPointF() if self.pupil else -shift
        p.setRenderHint(QPainter.Antialiasing)
        if self.pupil:
            p.setBrush(QColor("#e0f6f5"))
            p.setPen(Qt.NoPen)
            p.drawEllipse(center, scale, scale)
        else:
            edge = -(d.center + .5 if self.full else d.h + .5) * step
            side = self.image.width() * self.block * step
            p.drawImage(QRectF(edge, -edge-side, side, side), self.image)
        p.setPen(QPen(QColor("#84a6b8"), 1, Qt.DashLine))
        p.drawLine(QPointF(-half, 0), QPointF(half, 0))
        p.drawLine(QPointF(0, -half), QPointF(0, half))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(TEAL if self.pupil else AMBER), 2))
        p.drawEllipse(center, scale, scale)
        p.setPen(QColor(INK))
        for s in (-1, 1):
            val = s * (1 if self.pupil else (d.center if self.full else d.h)/d.op.size)
            if not val or (self.pupil and scale < 14):
                continue
            tick = s*scale if self.pupil else val*d.op.size*step
            p.drawText(QRectF(tick-31, half+3, 62, 20), Qt.AlignCenter, f"{val:.4g}")
            p.drawText(QRectF(-half-66, -tick-10, 62, 20), Qt.AlignRight | Qt.AlignVCenter, f"{val:.4g}")
        p.drawText(QPointF(half+4, -4), "X")
        p.drawText(QPointF(5, -half-4), "+Y")
        nx, ny = order_axes.normal(self.axis)
        direction = QPointF(nx, -ny)
        spacing = step*d.op.size/self.pitch
        # 瞳面沿源点展开，频谱沿原点展开。只在屏幕坐标中反转 Y。
        base = shift if self.pupil else QPointF()
        p.save()
        p.setClipRect(QRectF(-half, -half, 2*half, 2*half))
        p.setPen(QPen(QColor("#7497ad"), 1, Qt.DotLine))
        p.drawLine(base - direction*(3*half), base + direction*(3*half))
        if not self.pupil and spacing >= 14:
            tangent = QPointF(ny, nx)*(2*half)
            for boundary in (-2.5, -1.5, -.5, .5, 1.5, 2.5):
                if abs(boundary*spacing) <= np.sqrt(2)*half:
                    point = direction*(boundary*spacing)
                    p.drawLine(point - tangent, point + tangent)
        p.restore()
        if not self.pupil:
            return
        # 点位保持物理坐标。大节距下分开文字标签，以引线标明中心。
        gap = (32, 24, 34, 34)[self.axis]
        marks = []
        for m, label, tint in zip(range(-2, 3), ORDER_NAMES, ORDER_COLORS):
            pos = shift + direction * (m*spacing)
            inside = QPointF.dotProduct(pos, pos) <= scale**2*(1+3e-12)
            if inside or self.show_outside:
                marks.append((pos, QColor(tint), label, inside))
        if not marks:
            return
        if self.axis >= 2:
            tangent = QPointF(ny, nx)
            offset = tangent * (-30 if QPointF.dotProduct(shift, tangent) > 0 else 30)
        elif self.axis == 1:
            offset = QPointF(-28 if shift.x() > half - 46 else 28, 0)
        else:
            offset = QPointF(0, 26 if shift.y() < -half + 36 else -26)
        first = QPointF.dotProduct(marks[0][0], direction)
        if spacing < gap:
            span = (len(marks)-1)*gap
            start = min(half-span, max(-half, first - (gap-spacing)*(len(marks)-1)/2))
        for i, (pos, color, label, inside) in enumerate(marks):
            a = pos + offset
            if spacing < gap:
                a += direction * (start-first + i*(gap-spacing))
                p.setPen(QPen(QColor("#7497ad"), 1))
                p.drawLine(pos, a)
            p.setPen(QPen(QColor(INK), 1))
            p.setBrush(color)
            p.drawEllipse(pos, 7, 7)
            if not inside:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("white"))
                p.drawEllipse(pos, 4, 4)
            rect = QRectF(a.x()-14, a.y()-10, 28, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(rect, 4, 4)
            p.setPen(QColor(INK))
            p.drawText(rect, Qt.AlignCenter, label)


class OrdersDialog(Q.QDialog):
    def __init__(self, parent, c, mask, data=None):
        super().__init__(parent)
        if Q.QApplication.platformName() == "offscreen" and "Microsoft YaHei UI" not in QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        self.data = d = data if data is not None else Spectrum(c, mask)
        op = d.op
        self.setWindowTitle("计算光刻研究工具 · 衍射级次与瞳面通光分析 · "+source.MODES.get(c.get("source","disk"),"当前照明"))
        self.setObjectName("orders")
        self.setStyleSheet(STYLE)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1110, 820)
        root = Q.QVBoxLayout(self)
        top = Q.QHBoxLayout()
        root.addLayout(top)
        title = _label("衍射级次", "heading")
        title.setToolTip("衍射级次（Diffraction Orders）与瞳面通光分析")
        top.addWidget(title)
        metrics = _label(f"数值孔径 NA {op.na:g}  波长 λ {c.get('wavelength', 13.5):g}\u00a0nm  "
                         f"截止 {op.F/op.size:.6g}\u00a0(1/nm)  Δf\u00a0{1/op.size:.6g}\u00a0(1/nm)  "
                         f"FFT\u00a0{op.n}×{op.n}", "metric")
        metrics.setWordWrap(True)
        metrics.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        metrics.setToolTip("数值孔径（NA，Numerical Aperture）描述物镜的收光能力。λ 为曝光波长（Wavelength）。\n"
                           "截止频率（Cutoff Frequency）为 NA / λ，频率步长 Δf 为窗口边长的倒数。\n"
                           "FFT 为快速傅里叶变换（Fast Fourier Transform），这里显示采样网格大小。")
        top.addWidget(metrics, 1)
        self.tabs = Q.QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane{border:0}
            QTabBar::tab{background:#dceaf0;padding:8px 17px;color:#33536b}
            QTabBar::tab:selected{background:#0b726f;color:white;font-weight:bold}
        """)
        # The two original band views share one mode. Keep their tab order and
        # state intact, including a manually positioned probe, during comparisons.
        modes = Q.QHBoxLayout()
        root.addLayout(modes)
        self.reader_buttons = []
        self.reader_group = Q.QButtonGroup(self)
        labels = ["一维理想线栅 · 解析", "频带积分 · 标量 FFT", "二维分格 · 标量 FFT"]
        if d.rcwa_input is not None:
            labels.append("RCWA · 逐源偏振")
        for idx, text in enumerate(labels):
            btn = Q.QPushButton(text)
            btn.setCheckable(True)
            btn.setMinimumHeight(35)
            btn.setStyleSheet("QPushButton{font-weight:600;border-radius:6px;}"
                              "QPushButton:checked{background:#006d65;color:white;border-color:#006d65;}")
            btn.setCursor(Qt.PointingHandCursor)
            self.reader_group.addButton(btn,idx)
            self.reader_buttons.append(btn)
            modes.addWidget(btn,1)
        self.reader = Q.QStackedWidget()
        self.strict = StrictPanel(d, c, self)
        self.grid = GridPanel(d, c, self)
        for page in (self.strict,self.tabs,self.grid):
            self.reader.addWidget(page)
        self.rcwa = None
        if d.rcwa_input is not None:
            self.rcwa = RcwaPanel(d, self)
            self.reader.addWidget(self.rcwa)
        self.reader.setCurrentWidget(self.strict)
        self.reader_buttons[0].setChecked(True)
        self.reader_group.idClicked.connect(self.set_reader)
        self._grid_init = False
        root.addWidget(self.reader, 1)
        single = Q.QWidget()
        self.tabs.addTab(single, "单照明点与频谱")
        self.all_orders = AllOrders(d, self.tabs)
        self.tabs.addTab(self.all_orders, "全照明点 · 入瞳与出瞳")
        root = Q.QVBoxLayout(single)
        root.setContentsMargins(3, 6, 3, 3)
        root.setSpacing(5)
        controls = Q.QHBoxLayout()
        root.addLayout(controls)
        self.beam = Q.QComboBox()
        self.beam.addItem("自由探针")
        self.beam.addItems([f"#{i}   w {w:.2%}" for i, w in enumerate(op.beams[:, 2], 1)])
        self.x, self.y = [_spin(-1, 1, 0, .05, 6) for _ in range(2)]
        reset = Q.QPushButton("轴上")
        self.axis = Q.QComboBox()
        self.axis.addItems(order_axes.LABELS)
        self.axis.setCurrentIndex(order_axes.default_axis(c))
        self.pitch = _spin(.001, 1e6, c.get("cd", 20)+c.get("gap", 24), 1, 3)
        field(controls, "照明点（Source Point）", self.beam,
              "w 为照明点在全源中的权重。自由探针只改变当前入射方向，不改变曝光配置或全源结果。")
        for axis, spin in (("X", self.x), ("Y", self.y)):
            field(controls, f"源点 {axis}（σ{axis.lower()}）", spin,
                  f"照明点沿 {axis} 轴的归一化坐标（Source Coordinate），以瞳半径为单位。")
        reset.setToolTip("将探针移到光轴上（On-axis），即 σx = σy = 0。")
        controls.addWidget(reset, 0, Qt.AlignBottom)
        controls.addStretch()
        band_fields(controls, self.axis, self.pitch)
        charts = Q.QHBoxLayout()
        root.addLayout(charts, 1)
        left, right = _card(charts, 1), _card(charts, 1)
        self.pupil, self.map = Plot(d, True), Plot(d, False)
        pupil_row = Q.QHBoxLayout()
        left.addLayout(pupil_row)
        pupil_row.addWidget(_label("物镜瞳 · 几何中心", "heading"))
        pupil_row.addStretch()
        self.show_outside = Q.QCheckBox("显示瞳外级次")
        self.show_outside.setChecked(self.pupil.show_outside)
        self.show_outside.setToolTip("勾选时自动缩放，显示 −2 至 +2 级的理想位置。取消后仅显示瞳内级次。仅影响左图。")
        self.show_outside.toggled.connect(self.pupil.set_show_outside)
        pupil_row.addWidget(self.show_outside)
        left.addWidget(self.pupil, 1)
        self.order_info = _label()
        self.order_info.setWordWrap(True)
        self.order_info.setToolTip("级间距（Order Spacing）为 λ / (NA × 参考节距)，源点半径为照明点到光轴的距离。")
        left.addWidget(self.order_info)
        left.addWidget(_label("拖动零级调整方向。实心在瞳内，振幅可能为零。空心为截止。"))
        row = Q.QHBoxLayout()
        right.addLayout(row)
        row.addWidget(_label("标量 FFT   (1/nm)", "heading"))
        row.addStretch()
        self.mode = Q.QComboBox()
        self.mode.addItems(["入瞳前 · 2 倍截止范围", "入瞳前 · 完整 FFT", "出瞳后 · 当前点", "出瞳后 · 全源加权"])
        self.mode.setToolTip("二维功率谱（Power Spectrum）。橙圈为当前照明点的通带，圆心为 −σ NA / λ。")
        row.addWidget(self.mode)
        right.addWidget(self.map, 1)
        self.scale_info = _label()
        self.scale_info.setWordWrap(True)
        right.addWidget(self.scale_info)
        right.addWidget(_label("橙圈为通带，虚线标示法向与带界，+Y 向上。"))
        bottom = _card(root)
        self.summary = _label("", "metric")
        self.summary.setWordWrap(True)
        self.summary.setToolTip("标量清场透射为全源加权的空白透光掩模出瞳功率，只计切趾与瞳振幅。")
        bottom.addWidget(self.summary)
        self.table = t = Q.QTableWidget(4, 7)
        t.setHorizontalHeaderLabels(["参考级次 m", *NAMES])
        t.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        t.verticalHeader().hide()
        t.verticalHeader().setMinimumSectionSize(22)
        t.verticalHeader().setDefaultSectionSize(25)
        t.setFixedHeight(134)
        t.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(Q.QAbstractItemView.NoSelection)
        t.setAlternatingRowColors(True)
        for r, name in enumerate(["几何中心 ρ", "入瞳前", "当前点出瞳", "全源加权出瞳"]):
            for k in range(7):
                item = Q.QTableWidgetItem(name if not k else "")
                item.setTextAlignment(Qt.AlignCenter)
                t.setItem(r, k, item)
        bottom.addWidget(t)
        self.detail = _label()
        self.detail.setWordWrap(True)
        bottom.addWidget(self.detail)
        note = _label(f"版图标量 FFT · {d.shadow_note}，不含 RCWA 或投影 Jones/TMM。零级带含直流与邻频，出瞳按标量全源清场归一。")
        note.setToolTip("零级带取 |p f·n| < ½，p 为参考节距，n 为线条法向。第 m 级的中心频率为 m / p。\n"
                        "入瞳前为版图 |FFT|²（按设置应用几何阴影），出瞳计入切趾和瞳振幅。")
        note.setWordWrap(True)
        bottom.addWidget(note)
        self.beam.currentIndexChanged.connect(self.choose)
        for spin in (self.x, self.y):
            spin.valueChanged.connect(lambda _: self.move_probe(self.x.value(), self.y.value()))
        reset.clicked.connect(lambda: self.move_probe(0, 0))
        self.pupil.probe.connect(self.move_probe)
        for chart in (self.pupil, self.map):
            chart.inspect.connect(self.inspect)
        self.axis.currentIndexChanged.connect(self.refresh)
        self.pitch.valueChanged.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.beam.setCurrentIndex(1)
        self.all_orders.set_reference(self.axis.currentIndex(), self.pitch.value())
        self.tabs.currentChanged.connect(self._switch_view)
        self.strict.activate(True)

    def set_reader(self, index):
        if index == self.reader.currentIndex():
            return
        if not 0 <= index < self.reader.count():
            raise ValueError("未知衍射分析模式")
        current = self.all_orders if self.tabs.currentIndex() == 1 else self
        if not self._grid_init and index == 2:
            self._grid_init = True
            self.grid.px.setValue(current.pitch.value())
            self.grid.py.setValue(current.pitch.value())
        self.reader_buttons[index].setChecked(True)
        self.reader.setCurrentIndex(index)
        self.strict.activate(index == 0)
        self.grid.activate(index == 2)
        if self.rcwa is not None:
            self.rcwa.activate(index == 3)
        if index == 1 and self.tabs.currentWidget() is self.all_orders:
            self.all_orders.activate()

    def _switch_view(self, index):
        panel = self.all_orders
        if index == 1:
            panel.set_reference(self.axis.currentIndex(), self.pitch.value())
            # combined=True preselects the full-source tab behind the grating.
            # Defer its projection until the band reader is actually opened.
            if self.reader.currentWidget() is self.tabs:
                panel.activate()
        else:
            with QSignalBlocker(self.axis), QSignalBlocker(self.pitch):
                self.axis.setCurrentIndex(panel.axis.currentIndex())
                self.pitch.setValue(panel.pitch.value())
            self.refresh()

    def done(self,code):
        if self.rcwa is not None:
            self.rcwa.shutdown()
        self.grid.shutdown()
        self.strict.shutdown()
        self.all_orders.shutdown()
        super().done(code)

    def choose(self, index):
        if index:
            self.set_source(*self.data.op.beams[index-1, :2])

    def move_probe(self, x, y):
        self.beam.setCurrentIndex(0)
        norm = max(1., np.hypot(x, y))
        self.set_source(x/norm, y/norm)

    def set_source(self, x, y):
        self.source = x, y
        for widget, value in zip((self.x, self.y), self.source):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.current = self.data.transmit(x, y)
        self.refresh()

    def refresh(self):
        d = self.data
        axis, pitch = self.axis.currentIndex(), self.pitch.value()
        for chart in (self.pupil, self.map):
            chart.refresh(self.source, axis, pitch, self.mode.currentIndex(), self.current)
        self.scale_info.setText(f"浅 → 深    −60 至 0 dB    ·    峰值 {self.map.peak:.5g}"
                                + (f"    ·    {self.map.block} × {self.map.block} 取峰值" if self.map.block > 1 else ""))
        delta = d.op.size / pitch / d.op.F
        self.order_info.setText(f"级间距  {delta:.4g} 瞳半径    ·    源点半径  {np.hypot(*self.source):.4f}")
        nx, ny = order_axes.normal(axis)
        rho = np.hypot(self.source[0] + ORDERS*delta*nx, self.source[1] + ORDERS*delta*ny)
        for k, value in enumerate(rho, 1):
            inside = value**2 <= 1 + 3e-12
            item = self.table.item(0, k)
            item.setText(f"{value:.3f}  " + ("瞳内" if inside else "截止"))
            item.setForeground(QColor(TEAL if inside else AMBER))
        self.table.item(0, 6).setText("多级合计")
        for r, power in enumerate((d.power, self.current, d.average), 1):
            for k, v in enumerate(d.bands(power, axis, pitch), 1):
                self.table.item(r, k).setText(f"{100*v:.5g}%")
        self.summary.setText(f"频带功率    入瞳前 {d.total:.4%}    当前点出瞳 {self.current.sum():.4%}"
                             f"    全源加权出瞳 {d.average_total:.4%}    清场透射 {d.op.clear:.4%}")
        self.inspect(0, 0)

    def inspect(self, i, j):
        d = self.data
        if not all(0 <= k+d.center < d.op.n for k in (i, j)):
            self.detail.setText("超出离散频谱范围")
            return
        f = np.array([i, j]) / d.op.size
        rho = np.hypot(*(np.array([i, j])/d.op.F + self.source))
        before = d.power[j+d.center, i+d.center]
        r, k = j+d.h, i+d.h
        after, avg = ((a[r, k] for a in (self.current, d.average))
                      if max(abs(i), abs(j)) <= d.h else (0., 0.))
        axis = self.axis.currentIndex()
        nx, ny = order_axes.normal(axis)
        projected = (i*nx + j*ny)/d.op.size
        m = order_axes.indices(i, j, axis, self.pitch.value(), d.op.size)
        band = f"{int(m):+d}" if m else "0"
        self.detail.setText(f"频点 ({i}, {j})    f ({f[0]:.5g}, {f[1]:.5g})"
                            f"    法向 {projected:.5g} (1/nm)    m={band}    ρ {rho:.5g}"
                            f"     入瞳前 {before:.5g}     当前点出瞳 {after:.5g}     全源 {avg:.5g}")


_windows = set()


def show_orders(parent, c, mask, *, data=None, combined=False):
    """非模态查看曝光快照。关闭时释放频谱缓存。"""
    window = OrdersDialog(parent, c, mask, data)
    if combined:
        window.tabs.setCurrentIndex(1)
    window.setAttribute(Qt.WA_DeleteOnClose)
    _windows.add(window)
    window.destroyed.connect(lambda: _windows.discard(window))
    window.show()
    return window
