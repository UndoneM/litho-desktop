"""理想光栅、二维 FFT 分格及逐源 RCWA 快照查看器。"""
import csv
import math
from io import StringIO
from itertools import chain, islice
from threading import Event

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as Q
from PySide6.QtCore import Qt

from litho.core import precision
import litho.imaging.exact_orders as exact_orders
import litho.imaging.grid_orders as grid_orders
import litho.imaging.order_axes as order_axes
from litho.ui.imaging.all_orders_ui import DARK, ORDER_COLORS, PUPIL_TITLES, field
from litho.ui.strict_plot import StrictPlot


def signed(value):
    return f"{value:+d}" if value else "0"


def percent(value):
    return f"{value*100:.5g}%" if value else "0%"


def note(text="", accent=False):
    item = Q.QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setWordWrap(True)
    item.setSizePolicy(Q.QSizePolicy.Ignored, Q.QSizePolicy.Preferred)
    item.setStyleSheet("color:#00685e;background:#e2f4ef;padding:7px;border-radius:5px;"
                       if accent else "color:#3c5a70;padding:2px")
    return item


def number(value, minimum=.001):
    box = Q.QDoubleSpinBox()
    box.setDecimals(6)
    box.setRange(minimum, 1e6)
    box.setKeyboardTracking(False)
    box.setValue(value)
    box.setMinimumWidth(108)
    return box


def card(row, stretch=1):
    frame = Q.QFrame()
    frame.setObjectName("card")
    row.addWidget(frame, stretch)
    result = Q.QVBoxLayout(frame)
    result.setContentsMargins(10, 9, 10, 9)
    result.setSpacing(5)
    return result


def table():
    widget = Q.QTableWidget()
    widget.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
    widget.setSelectionMode(Q.QAbstractItemView.SingleSelection)
    widget.setVerticalScrollMode(Q.QAbstractItemView.ScrollPerPixel)
    widget.setHorizontalScrollMode(Q.QAbstractItemView.ScrollPerPixel)
    widget.setStyleSheet("QTableWidget::item:selected{color:#092539;background:#ffd77c;}")
    widget.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
    widget.verticalHeader().setMinimumSectionSize(21)
    widget.setMinimumHeight(130)
    return widget


def item(text, tip=None):
    cell = Q.QTableWidgetItem(text)
    cell.setTextAlignment(Qt.AlignCenter)
    if tip:
        cell.setToolTip(tip)
    return cell


class _Task(C.QThread):
    """The caller cancels the previous generation before consuming a new snapshot."""
    def __init__(self, parent, work, *, background=False):
        super().__init__(Q.QApplication.instance() if background else parent)
        self.work, self.result, self.error = work, None, None
        self.cancelled = Event()
        if background:
            # LAPACK 只能在两次调用之间取消。关闭窗口时不在 GUI 线程等它返回。
            parent.destroyed.connect(self.cancel)
            self.parent().aboutToQuit.connect(self.stop)
        else:
            parent.destroyed.connect(self.stop)

    def run(self):
        try:
            self.result = self.work(self.cancelled.is_set)
        except InterruptedError:
            if not self.cancelled.is_set():
                self.error = "计算已中断"
        except Exception as exc:
            self.error = str(exc) or "无法计算当前参数"
        finally:
            self.work = None

    @C.Slot()
    def cancel(self):
        self.cancelled.set()

    def stop(self):
        self.cancel()
        self.wait()


class _Panel(Q.QWidget):
    background = False

    def __init__(self, data, parent):
        super().__init__(parent)
        self.data = data
        self.active = self.closed = False
        self.job = self.pending = self.result = self.key = None
        self.delay = C.QTimer(self, singleShot=True, interval=160)
        self.delay.timeout.connect(self._launch)
        self.root = Q.QVBoxLayout(self)
        self.root.setContentsMargins(4, 7, 4, 4)
        self.root.setSpacing(7)
        self.row = Q.QHBoxLayout()
        self.row.setSpacing(6)
        self.root.addLayout(self.row)
        self.beam = Q.QComboBox()
        self.beam.setSizeAdjustPolicy(Q.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.beam.setMinimumWidth(140)
        self.beam.addItem("全源加权", None)
        self.beam.addItems([f"#{i}  {w:.3%}" for i, w in enumerate(data.op.beams[:, 2], 1)])
        self.limit = Q.QSpinBox()
        self.limit.setRange(1, 8)
        self.limit.setPrefix("±")
        self.limit.setValue(2)
        self.export = Q.QPushButton("导出 CSV")
        self.export.setEnabled(False)
        self.export.clicked.connect(self.save)
        self.status = note()
        self.beam.currentIndexChanged.connect(self.change)
        self.limit.valueChanged.connect(self.change)

    def controls(self, *widgets):
        field(self.row, "级次范围", self.limit,
              "最大衍射级次（Maximum Order）。±N 表示从 −N 到 +N，二维时同时用于 X 和 Y。")
        field(self.row, "照明点（Source Point）", self.beam,
              "全源按原权重累加。单点沿用原方向，权重单独归一到 1。列表中显示其原始权重。")
        self.row.addStretch()
        self.row.addWidget(self.export, 0, Qt.AlignBottom)
        for w in widgets:
            signal = w.currentIndexChanged if isinstance(w, Q.QComboBox) else w.valueChanged
            signal.connect(self.change)

    def current_beam(self):
        return self.beam.currentIndex()-1 if self.beam.currentIndex() else None

    def activate(self, active):
        self.active = active
        if not active:
            self.delay.stop()
            self.pending = None
            if self.job:
                self.job.cancelled.set()
            return
        self.change()

    def shutdown(self):
        self.closed = True
        self.activate(False)
        if self.job and not self.background:
            self.job.stop()
            self.job.deleteLater()
        self.job = None

    def schedule(self, work, receive):
        self.pending = work, receive
        if self.job:
            self.job.cancelled.set()
        self.delay.start()

    def _launch(self):
        if not self.active or self.job or not self.pending or self.delay.isActive():
            return
        work, self.receive = self.pending
        self.pending = None
        self.job = _Task(self, work, background=self.background)
        self.job.finished.connect(self._finish)
        if self.background:
            self.job.finished.connect(self.job.deleteLater)
        self.job.start()

    def _finish(self):
        task = self.sender()
        if self.closed or self.job is not task:
            return
        self.job = None
        if not self.background:
            task.deleteLater()
        if self.active and not task.cancelled.is_set():
            if task.error:
                self.status.setText("请检查输入  ·  " + task.error)
            else:
                self.receive(task.result)
        self._launch()

    def save(self):
        if self.result is None:
            return
        path, _ = Q.QFileDialog.getSaveFileName(self, "保存级次功率", self.filename, "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as stream:
                csv.writer(stream).writerows(self.rows())
        except OSError as exc:
            Q.QMessageBox.warning(self, "保存失败", str(exc))


class _RcwaOrders:
    """按全域 [my, mx] 保存数值数组，仅在查看或导出时生成对应行。"""

    def __init__(self, info, u, v):
        self.info = info
        self.h = len(u)//2
        self.u, self.v = u, v
        shape = (len(v), len(u))
        self.propagating = np.empty(shape, bool)
        self.inside = np.empty(shape, bool)
        self.reflected = np.zeros((*shape, 2))
        self.out = np.zeros(shape)

    def __len__(self):
        return self.out.size

    def __getitem__(self, row):
        if row < 0:
            row += len(self)
        if not 0 <= row < len(self):
            raise IndexError(row)
        j, i = divmod(row, len(self.u))
        x, y = self.reflected[j, i]
        return (i-self.h, j-self.h, self.u[i], self.v[j], self.propagating[j, i],
                self.inside[j, i], x, y, x+y, self.out[j, i])


def _rcwa_orders(data, index, cancel):
    """功率以该源入射为 1，在物镜前后分别计量，不做清场归一。"""
    from litho.imaging import em_response, jones, rcwa

    c, mask = data.rcwa_input
    op = data.op
    precision.validate_rcwa(c)
    precision.check_coverage(c, op.beams)
    states = c.get("source_jones") if c.get("jones_on", True) else None
    if states is not None and len(states) not in (0, len(op.beams)):
        raise ValueError(f"逐源偏振须与 {len(op.beams)} 个正权光源一一对应。")
    sx, sy, _ = op.beams[index]
    matrix, info = em_response.solve_mask(c, mask, sx, sy, cancel=cancel)
    if cancel():
        raise InterruptedError
    # 局部截断阶数和自适应上限都不能用于定位合成谱的零级。
    h = matrix.shape[0]//2
    side = 2*h+1
    if matrix.shape != (side, side, 2, 2):
        raise ValueError("RCWA 返回的 Jones 谱须为奇数边长的方阵，每级为 2×2。")
    m = np.arange(-h, h+1)
    u, v = sx + m/op.F, sy + m/op.F
    result = _RcwaOrders(info, u, v)
    x0, y0, step, _ = rcwa._geometry(c, sx, sy)
    incident = jones._incident(c, index)
    # 分批计算，限制大合成谱的临时场内存，切换光源后可在批次之间取消。
    batch = max(1, 16384//side)
    for start in range(0, side, batch):
        if cancel():
            raise InterruptedError
        sl = slice(start, start+batch)
        inside = u**2 + v[sl, None]**2 <= 1 + 3e-12
        propagating = np.hypot(x0 + step*m, y0 + step*m[sl, None]) < 1
        result.inside[sl] = inside
        result.propagating[sl] = propagating
        # 同一入射态先相干叠加，再将独立态的强度相加。
        field = matrix[sl][propagating] @ incident
        result.reflected[sl][propagating] = (abs(field)**2).sum(axis=-1)
        row, col = np.nonzero(inside & propagating)
        if row.size:
            row += start
            x, y = u[col], v[row]
            z = np.sqrt(np.maximum(0., 1 - op.na**2*(x*x+y*y)))
            field = jones.vectors(c, op.na*x, op.na*y, z, index, matrix[row, col])
            result.out[row, col] = (abs(field)**2).sum(axis=0) * op._amp(x, y)**2
        if not np.isfinite(result.out[sl]).all() or not np.isfinite(result.reflected[sl]).all():
            raise ValueError("偏振功率非有限，请检查掩模、光源与瞳参数")
    result.total = result.reflected.sum()
    result.exit = result.out.sum()
    return result


class _RcwaModel(C.QAbstractTableModel):
    headers = ("mx", "my", "瞳 u", "瞳 v", "判读", "反射 X", "反射 Y", "反射合计", "出瞳")
    result = None

    def show_result(self, result):
        self.beginResetModel()
        self.result = result
        self.endResetModel()

    def rowCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() or self.result is None else len(self.result)

    def columnCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.headers[section]

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.TextAlignmentRole:
            return Qt.AlignCenter
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        row = self.result[index.row()]
        col = index.column()
        if col < 2:
            return signed(row[col])
        if col < 4:
            return f"{row[col]:+.5g}"
        if col == 4:
            return ("瞳内" if row[5] else "瞳外") if row[4] else "非传播"
        return percent(row[col+1])


def _rcwa_summary(result):
    info = result.info
    method, order = info["method"], info["order"]
    if method == "full":
        scope = f"全域求解 ±{order} 阶 · 全域谱 ±{result.h} 级"
    else:
        local = f"局部求解 ±{order} 阶"
        if not info["strict_tiles"]:
            local = "仅用解析解"
        elif info.get("min_order", order) < order:
            local = f"局部求解 ±{info['min_order']} 至 ±{order} 阶"
        scope = (f"{precision.RCWA_METHODS[method]} · {local}"
                 f" · 严格块 {info['strict_tiles']}/{info['total_tiles']}"
                 f" · 全域合成谱 ±{result.h} 级")
    state = {True: "已收敛", False: "未收敛", None: "未判定收敛"}[info["converged"]]
    if "status" in info:
        state = {"confirmed":"通光复谱达标", "unconfirmed":"未确认收敛",
                 "fixed":"固定阶未判定", "analytic":"均匀层解析解"}[info["status"]]
        if info["status"]=="unconfirmed":
            state += "（" + info["cause"] + "）"
    if info.get("failed") and method != "full":
        state += f" {info['failed']}/{info['checked']} 次独立求解"
    if info.get("message"):
        state += "（求解失败，保留最后有效阶）"
    mode = "自适应" if info["adaptive"] else "手动"
    error = ""
    if "effective_error" in info:
        if info["effective_error"] is not None:
            error = f" · 末次有效复谱变化 {info['effective_error']:.3%}"
    elif info["error"] is not None:
        label = "相对误差估计" if method == "full" else "局部最大相对误差估计"
        error = f" · {label} {info['error']:.4g}"
    return f"{scope} · {mode} · {state}{error} · 后端 {info['backend']}"


class RcwaPanel(_Panel):
    background = True
    filename = "RCWA逐源偏振功率.csv"

    def __init__(self, data, parent=None):
        super().__init__(data, parent)
        self.beam.removeItem(0)
        field(self.row, "照明点", self.beam, "按正权光源顺序选择，百分比为原始权重。", inline=True)
        self.row.addStretch()
        self.row.addWidget(self.export)
        c, _ = data.rcwa_input

        def enabled(key):
            values = c.get(key)
            if not c.get("jones_on", True):
                return False
            return values.size > 0 if isinstance(values, np.ndarray) else bool(values)

        pol = "逐源 Jones" if enabled("source_jones") else {
            "x": "X 线偏振", "y": "Y 线偏振"}.get(c.get("polarization"), "非偏振")
        pupil = "六镜 TMM" if c.get("tmm_on") else "单位 Jones"
        if enabled("jones_map"):
            pupil = "实测 Jones"
        limit = c.get("rcwa_order", 3)
        setting = (f"自适应上限 ±{limit} 阶 · 容差 {c.get('rcwa_tol', .01)}"
                   if c.get("rcwa_adaptive") else f"手动设置 ±{limit} 阶")
        local = c.get("rcwa_method", "full") != "full"
        self.root.addWidget(note(
            f"RCWA {'局部' if local else '全域'}{setting} · 晶圆侧全域周期 {data.op.size:g} nm"
            f" · 入射 {pol} · 投影瞳 {pupil}", True))
        self.root.addWidget(self.status)
        self.saving = None
        self.table = Q.QTableView()
        self.model = _RcwaModel(self.table)
        self.table.setModel(self.model)
        self.table.setSelectionMode(Q.QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(Q.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalScrollMode(Q.QAbstractItemView.ScrollPerPixel)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(Q.QHeaderView.Fixed)
        self.table.verticalHeader().setDefaultSectionSize(25)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(Q.QHeaderView.Stretch)
        # 用代表值留出级次和判读列，窄窗口优先保留科学计数法的指数。
        metrics = self.table.fontMetrics()
        for col, sample in ((0, "+9999"), (1, "+9999"), (4, "非传播")):
            header.setSectionResizeMode(col, Q.QHeaderView.Fixed)
            header.resizeSection(col, metrics.horizontalAdvance(sample)+12)
        self.root.addWidget(self.table, 1)
        if local:
            meaning = "严格块按局部周期求解 RCWA。"
            if c.get("rcwa_method") == "hybrid":
                meaning += "其余块用均匀层近似。"
            meaning += "局部增阶收敛不保证分区近似精度。"
        else:
            meaning = "全域按整个窗口的周期求解。"
        meaning += ("误差按相邻阶通光复谱的相对变化估计。" if c.get("rcwa_adaptive")
                    else "覆盖入瞳后仍需检查增阶收敛。")
        self.root.addWidget(note(
            meaning + "mx、my 分别为全域谱的 X、Y 级次。单源入射功率为 1，未乘源权重或做清场归一。"
            "反射 X/Y 为掩模侧正交偏振功率。"
            "倏逝和掠射级不计功率。出瞳另计圆瞳、切趾、瞳振幅与投影偏振响应。"))

    def change(self, *_):
        index = self.beam.currentIndex()
        if not self.active or index < 0 or (self.key == index and self.result is not None):
            return
        self.key = index
        self.result = None
        self.model.show_result(None)
        self.export.setEnabled(False)
        self.status.setText(f"正在计算光源 #{index+1} 的 RCWA 偏振功率，切换光源或页面可取消…")
        data = self.data
        self.schedule(lambda stop: _rcwa_orders(data, index, stop), self.display)

    def display(self, result):
        self.result = result
        self.model.show_result(result)
        center = len(result)//2
        self.table.selectRow(center)
        self.table.scrollTo(self.model.index(center, 0), Q.QAbstractItemView.PositionAtCenter)
        sx, sy, w = self.data.op.beams[self.key]
        self.status.setText(f"{_rcwa_summary(result)}\n"
                            f"光源 #{self.key+1} ({sx:+.5g}, {sy:+.5g}) · 权重 {w:.4%} · "
                            f"谱内反射 {percent(result.total)} · 出瞳 {percent(result.exit)}")
        self.export.setEnabled(self.saving is None)

    def rows(self):
        # 导出使用点击时的快照，切换光源不会混写。
        result = self.result
        source = (self.key+1, *self.data.op.beams[self.key])
        keys = ("method", "order", "adaptive", "converged", "error", "backend",
                "strict_tiles", "total_tiles", "min_order", "failed", "checked", "status", "cause",
                "effective_error", "minimum_limit")
        metadata = tuple(result.info.get(k) for k in keys)
        header = ("source", "sx", "sy", "weight", "mx", "my", "u", "v", "propagating",
                  "in_disk", "reflected_x", "reflected_y", "reflected_total", "exit",
                  *keys, "spectrum_half_width")
        return chain([header], ((*source, *row, *metadata, result.h) for row in result))

    def save(self):
        if self.result is None or self.saving is not None:
            return
        if len(self.result) <= 4096:
            return super().save()
        path, _ = Q.QFileDialog.getSaveFileName(self, "保存级次功率", self.filename, "CSV (*.csv)")
        if not path:
            return
        rows = self.rows()
        self.export.setEnabled(False)
        self.export.setText("正在导出…")
        self.saving = _Task(self, lambda stop: _write_orders(path, rows, stop), background=True)
        self.saving.finished.connect(self._saved)
        self.saving.finished.connect(self.saving.deleteLater)
        self.saving.start()

    def _saved(self):
        task, self.saving = self.saving, None
        if not self.closed:
            self.export.setText("导出 CSV")
            self.export.setEnabled(self.result is not None)
            if task.error:
                Q.QMessageBox.warning(self, "保存失败", task.error)

    def shutdown(self):
        if self.saving:
            self.saving.cancel()
        super().shutdown()


def _write_orders(path, rows, cancel):
    """大谱分批写出，取消时保留目标原文件。"""
    output = C.QSaveFile(path)
    if not output.open(C.QIODevice.WriteOnly):
        raise OSError(output.errorString())
    while not cancel():
        batch = StringIO()
        csv.writer(batch).writerows(islice(rows, 1024))
        if not batch.tell():
            if not output.commit():
                raise OSError(output.errorString())
            return
        data = batch.getvalue().encode("utf-8" if output.pos() else "utf-8-sig")
        if output.write(data) != len(data):
            raise OSError(output.errorString())
    output.cancelWriting()
    raise InterruptedError


class StrictPanel(_Panel):
    filename = "一维线栅级次.csv"
    hint = "悬停读方向和功率，点击点或表格行只看该级。滚轮缩放，拖动平移，双击复位。"

    def __init__(self, data, c, parent=None):
        super().__init__(data, parent)
        self.axis = Q.QComboBox()
        self.axis.addItems(order_axes.LABELS)
        self.axis.setCurrentIndex(order_axes.default_axis(c))
        self.cd = number(c.get("cd", 20.), 0.)
        self.pitch = number(c.get("cd", 20.)+c.get("gap", 24.))
        field(self.row, "线条方向", self.axis,
              "线条方向（Line Orientation）从 +X 逆时针量起，+Y 向上。\n"
              "衍射沿线条法向展开，正级次方向为 V →、H ↑、+45° ↖、−45° ↗。")
        field(self.row, "节距（Pitch）/ nm", self.pitch,
              "节距（Pitch）是沿线条法向测得的相邻亮线中心距，等于亮线宽加净间距。节距越大，级间距越小。")
        field(self.row, "亮线宽（CD）/ nm", self.cd,
              "关键尺寸（CD，Critical Dimension）在这里指每个周期的透光宽度，范围为 0 到节距。")
        self.controls(self.axis, self.cd, self.pitch)
        self.root.addWidget(note("无限周期矩形线栅的标量解析解。只沿用照明和物镜振幅，不读取版图，不含几何阴影、RCWA 或投影 Jones/TMM。", True))
        row = Q.QHBoxLayout()
        self.root.addLayout(row)
        self.outside = Q.QCheckBox("显示瞳外级次")
        self.outside.setToolTip("显示圆瞳外被截止的衍射级次（Diffraction Orders），不改变表中功率。")
        self.outside.setChecked(True)
        row.addWidget(self.outside)
        self.filter = Q.QComboBox()
        self.filter.addItem("全部级次", None)
        field(row, "查看", self.filter, "筛选图中显示的级次。表格始终列出整个设定范围。", inline=True)
        duty_label = Q.QLabel("占空比（Duty Cycle）")
        duty_label.setToolTip("占空比（Duty Cycle）= 亮线宽（CD）÷ 节距（Pitch）。预设只调整亮线宽，节距保持不变。")
        row.addWidget(duty_label)
        for duty in (.3, .5):
            btn = Q.QPushButton(f"{duty:.0%}")
            btn.setAccessibleName(f"占空比 {duty:.0%}")
            btn.setToolTip(f"将亮线宽（CD）设为当前节距（Pitch）的 {duty:.0%}。")
            btn.clicked.connect(lambda checked=False, d=duty: self.cd.setValue(d*self.pitch.value()))
            row.addWidget(btn)
        row.addStretch()
        row.addWidget(Q.QLabel("● 瞳内有光　○ 零振幅　× 截止　+Y ↑"))
        self.filter.currentIndexChanged.connect(self.draw)
        self.outside.toggled.connect(self.draw)
        row = Q.QHBoxLayout()
        self.root.addLayout(row, 3)
        self.plots = []
        for after, label in enumerate(PUPIL_TITLES):
            body = card(row)
            body.addWidget(Q.QLabel(label, objectName="heading"))
            view = StrictPlot(self, after=bool(after))
            view.read.connect(self.probe)
            view.picked.connect(self.pick)
            body.addWidget(view, 1)
            self.plots.append(view)
        self.plots[0].link_view(self.plots[1])
        self.readout = note(self.hint)
        self.root.addWidget(self.readout)
        self.root.addWidget(self.status)
        self.table = table()
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(["级次 m", "振幅系数", "截止前功率", "瞳内入射", "出瞳功率", "瞳内方向数", "判读"])
        for col, tip in enumerate(("衍射级次（Diffraction Order）", "振幅系数（Amplitude Coefficient），保留正负号。",
                                   "截止前功率（Incident Power）", "瞳内入射功率（In-pupil Power）",
                                   "出瞳功率（Exit Pupil Power）")):
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.setSelectionBehavior(Q.QTableWidget.SelectRows)
        self.table.cellClicked.connect(lambda row, col: self.pick(row-self.limit.value()))
        self.root.addWidget(self.table, 2)
        self.root.addWidget(note("照明总功率为 1。截止前功率为振幅系数的平方。瞳内入射只计圆瞳内的方向，出瞳功率还计入物镜振幅。"))

    def probe(self, text):
        self.readout.setText(text or self.hint)

    def pick(self, m):
        index = self.filter.findData(m)
        if index >= 0:
            self.filter.setCurrentIndex(0 if index == self.filter.currentIndex() else index)

    def change(self, *_):
        if not self.active:
            return
        key = (self.axis.currentIndex(), self.pitch.value(), self.cd.value(),
               self.limit.value(), self.current_beam())
        if self.result is not None and key == self.key:
            return
        self.result = None
        self.export.setEnabled(False)
        self.table.setRowCount(0)
        self.draw()
        self.status.setText("正在计算理论级次…")
        self.key = key
        data = self.data
        self.schedule(lambda stop: exact_orders.solve(data, *key, cancel=stop), self.display)

    def display(self, result):
        self.result = result
        self.export.setEnabled(True)
        axis, pitch, cd, limit, beam = self.key
        old = self.filter.currentData()
        with C.QSignalBlocker(self.filter):
            self.filter.clear()
            self.filter.addItem("全部级次", None)
            for m in range(-limit, limit+1):
                self.filter.addItem(signed(m)+" 级", m)
            self.filter.setCurrentIndex(max(0, self.filter.findData(old)) if old is not None else 0)
        self.table.setRowCount(2*limit+1)
        self.summary = []
        n = len(result['beam'])//(2*limit+1)
        for row, amp in enumerate(result["coeff"]):
            m = row-limit
            sl = slice(row, None, 2*limit+1)
            inside = result['inside'][sl]
            count = int(inside.sum())
            pin = float(result['before'][sl][inside].sum())
            pout = float(result['after'][sl].sum())
            reason = ("消光" if amp == 0 else "全截止" if not count else "无透射" if not pout
                      else "部分截止" if count < n else "瞳内")
            self.summary.append((m, amp, amp*amp, pin, pout, count, n, reason))
            for col, text in enumerate((signed(m), f"{amp:.6g}", percent(amp*amp), percent(pin),
                                        percent(pout), f"{count}/{n}", reason)):
                cell = item(text)
                if not col:
                    cell.setBackground(G.QColor(ORDER_COLORS[m+2 if abs(m)<=2 else 5]))
                self.table.setItem(row, col, cell)
        self.draw()

    def draw(self, *_):
        m = self.filter.currentData()
        for plot in self.plots:
            plot.set_data(self.result, self.outside.isChecked(), m)
        if self.result is None:
            return
        a, p, cd, limit, beam = self.key
        shift = self.data.op.size/self.data.op.F/p
        self.table.clearSelection()
        if m is not None:
            self.table.selectRow(m+limit)
        chosen = self.summary if m is None else [self.summary[m+limit]]
        self.status.setText(f"占空比 {cd/p:.2%}    ·    级间距 {shift:.5g} 个瞳半径    ·    "
                            f"{self.filter.currentText()}    ·    瞳内入射 {percent(sum(t[3] for t in chosen))}    ·    "
                            f"出瞳 {percent(sum(t[4] for t in chosen))}")

    def rows(self):
        yield ("axis", "pitch_nm", "cd_nm", "source", "m", "amplitude", "incident",
               "in_pupil", "exit", "inside_count", "beam_count", "state")
        a, p, cd, _, b = self.key
        for row in self.summary:
            yield (order_axes.LABELS[a], p, cd, "all" if b is None else b+1, *row)


class CellPupil(Q.QWidget):
    read = C.Signal(str)

    def __init__(self, label):
        super().__init__()
        self.label = label
        self.setMinimumSize(142, 175)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.display(None)

    def display(self, data, peak=0.):
        self.image = None
        self.data = data
        if data is not None:
            ys, xs = np.nonzero(data)
            self.x, self.y = xs, ys
            self.power = data[ys, xs]
            def colors(power):
                t = np.zeros(len(power))
                if peak:
                    t = np.clip(1+(np.log10(power)-math.log10(peak))/6, 0., 1.)
                return np.column_stack((56+199*t, 164+64*t, 219-100*t)).astype('u1')
            if len(xs) <= 64:
                self.colors = colors(self.power)
            else:
                from scipy.ndimage import maximum_filter
                h = len(data)
                rgba = np.zeros((h,h,4), dtype='u1')
                # Expand dots using the strongest actual power, not independent RGB
                # maxima. Keep the original 401x401 samples for hover and export.
                expanded = maximum_filter(data, size=5)[::-1]
                lit = expanded > 0
                rgba[lit,:3] = colors(expanded[lit])
                rgba[lit,3] = 255
                self.image = G.QImage(rgba.data, h,h,4*h,G.QImage.Format_RGBA8888).copy()
        self.update()

    def transform(self):
        return C.QPointF(self.width()/2,self.height()/2), min(self.width(),self.height())/2-18

    def paintEvent(self,event):
        with G.QPainter(self) as p:
            p.setRenderHint(G.QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(G.QColor(DARK))
            p.drawRoundedRect(C.QRectF(self.rect()),8,8)
            c,r = self.transform()
            p.setPen(G.QPen(G.QColor("#7392a8"),1.2))
            p.setBrush(G.QColor("#112f48"))
            p.drawEllipse(c,r,r)
            p.setPen(G.QColor("#3e6071"))
            p.drawLine(c-C.QPointF(r,0),c+C.QPointF(r,0))
            p.drawLine(c-C.QPointF(0,r),c+C.QPointF(0,r))
            p.setPen(G.QColor("#b9dfe4"))
            p.drawText(C.QPointF(8,16),"+Y ↑")
            p.drawText(C.QPointF(self.width()-38,self.height()-6),"+X →")
            if self.data is None or not len(self.x):
                p.drawText(self.rect(),Qt.AlignCenter,"无通光功率" if self.data is not None else "—")
            elif self.image is not None:
                h=r*len(self.data)/(len(self.data)-1)
                p.drawImage(C.QRectF(c.x()-h,c.y()-h,2*h,2*h),self.image)
            else:
                p.setPen(Qt.NoPen)
                for x,y,rgb in zip(self.x,self.y,self.colors):
                    pos = c+C.QPointF(2*x/(len(self.data)-1)-1,1-2*y/(len(self.data)-1))*r
                    p.setBrush(G.QColor(*map(int,rgb)))
                    p.drawEllipse(pos,4.,4.)

    def mouseMoveEvent(self,event):
        if self.data is None or not self.power.size:
            return
        c,r = self.transform()
        a = (event.position()-c)/r
        k = (len(self.data)-1)/2
        d = (k*(a.x()+1)-self.x)**2+(k*(1-a.y())-self.y)**2
        index = int(d.argmin())
        if d[index]*(r/k)**2 > 8**2:
            self.read.emit("")
            return
        self.read.emit(f"{self.label}  ·  格心 ({self.x[index]/k-1:+.4f}, {self.y[index]/k-1:+.4f})"
                       f"  ·  该格功率 {percent(self.power[index])}")

    def leaveEvent(self,event):
        self.read.emit("")


class GridPanel(_Panel):
    filename = "二维衍射级次.csv"

    def __init__(self, data, c, parent=None):
        super().__init__(data, parent)
        pitch = c.get("cd",20.)+c.get("gap",24.)
        self.px, self.py = number(pitch), number(pitch)
        self.exact = Q.QComboBox()
        self.exact.addItems(["分区积分", "只取格心"])
        field(self.row, "统计方式", self.exact,
              "分区积分按两轴分别就近取整。只取格心要求两轴都对齐实际 FFT 采样点。")
        for axis, box in (("X", self.px), ("Y", self.py)):
            symbol = "P" + axis.lower()
            field(self.row, f"{axis} 节距（{symbol}）/ nm", box,
                  f"{axis} 节距（{axis} Pitch）是晶圆侧沿 {axis} 轴的参考周期。相邻级次的中心频率相差 1/{symbol}，调整它不会改变版图。")
            box.valueChanged.connect(lambda value, b=box: setattr(b,"_period",None))
        self.controls(self.px,self.py,self.exact)
        self.root.addWidget(note(f"版图标量 FFT · {data.shadow_note}。按参考节距分格（列 mx，向上 +my），未做清场归一，不含 RCWA 或投影 Jones/TMM。",True))
        controls = Q.QHBoxLayout()
        self.root.addLayout(controls)
        self.plane = Q.QComboBox()
        self.plane.addItems(["出瞳功率","瞳内入射功率"])
        field(controls, "功率图", self.plane,
              "选择瞳内入射功率（Incident Power）或通过物镜后的出瞳功率（Exit Power）。", inline=True)
        self.plane.currentIndexChanged.connect(self.fill)
        self.align_note = note()
        controls.addWidget(self.align_note,1)
        self.align = Q.QPushButton("按整周期对齐")
        self.align.setToolTip("分别取最接近的整数个周期，再用窗口边长除以周期数。只改变分析节距。")
        self.align.clicked.connect(self.fit_period)
        controls.addWidget(self.align)
        cards = Q.QHBoxLayout()
        self.root.addLayout(cards,1)
        left,right = card(cards,7),card(cards,5)
        head = Q.QHBoxLayout()
        left.addLayout(head)
        head.addWidget(Q.QLabel("二维级次功率",objectName="heading"))
        head.addStretch()
        self.reset = Q.QPushButton("定位 (0,0)")
        self.reset.clicked.connect(lambda: self.select(0,0))
        head.addWidget(self.reset)
        self.matrix = table()
        self.matrix.verticalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.matrix.verticalHeader().setMinimumSectionSize(34)
        self.matrix.currentCellChanged.connect(self.cell_changed)
        left.addWidget(self.matrix,1)
        self.key_note = note("色深按对数显示。单元格为原始功率占比，点击查看该格的全部通光落点。")
        left.addWidget(self.key_note)
        self.card_title = Q.QLabel("选中格的通光分布",objectName="heading")
        right.addWidget(self.card_title)
        self.selected = note()
        right.addWidget(self.selected)
        views = Q.QHBoxLayout()
        right.addLayout(views,1)
        self.plots = []
        for label, title in zip(("入瞳", "出瞳"), PUPIL_TITLES):
            box = Q.QVBoxLayout()
            views.addLayout(box)
            box.addWidget(Q.QLabel(title))
            view = CellPupil(label)
            self.plots.append(view)
            view.read.connect(self.probe)
            box.addWidget(view,1)
        self.readout = note()
        right.addWidget(self.readout)
        self.probe("")
        self.compare = note()
        right.addWidget(self.compare)
        self.root.addWidget(self.status)
        self.root.addWidget(note("只取格心时，「—」表示理论频率没有对应的 FFT 采样点。0% 表示匹配后无通光功率。"
                                 "其余包含范围外与未匹配的瞳内功率。直流已包含在中心格中。"))
        self.mx = self.my = 0
        self.projected = None

    def fit_period(self):
        length = self.data.op.size
        for box in (self.px,self.py):
            count = max(1,round(length/box.value()))
            # Keep the exact quotient separately for recurring decimal periods.
            with C.QSignalBlocker(box):
                box.setValue(length/count)
                box._period = length/count if length/count >= box.minimum() else None
        self.change()

    def period(self, box):
        return getattr(box, "_period", None) or box.value()

    def probe(self,text):
        self.readout.setText(text or "同色标  ·  青色弱，黄色强。悬停读 401 × 401 格上的功率。")

    def clear_plots(self):
        self.projected = None
        self.probe("")
        for plot in self.plots:
            plot.display(None)

    def change(self, *_):
        if not self.active:
            return
        px, py = self.period(self.px), self.period(self.py)
        limit = self.limit.value()
        key = px, py, limit, self.current_beam(), bool(self.exact.currentIndex())
        if self.result is not None and key == self.key:
            if self.projected is None:
                self.inspect()
            return
        self.result = None
        self.clear_plots()
        self.export.setEnabled(False)
        self.selected.setText("")
        self.compare.setText("")
        self.card_title.setText("选中格的通光分布")
        self.matrix.setRowCount(0)
        self.status.setText("正在统计实际掩模频率与各个照明方向…")
        self.mx = min(limit,max(-limit,self.mx))
        self.my = min(limit,max(-limit,self.my))
        self.key = key
        nx,ny = self.data.op.size/px,self.data.op.size/py
        self.align_note.setText(f"窗口覆盖 X {nx:.7g}、Y {ny:.7g} 个周期。")
        data = self.data
        *args, exact = self.key
        self.schedule(lambda stop: grid_orders.solve(data,*args,cancel=stop,exact=exact), self.display)

    def display(self,result):
        self.result = result
        self.export.setEnabled(True)
        self.fill()
        self.inspect()

    def fill(self,*_):
        if self.result is None:
            return
        result = self.result
        px,py,limit,beam,exact = self.key
        side = 2*limit+1
        key = "after" if not self.plane.currentIndex() else "before"
        values = result[key]
        peak = float(values.max())
        with C.QSignalBlocker(self.matrix):
            self.matrix.setRowCount(side)
            self.matrix.setColumnCount(side)
            self.matrix.setHorizontalHeaderLabels([signed(i) for i in range(-limit,limit+1)])
            self.matrix.setVerticalHeaderLabels([signed(i) for i in range(limit,-limit-1,-1)])
            for r,c in np.ndindex(values.shape):
                value = values[r,c]
                valid = result["aligned"][r,c] or not exact
                info = (f"({signed(c-limit)}, {signed(r-limit)})   入 {result['before'][r,c]:.8g}   "
                        f"出 {result['after'][r,c]:.8g}    {result['pairs'][r,c]:,} 对贡献")
                cell = item(percent(value) if valid else "—",info if valid else "理论中心未对齐 FFT 网格或超出频率范围")
                if value:
                    strength = np.clip(1+(math.log10(value)-math.log10(peak))/6,0.,1.)
                    cell.setBackground(G.QColor.fromHsvF(.49,.18+.64*strength,.98-.62*strength))
                    cell.setForeground(G.QColor("white" if strength>.61 else "#122f43"))
                elif not valid:
                    cell.setBackground(G.QColor("#e6ebef"))
                self.matrix.setItem(side-1-r,c,cell)
            # Keep full percentages readable when the matrix needs horizontal scrolling.
            width = max(self.matrix.sizeHintForColumn(c) for c in range(side))
            self.matrix.horizontalHeader().setMinimumSectionSize(max(70, width))
            self.select(self.mx,self.my)
        total = values.sum()+result["rest_"+key]
        self.status.setText(f"{self.plane.currentText()}   ·   显示范围合计 {percent(values.sum())}    "
                            f"其余 {percent(result['rest_'+key])}    全部 {percent(total)}    "
                            f"直流 {percent(result['dc_'+key])}    中心格 {percent(values[limit,limit])}")
        if exact and not result["aligned"].all():
            self.key_note.setText("有格心未落在 FFT 采样点上。可改用分区积分，或调整参考节距使窗口包含整数个周期。")
        else:
            self.key_note.setText("色深按功率对数显示，最深为当前矩阵峰值。点击任一格查看对应的入瞳和出瞳。")

    def select(self,mx,my):
        if self.result is None:
            return
        _,_,limit,*_ = self.key
        self.matrix.setCurrentCell(limit-my,limit+mx)
        self.matrix.scrollToItem(self.matrix.currentItem(), Q.QAbstractItemView.PositionAtCenter)

    def cell_changed(self,row,col,*_):
        if self.result is None or min(row,col)<0:
            return
        limit = self.key[2]
        self.mx,self.my = col-limit,limit-row
        self.inspect()

    def inspect(self):
        self.delay.stop()
        self.pending = None
        if self.job:
            self.job.cancelled.set()
        self.clear_plots()
        d = self.result
        px,py,limit,beam,exact = self.key
        mx,my = self.mx,self.my
        index = my+limit,mx+limit
        aligned = d["aligned"][index]
        self.card_title.setText(f"({signed(mx)}, {signed(my)})    ·    "+("精确格心" if exact else "分区积分"))
        self.selected.setText(f"中心频率 ({mx/px:.5g}, {my/py:.5g}) (1/nm)    ·    "
                              +("FFT 已对齐" if aligned else "FFT 未对齐或超出范围")
                              +f"\n入 {percent(d['before'][index])}    出 {percent(d['after'][index])}    "
                               f"贡献 {d['pairs'][index]:,} 对")
        msg = (f"同一中心按 X 分带是 {signed(mx)}，按 Y 分带是 {signed(my)}。"
               if mx or my else ("中心格只统计直流点。" if exact else "中心分区含直流，还可能包含附近的非零频率。"))
        if not mx and my:
            msg += "它在 X 零级带内，沿 Y 仍有变化。"
        if not my and mx:
            msg += "它在 Y 零级带内，沿 X 仍有变化。"
        self.compare.setText(msg)
        if exact and not aligned:
            self.selected.setText(f"中心频率 ({mx/px:.5g}, {my/py:.5g}) (1/nm)\n"
                                  "入 —    出 —    FFT 未对齐或超出范围")
            self.readout.setText("未匹配。目标格心不在可用频点上。")
            return
        if d["pairs"][index] == 0:
            self.readout.setText("本格没有通过圆瞳的非零功率。")
            return
        data = self.data
        self.readout.setText("正在投射选中格…")
        self.schedule(lambda stop: grid_orders.project_cell(data,px,py,mx,my,beam,
                                                           cancel=stop,exact=exact), self.show_cell)

    def show_cell(self,maps):
        self.projected = maps
        peak = max(maps["before"].max(),maps["after"].max())
        for view,key in zip(self.plots,("before","after")):
            view.display(maps[key],peak)
        self.probe("")

    def rows(self):
        px,py,k,beam,exact = self.key
        yield ("px_nm","py_nm","source","statistic","mx","my","fft_aligned","pairs",
               "in_pupil","exit","dc_in_pupil","dc_exit","rest_in_pupil","rest_exit")
        d=self.result
        for r,c in np.ndindex(d["before"].shape):
            yield (px,py,"all" if beam is None else beam+1,"center" if exact else "cell",
                   c-k,r-k,int(d["aligned"][r,c]),d["pairs"][r,c],
                   d["before"][r,c],d["after"][r,c],d["dc_before"],d["dc_after"],
                   d["rest_before"],d["rest_after"])
