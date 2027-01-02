"""曝光报告的只读逐源 RCWA 判定窗口。源号与衍射级次窗口一致，从 1 开始。"""
from bisect import bisect_left

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from litho.core.precision import RCWA_METHODS

Qt = C.Qt
_TEAL, _ORANGE, _BLUE = "#00776c", "#aa490e", "#526d83"
_STATUS = {"confirmed": "已确认", "unconfirmed": "未确认", "fixed": "固定阶", "analytic": "解析解"}
_COLORS = dict(confirmed=_TEAL, unconfirmed=_ORANGE, fixed=_BLUE, analytic=_BLUE)
_STYLE = """
QDialog, QScrollArea, QWidget#board {background:#edf3f7; border:0}
QWidget {font-size:13px; color:#19394e}
QFrame#card {background:white; border:1px solid #d8e4eb; border-radius:8px}
QLabel#title {font-size:16px; font-weight:600; color:#123750}
QLabel#tag {color:#00675f; background:#ddf3ef; border-radius:4px; padding:5px 8px; font-weight:600}
QLabel#muted {color:#506b7e; font-size:12px}
QLabel#note {background:#f0f6fa; color:#33566d; padding:8px; border-radius:5px}
QPushButton {background:white; color:#1c5066; padding:5px 7px; border:1px solid #c1d2dd; border-radius:5px}
QPushButton:hover {background:#e2f5f3; border-color:#298980}
QPushButton:disabled {background:#f4f7fa; color:#748798; border-color:#d9e3eb}
QPushButton:checked, QPushButton#close {color:white; background:#00776c; border-color:#00776c}
QPushButton#close {padding:6px 20px}
QPushButton#close:hover, QPushButton:checked:hover {background:#00605b}
QTableView {border:1px solid #dbe6ed; border-radius:4px; background:white;
    alternate-background-color:#f5f9fc; selection-background-color:#d1eee9; selection-color:#103f47}
QTableView::item {border:0; padding:0}
QHeaderView::section {color:#3a5b71; background:#e8f1f6; border:0; padding:5px 0; font-weight:600}
"""


def _percent(value):
    if value is None:
        return "—"
    if .99995 < value < 1:
        return ">99.99%"
    if 0 < value < .0001:
        return f"{value * 100:.3g}%"
    return f"{value:.2%}"


def _order(r):
    if r["status"] == "analytic":
        return "—"
    lo, hi = r["min_order"], r["order"]
    return str(hi) if lo == hi else f"{lo}–{hi}"


def _label(text="", name=""):
    label = W.QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setText(text)
    return label


def _button(text, slot):
    b = W.QPushButton(text)
    b.setAutoDefault(False)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(slot)
    return b


def _card():
    frame = W.QFrame()
    frame.setObjectName("card")
    layout = W.QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)
    return frame, layout


def _table(view, title):
    view.setAccessibleName(title)
    view.verticalHeader().hide()
    view.verticalHeader().setDefaultSectionSize(29)
    view.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    view.setAlternatingRowColors(True)
    view.setShowGrid(False)
    view.setWordWrap(False)
    view.setSelectionMode(W.QAbstractItemView.SingleSelection)
    view.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    view.setEditTriggers(W.QAbstractItemView.NoEditTriggers)


class _SourceTable(W.QTableView):
    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 横排与竖排互换时，视口尺寸晚于窗口尺寸改变。
        if self.currentIndex().isValid():
            self.scrollTo(self.currentIndex())


class _Sources(C.QAbstractTableModel):
    """只保留两个索引列表。显示单元格时才格式化，历史只读取当前源。"""
    headers = ("光源", "判定", "权重", "实际阶", "有效误差")

    def __init__(self, reports, parent):
        super().__init__(parent)
        self.reports = reports
        self.all_ids = sorted(reports)
        self.pending = [i for i in self.all_ids if reports[i]["status"] == "unconfirmed"]
        self.ids = self.all_ids

    def filter(self, pending):
        self.beginResetModel()
        self.ids = self.pending if pending else self.all_ids
        self.endResetModel()

    def rowCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.ids)

    def columnCount(self, parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.headers[section]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        i, col = self.ids[index.row()], index.column()
        r = self.reports[i]
        if role == Qt.DisplayRole:
            if col == 0:
                return f"#{i+1}"
            if col == 1:
                return _STATUS[r["status"]]
            if col == 2:
                return _percent(r["weight"])
            if col == 3:
                return _order(r)
            return "—" if r["status"] in ("analytic", "fixed") else _percent(r["effective_error"])
        if role == Qt.TextAlignmentRole:
            return Qt.AlignCenter
        if role == Qt.ForegroundRole and col == 1:
            return G.QColor(_COLORS[r["status"]])
        if role == Qt.ToolTipRole:
            return (f"光源 #{i+1}    ({r['sx']:+.6g}, {r['sy']:+.6g})    权重 {r['weight']:.6%}\n"
                    + r["cause"])


class _Curve(W.QWidget):
    """横轴保留实际求解阶间距。空心点显示原始变化量，但不计入连续达标。"""
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(142)
        self.setAccessibleName("通光复谱相对误差与容差")
        self.history = ()

    def set_data(self, history, tolerance, peak):
        self.history, self.tolerance, self.peak = history, tolerance, peak
        self.update()

    def paintEvent(self, event):
        with G.QPainter(self) as p:
            p.setRenderHint(G.QPainter.Antialiasing)
            font = p.font()
            font.setPixelSize(12)
            p.setFont(font)
            p.setPen(G.QColor(_BLUE))
            if not any(row["error"] is not None for row in self.history):
                p.drawText(self.rect(), Qt.AlignCenter, "尚无可比较的两阶结果")
                return
            limit = self.tolerance
            top = max(limit, max(row["error"] or 0 for row in self.history)) * 1.1
            lo, hi = self.history[0]["order"], self.history[-1]["order"]
            left, right, bottom = 67, self.width()-26, self.height()-25

            def x(h):
                return left + (right-left)*(h-lo)/max(1, hi-lo)

            def y(e):
                return bottom - (bottom-12)*e/top

            p.fillRect(C.QRectF(left, y(limit), right-left, bottom-y(limit)), G.QColor("#e2f5f0"))
            for value in (0, top/2, top):
                v = round(y(value))
                p.setPen(G.QColor("#d6e4ec"))
                p.drawLine(left, v, right, v)
                p.setPen(G.QColor(_BLUE))
                p.drawText(C.QRect(0, v-10, left-7, 20), Qt.AlignRight | Qt.AlignVCenter,
                           f"{value*100:.3g}%")
            p.setPen(G.QPen(G.QColor(_TEAL), 1.5, Qt.DashLine))
            p.drawLine(C.QPointF(left, y(limit)), C.QPointF(right, y(limit)))
            previous = None
            for row in self.history:
                h, error = row["order"], row["error"]
                u = round(x(h))
                p.setPen(G.QColor(_BLUE))
                if h in (lo, hi) or x(h+1)-x(h) >= 19 or ((h-lo) % 2 == 0 and h < hi-1):
                    p.drawText(C.QRect(u-14, bottom+4, 28, 20), Qt.AlignCenter, str(h))
                if error is None:
                    continue
                point = C.QPointF(x(h), y(error))
                if previous is not None:
                    p.setPen(G.QPen(G.QColor("#648aa5"), 1.8))
                    p.drawLine(previous, point)
                previous = point
            for row in self.history:
                error = row["error"]
                if error is not None:
                    eligible = row["effective"] and row["order"] > self.peak
                    color = (_TEAL if error <= limit else _ORANGE) if eligible else _BLUE
                    p.setPen(G.QPen(G.QColor(color), 2))
                    p.setBrush(G.QColor(color if eligible else "white"))
                    p.drawEllipse(C.QPointF(x(row["order"]), y(error)), 3.5, 3.5)
            p.setPen(G.QColor(_BLUE))
            p.drawText(right+10, bottom+19, "阶")


def _step(row, peak, tolerance):
    if row["error"] is None:
        return "首阶基准"
    if not row["effective"]:
        return "无新增谐波"
    if row["order"] <= peak:
        return "未过主峰"
    return "达标" if row["error"] <= tolerance else "超差"


def _parameters(r):
    local = r["method"] != "full"
    scope = "局部" if local else "全域"
    first = [f"坐标 ({r['sx']:+.5g}, {r['sy']:+.5g})"]
    lines = [first]
    if r["status"] != "analytic":
        first.extend([f"{scope}实际阶 {_order(r)}", f"通光所需 {r['required_order']} 阶"])
        if r["adaptive"]:
            first.append(f"上限 {r['limit']} 阶")
            error = "局部最大有效误差" if local else "末次有效误差"
            lines.append([f"{error} {_percent(r['effective_error'])}", f"容差 {_percent(r['tolerance'])}",
                          f"主峰 {r['peak_order']} 阶", f"保护阶 {r['guard_order']} 阶"])
    if local and "strict_tiles" in r:
        tiles = [f"严格块 {r['strict_tiles']} / {r['total_tiles']}", f"重复块复用 {r['reused']} 次"]
        if r["status"] != "analytic" and r["adaptive"] and r["checked"]:
            tiles.append(f"检查 {r['checked']} 次，其中 {r['failed']} 次未确认")
        lines.append(tiles)
    return "\n".join("   ·   ".join(parts) for parts in lines)


def _rule(r):
    if r["status"] == "analytic":
        return "该源采用解析解，无需解结构模态，不作增阶判定。该源计入未检查权重。"
    if r["adaptive"]:
        rule = ("比较相邻求解阶的通光 Jones 复谱。主峰后连续两次有效增阶的相对误差 ≤ 容差，"
                "且覆盖最远显著峰（保护阶），才确认收敛。")
    else:
        rule = ("固定阶按指定阶数求解，未做增阶检查。覆盖通光级次仍可能存在截断误差。"
                "可启用自适应求解，或在「收敛检查」中比较两阶成像。")
    if r["method"] == "full":
        return "全域以整幅掩模为周期。" + rule
    if r["method"] == "hybrid":
        scope = "混合近似只对选中块做严格求解，其余区域使用解析背景。"
    else:
        scope = "重叠分区近似按局部周期求解，再将各块加权合成。"
    if r["adaptive"]:
        scope += "主峰阶、保护阶分别取局部最大值。复用块不重复检查，所有严格块达标才确认该源。"
    return rule + "\n" + scope + "\n分区只汇总局部求解，没有统一的逐阶曲线。局部判定不验证全域拼接精度。"


class RcwaDialog(W.QDialog):
    def __init__(self, parent, reports, summary):
        super().__init__(parent)
        self.setWindowTitle("RCWA 判定")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setModal(True)
        self.setStyleSheet(_STYLE)
        summary = summary or {}
        self.model = _Sources(reports, self)
        self.largest = summary.get("largest_unconfirmed_index")
        if self.largest is None and self.model.pending:
            self.largest = max(self.model.pending, key=lambda i: reports[i]["weight"])
        self.worst = summary.get("worst_index")
        if self.worst in reports and reports[self.worst]["status"] in ("analytic", "fixed"):
            self.worst = None
        root = W.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        self.area = W.QScrollArea()
        self.area.setWidgetResizable(True)
        root.addWidget(self.area, 1)
        board = W.QWidget()
        board.setObjectName("board")
        layout = W.QVBoxLayout(board)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.area.setWidget(board)
        overview, head = _card()
        layout.addWidget(overview)
        line = W.QHBoxLayout()
        head.addLayout(line)
        method = RCWA_METHODS.get(summary.get("method"), "RCWA")
        tag = _label(method, "tag")
        tag.setWordWrap(False)
        line.addWidget(tag)
        fallback = "逐源报告不完整，暂无总体判定" if reports else "暂无逐光源判定记录"
        line.addWidget(_label(summary.get("headline") or fallback, "title"), 1)
        if reports and summary:
            weights = W.QHBoxLayout()
            head.addLayout(weights)
            for name, key, color in (("已确认", "confirmed", _TEAL),
                                     ("未确认", "unconfirmed", _ORANGE),
                                     ("未检查", "unchecked", _BLUE)):
                weight = _label(f"{name}权重   {_percent(summary[key + '_weight'])}")
                weight.setStyleSheet(f"color:{color}; font-weight:600")
                weights.addWidget(weight, 1)
            head.addWidget(_label(summary["advice"]))
        self.panels = W.QBoxLayout(W.QBoxLayout.LeftToRight)
        self.panels.setSpacing(10)
        layout.addLayout(self.panels, 1)
        sources, left = _card()
        self.source_card = sources
        self.panels.addWidget(sources, 5)
        controls = W.QHBoxLayout()
        left.addLayout(controls)
        self.count = _label("", "title")
        controls.addWidget(self.count, 1)
        self.only = _button(f"只看未确认  {len(self.model.pending)}", self._filter)
        self.only.setCheckable(True)
        self.only.setEnabled(bool(self.model.pending))
        controls.addWidget(self.only)
        jumps = W.QHBoxLayout()
        left.addLayout(jumps)
        self.heaviest = _button("未确认权重最大", lambda: self._select(self.largest))
        self.maximum = _button("有效误差最大", lambda: self._select(self.worst))
        for btn, i in ((self.heaviest, self.largest), (self.maximum, self.worst)):
            btn.setVisible(i in reports)
            if i in reports:
                btn.setText(f"{btn.text()}  #{i+1}")
            jumps.addWidget(btn)
        self.sources = _SourceTable()
        self.sources.setModel(self.model)
        _table(self.sources, "逐光源判定")
        self.sources.setMinimumHeight(179)
        left.addWidget(self.sources, 1)
        self.legend = _label("", "muted")
        left.addWidget(self.legend)
        self.detail, right = _card()
        self.panels.addWidget(self.detail, 6)
        self.title = _label("", "title")
        self.cause = _label("")
        self.params = _label()
        self.rule = _label("", "note")
        self.chart_title = _label("", "muted")
        self.curve = _Curve()
        self.history = W.QTableWidget(0, 4)
        self.history.setHorizontalHeaderLabels(["求解阶", "相对误差", "有效增阶", "连续判据"])
        _table(self.history, "逐阶历史")
        self.history.setMinimumHeight(138)
        self.backend = _label("", "muted")
        for widget in (self.title, self.cause, self.params, self.rule, self.chart_title,
                       self.curve, self.history, self.backend):
            right.addWidget(widget, int(widget is self.history))
        self.spacer = W.QWidget()
        right.addWidget(self.spacer, 1)
        footer = W.QHBoxLayout()
        root.addLayout(footer)
        footer.addWidget(_label("可在「收敛检查」中比较两阶成像，核对增阶对成像结果的影响。", "muted"), 1)
        self.jump = _button("查看详情 ↓", self._jump)
        footer.addWidget(self.jump)
        self.area.verticalScrollBar().valueChanged.connect(self._jump_text)
        self.area.verticalScrollBar().rangeChanged.connect(self._jump_text)
        self.dismiss = _button("关闭", self.reject)
        self.dismiss.setObjectName("close")
        footer.addWidget(self.dismiss)
        self.sources.selectionModel().currentRowChanged.connect(self._detail)
        self.sources.activated.connect(self._reveal)
        if reports:
            self._select(self.largest if self.largest is not None else self.worst)
        else:
            sources.hide()
            self.detail.hide()
        screen = self.screen().availableGeometry()
        self.resize(min(1120, screen.width()-20), min(780, screen.height()-68))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.width() < 935
        self.panels.setDirection(W.QBoxLayout.TopToBottom if narrow else W.QBoxLayout.LeftToRight)
        self.source_card.setMaximumHeight(335 if narrow else self.maximumHeight())
        self._jump_text()
        self.history.scrollToBottom()

    def _reveal(self):
        if self.jump.isVisible():
            self.area.verticalScrollBar().setValue(self.detail.y())

    def _jump_text(self):
        bar = self.area.verticalScrollBar()
        stacked = self.panels.direction() == W.QBoxLayout.TopToBottom
        self.jump.setVisible(stacked and bar.maximum() > 0 and bool(self.model.ids))
        lower = bar.value() > min(bar.maximum(), self.detail.y()) // 2
        self.jump.setText("↑ 返回光源" if lower else "查看详情 ↓")

    def _jump(self):
        bar = self.area.verticalScrollBar()
        target = min(bar.maximum(), self.detail.y())
        bar.setValue(0 if bar.value() > target // 2 else target)

    def _filter(self, pending):
        self.model.filter(pending)
        self._select(self.largest if pending else self.current_id)

    def _select(self, i):
        if i not in self.model.reports:
            i = self.model.ids[0]
        row = bisect_left(self.model.ids, i)
        if row == len(self.model.ids) or self.model.ids[row] != i:
            # 最大误差可能出现在已确认源，跳转时恢复全表。
            self.only.setChecked(False)
            self.model.filter(False)
            row = bisect_left(self.model.ids, i)
        count = len(self.model.all_ids)
        self.count.setText(f"光源   {len(self.model.ids)} / {count}" if self.only.isChecked() else f"光源   {count}")
        index = self.model.index(row, 0)
        self.sources.setCurrentIndex(index)
        self.sources.scrollTo(index, W.QAbstractItemView.PositionAtCenter)

    def _detail(self, index, previous):
        if not index.isValid():
            return
        self.current_id = i = self.model.ids[index.row()]
        r = self.model.reports[i]
        status = r["status"]
        self.title.setText(f"光源 #{i+1}   ·   {_STATUS[status]}   ·   权重 {_percent(r['weight'])}")
        self.title.setStyleSheet(f"color:{_COLORS[status]}")
        self.cause.setText(r["cause"])
        if status in ("analytic", "fixed"):
            self.legend.setText("“—”表示该项没有适用的判定数据。固定阶和解析解均计入未检查权重。")
        else:
            self.legend.setText("有效误差取主峰后最后一次有效增阶的相对变化。分区取各严格块的最大值。“—”表示无数据。")
        self.params.setText(_parameters(r))
        self.rule.setText(_rule(r))
        self.backend.setText(f"计算后端    {r['backend']}")
        show_steps = status in ("confirmed", "unconfirmed") and r["method"] == "full" and r["adaptive"]
        history = r.get("history") if show_steps else None
        for widget in (self.history, self.curve, self.chart_title):
            widget.setVisible(bool(history))
        self.spacer.setVisible(not history)
        self.history.setRowCount(0)
        if not history:
            self.curve.history = ()
            return
        self.chart_title.setText("相对误差随求解阶变化    ·    虚线为容差    ·    空心点不计入判定")
        self.chart_title.setToolTip("误差为通光级次四个复偏振分量的相对变化。分子取本阶与上一求解阶之差的二范数，"
                                    "分母取本阶二范数与振幅下限的较大值。")
        self.curve.set_data(history, r["tolerance"], r["peak_order"])
        self.history.setRowCount(len(history))
        streak = 0
        for j, row in enumerate(history):
            error = row["error"]
            step = _step(row, r["peak_order"], r["tolerance"])
            if step == "达标":
                streak += 1
                step = f"达标 × {streak}"
            elif step == "超差":
                streak = 0
            for col, value in enumerate((str(row["order"]), _percent(error),
                                         "是" if row["effective"] else "否", step)):
                item = W.QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 1 and error is not None:
                    item.setToolTip(f"相对误差 {error:.10%}，容差 {r['tolerance']:.10%}")
                if col == 3:
                    color = _TEAL if step.startswith("达标") else _ORANGE if step == "超差" else _BLUE
                    item.setForeground(G.QColor(color))
                self.history.setItem(j, col, item)
        self.history.scrollToBottom()


def show(parent, reports, summary):
    dialog = RcwaDialog(parent, reports, summary)
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()
