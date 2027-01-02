"""狭缝积分诊断。只读结果快照，衍射计算由主窗口调度。"""
import json
import math
from html import escape

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from litho.imaging import slit_budget

Qt = C.Qt
_COLORS = ("#176bbb", "#007b71", "#a45214")
_AXES = ("X", "Y", "Z")
_STYLE = """
QDialog, QWidget#body {background:#edf3f7}
QWidget {color:#18394e; font-size:13px}
QLabel#hint {color:#49657a}
QLabel#warning {color:#904409; font-weight:600}
QFrame#card, QWidget#page {background:white; border-radius:7px}
QLabel#value {font-size:20px; font-weight:600; color:#103954}
QTabWidget::pane, QScrollArea {border:0}
QTabBar::tab {padding:8px 13px; margin-right:3px; background:#dae6ef;
              border-top-left-radius:5px; border-top-right-radius:5px}
QTabBar::tab:selected {background:#17435c; color:white}
QTableWidget, QTextBrowser {background:white; alternate-background-color:#f4f9fc;
    border:0; selection-background-color:#d4efed; selection-color:#153f56}
QHeaderView::section {background:#e8f1f6; color:#365269; border:0; padding:5px}
QComboBox, QSpinBox, QDoubleSpinBox, QPushButton {background:white; padding:5px 8px;
    border:1px solid #bfceda; border-radius:5px; min-height:18px}
QPushButton:hover, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {border-color:#00887f}
QPushButton#primary {background:#007b73; color:white; font-weight:600; padding:7px 14px}
QPushButton#primary:hover {background:#00635c}
QPushButton:disabled {color:#849aa9}
"""


def _num(x, signed=False):
    if not math.isfinite(x):
        return "—"
    if abs(x)<1.e-11:
        return "0"
    return format(x, "+.5g" if signed else ".5g")


def _json_value(value):
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _label(text="", name="hint", wrap=False):
    label = W.QLabel(text)
    label.setObjectName(name)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(wrap)
    return label


def _button(text, slot):
    button = W.QPushButton(text)
    button.setAutoDefault(False)
    button.clicked.connect(slot)
    return button


def _table(headers):
    table = W.QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    table.setSelectionMode(W.QAbstractItemView.SingleSelection)
    table.setHorizontalScrollMode(W.QAbstractItemView.ScrollPerPixel)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(29)
    table.horizontalHeader().setMinimumSectionSize(72)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _row(table, i, values, left=()):
    for col, text in enumerate(values):
        item = W.QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignLeft if col in left else Qt.AlignHCenter))
        item.setToolTip(text)
        table.setItem(i, col, item)


class _Profile(W.QWidget):
    """共用狭缝坐标，各轴独立量程。缺测点断线，单点也画标记。"""
    picked = C.Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(550, 252)
        self.setMouseTracking(True)
        self.setAccessibleName("狭缝光强权重与 XYZ 分布、光强加权均值、总体标准差及合成虚化")
        self.x = np.empty(0)

    def set_report(self, report):
        self.report = report
        self.x = np.empty(0)
        self.update()

    def paintEvent(self, event):
        r = self.report
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)

        def label(x, y, w, text, color="#476479", align=Qt.AlignCenter):
            p.setPen(G.QColor(color))
            p.drawText(C.QRectF(x, y - 11, w, 22), align | Qt.AlignVCenter, text)

        col = min(114, max(85, self.width() // 9))
        left, right = 120, self.width() - 3*col - 28
        y = np.asarray(r["y_mm"])
        mask = np.isfinite(y)
        self.x = np.full(len(y), np.nan)
        if mask.any():
            lo, hi = y[mask].min(), y[mask].max()
            self.x[mask] = ((left+right)/2 if lo == hi else
                            left + (right-left)*(y[mask]-lo)/(hi-lo))
            if lo == hi:
                label((left+right)/2-45, self.height()-12, 90, _num(lo))
            else:
                for f in (0., .5, 1.):
                    label(left+f*(right-left)-45, self.height()-12, 90, _num(lo+f*(hi-lo)))
        label(0, 12, right, "狭缝位置 Y（mm）   ·   各行独立刻度")
        for j, title in enumerate(("加权均值", "狭缝 σ", "合成 1σ")):
            label(right+28+j*col, 12, col, title)
        height = (self.height()-50)/4
        for i, (name, color, values) in enumerate(zip(
                ("权重", *_AXES), ("#55849e", *_COLORS), (r["weights"], *r["xyz_nm"].T))):
            top = 26+i*height
            mid = top+height/2
            p.fillRect(C.QRectF(0, top, self.width(), height-1), G.QColor("#f4f8fb" if i%2 == 0 else "#fbfcfd"))
            label(0, mid, 42, name, color)
            if i == 0:
                label(right+28, mid, 3*col, f"{len(y)} 个积分点   ·   单位 nm")
            else:
                for j, key in enumerate(("mean_nm", "sigma_nm", "combined_nm")):
                    label(right+28+j*col, mid, col, _num(r[key][i-1], j == 0), color)
            valid = mask & np.isfinite(values)
            if not valid.any():
                label(left, mid, right-left, "—")
                continue
            low = 0. if i == 0 else values[valid].min()
            high = values[valid].max()
            if i and high-low<1.e-10:
                low=high
            bottom = top+height-9

            def ordinate(v):
                return mid if low == high else bottom - (v-low)/(high-low)*(height-18)

            for v in {high, low}:
                label(32, ordinate(v), 70, _num(v) if i else f"{v:.2%}", align=Qt.AlignRight)
            if i and np.isfinite(r["mean_nm"][i-1]):
                mean = ordinate(r["mean_nm"][i-1])
                p.setPen(G.QPen(G.QColor("#849fb1"), 1, Qt.DashLine))
                p.drawLine(C.QPointF(left, mean), C.QPointF(right, mean))
            path = G.QPainterPath()
            connected = False
            bar = max(1., min(24., (right-left)*.62/len(y)))
            p.setPen(G.QPen(G.QColor(color), 1.8))
            for k, x in enumerate(self.x):
                if not valid[k]:
                    connected = False
                    continue
                h = ordinate(values[k])
                if not i:
                    p.fillRect(C.QRectF(x-bar/2, h, bar, bottom-h), G.QColor(color))
                    continue
                point = C.QPointF(x, h)
                if connected:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                if len(y) <= 60 or not connected:
                    p.drawEllipse(point, 2.2, 2.2)
                connected = True
            p.drawPath(path)
        p.end()

    def _nearest(self, event):
        if not np.isfinite(self.x).any():
            return None
        x = event.position().x()
        if np.nanmin(self.x)-15 <= x <= np.nanmax(self.x)+15:
            return int(np.nanargmin(abs(self.x-x)))
        return None

    def mouseMoveEvent(self, event):
        k = self._nearest(event)
        self.setCursor(Qt.ArrowCursor if k is None else Qt.PointingHandCursor)
        if k is None:
            W.QToolTip.hideText()
            return
        r = self.report
        xyz = "    ".join(f"{a}  {_num(v, True)}" for a, v in zip(_AXES, r["xyz_nm"][k]))
        W.QToolTip.showText(event.globalPosition().toPoint(),
                            f"第 {k+1} 点   ·   {_num(r['y_mm'][k])} mm   ·   权重 {_num(r['weights'][k])}"
                            f"\n{xyz} nm\n{r['status'][k]}", self)

    def mousePressEvent(self, event):
        k = self._nearest(event)
        if event.button() == Qt.LeftButton and k is not None:
            self.picked.emit(k)


class _Contributions(W.QWidget):
    requested = C.Signal(int)

    def __init__(self, modes=False):
        super().__init__()
        self.setObjectName("page")
        layout = W.QVBoxLayout(self)
        self.tip = _label(wrap=True)
        layout.addWidget(self.tip)
        headers = ["注入像差" if modes else "分项"]
        for metric in ("均值", "单项 σ", "方差贡献"):
            headers.extend(f"{axis} {metric}\n{'nm²' if metric == '方差贡献' else 'nm'}"
                           for axis in _AXES)
        headers.append("场内贡献\nX+Y / nm²")
        self.table = _table(headers)
        self.table.horizontalHeader().setMinimumSectionSize(85)
        layout.addWidget(self.table, 1)
        self.open = _button("查看所选项的逐点数据", self._open)
        self.table.cellDoubleClicked.connect(self._open)
        layout.addWidget(self.open, 0, Qt.AlignRight)

    def _open(self):
        if self.table.currentRow() >= 0:
            self.requested.emit(self.table.currentRow())

    def fill(self, rows, tip, geometric):
        self.tip.setText(tip)
        self.open.setEnabled(bool(rows))
        t = self.table
        t.setColumnHidden(10, not geometric)
        t.clearContents()
        t.setRowCount(len(rows))
        for i, part in enumerate(rows):
            values = [part["name"]]
            for key in ("mean_nm", "sigma_nm", "variance_nm2"):
                values.extend(_num(x, key != "sigma_nm") for x in part[key])
            if geometric:
                values.append(_num(sum(part["within_variance_nm2"]), True))
            _row(t, i, values, (0,))
            for j in range(7, len(values)):
                item = t.item(i, j)
                if item.text().startswith(("+", "-")):
                    item.setForeground(G.QColor("#007469" if item.text()[0] == "-" else "#9a490c"))
        t.resizeColumnsToContents()
        if rows:
            t.setCurrentCell(0, 0)
            t.scrollToTop()


def _explanation(r):
    def section(title, text):
        return f'<h3 style="color:#00736c">{title}</h3><p>{text}</p>'

    def notes(key):
        return "<br>".join(escape(line).replace("\n", "<br>") for line in r.get(key, ()))

    html = ""
    if r.get("notes"):
        html += section("本次报告", notes("notes"))
    if r.get("kernel_notes"):
        html += section("独立扩散核", notes("kernel_notes"))
    if r["method"] == "optical":
        html += section("图案衍射 · 等效偏移",
                        "参考像使用相同的实际掩模版图，原光源与其中心反演配对形成对称照明，"
                        "采用薄掩模、无像差、无镀膜的标量模型，参考焦面为 0 nm。"
                        "在读出焦面将各点空中像与参考像做互相关配准，得到图案套刻估计。"
                        "周期图案可能有多个配准峰，缺少方向纹理时该轴可能无法测量。"
                        "镀膜引起的 Y 漂移可在分项的 Y 均值和逐点数据中查看。"
                        "分项按固定顺序逐项打开并取差，交互效应归入后打开的项。")
        html += section("逐点最佳焦面",
                        f"以 0 nm 为中心，在 ±{_num(r['span_nm'])} nm 内采样 {r['steps']} 点，"
                        "按清晰度峰值估计最佳焦面。峰值落在边界时可增大半宽复算。"
                        "XY 读出不受扫焦范围限制。")
    else:
        html += section("满瞳近轴解析",
                        "仅计入波前、追迹、扫描和设定离焦，不含图案衍射或镀膜 Y 漂移。"
                        "Z 项只拆分用户注入的公共波前与增量波前之和，不含追迹。"
                        "不移动质心的像差仍可能增大场内光斑。"
                        "场内 σ 为各单场光斑分轴标准差的光强加权方均根。"
                        "几何总光斑由场间、场内与独立运动抖动的分轴方差相加后开方，不含衍射。")
    html += section("狭缝积分 · 光强加权",
                    "解析和衍射是两套独立估计，不能相加。套刻取 X、Y 加权均值的向量长度。"
                    "Z 沿用光刻机符号，等效离焦 = 读出焦面 − 各点最佳焦面。"
                    "狭缝 σ 是各积分点之间的加权总体标准差。独立各向同性运动抖动的方差"
                    "分别计入 X、Y 合成方差，Z 不变。水平虚化为 X、Y 合成 1σ 的平方和开方，"
                    "垂向虚化为 Z 的标准差。虚化描述位置或焦面的离散程度，不能直接解释为线宽变化。"
                    "“—”表示无法测量或无相应读数。")
    html += section("有符号贡献",
                    "单项 σ 是这项逐点增量本身的标准差。合成方差按各项与合计的协方差分摊，"
                    "负值表示抵消。独立运动抖动已单列，不能重复计入。")
    matrix = "<tr><th></th><th>X</th><th>Y</th><th>Z</th></tr>"
    for axis, row in zip(_AXES, r["cov_nm2"]):
        cells = "".join(f'<td align="right">{_num(x)}</td>' for x in row)
        matrix += f"<tr><th>{axis}</th>{cells}</tr>"
    return html + section("XYZ 协方差矩阵（nm²）", f'<table cellpadding="5">{matrix}</table>')


class SlitBudgetDialog(W.QDialog):
    def __init__(self, parent, record, focus):
        super().__init__(parent)
        self.setWindowTitle("光学虚化 · 狭缝积分与套刻")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        # 允许从单行底栏直接缩到双行，避免单行最小宽度阻止 resizeEvent。
        self.setMinimumWidth(400)
        self.setStyleSheet(_STYLE)
        result = record["result"]
        self.focus = float(focus)
        self.geometry_report = slit_budget.at_focus(result["slit_budget"], self.focus)
        self.optical = result.get("slit_optical")
        same = self.optical is not None and math.isclose(
            self.optical["focus_nm"], self.focus, rel_tol=0, abs_tol=1e-8)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        self.area = W.QScrollArea()
        self.area.setWidgetResizable(True)
        body = W.QWidget()
        body.setObjectName("body")
        self.area.setWidget(body)
        root.addWidget(self.area, 1)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(10)
        top = W.QHBoxLayout()
        self.method = W.QComboBox()
        self.method.setAccessibleName("报告方法")
        self.method.addItem("满瞳近轴解析")
        if self.optical is not None:
            self.method.addItem("图案衍射" if same else "图案衍射（其他焦面）")
            self.method.setCurrentIndex(int(same))
        top.addWidget(self.method)
        self.context = _label(wrap=True)
        top.addWidget(self.context, 1)
        layout.addLayout(top)

        cards = W.QHBoxLayout()
        self.titles, self.values = [], []
        for title in ("套刻偏移", "等效离焦 Z", "场间水平虚化 1σ", "场间垂向虚化 1σ"):
            card = W.QFrame()
            card.setObjectName("card")
            column = W.QVBoxLayout(card)
            column.setContentsMargins(12, 9, 12, 9)
            column.setSpacing(3)
            caption, value = _label(title), _label("", "value")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            column.addWidget(caption)
            column.addWidget(value)
            self.titles.append(caption)
            self.values.append(value)
            cards.addWidget(card, 1)
        layout.addLayout(cards)

        self.tabs = W.QTabWidget()
        layout.addWidget(self.tabs, 1)
        overview = W.QWidget()
        overview.setObjectName("page")
        panel = W.QVBoxLayout(overview)
        self.plot = _Profile()
        self.plot.picked.connect(self._pick)
        panel.addWidget(self.plot, 1)
        self.spot = _label(wrap=True)
        panel.addWidget(self.spot)
        self.coating = _label(wrap=True)
        self.coating.setStyleSheet("color:#007469;font-weight:600")
        panel.addWidget(self.coating)
        self.scatter = _label(wrap=True)
        panel.addWidget(self.scatter)
        panel.addWidget(_label("虚线为光强加权均值，点击图中位置查看逐点数据。合成 1σ 已含 XY 抖动。"
                               "“—”表示无读数。", wrap=True))
        self.tabs.addTab(overview, "狭缝分布")
        self.parts = _Contributions()
        self.parts.requested.connect(lambda i: self._detail(1+i))
        self.tabs.addTab(self.parts, "分项贡献")
        self.modes = _Contributions(True)
        self.modes.requested.connect(lambda i: self._detail(1+len(self.report["parts"])+i))
        self.tabs.addTab(self.modes, "像差 Z 项")

        self.detail = W.QWidget()
        self.detail.setObjectName("page")
        panel = W.QVBoxLayout(self.detail)
        self.source = W.QComboBox()
        self.source.setAccessibleName("逐点数据来源")
        self.source.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.source.currentIndexChanged.connect(self._points)
        panel.addWidget(self.source)
        self.points = _table(["点", "狭缝 Y / mm", "光强权重", "X / nm", "Y / nm", "Z / nm",
                              "最佳焦面 / nm", "状态", "注入系数 / nm"])
        panel.addWidget(self.points, 1)
        self.tabs.addTab(self.detail, "逐点数据")
        self.notes = W.QTextBrowser()
        self.tabs.addTab(self.notes, "说明与扩散核")
        self._controls(root)
        self.method.currentIndexChanged.connect(self._refresh)
        self._refresh()
        area = (parent or self).screen().availableGeometry()
        self.resize(min(1040, area.width()-36), min(720, area.height()-72))

    def _controls(self, root):
        previous = self.optical or {}
        self.scan_hint = _label(wrap=True)
        root.addWidget(self.scan_hint)
        self.footer = W.QBoxLayout(W.QBoxLayout.TopToBottom)
        root.addLayout(self.footer)
        row = W.QHBoxLayout()
        self.footer.addLayout(row)
        self.span = W.QDoubleSpinBox()
        self.span.setDecimals(3)
        self.span.setRange(.001, 100000.)
        self.span.setSingleStep(10)
        self.span.setValue(previous.get("span_nm", 150.))
        self.span.setAccessibleName("以零为中心的扫焦半宽，单位 nm")
        self.span.setSuffix(" nm")
        self.steps = W.QComboBox()
        self.steps.setAccessibleName("扫焦点数")
        for n in range(9, 82, 2):
            self.steps.addItem(str(n), n)
        steps = self.steps.findData(int(previous.get("steps", 13)))
        self.steps.setCurrentIndex(steps if steps >= 0 else self.steps.findData(13))
        row.addWidget(_label("扫焦 ±"))
        row.addWidget(self.span)
        row.addWidget(_label("点数"))
        row.addWidget(self.steps)
        row.addStretch()
        row = W.QHBoxLayout()
        self.footer.addLayout(row)
        row.addStretch()
        self.export = _button("导出 JSON", self._save)
        row.addWidget(self.export)
        self.run = _button("逐点衍射复算", self.accept)
        self.run.setObjectName("primary")
        row.addWidget(self.run)
        row.addWidget(_button("关闭", self.reject))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.footer.setDirection(W.QBoxLayout.TopToBottom if self.width() < 680
                                 else W.QBoxLayout.LeftToRight)

    def _refresh(self):
        optical = self.method.currentIndex() == 1
        r = self.report = self.optical if optical else self.geometry_report
        other = optical and not math.isclose(r["focus_nm"], self.focus, rel_tol=0, abs_tol=1e-8)
        context = f"XY 读出焦面  {_num(r['focus_nm'], True)} nm"
        if optical:
            context += f"    ·    扫焦 ±{_num(r['span_nm'])} nm，共 {r['steps']} 点"
        else:
            context += "    ·    波前、追迹、扫描与设定离焦，未计镀膜 Y 漂移"
        if other:
            context = "历史焦面报告    ·    " + context
        self.context.setText(context)
        self.context.setObjectName("warning" if other else "hint")
        self.context.style().unpolish(self.context)
        self.context.style().polish(self.context)
        self.scan_hint.setText(
            f"衍射复算   ·   XY 取当前滑块焦面 {_num(self.focus, True)} nm，可在扫焦范围外。"
            "扫焦以 0 nm 为中心，仅保留最近一次衍射报告。")
        self.titles[0].setText("图案套刻估计 |XY|" if optical else "几何套刻偏移 |XY|")
        self.titles[2].setText("水平虚化 1σ（含抖动）")
        self.titles[3].setText("缝内垂向虚化 1σ")
        mean, total = r["mean_nm"], r["combined_nm"]
        for i, x in enumerate((math.hypot(*mean[:2]), mean[2], math.hypot(*total[:2]), total[2])):
            self.values[i].setText(_num(x, i == 1) + (" nm" if math.isfinite(x) else ""))
        self.plot.set_report(r)
        self.spot.setVisible(not optical)
        # 保留报告中的分项名称与顺序，避免合并不同镀膜项的标准差。
        coating = [
            f"{part['name']} Y 漂移    均值 {_num(part['mean_nm'][1], True)} nm"
            f"    单项 σ {_num(part['sigma_nm'][1])} nm"
            f"    方差贡献 {_num(part['variance_nm2'][1], True)} nm²"
            for part in r["parts"] if optical and "镀膜" in part["name"]
        ]
        self.coating.setText("\n".join(coating))
        self.coating.setVisible(bool(coating))
        sx,sy,sz=r["sigma_nm"]
        self.scatter.setText(f"仅狭缝点间　水平 σXY = {_num(math.hypot(sx,sy))} nm"
                             f"　·　垂向 σZ = {_num(sz)} nm　·　独立运动抖动每轴 {_num(r['parts'][-1]['sigma_nm'][0])} nm")
        if not optical:
            within, spot = r["within_nm"], r["spot_nm"]
            self.spot.setText(f"场内光斑 σ   X {_num(within[0])}   Y {_num(within[1])} nm"
                              f"       几何总光斑 σ   X {_num(spot[0])}   Y {_num(spot[1])} nm"
                              "（含场间、场内和抖动，不含衍射）")
        tip = ("衍射逐项开启取差，交互归后项。镀膜 Y 漂移看 Y 均值。" if optical else
               "场内贡献单列 X、Y 方差之和，不计入场间虚化。")
        self.parts.fill(r["parts"], tip + "方差贡献按协方差分摊，负值抵消。抖动已计入合成值。", not optical)
        modes = r.get("modes", [])
        if optical and self.tabs.currentWidget() is self.modes:
            self.tabs.setCurrentWidget(self.parts)
        self.tabs.setTabVisible(self.tabs.indexOf(self.modes), not optical)
        if not optical:
            self.modes.fill(modes, "仅拆分注入的公共与增量波前之和，不含追迹。"
                            "质心不动的项仍可影响场内光斑。" if modes else "本次没有可展开的注入像差。", True)
        self.series = [r, *r["parts"], *modes]
        with C.QSignalBlocker(self.source):
            self.source.clear()
            self.source.addItem("合计 · 各点偏移与等效离焦")
            for title, items in (("分项", r["parts"]), ("像差", modes)):
                for part in items:
                    self.source.addItem(f"{title}  ·  {part['name']}")
        self._points()
        self.notes.setHtml(_explanation(r))
        self.notes.verticalScrollBar().setValue(0)

    def _detail(self, index):
        self.source.setCurrentIndex(index)
        self.tabs.setCurrentWidget(self.detail)

    def _pick(self, k):
        self._detail(0)
        self.points.setCurrentCell(k, 0)
        self.points.scrollToItem(self.points.item(k, 0), W.QAbstractItemView.PositionAtCenter)

    def _points(self):
        r = self.report
        index = self.source.currentIndex()
        xyz = self.series[index]["xyz_nm"]
        coeff = self.series[index].get("coeff_nm")
        table = self.points
        table.clearContents()
        table.setRowCount(len(xyz))
        for j in (6, 7):
            table.setColumnHidden(j, index != 0)
        table.setColumnHidden(8, coeff is None)
        for i, row in enumerate(xyz):
            fields = [str(i+1), _num(r["y_mm"][i]), _num(r["weights"][i]),
                      *(_num(x, True) for x in row)]
            if not index:
                fields.extend([_num(r["best_nm"][i], True), r["status"][i]])
            elif coeff is not None:
                fields.extend(["", "", _num(coeff[i], True)])
            _row(table, i, fields, (7,))
        table.resizeColumnsToContents()
        table.scrollToTop()

    def _save(self):
        r = self.report
        name = f"狭缝积分_{self.method.currentText()}_{_num(r['focus_nm'])}nm.json"
        path, _ = W.QFileDialog.getSaveFileName(self, "导出当前报告", name, "JSON 文件 (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        data = json.dumps(_json_value(r), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        out = C.QSaveFile(path)
        if (not out.open(C.QIODevice.WriteOnly) or out.write(data) != len(data)
                or not out.commit()):
            W.QMessageBox.warning(self, "导出失败", out.errorString())


def show(parent, record, focus):
    dialog = SlitBudgetDialog(parent, record, focus)
    try:
        if dialog.exec() == W.QDialog.Accepted:
            return dialog.span.value(), dialog.steps.currentData()
        return None
    finally:
        dialog.deleteLater()
