"""优化结果对比。仅显示主程序送入的快照，不执行优化或曝光。"""
import math
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem,
    QToolTip, QVBoxLayout, QWidget,
)

import litho.imaging.source as source
import litho.ui.imaging.pupil_view as pupil_view
from litho.ui.imaging.pupil_view import pupil as _pupil
from litho.ui.ui_terms import FIELD_TIPS


_NAVY = "#143451"
_TEAL = "#007e87"
_MUTED = "#506e86"
_DARK = "#0c243b"
_RAMP = ["#0c243b", "#185789", "#0fabc1", "#5ce2cf", "#ffea91"]
_METRICS = {
    "error_nm2": "错印面积", "over_nm2": "多洗", "under_nm2": "少洗",
    "worst_nm2": "最坏错印", "loss": "平滑损失",
}


def _canvas(shape, colors):
    # 直接写入 Qt 自有缓冲区，排除每行对齐填充，物理坐标 +Y 朝上。
    h, w = shape
    image = QImage(w, h, QImage.Format_Indexed8)
    image.setColorTable([QColor(color).rgb() for color in colors])
    pixels = np.frombuffer(image.bits(), np.uint8).reshape(h, image.bytesPerLine())
    return image, pixels[::-1, :w]


def _coded(goal, opening, colors):
    image, codes = _canvas(goal.shape, colors)
    np.multiply(opening, 2, out=codes, dtype=np.uint8)
    codes += goal
    return image, codes


def _heat(values, peak):
    stops = np.array([QColor(c).getRgb()[:3] for c in _RAMP])
    rgb = np.array([np.interp(np.linspace(0, 4, 256), np.arange(5), v) for v in stops.T])
    colors = [QColor(*row) for row in rgb.T.astype(int).tolist()]
    image, pixels = _canvas(values.shape, colors)
    # 保持双精度及运算次序，只复用一块约 1 MiB 的临时空间。
    rows = max(1, (1 << 17) // values.shape[1])
    buffer = np.empty((min(rows, len(values)), values.shape[1]), dtype=float)
    for start in range(0, len(values), rows):
        block = values[start:start+rows]
        scaled = buffer[:len(block)]
        np.divide(block, peak or 1, out=scaled)
        np.clip(scaled, 0, 1, out=scaled)
        scaled *= 255
        pixels[start:start+rows] = np.rint(scaled, out=scaled)
    return image


def _mask(goal, opening, bars=None):
    image, codes = _coded(goal, opening, [
        _DARK, "#ffad52", "#0ac8b0", "#87b7db", "#62ffe1", "#d4f0ff", "#ff66cd"])
    # 等价于十字结构元腐蚀，图外为关闭。仅给开口的边界加 2。
    edge = np.zeros_like(opening, order="C")
    inside = edge[1:-1, 1:-1]
    np.logical_and(opening[:-2, 1:-1], opening[2:, 1:-1], out=inside)
    inside &= opening[1:-1, :-2]
    inside &= opening[1:-1, 2:]
    np.logical_not(edge, out=edge)
    edge &= opening
    codes += np.multiply(edge, 2, dtype=np.uint8)
    if bars is not None:
        codes[bars] = 6
    return image


def _source_change(before, after):
    if before is after:
        return "极点权重保持不变"

    def weights(points):
        result = {}
        # 批量执行与 round(np.float64, 12) 相同的舍入。
        for key, w in zip(map(tuple, points[:, :2].round(12).tolist()), points[:, 2]):
            result[key] = result.get(key, 0.) + w
        return result

    a, b = weights(before), weights(after)
    pos = max(a.keys() | b.keys(), key=lambda k: abs(a.get(k, 0) - b.get(k, 0)))
    first, last = a.get(pos, 0), b.get(pos, 0)
    if abs(last - first) < 1e-10:
        return "极点权重保持不变"
    return (f"权重变化最大  σ ({pos[0]:.3f}, {pos[1]:.3f})    "
            f"{first:.3%} → {last:.3%}    {(last-first)*100:+.3f} 个百分点")


def _developed(dev):
    if isinstance(dev, dict):
        response = np.asarray(dev.get("resist", dev.get("binary")), dtype=float)
        binary = dev.get("binary")
    else:
        response, binary = np.asarray(dev, dtype=float), None
    return response, response >= .5 if binary is None else np.asarray(binary, dtype=bool)


def _errors(goal, printed, roi, area):
    over = np.count_nonzero(printed[roi] & ~goal[roi])
    under = np.count_nonzero(~printed[roi] & goal[roi])
    return dict(over_nm2=over*area, under_nm2=under*area, error_nm2=(over+under)*area)


def _number(record, key):
    try:
        value = float(record.get(key))
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


_STAGE_TIPS = {
    "光源": "光源与掩模联合优化（SMO）\n这一步调整照明方向的权重，保持掩模不变。",
    "边缘": FIELD_TIPS["opc_on"],
    "辅助图形": FIELD_TIPS["sraf_on"],
}

_DETAILS = {
    "tested": "测试数", "rejected_geometry": "规则排除", "rejected_print": "辅助区超限",
    "no_gain": "无收益", "error_nm2": "名义错印", "delta": "较上步变化",
    "worst_nm2": "最坏错印", "loss": "平滑损失", "added_nm2": "主图新增",
    "removed_nm2": "主图移除", "sraf_nm2": "辅助面积", "sraf_peak": "辅助区峰比",
    "active_directions": "光源正权点",
}


def _decision(row):
    if row.get("stage") == "原始" or _number(row, "round") == 0:
        return "基准"
    if row.get("accepted") is None:
        return "—"
    if row["accepted"]:
        return "已采纳"
    reasons = [_DETAILS[key] for key in ("rejected_geometry", "rejected_print", "no_gain")
               if (_number(row, key) or 0) > 0]
    if not reasons and _number(row, "tested") == 0:
        reasons.append("无候选进入测试")
    return "未采纳\n" + ("\n".join(reasons) or "原因未记录")


def _history_table(rows):
    titles = ["轮次", "阶段", "决策与原因", "方法", *_DETAILS.values()]
    table = QTableWidget(len(rows), len(titles))
    split = {"辅助区超限": "辅助区\n超限", "较上步变化": "较上步\n变化", "辅助区峰比": "辅助区\n峰比"}
    table.setHorizontalHeaderLabels([split.get(s, s if len(s) < 4 else s[:2]+"\n"+s[2:]) for s in titles])
    table.horizontalHeader().setMinimumSectionSize(30)
    table.verticalHeader().hide()
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectRows)
    table.setAlternatingRowColors(True)
    previous = None
    for i, row in enumerate(rows):
        current = _number(row, "error_nm2")
        delta = None if previous is None or current is None else current - previous
        previous = current
        step = _number(row, "round")
        cells = ["—" if step is None else f"{step:g}", row.get("stage") or "—",
                 _decision(row), row.get("method") or "—"]
        for key in _DETAILS:
            value = delta if key == "delta" else _number(row, key)
            if key == "sraf_peak" and (_number(row, "sraf_nm2") == 0 or
                                       (row.get("stage") == "原始" and value == 0)):
                value = None
            cells.append("—" if value is None else format(value, "+.7g" if key == "delta" and value else ".7g"))
        for j, text in enumerate(cells):
            item = QTableWidgetItem(str(text))
            item.setTextAlignment(Qt.AlignCenter)
            if j == 1:
                item.setToolTip(_STAGE_TIPS.get(item.text(), ""))
            if j == 2 and row.get("accepted") is not None:
                item.setForeground(QColor(_TEAL if row["accepted"] else "#a94c20"))
            table.setItem(i, j, item)
    table.resizeColumnsToContents()
    table.resizeRowsToContents()
    return table


def _draw(p, rect, image, crop=None):
    if crop is None:
        crop = QRectF(image.rect())
    p.setRenderHint(QPainter.SmoothPixmapTransform, rect.width() < crop.width())
    p.drawImage(rect, image, crop)


class _Tile(QAbstractButton):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(80, 72)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def paintEvent(self, event):
        side = min(self.width(), self.height()) - 4
        rect = QRectF((self.width()-side)/2, (self.height()-side)/2, side, side)
        with QPainter(self) as p:
            _draw(p, rect, self.image)
            if self.underMouse() or self.hasFocus():
                p.setPen(QPen(QColor("#13bcca"), 2))
                p.drawRect(rect.adjusted(-1, -1, 1, 1))


class _Zoom(QWidget):
    """两幅图共用以原图宽度归一化的视窗。"""
    def __init__(self, images):
        super().__init__()
        self.images = images
        self.center = QPointF(.5, .5)
        self.factor = 1
        self.anchor = None
        self.setMinimumSize(380, 200)
        self.setCursor(Qt.OpenHandCursor)

    def _side(self):
        return min(self.width()/2 - 8, self.height()-30)

    def _move(self, center):
        limit = .5 / self.factor
        self.center = QPointF(*(max(limit, min(1-limit, v)) for v in (center.x(), center.y())))
        self.update()

    def zoom(self, factor):
        self.factor = max(1, min(32, factor))
        self._move(self.center)

    def wheelEvent(self, event):
        self.zoom(self.factor * 2**(event.angleDelta().y()/240))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.anchor = event.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.anchor = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, event):
        if self.anchor is not None:
            self._move(self.center - (event.position()-self.anchor)/(self._side()*self.factor))
            self.anchor = event.position()

    def paintEvent(self, event):
        side = self._side()
        with QPainter(self) as p:
            for i, image in enumerate(self.images):
                x = self.width()*(.25+.5*i) - side/2
                y = (self.height()-side+26)/2
                p.setPen(QColor(_TEAL if i else _NAVY))
                p.drawText(QRectF(x, y-26, side, 25), Qt.AlignCenter, ("优化前", "优化后")[i])
                span = image.width()/self.factor
                crop = QRectF(0, 0, span, span)
                crop.moveCenter(self.center * image.width())
                _draw(p, QRectF(x, y, side, side), image, crop)


class _Curve(QWidget):
    def __init__(self):
        super().__init__()
        self.history = []
        self.key = "loss"
        self.setMinimumSize(180, 80)
        self.setMouseTracking(True)

    def _plot(self):
        return QRectF(80, 12, self.width()-96, self.height()-36)

    def paintEvent(self, event):
        rect = self._plot()
        values = [_number(row, self.key) for row in self.history]
        finite = [v for v in values if v is not None]
        with QPainter(self) as p:
            font = p.font()
            font.setPixelSize(12)
            p.setFont(font)
            p.setPen(QColor(_MUTED))
            if not finite:
                p.drawText(self.rect(), Qt.AlignCenter, "暂无该指标记录")
                return
            lo, hi = min(finite), max(finite)
            p.setRenderHint(QPainter.Antialiasing)
            for t in (0., .5, 1.):
                y = rect.bottom()-rect.height()*t
                p.setPen(QColor("#d8e6ef"))
                p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
                p.setPen(QColor(_MUTED))
                if hi != lo or t == .5:
                    p.drawText(QRectF(0, y-10, 74, 20), Qt.AlignRight | Qt.AlignVCenter,
                               f"{lo+(hi-lo)*t:.4g}")
            last = len(values)-1
            for i in sorted({0, last//2, last} if last >= 3 else {0, last}):
                x = rect.left()+rect.width()*(i/last if last else .5)
                p.drawText(QRectF(x-22, rect.bottom()+3, 44, 20), Qt.AlignCenter, str(i))
            p.setPen(QPen(QColor(_TEAL), 2))
            p.setBrush(QColor("#05b1b2"))
            previous = None
            for i, value in enumerate(values):
                if value is None:
                    previous = None
                    continue
                point = QPointF(rect.left()+rect.width()*(i/last if last else .5),
                                rect.bottom()-rect.height()*((value-lo)/(hi-lo) if hi != lo else .5))
                if previous is not None:
                    p.drawLine(previous, point)
                if last < 45 or i in (0, last):
                    p.drawEllipse(point, 3, 3)
                previous = point

    def mouseMoveEvent(self, event):
        rect = self._plot()
        if self.history and rect.contains(event.position()):
            i = round((event.position().x()-rect.left())/rect.width()*(len(self.history)-1))
            row = self.history[i]
            value = _number(row, self.key)
            status = {True: "已采纳", False: "未采纳"}.get(row.get("accepted"), "")
            detail = "—" if value is None else f"{value:.7g}"
            unit = "" if self.key == "loss" else " nm²"
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"步骤 {i}   第 {row.get('round', i)} 轮  {row.get('stage', '')}  {status}\n"
                              f"{_METRICS[self.key]}  {detail}{unit}", self)


def _label(text="", color=_NAVY, bold=False):
    label = QLabel(text)
    label.setAlignment(Qt.AlignCenter)
    label.setStyleSheet(f"color:{color}; font-weight:{600 if bold else 400};"
                        "background:transparent; border:none; padding:0;")
    return label


def _card():
    card = QFrame()
    card.setObjectName("comparisonCard")
    card.setStyleSheet("QFrame#comparisonCard {background:white; border:1px solid #d4e3ed; border-radius:7px;}")
    return card


class _PreparedResult(NamedTuple):
    pairs: dict
    context: str
    title: str
    records: list
    history: list
    stage_note: str
    metrics: frozenset


def prepare_result(c, original_mask, opt_result, before_image, after_image, before_dev, after_dev):
    """曝光线程可调用。应用启动后生成独立快照，输入在调用期间须保持稳定。
    仅在 QImage 上绘制，返回值通过 Signal(object) 交给主线程 set_prepared。
    """
    goal = np.asarray(original_mask) >= .5
    mask = np.asarray(opt_result.get("mask", original_mask)) >= .5
    intensity = [np.asarray(a, dtype=float) for a in (before_image, after_image)]
    response, printed = zip(_developed(before_dev), _developed(after_dev))
    if (goal.ndim != 2 or not goal.size or goal.shape[0] != goal.shape[1]
            or any(a.shape != goal.shape for a in (mask, *intensity, *response, *printed))):
        raise ValueError("版图、光强和显影结果须为同尺寸方阵")
    n = len(goal)
    size = float(c.get("size", 256))
    area = (size/n)**2
    target = c.get("target", "both") if c.get("pattern") == "HV" else "both"
    roi = {"H": np.s_[:, :n//2], "V": np.s_[:, n//2:]}.get(target, np.s_[:, :])
    region = {"H": "H 线条区", "V": "V 线条区"}.get(target, "全图")
    extent = f"视场 ±{size/2:g} nm，向右 +X，向上 +Y"
    initial = opt_result.get("initial_source_points")
    before = (source.samples(dict(source="custom", source_points=initial))
              if initial is not None and len(initial) else source.samples(c))
    points = opt_result.get("source_points")
    after = (source.samples(dict(source="custom", source_points=points))
             if points is not None and len(points) else before)
    same_source = after is before
    before = pupil_view.directions(before)
    after = before if same_source else pupil_view.directions(after)
    basis = pupil_view.candidate_basis(opt_result.get("source_basis"))
    count = max(len(before), len(after))
    candidates = ""
    guide = "按实际坐标显示。"
    if basis is not None:
        candidates = f"候选 {len(basis)} · "
        guide = f"候选 {len(basis)} 个，蓝灰底点为候选位置。"
        if pupil_view.facet_subset(basis):
            guide += "复眼参考环带 σ = 0.2–0.9。"
    weight = max(before[:, 2].max(), after[:, 2].max())
    peaks = [a.max() for a in intensity]
    peak = max(peaks)
    errors = [_errors(goal, binary, roi, area) for binary in printed]
    history = opt_result.get("history") or []
    first = opt_result.get("before") or (history[0] if history else {})
    last = opt_result.get("after") or (history[-1] if history else {})
    records = [{key: row.get(key, error.get(key)) for key in _METRICS}
               for row, error in zip((first, last), errors)]
    bars = opt_result.get("sraf")
    if bars is None:
        main, assist = mask, 0.
    else:
        bars = np.asarray(bars, dtype=bool)
        if bars.shape != mask.shape:
            raise ValueError("辅助条与掩模须为同尺寸方阵")
        main = mask & ~bars
        assist = np.count_nonzero(bars)*area
    added = np.count_nonzero(main & ~goal)*area
    removed = np.count_nonzero(goal & ~main)*area
    change = _source_change(before, after)
    source_before = _pupil(before, weight, basis, count)
    source_after = QImage(source_before) if same_source else _pupil(after, weight, basis, count)
    pairs = {
        "mask": ("版图轮廓", [_mask(goal, goal), _mask(goal, main, bars)],
                 f'<font color="#008578">■ 主图新增 {added:g} nm²</font><br>'
                 f'<font color="#b66010">■ 主图移除 {removed:g} nm²</font><br>'
                 f'<font color="#ae287c">■ 辅助条 {assist:g} nm²</font>',
                 f"{extent}。振幅 ≥ 0.5 为开口，亮边为主图轮廓。粉色为亚分辨率辅助图形（SRAF），面积单独统计。"),
        "image": ("空间光强", [_heat(a, peak) for a in intensity],
                  f'0　<font color="#185789">■</font><font color="#0fabc1">■</font>'
                  f'<font color="#5ce2cf">■</font><font color="#eabe48">■</font>　{peak:.4g}',
                  f"{extent}。两幅空中像（Aerial Image）共用光强色标，峰值 {peaks[0]:.5g} → {peaks[1]:.5g}。"),
        "error": ("显影偏差", [_coded(goal, a, [_DARK, "#649fff", "#ff7767", "#478b97"])[0]
                             for a in printed],
                  '<font color="#cc493c">■ 多洗</font>　<font color="#316cc9">■ 少洗</font>',
                  f"{extent}。青灰为正确开口，深蓝为正确保留。以原始版图为目标，"
                  f"{region}本次显影错印 {errors[0]['error_nm2']:g} → {errors[1]['error_nm2']:g} nm²。"),
        "response": ("显影响应", [_heat(a, 1.) for a in response],
                     "0  保留  →  1  开口", f"{extent}。显影响应越亮，开口程度越高。"),
        "source": ("光源分布", [source_before, source_after],
                   f"{pupil_view.legend(weight)}<br>{candidates}点亮 {len(before)} → {len(after)}"
                   f"<br>峰值 {before[:, 2].max():.3%} → {after[:, 2].max():.3%}",
                   f"单位瞳 σ = 1，向右 +X，向上 +Y。虚线圈 σ = 0.5。{guide}\n"
                   f"颜色表示归一化权重，前后共用线性色标。{change}。"),
    }
    context = (f"{region}    ±{size/2:g} nm    焦面 {c.get('focus', 0):g} nm    "
               f"剂量 {c.get('dose', 40):g} mJ/cm²")
    title = "优化指标" if first or last else "显影指标"
    fields = {*_METRICS, *_DETAILS, "stage", "round", "accepted", "method"}
    rows = [{k: row[k] for k in fields if k in row} for row in history]
    metrics = frozenset(k for k in _METRICS if any(_number(row, k) is not None for row in rows))
    stages = (("smo_on", "光源"), ("opc_on", "边缘"), ("sraf_on", "辅助图形"))
    disabled = [name for key, name in stages if c.get(key) is not None and not c[key]]
    stage_note = "未启用阶段　" + "、".join(disabled) if disabled else ""
    return _PreparedResult(pairs, context, title, records, rows, stage_note, metrics)


class Comparison(QWidget):
    """主窗口中的独立结果页。c 必须描述优化前的照明与目标。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("optimizationComparison")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet("""
            #optimizationComparison { background:#f1f6fa; }
            #optimizationComparison QLabel { font-size:12px; }
            #optimizationComparison QComboBox { background:white; color:#006e7c;
                border:1px solid #afcfdc; border-radius:4px; padding:2px 6px;
                font-size:12px; min-height:17px; }
        """)
        self.dialog = None
        self._zoom_key = None
        self.pairs = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(9, 7, 9, 8)
        root.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(_label("优化前后对比", _TEAL, True))
        self.context = _label()
        header.addWidget(self.context, 1)
        self.hint = _label("单击图像放大  ", _MUTED)
        header.addWidget(self.hint)
        root.addLayout(header)
        self.empty = _label("等待优化结果\n\n请在主界面运行优化，完成后在此比较。", _MUTED)
        root.addWidget(self.empty, 1)

        self.gallery = _card()
        grid = QGridLayout(self.gallery)
        grid.setContentsMargins(7, 5, 7, 5)
        grid.setSpacing(3)
        self.mode = QComboBox()
        self.mode.addItems(["显影偏差", "显影响应"])
        self.mode.currentIndexChanged.connect(self._refresh)
        self.tiles = []
        self.legends = []
        for i, name in enumerate(("版图轮廓", "空间光强", "显影", "光源分布")):
            grid.setColumnStretch(i+1, 1)
            grid.addWidget(self.mode if i == 2 else _label(name, bold=True),
                           0, i+1, Qt.AlignCenter)
            column = []
            for j, stage in enumerate(("优化前", "优化后")):
                tile = _Tile()
                tile.setAccessibleName(stage+name)
                tile.clicked.connect(lambda checked=False, col=i: self._enlarge(col))
                grid.addWidget(tile, j+1, i+1)
                column.append(tile)
            self.tiles.append(column)
            legend = _label("", _MUTED)
            self.legends.append(legend)
            grid.addWidget(legend, 3, i+1)
        for j, stage in enumerate(("优化前", "优化后")):
            grid.setRowStretch(j+1, 1)
            grid.addWidget(_label("\n".join(stage), _TEAL if j else _NAVY, True), j+1, 0)
        root.addWidget(self.gallery, 7)

        self.bottom = QWidget()
        row = QHBoxLayout(self.bottom)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        table = _card()
        row.addWidget(table, 6)
        cells = QGridLayout(table)
        cells.setContentsMargins(8, 5, 8, 5)
        cells.setSpacing(2)
        for i, title in enumerate(("误差指标", "优化前", "优化后", "变化量")):
            label = _label(title, _TEAL if i == 2 else _NAVY, True)
            cells.addWidget(label, 0, i)
            cells.setColumnStretch(i, 1)
            if i == 0:
                self.table_title = label
        self.cells = {}
        for i, (key, name) in enumerate(_METRICS.items(), 1):
            cells.addWidget(_label(name + (" nm²" if key != "loss" else ""), _MUTED), i, 0)
            self.cells[key] = [_label(), _label("", _NAVY, True), _label()]
            for j, label in enumerate(self.cells[key]):
                cells.addWidget(label, i, j+1)
        table.setToolTip("目标区域误差优先使用优化记录，缺失时按本次显影统计。\n变化量为优化后减优化前。\n"
                         "错印面积 = 多洗 + 少洗。最坏错印取全部采样工况的最大值。\n"
                         "各工况分别计算显影响应与原始目标的均方误差（MSE），取平均作为平滑损失。")

        chart = _card()
        row.addWidget(chart, 5)
        history = QVBoxLayout(chart)
        history.setContentsMargins(8, 5, 8, 5)
        history.setSpacing(1)
        controls = QHBoxLayout()
        controls.addWidget(_label("优化历史", bold=True))
        controls.setSpacing(8)
        controls.addStretch()
        self.details = QPushButton("逐轮明细")
        self.details.setStyleSheet("color:#006e7c; background:white; border:1px solid #afcfdc;"
                                   "border-radius:4px; padding:3px 7px; font-size:12px;")
        self.details.clicked.connect(self._show_history)
        controls.addWidget(self.details)
        self.metric_box = QComboBox()
        for key in ("loss", "error_nm2", "worst_nm2", "over_nm2", "under_nm2"):
            self.metric_box.addItem(_METRICS[key] + (" / nm²" if key != "loss" else ""), key)
        self.metric_box.currentIndexChanged.connect(self._select_metric)
        controls.addWidget(self.metric_box)
        history.addLayout(controls)
        self.curve = _Curve()
        history.addWidget(self.curve, 1)
        root.addWidget(self.bottom, 3)
        for widget in (self.gallery, self.bottom, self.hint):
            widget.hide()

    def _select_metric(self):
        self.curve.key = self.metric_box.currentData()
        self.curve.update()

    def _refresh(self):
        if not self.pairs:
            return
        self.keys = ["mask", "image", "response" if self.mode.currentIndex() else "error", "source"]
        if self._zoom_key is not None and self._zoom_key not in self.keys:
            self._close_dialog()
        for i, key in enumerate(self.keys):
            title, images, legend, detail = self.pairs[key]
            if self.tiles[i][0].image is images[0]:
                continue
            self.legends[i].setText(legend)
            for tile, image in zip(self.tiles[i], images):
                tile.image = image
                tile.setToolTip(f"{title} · 单击联动放大\n{detail}")
                tile.update()

    def _close_dialog(self):
        if self.dialog is not None:
            self.dialog.close()

    def hideEvent(self, event):
        # 非模态窗口不会随父级标签或功能页切换自动关闭。
        self._close_dialog()
        super().hideEvent(event)

    def _show_history(self):
        self._close_dialog()
        d = QDialog(self)
        self.dialog = d
        d.setAttribute(Qt.WA_DeleteOnClose)
        d.finished.connect(self._closed)
        d.setWindowTitle("优化历史 · 逐轮明细")
        layout = QVBoxLayout(d)
        rows = self.curve.history
        if self.stage_note:
            layout.addWidget(_label(self.stage_note, _MUTED))
        if not rows:
            layout.addWidget(_label("暂无逐轮记录"))
            d.show()
            return
        if len(rows) == 1 and _decision(rows[0]) == "基准":
            layout.addWidget(_label("仅有原始记录，未记录优化步骤。"))
        summary = _label("每行对应一个步骤。面积单位为 nm²，名义错印变化为本步减上一步，"
                         "主图新增和移除均相对原始版图。")
        summary.setWordWrap(True)
        layout.addWidget(summary)
        layout.addWidget(_history_table(rows), 1)
        note = _label("规则排除不计入测试数。辅助区显影或峰比超过 0.9 计为超限。峰比为辅助条及邻域的有效剂量与阈值之比。\n"
                      "无收益表示平滑损失降幅不超过 1e−12，或目标区、全图的名义或最坏错印增加。\n"
                      "方法和指标对应本步结束时保留的方案。— 表示未记录或不适用。", _MUTED)
        note.setWordWrap(True)
        layout.addWidget(note)
        d.resize(min(1420, self.screen().availableGeometry().width()-24), 460)
        d.show()

    def _enlarge(self, column):
        self._close_dialog()
        self._zoom_key = self.keys[column]
        title, images, legend, detail = self.pairs[self._zoom_key]
        d = QDialog(self)
        self.dialog = d
        d.setAttribute(Qt.WA_DeleteOnClose)
        d.finished.connect(self._closed)
        d.setWindowTitle("优化前后对比 · " + title)
        d.setStyleSheet("QDialog {background:#f1f6fa;} QPushButton {color:#143451;"
                        "background:white; border:1px solid #afcfdc; border-radius:4px;"
                        "padding:5px 16px;} QPushButton:hover {background:#d8f5f5;}")
        d.resize(1020, 620)
        layout = QVBoxLayout(d)
        bar = QHBoxLayout()
        bar.addWidget(_label("滚轮缩放 · 拖动平移", _MUTED))
        bar.addStretch()
        view = _Zoom(images)
        for name, scale in (("缩小", .5), ("放大", 2), ("复位", 0)):
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, s=scale: view.zoom(view.factor*s))
            bar.addWidget(button)
        layout.addLayout(bar)
        layout.addWidget(view, 1)
        layout.addWidget(_label(legend))
        note = _label(detail)
        note.setWordWrap(True)
        layout.addWidget(note)
        d.show()

    def _closed(self):
        self.dialog = None
        self._zoom_key = None

    def _summary(self, records):
        for key, labels in self.cells.items():
            a, b = [_number(row, key) for row in records]
            delta = None if a is None or b is None else b-a
            for i, (label, value) in enumerate(zip(labels, (a, b, delta))):
                label.setText("—" if value is None else format(value, "+.5g" if i == 2 and value else ".5g"))
                label.setToolTip("" if value is None else f"{value:.12g}")
            color = _MUTED if not delta else (_TEAL if delta < 0 else "#b85024")
            labels[2].setStyleSheet(f"color:{color}; background:transparent; border:none; padding:0;")

    def set_result(self, c, original_mask, opt_result, before_image, after_image, before_dev, after_dev):
        """更新同一次优化的全部视图。成像、显影均由主程序提供。"""
        self.set_prepared(prepare_result(c, original_mask, opt_result, before_image, after_image,
                                         before_dev, after_dev))

    @Slot(object)
    def set_prepared(self, prepared):
        """仅在 GUI 线程安装已完成的快照，保留当前显示模式和可用指标。"""
        self._close_dialog()
        self.pairs = prepared.pairs
        self.context.setText(prepared.context)
        self.table_title.setText(prepared.title)
        self._summary(prepared.records)
        self.curve.history = prepared.history
        self.stage_note = prepared.stage_note
        if prepared.history and self.curve.key not in prepared.metrics:
            for i in range(self.metric_box.count()):
                if self.metric_box.itemData(i) in prepared.metrics:
                    self.metric_box.setCurrentIndex(i)
                    break
        self._select_metric()
        self._refresh()
        self.empty.hide()
        for widget in (self.gallery, self.bottom, self.hint):
            widget.show()

