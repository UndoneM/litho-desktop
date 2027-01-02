"""只读瞳面功率快照。耗时的衍射求解由主窗口调度。"""
import math

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from scipy.ndimage import maximum_filter

from litho.imaging.source import MODES

Qt = C.Qt
_PLANES = {"source": "照明瞳", "entrance": "入瞳", "exit": "出瞳"}
_COLORS = ("#0a1d32", "#234f91", "#118dba", "#29ceb0", "#e9e76a", "#fff7e1")
_INK, _MUTED, _TEAL = "#163951", "#49667a", "#00736c"
_HINT = "悬停读原始格点功率，缩图取局部峰值。橙色环标出功率重心。"
_STYLE = """
QDialog, QWidget#board, QScrollArea {background:#edf3f7; border:0}
QWidget {color:#19394e; font-size:13px}
QLabel#mode {background:#d7eee9; color:#00645d; font-weight:600; padding:6px; border-radius:5px}
QLabel#preview {background:#fff0d6; color:#8b4604; font-weight:600; padding:6px; border-radius:5px}
QLabel#probe {background:#13354b; color:#ecf9fa; padding:6px; border-radius:5px}
QPushButton, QComboBox {background:white; border:1px solid #bfceda; border-radius:5px; padding:5px 8px}
QPushButton:hover, QComboBox:focus {border-color:#00887f}
QPushButton#primary {background:#00786f; color:white; font-weight:600}
QPushButton#primary:hover {background:#00635c}
QTextBrowser {background:white; border:0; padding:10px}
"""


def _num(x):
    return f"{x:.6g}" if math.isfinite(x) else "—"


def _stats(axis, data):
    """按格点中心做功率加权，落在分界轴上的功率平分。"""
    total = data.sum(dtype=float)
    if not total:
        return None

    def component(weights):
        return (float(np.sum(weights * axis) / total),
                float(np.sum(weights * np.sign(axis)) / total))

    x, lr = component(data.sum(axis=0, dtype=float))
    y, ud = component(data.sum(axis=1, dtype=float))
    return x, y, lr, ud


def _palette():
    colors = np.array([G.QColor(c).getRgb()[:3] for c in _COLORS])
    steps = np.arange(len(colors))
    rgb = np.column_stack([np.interp(np.linspace(0, steps[-1], 256), steps, ch)
                           for ch in colors.T])
    return [G.QColor(*row).rgb() for row in rgb.round().astype(int).tolist()]


_PALETTE = _palette()


def _text(p, rect, text, size=13, color=_INK, bold=False, align=Qt.AlignLeft):
    font = p.font()
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(G.QColor(color))
    p.drawText(rect, align | Qt.AlignVCenter, text)


class _Card(W.QWidget):
    hovered = C.Signal(str)

    def __init__(self, key, axis, report):
        super().__init__()
        self.key, self.title = key, _PLANES[key]
        self.axis = axis
        self.data = np.asarray(report[key])
        self.power = report[key + "_power"]
        self.peak = float(self.data.max())
        self.stats = _stats(axis, self.data)
        self.sparse = len(axis) >= 128 and 0 < np.count_nonzero(self.data) <= 1024
        self.cache_key = None
        self.setAccessibleName(self.title + "功率分布")
        self.setMouseTracking(True)
        self.setMinimumSize(240, 410)

    def _raster(self, side):
        """缩小时保留稀疏光点。读数与绘图共用同一组分箱边界。"""
        n = len(self.axis)
        edges = np.rint(np.linspace(0, n, min(n, side)+1)).astype(int)
        values = self.data
        if side < n:
            values = np.maximum.reduceat(values, edges[:-1], axis=0)
            values = np.maximum.reduceat(values, edges[:-1], axis=1)
        if self.sparse:
            values = maximum_filter(values, size=3, mode="nearest")
        t = values / self.limit if self.limit else np.zeros_like(values)
        if self.db:
            t = 1 + np.log10(np.maximum(t, 1e-6)) / 6
        pixels = np.ascontiguousarray(np.rint(t[::-1] * 255), dtype=np.uint8)
        img = G.QImage(pixels.data, len(t), len(t), pixels.strides[0], G.QImage.Format_Indexed8)
        img.setColorTable(_PALETTE)
        return img.copy(), edges

    def paintEvent(self, event):
        with G.QPainter(self) as p:
            self.draw(p, self.width(), self.height())

    def draw(self, p, w, h, *, export=False):
        side = min(w-24, h-182)
        x, top = (w-side)//2, (h-side-182)//2
        box = C.QRect(x, top+50, side, side)
        # 导出使用独立尺寸，保留当前悬停坐标与屏幕缓存。
        if export:
            image, _ = self._raster(side)
        else:
            self.box = box
            key = side, self.limit, self.db
            if key != self.cache_key:
                self.image, self.edges = self._raster(side)
                self.cache_key = key
            image = self.image
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor("white"))
        p.drawRoundedRect(C.QRectF(0, 0, w, h), 8, 8)
        p.setBrush(Qt.NoBrush)
        _text(p, C.QRect(x, top+3, side, 24), self.title, 16, _INK, True)
        _text(p, C.QRect(x, top+3, side, 24), f"总功率  {_num(self.power)}",
              14, _TEAL, True, Qt.AlignRight)
        _text(p, C.QRect(x, top+26, side, 20), f"单格峰值  {_num(self.peak)}", 12, _MUTED)
        p.drawImage(box, image)
        center = C.QRectF(box).center()
        radius = side * (1 - 1/len(self.axis)) / 2
        p.setPen(G.QPen(G.QColor(169, 203, 219, 135), 1))
        p.drawEllipse(center, radius, radius)
        p.setPen(G.QPen(G.QColor(169, 203, 219, 78), 1, Qt.DashLine))
        p.drawEllipse(center, radius/2, radius/2)
        p.drawLine(center-C.QPointF(radius, 0), center+C.QPointF(radius, 0))
        p.drawLine(center-C.QPointF(0, radius), center+C.QPointF(0, radius))
        _text(p, C.QRect(x+8, box.y()+4, side-16, 20), "+Y ↑    +X →", 12, "#c3ddeb")
        centroid = lr = ud = "—"
        if self.stats is not None:
            cx, cy, dx, dy = self.stats
            point = center + C.QPointF(cx*radius, -cy*radius)
            for color, width in (("#132738", 4), ("#ff914d", 2)):
                p.setPen(G.QPen(G.QColor(color), width))
                p.drawEllipse(point, 5, 5)
            centroid = f"({cx:+z.4f}, {cy:+z.4f})"
            lr, ud = f"{dx:+z.2%}", f"{dy:+z.2%}"
        else:
            _text(p, box, "总功率为零", 14, "white", True, Qt.AlignCenter)

        y = box.bottom()+8
        limit = _num(self.limit)
        _text(p, C.QRect(x, y, side, 18),
              f"0 dB = {limit} / 格" if self.db and self.limit else "相对功率 / 格", 12, _MUTED)
        gradient = G.QLinearGradient(x, 0, x+side, 0)
        for i, color in enumerate(_COLORS):
            gradient.setColorAt(i/(len(_COLORS)-1), G.QColor(color))
        bar = C.QRect(x, y+22, side, 10)
        if self.limit:
            p.fillRect(bar, gradient)
            ticks = ("≤−60", "−30", "0 dB") if self.db else ("0", f"{self.limit/2:.4g}", limit)
        else:
            p.fillRect(bar, G.QColor(_COLORS[0]))
            ticks = ("0", "", "")
        row = C.QRect(x, y+32, side, 19)
        for tick, align in zip(ticks, (Qt.AlignLeft, Qt.AlignHCenter, Qt.AlignRight)):
            _text(p, row, tick, 12, _MUTED, align=align)
        for i, (name, value) in enumerate((("功率重心", centroid), ("左右不平衡", lr), ("上下不平衡", ud))):
            row = C.QRect(x, y+52+22*i, side, 22)
            _text(p, row, name, 13, _MUTED)
            _text(p, row, value, 13, _INK, True, Qt.AlignRight)

    def mouseMoveEvent(self, event):
        if self.cache_key is None:
            return
        pos = event.position()
        x, y = pos.x()-self.box.x(), pos.y()-self.box.y()
        side = self.box.width()
        if not (0 <= x < side and 0 <= y < side):
            self._clear_probe()
            return
        self.setCursor(Qt.CrossCursor)
        m = len(self.edges)-1
        i, j = int((int(x)+.5)*m/side), m-1-int((int(y)+.5)*m/side)
        pad = int(self.sparse)
        x0, x1 = self.edges[max(0, i-pad)], self.edges[min(m, i+1+pad)]
        y0, y1 = self.edges[max(0, j-pad)], self.edges[min(m, j+1+pad)]
        block = self.data[y0:y1, x0:x1]
        row, col = np.unravel_index(block.argmax(), block.shape)
        value = block[row, col]
        if value:
            u, v = self.axis[x0+col], self.axis[y0+row]
        else:
            u, v = self.axis[self.edges[i]], self.axis[self.edges[j]]
        share = f"{value/self.power:.4%}" if self.power else "—"
        self.hovered.emit(f"{self.title}    X {u:+.6g}    Y {v:+.6g}    半径 {math.hypot(u,v):.5g}"
                          f"    单格功率 {_num(value)}    占本图 {share}")

    def leaveEvent(self, event):
        self._clear_probe()

    def _clear_probe(self):
        self.unsetCursor()
        self.hovered.emit(_HINT)


def _guide(report):
    return "\n\n".join((
        "三张图分别看什么？\n"
        "照明瞳表示光从哪些方向照来，总功率为 1。光经过掩模发生衍射，物镜口径内接到的部分画在入瞳图上。"
        "再经过投影光学系统，包含偏振传输和切趾等影响后，剩下的功率画在出瞳图上。"
        "快速预览只有照明瞳。选择当前快照精算后，可以查看掩模和物镜的影响。",
        "怎样比较强弱？\n"
        "每格是相对单位入射的功率，各格相加就是该图总功率。入瞳和出瞳已按光源与狭缝权重汇总。"
        "空中像均值还要在每个视场按全亮场归一后再加权，通常与出瞳总功率不同。"
        "曝光结果的均值闭合差是用瞳面功率预测的均值与首个焦面空中像均值的绝对差。"
        "相位像差可以改变光斑形状，即使各级次的功率不变。\n"
        "共用色标时，同色代表相同的每格功率。关闭后各图按自己的峰值着色，便于看弱光结构。"
        "分贝图以色标上限为 0 dB，每降低 10 dB，功率降为十分之一。−60 dB 以下和零显示为同一底色。",
        "光偏向哪里？\n"
        "横轴 X 向右，纵轴 Y 向上，方向余弦除以数值孔径（NA）得到图中坐标。外圆半径为 1，"
        "虚线圆半径为 0.5。橙色环是功率重心，"
        "可把每格功率看成砝码，重心就是整张图的平衡点。\n"
        "左右不平衡 =（右半功率 − 左半功率）/ 总功率，上下不平衡 =（上半功率 − 下半功率）/ 总功率。"
        "正值偏右或偏上，负值偏左或偏下。轴上的功率平分。总功率为零时，重心与比例显示为“—”。",
        "怎样读数和保存？\n"
        "缩图保留局部最亮的一格。稀疏点向四周扩大一格显示，悬停读出最亮格的原始坐标与功率。"
        "PNG 保存当前所选图及色标。CSV 保存所有已算图的完整网格，X 先从左到右，Y 从下到上，"
        "不随显示色标改变。",
        *report.get("notes", ()),
    ))


class PupilEnergyDialog(W.QDialog):
    def __init__(self, parent, c, report, *, preview=False):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setStyleSheet(_STYLE)
        self.axis = np.asarray(report["axis"])
        self.cards = [_Card(key, self.axis, report) for key in _PLANES if key in report]
        source_only = len(self.cards) == 1
        if source_only:
            self.mode = "快速预览 · 仅照明"
        elif preview:
            self.mode = "草稿预览 · 已算三图"
        else:
            self.mode = "曝光结果" if report.get("origin") == "exposure" else "精算结果"
        self.setWindowTitle("瞳面能量 · " + self.mode)
        n = len(self.axis)
        info = [f"功率网格 {n} × {n}"]
        if "source" in c:
            info.append(MODES.get(c["source"], c["source"]))
        if "source_count" in report:
            info.append(f"{report['source_count']} 个光源点")
        if "na" in c:
            info.append(f"NA {_num(c['na'])}")
        if "wavelength" in c:
            info.append(f"波长 {_num(c['wavelength'])} nm")
        if "mean_image" in report:
            info.append("空中像均值 " + _num(report["mean_image"]))
        if "closure_error" in report:
            info.append(f"均值闭合差 {report['closure_error']:.2g}")
        self.context = "  ·  ".join(info)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        head = W.QHBoxLayout()
        root.addLayout(head)
        mode = W.QLabel(self.mode)
        mode.setObjectName("preview" if preview or source_only else "mode")
        head.addWidget(mode)
        context = W.QLabel(self.context)
        context.setWordWrap(True)
        head.addWidget(context, 1)

        def button(text, slot):
            b = W.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            return b

        self.help = button("读图说明", self._toggle_help)
        self.help.setCheckable(True)
        head.addWidget(self.help)
        self.pages = W.QStackedWidget()
        root.addWidget(self.pages, 1)
        page = W.QWidget()
        self.pages.addWidget(page)
        layout = W.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        self.view = W.QComboBox()
        self.view.setAccessibleName("选择瞳面图")
        if not source_only:
            self.view.addItem("三图对照", None)
        for card in self.cards:
            self.view.addItem(card.title, card.key)
        controls.addWidget(self.view)
        self.view.setVisible(not source_only)
        self.scale = W.QComboBox()
        self.scale.setAccessibleName("色标刻度")
        self.scale.addItems(["分贝（dB）", "线性功率"])
        controls.addWidget(self.scale)
        self.common = W.QCheckBox("共用色标")
        self.common.setToolTip("所有图都按三图中的最大单格功率着色，单图放大时也保持此范围。")
        self.common.setChecked(not source_only)
        self.common.setVisible(not source_only)
        controls.addWidget(self.common)
        if source_only:
            tip = W.QLabel("精算后可对照入瞳和出瞳。")
            tip.setWordWrap(True)
            controls.addWidget(tip, 1)
        else:
            controls.addStretch()

        self.area = W.QScrollArea()
        self.area.setWidgetResizable(True)
        layout.addWidget(self.area, 1)
        board = W.QWidget()
        board.setObjectName("board")
        self.row = W.QBoxLayout(W.QBoxLayout.TopToBottom, board)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(10)
        self.area.setWidget(board)
        self.readout = W.QLabel(_HINT)
        self.readout.setObjectName("probe")
        self.readout.setWordWrap(True)
        self.readout.setMinimumHeight(2*self.readout.fontMetrics().lineSpacing()+12)
        layout.addWidget(self.readout)
        for card in self.cards:
            self.row.addWidget(card, 1)
            card.hovered.connect(self.readout.setText)
        self.guide = W.QTextBrowser()
        self.guide.setPlainText(_guide(report))
        self.pages.addWidget(self.guide)
        self.view.currentIndexChanged.connect(self._refresh)
        self.common.toggled.connect(self._refresh)
        self.scale.currentIndexChanged.connect(self._refresh)
        self._refresh()

        footer = W.QHBoxLayout()
        root.addLayout(footer)
        self.png = button("导出 PNG", lambda: self._save("png"))
        self.csv = button("导出 CSV", lambda: self._save("csv"))
        self.csv.setToolTip("保存所有已算图的原始网格功率")
        footer.addWidget(self.png)
        footer.addWidget(self.csv)
        footer.addStretch()
        self.run = button("当前快照精算", self.accept)
        self.run.setObjectName("primary")
        self.run.setVisible(preview and source_only)
        footer.addWidget(self.run)
        self.dismiss = button("关闭", self.reject)
        footer.addWidget(self.dismiss)
        self.dismiss.setFocus()
        screen = self.screen().availableGeometry()
        self.resize(min(680 if source_only else 1160, screen.width()-16), min(740, screen.height()-68))

    def _toggle_help(self, checked):
        self.pages.setCurrentIndex(int(checked))
        self.help.setText("返回图表" if checked else "读图说明")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange()

    def _arrange(self):
        row_width = sum(card.minimumWidth() for card in self.visible_cards)
        row_width += self.row.spacing() * (len(self.visible_cards)-1)
        available = self.width() - self.layout().contentsMargins().left()*2
        narrow = len(self.visible_cards) > 1 and row_width + self.area.verticalScrollBar().sizeHint().width() > available
        self.row.setDirection(W.QBoxLayout.TopToBottom if narrow else W.QBoxLayout.LeftToRight)
        for card in self.visible_cards:
            height = min(690, self.width()+140, self.height()-202) if narrow else 410
            card.setMinimumHeight(max(410, height))

    def _refresh(self):
        old_view = getattr(self, "visible_cards", [])
        self.visible_cards = []
        peak = max(card.peak for card in self.cards)
        for card in self.cards:
            card.limit = peak if self.common.isChecked() else card.peak
            card.db = self.scale.currentIndex() == 0
            selected = self.view.currentData() in (None, card.key)
            card.setVisible(selected)
            if selected:
                self.visible_cards.append(card)
                card.update()
        self._arrange()
        if old_view != self.visible_cards:
            self.area.verticalScrollBar().setValue(0)
        self.readout.setText(_HINT)

    def _png(self):
        width, height = 560, 718
        image = G.QImage((width*len(self.visible_cards)+12)*2, (height+90)*2, G.QImage.Format_RGB32)
        image.fill(G.QColor("#edf3f7"))
        with G.QPainter(image) as p:
            p.scale(2, 2)
            _text(p, C.QRect(16, 5, image.width()//2-32, 26),
                  f"瞳面能量  ·  {self.mode}  ·  {self.scale.currentText()}"
                  + ("  ·  共用色标" if self.common.isChecked() else ""), 16, _INK, True)
            _text(p, C.QRect(16, 28, image.width()//2-32, 29), self.context, 11, _MUTED,
                  align=Qt.AlignLeft | Qt.TextWordWrap)
            _text(p, C.QRect(16, height+60, image.width()//2-32, 24),
                  "单位入射功率为 1    ·    橙色环表示功率重心    ·    不平衡正值表示偏右或偏上", 12)
            p.translate(12, 57)
            for card in self.visible_cards:
                card.draw(p, width-12, height, export=True)
                p.translate(width, 0)
        return image

    def _csv(self, out):
        def write(line):
            data = line.encode("utf-8")
            if out.write(data) != len(data):
                raise OSError(out.errorString())

        write("\ufeffx,y," + ",".join(card.key for card in self.cards) + "\r\n")
        for j, y in enumerate(self.axis):
            columns = [self.axis, np.full_like(self.axis, y), *(card.data[j] for card in self.cards)]
            write("".join(",".join(format(v, ".17g") for v in row) + "\r\n" for row in zip(*columns)))

    def _save(self, ext):
        title = "导出当前图表" if ext == "png" else "导出全部网格功率"
        name = f"瞳面能量_{self.mode}_{self.view.currentText() if ext == 'png' else '网格'}.{ext}"
        path, _ = W.QFileDialog.getSaveFileName(self, title, name, f"{ext.upper()} (*.{ext})")
        if not path:
            return
        if not path.lower().endswith("." + ext):
            path += "." + ext
        out = C.QSaveFile(path)
        try:
            if not out.open(C.QIODevice.WriteOnly):
                raise OSError(out.errorString())
            if ext == "csv":
                self._csv(out)
            elif not self._png().save(out, "PNG"):
                raise OSError("PNG 编码失败")
            if not out.commit():
                raise OSError(out.errorString())
        except OSError as exc:
            out.cancelWriting()
            W.QMessageBox.warning(self, "导出失败", str(exc))


def show(parent, c, report, *, preview=False):
    """仅预览中的显式精算请求返回 True，关闭或查看已算结果均返回 False。"""
    dialog = PupilEnergyDialog(parent, c, report, preview=preview)
    try:
        return dialog.exec() == W.QDialog.Accepted and bool(preview) and "entrance" not in report
    finally:
        dialog.deleteLater()
