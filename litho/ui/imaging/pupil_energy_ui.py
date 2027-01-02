"""只读瞳面功率快照。耗时的衍射求解由主窗口调度。"""
import math

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from scipy.ndimage import maximum_filter

from litho.imaging.source import MODES
from litho.imaging import pupil_maps

Qt = C.Qt
_PLANES = {"source": "照明瞳", "entrance": "入瞳", "exit": "出瞳"}
_COLORS = ("#0a1d32", "#234f91", "#118dba", "#29ceb0", "#e9e76a", "#fff7e1")
_INK, _MUTED, _TEAL = "#163951", "#49667a", "#00736c"
_HINT = "悬停读原始格点功率，缩图取局部峰值。橙色环标出功率重心。"
_HEAT_HINT = "黄亮处能量集中，深蓝处能量少。热图只平滑显示，橙色环标出原始功率重心。"
_APO_HINT = "同样多的光照到不同位置，能通过多少？看强度透过率，它等于振幅透过率的平方。"
_TRANSMISSION = {"intensity": "强度透过率", "amplitude": "振幅透过率"}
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
QTabBar::tab {background:#dde8ef; color:#38586c; padding:7px 15px; margin-right:3px; border-radius:5px}
QTabBar::tab:selected {background:#006e69; color:white; font-weight:600}
QTabBar::tab:!selected:hover {background:#c9e3e6}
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

    def __init__(self, key, axis, report=None):
        super().__init__()
        self.key = key
        self.axis = axis
        self.apo = key in _TRANSMISSION
        self.title = _TRANSMISSION[key] if self.apo else _PLANES[key]
        self.sigma = None
        self.floor = 0.
        self.inside = axis[:, None]**2 + axis**2 <= 1.
        if not self.apo:
            self.data = np.asarray(report[key])
            self.power = report[key + "_power"]
            self.stats = _stats(axis, self.data)
            self.sparse = len(axis) >= 128 and 0 < np.count_nonzero(self.data) <= 1024
            self._densities = {}
        self.cache_key = None
        self.setAccessibleName(self.title if self.apo else self.title + "功率分布")
        self.setMouseTracking(True)
        self.setMinimumSize(240, 410)

    def energy(self, sigma, db):
        self.sigma, self.db = sigma, db
        if sigma is not None and sigma not in self._densities:
            self._densities[sigma] = pupil_maps.density(self.data, self.axis, sigma)
        self.values = self._densities[sigma] if sigma else self.data
        self.peak = float(self.values.max())
        self.hint = _HEAT_HINT if sigma else _HINT

    def transmission(self, values, absolute):
        if getattr(self, "values", None) is not values:
            self.cache_key = None
        self.values = values
        self.db = False
        live = values[self.inside]
        self.minimum = float(live.min())
        self.peak = float(live.max())
        self.mean = float(live.mean())
        self.absolute = absolute or math.isclose(self.minimum, self.peak)
        self.floor = 0. if self.absolute else self.minimum
        self.limit = max(1., self.peak) if self.absolute else self.peak
        self.hint = _APO_HINT

    def _raster(self, side):
        """缩小时保留稀疏光点。读数与绘图共用同一组分箱边界。"""
        n = len(self.axis)
        edges = np.rint(np.linspace(0, n, min(n, side)+1)).astype(int)
        values = self.values
        raw = not self.apo and not self.sigma
        if raw and side < n:
            values = np.maximum.reduceat(values, edges[:-1], axis=0)
            values = np.maximum.reduceat(values, edges[:-1], axis=1)
        if raw and self.sparse:
            values = maximum_filter(values, size=3, mode="nearest")
        span = self.limit - self.floor
        t = np.clip((values-self.floor)/span, 0., 1.) if span else np.zeros_like(values)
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
            key = side, self.limit, self.db, self.sigma, self.floor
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
        if self.apo:
            mid = len(self.axis)//2
            main = f"中心  {self.values[mid,mid]:.2%}"
            secondary = "均匀入射时的功率比例" if self.key == "intensity" else "电场振幅的比例"
        else:
            main = f"总功率  {_num(self.power)}"
            secondary = ("密度峰值" if self.sigma else "单格峰值") + "  " + _num(self.peak)
        _text(p, C.QRect(x, top+3, side, 24), main, 14, _TEAL, True, Qt.AlignRight)
        _text(p, C.QRect(x, top+26, side, 20), secondary, 12, _MUTED)
        center = C.QRectF(box).center()
        radius = side * (1 - 1/len(self.axis)) / 2
        # 显示圆形孔径。稀疏级次在边界按圆内分箱，仍保留原始读数。
        disk = G.QPainterPath()
        disk.addEllipse(center, radius+.5, radius+.5)
        p.save()
        p.setClipPath(disk)
        p.drawImage(box, image)
        p.restore()
        p.setPen(G.QPen(G.QColor(169, 203, 219, 135), 1))
        p.drawEllipse(center, radius, radius)
        p.setPen(G.QPen(G.QColor(169, 203, 219, 78), 1, Qt.DashLine))
        p.drawEllipse(center, radius/2, radius/2)
        p.drawLine(center-C.QPointF(radius, 0), center+C.QPointF(radius, 0))
        p.drawLine(center-C.QPointF(0, radius), center+C.QPointF(0, radius))
        _text(p, C.QRect(x, box.y()+1, side, 20), "+Y ↑", 12, _MUTED)
        _text(p, C.QRect(x, box.bottom()-20, side, 20), "+X →", 12, _MUTED, align=Qt.AlignRight)
        centroid = lr = ud = "—"
        if not self.apo and self.stats is not None:
            cx, cy, dx, dy = self.stats
            point = center + C.QPointF(cx*radius, -cy*radius)
            for color, width in (("#132738", 4), ("#ff914d", 2)):
                p.setPen(G.QPen(G.QColor(color), width))
                p.drawEllipse(point, 5, 5)
            centroid = f"({cx:+z.4f}, {cy:+z.4f})"
            lr, ud = f"{dx:+z.2%}", f"{dy:+z.2%}"
        elif not self.apo:
            _text(p, box, "总功率为零", 14, "white", True, Qt.AlignCenter)

        y = box.bottom()+8
        limit = _num(self.limit)
        if self.apo:
            label = "色标从零开始" if self.absolute else "按本图最小值到最大值着色"
        else:
            unit = "单位瞳面积" if self.sigma else "格"
            label = (f"0 dB = {limit}" if self.db and self.limit else "相对功率") + " / " + unit
        _text(p, C.QRect(x, y, side, 18), label, 12, _MUTED)
        gradient = G.QLinearGradient(x, 0, x+side, 0)
        for i, color in enumerate(_COLORS):
            gradient.setColorAt(i/(len(_COLORS)-1), G.QColor(color))
        bar = C.QRect(x, y+22, side, 10)
        if self.limit:
            p.fillRect(bar, gradient)
            ticks = ("≤−60", "−30", "0 dB") if self.db else ("0", f"{self.limit/2:.4g}", limit)
            if self.apo:
                ticks = tuple(f"{v:.2%}" for v in (self.floor, (self.floor+self.limit)/2, self.limit))
        else:
            p.fillRect(bar, G.QColor(_COLORS[0]))
            ticks = ("0", "", "")
        row = C.QRect(x, y+32, side, 19)
        for tick, align in zip(ticks, (Qt.AlignLeft, Qt.AlignHCenter, Qt.AlignRight)):
            _text(p, row, tick, 12, _MUTED, align=align)
        rows = (("功率重心", centroid), ("左右不平衡", lr), ("上下不平衡", ud))
        if self.apo:
            rows = (("右边缘  (+1, 0)", f"{self.values[mid,-1]:.3%}"),
                    ("圆内均值", f"{self.mean:.3%}"),
                    ("最小值 / 最大值", f"{self.minimum:.2%} / {self.peak:.2%}"))
        for i, (name, value) in enumerate(rows):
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
        if self.apo or self.sigma:
            n = len(self.axis)
            col, row = int((int(x)+.5)*n/side), n-1-int((int(y)+.5)*n/side)
            if not self.inside[row, col]:
                self._clear_probe()
                return
            self.setCursor(Qt.CrossCursor)
            u, v = self.axis[col], self.axis[row]
            value = self.values[row, col]
            coords = f"X {u:+.4f}    Y {v:+.4f}    半径 {math.hypot(u,v):.4f}"
            if self.apo:
                a = value if self.key == "amplitude" else math.sqrt(value)
                self.hovered.emit(f"{coords}    振幅 {a:.4%}    强度 {a*a:.4%}")
            else:
                self.hovered.emit(f"{self.title}    {coords}    密度 {_num(value)}"
                                  f"    原始单格功率 {_num(self.data[row,col])}")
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
        self.hovered.emit(self.hint)


def _guide(report):
    return "\n\n".join((
        "能量热图和切趾分布有什么区别？\n"
        "把物镜想成一片深浅不一的滤光片。切趾图回答“如果每处都照到同样多的光，各处各能通过多少？”"
        "出瞳图回答“这次曝光实际从哪里通过了多少光？”入瞳没光的位置，即使透过率是 100%，出瞳也是暗的。\n"
        "模型振幅 A = 1 − (1 − a)ρ²，a 为瞳边缘振幅，ρ 为归一化半径。若启用实测瞳振幅表 P，合成振幅为 A × P。"
        "未启用的项按 1 计算。强度透过率为合成振幅的平方。例如边缘振幅 95% 且没有实测表时，边缘强度透过率为 90.25%。"
        "切趾图仅显示这两项，不含照明、掩模衍射、偏振或镀膜的方向响应。色标默认按各图的实际范围展开，"
        "深蓝可能仍有很高的透过率，勾选「从零着色」可核对实际差异。均值是圆内网格点的算术平均。\n\n"
        "三张图分别看什么？\n"
        "照明瞳表示光从哪些方向照来，总功率为 1。光经过掩模发生衍射，物镜口径内接到的部分画在入瞳图上。"
        "再经过投影光学系统，包含偏振传输和切趾等影响后，剩下的功率画在出瞳图上。"
        "快速预览可以看照明和切趾。选择当前快照精算后，可以查看掩模和物镜的影响。",
        "热图会改变仿真结果吗？\n"
        "不会。热图把相邻方向的功率按高斯权重合在一起，显示每单位归一化瞳面积的功率密度。σ 以瞳半径为单位。"
        "圆边界处只向瞳内分配，密度乘格面积再求和等于原总功率。σ 越大，光点越容易连成片。"
        "这只是读图辅助，不能用光团的宽度判断光源实际大小或像面虚化。精确位置请看「原始光点」。"
        "总功率、重心、不平衡和闭合差始终按原始格点计算。",
        "怎样比较强弱？\n"
        "每格是相对单位入射的功率，各格相加就是该图总功率。入瞳和出瞳已按光源与狭缝权重汇总。"
        "空中像均值还要在每个视场按全亮场归一后再加权，通常与出瞳总功率不同。"
        "曝光结果的均值闭合差是用瞳面功率预测的均值与首个焦面空中像均值的绝对差。"
        "相位像差可以改变光斑形状，即使各级次的功率不变。\n"
        "共用色标时，三图同色代表相同的功率密度或单格功率。关闭后各图按自己的峰值着色，便于看弱光结构。"
        "分贝图以色标上限为 0 dB，每降低 10 dB，功率降为十分之一。−60 dB 以下和零显示为同一底色。",
        "光偏向哪里？\n"
        "横轴 X 向右，纵轴 Y 向上，方向余弦除以数值孔径（NA）得到图中坐标。外圆半径为 1，"
        "虚线圆半径为 0.5。橙色环是功率重心，"
        "可把每格功率看成砝码，重心就是整张图的平衡点。\n"
        "左右不平衡 =（右半功率 − 左半功率）/ 总功率，上下不平衡 =（上半功率 − 下半功率）/ 总功率。"
        "正值偏右或偏上，负值偏左或偏下。轴上的功率平分。总功率为零时，重心与比例显示为“—”。",
        "怎样读数和保存？\n"
        "原始光点缩图保留局部最亮的一格。稀疏点向四周扩大一格显示，悬停读出最亮格的原始坐标与功率。"
        "PNG 保存当前所选图及色标。能量页 CSV 保存所有已算图的原始格点功率，切趾页 CSV 保存当前所选项的振幅与强度比。"
        "X 先从左到右，Y 从下到上，"
        "不随显示色标改变。",
        *report.get("notes", ()),
    ))


class PupilEnergyDialog(W.QDialog):
    def __init__(self, parent, c, report, *, preview=False, stale=False):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setStyleSheet(_STYLE)
        self.axis = np.asarray(report["axis"])
        self.cards = [_Card(key, self.axis, report) for key in _PLANES if key in report]
        self.apo_cards = [_Card(key, self.axis) for key in _TRANSMISSION]
        self.transmission_maps = pupil_maps.apodization(c, self.axis)
        analytic = c.get("apo_on", True)
        measured = (c.get("pupil_on", True) and c.get("pupil_map") is not None
                    and np.size(c["pupil_map"]) > 0)
        self.apo_status = (f"模型边缘振幅 {c.get('apo_edge', .95):.2%}" if analytic else "模型切趾已关")
        if measured:
            self.apo_status += " · " + ("与实测振幅相乘" if analytic else "使用实测振幅")
        else:
            self.apo_status += " · 未用实测表"
        source_only = len(self.cards) == 1
        self.source_only = source_only
        if source_only:
            self.mode = "快速预览"
        elif preview:
            self.mode = "草稿预览 · 已算三图"
        else:
            self.mode = "曝光结果" if report.get("origin") == "exposure" else "精算结果"
        if stale:
            self.mode = "上次曝光 · 设置已改"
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
        mode.setObjectName("preview" if preview or source_only or stale else "mode")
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
        self.tabs = W.QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.setAccessibleName("瞳面显示方式")
        for name in ("能量热图", "原始光点", "切趾分布"):
            self.tabs.addTab(name)
        layout.addWidget(self.tabs)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        self.view = W.QComboBox()
        self.view.setAccessibleName("选择瞳面图")
        if not source_only:
            self.view.addItem("三图对照", None)
        for card in self.cards:
            self.view.addItem(card.title, card.key)
        controls.addWidget(self.view)
        self.blur = W.QComboBox()
        self.blur.setAccessibleName("热图平滑宽度")
        self.blur.setToolTip("高斯标准差 σ，以瞳半径为单位。只影响热图，不改变仿真。")
        for value in (.015, .035, .065, .10):
            self.blur.addItem(f"平滑 σ {value:g}", value)
        self.blur.setCurrentIndex(1)
        controls.addWidget(self.blur)
        self.scale = W.QComboBox()
        self.scale.setAccessibleName("色标刻度")
        self.scale.addItems(["分贝（dB）", "线性功率"])
        controls.addWidget(self.scale)
        self.common = W.QCheckBox("共用色标")
        self.common.setToolTip("三张图统一按最大的功率密度或单格功率着色，单图放大时也保持此范围。")
        self.common.setChecked(not source_only)
        self.common.setVisible(not source_only)
        controls.addWidget(self.common)
        self.part = W.QComboBox()
        self.part.setAccessibleName("切趾组成")
        self.part.addItem("合成切趾", "intensity")
        if analytic and measured:
            self.part.addItem("模型切趾", "analytic")
            self.part.addItem("实测瞳", "pupil")
        self.absolute = W.QCheckBox("从零着色")
        self.absolute.setToolTip("默认展开各图的透过率范围。勾选后从 0 到至少 100%，便于看绝对差异。")
        controls.addWidget(self.part)
        controls.addWidget(self.absolute)
        self.tip = W.QLabel()
        self.tip.setWordWrap(True)
        self.tip.setMinimumWidth(0)
        self.tip.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        controls.addWidget(self.tip, 1)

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
        for card in self.cards + self.apo_cards:
            self.row.addWidget(card, 1)
            card.hovered.connect(self.readout.setText)
        self.guide = W.QTextBrowser()
        self.guide.setPlainText(_guide(report))
        self.pages.addWidget(self.guide)
        self.view.currentIndexChanged.connect(self._refresh)
        self.common.toggled.connect(self._refresh)
        self.scale.currentIndexChanged.connect(self._refresh)
        self.tabs.currentChanged.connect(self._refresh)
        self.blur.currentIndexChanged.connect(self._refresh)
        self.part.currentIndexChanged.connect(self._refresh)
        self.absolute.toggled.connect(self._refresh)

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
        self._refresh()
        screen = self.screen().availableGeometry()
        self.resize(min(860 if source_only else 1160, screen.width()-16), min(800, screen.height()-68))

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
        tab = self.tabs.currentIndex()
        apo = tab == 2
        self.view.setVisible(not apo and not self.source_only)
        self.scale.setVisible(not apo)
        self.blur.setVisible(tab == 0)
        self.common.setVisible(not apo and not self.source_only)
        self.part.setVisible(apo and self.part.count() > 1)
        self.absolute.setVisible(apo)
        self.tip.setText(self.apo_status if apo else "精算后可对照入瞳和出瞳。" if self.source_only else "")
        self.tip.setToolTip(self.tip.text())
        self.csv.setToolTip("保存所选切趾的振幅和强度透过率" if apo else "保存所有已算图的原始网格功率")
        if apo:
            kind = self.part.currentData()
            intensity = self.transmission_maps[kind]
            amplitude = self.transmission_maps["amplitude"] if kind == "intensity" else np.sqrt(intensity)
            for card in self.apo_cards:
                card.transmission(intensity if card.key == "intensity" else amplitude, self.absolute.isChecked())
        else:
            sigma = self.blur.currentData() if tab == 0 else None
            for card in self.cards:
                card.energy(sigma, self.scale.currentIndex() == 0)
            peak = max(card.peak for card in self.cards)
            for card in self.cards:
                card.limit = peak if self.common.isChecked() else card.peak
        for card in self.cards + self.apo_cards:
            selected = card.apo if apo else not card.apo and self.view.currentData() in (None, card.key)
            card.setVisible(selected)
            if selected:
                self.visible_cards.append(card)
                card.update()
        self._arrange()
        if old_view != self.visible_cards:
            self.area.verticalScrollBar().setValue(0)
        self.readout.setText(self.visible_cards[0].hint)

    def _png(self):
        tab = self.tabs.currentIndex()
        title = f"{self.tabs.tabText(tab)}  ·  {self.mode}  ·  "
        if tab == 2:
            title += self.part.currentText()
            footer = self.apo_status + "    ·    强度透过率 = 振幅透过率²    ·    不含照明和掩模衍射"
        else:
            title += self.scale.currentText() + ("  ·  共用色标" if self.common.isChecked() else "")
            if tab == 0:
                title += "  ·  " + self.blur.currentText()
            footer = "单位入射功率为 1    ·    橙色环表示功率重心    ·    不平衡正值表示偏右或偏上"
        width, height = 560, 718
        image = G.QImage((width*len(self.visible_cards)+12)*2, (height+90)*2, G.QImage.Format_RGB32)
        image.fill(G.QColor("#edf3f7"))
        with G.QPainter(image) as p:
            p.scale(2, 2)
            _text(p, C.QRect(16, 5, image.width()//2-32, 26), title, 15, _INK, True)
            _text(p, C.QRect(16, 28, image.width()//2-32, 29), self.context, 11, _MUTED,
                  align=Qt.AlignLeft | Qt.TextWordWrap)
            _text(p, C.QRect(16, height+60, image.width()//2-32, 24), footer, 12)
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

        apo = self.tabs.currentIndex() == 2
        cards = self.apo_cards if apo else self.cards
        grids = [card.values if apo else card.data for card in cards]
        write("\ufeffx,y," + ",".join(card.key for card in cards) + "\r\n")
        for j, y in enumerate(self.axis):
            columns = [self.axis, np.full_like(self.axis, y), *(grid[j] for grid in grids)]
            write("".join(",".join(format(v, ".17g") for v in row) + "\r\n" for row in zip(*columns)))

    def _save(self, ext):
        title = "导出当前图表" if ext == "png" else self.csv.toolTip()
        tab = self.tabs.currentIndex()
        part = self.part.currentText() if tab == 2 else self.view.currentText()
        label = self.tabs.tabText(tab) + "_" + part if ext == "png" or tab == 2 else "原始功率"
        name = f"瞳面能量_{self.mode}_{label}.{ext}"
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


def show(parent, c, report, *, preview=False, stale=False):
    """仅预览中的显式精算请求返回 True，关闭或查看已算结果均返回 False。"""
    dialog = PupilEnergyDialog(parent, c, report, preview=preview, stale=stale)
    try:
        return dialog.exec() == W.QDialog.Accepted and bool(preview) and "entrance" not in report
    finally:
        dialog.deleteLater()
