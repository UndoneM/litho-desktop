"""CAD 只读栅格计量。所有距离为晶圆侧 nm，数组第 0 行在视场下方。"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDoubleSpinBox, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

import litho.imaging.layout as layout


_LIMIT = 100  # 每类独立限量，防止高频位图挤掉其他检查项。


@dataclass(frozen=True)
class Site:
    kind: str
    x: float
    y: float
    value: float
    detail: str

    @property
    def unit(self):
        return "nm²" if self.kind in ("孤岛", "亮区") else "nm"


def _runs(mask):
    """水平和垂直逐像素取较短弦长，忽略直通视场外的背景段。"""
    n = len(mask)
    spans = np.full(mask.shape, n+1, np.uint16)
    for bits, out in ((mask, spans), (mask.T, spans.T)):
        for start in range(0, n, 64):
            block = bits[start:start+64]
            cuts = np.ones((len(block), n+1), bool)
            cuts[:, 1:-1] = block[:, :-1] != block[:, 1:]
            y, x = np.nonzero(cuts)
            same = y[:-1] == y[1:]
            left, right = x[:-1][same], x[1:][same]
            length = right-left
            exterior = ((left == 0) | (right == n)) & ~block[y[:-1][same], left]
            values = np.where(exterior, n+1, length).astype(np.uint16)
            dest = out[start:start+len(block)]
            np.minimum(dest, np.repeat(values, length).reshape(block.shape), out=dest)
    return spans


def _clips(c, half):
    """越界距离按原始包围盒计，定位点落在视场最近边上。"""
    if c.get("pattern", "HV") != "custom":
        return
    data = c.get("layout", [])
    if isinstance(data, list):
        data = {"shapes": data}

    def bounds():
        for i, raw in enumerate(data.get("shapes", []), 1):
            row = layout.normalize(raw)
            if isinstance(row, dict):
                pts = np.asarray(row["points"])
                l, b = pts.min(axis=0)
                r, t = pts.max(axis=0)
            else:
                x, y, w, h, _ = row
                l, r, b, t = x-w/2, x+w/2, y-h/2, y+h/2
            yield f"图元 {i}", l, r, b, t
        ink = data.get("ink")
        if ink and float(ink["size"]) > 2*half:
            axis, size = layout.grid(ink)
            bits = layout.unpack_ink(ink, axis)
            if bits.any():
                x = np.flatnonzero(bits.any(axis=0))
                y = np.flatnonzero(bits.any(axis=1))
                d = size/len(axis)/2
                yield "位图", axis[x[0]]-d, axis[x[-1]]+d, axis[y[0]]-d, axis[y[-1]]+d

    for name, l, r, b, t in bounds():
        edges = [(-l, l, (b+t)/2), (r, r, (b+t)/2),
                 (-b, (l+r)/2, b), (t, (l+r)/2, t)]
        extent, x, y = max(edges)
        if extent > half:
            outside = r <= -half or l >= half or t <= -half or b >= half
            note = "完全在视场外" if outside else "包围盒越界"
            yield Site("裁切", np.clip(x, -half, half), np.clip(y, -half, half),
                       extent-half, f"{name} {note}，标记为边界投影，读数为最大越界量")


def analyze(c, width=10., gap=10., island=100., margin=5.):
    """返回全图计量、按类别统计的区域数和有限数量的定位点。"""
    axis, size = layout.grid(c)
    n = len(axis)
    dx = size/n
    mask = layout.raster(c) >= .5
    area = int(mask.sum()) * dx**2
    perimeter = sum(int(np.count_nonzero(np.diff(mask, axis=i))) for i in (0, 1))
    perimeter += sum(int(edge.sum()) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    sites, counts = [], {}
    for i, site in enumerate(_clips(c, size/2)):
        if i < _LIMIT:
            sites.append(site)
        counts["裁切"] = i+1

    def regions(kind, values, selected, note):
        labels, count = ndi.label(selected)
        counts[kind] = count
        if not count:
            return
        # 对相邻告警合并，每个区域定位到实际最小值所在像素。
        for i, box in enumerate(ndi.find_objects(labels, max_label=min(_LIMIT, count)), 1):
            local = np.where(labels[box] == i, values[box], n+2)
            y, x = np.unravel_index(local.argmin(), local.shape)
            sites.append(Site(kind, axis[box[1].start+x], axis[box[0].start+y],
                              local[y, x]*dx, note))

    spans = _runs(mask)
    minima = []
    for kind, fg, limit, note in (
        ("线宽", mask, width, "亮区水平或垂直最短弦"),
        ("间距", ~mask, gap, "两侧均有亮区的水平或垂直暗段"),
    ):
        value = int(spans.min(where=fg, initial=n+1))
        minima.append(value*dx if value <= n else None)
        regions(kind, spans, fg & (spans <= n) & (spans < limit/dx), note)
    del spans
    edge = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.uint16)
    distances = np.minimum.outer(edge, edge)
    nearest = int(distances.min(where=mask, initial=n+1))
    regions("边界", distances, mask & ((distances < margin/dx) | (distances == 0)),
            "亮像素外沿到最近视场边界的距离，接触边界始终提示")
    del distances

    labels, components = ndi.label(mask)
    pixels = np.bincount(labels.ravel(), minlength=components+1)
    small = np.flatnonzero(pixels[1:] * dx**2 < island) + 1
    counts["孤岛"] = len(small)
    # 先列小孤岛，再列普通亮区。即使孤岛排在大量普通图形之后也能定位。
    lookup = np.zeros(components+1, np.int32)
    ids = small[:_LIMIT]
    lookup[ids] = np.arange(1, len(ids)+1)
    for kind, subset, index in (
        ("孤岛", ids, lookup[labels] if len(ids) else None),
        ("亮区", range(1, min(components, _LIMIT)+1), labels),
    ):
        if not len(subset):
            continue
        for j, box in enumerate(ndi.find_objects(index, max_label=len(subset)), 1):
            ident = subset[j-1]
            if kind == "亮区" and pixels[ident]*dx**2 < island:
                continue
            ys, xs = box
            w, h = xs.stop-xs.start, ys.stop-ys.start
            y = ys.start
            x = xs.start + (labels[y, xs] == ident).argmax()
            sites.append(Site(kind, axis[x], axis[y], pixels[ident]*dx**2,
                              f"亮区 {ident} · 包围盒 {w*dx:g} × {h*dx:g} nm，定位于首个亮像素"))
    return dict(mask=mask, size=size, pitch=dx, area=area, perimeter=perimeter*dx,
                components=components, width=minima[0], gap=minima[1],
                margin=nearest*dx if nearest <= n else None, counts=counts, sites=sites)


class Map(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 320)
        self.setCursor(Qt.CrossCursor)
        self.zoom = 1
        self.index = -1
        self.center = QPointF()
        self.sites = []

    def load(self, result):
        a = result["mask"].astype(np.uint8)
        self.image = QImage(a.data, len(a), len(a), len(a), QImage.Format_Indexed8).copy()
        self.image.setColorTable([QColor("#122f49").rgb(), QColor("#51dbc3").rgb()])
        self.sites = result["sites"]
        self.span = result["size"]
        self.focus_site(-1)

    def focus_site(self, index):
        self.index = index
        self.zoom = 1 if index < 0 else 4
        self.center = QPointF() if index < 0 else QPointF(self.sites[index].x, self.sites[index].y)
        self.update()

    def scale_nm(self):
        return (min(self.width(), self.height())-18)*self.zoom/self.span

    def project(self, site):
        k = self.scale_nm()
        return QPointF(self.width()/2+(site.x-self.center.x())*k,
                       self.height()/2-(site.y-self.center.y())*k)

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#e2eef5"))
            if not hasattr(self, "image"):
                return
            k = self.scale_nm()
            p.save()
            p.translate(self.width()/2, self.height()/2)
            p.scale(k, -k)
            p.translate(-self.center)
            box = QRectF(-self.span/2, -self.span/2, self.span, self.span)
            p.drawImage(box, self.image)
            p.setPen(QPen(QColor("#587890"), 0))
            p.drawRect(box)
            p.restore()
            p.setRenderHint(QPainter.Antialiasing)
            for i, site in enumerate(self.sites):
                if site.kind != "亮区":
                    p.setPen(QPen(QColor("#ff8733"), 2))
                    p.drawEllipse(self.project(site), 5, 5)
            if self.index >= 0:
                q = self.project(self.sites[self.index])
                for color, width in (("#17334e", 5), ("#fff178", 2)):
                    p.setPen(QPen(QColor(color), width))
                    p.drawEllipse(q, 12, 12)
                    p.drawLine(q-QPointF(18, 0), q+QPointF(18, 0))
                    p.drawLine(q-QPointF(0, 18), q+QPointF(0, 18))

    def mousePressEvent(self, event):
        if self.sites:
            distance, index = min(((self.project(s)-event.position()).manhattanLength(), i)
                                  for i, s in enumerate(self.sites))
            if distance <= 15:
                self.picked.emit(index)


def _nm(value):
    return "—" if value is None else f"{value:.5g}"


def _site_label(kind, *, full=False):
    # 分析结果仍使用原来的“间距”分类键。
    if kind == "间距":
        return "净间距（Space）" if full else "净间距"
    if kind == "线宽" and full:
        return "线宽（CD）"
    return kind


class Dialog(QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.config = c
        self.setWindowTitle("计算光刻工具 · 版图几何计量与设计规则检查（DRC）初筛")
        self.resize(1060, 690)
        self.setStyleSheet("""
            QDialog { background:#f4f9fc; }
            QLabel, QDoubleSpinBox, QPushButton, QTableWidget { color:#153452; font-size:14px; }
            QDoubleSpinBox, QPushButton, QTableWidget { background:white; border:1px solid #bfd5e3; }
            QDoubleSpinBox, QPushButton { padding:5px; border-radius:4px; }
            QPushButton:hover, QPushButton#run { background:#007d82; color:white; }
            QHeaderView::section { background:#dcecf4; color:#153452; padding:6px; border:none; }
            QTableWidget { selection-background-color:#c1f2ef; selection-color:#133657; }
        """)
        main = QVBoxLayout(self)
        main.setContentsMargins(18, 16, 18, 16)
        main.setSpacing(12)
        rules = QHBoxLayout()
        self.inputs = []
        for name, default, tip in (
            ("最小线宽", 10, "最小线宽（CD）按亮区水平或垂直的最短连续像素长度检查。"),
            ("最小净间距", 10, "最小净间距（Space）只检查两侧都有亮区的水平或垂直暗段。"),
            ("孤岛面积", 100, "孤岛面积按四连通亮区计算，面积低于阈值时标记。"),
            ("边界净距", 5, "边界净距从亮像素外沿量到最近的视场边界。触边始终标记。"),
        ):
            label = QLabel(name)
            label.setToolTip(tip)
            rules.addWidget(label)
            box = QDoubleSpinBox()
            box.setToolTip(tip)
            box.setDecimals(3)
            box.setRange(0, 1e9)
            box.setValue(default)
            box.setSuffix(" nm²" if name == "孤岛面积" else " nm")
            box.setMinimumWidth(105)
            box.valueChanged.connect(self._dirty)
            rules.addWidget(box, 1)
            self.inputs.append(box)
        self.run = QPushButton("重新检查")
        self.run.setObjectName("run")
        self.run.clicked.connect(self.refresh)
        rules.addWidget(self.run)
        main.addLayout(rules)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setToolTip("像素步长为晶圆侧每个像素的边长。\n"
                                "亮区面积占比为全视场内亮像素数与总像素数之比。")
        main.addWidget(self.summary)
        body = QHBoxLayout()
        self.view = Map()
        body.addWidget(self.view, 1)
        right = QVBoxLayout()
        self.status = QLabel()
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.table = QTableWidget(0, 5)
        self.table.setMinimumWidth(460)
        self.table.setHorizontalHeaderLabels(["项目", "X (nm)", "Y (nm)", "实测值", "单位"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.currentCellChanged.connect(self.locate)
        self.table.cellClicked.connect(self.locate)
        self.view.picked.connect(self.select)
        right.addWidget(self.table, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(44)
        right.addWidget(self.detail)
        body.addLayout(right, 1)
        main.addLayout(body, 1)
        hint = QLabel("仅作栅格近似初筛，非工业 DRC 规则，不能用于流片签核。线宽和净间距取横纵连续像素长度，"
                      "斜边与圆角可能误报，斜向间隙和亚像素结构可能漏检。\n"
                      "亮区按四连通计面积，周长含孔洞及视场截边。低于阈值时提示，触边始终标记。"
                      "裁切按原始图元和位图亮区包围盒判断。每类最多列 100 处。")
        hint.setWordWrap(True)
        main.addWidget(hint)
        foot = QHBoxLayout()
        foot.addWidget(QLabel("青色为亮区　橙圈为热区　＋Y 向上　点击热区或表格可放大 4 倍"), 1)
        home = QPushButton("全图")
        home.clicked.connect(self.home)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        foot.addWidget(home)
        foot.addWidget(close)
        main.addLayout(foot)
        self.refresh()

    def _dirty(self):
        self.status.setText("阈值已修改，当前仍显示上次结果。请点击「重新检查」。")

    def refresh(self):
        result = analyze(self.config, *(box.value() for box in self.inputs))
        self.view.load(result)
        self.summary.setText(
            f"像素步长 {result['pitch']:.5g} nm　亮区 {result['components']} 个　"
            f"面积 {result['area']:.7g} nm²　亮区面积占比 {result['mask'].mean():.2%}　"
            f"周长 {result['perimeter']:.7g} nm\n"
            f"最小线宽（CD） {_nm(result['width'])} nm　最小净间距（Space） {_nm(result['gap'])} nm　"
            f"边界净距 {_nm(result['margin'])} nm")
        counts = result["counts"]
        alerts = "　".join(f"{_site_label(key)} {num}" for key, num in counts.items() if num)
        self.status.setText("热区分布　" + alerts if alerts else "当前阈值下未检出热区")
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.view.sites))
        for i, site in enumerate(self.view.sites):
            short = _site_label(site.kind)
            term = _site_label(site.kind, full=True)
            for j, text in enumerate((short, _nm(site.x), _nm(site.y), _nm(site.value), site.unit)):
                cell = QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                cell.setToolTip(f"{term}\n{site.detail}")
                if j == 0 and site.kind != "亮区":
                    cell.setForeground(QColor("#a34411"))
                self.table.setItem(i, j, cell)
        self.home()

    def home(self):
        self.table.setCurrentCell(-1, -1)
        self.view.focus_site(-1)
        self.detail.setText("空版图，未采到亮像素。" if not self.view.sites else
                            "相邻同类告警合并定位。普通亮区列出面积，点击可查看包围盒。")

    def select(self, row):
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))
        self.locate(row)

    def locate(self, row, *_):
        if 0 <= row < len(self.view.sites):
            site = self.view.sites[row]
            self.view.focus_site(row)
            term = _site_label(site.kind, full=True)
            self.detail.setText(f"{term}　({_nm(site.x)}, {_nm(site.y)}) nm　{site.detail}")


def show_drc(parent, c):
    """检查 CAD 当前配置快照，不回写图形与阈值。"""
    try:
        dialog = Dialog(parent, c)
    except (ValueError, TypeError, OverflowError) as error:
        QMessageBox.warning(parent, "版图无法计量", str(error))
        return
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()
