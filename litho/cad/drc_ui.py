"""CAD 只读栅格与矢量计量。所有距离为晶圆侧 nm，数组第 0 行在视场下方。"""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QGridLayout, QSizePolicy,
    QDialog, QDoubleSpinBox, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from litho.cad.mrc import Rules, check_layout, export_report


def analyze(c, width=10., gap=10., island=100., margin=5., **options):
    """保留原 CAD 调用方式，新增规则用命名参数传入。"""
    return check_layout(c, Rules(width, gap, island, margin, **options))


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
        self.setWindowTitle("计算光刻研究工具 · 制造规则检查（MRC / DRC）研究初筛")
        self.resize(1140, 760)
        self.setStyleSheet("""
            QDialog { background:#f4f9fc; }
            QLabel, QComboBox, QDoubleSpinBox, QPushButton, QTableWidget { color:#153452; font-size:14px; }
            QDoubleSpinBox, QPushButton, QTableWidget { background:white; border:1px solid #bfd5e3; }
            QDoubleSpinBox, QPushButton { padding:5px; border-radius:4px; }
            QPushButton:hover, QPushButton#run { background:#007d82; color:white; }
            QHeaderView::section { background:#dcecf4; color:#153452; padding:6px; border:none; }
            QTableWidget { selection-background-color:#c1f2ef; selection-color:#133657; }
        """)
        main = QVBoxLayout(self)
        main.setContentsMargins(18, 16, 18, 16)
        main.setSpacing(8)
        rules = QGridLayout()
        self.inputs = []
        self.fields = {}
        defaults = Rules()
        for i, (key, name, tip) in enumerate((
            ("width", "最小线宽", "最小线宽（CD）取亮区水平或垂直最短弦。另查原始矩形短边和椭圆短轴。"),
            ("gap", "最小净间距", "最小净间距（Space）取两侧都有亮区的水平或垂直暗段。另查原始矩形间的正间隙。"),
            ("island", "孤岛面积", "低于阈值的四连通亮区，含触边部分。"),
            ("margin", "边界净距", "从亮像素外沿量到视场边界。零也提示触边。"),
            ("hole", "孔洞面积", "与视场外不连通的八连通暗区，面积小于阈值时提示。"),
            ("burr", "毛刺尺度", "方形开运算的核边长向上取整到像素。细桥和斜边也可能命中。"),
            ("notch", "缺口宽度", "外部暗区中两端属于同一亮区的水平或垂直窄段。"),
            ("edge", "矢量短边", "矩形、三角形和多边形原始边长，未做并集。"),
            ("angle", "最小夹角", "原始矢量夹角和栅格轮廓近似夹角，均取较小一侧。"),
            ("radius", "圆角半径", "栅格三点外接圆估计，另查矢量椭圆最小曲率半径。"),
            ("grid", "制造格距", "以视场中心为原点，检查轮廓拐点、原始顶点与椭圆轴端。"),
        )):
            label = QLabel(name)
            label.setToolTip(tip)
            row, col = divmod(i, 4)
            rules.addWidget(label, row, col*2)
            box = QDoubleSpinBox()
            box.setToolTip(tip)
            box.setDecimals(4)
            box.setRange(0, 180 if key == "angle" else 1e9)
            box.setValue(getattr(defaults, key))
            box.setSuffix(" °" if key == "angle" else " nm²" if key in ("island", "hole") else " nm")
            box.setMinimumWidth(105)
            box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            box.valueChanged.connect(self._dirty)
            rules.addWidget(box, row, col*2+1)
            rules.setColumnStretch(col*2+1, 1)
            self.fields[key] = box
            self.inputs.append(box)
        self.run = QPushButton("重新检查")
        self.run.setObjectName("run")
        self.run.clicked.connect(self.refresh)
        rules.addWidget(self.run, 2, 6, 1, 2)
        main.addLayout(rules)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        main.addWidget(self.summary)
        body = QHBoxLayout()
        self.view = Map()
        body.addWidget(self.view, 1)
        right = QVBoxLayout()
        tools = QHBoxLayout()
        self.filter = QComboBox()
        self.filter.setToolTip("按规则筛选表格和地图。可单独导出所选规则。")
        self.filter.currentIndexChanged.connect(self._filter)
        tools.addWidget(self.filter, 1)
        self.export_one = QPushButton("导出本项…")
        self.export_one.clicked.connect(lambda: self._export(self.filter.currentData()))
        tools.addWidget(self.export_one)
        self.export = QPushButton("导出全部…")
        self.export.clicked.connect(lambda: self._export())
        tools.addWidget(self.export)
        right.addLayout(tools)
        self.status = QLabel()
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.table = QTableWidget(0, 6)
        self.table.setMinimumWidth(500)
        self.table.setHorizontalHeaderLabels(["项目", "X (nm)", "Y (nm)", "实测值", "单位", "来源"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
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
        hint = QLabel("晶圆侧有限视场 · 研究初筛，不能用于制造签核。零关闭阈值，触边、裁切、点接触和退化仍提示。"
                      "栅格按横纵弦量宽度和间距，斜向和亚像素结构可能漏检。角度、毛刺与圆角为近似值。"
                      "矢量按合并前的原始图元计量，位图不支持矢量规则。每类最多列出并导出 100 处，保留总数。")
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
        self.export.setEnabled(False)
        self.export_one.setEnabled(False)

    def _export(self, kind=None):
        name = f"MRC-{kind}" if kind else "MRC"
        path, fmt = QFileDialog.getSaveFileName(
            self, "计算光刻研究工具 · 导出制造规则报告", name, "JSON 报告 (*.json);;CSV 表格 (*.csv)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".csv" if "csv" in fmt else ".json"
        try:
            export_report(self.result, path, kind=kind)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "计算光刻研究工具 · 导出失败", str(error))

    def refresh(self):
        result = analyze(self.config, **{k: box.value() for k, box in self.fields.items()})
        self.result = result
        self.view.load(result)
        self.export.setEnabled(True)
        self.summary.setText(
            f"晶圆侧 · {result['input']}　像素步长 {result['pitch']:.5g} nm　亮区 {result['components']} 个　"
            f"孔洞 {result['holes']} 个　面积 {result['area']:.7g} nm²　亮区面积占比 {result['mask'].mean():.2%}　"
            f"周长 {result['perimeter']:.7g} nm\n"
            f"最小线宽（CD） {_nm(result['width'])} nm　最小净间距（Space） {_nm(result['gap'])} nm　"
            f"边界净距 {_nm(result['margin'])} nm")
        self.summary.setToolTip("\n".join(result["notes"]))
        counts = result["counts"]
        total = sum(counts.values())
        omitted = sum(result["truncated"].values())
        tail = " · ".join(result["warnings"]) or "同一点可能命中多项规则"
        self.status.setText(f"共 {total} 条告警 · 省略 {omitted} 处定位 · {tail}")
        previous = self.filter.currentData()
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem("所有规则与亮区")
        for kind, count in counts.items():
            state = result["skipped"].get(kind, f"{count} 处")
            self.filter.addItem(f"{_site_label(kind)} · {state}", kind)
        self.filter.addItem("普通亮区", "亮区")
        self.filter.setCurrentIndex(max(0, self.filter.findData(previous)))
        self.filter.blockSignals(False)
        self._filter()

    def _filter(self):
        key = self.filter.currentData()
        self.export_one.setEnabled(self.export.isEnabled() and key in self.result["counts"])
        sites = [s for s in self.result["sites"] if not key or s.kind == key]
        self.view.sites = sites
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.view.sites))
        for i, site in enumerate(self.view.sites):
            short = _site_label(site.kind)
            term = _site_label(site.kind, full=True)
            for j, text in enumerate((short, _nm(site.x), _nm(site.y), _nm(site.value), site.unit, site.source)):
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
        key = self.filter.currentData()
        if key in self.result["skipped"]:
            text = self.result["skipped"][key]
        elif key in self.result["truncated"]:
            text = f"本规则只列前 {self.result['limit']} 处，省略 {self.result['truncated'][key]} 处。"
        elif not self.result["components"] and not self.view.sites:
            text = "空版图，未采到亮像素。"
        elif not self.view.sites:
            text = "本项无定位点。"
        else:
            text = "选择规则可同步筛选地图和表格。点击一行查看位置和测量方法。"
        self.detail.setText(text)

    def select(self, row):
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))
        self.locate(row)

    def locate(self, row, *_):
        if 0 <= row < len(self.view.sites):
            site = self.view.sites[row]
            self.view.focus_site(row)
            term = _site_label(site.kind, full=True)
            self.detail.setText(f"{term} · {site.source}　({_nm(site.x)}, {_nm(site.y)}) nm　{site.detail}")


def show_drc(parent, c):
    """检查 CAD 当前配置快照，不回写图形与阈值。"""
    try:
        dialog = Dialog(parent, c)
    except (ValueError, TypeError, OverflowError) as error:
        QMessageBox.warning(parent, "计算光刻研究工具 · 版图无法计量", str(error))
        return
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()
