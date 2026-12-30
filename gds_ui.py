"""GDSII 与晶圆侧 layout 的离线转换。

导入将所选单元内的选定层展平为正图形，保留多边形，不保留层次、
属性或文字。仅面向小版图。导出为单层，椭圆离散化，墨迹按当前网格。
倍率为 GDS 物理尺寸 / 晶圆尺寸。所有内部长度以 nm 计。
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import warnings

import gdstk
import numpy as np
from PySide6.QtCore import Qt, QIODevice, QSaveFile
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
    QVBoxLayout,
)

import layout

MAX_SHAPES = 20000
MAX_POINTS = 500000
PRECISION = .001


def read_library(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("文件超过 64 MiB，请先在版图工具中裁切")
    with path.open("rb") as stream:
        if stream.read(4) != b"\x00\x06\x00\x02":
            raise ValueError("缺少 GDSII 文件头")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        lib = gdstk.read_gds(path, unit=1e-9)
    if not lib.top_level() or not lib.layers_and_datatypes():
        raise ValueError("没有可用的顶层单元或图形层")
    return lib


def _check_size(count, points):
    if count > MAX_SHAPES or points > MAX_POINTS:
        raise ValueError("图形过多，请先分割版图（限 2 万图元、50 万顶点）")


def _check_tree(cell):
    """先检查引用图及阵列规模，避免 get_polygons 无界展开。"""
    cache = {}
    active = set()

    def visit(node):
        if not isinstance(node, gdstk.Cell):
            raise ValueError("存在未解析的单元引用")
        if node.name in active or len(active) >= 64:
            raise ValueError("单元引用循环或层级超过 64")
        if node.name in cache:
            return cache[node.name]
        active.add(node.name)
        elements = node.polygons + node.paths
        count = len(elements)
        points = sum(p.size for p in elements)
        instances = 1
        for ref in node.references:
            n, v, total = visit(ref.cell)
            copies = max(1, ref.repetition.size)
            count += n * copies
            points += v * copies
            instances += total * copies
        _check_size(count, points)
        if instances > 100000:
            raise ValueError("阵列展开超过 10 万个单元实例")
        active.remove(node.name)
        cache[node.name] = count, points, instances
        return cache[node.name]

    visit(cell)


def _clip(polygons, size):
    half = size / 2
    window = gdstk.rectangle((-half, -half), (half, half))
    count = points = 0
    for polygon in polygons:
        (x0, y0), (x1, y1) = polygon.bounding_box()
        if not np.isfinite([x0, x1, y0, y1]).all():
            raise ValueError("图形坐标非有限")
        if x1 <= -half or y1 <= -half or x0 >= half or y0 >= half:
            continue
        parts = [polygon]
        if max(abs(x0), abs(x1), abs(y0), abs(y1)) > half:
            if max(abs(x0), abs(x1), abs(y0), abs(y1)) > 1e12:
                raise ValueError("图形超出裁切精度范围")
            parts = gdstk.boolean(polygon, window, "and", precision=1e-6)
        for part in parts:
            if part.size >= 3 and part.area() > 0:
                count += 1
                points += part.size
                _check_size(count, points)
                yield part


def _cad_shape(pts):
    # layout ???????????????????????
    if len(pts) == 3:
        left, right, tip = sorted(pts.tolist(), key=lambda p: (p[1], p[0]))
        if (left[1] == right[1] < tip[1] and
                abs((left[0]+right[0])/2 - tip[0]) < 1e-10):
            return [tip[0], (left[1]+tip[1])/2, right[0]-left[0], tip[1]-left[1], "triangle"]
    return {"points": pts.tolist()}


def import_config(c, cell, layers, center=(0., 0.), size=None, mag=1.):
    """center 在原 GDS 物理坐标系内，size 为返回配置的晶圆视场宽度。"""
    size = layout.number(c.get("size", 256) if size is None else size, True)
    mag = layout.number(mag, True)
    x, y = map(layout.number, center)
    specs = set(layers)
    if not specs:
        raise ValueError("请至少选择一个图层")
    _check_tree(cell)
    polygons = (p.translate(-x, -y).scale(1/mag) for p in cell.get_polygons()
                if (p.layer, p.datatype) in specs)
    shapes = []
    for part in _clip(polygons, size):
        pieces = ([part] if part.size <= 4096 else
                  part.fracture(max_points=4096, precision=PRECISION))
        for piece in pieces:
            pts = np.clip(piece.points, -size/2, size/2)
            shapes.append(_cad_shape(pts))
            _check_size(len(shapes), 0)
    if not shapes:
        raise ValueError("所选图层在裁窗内无图形，请调整单元、图层或中心")
    return dict(deepcopy(c), pattern="custom", size=size, layout={"shapes": shapes})


def _ink_rectangles(bits, size):
    # 各行连续亮段在垂直方向合并，避免逐像素创建矩形。
    step = size / len(bits)
    runs = {}
    for j in range(len(bits)+1):
        current = set()
        if j < len(bits):
            ends = np.flatnonzero(np.diff(np.r_[False, bits[j], False]))
            current = set(map(tuple, ends.reshape(-1, 2)))
        for a, b in runs.keys() - current:
            start = runs.pop((a, b))
            yield gdstk.rectangle((a*step-size/2, start*step-size/2),
                                  (b*step-size/2, j*step-size/2))
        for pair in current:
            runs.setdefault(pair, j)


def _geometry(c):
    axis, size = layout.grid(c)
    if c.get("pattern", "HV") == "custom":
        rows, ink = layout.layers(c, axis)
        if ink.any():
            yield from _ink_rectangles(ink, size)
    else:
        rows = layout.standard(c)
    for row in rows:
        if isinstance(row, dict):
            yield gdstk.Polygon(row["points"])
            continue
        x, y, w, h, kind = row
        a, b = w/2, h/2
        if kind == "ellipse":
            yield gdstk.ellipse((x, y), (a, b), tolerance=min(.005, max(a, b)/100))
        elif kind == "triangle":
            yield gdstk.Polygon([(x-a, y-b), (x+a, y-b), (x, y+b)])
        else:
            yield gdstk.rectangle((x-a, y-b), (x+a, y+b))


def write_gds(path, c, layer=1, datatype=0, mag=1.):
    """导出当前视场，以晶圆中心为 GDS 原点。先写临时文件，再原子替换。"""
    mag = layout.number(mag, True)
    _, size = layout.grid(c)
    if size*mag/2/PRECISION >= 2**31-1:
        raise ValueError("倍率或视场过大，超过 GDSII 32 位坐标范围")
    if any(int(i) != i or not 0 <= i <= 65535 for i in (layer, datatype)):
        raise ValueError("图层及数据类型应为 0 至 65535 的整数")
    lib = gdstk.Library(unit=1e-9, precision=PRECISION*1e-9)
    cell = lib.new_cell("LITHO")
    for part in _clip(_geometry(c), size):
        part.scale(mag)
        part.layer, part.datatype = int(layer), int(datatype)
        if not gdstk.Polygon(np.rint(part.points / PRECISION)).area():
            raise ValueError("图形小于 GDS 输出精度，请增大倍率")
        cell.add(part)
    if not cell.polygons:
        raise ValueError("视场内没有可导出的图形")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder) / "layout.gds"
        lib.write_gds(tmp)
        data = tmp.read_bytes()
    out = QSaveFile(str(path))
    if not out.open(QIODevice.WriteOnly) or out.write(data) != len(data) or not out.commit():
        raise OSError(out.errorString())


def _length(value, lower=-1e12, upper=1e12):
    box = QDoubleSpinBox()
    box.setDecimals(6)
    box.setRange(lower, upper)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


class GdsDialog(QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.c = deepcopy(c)
        self.library = None
        self.result_config = None
        self.setWindowTitle("计算光刻工具 · GDSII 版图导入与导出")
        self.setMinimumSize(790, 640)
        self.setStyleSheet("""
            QDialog {background:#f3f8fc}
            QWidget {color:#153452; font-size:14px}
            QPushButton,QComboBox,QSpinBox,QDoubleSpinBox,QListWidget {
                background:white; padding:5px; border:1px solid #bfd6e3; border-radius:4px}
            QPushButton:hover {background:#d9f6f6}
            QPushButton#apply:enabled {background:#007c85; color:white}
            QWidget:disabled {color:#7894a6}
            QLabel#title {font-weight:bold; font-size:19px}
        """)
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        root.addLayout(body)
        form = QFormLayout()
        body.addLayout(form)
        load = QPushButton("打开 GDSII 文件…")
        load.clicked.connect(self._open)
        form.addRow(load)
        self.cell = QComboBox()
        self.cell.setMinimumWidth(210)
        self.cell.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        form.addRow("源单元", self.cell)
        self.layers = QListWidget()
        self.layers.setMaximumHeight(142)
        form.addRow("图层 / 数据类型", self.layers)
        self.x, self.y = _length(0), _length(0)
        form.addRow("GDS 中心 X (nm)", self.x)
        form.addRow("GDS 中心 Y (nm)", self.y)
        center = QPushButton("定位到单元包围盒中心")
        center.clicked.connect(self._center)
        form.addRow(center)
        self.size = _length(c.get("size", 256), .001, 1e9)
        self.mag = _length(1, .000001, 1e6)
        form.addRow("晶圆裁窗边长 (nm)", self.size)
        form.addRow("倍率 GDS / 晶圆", self.mag)
        self.extent = QLabel()
        form.addRow(self.extent)
        self.refresh = QPushButton("预览裁窗")
        self.refresh.clicked.connect(self._preview)
        form.addRow(self.refresh)
        self.source_controls = (self.cell, self.layers, self.x, self.y, center, self.size, self.refresh)
        for widget in self.source_controls:
            widget.setEnabled(False)
        right = QVBoxLayout()
        body.addLayout(right, 1)
        self.title = QLabel("当前版图")
        self.title.setObjectName("title")
        right.addWidget(self.title)
        self.view = QLabel()
        self.view.setFixedSize(356, 356)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background:#11283e; color:#a9ece7")
        right.addWidget(self.view, 0, Qt.AlignCenter)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(40)
        right.addWidget(self.status)
        note = QLabel("导入时以 GDS 中心裁切正方形，尺寸除以倍率，替换自定义版图并更新视场。"
                      "多层取并集，忽略文字和属性。展开前按整个单元估算，限 64 MiB、2 万图元、50 万顶点。\n"
                      "导出始终使用打开对话框前的版图，以原点为中心，尺寸乘以倍率。单层输出精度 0.001 nm，"
                      "椭圆近似为多边形，位图按当前网格转换。")
        note.setWordWrap(True)
        root.addWidget(note)
        bottom = QHBoxLayout()
        root.addLayout(bottom)
        self.layer, self.datatype = QSpinBox(), QSpinBox()
        for label, box in (("输出图层", self.layer), ("数据类型", self.datatype)):
            box.setRange(0, 65535)
            bottom.addWidget(QLabel(label))
            bottom.addWidget(box)
        self.layer.setValue(1)
        save = QPushButton("导出当前版图…")
        save.clicked.connect(self._save)
        bottom.addWidget(save)
        bottom.addStretch()
        self.apply = QPushButton("应用导入")
        self.apply.setObjectName("apply")
        self.apply.clicked.connect(self.accept)
        self.apply.setEnabled(False)
        bottom.addWidget(self.apply)
        cancel = QPushButton("关闭")
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        for box in (self.x, self.y, self.size, self.mag):
            box.valueChanged.connect(self._invalidate)
        self.cell.currentIndexChanged.connect(self._invalidate)
        self.layers.itemChanged.connect(self._invalidate)
        self._invalidate()
        self._preview()

    def _invalidate(self):
        self.extent.setText(f"GDS 裁窗边长  {self.size.value()*self.mag.value():g} nm")
        if self.library is not None:
            self.result_config = None
            self.apply.setEnabled(False)
            self.view.setText("参数已更改，请预览裁窗")
            self.status.clear()

    def load_file(self, path):
        lib = read_library(path)
        self.library = lib
        self.title.setText("导入预览  ·  " + self.title.fontMetrics().elidedText(
            Path(path).name, Qt.ElideMiddle, 225))
        self.title.setToolTip(str(path))
        for widget in self.source_controls:
            widget.setEnabled(True)
        self.cell.clear()
        tops = {t.name for t in lib.top_level()}
        for cell in sorted(lib.cells, key=lambda t: (t.name not in tops, t.name)):
            self.cell.addItem(cell.name + ("  · 顶层" if cell.name in tops else ""), cell)
        self.layers.clear()
        self.layers.blockSignals(True)
        for layer, dtype in sorted(lib.layers_and_datatypes()):
            item = QListWidgetItem(f"{layer} / {dtype}", self.layers)
            item.setData(Qt.UserRole, (layer, dtype))
            item.setCheckState(Qt.Checked)
        self.layers.blockSignals(False)
        self.x.setValue(0)
        self.y.setValue(0)
        self._preview()

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开版图", "", "GDSII (*.gds *.gdsii *.str)")
        if path:
            try:
                self.load_file(path)
            except Exception as e:
                QMessageBox.warning(self, "读取失败", str(e))

    def _center(self):
        try:
            cell = self.cell.currentData()
            _check_tree(cell)
            box = cell.bounding_box()
            if box is None:
                raise ValueError("单元为空")
            x, y = np.mean(box, axis=0)
            self.x.setValue(x)
            self.y.setValue(y)
            self._preview()
        except Exception as e:
            QMessageBox.warning(self, "定位失败", str(e))

    def _preview(self):
        self._invalidate()
        try:
            cfg = self.c
            if self.library is not None:
                items = (self.layers.item(i) for i in range(self.layers.count()))
                specs = [tuple(it.data(Qt.UserRole)) for it in items if it.checkState() == Qt.Checked]
                cfg = import_config(self.c, self.cell.currentData(), specs,
                                    (self.x.value(), self.y.value()), self.size.value(), self.mag.value())
            a = layout.raster(cfg)
            bits = np.ascontiguousarray(a[::-1], dtype=np.uint8)
            n = len(bits)
            image = QImage(bits.data, n, n, n, QImage.Format_Indexed8).copy()
            image.setColorTable([QColor("#11283e").rgb(), QColor("#51dbc3").rgb()])
            self.view.setPixmap(QPixmap.fromImage(image).scaled(self.view.size(), Qt.KeepAspectRatio))
            text = f"{n} × {n}   ·   {cfg.get('size', 256):g} nm   ·   透光面积 {a.mean():.2%}"
            if not a.any():
                text += "\n无透光采样点，请检查图形尺寸与网格。"
            self.status.setText(text)
            if self.library is not None:
                self.result_config = cfg
                self.apply.setEnabled(True)
        except Exception as e:
            self.view.setText("无可用预览")
            self.status.setText(str(e))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出当前版图", "layout.gds", "GDSII (*.gds *.gdsii)")
        if path:
            if not path.lower().endswith((".gds", ".gdsii")):
                path += ".gds"
            try:
                write_gds(path, self.c, self.layer.value(), self.datatype.value(), self.mag.value())
                QMessageBox.information(self, "导出完成", f"已保存至 {path}")
            except Exception as e:
                QMessageBox.warning(self, "导出失败", str(e))


def edit(parent, c):
    dialog = GdsDialog(parent, c)
    try:
        if dialog.exec() == QDialog.Accepted:
            return dialog.result_config
    finally:
        dialog.deleteLater()
    return None
