"""GDSII 与晶圆侧 layout 的离线转换。

导入将所选单元内的选定层展平为正图形，保留多边形，不保留层次、
属性或文字。导出为单层，椭圆离散化，墨迹按位图原生网格生成矩形后裁窗。
倍率为 GDS 物理尺寸 / 晶圆尺寸。所有内部长度以 nm 计。
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import multiprocessing
from time import perf_counter

import gdstk
import numpy as np
from PySide6.QtCore import Qt, QIODevice, QSaveFile, QTimer
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
    QVBoxLayout, QProgressBar, QCheckBox,
)

import litho.core.config as config
import litho.imaging.layout as layout
import litho.imaging.sampling as sampling

from litho.cad.gds_worker import (MAX_SHAPES, MAX_POINTS, PRECISION, _clip, import_config, read_library, run_worker)


# 旧窗口保留原有处理方式：整版 CAD 拦截欠采样，普通导入仅提示。
LEGACY_SIZE_NM = 4096


def exposure_grid(c, size):
    """返回曝光网格和提示，不修改原配置。"""
    if size > config.MAX_SIZE_NM:
        return None, f"选区过大，晶圆侧最长边须 ≤ {config.MAX_SIZE_NM} nm。"
    n = int(c.get("n", 256))
    need = sampling.required_grid(c, size)
    if need is None or (n < need and size <= LEGACY_SIZE_NM):
        return None, sampling.grid_hint(c, size)
    if n < need:
        return need, f"为满足光学带宽，导入时自动将网格从 {n}² 提升至 {need}²。"
    return n, ""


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
    if c.get("pattern", "HV") == "custom":
        # 先还原原生像素边界，避免粗曝光网格漏掉细笔迹。导出时再由 _clip 裁窗。
        data = c.get("layout")
        layer = data.get("ink") if isinstance(data, dict) else None
        axis, size = layout.grid(layer) if isinstance(layer, dict) else (np.empty(0), 0)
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
    vertices = 0
    for count, part in enumerate(_clip(_geometry(c), size, limit=False), 1):
        vertices += part.size
        if count > MAX_SHAPES or vertices > MAX_POINTS:
            raise ValueError("导出几何超过 2 万图元或 50 万顶点，请缩小范围或保存为项目配置。")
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
        self.library = self.process = self.pipe = None
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self._poll)
        self.result_config = None
        self.setWindowTitle("计算光刻研究工具 · GDSII 版图导入与导出")
        self.setMinimumSize(830, 640)
        self.setStyleSheet("""
            QDialog {background:#f3f8fc}
            QWidget {color:#153452; font-size:14px}
            QPushButton,QComboBox,QSpinBox,QDoubleSpinBox,QListWidget {
                background:white; padding:5px; border:1px solid #bfd6e3; border-radius:4px}
            QPushButton:hover {background:#d9f6f6}
            QPushButton#apply:enabled {background:#007c85; color:white}
            QListWidget::item:selected {background:#cdeae8;color:#13494e}
            QWidget:disabled {color:#7894a6}
            QLabel#title {font-weight:bold; font-size:19px}
        """)
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        root.addLayout(body)
        form = QFormLayout()
        body.addLayout(form)
        self.load = load = QPushButton("打开 GDSII 文件…")
        load.clicked.connect(self._open)
        form.addRow(load)
        self.cell = QComboBox()
        self.cell.setMinimumWidth(210)
        if hasattr(self.cell.view(), "setUniformItemSizes"):
            self.cell.view().setUniformItemSizes(True)
        self.cell.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cell.setToolTip("从所选源单元（Cell）提取图形，列表中的顶层单元（Top Cell）排在前面。")
        form.addRow("源单元（Cell）", self.cell)
        self.layers = QListWidget()
        self.layers.setFixedHeight(90)
        self.layers.setUniformItemSizes(True)
        self.layers.setToolTip("每行按图层（Layer）/ 数据类型（Datatype）列出。勾选多项时，导入图形取并集。")
        form.addRow("图层 / 数据类型", self.layers)
        choose = QHBoxLayout()
        all_layers, selected = QPushButton("全选"), QPushButton("只选当前层")
        all_layers.clicked.connect(lambda: self._select(False))
        selected.clicked.connect(lambda: self._select(True))
        choose.addWidget(all_layers)
        choose.addWidget(selected)
        form.addRow("", choose)
        self.x, self.y = _length(0), _length(0)
        form.addRow("GDS 中心 X (nm)", self.x)
        form.addRow("GDS 中心 Y (nm)", self.y)
        center = QPushButton("定位单元中心")
        center.clicked.connect(self._center)
        first = QPushButton("定位首个图形")
        first.setToolTip("移到已选图层中首个图形的包围盒中心")
        first.clicked.connect(lambda: self._preview(locate="first"))
        jump = QHBoxLayout()
        jump.addWidget(center)
        jump.addWidget(first)
        form.addRow(jump)
        self.size = _length(c.get("size", 256), 32, config.MAX_SIZE_NM)
        self.size.setDecimals(3)
        self.mag = _length(1, .000001, 1e6)
        form.addRow("晶圆裁窗边长 (nm)", self.size)
        self.size.setToolTip("裁窗（ROI）在晶圆侧的边长。中心 X、Y 使用 GDS 源文件坐标。")
        self.mag.setToolTip("倍率 = GDS 尺寸 ÷ 晶圆尺寸。晶圆侧文件填 1，四倍掩模填 4。只换算输入输出尺寸，不改变物镜设置。")
        form.addRow("倍率 GDS / 晶圆", self.mag)
        self.mode = QComboBox()
        self.mode.addItems(["矢量 · 逐个编辑", "栅格 · 按曝光网格采样"])
        self.mode.currentIndexChanged.connect(self._invalidate)
        form.addRow("导入方式", self.mode)
        self.extent = QLabel()
        self.extent.setWordWrap(True)
        self.extent.setToolTip("像素步长为晶圆裁窗边长除以每边的采样点数。")
        form.addRow(self.extent)
        self.refresh = QPushButton("预览裁窗")
        self.refresh.clicked.connect(self._preview)
        form.addRow(self.refresh)
        self.source_controls = (self.cell, self.layers, selected, all_layers, self.x, self.y,
                                center, first, self.size, self.mode, self.refresh)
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
        self.view.setWordWrap(True)
        self.view.setStyleSheet("background:#11283e; color:#a9ece7")
        right.addWidget(self.view, 0, Qt.AlignCenter)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(5)
        right.addWidget(self.progress)
        self.stop = QPushButton("取消读取并关闭源文件")
        self.stop.clicked.connect(lambda: self._reset("已取消，当前 CAD 版图未更改。"))
        right.addWidget(self.stop)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.title.setTextFormat(Qt.PlainText)
        self.status.setMaximumWidth(390)
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(40)
        right.addWidget(self.status)
        self.keep_reference = QCheckBox("保留优化前的目标做复测（默认导入为独立新版图）")
        self.keep_reference.setVisible(bool(c.get("mask_reference")))
        right.addWidget(self.keep_reference)
        note = QLabel("仅导入裁窗内的图形。多层取并集，忽略文字和属性。矢量模式最多 2 万图元、50 万顶点。"
                      "密集图形可选栅格模式，细于网格的结构可能丢失。\n"
                      "导出使用打开窗口前的 CAD 版图，按倍率放大并写入单层，精度 0.001 nm。")
        note.setWordWrap(True)
        root.addWidget(note)
        bottom = QHBoxLayout()
        root.addLayout(bottom)
        self.layer, self.datatype = QSpinBox(), QSpinBox()
        for label, box in (("输出图层（Layer）", self.layer), ("数据类型（Datatype）", self.datatype)):
            box.setRange(0, 65535)
            bottom.addWidget(QLabel(label))
            bottom.addWidget(box)
        self.layer.setValue(1)
        self.save = save = QPushButton("导出当前版图…")
        save.clicked.connect(self._save)
        bottom.addWidget(save)
        bottom.addStretch()
        self.apply = QPushButton("应用导入")
        self.apply.setObjectName("apply")
        self.apply.clicked.connect(self._apply)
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

    def _apply(self):
        if self.result_config is None:
            return
        ref = self.c.get("mask_reference")
        if self.keep_reference.isChecked() and ref:
            size = self.result_config["size"]
            for key, label in (("ink", "原目标"), ("sraf", "亚分辨率辅助图形（SRAF）层")):
                layer = ref.get(key)
                if layer is None:
                    continue
                try:
                    span = layout.ink_span(layer)
                except (ValueError, TypeError, AttributeError) as exc:
                    QMessageBox.warning(self, "无法保留复测层", f"{label}数据无效，请取消保留。\n{exc}")
                    return
                if span > size:
                    QMessageBox.warning(self, "无法保留复测层",
                                        f"{label}超出当前裁窗，请扩大窗口或取消保留复测层。")
                    return
            self.result_config["mask_reference"] = ref
        self.accept()

    def _invalidate(self):
        size = self.size.value()
        self.n, hint = exposure_grid(self.c, size)
        if self.n is None and size <= LEGACY_SIZE_NM:
            self.n = int(self.c.get("n", 256))
        text = f"GDS 裁窗边长 {size*self.mag.value():.9g} nm"
        if self.n is not None:
            text += f"   ·   晶圆网格 {self.n}²，像素步长 {size/self.n:.4g} nm/格"
        self.extent.setText(text + ("\n" + hint if hint else ""))
        if self.library is not None:
            self.result_config = None
            self.apply.setEnabled(False)
            self.view.setText("参数已更改，请预览裁窗")
            self.status.clear()

    def _select(self, only_current):
        current = max(0, self.layers.currentRow())
        self.layers.blockSignals(True)
        for i in range(self.layers.count()):
            self.layers.item(i).setCheckState(
                Qt.Checked if not only_current or i == current else Qt.Unchecked)
        self.layers.blockSignals(False)
        self._invalidate()

    def _busy(self, busy, message=""):
        self.busy = busy
        for widget in self.source_controls:
            widget.setEnabled(not busy and self.library is not None)
        self.mag.setEnabled(not busy)
        self.load.setEnabled(not busy)
        self.save.setEnabled(not busy)
        self.stop.setVisible(busy)
        self.progress.setVisible(busy)
        if busy:
            self.result_config = None
            self.apply.setEnabled(False)
            self.view.setText(message)
            self.status.setText("读取在本机后台进行，可随时取消。")

    def _release(self):
        self.timer.stop()
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        proc, self.process = self.process, None
        if proc is not None and proc.pid:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=.4)
            if not proc.is_alive():
                proc.close()
        self.library = None

    def done(self, result):
        self._release()
        self.busy = False
        super().done(result)

    def _reset(self, message):
        self._release()
        self.result_config = None
        self.apply.setEnabled(False)
        self.cell.clear()
        self.layers.clear()
        self.title.setText("当前版图")
        self.title.setToolTip("")
        self._busy(False)
        self._preview()
        self.status.setText(message)

    def load_file(self, path):
        self._release()
        self.path = Path(path)
        self.started = perf_counter()
        self._busy(True, "正在读取 GDSII 文件…")
        try:
            self.file_size = self.path.stat().st_size
            ctx = multiprocessing.get_context("spawn")
            self.pipe, writer = ctx.Pipe()
            self.process = ctx.Process(target=run_worker, args=(writer, str(self.path)), daemon=True)
            try:
                self.process.start()
            finally:
                writer.close()
            self.timer.start()
        except Exception as exc:
            self._reset(f"读取失败 · {exc}")

    def _ready(self, info):
        names, top_count, specs = info
        self.library = names
        title = self.title.fontMetrics().elidedText(self.path.name, Qt.ElideMiddle, 240)
        self.title.setText(f"{title}   ·   {self.file_size/1024**2:.1f} MiB")
        self.title.setToolTip(f"{self.path}\n{len(names):,} 个单元 · {len(specs):,} 个图层 / 数据类型")
        self.cell.clear()
        self.cell.addItems([name + ("  · 顶层" if i < top_count else "")
                            for i, name in enumerate(names)])
        self.layers.blockSignals(True)
        self.layers.clear()
        for layer, dtype in specs:
            item = QListWidgetItem(f"{layer} / {dtype}", self.layers)
            item.setData(Qt.UserRole, (layer, dtype))
            item.setCheckState(Qt.Checked)
        self.layers.setCurrentRow(0)
        self.layers.blockSignals(False)
        self.x.setValue(0)
        self.y.setValue(0)
        self._preview(initial=True)

    def _poll(self):
        try:
            while self.pipe and self.pipe.poll():
                kind, data = self.pipe.recv()
                if kind == "progress":
                    self.view.setText(data)
                elif kind == "ready":
                    self._ready(data)
                elif kind == "preview":
                    self._display(*data)
                elif kind == "error":
                    self._error(data)
                else:
                    self._reset(f"读取失败 · {data}")
                    return
            if self.process and not self.process.is_alive() and not self.pipe.poll():
                self._reset("读取进程已退出，请检查 GDS 文件与可用内存。")
        except (EOFError, OSError):
            self._reset("读取进程意外结束，请检查 GDS 文件与可用内存。")
        except Exception as exc:
            self._reset(f"预览失败 · {exc}")

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开版图", "", "GDSII (*.gds *.gdsii *.str)")
        if path:
            self.load_file(path)

    def _center(self):
        self._preview(locate="cell")

    def _error(self, message):
        self._busy(False)
        self.view.setText("无可用预览")
        self.status.setText(message)

    def _preview(self, checked=False, *, locate=None, initial=False):
        self._invalidate()
        try:
            if self.library is None:
                a = layout.raster(self.c).astype(bool)
                self._display(None, self.c, np.packbits(a).tobytes(), float(a.mean()))
                return
            if self.n is None:
                self._error(sampling.grid_hint(self.c, self.size.value()))
                return
            if not initial:
                self.started = perf_counter()
            items = (self.layers.item(i) for i in range(self.layers.count()))
            specs = [tuple(it.data(Qt.UserRole)) for it in items if it.checkState() == Qt.Checked]
            args = (self.library[self.cell.currentIndex()], specs, (self.x.value(), self.y.value()),
                    self.size.value(), self.mag.value(), self.n, bool(self.mode.currentIndex()), locate)
            self._busy(True, "正在生成预览…")
            self.pipe.send(args)
        except Exception as exc:
            self._error(str(exc))

    def _display(self, center, cfg, packed, fraction):
        self._busy(False)
        if center is not None:
            self.x.setValue(center[0])
            self.y.setValue(center[1])
        n = int(cfg.get("n", 256))
        bits = np.unpackbits(np.frombuffer(packed, np.uint8), count=n*n).reshape(n, n)
        bits = np.ascontiguousarray(bits[::-1])
        image = QImage(bits.data, n, n, n, QImage.Format_Indexed8).copy()
        image.setColorTable([QColor("#11283e").rgb(), QColor("#51dbc3").rgb()])
        self.view.setPixmap(QPixmap.fromImage(image).scaled(self.view.size(), Qt.KeepAspectRatio))
        text = f"{n} × {n}   ·   {cfg.get('size', 256):.9g} nm   ·   亮区面积占比 {fraction:.2%}"
        if center is not None:
            data = cfg["layout"]
            label = "栅格墨迹" if "ink" in data else f"{len(data['shapes']):,} 个矢量图元"
            text += f"\n{label}   ·   用时 {perf_counter()-self.started:.2f} 秒"
            self.result_config = dict(self.c, **cfg)
            self.result_config.pop("mask_reference", None)
            self.apply.setEnabled(True)
        if not fraction:
            text += "\n无透光采样点，请检查图形尺寸与网格。"
        hint = sampling.grid_hint(self.result_config if center is not None else self.c)
        if hint:
            text += "\n" + hint
        self.status.setText(text)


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
