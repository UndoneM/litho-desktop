"""照明瞳编辑器。屏幕向上为 +Y，导入图片按视觉朝向转换。"""
from copy import deepcopy
import math
import numpy as np
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter, QImage, QKeySequence
from PySide6.QtWidgets import (
    QWidget, QDialog, QDialogButtonBox, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QScrollArea, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton, QFileDialog, QMessageBox)
import litho.core.config as config
import litho.optimization.illumination_solve as illumination_solve
import litho.imaging.source as source
import litho.ui.imaging.pupil_view as pupil_view
from litho.ui.imaging.nxe_gallery import Gallery, DISCLAIMER


def load_points(path, resolution):
    if path.lower().endswith(".csv"):
        return source.read_csv(path)
    im = QImage(path)
    if im.isNull() or im.width() != im.height():
        raise ValueError("需要可读取的正方形图片")
    n = min(im.width(), resolution)
    im = im.scaled(n, n, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    im = im.convertToFormat(QImage.Format_RGBA8888_Premultiplied)
    rgba = np.frombuffer(im.constBits(), np.uint8).reshape(n, n, 4)
    return source.from_array(rgba[::-1, :, :3] @ [.2126, .7152, .0722] / 255)


class Pupil(QWidget):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setMinimumSize(240, 240)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.last = None

    def scale(self):
        return min(self.width(), self.height()) * pupil_view.RADIUS / pupil_view.SIDE

    def paintEvent(self, event):
        side = min(self.width(), self.height())
        rect = QRectF((self.width()-side)/2, (self.height()-side)/2, side, side)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(rect, self.image)

    def mousePressEvent(self, e):
        if e.button() in (Qt.LeftButton, Qt.RightButton):
            self.editor.remember()
            self.last = None
            self.stroke(e)

    def mouseReleaseEvent(self, e):
        self.last = None

    def mouseMoveEvent(self, e):
        self.stroke(e)

    def stroke(self, e):
        s = self.scale()
        pos = np.array([(e.position().x()-self.width()/2)/s,
                        (self.height()/2-e.position().y())/s])
        d = self.editor
        d.coord.setText(f"σx {pos[0]:+.4f}    σy {pos[1]:+.4f}")
        if not e.buttons() & (Qt.LeftButton | Qt.RightButton):
            return
        erase = bool(e.buttons() & Qt.RightButton)
        r = d.brush.value()
        start = pos if self.last is None else self.last
        steps = max(1, math.ceil(np.linalg.norm(pos-start)/r*1.6))
        a = d.points
        for xy in np.linspace(start, pos, steps+1)[1:]:
            if xy @ xy > 1:
                continue
            dist = np.sum((a[:, :2]-xy)**2, axis=1)
            if erase:
                a = a[dist > r*r]
            elif len(a) and dist.min() <= r*r:
                a[dist.argmin(), 2] = d.weight.value()
            else:
                a = np.vstack((a, [*xy, d.weight.value()]))
        self.last = pos
        d.replace(a)


class Editor(QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.base = deepcopy(c)
        self.original = {}
        self.history = []
        self.points = np.empty((0, 3))
        self.setWindowTitle("计算光刻研究工具 · 照明瞳编辑器")
        self.resize(890, 650)
        root = QVBoxLayout(self)
        row = QHBoxLayout()
        root.addLayout(row, 1)
        left = QVBoxLayout()
        row.addLayout(left, 1)
        self.canvas = Pupil(self)
        left.addWidget(self.canvas, 1)
        self.coord = QLabel("σx    —       σy    —")
        left.addWidget(self.coord)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(3*self.status.fontMetrics().lineSpacing()+4)
        left.addWidget(self.status)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        controls = QWidget()
        panel = QVBoxLayout(controls)
        panel.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(controls)
        row.addWidget(scroll)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        panel.addLayout(form)
        self.mode = QComboBox()
        self.mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        terms = {"disk": "Conventional", "ring": "Annular", "x": "Dipole", "y": "Dipole",
                 "quad": "Quadrupole", "quad45": "Quadrupole"}
        for key, name in source.MODES.items():
            self.mode.addItem(name, key)
            if key in terms:
                self.mode.setItemData(self.mode.count()-1, f"{name}（{terms[key]}）", Qt.ToolTipRole)
        self.mode.setCurrentIndex(self.mode.findData(c.get("source", "disk")))
        form.addRow("照明类型", self.mode)
        self.form = form
        self.inputs = {}
        tips = {
            "outer": "外半径以瞳半径为单位。\n圆盘照明中，σ 为部分相干因子（Partial Coherence Factor）。",
            "pole": "极心距是瞳心到单个光斑中心的距离。在双极照明中，它等于两极中心间距的一半。",
            "radius": "光斑半径（Pole Radius）从单个光斑中心量到该光斑的边缘。",
        }
        for key, label in zip(source.DEFAULTS, ["外半径 σ", "内半径 σ", "极心距 σ", "光斑半径 σ", "目标点数"]):
            box = QSpinBox() if key == "source_count" else QDoubleSpinBox()
            if key == "source_count":
                limits = next(field[3:] for _, fields in config.groups
                              for field in fields if field[0] == key)
                box.setRange(*limits)
            else:
                box.setDecimals(15)
                box.setRange(0, 1)
                box.setSingleStep(.01)
            value = source._number(c, key)
            box.setValue(value)
            self.original[key] = (box.value(), box.value() if key == "source_count" else value)
            self.inputs[key] = box
            form.addRow(label, box)
            if key in tips:
                form.labelForField(box).setToolTip(tips[key])
                box.setToolTip(tips[key])
            box.valueChanged.connect(self.refresh)
        self.custom = deepcopy(c.get("source_points", []))
        self.mode.currentIndexChanged.connect(self.refresh)

        def button(title, callback, layout=panel):
            b = QPushButton(title)
            b.setAutoDefault(False)
            b.clicked.connect(callback)
            layout.addWidget(b)
            return b

        self.gallery_btn = button("3400B 参考照明图谱…", self.choose_reference)
        self.gallery_btn.setToolTip(DISCLAIMER)
        panel.insertWidget(0, self.gallery_btn)
        self.kind = QComboBox()
        self.kind.addItems(["常规", "环形", "低 σ", "双极 X", "双极 Y", "轴向四极", "对角四极"])
        self.kind.addItem("全瞳方格 253 点", "grid")
        form.addRow("复眼形状", self.kind)
        button("载入复眼预设", self.preset)
        tools = QFormLayout()
        tools.setRowWrapPolicy(QFormLayout.WrapLongRows)
        panel.addLayout(tools)
        self.weight = QDoubleSpinBox()
        self.weight.setDecimals(6)
        self.weight.setRange(.000001, 1e9)
        self.weight.setValue(1)
        self.brush = QDoubleSpinBox()
        self.brush.setRange(.01, .5)
        self.brush.setSingleStep(.01)
        self.brush.setValue(.05)
        tools.addRow("写入相对强度", self.weight)
        tools.addRow("选点 / 擦除半径 σ", self.brush)
        self.res = QSpinBox()
        self.res.setRange(1, 256)
        self.res.setValue(33)
        tools.addRow("导入图像最大边长（像素）", self.res)
        button("导入 CSV 或正方形图片…", self.import_file)
        actions = QHBoxLayout()
        panel.addLayout(actions)
        self.undo_btn = button("撤销", self.undo, actions)
        self.undo_btn.setShortcut(QKeySequence.Undo)
        self.undo_btn.setEnabled(False)
        button("清空", self.clear, actions)
        button("导出点集…", self.export)
        panel.addStretch()
        scroll.setFixedWidth(330)
        note = QLabel("左键添加或改写最近点，右键擦除，可拖动。绘制会转为自定义。颜色表示归一化权重，虚线圈 σ = 0.5，外圈 σ = 1。\n"
                      "CSV 每行 x,y,w。图片取亮度乘透明度，顶部为 +Y，裁去瞳外。复眼为 253 个候选方向，非设备实测。\n"
                      "连续源按对称性调整点数，重叠极区强度相加。请加密采样检查收敛。自定义逐点计算，点多会增加耗时与内存。")
        note.setWordWrap(True)
        root.addWidget(note)
        buttons = QDialogButtonBox()
        self.ok = buttons.addButton("应用", QDialogButtonBox.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.refresh()

    def choose_reference(self):
        gallery = Gallery(self, self.mode.currentData())
        if gallery.exec() == QDialog.Accepted:
            self.mode.setCurrentIndex(self.mode.findData(gallery.selected_mode()))
        gallery.deleteLater()

    def config(self):
        values = {k: self.original[k][1] if b.value() == self.original[k][0] else b.value()
                  for k, b in self.inputs.items()}
        return {**self.base, **values,
                "source": self.mode.currentData(), "source_points": self.custom}

    def refresh(self):
        mode = self.mode.currentData()
        self.mode.setToolTip(self.mode.currentData(Qt.ToolTipRole) or self.mode.currentText())
        active = {"outer": ("ring", "disk"), "inner": ("ring",)}
        for key, box in self.inputs.items():
            if key == "source_count":
                box.setEnabled(mode not in ("custom", "point"))
            else:
                box.setEnabled(mode in active.get(key, ("x", "y", "quad", "quad45")))
                self.form.setRowVisible(box, mode not in source.NXE_MODES)
        try:
            if mode == "custom":
                self.points = source._checked(self.custom)
            else:
                self.points = source.samples(self.config())
                self.points[:, 2] /= self.points[:, 2].max()
            displayed = pupil_view.directions(self.points)
            basis = None if mode in source.NXE_MODES else pupil_view.editor_basis(displayed)
            peak = displayed[:, 2].max()
            self.canvas.image = pupil_view.pupil(displayed, peak, basis)
            guide = DISCLAIMER + "<br>" if mode in source.NXE_MODES else ""
            if basis is not None:
                label = ("复眼参考 253 点 · σ = 0.2–0.9" if pupil_view.facet_subset(basis)
                         else "全瞳方格 253 点 · σ ≤ 1")
                guide = f"{label} · 蓝灰为未点亮<br>"
            self.status.setText(f"{guide}点亮 {len(displayed)} 个方向 · 峰值 {peak:.3%}<br>"
                                f"归一化权重　{pupil_view.legend(peak)}")
            self.ok.setEnabled(True)
        except ValueError as exc:
            self.points = np.empty((0, 3))
            self.canvas.image = pupil_view.pupil(self.points, 0)
            self.status.setText(str(exc))
            self.ok.setEnabled(False)
        self.canvas.update()

    def remember(self):
        self.history.append((self.mode.currentIndex(), self.custom))
        self.history = self.history[-20:]
        self.undo_btn.setEnabled(True)

    def replace(self, points):
        self.custom = points.tolist()
        if self.mode.currentData() == "custom":
            self.refresh()
        else:
            self.mode.setCurrentIndex(self.mode.findData("custom"))

    def undo(self):
        if self.history:
            index, self.custom = self.history.pop()
            self.mode.setCurrentIndex(index)
            self.refresh()
            self.undo_btn.setEnabled(bool(self.history))

    def preset(self):
        self.remember()
        if self.kind.currentData() == "grid":
            xy = illumination_solve.basis("grid")
            self.replace(np.column_stack((xy, np.ones(len(xy)))))
        else:
            self.replace(source.facets(self.kind.currentText()))

    def clear(self):
        self.remember()
        self.replace(np.empty((0, 3)))

    def import_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入照明瞳", "", "点集或图片 (*.csv *.png *.jpg *.bmp)")
        if path:
            try:
                points = load_points(path, self.res.value())
            except (OSError, ValueError, source.csv.Error) as exc:
                QMessageBox.warning(self, "无法导入", str(exc))
                return
            self.remember()
            self.replace(points)

    def export(self):
        if not len(self.points):
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出相对强度", "source.csv", "CSV (*.csv)")
        if path:
            try:
                np.savetxt(path, self.points, delimiter=",", header="x,y,w", comments="")
            except OSError as exc:
                QMessageBox.warning(self, "无法导出", str(exc))


def edit(parent, c):
    dialog = Editor(parent, c)
    return dialog.config() if dialog.exec() == QDialog.Accepted else None

