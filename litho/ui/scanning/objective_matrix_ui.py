"""物镜灵敏度矩阵编辑器。仅在确认时生成新的 scan12c 参数。"""
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QAbstractTableModel, QModelIndex, QSignalBlocker
from PySide6.QtGui import QColor, QKeySequence, QFontDatabase

import litho.scanning.objective_matrix as om
import litho.scanning.objective_matrix_io as matrix_io


STYLE = """
QDialog#objective {background: #f1f7fb}
QDialog#objective QWidget {font-family: "Microsoft YaHei UI", "Microsoft YaHei"; font-size: 13px; color: #153858}
QDialog#objective QLabel#title {font-size: 19px; font-weight: 600}
QDialog#objective QLabel#note {color: #486984}
QDialog#objective QLabel#status {padding: 6px 12px; border-radius: 5px; font-weight: 600}
QDialog#objective QLabel#status[active="true"] {background: #d4f3ee; color: #00685e}
QDialog#objective QLabel#status[active="false"] {background: #e0eaf3; color: #415f7c}
QComboBox, QPushButton {background: white; padding: 5px 9px; border: 1px solid #b7cfde; border-radius: 4px}
QPushButton:hover, QComboBox:focus {border-color: #008e9a}
QDialog#objective QWidget:disabled {color: #859cab; background: #e5edf3}
QDialog#objective QPushButton#primary {background: #007e88; color: white; padding: 7px 22px; border: none}
QDialog#objective QPushButton#primary:hover {background: #00676f}
QTableView {background: white; alternate-background-color: #f6fafd; border: 1px solid #c9dce8;
 gridline-color: #e2edf3; selection-background-color: #007e88; selection-color: white}
QHeaderView::section {background: #e5eff6; padding: 3px; border: none;
 border-right: 1px solid #cadde9; border-bottom: 1px solid #cadde9}
"""
FILTERS = "CSV (*.csv);;TSV (*.tsv);;TXT (*.txt);;NumPy (*.npy);;MATLAB S (*.mat)"
BUILTIN, UNIFORM, GRID = range(3)


def _number(value):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("请输入有限数字，支持科学计数法。")
    return number


def _parse_block(text):
    rows = []
    for i, line in enumerate(text.strip("\r\n").splitlines(), 1):
        sep = "\t" if "\t" in line else "," if "," in line else None
        cells = line.split(sep)
        if not cells or (rows and len(cells) != len(rows[0])):
            raise ValueError(f"第 {i} 行列数不一致或为空。")
        row = []
        for j, cell in enumerate(cells, 1):
            try:
                row.append(_number(cell))
            except ValueError:
                raise ValueError(f"第 {i} 行、第 {j} 列需要有限数字。") from None
        rows.append(row)
    if not rows:
        raise ValueError("剪贴板中没有数字。")
    return np.array(rows)


class MatrixModel(QAbstractTableModel):
    """只显示当前场，编辑和复制都使用双精度原值。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.block = np.empty((0, 0))
        self.writable = False

    def show_block(self, block, writable, units):
        self.beginResetModel()
        self.block = block
        self.writable = writable
        self.units = units
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self.block.shape[0]

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self.block.shape[1]

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Vertical:
            return "Z1 · 活塞" if section == 0 else f"Z{section + 1}"
        if section >= 30:
            unit = "nm/指令"
        elif self.units == "normalized":
            unit = "nm/行程"
        else:
            unit = "nm/nm" if section % 6 < 3 else "nm/μrad"
        return f"{om.CHANNELS[section]}\n{unit}"

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self.block[index.row(), index.column()]
        if role == Qt.DisplayRole:
            return f"{value:.8g}"
        if role in (Qt.EditRole, Qt.ToolTipRole):
            return repr(float(value))
        if role == Qt.TextAlignmentRole:
            return Qt.AlignRight | Qt.AlignVCenter
        if role == Qt.ForegroundRole:
            if index.row() == 0 or value == 0:
                return QColor("#8297a8")
            if index.column() >= 30:
                return QColor("#00756e")

    def flags(self, index):
        flags = super().flags(index)
        return flags | Qt.ItemIsEditable if self.writable else flags

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid() or not self.writable:
            return False
        try:
            number = _number(value)
        except (ValueError, TypeError, OverflowError):
            Q.QMessageBox.warning(self.parent(), "未修改单元格", "请输入有限数字，支持科学计数法。")
            return False
        self.block[index.row(), index.column()] = number
        self.dataChanged.emit(index, index)
        return True


class MatrixView(Q.QTableView):
    def __init__(self, parent):
        super().__init__(parent)
        self.grid = MatrixModel(self)
        self.setModel(self.grid)
        self.setSelectionMode(Q.QAbstractItemView.ContiguousSelection)
        self.setAlternatingRowColors(True)
        self.setHorizontalScrollMode(Q.QAbstractItemView.ScrollPerPixel)
        self.horizontalHeader().setDefaultSectionSize(122)
        self.verticalHeader().setDefaultSectionSize(26)

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.Copy):
            self.copy()
        elif event.matches(QKeySequence.Paste):
            self.paste()
        elif event.key() == Qt.Key_Delete:
            self.zero()
        else:
            super().keyPressEvent(event)

    def _selection(self):
        selection = self.selectionModel().selection()
        if selection.isEmpty():
            return None
        area = selection.first()
        return area.top(), area.left(), area.bottom() + 1, area.right() + 1

    def copy(self):
        area = self._selection()
        if area:
            r, c, bottom, right = area
            block = self.grid.block[r:bottom, c:right]
            Q.QApplication.clipboard().setText("\n".join(
                "\t".join(repr(float(v)) for v in row) for row in block))

    def zero(self):
        area = self._selection()
        if self.grid.writable and area:
            r, c, bottom, right = area
            self._replace(r, c, np.zeros((bottom - r, right - c)))

    def paste(self):
        if not self.grid.writable:
            return
        area = self._selection()
        r, c = area[:2] if area else (0, 0)
        try:
            block = _parse_block(Q.QApplication.clipboard().text())
            h, w = block.shape
            if r + h > self.grid.rowCount() or c + w > self.grid.columnCount():
                raise ValueError(f"从 Z{r+1}、{om.CHANNELS[c]} 粘贴 {h} × {w} 个数会超出当前矩阵。")
        except ValueError as exc:
            Q.QMessageBox.warning(self, "未粘贴", str(exc))
            return
        self._replace(r, c, block)

    def _replace(self, r, c, block):
        h, w = block.shape
        self.grid.block[r:r+h, c:c+w] = block
        self.grid.dataChanged.emit(self.grid.index(r, c), self.grid.index(r+h-1, c+w-1))


class Editor(Q.QDialog):
    def __init__(self, parent, spec, dm_gain=.15):
        super().__init__(parent)
        if Q.QApplication.platformName() == "offscreen" and "Microsoft YaHei UI" not in QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        self.setWindowTitle("计算光刻研究工具 · 物镜灵敏度矩阵")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setObjectName("objective")
        self.setStyleSheet(STYLE)
        self.resize(1170, 780)
        self.result_spec = None
        self.reference = om.nominal(dm_gain)
        self.draft = None
        self.dm_gain = dm_gain
        root = Q.QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        def row():
            layout = Q.QHBoxLayout()
            root.addLayout(layout)
            return layout

        def button(layout, title, callback):
            widget = Q.QPushButton(title)
            widget.setAutoDefault(False)
            widget.clicked.connect(callback)
            layout.addWidget(widget)
            return widget

        def combo(layout, label, items, current=0):
            layout.addWidget(Q.QLabel(label))
            widget = Q.QComboBox()
            widget.addItems(items)
            widget.setCurrentIndex(current)
            layout.addWidget(widget)
            return widget

        head = row()
        head.addWidget(Q.QLabel("物镜灵敏度矩阵", objectName="title"))
        self.status = Q.QLabel(objectName="status")
        head.addWidget(self.status)
        head.addStretch()
        button(head, "导入矩阵…", self._import_file).setToolTip("无单位标记时按当前单位读取")
        button(head, "导出当前模板…", self._export_file).setToolTip("导出当前列数和单位下的完整矩阵，逐场包含全部 65 个位置")

        options = row()
        self.mode = combo(options, "来源", ["使用内置参考", "全场统一", "5 × 13 逐场"])
        options.addSpacing(12)
        self.columns = combo(options, "通道", ["30 列 · 五镜", "46 列 · 五镜 + DM"], 1)
        options.addSpacing(12)
        self.units = combo(options, "单位", ["归一化 · 标称行程", "物理量 · nm / μrad"])
        options.addStretch()
        self.info = Q.QLabel(objectName="note", wordWrap=True)
        root.addWidget(self.info)

        fields = row()
        self.y = combo(fields, "缝内 Y", [f"{i/5:.1f}" for i in range(-4, 5, 2)], 2)
        self.x = combo(fields, "X (mm)", [str(i) for i in range(-12, 13, 2)], 6)
        self.field_note = Q.QLabel(objectName="note")
        fields.addWidget(self.field_note)
        fields.addStretch()
        self.jump = combo(fields, "定位", ["M1", "M2", "M3", "M4", "M6", "DM"])
        self.jump.activated.connect(self._jump)

        self.table = MatrixView(self)
        button(fields, "复制", self.table.copy).setToolTip("Ctrl+C · 复制选区的完整精度数值")
        self.paste = button(fields, "粘贴块", self.table.paste)
        self.paste.setToolTip("Ctrl+V · 从选区左上角粘贴，支持制表符、逗号或空格分隔")
        self.zero = button(fields, "选区清零", self.table.zero)
        self.zero.setToolTip("Delete · Ctrl+A 可选中当前场全部单元格")
        self.clear = button(fields, "全部清零…", self._clear)
        self.table.selectionModel().currentChanged.connect(self._sync_jump)
        root.addWidget(self.table, 1)
        self.readout = Q.QLabel(wordWrap=True)
        self.readout.setTextFormat(Qt.PlainText)
        self.readout.setStyleSheet("background:#e5f5f3;padding:6px 10px;border-radius:4px")
        root.addWidget(self.readout)
        self.table.grid.dataChanged.connect(self._readout)
        root.addWidget(Q.QLabel(
            "Fringe Z1–64 · 晶圆面 RMS nm，Z1 活塞不参与拟合及成像。"
            "  标称行程  Tx / Ty / Tz = 100 / 100 / 50 nm，Rx / Ry / Rz = 2 / 2 / 5 μrad。",
            objectName="note", wordWrap=True))
        footer = row()
        button(footer, "恢复默认", lambda: self.mode.setCurrentIndex(BUILTIN))
        footer.addWidget(Q.QLabel("仅在确定后应用更改", objectName="note"))
        footer.addStretch()
        button(footer, "取消", self.reject)
        button(footer, "确定", self.accept).setObjectName("primary")

        self.mode.currentIndexChanged.connect(self._change_mode)
        self.columns.currentIndexChanged.connect(self._refresh)
        self.units.currentIndexChanged.connect(self._change_units)
        self.x.currentIndexChanged.connect(self._refresh)
        self.y.currentIndexChanged.connect(self._refresh)
        if spec is not None:
            self._install(spec)
        else:
            self._refresh()
        # Start on defocus and the first mirror's axial translation.
        self.table.setCurrentIndex(self.table.grid.index(3, 2))

    @property
    def unit(self):
        return ("normalized", "physical")[self.units.currentIndex()]

    def _sync_jump(self):
        self.jump.setCurrentIndex(min(5, self.table.currentIndex().column() // 6))
        self._readout()

    def _readout(self):
        idx = self.table.currentIndex()
        if not idx.isValid() or not hasattr(self, "readout"):
            return
        r, c = idx.row(), idx.column()
        if c >= self.table.grid.columnCount():
            return
        response = self.table.grid.block[r, c]
        axis = om.CHANNELS[c].replace("_", " ")
        if c >= 30:
            step = "+1 单位指令"
        elif self.unit == "normalized":
            step = f"+1 标称行程（{om.SCALES[c]:g} " + ("nm" if c % 6 < 3 else "μrad") + "）"
        else:
            step = "+1 nm" if c % 6 < 3 else "+1 μrad"
        note = "　Z1 为活塞，求解时忽略。" if r == 0 else ""
        self.readout.setText(f"单项响应　{axis} 变化 {step}，Z{r+1} 系数变化 {response:+.10g} nm。{note}")

    def _jump(self, group):
        index = self.table.grid.index(max(0, self.table.currentIndex().row()), group * 6)
        self.table.setCurrentIndex(index)
        self.table.horizontalScrollBar().setValue(self.table.horizontalHeader().sectionPosition(group * 6))
        self.table.setFocus()

    def _field(self, values):
        if values.ndim == 2:
            return values
        return values[self.y.currentIndex(), self.x.currentIndex()]

    def _values(self):
        if self.mode.currentIndex() == BUILTIN:
            values = self.reference
            if self.unit == "physical":
                values = om.convert(values, "normalized", self.unit)
        else:
            values = self.draft
        return values if self.columns.currentIndex() else values[..., :30]

    def _install(self, spec):
        values = om.matrix(spec).copy()
        # 在草稿中保留隐藏的 DM，来回切换列数不丢数据。
        if values.shape[-1] == 30:
            base = self._field(self.reference) if values.ndim == 2 else self.reference
            self.draft = np.concatenate((values, base[..., 30:]), axis=-1)
        else:
            self.draft = values
        with QSignalBlocker(self.mode), QSignalBlocker(self.columns), QSignalBlocker(self.units):
            self.mode.setCurrentIndex(UNIFORM if values.ndim == 2 else GRID)
            self.columns.setCurrentIndex(int(values.shape[-1] == 46))
            self.units.setCurrentIndex(int(spec["units"] == "physical"))
        self._refresh()

    def _change_mode(self, mode):
        if mode != BUILTIN:
            existing = self.draft is not None
            if not existing:
                self.draft = self.reference.copy()
                if self.unit == "physical":
                    self.draft = om.convert(self.draft, "normalized", self.unit)
            if mode == UNIFORM and self.draft.ndim == 4:
                block = self._field(self.draft)
                if existing and np.any(self.draft != block):
                    answer = Q.QMessageBox.question(
                        self, "改为全场统一",
                        f"将使用 Y = {self.y.currentText()}、X = {self.x.currentText()} mm 的矩阵，"
                        "其他场的草稿将丢失。继续吗？", Q.QMessageBox.Yes | Q.QMessageBox.No, Q.QMessageBox.No)
                    if answer != Q.QMessageBox.Yes:
                        with QSignalBlocker(self.mode):
                            self.mode.setCurrentIndex(self._previous)
                        return
                self.draft = block.copy()
            elif mode == GRID and self.draft.ndim == 2:
                self.draft = np.broadcast_to(self.draft, self.reference.shape).copy()
        self._refresh()

    def _change_units(self):
        if self.draft is not None:
            src = "physical" if self.unit == "normalized" else "normalized"
            try:
                with np.errstate(over="raise", invalid="raise"):
                    converted = om.convert(self.draft, src, self.unit)
                if not np.isfinite(converted).all():
                    raise ValueError("换算结果超出数值范围。")
                self.draft = converted
            except (ValueError, FloatingPointError) as exc:
                with QSignalBlocker(self.units):
                    self.units.setCurrentIndex(int(src == "physical"))
                Q.QMessageBox.warning(self, "无法换算单位", str(exc))
                return
        self._refresh()

    def _refresh(self):
        mode = self._previous = self.mode.currentIndex()
        active = mode != BUILTIN
        values = self._values()
        shape = " × ".join(map(str, values.shape))
        self.status.setText(("自定义已启用" if active else "自定义未启用 · 内置只读") + "    " + shape)
        self.status.setProperty("active", active)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        if not active:
            message = ("自定义草稿已保留，切回自定义可继续编辑。确定将恢复内置模型。"
                       if self.draft is not None else
                       "选择全场统一可复制当前场，选择逐场可复制全部参考值。列数和单位仅影响预览与导出。")
        elif values.shape[-1] == 30:
            message = "仅替换五镜刚体响应，保留内置变形镜。"
        else:
            message = "替换五镜和 DM01–16，变形镜响应按每单位指令的 nm 数直接使用，不再乘内置增益。"
        if not active or values.shape[-1] == 30:
            message += f"  内置 DM 增益 = {self.dm_gain:g}。"
        self.info.setText(message)
        self.x.setEnabled(mode != UNIFORM)
        self.y.setEnabled(mode != UNIFORM)
        self.field_note.setText(("内置采样点", "所有场共用", "双线性插值 · 边界常值")[mode])
        for widget in (self.zero, self.paste, self.clear):
            widget.setEnabled(active)
        current = self.table.currentIndex()
        r, c = max(0, current.row()), max(0, current.column())
        self.table.grid.show_block(self._field(values), active, self.unit)
        self.jump.model().item(5).setEnabled(values.shape[-1] == 46)
        self.table.setCurrentIndex(self.table.grid.index(r, min(c, values.shape[-1]-1)))
        self._sync_jump()

    def _clear(self):
        if self.mode.currentIndex() == BUILTIN:
            return
        values = self._values()
        scope = "全部 65 个场" if values.ndim == 4 else "全场统一矩阵"
        if Q.QMessageBox.question(self, "全部清零", f"确定将{scope}的 {values.shape[-1]} 列全部清零？",
                                  Q.QMessageBox.Yes | Q.QMessageBox.No, Q.QMessageBox.No) == Q.QMessageBox.Yes:
            values.fill(0)
            self._refresh()

    def _import_file(self):
        path, _ = Q.QFileDialog.getOpenFileName(
            self, f"导入物镜矩阵 · 无单位标记时按 {self.unit} 读取", "",
            "矩阵文件 (*.csv *.tsv *.txt *.npy *.mat);;" + FILTERS)
        if not path:
            return
        try:
            spec = matrix_io.load(path, units=self.unit)
            self._install(spec)
        except Exception as exc:
            Q.QMessageBox.warning(self, "导入失败", str(exc))

    def _export_file(self):
        path, selected = Q.QFileDialog.getSaveFileName(
            self, "导出完整矩阵模板 · NPY 不包含单位", f"objective_{self.unit}", FILTERS)
        if not path:
            return
        if not Path(path).suffix:
            path += selected.split("*")[-1].rstrip(")")
            if Path(path).exists() and Q.QMessageBox.question(
                    self, "覆盖文件", f"{path} 已存在，确定覆盖？",
                    Q.QMessageBox.Yes | Q.QMessageBox.No, Q.QMessageBox.No) != Q.QMessageBox.Yes:
                return
        try:
            matrix_io.save(path, om.make(self._values(), self.unit))
        except Exception as exc:
            Q.QMessageBox.warning(self, "导出失败", str(exc))

    def accept(self):
        try:
            self.result_spec = None if self.mode.currentIndex() == BUILTIN else om.make(self._values(), self.unit)
        except ValueError as exc:
            Q.QMessageBox.warning(self, "矩阵无效", str(exc))
            return
        super().accept()


def edit(parent, spec, dm_gain=.15):
    dialog = Editor(parent, spec, dm_gain)
    try:
        if dialog.exec() == Q.QDialog.Accepted:
            return True, dialog.result_spec
        return False, spec
    finally:
        dialog.deleteLater()
