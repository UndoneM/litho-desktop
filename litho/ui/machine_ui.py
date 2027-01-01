"""机台数据离线编辑器。只在用户确认后返回完整配置。"""
import os
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontDatabase

import litho.core.machine as machine
import litho.scanning.objective_matrix as objective_matrix
import litho.imaging.zernike as zernike


_HELP = {
    "pupil": "无表头矩阵，列沿 +X、行沿 +Y，两个方向均含 −1 和 +1 端点。"
             "强度图将开方转为振幅。完整实测图通常已含切趾。",
    "wave": "每行按 Fringe 均方根归一化填写 Z1–Z64 绝对光程差，可在首列加 y。"
            "单行替换公共波前并清除场增量，多行按 +Y 顺序替换各场并启用扫描。",
    "source": "每行 sx,sy,w，方向以瞳半径 σ 为单位，半径不超过 1。"
              "w 为非负光强，零权点略去。将启用自定义照明，逐点计算。",
    "scan": "每行一项光强或 y,intensity，可追加驻留时间 dwell_ms（毫秒）。"
            "按光强 × 驻留时间归一，省略时等时。将启用扫描并按行数设定场数。",
}
_TEAL = "#007e83"
_INK = "#173755"
_MAP = LinearSegmentedColormap.from_list("transmission", ["#112c52", "#057f98", "#43d2ca", "#fff5ae"])
_STYLE = """
QDialog#machine { background: #f3f8fc; }
QLabel, QCheckBox { color: #173755; }
QLabel#heading { font-size: 19px; font-weight: bold; }
QLabel#note { color: #476580; }
QFrame#preview, QTabWidget::pane { background: white; border: 1px solid #cddfe9; border-radius: 6px; }
QTabBar::tab { padding: 9px 15px; background: #e5eef6; color: #294966; }
QTabBar::tab:selected { background: white; color: #00767c; border-top: 3px solid #00999c; }
QPlainTextEdit, QComboBox, QSpinBox, QPushButton {
    background: white; color: #173755; border: 1px solid #bfd3e0; border-radius: 4px; padding: 6px;
}
QPlainTextEdit { font-family: Consolas, 'Microsoft YaHei UI'; font-size: 14px; }
QPlainTextEdit:focus, QPushButton:hover { border-color: #00949c; }
QPushButton#apply { background: #007e83; color: white; padding: 7px 22px; border: none; }
QPushButton#apply:hover { background: #00686e; }
"""


def _note(text):
    label = Q.QLabel(text)
    label.setObjectName("note")
    label.setWordWrap(True)
    return label


def _button(layout, title, action):
    button = Q.QPushButton(title)
    button.setAutoDefault(False)
    button.clicked.connect(action)
    layout.addWidget(button)
    return button


class Page(Q.QWidget):
    def __init__(self, editor, kind):
        super().__init__()
        self.kind = kind
        self.loaded = False
        layout = Q.QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        row = Q.QHBoxLayout()
        layout.addLayout(row)
        _button(row, "导入文件…", editor.import_file)
        _button(row, "下载模板…", editor.save_template)
        row.addStretch()
        _button(row, "恢复当前配置", editor.restore)
        layout.addWidget(_note(_HELP[kind]))
        if kind in ("wave", "scan"):
            layout.addWidget(_note(f"CSV 的 y 列填 H = 2ΔY / 缝宽，ΔY 从弧形中线量起。当前像方缝宽 {editor.base.get('slit_width',2.5):g} mm。"
                                   "取等分区间中心，波像差和光强数据按 −Y 到 +Y 逐行对应，最多 257 点。"))
        if kind == "scan" and editor.base.get("slit_map_on"):
            layout.addWidget(_note(f"此处预览第 {editor.base.get('slit_column',7)} 列。应用本页会把逐点光强替换成各列共用的一组光强。"))
        if kind == "wave":
            layout.addWidget(_note(f"当前波长 {editor.base.get('wavelength', 13.5)} nm，系数统一换算到 nm。"))
        row = Q.QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(Q.QLabel("输入单位"))
        self.unit = Q.QComboBox()
        self.unit.addItem("读取 # unit= 声明", None)
        for key, name in machine.UNITS[kind].items():
            self.unit.addItem(f"{name}  ({key})" if key != name else name, key)
        row.addWidget(self.unit, 1)
        self.use = Q.QCheckBox("应用本页")
        row.addWidget(self.use)
        self.text = Q.QPlainTextEdit()
        self.text.setLineWrapMode(Q.QPlainTextEdit.NoWrap)
        self.text.setPlaceholderText("请导入本地文件或粘贴" + machine.NAMES[kind] + "数据，再选择输入单位。")
        layout.addWidget(self.text, 1)
        if kind == "pupil":
            self.apo = Q.QCheckBox("在实测振幅上额外叠加模型切趾")
            self.apo.toggled.connect(self.changed)
            layout.addWidget(self.apo)
        layout.addWidget(_note("支持 UTF-8 CSV 或制表符文本。无 # unit= 声明时，请先选单位。"
                               "编辑会勾选本页，取消勾选可保留原配置。"))
        self.timer = editor.timer
        self.text.textChanged.connect(self.changed)
        self.unit.currentIndexChanged.connect(self.changed)
        self.use.toggled.connect(editor.selection)

    def changed(self):
        self.use.setChecked(True)
        self.timer.start()

    def read(self, wavelength, text=None):
        return machine.parse(self.kind, self.text.toPlainText() if text is None else text,
                             self.unit.currentData(), wavelength)

    def replace(self, text, *, restore=False):
        self.loaded = True
        if restore or any(line.strip().startswith("# unit=") for line in text.splitlines()):
            self.unit.setCurrentIndex(0)
        self.text.setPlainText(text)
        if restore and self.kind == "pupil":
            self.apo.setChecked(False)
        self.use.setChecked(not restore)


class Editor(Q.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        if os.name == "nt" and not QFontDatabase.families():
            fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            for file in ("msyh.ttc", "consola.ttf"):
                QFontDatabase.addApplicationFont(str(fonts / file))
        self.base = c
        self.result_config = None
        self.original_matrix = c.get("scan12c", {}).get("objective_matrix")
        self.matrix_spec = self.original_matrix
        self.timer = QTimer(self, singleShot=True, interval=300)
        self.timer.timeout.connect(self.refresh)
        self.setObjectName("machine")
        self.setStyleSheet(_STYLE)
        self.setWindowTitle("计算光刻研究工具 · 机台实测数据")
        self.resize(1010, 650)
        root = Q.QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)
        head = Q.QHBoxLayout()
        root.addLayout(head)
        title = Q.QLabel("机台实测数据")
        title.setObjectName("heading")
        head.addWidget(title)
        head.addStretch()
        head.addWidget(Q.QLabel("本地离线处理  ·  模板仅含示例值  ·  不改变曝光剂量"))
        lens = Q.QHBoxLayout()
        root.addLayout(lens)
        self.matrix_button = _button(lens, "物镜灵敏度矩阵…", self.edit_matrix)
        self.matrix_button.setToolTip("编辑镜组指令到 Zernike 系数的响应，按「应用所选数据」写入工程。")
        self.matrix_source = Q.QLabel()
        self.matrix_source.setWordWrap(True)
        lens.addWidget(self.matrix_source, 1)
        body = Q.QHBoxLayout()
        root.addLayout(body, 1)
        self.tabs = Q.QTabWidget()
        body.addWidget(self.tabs, 6)
        self.pages = {}
        for kind, name in machine.NAMES.items():
            page = self.pages[kind] = Page(self, kind)
            self.tabs.addTab(page, name)

        card = Q.QFrame()
        card.setObjectName("preview")
        body.addWidget(card, 5)
        panel = Q.QVBoxLayout(card)
        panel.setContentsMargins(14, 14, 14, 14)
        row = Q.QHBoxLayout()
        panel.addLayout(row)
        self.caption = Q.QLabel()
        row.addWidget(self.caption)
        row.addStretch()
        self.field = Q.QSpinBox()
        self.field.setPrefix("场 ")
        self.field.setMinimum(1)
        row.addWidget(self.field)
        self.plot = FigureCanvasQTAgg(Figure(figsize=(4, 3.5), layout="constrained"))
        self.plot.setMinimumSize(260, 230)
        panel.addWidget(self.plot, 1)
        self.status = Q.QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        panel.addWidget(self.status)

        foot = Q.QHBoxLayout()
        root.addLayout(foot)
        self.selected = Q.QLabel()
        foot.addWidget(self.selected, 1)
        _button(foot, "取消", self.reject)
        self.ok = _button(foot, "应用所选数据", self.accept)
        self.ok.setObjectName("apply")
        self.tabs.currentChanged.connect(self.show_page)
        self.field.valueChanged.connect(self.refresh)
        self.show_page()
        self.selection()

    def edit_matrix(self):
        import litho.ui.scanning.objective_matrix_ui as objective_matrix_ui
        gain = self.base.get("scan12c", {}).get("dm_gain", .15)
        ok, value = objective_matrix_ui.edit(self, self.matrix_spec, dm_gain=gain)
        if ok:
            self.matrix_spec = value
            self.selection()

    def selection(self):
        names = []
        for k, page in self.pages.items():
            use = page.use.isChecked()
            self.tabs.setTabText(self.tabs.indexOf(page), machine.NAMES[k] + ("  ●" if use else ""))
            if use:
                names.append(machine.NAMES[k])
        self.matrix_source.setText(objective_matrix.describe(self.matrix_spec)
                                   + "　仅用于扫描曝光中的补偿方案 ③ ④ ⑤")
        if self.matrix_spec != self.original_matrix:
            names.append("物镜灵敏度矩阵" if self.matrix_spec is not None else "物镜矩阵（恢复内置）")
        self.selected.setText("将替换  " + "、".join(names) if names else "未勾选任何数据，应用将保留当前配置")

    def show_page(self):
        if not self.tabs.currentWidget().loaded:
            self.restore()
        else:
            self.refresh()

    def restore(self):
        page = self.tabs.currentWidget()
        try:
            value = machine.current(page.kind, self.base)
        except (ValueError, TypeError) as exc:
            value = ""
            Q.QMessageBox.warning(self, "无法读取当前值", str(exc))
        page.replace(value, restore=True)
        self.refresh()

    def import_file(self):
        page = self.tabs.currentWidget()
        path, _ = Q.QFileDialog.getOpenFileName(self, "导入" + machine.NAMES[page.kind], "",
                                               "机台数据 (*.csv *.tsv *.txt)")
        if not path:
            return
        try:
            value = Path(path).read_text(encoding="utf-8-sig")
            wl = self.base.get("wavelength", 13.5)
            try:
                page.read(wl, value)
            except machine.MissingUnit:
                choices = [page.unit.itemText(i) for i in range(1, page.unit.count())]
                chosen, ok = Q.QInputDialog.getItem(self, "确认输入单位", "文件未声明单位，请选择",
                                                    choices, 0, False)
                if not ok:
                    return
                idx = choices.index(chosen) + 1
                machine.parse(page.kind, value, page.unit.itemData(idx), wl)
                page.unit.setCurrentIndex(idx)
        except UnicodeDecodeError:
            Q.QMessageBox.warning(self, "导入失败", "文件编码错误，请另存为 UTF-8。")
            return
        except (OSError, ValueError) as exc:
            Q.QMessageBox.warning(self, "导入失败，已保留原内容", str(exc))
            return
        page.replace(value)
        self.refresh()

    def save_template(self):
        kind = self.tabs.currentWidget().kind
        path, _ = Q.QFileDialog.getSaveFileName(self, "保存本地模板", kind + ".csv", "CSV (*.csv)")
        if path:
            try:
                Path(path).write_text(machine.template(kind), encoding="utf-8-sig")
            except OSError as exc:
                Q.QMessageBox.warning(self, "保存失败", str(exc))

    def refresh(self):
        self.timer.stop()
        page = self.tabs.currentWidget()
        kind = page.kind
        self.caption.setText(machine.NAMES[kind] + "  ·  预览")
        self.field.hide()
        fig = self.plot.figure
        fig.clear()
        self.status.setStyleSheet(f"color: {_TEAL}")
        try:
            if not page.text.toPlainText().strip():
                fig.text(.5, .5, "—", ha="center", color=_INK, fontsize=22)
                self.status.setText("等待输入数据")
                return
            a = page.read(self.base.get("wavelength", 13.5))
            if kind == "wave":
                self.field.blockSignals(True)
                self.field.setMaximum(len(a))
                self.field.blockSignals(False)
                self.field.setVisible(len(a) > 1)
            self.status.setText(self.draw_data(kind, a))
        except (ValueError, TypeError) as exc:
            self.status.setStyleSheet("color: #b14224")
            self.status.setText(str(exc))
        finally:
            self.plot.draw_idle()

    def draw_data(self, kind, a):
        fig = self.plot.figure
        ax = fig.add_subplot()
        ax.tick_params(colors=_INK, labelsize=9)
        for edge in ax.spines.values():
            edge.set_color("#a6c0d0")
        if kind == "scan":
            width = self.base.get("slit_width", 2.5)
            y = (2*np.arange(len(a))+1-len(a))/len(a)*(width/2)
            if len(a) <= 100:
                ax.bar(y, a*100, width=.8*width/len(a), color=_TEAL)
            else:
                ax.fill_between(y, a*100, step="mid", color=_TEAL)
                ax.set_ylim(bottom=0)
            ax.set(xlim=(-width/2, width/2), xlabel="Y / mm", ylabel="%")
            if len(a) <= 7: ax.set_xticks(y)
            ax.grid(axis="y", alpha=.2)
            return f"{len(a)} 个积分点   ·   最大权重 {a.max():.3%}   ·   总权重 100%"
        ax.set(xlim=(-1.07, 1.07), ylim=(-1.07, 1.07), aspect="equal", xlabel="X", ylabel="Y")
        ax.add_patch(Circle((0, 0), 1, fc="none", ec="#6686a0", lw=1, zorder=3))
        if kind == "source":
            ax.grid(alpha=.18)
            ax.scatter(*a[:, :2].T, s=12+155*a[:, 2]/a[:, 2].max(), color=_TEAL, alpha=.8)
            ax.set(xlabel="σx", ylabel="σy")
            return f"{len(a)} 个有效方向   ·   最大权重 {a[:, 2].max():.3%}   ·   点面积随权重增加"
        if kind == "pupil":
            # 用与成像一致的端点网格和双线性插值，预览限于单位瞳内。
            y, x = np.mgrid[-1:1:257j, -1:1:257j]
            amp = machine.pupil_amplitude(a, x, y)
            amp[x*x + y*y > 1] = np.nan
            image = ax.imshow(amp, origin="lower", extent=(-1, 1, -1, 1), cmap=_MAP, vmin=0, vmax=1)
            stats = f"{a.shape[0]} 行 × {a.shape[1]} 列   ·   振幅 {a.min():.5g} 至 {a.max():.5g}"
        else:
            coeff = a[self.field.value()-1]
            y, x = np.mgrid[-1:1:129j, -1:1:129j]
            r = np.hypot(x, y)
            wave = zernike.wave(r, np.arctan2(y, x), coeff)
            wave[r > 1] = np.nan
            image = ax.imshow(wave, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r")
            stats = f"共 {len(a)} 场   ·   本场去活塞 RMS {np.linalg.norm(coeff[1:]):.5g} nm"
        fig.colorbar(image, ax=ax, shrink=.72, label="nm" if kind == "wave" else "A")
        return stats

    def config(self):
        data = {}
        for k, page in self.pages.items():
            if page.use.isChecked():
                try:
                    data[k] = page.read(self.base.get("wavelength", 13.5))
                    if k in ('wave', 'scan') and len(data[k]) > 257:
                        raise ValueError(f'当前有 {len(data[k])} 个场点，局部成像最多支持 257 点。请先沿 Y 重采样。')
                except ValueError as exc:
                    self.tabs.setCurrentWidget(page)
                    raise ValueError(f"「{machine.NAMES[k]}」{exc}") from exc
        out = machine.apply(self.base, data, apo_on=self.pages["pupil"].apo.isChecked())
        if self.matrix_spec != self.original_matrix:
            if self.matrix_spec is None:
                out["scan12c"].pop("objective_matrix", None)
            else:
                out.setdefault("scan12c", {})["objective_matrix"] = objective_matrix.validate(self.matrix_spec)
        return out

    def accept(self):
        try:
            self.result_config = self.config()
        except (ValueError, TypeError) as exc:
            Q.QMessageBox.warning(self, "无法应用机台数据", str(exc))
            return
        super().accept()


def edit(parent, c):
    dialog = Editor(parent, c)
    try:
        return dialog.result_config if dialog.exec() == Q.QDialog.Accepted else None
    finally:
        dialog.deleteLater()
