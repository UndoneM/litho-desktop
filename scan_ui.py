"""几何扫描编辑器。结果只用于预览和导出，接受时仅写入参数。"""
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QFontDatabase
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

import scan
import wafer_inputs


INK, TEAL, GOLD = "#153858", "#007e88", "#c9771e"
STYLE = """
QDialog#scan {background: #f1f7fb}
QDialog#scan QWidget {font-family: "Microsoft YaHei UI", "Microsoft YaHei"; font-size: 13px}
QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton, QPlainTextEdit {color: #153858}
QDialog#scan QLabel#title {font-size: 19px; font-weight: 600}
QLabel#note {color: #486984}
QLabel#summary {color: #006975; background: #e0f5f5; border-radius: 5px; padding: 8px}
QTabWidget::pane, QScrollArea {background: white; border: 1px solid #ccdee9}
QTabBar::tab {background: #e6eff6; color: #335573; padding: 8px 12px}
QTabBar::tab:selected {background: white; border-top: 3px solid #0099a5; color: #006d77}
QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QPushButton {
  background: white; padding: 5px; border: 1px solid #b7cfde; border-radius: 4px}
QPushButton:hover, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {border-color: #008e9a}
QPushButton:disabled {color: #859cab; background: #e5edf3}
QPushButton#primary {background: #007e88; color: white; padding: 7px 18px; border: none}
QPushButton#primary:hover {background: #00676f}
"""
CHOICES = {
    "extent": [("96", "96 场 A · 10 行"), ("shift", "96 场 B · 9 行"), ("87", "87 场 · 9 行"),
               ("single", "中心单场"), ("custom", "导入场中心")],
    "route": [("dp", "蛇形 · 方向动态规划"), ("nn", "最近邻 · 场序与方向"),
              ("alternate", "逐场交替"), ("up", "全部向上")],
    "edge": [("clip", "按晶圆交集裁剪"), ("full", "保留完整行程")],
    "mode": [("plane", "高度 + 双轴调平"), ("z", "仅高度"), ("off", "关闭补偿")],
    "profile": [("gauss", "高斯"), ("flat", "均匀"), ("trap", "梯形"), ("custom", "自定义")],
    "sub": [(1, "不细分"), (3, "每区间 3 点"), (6, "每区间 6 点")],
    "surface": [("matrix", "碗形 + 残差矩阵"), ("poly", "多项式系数"),
                ("xyz", "XYZ 测点拟合"), ("flat", "零高度平面")],
    "datum": [("center", "晶圆中心高度"), ("zero", "固定零位"), ("manual", "指定高度")],
}
KINDS = {"xyz": "晶圆面形 XYZ", "matrix": "面形矩阵", "poly": "面形多项式",
         "layout": "场中心坐标", "slit": "狭缝权重", "grid": "面内栅格偏差"}


def _button(box, name, callback, primary=False):
    b = Q.QPushButton(name)
    b.setAutoDefault(False)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(callback)
    box.addWidget(b)
    return b


def _label(text, name="note"):
    w = Q.QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(True)
    w.setTextFormat(Qt.TextFormat.PlainText)
    return w


def _value(v):
    return f"{v:.5g}" if np.isfinite(v) else "—"


def export_csv(path, result, trajectory=False):
    """保留晶圆坐标，片外及无法估计的指标留空。"""
    r = result
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        out = csv.writer(file)
        if trajectory:
            out.writerow(["场号", "阶段", "时间_ms", "X_mm", "Y_mm", "Z_nm", "X斜率_μrad", "Y斜率_μrad"])
            for i, f in enumerate(r["fields"]):
                for t, x, y in f.path[:-3]:
                    out.writerow([i+1, "转场", t, x, y, "", "", ""])
                out.writerow([i+1, "稳定", *f.path[-3], "", "", ""])
                for t, y, z, sx, sy in r["trajectory"][i]:
                    out.writerow([i+1, "扫描", t, f.x, f.y+y, z, sx, sy])
        else:
            out.writerow(["场号", "行", "列", "X_mm", "Y_mm", "片内", "高度_nm", "NCEz_MA_nm", "NCEz_MSD_nm"])
            for i, j, k in np.ndindex(r["valid"].shape):
                idx = i, j, k
                values = (r[key][idx] for key in ("height", "ma", "msd"))
                out.writerow([i+1, j+1, k+1, r["x"][idx], r["y"][idx], int(r["valid"][idx]),
                              *(x if np.isfinite(x) else "" for x in values)])


class Editor(Q.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        if Q.QApplication.platformName() == "offscreen" and "Microsoft YaHei UI" not in QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        self.setObjectName("scan")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("计算光刻工具 · 几何扫描轨迹规划")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1260, 820)
        self.log = None
        self.base = deepcopy(c)
        self.result_config = self.result = None
        self.params = scan.DEFAULTS | self.base.get("scan12c", {})
        self.inputs = {}
        self.busy = False
        self.point = (0, 0)
        root = Q.QVBoxLayout(self)
        header = Q.QHBoxLayout()
        root.addLayout(header)
        title = _label("几何扫描与调焦调平", "title")
        title.setWordWrap(False)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(Q.QLabel("Ø 300 mm    /    26 × 33 mm    /    13 列弧缝"))
        body = Q.QHBoxLayout()
        root.addLayout(body, 1)
        left = Q.QVBoxLayout()
        body.addLayout(left)
        self.settings = Q.QTabWidget()
        self.settings.setFixedWidth(346)
        left.addWidget(self.settings)
        self._controls()
        _button(left, "计算扫描规划", self.calculate, True)
        right = Q.QVBoxLayout()
        body.addLayout(right, 1)
        self.summary = _label("", "summary")
        right.addWidget(self.summary)
        bar = Q.QHBoxLayout()
        right.addLayout(bar)
        self.tabs = Q.QTabBar()
        for name in ("全片点阵", "单点曝光", "扫描轨迹", "晶圆面形", "面内栅格"):
            self.tabs.addTab(name)
        bar.addWidget(self.tabs)
        bar.addStretch()
        self.metric_box = Q.QComboBox()
        self.metric_box.addItem("NCEz MA", "ma")
        self.metric_box.addItem("NCEz MSD", "msd")
        bar.addWidget(self.metric_box)
        self.field = Q.QSpinBox()
        self.field.setRange(1, 1)
        self.field.setPrefix("场 ")
        self.field.setKeyboardTracking(False)
        bar.addWidget(self.field)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(7, 5), layout="constrained"))
        self.canvas.setMinimumSize(380, 280)
        self.canvas.mpl_connect("button_press_event", self.pick)
        right.addWidget(self.canvas, 1)
        self.detail = _label("")
        right.addWidget(self.detail)
        root.addWidget(_label("仅规划几何 ETC。晶圆向上为正，NCEz = 高度 − 初始基准 − 合成补偿面。"
                              "MA 为光强加权均值，MSD 为加权标准差。无双台控制、反馈、挡板、光学成像或显影。"))
        footer = Q.QHBoxLayout()
        root.addLayout(footer)
        self.exports = [_button(footer, "导出点阵 CSV", lambda: self.export(False)),
                        _button(footer, "导出轨迹 CSV", lambda: self.export(True))]
        footer.addStretch()
        self.cancel_btn = _button(footer, "取消", self.reject)
        self.save_btn = _button(footer, "确定", self.save, True)
        self.tabs.currentChanged.connect(self.draw)
        self.metric_box.currentIndexChanged.connect(self.draw)
        self.field.valueChanged.connect(self.select)
        self.changed()
        self.initial_preview = True

    def reject(self):
        if self.isWindow():
            super().reject()

    def embed(self, log):
        self.log = log
        self.setWindowFlags(Qt.WindowType.Widget)
        self.cancel_btn.hide()
        self.save_btn.hide()
        return self

    def showEvent(self, event):
        super().showEvent(event)
        if self.initial_preview:
            self.calculate()

    def _page(self, name):
        scroll = Q.QScrollArea()
        scroll.setWidgetResizable(True)
        content = Q.QWidget()
        content.setObjectName("settingsPage")
        content.setStyleSheet("QWidget#settingsPage {background-color: white}")
        scroll.setWidget(content)
        self.settings.addTab(scroll, name)
        form = Q.QFormLayout(content)
        form.setVerticalSpacing(10)
        form.setFieldGrowthPolicy(Q.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form

    def _add(self, form, key, label):
        value = self.params[key]
        if key in CHOICES:
            w = Q.QComboBox()
            for code, name in CHOICES[key]:
                w.addItem(name, code)
            w.setCurrentIndex(max(0, w.findData(value)))
            w.currentIndexChanged.connect(self.changed)
        elif key in scan.RANGES:
            if isinstance(scan.DEFAULTS[key], int):
                w = Q.QSpinBox()
            else:
                w = Q.QDoubleSpinBox()
                w.setDecimals(4 if key in ("origin", "bow", "x_limit", "y_limit") else 3)
                if key in ("slit", "sag", "pre", "post", "smooth"):
                    w.setSingleStep(.1)
            w.setRange(*scan.RANGES[key])
            w.setValue(value)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self.changed)
        else:
            w = Q.QPlainTextEdit(value)
            w.setLineWrapMode(Q.QPlainTextEdit.LineWrapMode.NoWrap)
            w.setMaximumHeight(82 if key == "weights" else 152)
            w.textChanged.connect(self.changed)
            w.setPlaceholderText(label)
            form.addRow(w)
            self.inputs[key] = w
            return
        self.inputs[key] = w
        form.addRow(label, w)

    def _controls(self):
        f = self._page("场序")
        for key, label in (("extent", "曝光范围"), ("mesh", "每场行数"), ("route", "扫描策略"),
                           ("edge", "边缘行程"), ("speed", "速度 mm/s"), ("wait", "稳定等待 ms"),
                           ("pre", "入场缓冲 mm"), ("post", "退场缓冲 mm"), ("vmax", "速度上限 mm/s"),
                           ("aw", "晶圆加速度 m/s²"), ("am", "掩模加速度 m/s²"), ("jerk", "加加速度 m/s³")):
            self._add(f, key, label)
        f.addRow(_label("首场向 +Y。转场用九次 Bézier 曲线，按名义单轴速度、加速度和加加速度上界校验。"
                         "时间含稳定段，不含首场起步、对准与上下片。"))
        f = self._page("狭缝与 ETC")
        for key, label in (("slit", "缝宽 mm"), ("sag", "弓高 mm"), ("profile", "相对光强"),
                           ("samples", "沿 Y 分区"), ("sub", "时间子采样"),
                           ("weights", "从 −Y 至 +Y，逗号分隔"), ("mode", "几何补偿"),
                           ("smooth", "平滑权重"), ("z_limit", "±Z nm"),
                           ("x_limit", "±X 斜率 μrad"), ("y_limit", "±Y 斜率 μrad")):
            self._add(f, key, label)
        f.addRow(_label("弧缝朝 +Y，反扫保持形状。各区间均分自身权重。整场六次样条联合拟合，限制控制系数。"
                         "行程含缓冲、缝宽和两倍弓高，最多 40 mm。"))
        f = self._page("面形")
        for key, label in (("datum", "初始基准"), ("origin", "指定高度 nm"), ("surface", "面形模型"),
                           ("degree", "拟合总阶"), ("bow", "边缘弯曲 nm"),
                           ("matrix", "可留空，残差矩阵 nm"), ("poly", "每行 i,j,系数 nm"),
                           ("xyz", "每行 X mm,Y mm,Z nm")):
            self._add(f, key, label)
        f.addRow(_label("矩阵左上角 (−150, +150) mm，右下角 (+150, −150) mm。矩阵拟合后叠加碗形。"
                         "多项式项为 c·(X/150)ⁱ·(Y/150)ʲ，总阶 ≤ 6。XYZ 仅拟合片内测点，局部起伏可能被平滑。"))
        f = self._page("导入")
        self.kind = Q.QComboBox()
        for key, name in KINDS.items():
            self.kind.addItem(name, key)
        f.addRow("数据类型", self.kind)
        self.xy_unit, self.z_unit = Q.QComboBox(), Q.QComboBox()
        for w, unit, label in ((self.xy_unit, "mm", "X、Y"), (self.z_unit, "nm", "高度 / 偏差")):
            w.addItems(["m", "mm", "um", "nm"])
            w.setCurrentText(unit)
            f.addRow(label, w)
        row = Q.QHBoxLayout()
        _button(row, "保存模板", self.template)
        _button(row, "导入 CSV / MAT", self.load)
        f.addRow(row)
        f.addRow(_label("显式表头单位优先。导入替换对应参数，点击计算检查结果。场中心按文件顺序起扫，"
                         "首行即首场。面内偏差仅供查看，不参与调焦或成像。"))
        self.imported = _label("")
        f.addRow(self.imported)
        row = Q.QHBoxLayout()
        _button(row, "清除栅格", self.clear_grid)
        f.addRow(row)

    def changed(self):
        get = lambda key: self.inputs[key].currentData()
        for key in ("matrix", "poly", "xyz"):
            self.inputs[key].setVisible(get("surface") == key)
        self.inputs["weights"].setVisible(get("profile") == "custom")
        self.inputs["degree"].setEnabled(get("surface") in ("matrix", "xyz"))
        self.inputs["bow"].setEnabled(get("surface") == "matrix")
        self.inputs["origin"].setEnabled(get("datum") == "manual")
        self.inputs["z_limit"].setEnabled(get("mode") != "off")
        for key in ("x_limit", "y_limit"):
            self.inputs[key].setEnabled(get("mode") == "plane")
        self.imported.setText(f"已载入 {len(self.params.get('centers', []))} 个场中心，"
                              f"{len(self.params.get('grid', []))} 个面内栅格点。")
        self.result = None
        self.summary.setText("参数已变更，请重新计算。")
        self.detail.clear()
        for b in self.exports:
            b.setEnabled(False)
        self.canvas.setVisible(False)

    def config(self):
        c = deepcopy(self.base)
        p = c["scan12c"] = deepcopy(self.params)
        for key, w in self.inputs.items():
            if isinstance(w, Q.QComboBox):
                p[key] = w.currentData()
            elif isinstance(w, Q.QPlainTextEdit):
                p[key] = w.toPlainText()
            else:
                p[key] = w.value()
        return c

    def clear_grid(self):
        self.params.pop("grid", None)
        self.changed()

    def load_file(self, path):
        kind = self.kind.currentData()
        units = dict(xy_unit=self.xy_unit.currentText(), z_unit=self.z_unit.currentText())
        if kind == "layout":
            data = wafer_inputs.load_layout(path, xy_unit=units["xy_unit"])
        elif kind == "grid":
            data = wafer_inputs.load_grid(path, **units)
        elif kind == "slit":
            data = wafer_inputs.load_slit(path)
        else:
            data = wafer_inputs.load_surface(path, mode=kind, **units)
        self.params.update(data)
        for key, val in data.items():
            w = self.inputs.get(key)
            if w is None:
                continue
            with QSignalBlocker(w):
                if isinstance(w, Q.QComboBox):
                    w.setCurrentIndex(w.findData(val))
                elif isinstance(w, Q.QPlainTextEdit):
                    w.setPlainText(val)
                else:
                    w.setValue(val)
        self.changed()
        self.summary.setText(f"已导入 {KINDS[kind]} · {Path(path).name}，请计算扫描规划。")

    def load(self):
        path, _ = Q.QFileDialog.getOpenFileName(self, "读取实测数据", "", "数据文件 (*.csv *.txt *.mat)")
        if path:
            try:
                self.load_file(path)
            except (ValueError, OSError, ImportError) as exc:
                Q.QMessageBox.warning(self, "导入失败", str(exc))

    def template(self):
        kind = self.kind.currentData()
        path, _ = Q.QFileDialog.getSaveFileName(self, "保存模板", kind+".csv", "CSV (*.csv)")
        if path:
            try:
                Path(path).write_text(wafer_inputs.template_csv(kind), encoding="utf-8-sig")
            except OSError as exc:
                Q.QMessageBox.warning(self, "模板保存失败", str(exc))

    def export(self, trajectory):
        name = "scan_path.csv" if trajectory else "scan_nce.csv"
        path, _ = Q.QFileDialog.getSaveFileName(self, "导出结果", name, "CSV (*.csv)")
        if path:
            try:
                export_csv(path, self.result, trajectory)
            except OSError as exc:
                Q.QMessageBox.warning(self, "导出失败", str(exc))


    def calculate(self):
        if self.busy:
            return False
        self.initial_preview = False
        self.busy = True
        dlg = Q.QProgressDialog("正在计算扫描规划", "停止", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(450)
        dlg.setAutoReset(False)

        def progress(v, msg):
            dlg.setLabelText(msg)
            dlg.setValue(round(100*v))
            if self.log:
                self.log(f"扫描规划 {v:.0%} · {msg}")

        try:
            self.result = scan.run(self.config(), progress, dlg.wasCanceled)
        except InterruptedError:
            self.summary.setText("已停止计算。")
            if self.log:
                self.log("扫描规划 · "+self.summary.text())
            return False
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            self.summary.setText(f"请检查参数　{exc}")
            if self.log:
                self.log("扫描规划 · "+self.summary.text())
            return False
        finally:
            dlg.close()
            dlg.deleteLater()
            self.busy = False
        r = self.result
        transfer = sum(f.transfer for f in r["fields"])
        limited = sum(f.limited for f in r["fields"])
        inside = r["valid"]
        ma = r["ma"][inside]
        msd = r["msd"][np.isfinite(r["msd"])]
        peak = _value(abs(ma).max()) if ma.size else "—"
        spread = _value(msd.max()) if msd.size else "—"
        self.summary.setText(f"{len(r['fields'])} 场    ·    {inside.sum():,} 个片内点    ·    "
                             f"总计 {r['total']/1000:.3f} s    ·    转场 {transfer/1000:.3f} s\n"
                             f"基准 {r['reference']:.5g} nm    ·    最大 |MA| {peak} nm    ·    最大 MSD {spread} nm"
                             + (f"    ·    {limited} 场补偿系数触限" if limited else "")
                             + ("    ·    没有片内点" if not ma.size else
                                "    ·    单个有效样本无法估计 MSD" if not msd.size else ""))
        with QSignalBlocker(self.field):
            first = self.field.maximum() == 1
            self.field.setMaximum(len(r["fields"]))
            if first:
                self.field.setValue(1+int(np.argmin([g.x*g.x+g.y*g.y for g in r["fields"]])))
        for b in self.exports:
            b.setEnabled(True)
        self.canvas.show()
        self.select()
        return True

    def save(self):
        if not self.busy and (self.result is not None or self.calculate()):
            self.result_config = self.config()
            self.accept()

    def select(self):
        if self.result is None:
            return
        i = self.field.value()-1
        mask = self.result["valid"][i]
        j, k = np.indices(mask.shape)
        dist = np.where(mask, (j-(len(mask)-1)/2)**2+(k-6)**2, np.inf)
        self.point = np.unravel_index(dist.argmin(), dist.shape)
        self.draw()

    def pick(self, event):
        r = self.result
        if r is None or event.inaxes is None or event.button != 1 or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        tab = self.tabs.currentIndex()
        if event.inaxes == self.canvas.figure.axes[0] and tab in (0, 2, 4):
            for i, f in enumerate(r["fields"]):
                if abs(x-f.x) <= 13 and abs(y-f.y) <= 16.5:
                    self.field.setValue(i+1)
                    return
        if (tab == 0 and event.inaxes == self.canvas.figure.axes[1]) or (
                tab == 1 and event.inaxes == self.canvas.figure.axes[0]):
            i = self.field.value()-1
            if r["valid"][i].any():
                d = (r["x"][i]-x)**2+(r["y"][i]-y)**2
                d[~r["valid"][i]] = np.inf
                self.point = np.unravel_index(d.argmin(), d.shape)
                self.draw()

    def draw(self):
        r = self.result
        if r is None:
            return
        tab = self.tabs.currentIndex()
        self.metric_box.setEnabled(tab in (0, 1))
        self.field.setEnabled(tab != 3)
        i = self.field.value()-1
        f = r["fields"][i]
        fig = self.canvas.figure
        fig.clear()
        prefix = (f"第 {i+1} 场  {'↑' if f.sign > 0 else '↓'}    中心 ({f.x:g}, {f.y:g}) mm    "
                  f"扫描 {f.start:.2f} – {f.end:.2f} ms\n")
        if tab in (0, 1):
            detail = self._points(fig, r, i, tab)
        elif tab == 2:
            detail = self._trajectory(fig, r, i)
        elif tab == 3:
            prefix = ""
            detail = self._surface(fig, r)
        else:
            detail = self._grid(fig, r, i)
        self.detail.setText(prefix+detail)
        for ax in fig.axes:
            ax.tick_params(colors=INK, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#a3becd")
            for label in (ax.title, ax.xaxis.label, ax.yaxis.label):
                label.set_fontfamily(["Microsoft YaHei", "DejaVu Sans"])
                label.set_color(INK)
                label.set_fontsize(10)
        self.canvas.draw_idle()

    @staticmethod
    def _wafer(ax, f):
        ax.set(xlim=(-170, 170), ylim=(-173, 173), aspect="equal", xlabel="X / mm", ylabel="Y / mm")
        ax.add_patch(Circle((0, 0), 150, fill=False, edgecolor=INK, lw=1))
        ax.add_patch(Rectangle((f.x-13, f.y-16.5), 26, 33, fill=False, ec=GOLD, lw=2, zorder=5))

    def _points(self, fig, r, i, tab):
        f = r["fields"][i]
        left, right = fig.subplots(1, 2)
        key = self.metric_box.currentData()
        vals = r[key]
        good = np.isfinite(vals)
        upper = abs(vals[good]).max(initial=1e-10)
        colors = dict(cmap="RdBu_r" if key == "ma" else "viridis",
                      vmin=-upper if key == "ma" else 0, vmax=upper)
        if tab == 0:
            self._wafer(left, f)
            left.set_title("全片 " + self.metric_box.currentText() + "  / nm")
            left.scatter(r["x"][good], r["y"][good], c=vals[good], marker="s",
                         s=min(22, 58/vals.shape[1]), linewidths=0, **colors)
            local = right
        else:
            local = left
        local.set(aspect="equal", xlim=(f.x-13, f.x+13), ylim=(f.y-16.5, f.y+16.5),
                  xlabel="X / mm", ylabel="Y / mm", title=f"第 {i+1} 场  ·  {self.metric_box.currentText()} / nm")
        local.set_facecolor("#ecf2f6")
        local.add_patch(Circle((0, 0), 150, fc="white", ec="#9eafbe", lw=.8))
        xx, yy = r["x"][i], r["y"][i]
        local.scatter(xx, yy, s=9, c="#c6d6e0", linewidths=0)
        use = good[i]
        dots = local.scatter(xx[use], yy[use], c=vals[i][use], s=min(65, 1100/len(xx)),
                             marker="s", linewidths=0, **colors)
        if good.any():
            fig.colorbar(dots, ax=local, shrink=.72, pad=.04)
        j, k = self.point
        idx = i, j, k
        if not r["valid"][idx]:
            return "当前场没有片内采样点，可增加纵向行数或切换场。"
        local.scatter(xx[j, k], yy[j, k], s=120, facecolors="none", edgecolors=GOLD, lw=2)
        if tab == 1:
            t = r["time"][idx]
            order = np.argsort(t)
            right.plot(t[order], r["nce"][idx][order], "-o", c=TEAL, ms=4)
            right.axhline(r["ma"][idx], ls="--", color=GOLD)
            right.set(title="曝光残差与 MA（虚线）", xlabel="全程时间 / ms", ylabel="NCEz / nm")
            right.grid(alpha=.18)
            axis = right.twinx()
            axis.vlines(t, 0, r["weights"], color=INK, alpha=.24, lw=4)
            axis.set(ylim=(0, r["weights"].max()*1.4), ylabel="归一权重")
        tip = "点击全片选场，点击场内选点。" if not tab else "灰柱为权重，点击左图换点。"
        return (f"行 {j+1}  列 {k+1}    高度 {_value(r['height'][idx])} nm    "
                f"MA {_value(r['ma'][idx])} nm    MSD {_value(r['msd'][idx])} nm    {tip}")

    def _trajectory(self, fig, r, i):
        layout = fig.add_gridspec(3, 2, width_ratios=[1.2, 1])
        ax = fig.add_subplot(layout[:, 0])
        f = r["fields"][i]
        self._wafer(ax, f)
        ax.set_title("弧缝轨迹  ·  青色扫描 / 金色转场")
        for a, b, color in ((0, -3, GOLD), (-3, -1, "#8a9cad"), (-2, None, TEAL)):
            parts = [g.path[a:b, 1:] for g in r["fields"] if len(g.path[a:b]) > 1]
            ax.add_collection(LineCollection(parts, colors=color, lw=1.1))
        for number, g in enumerate(r["fields"], 1):
            ax.text(g.x+2, g.y, str(number), fontsize=7, color=INK)
        ax.annotate("", (f.x, f.y+f.exit), (f.x, f.y+f.entry),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=2))
        t, _, z, sx, sy = r["trajectory"][i].T
        for j, (v, unit) in enumerate(((z, "Z / nm"), (sx, "X 斜率 / μrad"), (sy, "Y 斜率 / μrad"))):
            plot = fig.add_subplot(layout[j, 1])
            plot.plot(t-f.start, v, color=TEAL)
            plot.set_ylabel(unit)
            plot.grid(alpha=.2)
            if j == 0:
                plot.set_title("合成补偿面" + ("  ·  系数触限" if f.limited else ""))
            if j == 2:
                plot.set_xlabel("场内时间 / ms")
        return (f"前序转场 {f.transfer:.2f} ms    扫描行程 {abs(f.exit-f.entry):.3f} mm    "
                "灰色为稳定段。点击左图选场，曲线仅含本场匀速段。")

    def _surface(self, fig, r):
        a = fig.add_subplot(121)
        b = fig.add_subplot(122, projection="3d")
        model = r["model"]
        axis = np.linspace(-150, 150, 151)
        x, y = np.meshgrid(axis, axis)
        z = np.where(x*x+y*y <= 150**2, model(x, y), np.nan)
        im = a.imshow(z, extent=(-151, 151, -151, 151), origin="lower", cmap="viridis")
        fig.colorbar(im, ax=a, shrink=.65)
        a.set(xlabel="X / mm", ylabel="Y / mm", title="晶圆原始高度 / nm")
        b.plot_surface(x, y, z, cmap="viridis", lw=0, rcount=76, ccount=76)
        b.set(xlabel="X / mm", ylabel="Y / mm", zlabel="Z / nm", title="拟合曲面  ·  拖动旋转")
        text = f"采样 PV {np.nanmax(z)-np.nanmin(z):.5g} nm    中心 {model(0, 0):.5g} nm"
        if model.count:
            text += f"    拟合 {model.count} 点    残差 RMS {model.rms:.5g} nm"
        if model.square:
            text += "    片内样本不足，已使用整张矩阵。"
        return text

    def _grid(self, fig, r, i):
        ax = fig.subplots()
        self._wafer(ax, r["fields"][i])
        if "grid_dx" not in r:
            ax.set_title("暂无面内栅格数据")
            return "请在导入页选择面内栅格偏差，载入 X、Y、ΔX、ΔY 四列数据。"
        a = np.array(r["settings"]["grid"])
        ax.scatter(a[:, 0], a[:, 1], s=5, c="#acc2d0")
        x, y = np.array([(g.x, g.y) for g in r["fields"]]).T
        dx, dy = r["grid_dx"], r["grid_dy"]
        size = np.hypot(dx, dy)
        arrows = ax.quiver(x, y, dx, dy, size, cmap="viridis", angles="xy", scale_units="xy",
                           scale=max(size.max(), 1e-12)/18, width=.004)
        fig.colorbar(arrows, ax=ax, shrink=.8)
        ax.set_title("场中心面内偏差模长 / nm  ·  箭头已放大")
        return (f"ΔX {dx[i]:.5g} nm    ΔY {dy[i]:.5g} nm    灰点为测点，凸包外取最近邻。"
                "仅作对准参考，不参与调焦。")


def edit(parent, c):
    dialog = Editor(parent, c)
    try:
        return dialog.result_config if dialog.exec() == Q.QDialog.Accepted else None
    finally:
        dialog.deleteLater()

