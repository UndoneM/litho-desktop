"""高级模型设置。预设只在显式点击时切换，确认前所有编辑都留在对话框。"""
import json
import math
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import QEvent, QLocale, QSignalBlocker, Qt
from PySide6.QtGui import QFontDatabase

from litho.core import config, precision
from litho.imaging import source
from litho.ui.model_bar import BACKEND_SCOPE, EIG_SCOPE, rcwa_status


_STYLE = """
QDialog#precision { background:#edf2f6; }
QFrame#panel, QWidget#fields { background:white; border-radius:7px; }
QLabel#heading { color:#123650; font-size:19px; font-weight:700; }
QLabel#caption, QCheckBox { color:#153f54; font-weight:600; }
QLabel#muted { color:#536e82; font-size:13px; }
QLabel#info { background:#e6f5f2; color:#12645e; border-radius:5px; padding:8px; }
QLabel#alert { background:#fff3d9; color:#915100; border-radius:5px; padding:8px; }
QPushButton { background:white; color:#173e56; border:1px solid #c3d2de;
              border-radius:5px; padding:6px 12px; }
QPushButton:hover { background:#e3f6f3; border-color:#28a397; }
QPushButton:checked { background:#e0f4f0; color:#006861; border:1px solid #00887f; font-weight:600; }
QPushButton#primary { background:#007e77; color:white; font-weight:700; border:0; padding:8px 20px; }
QPushButton#primary:hover { background:#006863; }
QTabWidget::pane, QScrollArea { border:0; }
QTabBar::tab { background:#dae5ed; padding:8px 13px; color:#48647a; margin-right:3px;
               border-top-left-radius:5px; border-top-right-radius:5px; }
QTabBar::tab:selected { background:#153f56; color:white; }
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit { background:white; color:#19334a;
    border:1px solid #c6d4df; padding:4px; border-radius:4px; }
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color:#00887f; }
QSpinBox:disabled, QDoubleSpinBox:disabled, QCheckBox:disabled { color:#718496; }
QSpinBox:disabled, QDoubleSpinBox:disabled { background:#f1f4f6; }
QPlainTextEdit { font-family:Consolas,'Microsoft YaHei UI'; font-size:14px; }
"""

_ARRAYS = {
    "jones_map": ("实测 Jones 瞳", "行 × 列 × 2 × 2 × [实, 虚]。行沿 +Y、列沿 +X，均从 −1 到 +1。"
                  "每个瞳点按输出、输入偏振排列复振幅。"),
    "source_jones": ("逐源偏振", "每个正权源依次填 [[Ex实, Ex虚], [Ey实, Ey虚]]。电场不能全零，"
                     "按单位功率归一化。启用后优化请锁定源方向或关闭 SMO。"),
    "ml_layers": ("自定义膜层", "从真空向基底逐层填 [n, k, 厚度 nm]。留空使用周期膜，"
                  "显式 [] 表示裸基底。自定义层表替代周期对数。"),
    "ml_substrate": ("半无限基底", "填 [n, k]，复折射率 N = n + ik，n > 0，k ≥ 0。"
                     "留空使用 Si 基底 [0.999, 0.00182]。"),
}
_MODE_HINTS = {
    "fast": "标量成像，保留已载入的 Jones 和膜层数据。",
    "engineering": "矢量成像，启用 Jones 偏振与多层膜。",
    "high": "启用 RCWA 并恢复默认自适应上限，同时启用镜组追迹、动态灵敏度与成像 ETC。",
}
_BACKENDS = {
    "auto": "小矩阵优先用 CPU，GPU 失败时回退。",
    "cpu": "当前不探测 GPU。",
    "gpu": "已强制使用 GPU 后端，不可用时报错。",
}
_WORKER_MODES = f"0 自动，1 串行，2–{precision.MAX_RCWA_WORKERS} 自选"


def _label(text, style="muted", wrap=True):
    label = Q.QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setObjectName(style)
    label.setWordWrap(wrap)
    return label


def _worker_hint(backend, eig):
    modes = f"设置同时计算的光源数上限，默认 {precision.DEFAULT_RCWA_WORKERS} 个。{_WORKER_MODES}。"
    if backend == "cpu":
        return modes + "CPU 实际并行数受光源数、内存预算和矩阵规模限制。"
    ops = "RCWA 稠密矩阵运算"
    if eig != "cpu":
        ops += "和满足条件的 Xgeev"
    return (modes + "实际并行数受光源数、内存和显存预算、矩阵规模限制。"
            f"{ops}可按光源使用独立 CUDA 流。")


def _button(text, action):
    btn = Q.QPushButton(text)
    btn.setCursor(Qt.PointingHandCursor)
    btn.setAutoDefault(False)
    btn.clicked.connect(lambda: action())
    return btn


def _row(layout, *items):
    row = Q.QHBoxLayout()
    layout.addLayout(row)
    for item in items:
        if item is None:
            row.addStretch()
        elif isinstance(item, str):
            row.addWidget(_label(item, "caption", False))
        else:
            row.addWidget(item)
    return row


def _number(edit, title):
    try:
        value = float(edit.text())
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    edit.setFocus()
    edit.selectAll()
    raise ValueError(f"{title} 须为有限实数。")


def _json(value):
    def convert(v):
        if isinstance(v, complex):
            return [v.real, v.imag]
        return v.tolist()

    def encode(row):
        return json.dumps(row, ensure_ascii=False, allow_nan=False, default=convert)

    # 按行排版，避免把大尺寸实测瞳加载为单个超长文本行。
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], (list, tuple, dict)):
        return "[\n  " + ",\n  ".join(map(encode, value)) + "\n]"
    return encode(value)


def _parse(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 第 {exc.lineno} 行、第 {exc.colno} 列格式有误，请检查括号、逗号和双引号。") from exc


class _DecimalBox(Q.QDoubleSpinBox):
    def textFromValue(self, value):
        # 允许导入高精度小数，常用输入只显示有效小数位。
        locale = self.locale()
        locale.setNumberOptions(locale.numberOptions() | QLocale.OmitGroupSeparator)
        return locale.toString(value, "f", QLocale.FloatingPointShortest)


class Editor(Q.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        if os.name == "nt" and not QFontDatabase.families():
            fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            for file in ("msyh.ttc", "consola.ttf"):
                QFontDatabase.addApplicationFont(str(fonts / file))
        self.base = {"mask3d_on": True, "polarization": "unpolarized",
                     **precision.defaults(), **config.snapshot(c)}
        # 直接传入未经过 config.validate 的旧配置时，保持旧求解器的阶数策略。
        if c.get("em_on") is True or "rcwa_order" in c or "rcwa_adaptive" in c:
            self.base["rcwa_order"] = c.get("rcwa_order", 3)
            self.base["rcwa_adaptive"] = c.get("rcwa_adaptive", False)
        self.result_config = None
        self.controls = {}
        self.mode_buttons = {}
        self.setWindowTitle("计算光刻研究工具 · 高级模型设置")
        self.setObjectName("precision")
        self.setStyleSheet(_STYLE)
        root = Q.QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)
        self.summary = _label("", "muted")
        self.summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        _row(root, _label("高级模型设置", "heading", False), self.summary).setStretch(1, 1)
        card = Q.QFrame()
        card.setObjectName("panel")
        bar = Q.QVBoxLayout(card)
        bar.setContentsMargins(14, 10, 14, 10)
        root.addWidget(card)
        for mode, tip in _MODE_HINTS.items():
            btn = _button(precision.LABELS[mode], lambda m=mode: self.apply_preset(m))
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setMinimumWidth(76)
            self.mode_buttons[mode] = btn
        backend = self._combo("compute_backend", {"auto": "自动", "cpu": "CPU", "gpu": "GPU"})
        _row(bar, "精度预设", *self.mode_buttons.values(), None, "计算后端", backend)
        backend.setAccessibleName("计算后端")
        backend.setToolTip(BACKEND_SCOPE)
        self.backend_note = _label("")
        bar.addWidget(self.backend_note)
        self.tabs = Q.QTabWidget()
        root.addWidget(self.tabs, 1)
        self._polarization()
        self._arrays()
        self._rcwa()
        self._mirrors()
        self._etc()
        self._coating_and_mask()
        self.notice = _label("", "alert")
        self.apply_button = _button("应用设置", self.accept)
        self.apply_button.setObjectName("primary")
        footer = _row(root, self.notice, _button("取消", self.reject), self.apply_button)
        footer.setStretch(0, 1)
        footer.insertStretch(1, 0)
        self._load_switches()
        for widget in self.controls.values():
            if isinstance(widget, Q.QCheckBox):
                widget.toggled.connect(self.refresh)
            elif isinstance(widget, Q.QComboBox):
                widget.currentIndexChanged.connect(self.refresh)
            elif isinstance(widget, Q.QAbstractSpinBox):
                widget.valueChanged.connect(self.refresh)
            if isinstance(widget, (Q.QComboBox, Q.QAbstractSpinBox)):
                widget.installEventFilter(self)
        self.refresh()
        screen = self.screen().availableGeometry()
        self.resize(min(910, screen.width()-40), min(640, screen.height()-80))

    def eventFilter(self, obj, event):
        # 让滚轮继续滚动所在页面，避免经过阶数或方法控件时误改配置。
        if event.type() == QEvent.Wheel:
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    def _page(self, title):
        scroll = Q.QScrollArea()
        scroll.setWidgetResizable(True)
        page = Q.QWidget()
        page.setObjectName("fields")
        scroll.setWidget(page)
        self.tabs.addTab(scroll, title)
        layout = Q.QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(11)
        return layout

    def _control(self, key, widget):
        self.controls[key] = widget
        widget.setObjectName(key)
        return widget

    def _combo(self, key, options):
        box = self._control(key, Q.QComboBox())
        for value, title in options.items():
            box.addItem(title, value)
        box.setCurrentIndex(box.findData(self.base[key]))
        return box

    def _check(self, key, title):
        return self._control(key, Q.QCheckBox(title))

    def _int(self, key, low, high):
        spin = self._control(key, Q.QSpinBox())
        spin.setRange(low, high)
        spin.setValue(self.base[key])
        spin.setMinimumWidth(90)
        return spin

    def _decimal(self, key, title, low, high, step):
        spin = self._control(key, _DecimalBox())
        spin.setAccessibleName(title)
        # 常规步进消除浮点尾差（混合块数会向上取整），保留载入值的全部小数位。
        spin.setDecimals(max(12, -Decimal(str(self.base[key])).as_tuple().exponent))
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(self.base[key])
        spin.setFixedWidth(106)
        spin.setToolTip(f"{title}，范围 {low} 至 {high}")
        return spin

    def _real(self, key, title):
        # 保留科学计数法和用户载入的精度，确认时统一检查有限性和范围。
        edit = self._control(key, Q.QLineEdit(str(self.base[key])))
        edit.setAccessibleName(title)
        edit.setMaximumWidth(110)
        edit.setAlignment(Qt.AlignRight)
        return edit

    def _polarization(self):
        page = self._page("偏振与多层膜")
        pol = self._combo("polarization", {"unpolarized": "非偏振 · 矢量", "scalar": "标量",
                                          "x": "线偏振 X", "y": "线偏振 Y"})
        _row(page, "入射偏振", pol, None, self._check("jones_on", "启用 Jones 瞳与逐源偏振"))
        page.addWidget(_label("非偏振按两个正交态分别计算强度后平均。开启 Jones 后，逐源电场优先于全局偏振，"
                             "实测瞳优先于多层膜瞳。关闭 Jones 仍保留两张表。"))
        self.optical_note = _label("", "info")
        page.addWidget(self.optical_note)
        _row(page, self._check("tmm_on", "六镜投影镀膜（TMM）"), None,
             "Si / Mo 周期对数", self._int("ml_pairs", 0, 500))
        page.addWidget(self._check("tuned_coatings", "按各镜的主光线入射角分别调谐参考膜厚"))
        page.addWidget(_label("参考膜系未经机台标定。瞳面上下透过功率不等时，扫焦会看到 Y 向漂移。"
                             "关闭此项可单独去掉六镜镀膜，保留 RCWA 掩模及其膜堆。"
                             "扫焦后可在「穿焦漂移」中直接比较两种结果。", "info"))
        page.addWidget(_label("默认采用中心场零位的六镜入射角与 s、p 偏振。调谐只改变物镜的示例膜厚。"
                             "关闭调谐时六镜与掩模均用 Si 4.17 nm / Mo 2.78 nm。导入自定义层表后以层表为准。"
                             "光学常数取自 13.5 nm 示例。静态镀膜在 NA 超过 0.33 时沿用 0.33 的参考镀膜瞳。"
                             "逐场计算可在「动态镀膜与掩模缺陷」中设置。"))
        _row(page, _button("编辑 Jones 数据和膜层…", lambda: self.tabs.setCurrentIndex(1)), None)
        page.addStretch()

    def _arrays(self):
        page = self._page("自定义数组")
        self.kind = Q.QComboBox()
        self.stack = Q.QStackedWidget()
        self.texts = {}
        for key, (title, _) in _ARRAYS.items():
            self.kind.addItem(f"{title}   ·   {key}", key)
            edit = self.texts[key] = Q.QPlainTextEdit()
            edit.setObjectName(key)
            edit.setLineWrapMode(Q.QPlainTextEdit.NoWrap)
            edit.setPlaceholderText("粘贴 JSON、导入文件或填入模板。清空文本可移除此项。")
            edit.setMinimumHeight(110)
            self.stack.addWidget(edit)
        _row(page, self.kind, None, _button("导入 JSON…", self.import_file),
             _button("填入模板", self.fill_template), _button("保存模板…", self.save_template))
        self.array_help = _label("")
        page.addWidget(self.array_help)
        page.addWidget(self.stack, 1)
        _row(page, _label("UTF-8 · 可导入单项值或含多个字段的对象。导入不会自动切换模型。"),
             _button("清空本项", lambda: self.stack.currentWidget().clear())).setStretch(0, 1)
        self.kind.currentIndexChanged.connect(self.select_array)
        self.loaded = set()
        self.changed = set()
        self.tabs.currentChanged.connect(self._show_arrays)
        for key, edit in self.texts.items():
            edit.textChanged.connect(lambda k=key: self._array_changed(k))

    def _array_changed(self, key):
        self.loaded.add(key)
        self.changed.add(key)
        self.refresh()

    def _show_arrays(self, tab):
        if tab == 1:
            self.select_array(self.kind.currentIndex())

    def _rcwa(self):
        page = self._page("RCWA 掩模")
        page.setContentsMargins(8, 8, 8, 12)
        page.setSpacing(6)
        method = self._combo("rcwa_method", precision.RCWA_METHODS)
        method.setAccessibleName("RCWA 求解方法")
        _row(page, self._check("em_on", "启用 RCWA"), method, None,
             self._check("mask3d_on", "几何阴影（关闭 RCWA 时生效）"))

        workers = self._int("rcwa_workers", 0, precision.MAX_RCWA_WORKERS)
        workers.setAccessibleName("光源并行数")
        workers.setSuffix(" 个")
        workers.setSpecialValueText("0 自动")
        worker_label = _label(workers.accessibleName(), "caption", False)
        worker_label.setBuddy(workers)
        modes = _label(_WORKER_MODES, wrap=False)
        eig = self._combo("rcwa_eig", {"auto": "自动", "cpu": "CPU", "gpu": "强制 GPU"})
        eig.setAccessibleName("RCWA 一般特征分解")
        eig.setToolTip(EIG_SCOPE)
        _row(page, worker_label, workers, modes, None, "一般特征分解", eig).setSpacing(5)

        order = self._int("rcwa_order", 1, precision.MAX_ORDER)
        self.order_label = _label("", "caption", False)
        self.order_label.setBuddy(order)
        tol = self._decimal("rcwa_tol", "相对容差", .000001, .2, .001)
        tol.setStepType(Q.QAbstractSpinBox.AdaptiveDecimalStepType)
        tile = self._decimal("rcwa_tile_nm", "局部最大边长（含两侧重叠）/ nm", 8, 32768, 8)
        overlap = self._decimal("rcwa_overlap", "每侧重叠比例", .05, .4, .05)
        fraction = self._decimal("rcwa_fraction", "混合模式的严格求解块比例", .01, 1., .05)
        grid = Q.QGridLayout()
        page.addLayout(grid)
        grid.setHorizontalSpacing(4)
        # 大字号下允许局部求解参数框随可用宽度收窄，避免整页横向滚动。
        for box in (tile, overlap, fraction):
            box.setMinimumWidth(80)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(5, 1)
        grid.addWidget(self.order_label, 0, 0)
        grid.addWidget(order, 0, 1)
        grid.addWidget(self._check("rcwa_adaptive", "自适应增阶"), 0, 3, 1, 2)
        for row, col, title, box in ((0, 6, "相对容差", tol), (1, 0, "边长上限 / nm", tile),
                                     (1, 3, "每侧重叠", overlap), (1, 6, "严格块比例", fraction)):
            label = _label(title, "caption", False)
            label.setBuddy(box)
            grid.addWidget(label, row, col)
            grid.addWidget(box, row, col+1)

        # 先排参数，再排可换行说明，避免字体和求解方法改变首屏控件的位置。
        self.method_note = _label("")
        page.addWidget(self.method_note)
        self.worker_note = _label("")
        page.addWidget(self.worker_note)
        self.eig_note = _label("")
        page.addWidget(self.eig_note)

        self.budget = _label("", "info")
        page.addWidget(self.budget)
        self.convergence = _label("")
        page.addWidget(self.convergence)
        page.addWidget(_label("每源 N = (2h + 1)² 级。存储随 N²、分解计算量随 N³ 增长。请先用小窗口和少量源点验证。"))
        _row(page, "吸收层折射率 n", self._real("absorber_n", "吸收层折射率"), None,
             "消光系数 k", self._real("absorber_k", "吸收层消光系数"), None)
        page.addWidget(_label("二值掩模吸收层复折射率为 n + ik。厚度、入射角和方向沿用主窗口参数。"))
        _row(page, "优化候选复核上限 K", self._int("opt_verify_top_k", 0, 100000), None)
        page.addWidget(_label("K = 0 时全部候选用 RCWA 复核。K > 0 时 OPC / SRAF 每阶段先关闭 RCWA 预筛，"
                             "再对前 K 个候选完整复核，可能漏掉更优方案。SMO 仍用完整模型。"))
        page.addStretch()
        try:
            self.beams = source.samples(self.base)
            self.nsrc = len(self.beams)
        except ValueError as exc:
            self.nsrc = None
            self.order_error = str(exc)

    def _mirrors(self):
        page = self._page("镜组追迹")
        _row(page, self._check("trace_on", "六镜光线追迹"), None,
             self._check("dynamic_jacobian", "动态灵敏度矩阵"))
        page.addWidget(_label("表中为基准物理位姿，M5 固定。平移用 nm，绕轴转角用 µrad。"
                             "追迹计算相对零位姿的去活塞波前增量，建议使用标称行程附近的小扰动。"))
        grid = Q.QGridLayout()
        grid.setVerticalSpacing(5)
        page.addLayout(grid)
        for col, axis in enumerate(("Tx", "Ty", "Tz", "Rx", "Ry", "Rz")):
            unit = "nm" if col < 3 else "µrad"
            grid.addWidget(_label(f"{axis} / {unit}", "caption", False), 0, col+1, Qt.AlignCenter)
        self.pose = []
        for row, mirror in enumerate(("M1", "M2", "M3", "M4", "M6"), 1):
            grid.addWidget(_label(mirror, "caption", False), row, 0)
            for col, axis in enumerate(("Tx", "Ty", "Tz", "Rx", "Ry", "Rz"), 1):
                i = len(self.pose)
                cell = Q.QLineEdit(str(self.base["mirror_pose"][i]))
                cell.setAccessibleName(f"{mirror} {axis}")
                cell.setObjectName(f"mirror_pose_{i}")
                cell.setAlignment(Qt.AlignRight)
                cell.setMinimumWidth(62)
                grid.addWidget(cell, row, col)
                self.pose.append(cell)
        _row(page, _label("动态矩阵在当前位姿附近以中心差分求波前响应。已载入的物镜矩阵优先。"),
             _button("位姿归零", self.zero_pose)).setStretch(0, 1)
        page.addWidget(_label("参考处方为 4×、NA 0.33。中心场追迹满瞳，正缝侧最窄取 70% 瞳半径，"
                             "随后按设定 NA 拟合。超出有效子瞳的高阶系数有不确定性。"))
        page.addStretch()

    def zero_pose(self):
        for cell in self.pose:
            cell.setText("0")

    def _etc(self):
        page = self._page("成像 ETC")
        page.addWidget(self._check("image_etc_on", "以成像质量优化曝光轨迹补偿（ETC）"))
        page.addWidget(_label("先在狭缝中心列按光强积分成像，再显影，得到不同焦面下的线宽和边缘误差。"
                             "规划时每个晶圆点按自己所在列的光强，计算过缝期间的平均离焦与波动。"))
        _row(page, "离焦半宽 / nm", self._real("image_etc_span", "离焦半宽"), None,
             "焦面采样数", self._int("image_etc_steps", 3, 41), None)
        page.addWidget(_label("质量权重 · 同一晶圆点经过整条狭缝", "caption"))
        _row(page, "线宽 CD", self._real("image_cd_weight", "CD 权重"), None,
             "边缘 EPE", self._real("image_epe_weight", "EPE 权重"))
        _row(page, "平均离焦 MA", self._real("image_focus_weight", "平均离焦 MA 权重"), None,
             "垂向虚化 MSD", self._real("image_msd_weight", "垂向虚化 MSD 权重"))
        page.addWidget(_label("例如同一点等时受光两次，离焦分别为 −10 和 +10 nm，MA 为 0，MSD 仍有 10 nm。"
                             "增大 MA 权重让平均焦面更接近零，增大 MSD 权重优先减小过缝波动。", "info"))
        page.addWidget(_label("CD 偏差与 EPE 按 1 nm 归一，MA 和 MSD 都除以离焦半宽。各项平方加权，"
                             "片内点等权比较。权重为 0 表示不计该项，至少一项须为正。只有一个亮点时无法估计 MSD。"))
        page.addWidget(_label("CD 和 EPE 使用中心列查表估计，离轴高阶像差需在晶圆曝光复核。"
                             "保留原执行器约束，无补偿方案只统计。没有可用焦面时保留几何解。"))
        page.addStretch()

    def _coating_and_mask(self):
        page = self._page("动态镀膜与掩模缺陷")
        page.setSpacing(7)
        page.setContentsMargins(18, 12, 18, 12)
        page.addWidget(self._check("dynamic_coating", "动态镀膜（含动镜）"))
        self.coating_note = _label("", "info")
        page.addWidget(self.coating_note)

        def fields(*items):
            grid = Q.QGridLayout()
            grid.setColumnStretch(2, 1)
            grid.setColumnStretch(5, 1)
            page.addLayout(grid)
            for i, box in enumerate(items):
                row, col = divmod(i, 2)
                label = _label(box.accessibleName(), "caption", False)
                label.setBuddy(box)
                grid.addWidget(label, row, col*3)
                grid.addWidget(box, row, col*3+1, Qt.AlignLeft)

        page.addWidget(self._check("edge_roughness_on", "掩模边缘粗糙度"))
        page.addWidget(_label("仅适用于二值栅格。均方根和相关长度均按晶圆侧尺寸填写。"))
        seed = self._int("edge_seed", 0, 2147483647)
        seed.setAccessibleName("随机种子")
        seed.setToolTip("随机种子，范围 0 至 2147483647")
        fields(self._decimal("edge_rms_nm", "均方根 RMS / nm", 0, 100, .1),
               self._decimal("edge_corr_nm", "相关长度 / nm", .1, 10000, 1), seed)

        page.addWidget(self._check("defect_on", "掩模多层膜缺陷"))
        page.addWidget(_label("采用局部近似，非三维全波求解。界面层号从表面起算，填 5 表示第 5 层后的界面。"
                             "所选膜层须存在，缺陷高度不能使相邻膜层交叉。"))
        depth = self._int("defect_depth", 1, 1000)
        depth.setAccessibleName("界面层号")
        depth.setToolTip("从表面起第几层后的界面，范围 1 至 1000")
        fields(self._decimal("defect_x_nm", "晶圆侧中心 X / nm", -32768, 32768, 1),
               self._decimal("defect_y_nm", "晶圆侧中心 Y / nm", -32768, 32768, 1),
               self._decimal("defect_radius_nm", "晶圆侧半径 / nm", .1, 32768, 1),
               self._decimal("defect_height_nm", "掩模侧高度 / nm", -10, 10, .1), depth)
        page.addStretch()

    def _load_switches(self):
        for mode, btn in self.mode_buttons.items():
            btn.setChecked(mode == self.base["precision_mode"])
        for key, widget in self.controls.items():
            if isinstance(widget, Q.QCheckBox):
                widget.setChecked(self.base[key])
            elif isinstance(widget, Q.QComboBox):
                widget.setCurrentIndex(widget.findData(self.base[key]))

    def _settings(self):
        out = self.base.copy()
        for key, widget in self.controls.items():
            if isinstance(widget, Q.QCheckBox):
                out[key] = widget.isChecked()
            elif isinstance(widget, Q.QComboBox):
                out[key] = widget.currentData()
            elif isinstance(widget, Q.QAbstractSpinBox):
                out[key] = widget.value()
        return out

    def apply_preset(self, mode):
        # 高精度预设会重设阶数，其余数字、位姿和 JSON 编辑器保留草稿。
        self.base = precision.preset(self._settings(), mode)
        self.controls["rcwa_order"].setValue(self.base["rcwa_order"])
        self._load_switches()
        self.refresh()

    def refresh(self):
        c = self._settings()
        self.backend_note.setText(_BACKENDS[c["compute_backend"]] + BACKEND_SCOPE)
        # 摘要只需要知道数组是否存在，不在每次击键时解析整张瞳图。
        for key in ("jones_map", "source_jones", "ml_layers"):
            if key in self.changed:
                doc = self.texts[key].document()
                raw = "".join(doc.toPlainText().split()) if doc.characterCount() < 64 else "..."
                if not raw:
                    c.pop(key, None)
                else:
                    c[key] = [] if raw == "[]" else [1]
            elif key != "ml_layers" and key in c:
                c[key] = [1] if c[key] is not None and len(c[key]) else []
        self.summary.setText(precision.describe(c))
        measured = c["jones_on"] and c.get("jones_map")
        states = c["jones_on"] and c.get("source_jones")
        use_tmm = bool(c["tmm_on"] and not measured)
        self.controls["dynamic_coating"].setEnabled(use_tmm)
        pupil = "实测 Jones 瞳" if measured else "单位偏振矩阵"
        if use_tmm:
            pupil = "动态六镜 TMM" if c["dynamic_coating"] else "六镜 TMM"
        self.coating_note.setText("动态镀膜随场点和动镜位姿更新，仅支持 4× 缩小、NA ≤ 0.33 的六镜处方。"
                                  f"需在「偏振与多层膜」启用 TMM。实测 Jones 瞳优先。当前投影瞳为{pupil}。")
        for key in ("edge_rms_nm", "edge_corr_nm", "edge_seed"):
            self.controls[key].setEnabled(c["edge_roughness_on"])
        for key in ("defect_x_nm", "defect_y_nm", "defect_radius_nm", "defect_height_nm", "defect_depth"):
            self.controls[key].setEnabled(c["defect_on"])
        layers = "Si / Mo 周期膜" if c["ml_pairs"] else "裸基底"
        if "ml_layers" in c:
            layers = "自定义层表（周期对数不参与）" if len(c["ml_layers"]) else "裸基底"
        self.optical_note.setText(f"偏振输入   {'逐源电场' if states else '全局选择'}     ·     "
                                  f"投影瞳   {pupil}     ·     膜系   {layers}")
        self.controls["ml_pairs"].setEnabled("ml_layers" not in c)
        self.controls["tuned_coatings"].setEnabled(bool(use_tmm and "ml_layers" not in c and c["ml_pairs"]))
        self._refresh_rcwa(c)

    def _rcwa_budget(self, c):
        if self.nsrc is None:
            raise ValueError(self.order_error)
        orders = precision.solver_orders(c, self.beams)
        required = int(orders.max())
        h = c["rcwa_order"]
        size = c.get("size", 256.)
        geometry = f"全域 {size:g} nm"
        blocks = 1
        if c["rcwa_method"] != "full":
            from litho.imaging.rcwa_tiles import tile_geometry
            n = c.get("n", 256)
            side, margin, across = tile_geometry(c, n)
            blocks = across**2
            full = int(precision.required_orders(c, self.beams).max())
            geometry += (f"（需 h ≥ {full}） · 局部 {size*side/n:.4g} nm（{side} px）"
                         f" · 每侧重叠 {margin} px · {across} × {across} 块")
            if c["rcwa_method"] == "hybrid":
                # 与 rcwa_tiles 的选块预算一致，均匀块可少算。
                blocks = math.ceil(blocks * c["rcwa_fraction"])
                geometry += f" · 严格块 ≤ {blocks:,}"
        count = (2*h + 1)**2
        dim = 2*count
        mib = dim**2 * 16 / 1024**2
        # 每源从通光起阶（至少 1 阶）逐阶解到上限，忽略提前停止与复用。
        solves = self.nsrc
        if c["rcwa_adaptive"]:
            solves = int(np.maximum(0, h + 1 - np.maximum(1, orders)).sum())
        scope = "全域" if c["rcwa_method"] == "full" else "局部"
        work = f"{self.nsrc} 个正权源 · {scope}通光至少需 h = {required}"
        if h >= required:
            work += f" · 每幅掩模最多 {solves * blocks:,} 次严格求解"
            if c["rcwa_adaptive"]:
                from litho.imaging.rcwa_convergence import preflight, budget_text
                work += "\n" + budget_text(preflight(c, self.beams, orders), self.nsrc)
        else:
            work += " · 当前阶数不足"
        reference = (2*3 + 1)**2
        ratio = (count / reference)**3
        factor = f"{ratio:,.0f}" if ratio >= 100 else f"{ratio:.3g}"
        estimate = "按自适应上限" if c["rcwa_adaptive"] else "按固定阶"
        cost = (f"{estimate} h = {h} 估算 · 每源 {count} 级 · 复双精度矩阵 {dim} × {dim} · 每张 {mib:.3g} MiB"
                f"\n稠密分解计算量约为 h = 3 的 {factor} 倍。峰值内存还需计入其他矩阵和工作区。")
        return required, f"{geometry}\n{work}\n{cost}"

    def _refresh_rcwa(self, c):
        method = c["rcwa_method"]
        local = method != "full"
        adaptive = c["rcwa_adaptive"]
        backend = c["compute_backend"]
        workers = _worker_hint(backend, c["rcwa_eig"])
        self.worker_note.setText(workers)
        self.controls["rcwa_workers"].setToolTip(workers)
        if backend == "cpu":
            hint = "当前后端只用 CPU。"
            if c["rcwa_eig"] == "gpu":
                hint += "已保留 GPU 特征分解设置，需将计算后端切换为「自动」或「GPU」才会生效。"
        elif c["rcwa_eig"] == "cpu":
            hint = "一般特征分解固定用 CPU，矩阵乘法与线性方程求解仍按计算后端运行。"
        elif c["rcwa_eig"] == "gpu":
            hint = "已强制使用 GPU 特征分解，缺少较新版 cuSOLVER Xgeev 时会报错。"
        else:
            hint = "一般特征分解跟随计算后端。GPU 缺少 cuSOLVER Xgeev 时，自动使用 CPU 分解。"
        self.eig_note.setText(hint)
        self.controls["mask3d_on"].setEnabled(not c["em_on"])
        for key in ("rcwa_tile_nm", "rcwa_overlap"):
            self.controls[key].setEnabled(local)
        self.controls["rcwa_fraction"].setEnabled(method == "hybrid")
        self.controls["rcwa_tol"].setEnabled(adaptive)
        self.order_label.setText("阶数上限 h" if adaptive else "固定阶 h")
        self.controls["rcwa_order"].setAccessibleName(self.order_label.text())
        self.controls["rcwa_order"].setToolTip(
            "X、Y 各最多保留 ±h 阶。各光源从通光所需阶数起逐步增阶，实际阶数可低于上限 h。"
            if adaptive else "各光源均按固定阶 h 求解，X、Y 各保留 ±h 阶。")
        if local:
            hint = ("各块用 RCWA 求解并加权拼接。" if method == "tiles" else
                    f"边缘多的块优先用 RCWA（{c['rcwa_fraction']:.1%}，向上取整），其余忽略边缘耦合。")
            hint += f"边长含每侧 {c['rcwa_overlap']:.1%} 重叠。请用小窗口全域解复核跨块误差。"
        else:
            hint = "把整个窗口作为一个周期，适合小周期单元。窗口越大通常需要越高阶。"
        if adaptive:
            hint += "逐源增阶，收敛后可提前停止，实际阶数见逐源报告。"
            self.convergence.setText(
                f"覆盖显著频谱峰，且主峰后连续两次有效增阶的通光复谱变化均 ≤ {c['rcwa_tol']:.4g} 才判收敛。"
                "达到上限仍可能未收敛。")
        else:
            self.convergence.setText("固定阶只检查通光覆盖。运行后可在「RCWA 判定」查看源点，在「收敛检查」对比两阶实际成像。")
        self.method_note.setText(hint)
        try:
            self.required, message = self._rcwa_budget(c)
            short, warn = rcwa_status(c, self.required)
        except (TypeError, ValueError, ArithmeticError) as exc:
            self.required = None
            message = f"无法评估通光阶数。{exc}"
            short = "无法评估 RCWA 阶数，请查看「RCWA 掩模」中的提示。"
            warn = True
        self.budget.setText(message)
        self.notice.setText(short)
        self.notice.setVisible(c["em_on"])
        style = "alert" if warn else "info"
        for label in (self.budget, self.notice):
            if label.objectName() != style:
                label.setObjectName(style)
                label.style().unpolish(label)
                label.style().polish(label)

    def select_array(self, index):
        key = self.kind.itemData(index)
        self.stack.setCurrentIndex(index)
        hint = _ARRAYS[key][1]
        if key == "source_jones" and self.nsrc is not None:
            hint = f"当前共 {self.nsrc} 个正权源。" + hint
        self.array_help.setText(hint)
        if key not in self.loaded:
            self.loaded.add(key)
            if self.base.get(key) is not None:
                with QSignalBlocker(self.texts[key]):
                    self.texts[key].setPlainText(_json(self.base[key]))

    def template(self, key):
        if key == "source_jones":
            if self.nsrc is None:
                raise ValueError(self.order_error)
            return [[[1, 0], [0, 0]] for _ in range(self.nsrc)]
        identity = [[[1, 0], [0, 0]], [[0, 0], [1, 0]]]
        return {"jones_map": [[identity, identity], [identity, identity]],
                "ml_layers": [[.999, .00182, 4.17], [.923, .00622, 2.78]],
                "ml_substrate": [.999, .00182]}[key]

    def fill_template(self):
        key = self.kind.currentData()
        try:
            self.texts[key].selectAll()
            self.texts[key].insertPlainText(_json(self.template(key)))
        except ValueError as exc:
            Q.QMessageBox.warning(self, "无法生成模板", str(exc))

    def save_template(self):
        key = self.kind.currentData()
        path, _ = Q.QFileDialog.getSaveFileName(self, "保存本项模板", f"{key}.json", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(_json({key: self.template(key)}) + "\n", encoding="utf-8")
            except (ValueError, OSError) as exc:
                Q.QMessageBox.warning(self, "无法保存模板", str(exc))

    def import_file(self):
        path, _ = Q.QFileDialog.getOpenFileName(self, "导入自定义数组", "", "JSON (*.json)")
        if not path:
            return
        try:
            data = _parse(Path(path).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                data = {self.kind.currentData(): data}
            if not data or data.keys() - _ARRAYS.keys():
                raise ValueError("请导入单项值，或仅含 jones_map、source_jones、ml_layers、ml_substrate 的对象。")
            # 先检查整份文件。任一字段有误时，不覆盖此前的草稿。
            for key, value in data.items():
                self._validate_array(key, value)
            encoded = {key: _json(value) for key, value in data.items()}
        except (OSError, ValueError, TypeError, OverflowError, RecursionError) as exc:
            Q.QMessageBox.warning(self, "无法导入数组", str(exc))
            return
        for key, text in encoded.items():
            self.texts[key].setPlainText(text)
        self.kind.setCurrentIndex(self.kind.findData(next(iter(data))))

    @staticmethod
    def _validate_array(key, value):
        if key != "ml_substrate" and not isinstance(value, list):
            raise ValueError(f"{key} 应为 JSON 数组。")
        try:
            precision.validate({key: value})
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{_ARRAYS[key][0]} 数据无效。{_ARRAYS[key][1]}\n{exc}") from exc

    def config(self):
        out = self._settings()
        for key, widget in self.controls.items():
            if isinstance(widget, Q.QLineEdit):
                try:
                    title = widget.accessibleName()
                    out[key] = _number(widget, title)
                    positive = key in ("absorber_n", "image_etc_span")
                    if out[key] < 0 or (positive and out[key] == 0):
                        raise ValueError(title + ("须大于零。" if positive else "不能为负。"))
                except ValueError:
                    self.tabs.setCurrentIndex(2 if key.startswith("absorber") else 4)
                    widget.setFocus()
                    widget.selectAll()
                    raise
        if out["image_etc_on"] and not any(out[k] for k in
                ("image_cd_weight", "image_epe_weight", "image_focus_weight", "image_msd_weight")):
            self.tabs.setCurrentIndex(4)
            raise ValueError("启用成像 ETC 时，至少一项质量权重须大于零。")
        try:
            out["mirror_pose"] = [_number(cell, cell.accessibleName()) for cell in self.pose]
        except ValueError:
            self.tabs.setCurrentIndex(3)
            raise
        for key in _ARRAYS:
            try:
                if key in self.changed:
                    raw = self.texts[key].toPlainText().strip()
                    if raw:
                        out[key] = _parse(raw)
                        self._validate_array(key, out[key])
                    else:
                        out.pop(key, None)
                if key == "source_jones" and out["jones_on"] and out.get(key) is not None:
                    n = len(out[key])
                    if n and self.nsrc is not None and n != self.nsrc:
                        raise ValueError(f"逐源偏振有 {n} 项，当前照明有 {self.nsrc} 个正权源。请按正权源顺序逐项填写。")
            except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                self.tabs.setCurrentIndex(1)
                self.kind.setCurrentIndex(self.kind.findData(key))
                self.texts[key].setFocus()
                raise ValueError(f"{key} · {exc}") from exc
        precision.validate(out)
        return out

    def accept(self):
        try:
            self.result_config = self.config()
        except (ValueError, TypeError, OverflowError) as exc:
            Q.QMessageBox.warning(self, "无法应用高级模型设置", str(exc))
            return
        super().accept()


def edit(parent, c):
    """返回通过校验的完整配置副本，取消或关闭返回 None。"""
    dialog = Editor(parent, c)
    try:
        return dialog.result_config if dialog.exec() == Q.QDialog.Accepted else None
    finally:
        dialog.deleteLater()
