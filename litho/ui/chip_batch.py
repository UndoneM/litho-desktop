"""全芯片分块研究任务。原生 GDS 解析与批处理均在独立进程中运行。"""
import math
import multiprocessing
from pathlib import Path
import time

from PySide6 import QtCore as C, QtGui as G, QtWidgets as Q
from PySide6.QtCore import Qt

from litho.core import config


_ACTIONS = {"catalog": "导入目录", "inspect": "检查版图", "prepare": "生成任务",
            "work": "本机 Worker", "merge": "合并结果"}


def _layer(text):
    if not text.strip():
        return None
    parts = [v.strip() for v in text.split("/")]
    if len(parts) not in (1, 2) or not all(v.isdecimal() and len(v) <= 5 and int(v) <= 65535 for v in parts):
        raise ValueError("请填层号或层号/数据类型，如 1 或 1/0，取值 0–65535。")
    return int(parts[0]) if len(parts) == 1 else tuple(map(int, parts))


def _inspect(path, top, layer, mag, cancel, progress):
    from litho.cad.gds_worker import read_library
    from litho.cad.gds_window import WindowIndex
    from litho.cad.gds_navigation import navigation_bounds

    progress(0., "读取掩模 GDS…")
    lib = read_library(path)
    tops = lib.top_level()
    if top is None and len(tops) == 1:
        top = tops[0].name
    cell = next((t for t in lib.cells if t.name == top), None)
    if cell is None:
        raise ValueError("请指定顶层单元。可选 " + "、".join(t.name for t in tops[:20]))

    def report(f):
        if cancel():
            raise InterruptedError
        progress(.1 + .85*f, "建立层级索引…")

    report(0.)
    index = WindowIndex(cell, report, _from_gds=True)
    specs = lib.layers_and_datatypes()
    selected = specs
    if isinstance(layer, int):
        selected = [p for p in specs if p[0] == layer]
    elif layer is not None:
        selected = [layer]
    bounds = navigation_bounds(index, selected)
    if bounds is None:
        raise ValueError("该单元内没有所选图形。文件中的图层有 " +
                         "、".join(f"{a}/{b}" for a, b in sorted(specs)[:20]))
    x, y, u, v = bounds
    return dict(top=top, width=u/mag-x/mag, height=v/mag-y/mag,
                layers=", ".join(f"{a}/{b}" for a, b in sorted(specs)[:20]))


def _execute(action, params, cancel, progress):
    if action == "catalog":
        paths = []
        for p in Path(params["directory"]).iterdir():
            if cancel():
                raise InterruptedError
            if p.suffix.lower() in (".gds", ".gdsii", ".str") and p.is_file():
                paths.append(str(p))
        if not paths:
            raise ValueError("目录中未找到 GDSII 文件，请选择直接包含版图文件的目录。")
        return sorted(paths, key=str.casefold)
    if action == "inspect":
        return _inspect(**params, cancel=cancel, progress=progress)

    from litho.distributed import batch

    if action == "prepare":
        return batch.prepare(**params, cancel=cancel, progress=progress)
    if action == "work":
        return batch.work(params["folder"], cancel=cancel, progress=progress)
    return batch.merge(params["folder"], cancel=cancel, progress=progress)


def _run(pipe, stop, action, params):
    last = 0.
    previous = ""

    def progress(fraction, message):
        nonlocal last, previous
        now = time.monotonic()
        if now - last >= .08 or fraction == 1. or (message != previous and now - last >= .03):
            pipe.send(("progress", (float(fraction), str(message))))
            last, previous = now, message

    with pipe:
        try:
            if stop.is_set():
                raise InterruptedError
            result = _execute(action, params, stop.is_set, progress)
            if action in ("catalog", "inspect") and stop.is_set():
                raise InterruptedError
            pipe.send(("result", result))
        except InterruptedError:
            pipe.send(("cancel", None))
        except Exception as exc:
            pipe.send(("error", str(exc) or type(exc).__name__))


def _pixels(value):
    # 单位换算后刚好落在像素边界的版图，不应被多算一行或一列。
    nearest = round(value)
    return nearest if nearest > 0 and abs(value-nearest) <= 8*math.ulp(value) else math.ceil(value)


def _size(value):
    for unit in ("KiB", "MiB", "GiB", "TiB", "PiB"):
        value /= 1024
        if value < 1024:
            break
    return f"{value:.3g} {unit}"


_STYLE = """
QDialog#chipBatch, QWidget#batchPage {background:#edf2f6}
QFrame#card {background:white; border:1px solid #d6e1ea; border-radius:7px}
QLabel {color:#456175; font-size:13px}
QLabel#title {color:#123650; font-size:20px; font-weight:700}
QLabel#head {color:#153f54; font-size:14px; font-weight:700}
QLabel#metric {color:#006e68; font-size:16px; font-weight:700}
QLabel#risk {color:#915100; background:#fff3d9; border-radius:5px; padding:7px}
QPushButton {background:white; color:#173e56; border:1px solid #c3d2de;
             border-radius:5px; padding:6px 10px}
QPushButton:hover {background:#e3f6f3; border-color:#28a397}
QPushButton#primary {background:#007e77; color:white; font-weight:700; border-color:#007e77}
QPushButton#primary:hover {background:#006863}
QPushButton:disabled, QPushButton#primary:disabled {background:#edf2f5; color:#8193a2; border-color:#dfe6ed}
QComboBox, QLineEdit, QDoubleSpinBox, QPlainTextEdit {
    background:white; color:#19334a; border:1px solid #c6d4df; padding:4px; border-radius:4px}
QComboBox QLineEdit {border:0; padding:0}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {border-color:#00887f}
QProgressBar {background:#d3e1ea; border:0; border-radius:3px; max-height:7px}
QProgressBar::chunk {background:#00a297; border-radius:3px}
"""


def _label(text, name="", wrap=False):
    w = Q.QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def _button(text, action, primary=False):
    w = Q.QPushButton(text)
    w.setAutoDefault(False)
    w.setCursor(Qt.PointingHandCursor)
    if primary:
        w.setObjectName("primary")
    w.clicked.connect(lambda: action())
    return w


def _row(layout, *items):
    row = Q.QHBoxLayout()
    for item in items:
        if item is None:
            row.addStretch()
        else:
            row.addWidget(item)
    layout.addLayout(row)
    return row


def _card(layout):
    frame = Q.QFrame()
    frame.setObjectName("card")
    layout.addWidget(frame)
    box = Q.QVBoxLayout(frame)
    box.setContentsMargins(14, 11, 14, 11)
    box.setSpacing(8)
    return box


def _nm(value, minimum):
    w = Q.QDoubleSpinBox()
    w.setDecimals(3)
    w.setRange(minimum, config.MAX_SIZE_NM)
    w.setValue(value)
    w.setSingleStep(16)
    w.setSuffix(" nm")
    return w


class _Job(C.QThread):
    tick = C.Signal(float, str)

    def __init__(self, parent, action, params):
        super().__init__(parent)
        self.action, self.params = action, params
        self.output = None
        self.error = ""
        self.image = G.QImage()

    def run(self):
        # 启动、配置序列化、共享盘 I/O 及等待退出也不能占用 GUI 线程。
        try:
            ctx = multiprocessing.get_context("spawn")
            reader, writer = ctx.Pipe(duplex=False)
            with reader, writer:
                stop = ctx.Event()
                proc = ctx.Process(target=_run, args=(writer, stop, self.action, self.params))
                proc.start()
                writer.close()
                try:
                    while True:
                        if self.isInterruptionRequested():
                            stop.set()
                        if not reader.poll(.08):
                            if not proc.is_alive():
                                break
                            continue
                        kind, data = reader.recv()
                        if kind == "progress":
                            self.tick.emit(*data)
                        elif kind == "result":
                            self.output = data
                            break
                        elif kind == "error":
                            self.error = data
                            break
                        else:
                            return
                except EOFError:
                    pass
                finally:
                    proc.join()
                    proc.close()
            if self.output is None and not self.error:
                self.error = "后台进程意外退出，请检查版图文件与可用内存。"
            if self.action == "merge" and self.output and self.output.get("status", "complete") == "complete":
                self.image = _overview(self.params["folder"], self.output)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def _overview(folder, result):
    value = result.get("preview") or result.get("overview")
    if not value:
        return G.QImage()
    path = Path(value)
    if not path.is_absolute() and not path.is_file():
        path = Path(folder) / path
    return G.QImage(str(path))


def _length(v):
    return f"{v:,.3f}".rstrip("0").rstrip(".")


class _Preview(Q.QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(Q.QSizePolicy.Ignored, Q.QSizePolicy.Ignored)
        self.setWordWrap(True)
        self.image = None
        self.setText("合并后在这里查看结果。")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def fit(self):
        if self.image is not None:
            self.setPixmap(self.image.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class _TileList(Q.QWidget):
    """按批次全局网格定位，只展开一页，编号与后端热点 CSV 一致。"""
    PAGE = 100

    def __init__(self):
        super().__init__()
        self.data = None
        box = Q.QVBoxLayout(self)
        box.setContentsMargins(0, 4, 0, 0)
        self.first = Q.QLineEdit("0")
        self.first.setMaxLength(19)
        self.first.setMaximumWidth(160)
        self.first.setValidator(G.QRegularExpressionValidator(C.QRegularExpression("[0-9]+")))
        self.first.returnPressed.connect(self.locate)
        self.count = _label("")
        self.back = _button("上一页", lambda: self.show_page(self.start-self.PAGE))
        self.next = _button("下一页", lambda: self.show_page(self.start+self.PAGE))
        _row(box, _label("起始编号"), self.first, _button("定位", self.locate),
             self.count, None, self.back, self.next)
        self.table = Q.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["分块编号", "列 / 行", "X 范围 / nm", "Y 范围 / nm", "核验结果"])
        self.table.horizontalHeader().setSectionResizeMode(Q.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(Q.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(Q.QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setToolTip("晶圆侧核心区，不含重叠。编号、列、行均从 0 开始。仅列出本次后端明确报告的状态。")
        box.addWidget(self.table)

    def locate(self):
        self.show_page(int(self.first.text() or 0))

    def show_page(self, start):
        job = self.data
        total = job["total"]
        self.start = max(0, min(start, total-1))
        end = min(total, self.start+self.PAGE)
        self.first.setText(str(self.start))
        self.back.setEnabled(self.start > 0)
        self.next.setEnabled(end < total)
        self.count.setText(f"共 {total:,} 块")
        self.table.setRowCount(end-self.start)
        x, y, right, top = job["bounds_nm"]
        core = job["core_nm"]
        known = {i: "缺块" for i in job.get("missing_tiles", [])}
        known.update({e["tile"]: "异常" for e in job.get("errors", [])})
        state = "已核验" if job.get("status") == "complete" and "preview" in job else "未核验"
        for r, i in enumerate(range(self.start, end)):
            row, col = divmod(i, job["nx"])
            a, b = x+col*core, y+row*core
            values = (str(i), f"{col} / {row}", f"{_length(a)} … {_length(min(a+core, right))}",
                      f"{_length(b)} … {_length(min(b+core, top))}", known.get(i, state))
            for column, value in enumerate(values):
                item = Q.QTableWidgetItem(value)
                item.setToolTip(value)
                self.table.setItem(r, column, item)
        self.table.scrollToTop()


class ChipBatchDialog(Q.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        if Q.QApplication.platformName() == "offscreen" and not G.QFontDatabase.families():
            G.QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        self.setWindowTitle("计算光刻研究工具 · 全芯片分块")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        self.setObjectName("chipBatch")
        self.setStyleSheet(_STYLE)
        # 批处理以磁盘上的 GDS 为输入，避免复制主窗可能很大的编辑中版图。
        self.cfg = config.snapshot({k: v for k, v in c.items()
                                    if k not in ("layout", "mask_reference", "reticle", "scan12c")
                                    and not k.startswith("_")})
        self.mag = float(c.get("mag", 4.))
        self.pitch = float(c.get("size", 256.)) / int(c.get("n", 256))
        self.job = self.extent = None
        self.closing = False
        self.closing_parent = False
        outer = Q.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = Q.QScrollArea()
        scroll.setFrameShape(Q.QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        page = Q.QWidget()
        page.setObjectName("batchPage")
        scroll.setWidget(page)
        root = Q.QVBoxLayout(page)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(9)
        _row(root, _label("全芯片分块", "title"), None,
             _label(f"晶圆侧 nm    ·    掩模坐标 ÷ {self.mag:g}    ·    输入采样间距 {self.pitch:g} nm"))
        root.addWidget(_label("仅供研究，非工业签核工具。百毫米级版图无法一键算完，请先用小区域验证耗时、存储和拼接误差。",
                              "risk", True))
        self.inputs = Q.QWidget()
        self.inputs.setSizePolicy(Q.QSizePolicy.Preferred, Q.QSizePolicy.Minimum)
        form = Q.QVBoxLayout(self.inputs)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(9)
        root.addWidget(self.inputs)
        source = _card(form)
        _row(source, _label("01    导入掩模版图", "head"), None,
             _label("目录内每次选一个文件"), _button("选择 GDS", self._choose_file),
             _button("导入目录", self._choose_directory))
        self.gds = Q.QComboBox()
        self.gds.setEditable(True)
        self.gds.setInsertPolicy(Q.QComboBox.NoInsert)
        self.gds.setSizeAdjustPolicy(Q.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.gds.setMinimumContentsLength(12)
        self.gds.setMaxVisibleItems(12)
        self.gds.lineEdit().setPlaceholderText("选择或输入 GDSII 文件路径")
        self.gds.setAccessibleName("掩模 GDS")
        self.top = Q.QLineEdit()
        self.top.setPlaceholderText("留空自动选择")
        self.layer = Q.QLineEdit()
        self.layer.setPlaceholderText("留空全部，如 1/0")
        self.layer.setToolTip("留空使用全部图层，输入 1 使用第 1 层，输入 1/0 限定数据类型。")
        self.layer.setMaximumWidth(145)
        _row(source, self.gds, _label("顶层"), self.top, _label("图层"), self.layer,
             _button("检查版图", self.inspect)).setStretch(0, 2)
        self.top.setMaximumWidth(155)
        self.core, self.halo = _nm(512., .001), _nm(64., 0.)
        self.core.setToolTip("参与合并的中心正方形边长，按晶圆侧计。")
        self.halo.setToolTip("每边额外计算的邻域宽度，用于减小块边界误差。")
        self.dimensions = _label("待检查版图", "metric", True)
        _row(source, _label("核心边长"), self.core, _label("单侧重叠"), self.halo,
             self.dimensions).setStretch(4, 1)
        self.dimensions.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.estimate = _label("", wrap=True)
        self.estimate.setToolTip("每个核心像素按两张单精度图和两张布尔图合计 10 字节估算。峰值内存还包括光学缓存和临时数组。")
        source.addWidget(self.estimate)
        self.warning = _label("", "risk", True)
        source.addWidget(self.warning)
        tasks = _card(form)
        self.folder = Q.QLineEdit()
        self.folder.setPlaceholderText("新任务使用独立空目录，加入已有任务直接选择其目录")
        self.folder.setAccessibleName("共享工作目录")
        self.folder.setToolTip("多机需使用同一版本。共享盘需支持跨主机文件锁和原子改名，各机盘符可以不同。")
        _row(tasks, _label("02    共享工作目录", "head"), self.folder, _button("浏览…", self._choose_folder))
        self.prepare_btn = _button("生成任务", self.prepare, True)
        self.prepare_btn.setToolTip("使用打开此窗口时的焦面、剂量与光学配置。主窗改参后，请重新打开此工具窗。")
        self.work_btn = _button("启动本机 Worker", self.work)
        self.merge_btn = _button("合并并查看概览", self.merge)
        _row(tasks, self.prepare_btn, _label("→"), self.work_btn, _label("→"), self.merge_btn,
             None, _label("已有任务从 Worker 或合并开始"))
        tasks.addWidget(_label("只生成一次任务。各机器选择同一共享目录，分别启动本机 Worker。等所有分块完成后再合并。", wrap=True))

        output = _card(root)
        root.setStretch(root.count()-1, 1)
        self.status = _label("选择 GDS 检查规模，或选择已有任务的共享目录。", wrap=True)
        self.percent = _label("", "head")
        self.cancel_btn = _button("取消", self.cancel)
        _row(output, _label("03    分块任务", "head"), self.status, self.percent, self.cancel_btn).setStretch(1, 1)
        self.progress = Q.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        output.addWidget(self.progress)
        self.summary = _label("", "head", True)
        self.summary.hide()
        output.addWidget(self.summary)
        self.tabs = Q.QTabWidget()
        self.tabs.setMinimumHeight(174)
        self.log = Q.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setPlaceholderText("此处记录版图检查、任务生成、Worker 进度与合并结果。取消只影响本机当前操作。")
        self.tabs.addTab(self.log, "任务记录")
        self.tiles = _TileList()
        self.tile_tab = self.tabs.addTab(self.tiles, "分块清单")
        self.tabs.setTabEnabled(self.tile_tab, False)
        self.preview = _Preview()
        self.tabs.addTab(self.preview, "合并概览")
        self.expand = _button("放大概览", self._expand)
        self.tabs.setCornerWidget(self.expand)
        self.expand.setEnabled(False)
        output.addWidget(self.tabs, 1)
        self.gds.currentTextChanged.connect(self._invalidate)
        self.top.textChanged.connect(self._invalidate)
        self.layer.textChanged.connect(self._invalidate)
        self.gds.activated.connect(self._selected)
        self.folder.textChanged.connect(self._folder_changed)
        self.core.valueChanged.connect(self._estimate)
        self.halo.valueChanged.connect(self._estimate)
        self._invalidate()
        screen = self.screen().availableGeometry()
        self.resize(min(970, screen.width()-32), min(760, screen.height()-55))
        if parent is not None:
            parent.installEventFilter(self)

    def eventFilter(self, obj, event):
        # 非模态工具窗仍持有运行中的线程时，推迟主窗退出，不在 GUI 线程等待。
        if event.type() == C.QEvent.Close and obj is self.parentWidget():
            if self.job is not None:
                event.ignore()
                self.closing_parent = True
                self.reject()
                return True
            self.close()
        return super().eventFilter(obj, event)

    def _selected(self):
        self.top.clear()
        self.layer.clear()
        self.inspect()

    def _choose_file(self):
        path, _ = Q.QFileDialog.getOpenFileName(self, "选择掩模版图", "", "GDSII (*.gds *.gdsii *.str)")
        if path:
            self._load_files([path])

    def _choose_directory(self):
        directory = Q.QFileDialog.getExistingDirectory(self, "导入 GDS 目录")
        if directory:
            self._start("catalog", directory=directory)

    def _choose_folder(self):
        directory = Q.QFileDialog.getExistingDirectory(self, "选择共享工作目录")
        if directory:
            self.folder.setText(directory)

    def _load_files(self, paths):
        self.gds.clear()
        self.gds.addItems(paths)
        self._selected()

    def _enable(self):
        idle = self.job is None
        self.inputs.setEnabled(idle)
        self.cancel_btn.setEnabled(not idle)
        has_folder = bool(self.folder.text().strip())
        self.prepare_btn.setEnabled(has_folder and bool(self.gds.currentText().strip()))
        self.work_btn.setEnabled(has_folder)
        self.merge_btn.setEnabled(has_folder)

    def _folder_changed(self):
        self._enable()
        self.progress.setValue(0)
        self.percent.clear()
        self.status.setText("新任务请先生成，已有任务可启动 Worker 或合并。")
        self.status.setToolTip("")
        self.summary.clear()
        self.summary.hide()
        self.tabs.setTabEnabled(self.tile_tab, False)
        self.tiles.data = None
        self.preview.image = None
        self.preview.setText("合并后在这里查看结果。")
        self.expand.setEnabled(False)
        self.tabs.setCurrentIndex(0)

    def _invalidate(self):
        self.extent = None
        self._enable()
        self._estimate()

    def _estimate(self):
        core, halo = self.core.value(), self.halo.value()
        pixels = _pixels(core/self.pitch)
        dx = core/pixels
        side = pixels + 2*_pixels(halo/dx)
        details = [f"含重叠 {side*dx:.6g} nm · {side:,}² 网格 · 间距 {dx:.5g} nm · 单块一张双精度图 {_size(8*side**2)}"]
        warnings = []
        if self.extent:
            width, height = self.extent
            w, h = _pixels(width/dx), _pixels(height/dx)
            nx, ny = (w+pixels-1)//pixels, (h+pixels-1)//pixels
            self.dimensions.setText(f"{_length(width)} × {_length(height)} nm")
            details.append(f"预计 {nx:,} × {ny:,} = {nx*ny:,} 块 · 全部核心区原始数组约 {_size(10*w*h)}，不含文件开销")
            if nx*ny > 2**63 - 3:
                warnings.append("超出批次可用编号范围，请缩小版图或增大核心边长。")
            elif nx*ny >= 100_000:
                warnings.append("大规模任务，建议先缩小版图并实测单块耗时。")
        else:
            self.dimensions.setText("待检查版图")
        if not 2 <= side <= 4096:
            warnings.append("单块网格须为 2–4096 格，请调整核心边长或重叠。")
        if 4*side*dx*self.cfg.get("na", .33)/self.cfg.get("wavelength", 13.5) >= side-1e-10:
            warnings.append("光学采样不足，请在主窗口减小输入采样间距。")
        if not halo:
            warnings.append("无重叠，边界误差风险高。")
        self.estimate.setText("\n".join(details))
        self.warning.setText(" ".join(warnings))
        self.warning.setVisible(bool(warnings))

    def _source(self):
        path = self.gds.currentText().strip()
        if not path:
            raise ValueError("请先选择掩模 GDS 文件。")
        return path, self.top.text().strip() or None, _layer(self.layer.text())

    def inspect(self):
        try:
            path, top, layer = self._source()
        except ValueError as exc:
            self._message(str(exc))
            return
        self._invalidate()
        self._start("inspect", path=path, top=top, layer=layer, mag=self.mag)

    def prepare(self):
        try:
            path, top, layer = self._source()
        except ValueError as exc:
            self._message(str(exc))
            return
        self._start("prepare", gds=path, folder=self.folder.text().strip(), config=self.cfg,
                    core_nm=self.core.value(), halo_nm=self.halo.value(), layer=layer, top=top)

    def work(self):
        self._start("work", folder=self.folder.text().strip())

    def merge(self):
        self._start("merge", folder=self.folder.text().strip())

    def _message(self, text):
        self.log.appendPlainText(text)
        self.status.setToolTip(text)
        self.status.setText(self.status.fontMetrics().elidedText(text.partition("\n")[0], Qt.ElideRight,
                                                                max(220, self.width()-305)))

    def _start(self, action, **params):
        if self.job is not None:
            return
        if "folder" in params:
            self._folder_changed()
        self.tabs.setCurrentIndex(0)
        self.progress.setRange(0, 0)
        self.percent.clear()
        self.log.appendPlainText(f"【{_ACTIONS[action]}】 {params.get('folder') or params.get('directory') or params.get('path')}")
        self._message("正在启动后台进程…")
        self.job = _Job(self, action, params)
        self.job.tick.connect(self._tick)
        self.job.finished.connect(self._finished)
        self._enable()
        self.job.start()

    def _tick(self, fraction, message):
        if self.job is None or self.job.isInterruptionRequested():
            return
        self._set_progress(fraction)
        if message and message != self.status.toolTip():
            self._message(message)

    def _set_progress(self, fraction):
        value = round(100*min(1., max(0., fraction)))
        self.progress.setRange(0, 100)
        self.progress.setValue(value)
        self.percent.setText(f"{value}%")

    def _finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        self._enable()
        if self.closing:
            if self.closing_parent:
                C.QTimer.singleShot(0, self.parentWidget().close)
            self.reject()
            return
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.percent.clear()
        action, data = job.action, job.output
        if job.error:
            if action in ("work", "merge") and "manifest.json" in job.error:
                self._message("无法读取任务清单，请选择包含 job 子目录的共享工作目录。\n" + job.error)
            else:
                self._message(f"{_ACTIONS[action]}失败 · {job.error}")
            return
        if data is None:
            self._message("已取消本机操作。请检查工作目录中的已有文件。")
            return
        self._set_progress(1.)
        if action == "catalog":
            self._message(f"导入 {len(data)} 个文件，请在下拉框切换版图。")
            self._load_files(data)
        elif action == "inspect":
            self.extent = data["width"], data["height"]
            self._estimate()
            self.log.appendPlainText(f"顶层 {data['top']} · 文件图层 {data['layers']}\n"
                                     f"{self.dimensions.text()} · {self.estimate.text()}")
            self._message("检查完成 · 确认规模后，选择共享工作目录并生成任务。")
        else:
            self._show_result(action, data, job.image)

    def _show_result(self, action, data, image):
        status = data.get("status", "complete")
        total, done = data.get("total"), data.get("done")
        if total and "bounds_nm" in data:
            x, y, u, v = data["bounds_nm"]
            info = [f"批次  {data.get('top', '')}    {_length(u-x)} × {_length(v-y)} nm",
                    f"{data['nx']:,} × {data['ny']:,} = {total:,} 块"]
            if done is not None:
                info.append(f"已完成 {done:,} 块")
            if "processed" in data:
                info.append(f"本机新增 {data['processed']:,} 块")
            self.summary.setText("    ·    ".join(info))
            self.summary.show()
            if "core_nm" in data:
                self.tiles.data = data
                self.tiles.show_page(0)
                self.tabs.setTabEnabled(self.tile_tab, True)
        if "manifest" in data and "pixel_nm" in data:
            self.log.appendPlainText(
                f"批次 {data['batch_id']}\n"
                f"单元 {data['top']} · 缩小倍率 {data['mag']:g} · 焦面 {data['focus_nm']:g} nm"
                f" · 剂量 {data['dose']:g} mJ/cm²\n"
                f"核心 {data['core_nm']:g} nm · 实际单侧重叠 {data['effective_halo_nm']:.6g} nm"
                f" · 间距 {data['pixel_nm']:.6g} nm · {data['width_px']:,} × {data['height_px']:,} 像素")
        for key, label in (("errors", "错误样例"), ("missing_tiles", "缺块编号示例"),
                           ("manifest", "任务清单"), ("summary", "汇总报告"), ("hotspots_csv", "热点表"),
                           ("preview", "显影概览"), ("preview_npz", "概览数据")):
            if data.get(key):
                self.log.appendPlainText(f"{label}    {data[key]}")
        if not data.get("manifest"):
            self.log.appendPlainText("\n".join(f"{k}    {v}" for k, v in data.items()))
        if status in ("failed", "busy", "incomplete", "pending"):
            if done is not None and total:
                self._set_progress(done/total)
            else:
                self.progress.setValue(0)
                self.percent.clear()
            messages = {
                "failed": f"失败 {data.get('failed', 0)} 块 · 查看错误后重新启动 Worker。",
                "busy": "其他机器正在合并，请稍后再试。",
                "pending": f"还有 {data.get('busy', 0)} 块被占用 · 等待其他 Worker 完成后再合并。",
                "incomplete": (f"损坏 {data['invalid']} 块" if data.get("invalid") else f"尚缺 {data.get('missing', 0)} 块")
                              + " · 请重新启动 Worker 补算后再合并。",
            }
            self._message(messages[status])
        elif action == "prepare":
            if self.tiles.data:
                self.tabs.setCurrentWidget(self.tiles)
            text = "复用已有批次" if data.get("reused") else "任务已生成"
            self._message(text + " · 各机器选择此目录启动 Worker。")
        elif action == "work":
            self._message("本机 Worker 已结束 · 请合并核验全部分块。")
        else:
            if "max_epe_nm" in data:
                limit = "（含下界估计）" if data.get("limited_tiles") else ""
                self.summary.setText(self.summary.text() + f"\n显影开口为白色    ·    热点 {data['hotspot_count']:,} 块"
                                     f"    ·    最大 EPE {data['max_epe_nm']:.5g} nm{limit}"
                                     f"    ·    不匹配像素 {data['mismatch_fraction']:.3%}")
            if image.isNull():
                self.preview.setText("未读取到概览图，请在任务记录中查看合并结果和输出路径。")
            else:
                self.preview.image = G.QPixmap.fromImage(image)
                self.expand.setEnabled(True)
            self.tabs.setCurrentWidget(self.preview)
            self.preview.fit()
            self._message("合并完成 · 详见任务记录与合并概览。")

    def _expand(self):
        if self.preview.image is None:
            return
        view = Q.QDialog(self)
        view.setWindowTitle("合并概览 · 晶圆侧显影开口")
        box = Q.QVBoxLayout(view)
        box.addWidget(_label(self.summary.text(), "head", True))
        scroll = Q.QScrollArea()
        scroll.setAlignment(Qt.AlignCenter)
        label = Q.QLabel()
        size = self.preview.image.size()
        available = self.screen().availableGeometry().size() * .8
        if size.width() < available.width() and size.height() < available.height():
            size.scale(available, Qt.KeepAspectRatio)
        label.setPixmap(self.preview.image.scaled(size, Qt.KeepAspectRatio, Qt.FastTransformation))
        label.adjustSize()
        scroll.setWidget(label)
        box.addWidget(scroll)
        view.resize(self.screen().availableGeometry().size() * .9)
        view.exec()
        view.deleteLater()

    def cancel(self):
        if self.job is not None:
            self.job.requestInterruption()
            self.cancel_btn.setEnabled(False)
            self._message("正在取消，等待本机后台进程安全退出…")

    def done(self, result):
        if self.job is not None:
            self.closing = True
            self.cancel()
            return
        super().done(result)


_windows = set()


def open_dialog(parent, c):
    """打开非模态任务窗，使用打开时的曝光参数快照。"""
    dialog = ChipBatchDialog(parent, c)
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    _windows.add(dialog)
    dialog.destroyed.connect(lambda: _windows.discard(dialog))
    dialog.show()
    return dialog
