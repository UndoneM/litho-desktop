"""同一曝光条件下，逐项检查空间、照明和扫描离散误差。"""
from copy import deepcopy
from threading import Event

import numpy as np
from scipy import fft
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QProgressBar,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from litho.core import precision
from litho.imaging import compute_backend
import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.imaging.source as source
import litho.imaging.zernike as zernike
from litho.optimization.illumination_solve import covered, has_states, rcwa_report


def _counts(c):
    n = c.get("n", 256)
    scans = c.get("scan_count", 5) if c.get("scan_on", True) else 1
    if n not in (128, 256, 512, 1024):
        raise ValueError("对比支持 128、256、512、1024 网格")
    if not 1 <= scans <= 65:
        raise ValueError("扫描积分限 1 至 65 点")
    if c.get("source") == "custom" and len(c.get("source_points", [])) > 512:
        raise ValueError("自定义照明限 512 点")
    if c.get("pattern") == "dot" and c.get("count", 3) > 32:
        raise ValueError("对比限每边 32 个圆点")
    if c.get("pattern") == "custom":
        data = c.get("layout", [])
        shapes = data.get("shapes", []) if isinstance(data, dict) else data
        if len(shapes) > 2048:
            raise ValueError("对比限 2048 个自绘图元")
    points = source.samples(c)
    beams = len(points)
    if beams > 512 or beams * scans > 4096:
        raise ValueError("照明限 512 点，光源与扫描点数乘积限 4096")
    if c.get("em_on"):
        # 加密网格会改变像素取整后的局部周期，照明加密也可能引入新的斜入射方向。
        covered(c, points, fixed=True)
    # 分区只改变掩模求解的周期，成像仍按全域通光带宽逐源、逐场积分。
    width = 2 * int(2 * float(c.get("size", 256)) * float(c.get("na", .33))
                    / float(c.get("wavelength", 13.5))) + 1
    channels = {"scalar": 1, "unpolarized": 6}.get(c.get("polarization", "scalar"), 3)
    if width ** 2 * beams * scans * channels > 32_000_000:
        raise ValueError("衍射级次与采样点数过多，超出单项计算预算")
    return n, beams, scans


def _refinements(c, counts):
    n, beams, scans = counts
    yield "网格加密", {"n": n * 2}, ""
    # 对称求积会取整，尤其少量多极光源翻倍后可能仍是原点集。
    change = {}
    if not has_states(c) and c.get("source") not in ("custom", "point"):
        count = int(c.get("source_count", 21))
        while count < 65536:
            count = min(65536, count * 2)
            actual = len(source.samples(dict(c, source_count=count)))
            if actual > beams:
                change = {"source_count": count}
                break
            if count >= 512:
                break
    reason = "逐源偏振 source_jones 固定，无法增加采样点" if has_states(c) else "离散光源固定，无法增加采样点"
    yield "照明加密", change, "" if change else reason
    if not c.get("scan_on", True):
        yield "扫描加密", {}, "扫描已关闭"
    else:
        change = {"scan_count": scans * 2}
        if c.get('slit_map_on'):
            from litho.imaging.slit_profile import resize_map
            change['slit_map'] = resize_map(c['slit_map'], scans * 2)
        elif scans * 2 <= 65 and c.get("profile") == "custom":
            weights = np.asarray(c["weights"])[:, None]
            change["weights"] = zernike.resample(weights, scans * 2)[:, 0].tolist()
        yield "扫描加密", change, ""


def _aligned(image, n, backend="cpu"):
    """光学强度带宽低于基准 Nyquist。截取频谱并补偿两网格首像素中心差。"""
    m = len(image)
    if m == n:
        return image
    k = fft.fftfreq(n, 1 / n).astype(int)
    phase = np.exp(1j * np.pi * k * (1 / n - 1 / m))
    cfg = {"compute_backend": backend}
    spectrum = compute_backend.fft2(image, cfg)[np.ix_(k, k)]
    spectrum *= phase[:, None] * phase * (n / m)**2
    return compute_backend.fft2(spectrum, cfg, inverse=True).real


def _check(cancel):
    if cancel():
        raise InterruptedError("已取消对比")


def _simulate(c, cancel):
    mask = layout.raster(c)
    _check(cancel)
    engine = optics.Optics(c, mask, cancel=cancel)
    image = engine.image(c.get("focus", 0))
    report = rcwa_report(engine)[0] if c.get("em_on") else ""
    del engine
    _check(cancel)
    developed = resist.develop(c, image, c.get("dose", 40), stochastic=False)
    _check(cancel)
    target = c.get("target", "both") if c.get("pattern", "HV") == "HV" else "both"
    measurement = resist.measure(c, mask, developed)["all" if target == "both" else target]
    _check(cancel)
    cd = float(measurement["cd"]) if measurement["valid"] else np.nan
    return image, cd, " · ".join(filter(None, (measurement.get("reason"), report)))


def _preview(delta, peak):
    # 全图最大绝对差作为色标。蓝色为负，橙色为正。
    value = delta / max(peak, 1e-12)
    rgb = 248 - np.maximum(value, 0)[..., None] * [2, 132, 222]
    rgb -= np.maximum(-value, 0)[..., None] * [227, 132, 52]
    return np.rint(rgb).astype(np.uint8)


def compare(c, progress=lambda fraction, message: None, cancel=lambda: False):
    """返回基准和三个单项结果。仅保留缩略图及可单独应用的配置差异。"""
    _check(cancel)
    precision.validate(c)
    base = dict(c, stochastic_on=False)
    counts = _counts(base)
    progress(0., "正在计算基准")
    _check(cancel)
    ref, cd, reason = _simulate(base, cancel)
    rows = [dict(name="当前基准", counts=counts, cd=cd, reason=reason, change={})]
    for i, (name, change, skip) in enumerate(_refinements(base, counts), 1):
        progress(i / 4, name)
        _check(cancel)
        row = dict(name=name, change={}, skip=skip)
        rows.append(row)
        if skip:
            continue
        trial = dict(base, **change)
        try:
            row["counts"] = _counts(trial)
            image, value, reason = _simulate(trial, cancel)
        except ValueError as error:
            row["skip"] = str(error)
            continue
        delta = _aligned(image, counts[0], base.get("compute_backend", "cpu")) - ref
        peak = float(np.max(np.abs(delta)))
        step = max(1, counts[0] // 256)
        thumb = delta.reshape(counts[0]//step, step, -1, step).mean(axis=(1, 3))
        row.update(change=change, cd=value, reason=reason, dcd=value-cd,
                   rms=float(np.sqrt(np.mean(delta**2))), peak=peak,
                   preview=_preview(thumb, peak))
        del image, delta
    _check(cancel)
    progress(1., "对比完成")
    return rows


class _Worker(QThread):
    progress = Signal(float, str)

    def __init__(self, parent, config):
        super().__init__(parent)
        self.config = config
        self.stop = Event()
        self.rows = []
        self.error = ""

    def run(self):
        try:
            self.rows = compare(self.config, self.progress.emit, self.stop.is_set)
        except InterruptedError:
            self.stop.set()
        except Exception as error:
            self.error = str(error) or type(error).__name__


class Editor(QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.config = deepcopy(c)
        self.worker = None
        self.closing = False
        self.rows = []
        self.setWindowTitle("数值收敛对比")
        self.resize(910, 560)
        self.setStyleSheet("""
            QDialog { background:#f2f8fc; }
            QLabel, QTableWidget, QPushButton, QProgressBar { color:#153452; font-size:14px; }
            QTableWidget, QProgressBar { background:white; border:1px solid #ccdfe9; }
            QTableWidget { selection-background-color:#d2f4f3; selection-color:#103656; }
            QHeaderView::section { background:#e1eef6; color:#153452; border:none; padding:8px; }
            QPushButton { background:white; border:1px solid #b4cedc; border-radius:5px; padding:7px 16px; }
            QPushButton#primary, QProgressBar::chunk { background:#007e83; color:white; }
            QPushButton:disabled { background:#e3edf2; color:#748799; }
        """)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 18, 22, 18)
        box.setSpacing(12)
        box.addWidget(QLabel("<b>单项采样加密</b>　每次仅改变一项，保持版图、视场和曝光条件一致，关闭随机噪声。"))
        self.table = QTableWidget(4, 7)
        self.table.setHorizontalHeaderLabels(
            ["方案", "网格边长", "光源点 / 扫描点", "CD (nm)", "ΔCD (nm)", "ΔI 均方根", "最大 |ΔI|"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(178)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        box.addWidget(self.table)
        panel = QHBoxLayout()
        self.preview = QLabel("光强差分图")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedSize(180, 180)
        self.preview.setStyleSheet("background:#fff; border:1px solid #d5e5ee")
        panel.addWidget(self.preview)
        info = QVBoxLayout()
        self.detail = QLabel("点击「开始对比」计算，选中加密行可查看差分图或采用该项设置。")
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setWordWrap(True)
        info.addWidget(self.detail)
        target = c.get("target", "both") if c.get("pattern", "HV") == "HV" else "both"
        info.addWidget(QLabel(
            f"离焦 {c.get('focus', 0)} nm　剂量 {c.get('dose', 40)} mJ/cm²　"
            f"CD 目标 {'全部' if target == 'both' else target}\n"
            "差值为加密值减基准值。CD 在各自网格测量，无法测量时显示「—」。\n"
            "光强按全亮场归一，在基准像素中心比较。蓝色为负，橙色为正。\n"
            "色标为 ±最大 |ΔI|（下限 10⁻¹²）。单次差值仅反映采样敏感性。\n"
            "上限为 1024² 网格、512 个光源点、65 个扫描点，超预算项跳过。"))
        panel.addLayout(info, 1)
        box.addLayout(panel)
        controls = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self.start = QPushButton("开始对比")
        self.start.setObjectName("primary")
        self.apply = QPushButton("采用所选加密")
        self.apply.setEnabled(False)
        self.close_button = QPushButton("关闭")
        controls.addWidget(self.bar, 1)
        for button in (self.start, self.apply, self.close_button):
            controls.addWidget(button)
        box.addLayout(controls)
        self.start.clicked.connect(self._start)
        self.apply.clicked.connect(self.accept)
        self.close_button.clicked.connect(self.reject)
        self.table.itemSelectionChanged.connect(self._select)

    def _start(self):
        if self.worker:
            return
        self.rows = []
        self.table.clearSelection()
        self.table.clearContents()
        self._select()
        self.start.setEnabled(False)
        self.close_button.setText("取消计算并关闭")
        self._progress(0, "正在准备对比")
        self.worker = _Worker(self, self.config)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _progress(self, fraction, message):
        if not self.closing:
            self.bar.setValue(round(fraction * 100))
            self.detail.setText(message)

    def _finished(self):
        worker = self.worker
        worker.wait()
        self.worker = None
        worker.deleteLater()
        if self.closing:
            super().reject()
            return
        self.start.setEnabled(True)
        self.close_button.setText("关闭")
        if worker.error or not worker.rows:
            self.detail.setText(worker.error or "计算取消")
            return
        self.rows = worker.rows
        chosen = None
        for i, row in enumerate(self.rows):
            values = [row["name"]] + ["—"] * 6
            if "counts" in row:
                n, beams, scans = row["counts"]
                values[1:3] = [str(n), f"{beams} / {scans}"]
            for j, key in enumerate(("cd", "dcd", "rms", "peak"), 3):
                if np.isfinite(row.get(key, np.nan)):
                    values[j] = f"{row[key]:.6g}"
            if row.get("skip"):
                values[3] = "已跳过"
            elif i and chosen is None:
                chosen = i
            for j, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(row.get("skip") or row.get("reason", ""))
                self.table.setItem(i, j, item)
        self.table.selectRow(chosen or 1)

    def _selected(self):
        selected = self.table.selectedItems()
        return self.rows[selected[0].row()] if selected and self.rows else {}

    def _select(self):
        row = self._selected()
        self.apply.setEnabled(bool(row.get("change")))
        self.preview.setText("光强差分图")
        if "preview" in row:
            rgb = row["preview"]
            h, w, _ = rgb.shape
            img = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
            self.preview.setPixmap(QPixmap.fromImage(img).scaled(
                176, 176, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if row:
            note = row.get("skip") or row.get("reason") or "选中加密方案可单独采用该项采样设置。"
            self.detail.setText(f"{row['name']}　{note}")

    def accept(self):
        change = self._selected().get("change")
        if change and not self.worker:
            self.config.update(change)
            super().accept()

    def reject(self):
        if self.worker:
            self.closing = True
            self.worker.stop.set()
            self.detail.setText("正在取消计算…")
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)


def edit(parent, c):
    dialog = Editor(parent, c)
    try:
        return dialog.config if dialog.exec() == QDialog.Accepted else None
    finally:
        if dialog.worker:
            dialog.worker.stop.set()
            dialog.worker.wait()
        dialog.deleteLater()
