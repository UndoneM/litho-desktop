"""显影光子统计。每次仅保留标量计量结果，原设计与空中像独立传入。"""
import csv
import io
from collections import Counter
from time import monotonic

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QRectF, QSaveFile, QIODevice
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

import litho.imaging.resist as resist
from litho.ui.ui_terms import METRIC_TIPS

METRICS = {"cd": "关键尺寸", "ler": "线边粗糙度", "lwr": "线宽粗糙度", "epe": "最大边缘位置误差"}
_METRIC_TIPS = {
    **METRIC_TIPS,
    "cd": METRIC_TIPS["cd"] + "\n每次试验按所选目标的测量截面取平均，再汇总各次试验的读数。",
}
GROUPS = {"all": "全部目标", "H": "H 方向", "V": "V 方向"}

# 双侧 95% Student t 临界值。大自由度使用下一档较小自由度，略保守。
_T95 = (0, 12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646,
        2.3060, 2.2622, 2.2281, 2.2010, 2.1788, 2.1604, 2.1448, 2.1315,
        2.1199, 2.1098, 2.1009, 2.0930, 2.0860, 2.0796, 2.0739, 2.0687,
        2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423)


def _summary(x):
    n = len(x)
    if not n:
        return (np.nan,) * 4
    mean = x.mean()
    if n == 1:
        return mean, np.nan, np.nan, np.nan
    df = n - 1
    t = (_T95[df] if df <= 30 else 2.0423 if df < 40 else 2.0211 if df < 60
         else 2.0003 if df < 120 else 1.9800 if df < 500 else 1.9648)
    sd = x.std(ddof=1)
    delta = t * sd / np.sqrt(n)
    return mean, sd, mean - delta, mean + delta


def _wilson(k, n):
    z = 1.96
    center = k + z*z/2
    half = z*np.sqrt(k*(1-k/n) + z*z/4)
    return max(0., (center-half)/(n+z*z)), min(1., (center+half)/(n+z*z))


class _Sampler(QThread):
    progress = Signal(int)

    def __init__(self, parent, c, mask, image, dose, count):
        super().__init__(parent)
        self.c, self.mask, self.image = c, mask, image
        self.dose, self.count = dose, count
        self.rows = []
        self.error = None

    def run(self):
        last = 0
        try:
            for i in range(self.count):
                if self.isInterruptionRequested():
                    break
                cfg = dict(self.c, seed=self.c.get("seed", 42) + i)
                developed = resist.develop(cfg, self.image, self.dose, stochastic=True)
                if self.isInterruptionRequested():
                    break
                measured = resist.measure(cfg, self.mask, developed)
                del developed
                self.rows.append((cfg["seed"], measured))
                now = monotonic()
                if now - last >= .08:
                    self.progress.emit(i + 1)
                    last = now
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def _csv_data(rows, dose, groups):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["试验", "种子", "剂量 (mJ/cm²)", "目标", "有效", "失效原因",
                     *(key.upper()+" (nm)" for key in METRICS)])
    for i, (seed, measured) in enumerate(rows, 1):
        for group in groups:
            r = measured[group]
            writer.writerow([i, seed, dose, group, int(r["valid"]), r.get("reason", ""),
                             *(r[k] if r["valid"] and np.isfinite(r[k]) else ""
                               for k in METRICS)])
    return buf.getvalue().encode("utf-8-sig")


class _Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(165)
        self.values = np.empty(0)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#f6fafc"))
        p.setPen(QColor("#456581"))
        x = self.values
        if not len(x):
            p.drawText(self.rect(), Qt.AlignCenter, "暂无可用读数")
            p.end()
            return
        counts, edges = np.histogram(x, bins=1 if np.ptp(x) == 0 else
                                     min(32, int(np.ceil(np.sqrt(len(x))))))
        width, height = self.width()-114, self.height()-66
        peak = int(counts.max())
        p.drawText(12, 17, f"频数（次）    有效读数 {len(x)}")
        for tick in sorted({0, peak//2, peak}):
            y = round(29 + height*(1-tick/peak))
            p.setPen(QColor("#d5e5ed"))
            p.drawLine(57, y, 57+width, y)
            p.setPen(QColor("#34556e"))
            p.drawText(0, y-10, 48, 20, Qt.AlignRight | Qt.AlignVCenter, str(tick))
        step = width/len(counts)
        for i, count in enumerate(counts):
            h = height*count/peak
            p.fillRect(QRectF(58+i*step, 29+height-h, step-2, h), QColor("#078d96"))
        for i in np.linspace(0, len(counts), min(6, len(counts)+1), dtype=int):
            p.drawText(QRectF(2+i*step, height+32, 110, 24), Qt.AlignCenter,
                       f"{edges[i]:.6g}")
        p.end()


class StatsDialog(QDialog):
    def __init__(self, parent, c, mask, image, dose):
        super().__init__(parent)
        self.setWindowTitle("计算光刻研究工具 · 显影计量与随机性分析")
        self.resize(860, 660)
        self.c, self.mask, self.image = dict(c), mask, image
        self.dose = dose if dose is not None else c.get("dose", 40)
        self.worker = None
        self.pending_close = False
        self.rows = []
        self.setStyleSheet("""
            QDialog { background:#f3f8fc }
            QWidget { color:#153452; font-size:14px }
            QLabel#title { font-size:21px; font-weight:bold }
            QLabel#ratio { color:#006e78; font-weight:bold }
            QSpinBox,QComboBox,QPushButton,QProgressBar {
                background:white; border:1px solid #c4dbe6; border-radius:5px;
                padding:5px 10px }
            QPushButton:hover { background:#dcf5f7 }
            QPushButton#run:enabled { background:#007b85; color:white }
            QWidget:disabled { color:#7993a4 }
            QProgressBar { padding:0; text-align:center }
            QProgressBar::chunk { background:#80ddd9 }
            QWidget#panel { background:white; border-radius:8px }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)
        title = QLabel("显影计量与随机性分析")
        title.setObjectName("title")
        root.addWidget(title)
        root.addWidget(QLabel(f"当前空中像   {len(image)} × {len(image)}     "
                              f"剂量 {self.dose:g} mJ/cm²     起始种子 {c.get('seed', 42)}"
                              "     每次种子递增 1，按原设计目标计量"))
        controls = QHBoxLayout()
        root.addLayout(controls)
        controls.addWidget(QLabel("试验次数"))
        self.count = QSpinBox()
        self.count.setRange(1, 10000)
        self.count.setValue(c.get("stats_trials", 50))
        controls.addWidget(self.count)
        self.start = QPushButton("开始采样")
        self.start.setObjectName("run")
        self.start.clicked.connect(self._start)
        controls.addWidget(self.start)
        self.cancel = QPushButton("取消采样")
        self.cancel.clicked.connect(self._cancel)
        self.cancel.setEnabled(False)
        controls.addWidget(self.cancel)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m")
        self.progress.setRange(0, self.count.value())
        self.progress.setValue(0)
        controls.addWidget(self.progress, 1)
        self.status = QLabel("固定空中像与剂量，重复进行泊松采样，模拟光子散粒噪声（Photon Shot Noise）。")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        panel = QWidget()
        panel.setObjectName("panel")
        root.addWidget(panel, 1)
        body = QVBoxLayout(panel)
        body.setContentsMargins(16, 12, 16, 12)
        line = QHBoxLayout()
        body.addLayout(line)
        self.group = QComboBox()
        self.group.addItem(GROUPS["all"], "all")
        self.group.currentIndexChanged.connect(self._refresh)
        line.addWidget(self.group)
        self.ratio = QLabel()
        self.ratio.setObjectName("ratio")
        line.addWidget(self.ratio, 1)
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        body.addWidget(self.reason)
        grid = QGridLayout()
        body.addLayout(grid)
        self.cells = []
        for i, key in enumerate((None, *METRICS)):
            row = []
            for j, heading in enumerate(("指标 (nm)", "读数", "均值", "样本标准差",
                                          "均值 95% 置信区间", "合并 3σ")):
                label = QLabel(heading if not i else "—")
                label.setAlignment(Qt.AlignCenter if j else Qt.AlignLeft | Qt.AlignVCenter)
                if not i:
                    label.setStyleSheet("background:#e8f4f8;padding:5px;color:#365875")
                grid.addWidget(label, i, j)
                row.append(label)
            if key:
                row[0].setToolTip(_METRIC_TIPS[key])
                self.cells.append(row)
        chart = QHBoxLayout()
        body.addLayout(chart)
        chart.addWidget(QLabel("读数分布 (nm)"))
        self.metric_box = QComboBox()
        for key, name in METRICS.items():
            self.metric_box.addItem(name, key)
            self.metric_box.setItemData(self.metric_box.count()-1, _METRIC_TIPS[key], Qt.ToolTipRole)
        self.metric_box.currentIndexChanged.connect(self._refresh)
        chart.addWidget(self.metric_box)
        chart.addStretch()
        self.hist = _Histogram()
        body.addWidget(self.hist, 1)
        note = QLabel("有效表示轮廓可计量，不代表工艺合格。有效率采用 Wilson 区间。"
                      "均值区间采用 t 近似，少于 2 个读数时留空。"
                      "LER、LWR 的合并 3σ 按有效读数的均方根计算。")
        note.setWordWrap(True)
        root.addWidget(note)
        bottom = QHBoxLayout()
        root.addLayout(bottom)
        bottom.addStretch()
        self.export = QPushButton("导出明细 CSV")
        self.export.setEnabled(False)
        self.export.clicked.connect(self._save)
        bottom.addWidget(self.export)
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        bottom.addWidget(close)
        self._refresh()

    def _start(self):
        if self.worker is not None:
            return
        self.rows = []
        self._refresh()
        self.start.setEnabled(False)
        self.count.setEnabled(False)
        self.export.setEnabled(False)
        self.cancel.setEnabled(True)
        self.progress.setRange(0, self.count.value())
        self.progress.setValue(0)
        self.status.setText("正在采样并提取显影轮廓…")
        self.worker = _Sampler(self, self.c, self.mask, self.image, self.dose, self.count.value())
        self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _cancel(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            self.status.setText("正在取消，等待当前计算结束…")

    def done(self, result):
        if self.worker is not None:
            self.pending_close = True
            self._cancel()
            return
        super().done(result)

    def _finished(self):
        job = self.worker
        job.wait()
        self.worker = None
        job.deleteLater()
        if self.pending_close:
            self.reject()
            return
        self.start.setEnabled(True)
        self.count.setEnabled(True)
        self.cancel.setEnabled(False)
        self.rows = job.rows
        n = len(self.rows)
        self.progress.setValue(n)
        self.export.setEnabled(bool(n))
        state = "完成" if n == job.count else "已取消，仅统计已完成试验"
        if job.error:
            state = "计算中断，" + job.error
        self.status.setText(f"{state}    {n} / {job.count} 次")
        if n:
            previous = self.group.currentData()
            self.group.blockSignals(True)
            self.group.clear()
            for key, name in GROUPS.items():
                entry = self.rows[0][1].get(key)
                if key == "all" or (entry and entry.get("reason") != "该方向无目标"):
                    self.group.addItem(name, key)
            self.group.setCurrentIndex(max(0, self.group.findData(previous)))
            self.group.blockSignals(False)
        self._refresh()

    def _refresh(self):
        self.metric_box.setToolTip(self.metric_box.currentData(Qt.ToolTipRole))
        group = self.group.currentData()
        records = [r[group] for _, r in self.rows]
        good = [r for r in records if r["valid"]]
        n, k = len(records), len(good)
        self.ratio.setText("等待采样")
        self.reason.hide()
        if n:
            lo, hi = _wilson(k, n)
            self.ratio.setText(f"有效 {k} ({k/n:.1%})    无效 {n-k} ({(n-k)/n:.1%})"
                               f"    有效率 95% 置信区间  {lo:.1%} ～ {hi:.1%}")
            if n > k:
                reasons = Counter(r.get("reason") or "未知原因" for r in records if not r["valid"])
                self.reason.setText("主要失效原因    " + "    ".join(
                    f"{s} × {m}" for s, m in reasons.most_common(2)))
                self.reason.show()
        for cells, (key, name) in zip(self.cells, METRICS.items()):
            x = np.array([r[key] for r in good if np.isfinite(r[key])])
            mean, sd, lo, hi = _summary(x)
            rms = np.sqrt(np.mean(x*x)) if key in ("ler", "lwr") and len(x) else np.nan
            values = (f"{name}（{key.upper()}）", str(len(x)), f"{mean:.4f}" if len(x) else "—",
                      f"{sd:.4f}" if len(x)>1 else "—",
                      f"{lo:.4f} ～ {hi:.4f}" if len(x)>1 else "—",
                      f"{rms:.4f}" if np.isfinite(rms) else "—")
            for cell, value in zip(cells, values):
                cell.setText(value)
            if key == self.metric_box.currentData():
                self.hist.values = x
                self.hist.update()

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出所有方向及失效记录", "显影统计.csv",
                                              "CSV 文件 (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        groups = [self.group.itemData(i) for i in range(self.group.count())]
        data = _csv_data(self.rows, self.dose, groups)
        out = QSaveFile(path)
        if (not out.open(QIODevice.WriteOnly) or out.write(data) != len(data)
                or not out.commit()):
            QMessageBox.warning(self, "导出失败", out.errorString())


def show_stats(parent, c, mask, image, dose):
    dialog = StatsDialog(parent, c, mask, image, dose)
    try:
        dialog.exec()
    finally:
        if dialog.worker is not None:
            dialog.worker.requestInterruption()
            dialog.worker.wait()
        dialog.deleteLater()
