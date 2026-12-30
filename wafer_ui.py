"""全片曝光结果。仅保存离焦步长设置，曝光数据随窗口释放。"""
import csv
from copy import deepcopy
from threading import Event
from time import monotonic

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QLinearGradient, QImage

import scan


class Exposure(QThread):
    progress = Signal(float, str)

    def __init__(self, parent, config):
        super().__init__(parent)
        self.config = config
        self.point = None
        self.stop = Event()
        self.data = None
        self.error = ""
        self.last = 0.
        # 主界面销毁嵌入页时可能绕过 QDialog.done。
        parent.destroyed.connect(self.shutdown)

    def shutdown(self):
        self.stop.set()
        self.wait()

    def report(self, fraction, message):
        now = monotonic()
        if now - self.last >= .06 or fraction >= 1:
            self.last = now
            self.progress.emit(float(fraction), str(message))

    def run(self):
        try:
            if self.point:
                import wafer_imaging
                self.data = wafer_imaging.local(self.config, *self.point, self.report, self.stop.is_set)
            else:
                self.data = calculate(self.config, self.report, self.stop.is_set)
        except InterruptedError:
            self.stop.set()
        except Exception as exc:
            self.error = str(exc).replace("曝光成像 扫描点数", "扫描点数") or type(exc).__name__


def number(value):
    return f"{value:.8g}" if np.isfinite(value) else "—"


COLORS = ("#def6ef", "#79ded2", "#13aaa9", "#197da2", "#213974")
MISSING = "#dbe4ed"
INK = "#153452"


def palette():
    stops = np.array([QColor(c).getRgb() for c in COLORS])
    return np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(stops)), channel)
                     for channel in stops.T], axis=1).astype(np.uint8)


LUT = palette()


METRICS = dict(cd="CD · 线宽", ler="LER · 线边粗糙度", lwr="LWR · 线宽粗糙度",
               epe="EPE · 边缘位置误差", focus="平均离焦", effective_focus="等效离焦 · 含 Z4",
               blur="轴向虚化", motion="运动虚化", error="离焦量化误差")


def calculate(config, progress, cancel):
    import wafer_imaging
    plan = scan.run(config, lambda v, m: progress(.12*v, m), cancel)
    if cancel():
        raise InterruptedError
    result = wafer_imaging.run(config, plan, lambda v, m: progress(.12+.88*v, m), cancel)
    return Results(plan, result)


class Results:
    def __init__(self, plan, result):
        self.plan = plan
        self.fields = plan["fields"]
        self.inside = np.asarray(plan["valid"], bool)
        self.stats = result["stats"]
        self.note = result["note"]
        self.grid = {key: np.asarray(result[key]).reshape(self.inside.shape)
                     for key in (*METRICS, "reason", "valid") if key in result}
        for key in ("motion", "effective_focus"):
            if key not in self.grid:
                self.grid[key] = np.full(self.inside.shape, np.nan)

    def values(self, key):
        return np.where(self.inside, self.grid[key], np.nan)

    def nearest(self, field, x, y):
        d = (self.plan["x"][field]-x)**2 + (self.plan["y"][field]-y)**2
        return (field, *np.unravel_index(np.where(self.inside[field], d, np.inf).argmin(), d.shape))

    def export(self, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            rows = csv.writer(file)
            rows.writerow(["场序", "扫描方向", "行", "列", "X_mm", "Y_mm", "片内", "测量有效",
                           "原因", *(k+"_nm" for k in METRICS), "离焦步长_nm"])
            for idx in np.ndindex(self.inside.shape):
                i, r, c = idx
                inside = self.inside[idx]
                vals = [self.grid[k][idx] for k in METRICS]
                rows.writerow([i+1, "+Y" if self.fields[i].sign > 0 else "-Y", r+1, c+1,
                               self.plan["x"][idx], self.plan["y"][idx], int(inside),
                               int(inside and self.grid["valid"][idx]),
                               self.grid["reason"][idx] if inside else "片外",
                               *(v if inside and np.isfinite(v) else "" for v in vals), self.stats["step"]])


class Map(Q.QWidget):
    picked = Signal(int, float, float)

    def __init__(self, detail=False):
        super().__init__()
        self.detail = detail
        self.data = None
        self.index = (0, 0, 0)
        self.setMinimumSize(200 if detail else 320, 240)
        self.setCursor(Qt.PointingHandCursor)

    def render_data(self, data, key, average):
        self.data = data
        values = data.values(key)
        if average and not self.detail:
            count = np.isfinite(values).sum(axis=(1, 2), keepdims=True)
            values = np.nansum(values, axis=(1, 2), keepdims=True) / np.where(count, count, np.nan)
        valid = np.isfinite(values)
        self.images = []
        self.low = self.high = np.nan
        if valid.any():
            self.low, self.high = values[valid].min(), values[valid].max()
        scale = np.full(values.shape, 127.)
        if self.high > self.low:
            scale[valid] = 255*(values[valid]-self.low)/(self.high-self.low)
        rgba = LUT[scale.astype(np.uint8)]
        rgba[~valid] = QColor(MISSING).getRgb()
        if values.shape[1:] == data.inside.shape[1:]:
            rgba[~data.inside] = (245, 249, 251, 255)
        for a in rgba:
            pixels = np.ascontiguousarray(a[::-1])
            h, w = pixels.shape[:2]
            self.images.append(QImage(pixels.data, w, h, 4*w, QImage.Format_RGBA8888).copy())
        self.update()

    def bounds(self):
        if self.detail:
            s = min((self.width()-8)/26, (self.height()-8)/33)
            w, h = 26*s, 33*s
        else:
            w = h = min(self.width()-10, self.height()-64)
        return QRectF((self.width()-w)/2, (self.height()-h-(0 if self.detail else 54))/2, w, h)

    def field_rect(self, i):
        box = self.bounds()
        if self.detail:
            return box
        f = self.data.fields[i]
        s = box.width()/300
        return QRectF(box.center().x()+(f.x-13)*s, box.center().y()-(f.y+16.5)*s, 26*s, 33*s)

    def mousePressEvent(self, event):
        if self.data is None or event.button() != Qt.LeftButton:
            return
        pt = event.position()
        indices = [self.index[0]] if self.detail else reversed(range(len(self.images)))
        for i in indices:
            rect = self.field_rect(i)
            if rect.contains(pt):
                f = self.data.fields[i]
                x = f.x + 26*(pt.x()-rect.center().x())/rect.width()
                y = f.y - 33*(pt.y()-rect.center().y())/rect.height()
                if x*x+y*y <= 150**2 and self.data.inside[i].any():
                    self.picked.emit(i, x, y)
                return

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            box = self.bounds()
            p.setPen(QColor("#bdd4e0"))
            p.setBrush(QColor("#f0f7fa"))
            if self.detail:
                p.drawRect(box)
            else:
                p.drawEllipse(box)
            if self.data is None:
                p.setPen(QColor(INK))
                p.drawText(box, Qt.AlignCenter, "选择曝光场" if self.detail else "运行曝光后显示晶圆地图")
                return
            i, r, c = self.index
            if not self.detail:
                from PySide6.QtGui import QPainterPath
                path = QPainterPath()
                path.addEllipse(box)
                p.setClipPath(path)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#ffffff"), .7))
            for j in ([i] if self.detail else range(len(self.images))):
                rect = self.field_rect(j)
                p.drawImage(rect, self.images[j])
                p.drawRect(rect)
            rect = self.field_rect(i)
            p.setPen(QPen(QColor("#ef7c24"), 2.5))
            if self.detail:
                _, rows, cols = self.data.inside.shape
                x = rect.left() + (c+.5)*rect.width()/cols
                y = rect.bottom() - (r+.5)*rect.height()/rows
                p.drawEllipse(QPointF(x, y), 6, 6)
                return
            p.drawRect(rect.adjusted(1, 1, -1, -1))
            p.setClipping(False)
            legend = QRectF(box.left(), box.bottom()+12, box.width(), 10)
            gradient = QLinearGradient(legend.topLeft(), legend.topRight())
            for j, color in enumerate(COLORS):
                gradient.setColorAt(j/(len(COLORS)-1), QColor(color))
            if self.high > self.low:
                p.fillRect(legend, gradient)
            else:
                p.fillRect(legend, QColor(COLORS[2] if np.isfinite(self.low) else MISSING))
            p.setPen(QColor(INK))
            label = legend.adjusted(0, 14, 0, 28)
            p.drawText(label, Qt.AlignLeft, number(self.low))
            p.drawText(label, Qt.AlignRight, number(self.high))
            p.drawText(label, Qt.AlignCenter, "nm   ·   灰色为缺测")
        finally:
            p.end()


STYLE = """
QDialog { background: #f2f7fa; }
QWidget { font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif; color: #153452; font-size: 13px; }
QGroupBox { background: white; border: 1px solid #d2e2ed; border-radius: 8px;
            margin-top: 12px; padding-top: 12px; font-weight: bold; }
QGroupBox::title { left: 12px; top: 3px; }
QPushButton, QComboBox, QDoubleSpinBox { background: white; padding: 6px 10px;
            border: 1px solid #b9d1df; border-radius: 5px; }
QPushButton:hover { border-color: #078e94; }
QPushButton#run { background: #007e84; color: white; font-weight: bold; }
QPushButton:disabled, QPushButton#run:disabled, QComboBox:disabled { color: #8399aa; background: #e7eff4; }
QProgressBar { border: none; background: #dceaf0; border-radius: 4px; }
QProgressBar::chunk { background: #09a5a7; border-radius: 4px; }
"""


class Editor(Q.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.log = None
        self.base = deepcopy(c)
        self.result_config = self.job = self.data = None
        self.closing = False
        self.setWindowTitle("计算光刻工具 · 全片曝光结果")
        self.setStyleSheet(STYLE)
        self.resize(1100, 730)
        root = Q.QVBoxLayout(self)
        header = Q.QHBoxLayout()
        root.addLayout(header)
        title = Q.QLabel("全片曝光")
        title.setStyleSheet("font-size:20px; font-weight:bold")
        header.addWidget(title)
        self.summary = Q.QLabel()
        header.addWidget(self.summary, 1)
        self.run_btn = Q.QPushButton("运行曝光")
        self.run_btn.setObjectName("run")
        self.cancel_btn = Q.QPushButton("停止计算")
        self.step = Q.QDoubleSpinBox()
        self.step.setDecimals(4)
        self.step.setRange(0, 10000)
        self.step.setSingleStep(.1)
        self.step.setSuffix(" nm")
        self.step.setValue(c.get("scan12c", {}).get("focus_step", .1))
        self.step.setToolTip("0 为逐点精算，耗时可能很长。非零时按离焦步长量化复用成像。")
        header.addWidget(Q.QLabel("离焦步长"))
        header.addWidget(self.step)
        header.addWidget(self.run_btn)
        header.addWidget(self.cancel_btn)
        body = Q.QHBoxLayout()
        root.addLayout(body, 1)

        def panel(title, stretch):
            box = Q.QGroupBox(title)
            body.addWidget(box, stretch)
            return Q.QVBoxLayout(box)

        left = panel("晶圆地图   /   Ø 300 mm", 5)
        mid = panel("场内分布   /   26 × 33 mm", 3)
        right = panel("采样点读数   /   nm", 3)
        bar = Q.QHBoxLayout()
        left.addLayout(bar)
        self.metric_box = Q.QComboBox()
        for k, name in METRICS.items():
            self.metric_box.addItem(name, k)
        self.view = Q.QComboBox()
        self.view.addItems(["逐点地图", "场均值"])
        bar.addWidget(self.metric_box, 1)
        bar.addWidget(self.view)
        self.wafer = Map()
        left.addWidget(self.wafer, 1)
        left.addWidget(Q.QLabel("点击地图跳转到曝光场    ·    +Y 向上，+X 向右"))
        self.field = Q.QComboBox()
        self.detail = Map(True)
        mid.addWidget(self.field)
        mid.addWidget(self.detail, 1)
        self.range_label = Q.QLabel("点击场内位置选择最近的片内采样点")
        self.range_label.setAlignment(Qt.AlignCenter)
        self.range_label.setToolTip("场内图按全片逐点范围着色，点击场内位置选点。")
        mid.addWidget(self.range_label)
        self.position = Q.QLabel("尚未选点")
        self.position.setWordWrap(True)
        right.addWidget(self.position)
        grid = Q.QGridLayout()
        right.addLayout(grid)
        self.labels = {}
        for col, name in enumerate(["指标", "地图", "精算"]):
            grid.addWidget(Q.QLabel(name), 0, col)
        for row, (key, name) in enumerate(METRICS.items(), 1):
            grid.addWidget(Q.QLabel("等效离焦 (Z4)" if key == "effective_focus" else name.split(" · ")[0]), row, 0)
            for col in (1, 2):
                label = Q.QLabel("—")
                label.setStyleSheet("color:#007e84; font-weight:bold")
                grid.addWidget(label, row, col)
                self.labels[key, col] = label
        self.reason = Q.QLabel()
        self.reason.setWordWrap(True)
        right.addWidget(self.reason)
        self.exact = Q.QPushButton("逐狭缝精算选点")
        right.addWidget(self.exact)
        self.previews = []
        pair = Q.QHBoxLayout()
        right.addLayout(pair)
        for title in ("空间像", "显影结果"):
            col = Q.QVBoxLayout()
            pair.addLayout(col)
            label = Q.QLabel("—")
            label.setFixedSize(100, 100)
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("background:#eef5f8")
            self.previews.append(label)
            col.addWidget(label, alignment=Qt.AlignCenter)
            caption = Q.QLabel(title)
            caption.setAlignment(Qt.AlignCenter)
            col.addWidget(caption)
        right.addStretch()
        self.info = Q.QLabel("从扫描设置读取布局、面形及补偿轨迹。离焦步长设为 0 时全片精算，耗时较长。")
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        self.progress = Q.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(7)
        self.progress.setRange(0, 1000)
        root.addWidget(self.progress)
        footer = Q.QHBoxLayout()
        root.addLayout(footer)
        self.status = Q.QLabel("就绪")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.csv = Q.QPushButton("导出 CSV")
        self.save = Q.QPushButton("应用设置")
        self.close_btn = Q.QPushButton("关闭")
        for button in (self.csv, self.save, self.close_btn):
            footer.addWidget(button)
        for button in self.findChildren(Q.QPushButton):
            button.setAutoDefault(False)
        self.run_btn.clicked.connect(lambda: self.start(False))
        self.exact.clicked.connect(lambda: self.start(True))
        self.cancel_btn.clicked.connect(self.stop)
        self.csv.clicked.connect(self.export)
        self.save.clicked.connect(self.accept)
        self.close_btn.clicked.connect(self.reject)
        self.field.currentIndexChanged.connect(self.jump)
        self.metric_box.currentIndexChanged.connect(self.refresh)
        self.view.currentIndexChanged.connect(self.refresh)
        self.wafer.picked.connect(self.select)
        self.detail.picked.connect(self.select)
        self.step.valueChanged.connect(self.settings_changed)
        self.settings_changed()
        self.controls()

    def reject(self):
        if self.isWindow():
            super().reject()

    def embed(self, log):
        self.log = log
        self.setWindowFlags(Qt.WindowType.Widget)
        self.save.hide()
        self.close_btn.hide()
        return self

    def settings_changed(self):
        params = self.base.get("scan12c", {})
        extent = params.get("extent", "96")
        layout = {"96": "96 场 A", "shift": "96 场 B", "single": "单场",
                  "87": "87 场", "custom": "导入布局"}.get(extent, extent)
        self.summary.setText(f"  {layout}    ·    {self.base.get('dose', 40):g} mJ/cm²"
                             f"    ·    焦面 {self.base.get('focus', 0):g} nm")
        if self.data:
            self.status.setText(f"现有地图步长 {self.data.stats['step']:g} nm，修改后请重新运行。")

    def config(self):
        c = deepcopy(self.base)
        c.setdefault("scan12c", {})["focus_step"] = self.step.value()
        return c

    def controls(self):
        idle = self.job is None
        self.run_btn.setEnabled(idle)
        self.save.setEnabled(idle)
        self.step.setEnabled(idle)
        self.cancel_btn.setEnabled(not idle)
        for w in (self.csv, self.field, self.wafer, self.detail, self.exact):
            w.setEnabled(idle and self.data is not None)

    def start(self, local):
        if self.job is not None:
            return
        self.progress.setValue(0)
        self.status.setText("正在精算…" if local else "正在规划扫描…")
        self.job = Exposure(self, self.config())
        if local:
            idx = int(np.ravel_multi_index(self.detail.index, self.data.inside.shape))
            self.job.point = (self.data.plan, idx)
        self.job.progress.connect(self.report)
        self.job.finished.connect(self.finish)
        self.controls()
        if self.log:
            self.log("晶圆曝光 · "+self.status.text())
        self.job.start()

    def report(self, v, msg):
        if self.job and not self.job.stop.is_set():
            self.progress.setValue(round(1000*v))
            self.status.setText(msg)
            if self.log:
                self.log(f"晶圆曝光 {v:.0%} · {msg}")

    def stop(self):
        if self.job:
            self.job.stop.set()
            self.cancel_btn.setEnabled(False)
            self.status.setText("正在取消，请稍候…")

    def finish(self):
        job = self.job
        job.wait()
        self.job = None
        job.deleteLater()
        if self.closing:
            self.reject()
            return
        if job.stop.is_set() or job.error:
            self.status.setText("已取消" if job.stop.is_set() else "计算失败 · "+job.error)
            self.progress.setValue(0)
        elif job.point:
            self.show_local(job.data)
            self.progress.setValue(1000)
        else:
            self.show_result(job.data)
            self.progress.setValue(1000)
        self.controls()
        if self.log:
            self.log("晶圆曝光 · "+self.status.text())

    def done(self, code):
        if self.job:
            self.closing = True
            self.stop()
            return
        if code == Q.QDialog.Accepted:
            self.result_config = self.config()
        super().done(code)


    def show_result(self, data):
        self.data = data
        self.field.blockSignals(True)
        self.field.clear()
        for i, f in enumerate(data.fields):
            self.field.addItem(f"第 {i+1} 场   {'↑' if f.sign > 0 else '↓'}   ({f.x:g}, {f.y:g}) mm")
            if not data.inside[i].any():
                self.field.model().item(i).setEnabled(False)
        self.field.blockSignals(False)
        self.refresh()
        centers = [f.x*f.x + f.y*f.y for f in data.fields]
        self.jump(int(np.argmin(np.where(data.inside.any(axis=(1, 2)), centers, np.inf))))
        stats = data.stats
        self.info.setText(f"{len(data.fields)} 场   ·   片内 {stats['points']} 点   ·   "
                          f"测量有效 {np.count_nonzero(data.grid['valid'] & data.inside)} 点   ·   "
                          f"独立显影 {stats['unique']} 次   ·   光学计算 {stats['images']} 次   ·   "
                          f"步长 {stats['step']:g} nm   ·   最大离焦偏差 {number(stats['max_error'])} nm\n{data.note}")
        self.status.setText("曝光完成，点击晶圆地图查看场内分布。")

    def refresh(self):
        if self.data is None:
            return
        for widget in (self.wafer, self.detail):
            widget.render_data(self.data, self.metric_box.currentData(), self.view.currentIndex())
        self.range_label.setText(f"逐点色标 · nm\n{number(self.detail.low)}  —  {number(self.detail.high)}")

    def jump(self, i):
        if i >= 0:
            f = self.data.fields[i]
            self.select(i, f.x, f.y)

    def select(self, i, x, y):
        idx = self.data.nearest(i, x, y)
        self.field.blockSignals(True)
        self.field.setCurrentIndex(i)
        self.field.blockSignals(False)
        for widget in (self.wafer, self.detail):
            widget.index = idx
            widget.update()
        plan = self.data.plan
        self.position.setText(f"第 {i+1} 场   /   行 {idx[1]+1}   列 {idx[2]+1}\n"
                              f"X {plan['x'][idx]:.3f}    Y {plan['y'][idx]:.3f} mm")
        for k in METRICS:
            self.labels[k, 1].setText(number(self.data.grid[k][idx]))
            self.labels[k, 2].setText("—")
        self.status.setText("点击场内位置可切换采样点，精算结果仅用于对比。")
        self.reason.setText(str(self.data.grid["reason"][idx]) or
                            ("测量有效" if self.data.grid["valid"][idx] else "测量无效"))
        for label in self.previews:
            label.setText("—")

    def show_local(self, result):
        from PySide6.QtGui import QPixmap
        for k in METRICS:
            self.labels[k, 2].setText(number(result.get(k, np.nan)))
        for label, values in zip(self.previews, (result["image"], result["developed"]["resist"])):
            peak = max(float(np.max(values)), 1.)
            pixels = np.ascontiguousarray(np.clip(values/peak, 0, 1)*255, np.uint8)
            h, w = pixels.shape
            img = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format_Grayscale8)
            label.setPixmap(QPixmap.fromImage(img).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        msg = result["reason"] or ("测量有效" if result["valid"] else "测量无效")
        self.status.setText("所选点精算完成 · "+msg)

    def export(self):
        path, _ = Q.QFileDialog.getSaveFileName(self, "导出全片逐点结果", "wafer.csv", "CSV 文件 (*.csv)")
        if path:
            try:
                self.data.export(path)
                self.status.setText("已导出全片逐点结果 · "+path)
            except OSError as exc:
                self.status.setText(f"导出失败 · {exc}")


def edit(parent, c):
    dialog = Editor(parent, c)
    try:
        return dialog.result_config if dialog.exec() == Q.QDialog.Accepted else None
    finally:
        dialog.deleteLater()

