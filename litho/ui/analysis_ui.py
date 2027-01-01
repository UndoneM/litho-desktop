"""焦面与剂量扫描结果。可直接将 Analysis 作为主窗口的独立页签。"""
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QSaveFile, QIODevice, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QTabBar, QComboBox, QPushButton,
    QFileDialog, QMessageBox, QToolTip,
)

from litho.ui.ui_terms import METRIC_TIPS

INK = "#153452"
MUTED = "#4b6982"
GRID = "#d8e5ee"
TEAL = "#007c75"
ORANGE = "#f38120"
MISSING = "#e9eff4"
BAND = "#d8f5ee"
DOSE = "剂量 (mJ/cm²)"
FOCUS = "离焦 (nm)"
METRICS = ("cd", "epe", "ler", "lwr")
TITLES = ("工艺窗口", "Bossung 曲线", "CD–剂量曲线")
_TAB_TIPS = (
    "工艺窗口（Process Window）由合格的离焦与剂量组合构成。\n"
    "在最佳剂量下，包含最优点的连续合格焦段跨度即为焦深（DOF）。\n“触边”表示合格段延伸到了扫焦边界。",
    "每条 Bossung 曲线固定一个剂量，显示关键尺寸（CD）随离焦量的变化。",
    "每条曲线固定一个焦面，显示关键尺寸（CD）随剂量的变化。",
)
_METRIC_TIPS = {
    **METRIC_TIPS,
    "cd": METRIC_TIPS["cd"] + "\n标准图形取所选目标中偏离设计值最大的尺寸，自定义版图取截面平均宽度。",
}
DIVERGING = ("#225793", "#76badf", "#f5fbff", "#ffbe80", "#ad392f")
SEQUENTIAL = ("#eff9fc", "#9de4e2", "#28b9c2", "#1677a5", "#203a79")
SERIES = ("#3a4aa2", "#1679b5", "#00968c", "#ae7725", "#bd4665")


def _num(x, digits=5):
    if not np.isfinite(x):
        return "—"
    return f"{float(x):.{digits}g}" if x else "0"


def _ticks(low, high, count):
    if low == high:
        return [low]
    minimum = (high-low)/count
    unit = 10. ** np.floor(np.log10(minimum))
    step = next(s*unit for s in (1, 2, 2.5, 5, 10) if s*unit >= minimum)
    return np.arange(np.ceil(low/step), np.floor(high/step)+1) * step


def _color(stops, t):
    k = max(0., min(1., t)) * (len(stops) - 1)
    i = min(int(k), len(stops) - 2)
    a, b = QColor(stops[i]).getRgb(), QColor(stops[i + 1]).getRgb()
    return QColor(*(round(x + (k - i) * (y - x)) for x, y in zip(a, b)))


def _text(p, rect, value, size=12, color=INK, bold=False, align=Qt.AlignCenter):
    font = QFont(p.font())
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(rect, align | Qt.AlignVCenter, str(value))


def _line(p, x, y, xx, yy, color=GRID, width=1, style=Qt.SolidLine):
    p.setPen(QPen(QColor(color), width, style))
    p.drawLine(QPointF(x, y), QPointF(xx, yy))


_TARGET_COLORS = [_color(("#11283e", "#51dbc3"), i/255).rgb() for i in range(256)]


def _area_rows(a, height):
    """按像素覆盖面积缩短行轴，跨界像素按比例分给上下两行。"""
    n = a.shape[0]
    if n == height:
        return a
    edges, remainder = np.divmod(np.arange(height + 1) * n, height)
    sums = np.add.reduceat(a, edges[:-1], axis=0, dtype=np.float64)
    shared = a[edges[1:-1]] * (remainder[1:-1, None] / height)
    sums[:-1] += shared
    sums[1:] -= shared
    sums *= height / n
    return sums


def _target_image(mask):
    # 只留目标缩略图，不持有大尺寸掩模或光强栈。
    if mask is None:
        return QImage()
    # 与 CAD 视图一致，矩阵行号增加时向上。
    a = np.asarray(mask)
    h, w = a.shape
    if max(h, w) > 96:
        size = QSize(w, h).scaled(96, 96, Qt.KeepAspectRatio)
        # 先沿连续的列方向求和，中间数组最多保留 96 列。
        a = _area_rows(a.T, max(1, size.width())).T
        a = _area_rows(a, max(1, size.height()))
    gray = np.ascontiguousarray(np.clip(a[::-1] * 255., 0, 255), dtype=np.uint8)
    h, w = gray.shape
    image = QImage(gray.data, w, h, gray.strides[0], QImage.Format_Indexed8)
    image.setColorTable(_TARGET_COLORS)
    return image.convertToFormat(QImage.Format_RGB32).scaled(
        96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class _Window:
    def __init__(self, c, mask, result):
        self.focus = np.asarray(result["focus"], float)
        self.dose = np.asarray(result["dose"], float)
        shape = (len(self.focus), len(self.dose))
        self.values = {k: np.asarray(result[k], float) if k in result else np.full(shape, np.nan)
                       for k in METRICS}
        self.passed = np.asarray(result["passed"], bool)
        if not all(shape) or any(a.shape != shape for a in [self.passed, *self.values.values()]):
            raise ValueError("结果矩阵的行、列应分别对应焦面和剂量")
        self.target = _target_image(mask)
        self.cd = float(c.get("cd", 20))
        self.tol = float(c.get("tolerance", .1))
        self.custom = c.get("pattern") == "custom"
        self.rule = (f"EPE ≤ {_num(self.cd * self.tol)} nm" if self.custom else
                     f"CD  {_num(self.cd)} nm  ±{self.tol*100:.4g}%")
        if c.get("pattern", "HV") == "HV":
            self.rule += "  ·  " + {"H": "H 线条", "V": "V 线条"}.get(c.get("target"), "H、V 线条取最差值")
        limit=c.get("epe_limit",0)
        if self.custom:
            self.rule=f"EPE ≤ {_num(min(limit or float('inf'),self.cd*self.tol))} nm"
        elif limit:
            self.rule+=f" · EPE ≤ {limit:g} nm"
        if "sraf_peak" in result:self.rule+=" · 辅助区 ≤ 90%"
        self.best = tuple(map(int, result["best"]))
        if len(self.best) != 2 or any(not 0 <= i < n for i, n in zip(self.best, shape)):
            raise ValueError("最优点索引超出工艺窗口")
        self.current = self.best
        self.found = bool(result.get("found", np.isfinite(self.values["cd"]).any()))
        dof = result.get("dof")
        depth = "—" if dof is None or not self.found else f"{_num(dof)} nm"
        if dof is not None and result.get("clipped"):
            depth += " (触边)"
        self.has_window=bool(self.passed.any())
        self.summary = (f"合格  {self.passed.sum()} / {self.passed.size}   焦深  {depth}"
                        if self.has_window else "无合格点" if self.found else "无可测点")

    def status(self, index):
        if self.passed[index]:
            return "合格"
        value = self.values["epe" if self.custom else "cd"][index]
        return "超限" if np.isfinite(value) and self.found else "无效"

    def series(self, view):
        """按曲线分行。每行的采样点沿物理横轴排列。"""
        i, j = self.current
        if view == 1:
            return self.focus, self.dose, self.values["cd"].T, j
        return self.dose, self.focus, self.values["cd"], i


class _Plot(QWidget):
    picked = Signal(int, int)

    def __init__(self, parent):
        super().__init__(parent)
        self.data = None
        self._background = None
        self.view = 0
        self.metric_key = "cd"
        self.setMinimumSize(680, 355)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("工艺扫描结果图，左右选择焦面，上下选择剂量")

    @staticmethod
    def area(size):
        return QRectF(90, 92, size.width() - 125, size.height() - 211)

    def paintEvent(self, event):
        with QPainter(self) as p:
            size = self.size()
            box = self.area(size)
            d = self.data
            # Dense windows can have 90,601 cells. Only cache the screen
            # background when no cell labels move to make room for a marker.
            if d is None or d.passed.size < 1024 or (not self.view and
                    box.width() >= 47*len(d.focus) and box.height() >= 21*len(d.dose)):
                self._background = None
                self.draw(p, size)
                return
            ratio = self.devicePixelRatioF()
            key = (size, ratio, self.font(), self.view, self.metric_key)
            if self._background is None or self._background[0] != key:
                image = QImage(size*ratio, QImage.Format_RGB32)
                if image.isNull():
                    self.draw(p, size)
                    return
                image.setDevicePixelRatio(ratio)
                with QPainter(image) as layer:
                    self.draw(layer, size, background=True)
                self._background = key, image
            p.drawImage(0, 0, self._background[1])
            p.setRenderHint(QPainter.Antialiasing)
            self._selection(p, box)
            self._readout(p, size.width(), size.height())

    def draw(self, p, size, *, background=False):
        w, h = size.width(), size.height()
        p.fillRect(0, 0, w, h, Qt.white)
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(self.font())
        d = self.data
        if d is None:
            _text(p, QRectF(0, h/2 - 38, w, 32), "暂无工艺窗口数据", 18, INK, True)
            _text(p, QRectF(0, h/2, w, 26), "运行焦面与剂量扫描后，可在此查看并选择采样点", 13, MUTED)
            return
        box = self.area(size)
        _text(p, QRectF(17, 7, 145, 32), TITLES[self.view], 17, INK, True, Qt.AlignLeft)
        _text(p, QRectF(155, 7, w-170, 32), d.rule, 12, MUTED, False, Qt.AlignLeft)
        _text(p, QRectF(0, 7, w-17, 32), d.summary, 12, INK, True, Qt.AlignRight)
        _line(p, 16, 44, w-16, 44)
        if self.view:
            self._curves(p, box, background)
        else:
            self._heatmap(p, box, background)
        if not background:
            self._selection(p, box)
            self._readout(p, w, h)

    def _readout(self, p, w, h):
        d = self.data
        i, j = d.current
        status = d.status(d.current)
        p.fillRect(QRectF(0, h-61, w, 61), QColor("#f1f8fc"))
        _line(p, 0, h-61, w, h-61)
        if not d.target.isNull():
            p.drawImage(QRectF(14, h-51, 40, 40), d.target)
        labels = ["当前点", "离焦 / nm", "剂量 / mJ/cm²", *(k.upper()+" / nm" for k in METRICS)]
        vals = [status, _num(d.focus[i]), _num(d.dose[j], 7),
                *(_num(d.values[k][i, j]) for k in METRICS)]
        widths = np.array([.9, 1.1, 1.45, 1, 1, 1, 1])
        widths *= (w-65)/widths.sum()
        left = 60
        for n, (title, value, width) in enumerate(zip(labels, vals, widths)):
            color = INK if n else {"合格": TEAL, "超限": "#a13f23", "无效": MUTED}[status]
            _text(p, QRectF(left, h-56, width, 22), title, 11, MUTED)
            _text(p, QRectF(left, h-35, width, 25), value, 14, color, True)
            left += width
            if n < len(vals)-1:
                _line(p, left, h-48, left, h-14)

    @staticmethod
    def _scale(p, title, stops, low, high):
        _text(p, QRectF(14, 52, 105, 27), title, 12, INK, True, Qt.AlignLeft)
        if not np.isfinite(low):
            _text(p, QRectF(123, 52, 150, 27), "无有效测量值", 12, MUTED)
            return
        if low == high:
            _text(p, QRectF(120, 52, 80, 27), _num(low))
            p.fillRect(QRectF(206, 60, 26, 10), _color(stops, .5))
            return
        grad = QLinearGradient(169, 0, 285, 0)
        for k, color in enumerate(stops):
            grad.setColorAt(k/(len(stops)-1), QColor(color))
        p.fillRect(QRectF(169, 60, 116, 10), grad)
        _text(p, QRectF(99, 52, 64, 27), _num(low), 12, MUTED, False, Qt.AlignRight)
        _text(p, QRectF(291, 52, 78, 27), _num(high), 12, MUTED, False, Qt.AlignLeft)

    @staticmethod
    def _marker(p, pt, best):
        p.save()
        p.translate(pt)
        if best:
            p.rotate(45)
            p.setPen(QPen(Qt.white, 1.4))
            p.setBrush(QColor(INK))
            p.drawRect(QRectF(-4.5, -4.5, 9, 9))
        else:
            p.setBrush(Qt.NoBrush)
            for color, width in ((Qt.white, 5), (ORANGE, 2.8)):
                p.setPen(QPen(QColor(color), width))
                p.drawEllipse(QPointF(), 9, 9)
        p.restore()

    def _legend(self, p, right):
        x = right - 264
        if self.view:
            if not self.data.custom:
                p.fillRect(QRectF(x, 59, 18, 13), QColor(BAND))
                _text(p, QRectF(x+19, 52, 55, 27), "容差带")
        else:
            p.setPen(QPen(QColor(TEAL), 2))
            p.drawRect(QRectF(x, 59, 16, 13))
            _text(p, QRectF(x+17, 52, 47, 27), "合格")
            p.fillRect(QRectF(x+68, 59, 16, 13), QColor(MISSING))
            _text(p, QRectF(x+85, 52, 45, 27), "无值")
        if self.data.found:
            self._marker(p, QPointF(x+146, 65), True)
            _text(p, QRectF(x+153, 52, 47, 27), "最优" if self.data.has_window else "候选")
        self._marker(p, QPointF(x+218, 65), False)
        _text(p, QRectF(x+227, 52, 47, 27), "当前")

    @staticmethod
    def _axis_titles(p, box, xname, yname):
        _text(p, QRectF(box.left(), box.bottom()+26, box.width(), 26), xname, 13, INK, True)
        p.save()
        p.translate(18, box.center().y())
        p.rotate(-90)
        _text(p, QRectF(-110, -13, 220, 26), yname, 13, INK, True)
        p.restore()

    @staticmethod
    def _dense_cells(p, box, a, stops, lo, hi):
        # One screen pixel source per sample. Focus increases rightwards,
        # dose upwards. Use the same linear colour ramp as labelled cells.
        values = a.T[::-1]
        valid = np.isfinite(values)
        t = (values[valid]-lo)/(hi-lo) if hi > lo else .5
        ramp = np.linspace(0., 1., len(stops))
        colors = np.array([QColor(code).getRgb()[:3] for code in stops])
        rgb = np.empty((*values.shape, 3), np.uint8)
        rgb[~valid] = QColor(MISSING).getRgb()[:3]
        for channel, levels in enumerate(colors.T):
            rgb[..., channel][valid] = np.rint(np.interp(t, ramp, levels))
        h, w = values.shape
        p.drawImage(box, QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888))

    def _heatmap(self, p, box, background):
        d = self.data
        a = d.values[self.metric_key]
        valid = a[np.isfinite(a)]
        lo, hi = (valid.min(), valid.max()) if valid.size else (np.nan, np.nan)
        stops = SEQUENTIAL
        if self.metric_key == "cd" and not d.custom and valid.size:
            extent = max(abs(lo-d.cd), abs(hi-d.cd), d.cd*d.tol)
            lo, hi = d.cd-extent, d.cd+extent
            stops = DIVERGING
        self._scale(p, self.metric_key.upper()+" (nm)", stops, lo, hi)
        self._legend(p, box.right()+8)
        nf, nd = a.shape
        dx, dy = box.width()/nf, box.height()/nd
        x0, y0 = box.left(), box.bottom()
        uneven = len(d.dose) > 2 and not np.allclose(np.diff(d.dose), d.dose[1]-d.dose[0])
        self._axis_titles(p, box, FOCUS + ("    ·    剂量按采样序号等距显示" if uneven else ""), DOSE)
        for axis, step, gap, horizontal in ((d.focus, dx, 60, True), (d.dose, dy, 19, False)):
            count = max(1, min(len(axis), int(len(axis)*step/gap)))
            for k in np.unique(np.linspace(0, len(axis)-1, count).round().astype(int)):
                if horizontal:
                    r = QRectF(x0+(k+.5)*dx-34, y0+1, 68, 23)
                else:
                    r = QRectF(26, y0-(k+.5)*dy-11, 60, 22)
                _text(p, r, _num(axis[k]), 12, MUTED, False,
                      Qt.AlignCenter if horizontal else Qt.AlignRight)

        def cell(i, j):
            return QRectF(x0+i*dx, y0-(j+1)*dy, dx, dy)

        p.setRenderHint(QPainter.Antialiasing, False)
        if background and min(dx, dy) <= 5:
            self._dense_cells(p, box, a, stops, lo, hi)
        else:
            for (i, j), v in np.ndenumerate(a):
                r = cell(i, j)
                color = QColor(MISSING)
                if np.isfinite(v):
                    color = _color(stops, (v-lo)/(hi-lo) if hi > lo else .5)
                p.fillRect(r, color)
                if min(dx, dy) > 5:
                    p.setPen(QPen(Qt.white, 1))
                    p.drawRect(r)
                marked = (i, j) == d.current or (d.found and (i, j) == d.best)
                if dx >= 47 and dy >= 21 and (not marked or dy > 55):
                    if marked:
                        r.translate(0, 19)
                    _text(p, r, _num(v, 4), 11, INK if color.lightness() > 123 else "#ffffff")

        # 画实际合格格点集合的外轮廓，保持孔洞和不连续区域。
        p.setRenderHint(QPainter.Antialiasing)
        padded = np.pad(d.passed, 1)
        interior = (padded[:-2, 1:-1] & padded[2:, 1:-1] &
                    padded[1:-1, :-2] & padded[1:-1, 2:])
        for i, j in zip(*np.nonzero(d.passed & ~interior)):
            r = cell(i, j)
            for u, v, start, end in (
                (i-1, j, r.topLeft(), r.bottomLeft()), (i+1, j, r.topRight(), r.bottomRight()),
                (i, j-1, r.bottomLeft(), r.bottomRight()), (i, j+1, r.topLeft(), r.topRight())
            ):
                if not (0 <= u < nf and 0 <= v < nd and d.passed[u, v]):
                    p.setPen(QPen(QColor(TEAL), 2.5))
                    p.drawLine(start, end)
        if d.found:
            self._marker(p, cell(*d.best).center(), True)

    def _selection(self, p, box):
        d = self.data
        if not self.view:
            i, j = d.current
            x = box.left() + (i+.5)*box.width()/len(d.focus)
            y = box.bottom() - (j+.5)*box.height()/len(d.dose)
            self._marker(p, QPointF(x, y), False)
            return
        _, family, _, active = d.series(self.view)
        xs, ys, *_ = self._coordinates(box)
        self._series(p, family, xs, ys, [active], active)
        for index, best in ((d.best, True), (d.current, False)):
            if best and not d.found:
                continue
            k, m = index[::-1] if self.view == 1 else index
            if np.isfinite(ys[k, m]):
                self._marker(p, QPointF(xs[m], ys[k, m]), best)

    def _coordinates(self, box):
        """绘制与拾取共用物理坐标。单次曝光置于横轴中心。"""
        d = self.data
        x, _, cd, _ = d.series(self.view)
        finite = cd[np.isfinite(cd)]
        if not d.custom:
            finite = np.r_[finite, d.cd*(1-d.tol), d.cd*(1+d.tol)]
        lo, hi = (finite.min(), finite.max()) if finite.size else (0., 1.)
        pad = (hi-lo)*.09 if hi > lo else max(.1, abs(hi)*.05)
        lo, hi = lo-pad, hi+pad
        xs = (box.left()+10+(x-x[0])/(x[-1]-x[0])*(box.width()-20)
              if x[-1] != x[0] else np.full(len(x), box.center().x()))

        def y(v):
            return box.bottom()-(v-lo)/(hi-lo)*box.height()

        return xs, y(cd), lo, hi, y

    def _curves(self, p, box, background):
        d = self.data
        x, family, cd, active = d.series(self.view)
        xs, ys, lo, hi, y = self._coordinates(box)
        self._scale(p, DOSE if self.view == 1 else FOCUS, SERIES, family[0], family[-1])
        self._legend(p, box.right()+8)
        xlabel = FOCUS if self.view == 1 else DOSE
        if len(x) == 1:
            xlabel += "    ·    单焦面，仅显示采样点" if self.view == 1 else "    ·    单剂量，仅显示采样点"
        self._axis_titles(p, box, xlabel, "CD (nm)")
        l, r, top, bottom = box.left(), box.right(), box.top(), box.bottom()
        if not d.custom:
            upper, lower = y(d.cd*(1+d.tol)), y(d.cd*(1-d.tol))
            p.fillRect(QRectF(l, upper, box.width(), lower-upper), QColor(BAND))
            _line(p, l, y(d.cd), r, y(d.cd), TEAL, 1.4, Qt.DashLine)
        for v in _ticks(lo, hi, box.height()/40):
            _line(p, l, y(v), r, y(v))
            _text(p, QRectF(26, y(v)-11, 58, 22), _num(v, 4), 12, MUTED, False, Qt.AlignRight)
        for v in _ticks(x[0], x[-1], box.width()/67):
            px = np.interp(v, x, xs)
            _line(p, px, top, px, bottom)
            _text(p, QRectF(px-40, bottom+1, 80, 23), _num(v), 12, MUTED)
        _line(p, l, top, l, bottom, MUTED)
        _line(p, l, bottom, r, bottom, MUTED)
        if not np.isfinite(cd).any():
            _text(p, box, "无有效 CD 测量值", 15, INK, True)
            return

        # 当前曲线最后绘制。无效点断线，孤立的有效点仍然可见、可选。
        indices = (k for k in range(len(family)) if background or k != active)
        self._series(p, family, xs, ys, indices)

    @staticmethod
    def _series(p, family, xs, ys, indices, active=None):
        for k in indices:
            t = (family[k]-family[0])/(family[-1]-family[0]) if len(family) > 1 else .5
            color = _color(SERIES, t)
            chosen = k == active
            color.setAlpha(255 if chosen else 155)
            p.setPen(QPen(color, 2.6 if chosen else 1.4))
            p.setBrush(Qt.white)
            valid = np.flatnonzero(np.isfinite(ys[k]))
            for run in np.split(valid, np.where(np.diff(valid) > 1)[0]+1):
                points = [QPointF(xs[m], ys[k, m]) for m in run]
                if len(points) > 1:
                    p.drawPolyline(QPolygonF(points))
                radius = 3.3 if chosen else 2
                for pt in points:
                    p.drawEllipse(pt, radius, radius)
            p.setBrush(Qt.NoBrush)

    def hit(self, pos):
        box = self.area(self.size())
        d = self.data
        if d is None or not box.contains(pos):
            return None
        if not self.view:
            nf, nd = d.passed.shape
            return (min(nf-1, int((pos.x()-box.left())/box.width()*nf)),
                    min(nd-1, int((box.bottom()-pos.y())/box.height()*nd)))
        xs, ys, *_ = self._coordinates(box)
        distance = np.hypot(xs-pos.x(), ys-pos.y())
        distance[~np.isfinite(distance)] = np.inf
        k, m = map(int, np.unravel_index(distance.argmin(), distance.shape))
        if distance[k, m] > 12:
            # 点在线段上时吸附到较近的实测端点，不跨越缺测区。
            right = int(xs.searchsorted(pos.x()))
            if not 0 < right < len(xs) or xs[right] == xs[right-1]:
                return None
            t = (pos.x()-xs[right-1])/(xs[right]-xs[right-1])
            segment = ys[:, right-1]*(1-t) + ys[:, right]*t
            error = np.abs(segment-pos.y())
            error[~np.isfinite(error)] = np.inf
            k = int(error.argmin())
            if error[k] > 6:
                return None
            m = right-1 if t < .5 else right
        return (m, k) if self.view == 1 else (k, m)

    def select(self, i, j):
        self.data.current = (i, j)
        self.update()
        self.picked.emit(i, j)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            idx = self.hit(event.position())
            if idx is not None:
                self.select(*idx)
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        steps = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0),
                 Qt.Key_Up: (0, 1), Qt.Key_Down: (0, -1)}
        if self.data is not None and event.key() in steps:
            i, j = self.data.current
            di, dj = steps[event.key()]
            nf, nd = self.data.passed.shape
            if 0 <= i+di < nf and 0 <= j+dj < nd:
                self.select(i+di, j+dj)
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        idx = self.hit(event.position())
        self.setCursor(Qt.CrossCursor if idx is not None else Qt.ArrowCursor)
        if idx is None:
            QToolTip.hideText()
            return
        i, j = idx
        d = self.data
        metrics = "    ".join(f"{k.upper()}  {_num(v[idx])}" for k, v in d.values.items())
        QToolTip.showText(event.globalPosition().toPoint(),
                          f"离焦  {_num(d.focus[i])} nm    剂量  {_num(d.dose[j], 8)} mJ/cm²    {d.status(idx)}"
                          f"\n{metrics}  (nm)", self)


class Analysis(QWidget):
    """显示 process.run 的结果。selected 仅在用户选点时发出，顺序为焦面、剂量。"""
    selected = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Windows 的 offscreen 插件可能没有注册系统字体。
        if os.name == "nt" and not QFontDatabase.families():
            fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            for file in ("msyh.ttc", "msyhbd.ttc"):
                QFontDatabase.addApplicationFont(str(fonts / file))
        if "Microsoft YaHei UI" in QFontDatabase.families():
            font = self.font()
            font.setFamily("Microsoft YaHei UI")
            self.setFont(font)
        self.setMinimumWidth(700)
        self.setObjectName("processAnalysis")
        self.setStyleSheet("""
            QWidget#processAnalysis { background: white; color: #153452; }
            #processAnalysis QTabBar::tab {
                background: white; color: #45647c; padding: 8px 12px; font-weight: bold;
                border-bottom: 3px solid #e4eef4;
            }
            #processAnalysis QTabBar::tab:selected {
                background: #ebf9fc; color: #006d82; border-bottom-color: #00a7bf;
            }
            #processAnalysis QPushButton, #processAnalysis QComboBox {
                border: 1px solid #bdcfdf; border-radius: 4px; padding: 5px 10px;
                color: #153452; background: white;
            }
            #processAnalysis QPushButton:hover { background: #e7f7fa; }
            #processAnalysis QPushButton#exportPlot { background: #007f98; color: white; }
            #processAnalysis QPushButton#exportPlot:hover { background: #006e85; }
            #processAnalysis QPushButton:disabled, #processAnalysis QPushButton#exportPlot:disabled {
                color: #8296a8; background: #eff4f8;
            }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 7, 10, 0)
        bar.setSpacing(8)
        root.addLayout(bar)
        self.plot = _Plot(self)
        root.addWidget(self.plot, 1)
        self.plot.picked.connect(self.selected)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setUsesScrollButtons(False)
        for title, tip in zip(TITLES, _TAB_TIPS):
            self.tabs.setTabToolTip(self.tabs.addTab(title), tip)
        self.tabs.currentChanged.connect(self._change_view)
        bar.addWidget(self.tabs)
        self.metric_box = QComboBox()
        self.metric_box.setAccessibleName("热力图指标")
        self.metric_box.addItems([k.upper() for k in METRICS])
        for i, key in enumerate(METRICS):
            self.metric_box.setItemData(i, _METRIC_TIPS[key], Qt.ToolTipRole)
        self.metric_box.setToolTip(self.metric_box.currentData(Qt.ToolTipRole))
        self.metric_box.setMinimumWidth(78)
        self.metric_box.currentTextChanged.connect(self._change_metric)
        bar.addWidget(self.metric_box)
        bar.addStretch()
        self.best_button = QPushButton("最优点")
        self.best_button.setToolTip("定位到工艺搜索最优点，该点可能超限")
        self.best_button.clicked.connect(lambda: self.plot.select(*self.plot.data.best))
        bar.addWidget(self.best_button)
        self.export_button = QPushButton("导出图…")
        self.export_button.setObjectName("exportPlot")
        self.export_button.clicked.connect(self._save_dialog)
        bar.addWidget(self.export_button)
        self.set_result({}, None, None)

    def set_result(self, c, mask, result):
        """传入目标掩模和工艺矩阵。result 为 None 时清空。"""
        data = _Window(c, mask, result) if result is not None else None
        self.plot.data = data
        self.plot._background = None
        self.best_button.setText("最优点" if data is None or data.has_window else "候选点")
        self.best_button.setEnabled(data is not None and data.found)
        self.export_button.setEnabled(data is not None)
        self.plot.update()

    def set_current(self, i, j):
        """同步焦面、剂量索引并刷新图表，不发出 selected。忽略空结果和越界选点。"""
        data = self.plot.data
        if data is None or not (0 <= i < len(data.focus) and 0 <= j < len(data.dose)):
            return
        if data.current != (i, j):
            data.current = (i, j)
            self.plot.update()

    def _change_view(self, index):
        self.plot.view = index
        self.metric_box.setVisible(index == 0)
        self.plot.update()

    def _change_metric(self, text):
        self.plot.metric_key = text.lower()
        self.metric_box.setToolTip(self.metric_box.currentData(Qt.ToolTipRole))
        self.plot.update()

    def export(self, path):
        """保存当前图、图例和选点读数。PNG 为双倍分辨率，SVG 保留矢量曲线。"""
        if self.plot.data is None:
            raise ValueError("暂无可导出的工艺窗口数据")
        suffix = Path(path).suffix.lower()
        if suffix not in (".png", ".svg"):
            raise ValueError("请选择 PNG 或 SVG 格式")
        file = QSaveFile(str(path))
        if not file.open(QIODevice.WriteOnly):
            raise OSError(file.errorString())
        size = self.plot.size().expandedTo(QSize(960, 560))
        if suffix == ".svg":
            device = QSvgGenerator()
            device.setOutputDevice(file)
            device.setSize(size)
            device.setViewBox(QRectF(QPointF(), size))
            device.setTitle(TITLES[self.plot.view])
        else:
            device = QImage(size*2, QImage.Format_RGB32)
        with QPainter(device) as p:
            if not p.isActive():
                raise OSError("无法创建图像")
            if suffix == ".png":
                p.scale(2, 2)
            self.plot.draw(p, size)
        if suffix == ".png" and not device.save(file, "PNG"):
            raise OSError("无法写入 PNG 图像")
        if not file.commit():
            raise OSError(file.errorString())

    def _save_dialog(self):
        title = TITLES[self.plot.view]
        if not self.plot.view:
            title += "_" + self.plot.metric_key.upper()
        path, fmt = QFileDialog.getSaveFileName(
            self, "导出当前图", title, "PNG 图像 (*.png);;SVG 矢量图 (*.svg)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".svg" if fmt.startswith("SVG") else ".png"
        try:
            self.export(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

