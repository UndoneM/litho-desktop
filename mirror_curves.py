"""扫描曝光镜组指令。输入为绝对毫秒和已换算的物理量，显示时不再乘行程。"""
from dataclasses import dataclass
from math import floor, isfinite, log10

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget


_MIRRORS = (1, 2, 3, 4, 6)
_AXES = ('Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz')
_COLORS = ('#007e88', '#4063b3', '#994ca2', '#39833f', '#b64151')
_INK, _NOTE, _GOLD = '#153858', '#486984', '#c9771e'
_LEFT = Qt.AlignLeft | Qt.AlignVCenter
_RIGHT = Qt.AlignRight | Qt.AlignVCenter


@dataclass(frozen=True)
class _Channel:
    column: int | None
    name: str
    unit: str
    color: str


def _channels(mirror, axis):
    if mirror == -1:
        return [_Channel(30+i, f'DM{i+1:02d}', '单位指令', _GOLD) for i in range(16)]
    if mirror == 0:
        if axis not in range(6):
            raise ValueError('axis 应为 0 至 5')
        unit = 'nm' if axis < 3 else 'µrad'
        return [_Channel(6*i+axis, f'M{m}', f'{_AXES[axis]} / {unit}', _COLORS[i])
                for i, m in enumerate(_MIRRORS)]
    if mirror not in range(1, 7):
        raise ValueError('mirror 应为 -1、0 或 1 至 6')
    # M5 没有指令列，最后一组刚体列始终对应 M6。
    index = None if mirror == 5 else _MIRRORS.index(mirror)
    color = '#59758b' if index is None else _COLORS[index]
    return [_Channel(None if index is None else 6*index+i, name, 'nm' if i < 3 else 'µrad', color)
            for i, name in enumerate(_AXES)]


def _limit(values):
    """每行独立对称量程。常量也保留零位，零指令显示 ±1。"""
    peak = np.max(np.abs(values), initial=0., where=np.isfinite(values))
    if not peak:
        return 1.
    base = 10. ** floor(log10(peak))
    for step in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        limit = step * base
        if peak <= limit and isfinite(limit):
            return limit
    return float(peak)


def _signed(value, digits=5):
    if not isfinite(value):
        return '—'
    if value == 0:
        return '0'
    s = f'{value:+.{digits}g}'
    return s.replace('e-0', 'e-').replace('e+0', 'e+').replace('-', '−')


def _font(size, bold=False):
    font = QFont('Microsoft YaHei UI')
    font.setPixelSize(size)
    font.setBold(bold)
    return font


class _Layout:
    """绘制与鼠标命中共用的几何参数，横坐标以每列左缘为原点。"""
    def __init__(self, size, limits):
        w, h = size.width(), size.height()
        self.cols = 2 if len(limits) == 16 and (h < 620 or w >= 800) else 1
        self.rows = len(limits) // self.cols
        self.width = w / self.cols
        self.compact = self.width < 320
        self.footer = 24 if h < 400 else 28
        self.step = (h - self.footer) / self.rows
        small = self.step < 41 or self.compact
        self.label = _font(12 if small else 14, True)
        self.value = _font(11 if self.compact else 12 if small else 14)
        self.tick = _font(10 if self.compact else 11 if small or w < 500 else 12)
        fm = QFontMetricsF(self.tick)
        tick_width = max(fm.horizontalAdvance(_signed(-v)) for v in limits)
        self.gutter = min(self.width * .36, 76 if self.compact else 100)
        self.left = self.gutter + min(tick_width+10, self.width*.28)
        self.right = self.width - (8 if self.compact else 14)
        self.span = max(1., self.right - self.left)
        self.amplitude = max(1., self.step/2 - max(8., fm.height()/2+2))


def _envelope(x, y, dpr):
    """密集记录按屏幕像素保留首尾和峰谷，始终按原时间顺序连线。"""
    if len(x) <= 4 * (1 + (x[-1]-x[0])*dpr):
        return x, y
    edges = np.r_[0, np.flatnonzero(np.diff(np.floor(x*dpr)))+1, len(x)]
    keep = []
    for a, b in zip(edges[:-1], edges[1:]):
        part = y[a:b]
        keep.extend(sorted({a, a+part.argmin(), a+part.argmax(), b-1}))
    return x[keep], y[keep]


class MirrorCurves(QWidget):
    """五镜同轴、单镜六轴（M5 固定）或 DM 十六路时序。双击总览行选择镜面。"""
    seek = Signal(float)
    choose = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setAccessibleName('镜组指令时序')
        self._times = np.empty(0)
        self._time = None
        self._drag = None
        self._background = None

    def sizeHint(self):
        return QSize(720, 300)

    def minimumSizeHint(self):
        return QSize(360, 300)

    def set_data(self, times, values, mirror=0, axis=2):
        """times 为非递减的绝对毫秒，values 为 N×46。切换视图保留当前时刻。"""
        channels = _channels(mirror, axis)
        t = np.array(times, dtype=float, copy=True)
        data = np.asarray(values, dtype=float)
        if t.ndim != 1 or not np.isfinite(t).all() or np.any(t[1:] < t[:-1]):
            raise ValueError('times 应为一维、有限、非递减的绝对时间')
        if not len(t) and data.shape == (0,):
            data = data.reshape(0, 46)
        if data.shape != (len(t), 46):
            raise ValueError('values 形状应为 (N, 46)')
        if mirror == 5:
            traces = np.zeros((len(channels), len(t)))
        else:
            traces = data.T[[ch.column for ch in channels]]
            traces[~np.isfinite(traces)] = np.nan
        if len(t) > 1 and t[0] == t[-1]:
            t, traces = t[-1:].copy(), traces[:, -1:].copy()
        self._times, self._traces = t, traces
        self._mirror, self._channels = mirror, channels
        self.setAccessibleDescription('M5 固定，六轴指令均为零' if mirror == 5 else '')
        self._limits = [_limit(row) for row in traces]
        self._relayout()
        self._drag = None
        previous, self._time = self._time, None
        if len(t):
            self.set_time(t[0] if previous is None else previous)
        else:
            self._current = None
            self.update()

    def set_time(self, ms):
        """定位到区间内的绝对时间，线性取样，不回发 seek。重合节点取末值。"""
        t = self._times
        if not len(t) or not isfinite(ms):
            return
        ms = float(max(t[0], min(ms, t[-1])))
        if ms == self._time:
            return
        self._time = ms
        i = t.searchsorted(ms, side='right') - 1
        self._current = self._traces[:, i]
        if ms > t[i]:
            f = (ms - t[i]) / (t[i+1] - t[i])
            self._current = self._current*(1-f) + self._traces[:, i+1]*f
        self.update()

    def _relayout(self):
        self._background = None
        if len(self._times):
            self._layout = _Layout(self.size(), self._limits)

    def resizeEvent(self, event):
        self._relayout()
        super().resizeEvent(event)

    def _x(self, ms):
        start, end = self._times[0], self._times[-1]
        fraction = .5 if start == end else (ms-start)/(end-start)
        return self._layout.left + fraction*self._layout.span

    def _seek_at(self, x, *, pressed=False):
        # 拖动跨列时仍沿用按下处的时间轴，松开时补上最后一个位置。
        g = self._layout
        dx = x - self._drag*g.width - g.left
        start, end = self._times[0], self._times[-1]
        if dx <= .5:
            ms = start
        elif dx >= g.span-.5:
            ms = end
        else:
            ms = start + (dx/g.span)*(end-start)
        if pressed or ms != self._time:
            self.set_time(ms)
            self.seek.emit(float(ms))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and len(self._times):
            pos, layout = event.position(), self._layout
            col = int(pos.x() // layout.width)
            if layout.left-3 <= pos.x()-col*layout.width <= layout.right+3:
                self._drag = col
                self._seek_at(pos.x(), pressed=True)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None and event.buttons() & Qt.LeftButton:
            self._seek_at(event.position().x())
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag is not None:
            self._seek_at(event.position().x())
            self._drag = None
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if len(self._times) and self._mirror == 0 and event.button() == Qt.LeftButton:
            row = int(event.position().y() // self._layout.step)
            if 0 <= row < len(_MIRRORS):
                self._drag = None
                self.choose.emit(_MIRRORS[row])
                return
        super().mouseDoubleClickEvent(event)

    def _time_axis(self, p):
        g = self._layout
        bottom = self.height()-g.footer
        start, end = self._times[0], self._times[-1]
        p.fillRect(QRectF(0, bottom, g.width, g.footer), QColor('#eff6fa'))
        p.setFont(g.tick)
        fm = QFontMetricsF(g.tick)
        # 即使起点很大、时间窗很短，也用足够的小数位区分相邻时刻。
        span = end-start
        digits = max(2, 1-floor(log10(span))) if span else 3
        text_width = max(fm.horizontalAdvance(f'{v:.{digits}f}') for v in (start, end))
        # 两端文字向图内收，端点到相邻刻度需要至少一个半标签宽。
        spacing = max(64, 1.5*text_width + 12)
        count = max(1, min(10, int(g.span / spacing))) if span else 0
        for t in np.linspace(start, end, count+1):
            x = self._x(t)
            p.setPen(QPen(QColor('#dce8f0'), 1))
            p.drawLine(QPointF(x, 0), QPointF(x, bottom))
            p.setPen(QColor(_NOTE))
            label = f'{t:.{digits}f}'
            width = min(text_width+3, g.span/2 if span else g.span)
            left = max(g.left-4, min(x-width/2, g.right+4-width))
            _text(p, QRectF(left, bottom, width, g.footer), Qt.AlignCenter, label)

    def _row(self, p, index, x):
        g, channel = self._layout, self._channels[index]
        center = (index % g.rows + .5) * g.step
        bottom = center+g.step/2
        limit = self._limits[index]
        pad = 6 if g.compact else 12
        color = QColor(channel.color)
        p.setPen(QPen(QColor('#e0ebf2'), 1))
        p.drawLine(QPointF(0, bottom), QPointF(g.width, bottom))
        p.setFont(g.label)
        p.setPen(color if self._mirror != -1 else QColor('#995215'))
        _text(p, QRectF(pad, center-19, g.gutter-pad-2, 19), _LEFT, channel.name)
        p.setFont(g.tick)
        p.setPen(QColor(_NOTE))
        if self._mirror != -1 or (g.gutter >= 100 and g.step >= 41):
            unit_x = pad + QFontMetricsF(g.label).horizontalAdvance(channel.name) + 7
            _text(p, QRectF(unit_x, center-18, g.gutter-unit_x-2, 18), _LEFT, channel.unit)
        if self._mirror == 5:
            _text(p, QRectF(pad+22, center, g.gutter-pad-24, 18), _LEFT, 'M5 固定')

        # 零线始终可见。行高允许时才在上下界之间补充刻度。
        ticks = [1, -1]
        if g.step >= 51:
            ticks.append(0)
        if g.step >= 100:
            ticks.extend([.5, -.5])
        for tick in ticks:
            y = center - tick*g.amplitude
            p.setPen(QColor(_NOTE))
            _text(p, QRectF(g.gutter, y-10, g.left-g.gutter-5, 20), _RIGHT, _signed(tick*limit))
            if tick and g.step >= 51:
                p.setPen(QPen(QColor('#e6eef4'), 1, Qt.DashLine))
                p.drawLine(QPointF(g.left, y), QPointF(g.right, y))
        p.setPen(QPen(QColor('#94afc2'), 1))
        p.drawLine(QPointF(g.left, center), QPointF(g.right, center))
        p.setPen(QPen(color, 1.6 if g.step < 41 else 1.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        values = self._traces[index]
        if self._mirror == 5 or np.all(values == values[0]):
            y = center - values[0]/limit*g.amplitude
            if isfinite(y) and (len(values) > 1 or self._mirror == 5):
                p.drawLine(QPointF(g.left, y), QPointF(g.right, y))
            return
        # 缺测区间断开。光标始终从原始数据取值，与绘制时的抽稀无关。
        edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(values), False]))
        for a, b in edges.reshape(-1, 2):
            px, v = _envelope(x[a:b], values[a:b], p.device().devicePixelRatioF())
            py = center - v/limit*g.amplitude
            if len(px) == 1:
                p.drawPoint(QPointF(px[0], py[0]))
                continue
            path = QPainterPath(QPointF(px[0], py[0]))
            for xx, yy in zip(px[1:], py[1:]):
                path.lineTo(xx, yy)
            p.drawPath(path)

    def _render_background(self):
        g, dpr = self._layout, self.devicePixelRatioF()
        image = QPixmap(self.size()*dpr)
        image.setDevicePixelRatio(dpr)
        image.fill(QColor('white'))
        x = self._x(self._times)
        with QPainter(image) as p:
            p.setRenderHint(QPainter.Antialiasing)
            for col in range(g.cols):
                p.fillRect(QRectF(0, 0, g.gutter, self.height()), QColor('#f5f9fc'))
                self._time_axis(p)
                for row in range(g.rows):
                    self._row(p, col*g.rows+row, x)
                p.translate(g.width, 0)
            if g.cols == 2:
                p.resetTransform()
                p.fillRect(QRectF(g.width-1, 0, 1, self.height()), QColor('#bdd3e2'))
        return image

    def _cursor(self, p, col):
        g, x = self._layout, self._x(self._time)
        bottom = self.height()-g.footer
        pad = 6 if g.compact else 12
        cursor = QColor(_GOLD if self._mirror != -1 else _INK)
        p.setPen(QPen(cursor, 1.4))
        p.drawLine(QPointF(x, 0), QPointF(x, bottom))
        p.fillRect(QRectF(0, bottom+3, 3, g.footer-6), cursor)
        p.setFont(g.tick)
        p.setPen(QColor(_INK))
        span = self._times[-1]-self._times[0]
        digits = max(3, -floor(log10(span/g.span))) if span else 3
        _text(p, QRectF(pad, bottom, g.left-pad-10, g.footer), _LEFT, f'{self._time:.{digits}f} ms')
        p.setFont(g.value)
        for row in range(g.rows):
            i = col*g.rows + row
            center = (row+.5)*g.step
            value = self._current[i]
            p.setPen(QColor(_INK))
            _text(p, QRectF(pad, center, g.gutter-pad-2, 19), _LEFT, _signed(value, 4 if g.compact else 5))
            if isfinite(value):
                y = center - value/self._limits[i]*g.amplitude
                p.setPen(QPen(QColor('white'), 1.3))
                p.setBrush(QColor(self._channels[i].color))
                radius = 3.2 if g.step < 41 else 4.
                p.drawEllipse(QPointF(x, y), radius, radius)

    def paintEvent(self, event):
        with QPainter(self) as p:
            if not len(self._times):
                p.fillRect(self.rect(), QColor('white'))
                p.setPen(QColor(_NOTE))
                p.drawText(self.rect(), Qt.AlignCenter, '暂无镜组指令')
                return
            if self._background is None or self._background.devicePixelRatioF() != self.devicePixelRatioF():
                self._background = self._render_background()
            p.drawPixmap(0, 0, self._background)
            p.setRenderHint(QPainter.Antialiasing)
            for col in range(self._layout.cols):
                self._cursor(p, col)
                p.translate(self._layout.width, 0)


def _text(p, rect, align, text):
    """窄列中的长数值保留符号和指数，避免横向溢出。"""
    width = p.fontMetrics().horizontalAdvance(text) + 1
    if width <= rect.width():
        p.drawText(rect, align, text)
    elif rect.width() > 0:
        p.save()
        p.translate(rect.topLeft())
        p.scale(rect.width()/width, 1)
        p.drawText(QRectF(0, 0, width, rect.height()), align, text)
        p.restore()
