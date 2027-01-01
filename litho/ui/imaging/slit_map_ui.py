"""Image-side slit irradiance. The small plot and editor share the same XY transform."""
from math import ceil, floor, isfinite
import re

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt

from litho.imaging.slit_profile import sample_positions, validate_map


_X = range(-12, 13, 2)
_INK = '#25465e'
_TEAL = '#007a77'
_ACCENT = '#c75014'
_SCALE = ('#18234d', '#255397', '#137e9e', '#16a699', '#80d695', '#ffe46b')
_RGB = np.array([G.QColor(s).getRgb()[:3] for s in _SCALE])
_LUT = np.column_stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(c)), c)
                        for c in _RGB.T]).round().astype('uint8')
_WEIGHT = 'I / 本列总和'
_FORMULAS = f'列内占比（积分权重）= {_WEIGHT}'
_NORMALIZATION = f'{_FORMULAS}。各 X 列沿 Y 独立归一化，色条上限为所有列内占比的最大值。'


def _percent(weight):
    return f'{weight*100:.2f}'.rstrip('0').rstrip('.') + '%'


def _arc(x, sag):
    return 32 - np.sqrt(32**2 - x*x) if sag is None else sag * (x/13)**2


def _number(value):
    return str(float(value)).removesuffix('.0')


class _SlitPlot(W.QWidget):
    picked = C.Signal(int, int)

    def __init__(self, large=False):
        super().__init__()
        self.large = large
        if large:
            self.setMinimumHeight(108)
        else:
            self.setFixedHeight(108)
        self.setMouseTracking(True)
        self.setAccessibleName(f'像方 XY 列内占比 {_WEIGHT}')
        self.setAccessibleDescription(_NORMALIZATION)
        self.values = None
        self.column = None
        self.message = '请检查狭缝光强数据'

    def sizeHint(self):
        return C.QSize(900, 234) if self.large else C.QSize(330, 108)

    def display(self, values, width, sag, column, message='请检查狭缝光强数据'):
        self.values, self.slit_width, self.sag = values, width, sag
        self.column, self.message = column, message
        self.setToolTip('')
        if values is not None:
            self.offsets = sample_positions(len(values), width)
            # Each X column is an independent Y profile. Scaling before summing
            # gives I / sum(I) without overflowing on large finite measurements.
            scaled = values / values.max(axis=0)
            self.weights = scaled / scaled.sum(axis=0)
            # Only the color lookup uses the common display range. Keep all
            # weights at full precision and suppress roundoff at color boundaries.
            self.scale_max = float(self.weights.max())
            self._levels = (self.weights / self.scale_max).round(12)
        self.update()

    def _roomy(self):
        return self.large and self.height() >= 150 and self.width() >= 500

    def _area(self):
        left, right, top, bottom = (58, 84, 12, 30) if self._roomy() else (42, 66, 7, 22)
        return C.QRectF(left, top, max(1, self.width()-left-right), self.height()-top-bottom)

    def _transform(self):
        box = self._area()
        edge = _arc(13, self.sag)
        sy = (box.height()-8) / (abs(edge) + self.slit_width)
        low = min(0, edge) - self.slit_width/2
        return G.QTransform(box.width()/26, 0, 0, -sy, box.center().x(), box.bottom()-4 + sy*low)

    def _cell(self, pos):
        if self.values is None:
            return None
        point = self._transform().inverted()[0].map(pos)
        x = point.x()
        if -13 <= x <= 13:
            t = (point.y()-_arc(x, self.sag))/self.slit_width + .5
            if 0 <= t <= 1:
                return min(int(t*len(self.values)), len(self.values)-1), min(int((x+13)/2), 12)
        return None

    def mouseMoveEvent(self, event):
        cell = self._cell(event.position())
        text = ''
        if cell:
            i, j = cell
            x, dy = _X[j], self.offsets[i]
            y = _arc(x, self.sag) + dy
            text = (f'第 {i+1} 行 · 第 {j+1} 列    X = {x} mm    Y = {y:.6g} mm    ΔY = {dy:.6g} mm\n'
                    f'光强 I = {_number(self.values[i,j])}    列内占比 = {self.weights[i,j]:.6g}'
                    f'（{_percent(self.weights[i,j])}）')
        if text != self.toolTip():
            self.setToolTip(text)
            W.QToolTip.showText(event.globalPosition().toPoint(), text, self)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.setToolTip('')
        W.QToolTip.hideText()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        cell = self._cell(event.position())
        if cell and self.large and event.button() == Qt.LeftButton:
            self.picked.emit(*cell)
        super().mousePressEvent(event)

    def _raster(self, box, transform):
        # Integrate piecewise-constant bins over each pixel's Y span. Even a
        # single bright bin in a 257-row slit contributes at preview resolution.
        dpr = self.devicePixelRatioF()
        w, h = round(box.width()*dpr), round(box.height()*dpr)
        x = (np.arange(w)+.5)*26/w-13
        cols = ((x+13)/2).astype(int)
        y = (np.linspace(box.bottom(), box.top(), h+1) - transform.dy()) / transform.m22()
        n = len(self.values)
        levels = np.zeros((h, w))
        for j, values in enumerate(self._levels.T):
            a, b = np.searchsorted(cols, [j, j+1])
            edges = ((y[:, None] - _arc(x[a:b], self.sag))/self.slit_width + .5)*n
            edges = edges.clip(0, n)
            total = np.interp(edges, np.arange(n+1), np.r_[0., values.cumsum()])
            span = np.diff(edges, axis=0)
            np.divide(np.diff(total, axis=0), span, out=levels[:, a:b], where=span > 0)
        rgb = _LUT[(levels[::-1].clip(0, 1)*255).round().astype('uint8')]
        return G.QImage(rgb.data, w, h, rgb.strides[0], G.QImage.Format_RGB888).copy()

    def _strip(self, transform, left, right, extra=0):
        x = np.linspace(left, right, (right-left)*6+1)
        y = _arc(x, self.sag)
        half = self.slit_width/2 + extra
        path = G.QPainterPath()
        path.moveTo(left, y[0]-half)
        for u, v in zip(x, y):
            path.lineTo(u, v-half)
        for u, v in zip(x[::-1], y[::-1]):
            path.lineTo(u, v+half)
        path.closeSubpath()
        return transform.map(path)

    def _draw_slit(self, p, box, tr):
        outline = self._strip(tr, -13, 13)
        p.save()
        p.setClipPath(outline)
        p.drawImage(box, self._raster(box, tr))
        p.setPen(G.QPen(G.QColor(255, 255, 255, 128), 1 if self.large else .65))
        for x in range(-11, 12, 2):
            px = tr.map(C.QPointF(x, 0)).x()
            p.drawLine(C.QPointF(px, box.top()), C.QPointF(px, box.bottom()))
        p.restore()
        p.setPen(G.QPen(G.QColor('#163d54'), 1.2 if self.large else .9))
        p.drawPath(outline)
        if self.column is not None:
            x = _X[self.column]
            # Leave the heatmap visible between the strokes even on very thin slits.
            extra = max(0., 4 / -tr.m22() - self.slit_width/2)
            selected = self._strip(tr, x-1, x+1, extra)
            for color, width in (('white', 4), (_ACCENT, 2)):
                p.setPen(G.QPen(G.QColor(color), width if self.large else width*.75))
                p.drawPath(selected)
        if self.large and box.width() >= 630 and -tr.m22()*self.slit_width/len(self.values) >= 20:
            for i, dy in enumerate(self.offsets):
                for j, x in enumerate(_X):
                    pos = tr.map(C.QPointF(x, _arc(x, self.sag)+dy))
                    value = self._levels[i, j]
                    p.setPen(G.QColor('#092f40' if value >= .56 else 'white'))
                    p.drawText(C.QRectF(pos.x()-25, pos.y()-9, 50, 18), Qt.AlignCenter, _percent(self.weights[i, j]))

    def _axes(self, p, box, tr):
        p.fillRect(box, G.QColor('#f3f8fb'))
        grid = G.QPen(G.QColor('#d7e4ed'), .8, Qt.DashLine)
        selected = _X[self.column] if self.column is not None else None
        for x in _X:
            if x != selected and box.width() < 390:
                if x % 6 or (selected is not None and abs(x-selected)*tr.m11() < 25):
                    continue
            px = tr.map(C.QPointF(x, 0)).x()
            p.setPen(grid)
            p.drawLine(C.QPointF(px, box.top()), C.QPointF(px, box.bottom()))
            if x == selected:
                p.setPen(Qt.NoPen)
                p.setBrush(G.QColor(_ACCENT))
                p.drawRoundedRect(C.QRectF(px-12, box.bottom()+3, 24, 16), 3, 3)
                p.setBrush(Qt.NoBrush)
            p.setPen(G.QColor('white' if x == selected else _INK))
            p.drawText(C.QRectF(px-16, box.bottom()+2, 32, 18), Qt.AlignCenter, str(x))
        sy = -tr.m22()
        spacing = 22 if box.height() >= 120 else 13
        step = next((s for s in (.05, .1, .2, .5, 1, 2, 5, 10) if s*sy >= spacing), 10)
        for k in range(ceil((tr.dy()-box.bottom())/(sy*step)), floor((tr.dy()-box.top())/(sy*step))+1):
            py = tr.dy()-sy*k*step
            p.setPen(G.QPen(G.QColor('#aec5d4'), 1) if k == 0 else grid)
            p.drawLine(C.QPointF(box.left(), py), C.QPointF(box.right(), py))
            p.setPen(G.QColor(_INK))
            p.drawText(C.QRectF(12, py-9, box.left()-16, 18), Qt.AlignRight | Qt.AlignVCenter, f'{k*step:g}')
        p.setPen(G.QColor(_INK))
        p.save()
        p.translate(14 if self._roomy() else 9, box.center().y())
        p.rotate(-90)
        p.drawText(C.QRectF(-35, -9, 70, 18), Qt.AlignCenter, 'Y / mm')
        p.restore()
        cx = (box.right()+self.width())/2
        p.drawText(C.QRectF(cx-25, box.bottom()+2, 50, 18), Qt.AlignCenter, 'X / mm')
        p.save()
        legend = G.QFont('Microsoft YaHei UI')
        legend.setPixelSize(12 if self._roomy() else 10)
        p.setFont(legend)
        p.drawText(C.QRectF(box.right(), box.top()-5, self.width()-box.right(), 18), Qt.AlignCenter, _WEIGHT)
        p.restore()
        bar = C.QRectF(box.right()+(9 if self._roomy() else 5), box.top()+17, 12 if self._roomy() else 9, box.height()-20)
        gradient = G.QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for i, color in enumerate(_SCALE):
            gradient.setColorAt(i/(len(_SCALE)-1), G.QColor(color))
        p.fillRect(bar, gradient)
        for t in ((0, .25, .5, .75, 1) if self._roomy() else (0, .5, 1)):
            p.drawText(C.QRectF(bar.right()+4, bar.bottom()-t*bar.height()-9, 48, 18),
                       Qt.AlignLeft | Qt.AlignVCenter, _percent(t*self.scale_max))

    def paintEvent(self, event):
        with G.QPainter(self) as p:
            p.fillRect(self.rect(), G.QColor('white'))
            p.setRenderHint(G.QPainter.Antialiasing)
            p.setPen(G.QColor(_INK))
            if self.values is None:
                p.drawText(self.rect(), Qt.AlignCenter, self.message)
                return
            f = G.QFont('Segoe UI')
            f.setPixelSize(12 if self._roomy() else 11)
            p.setFont(f)
            box, tr = self._area(), self._transform()
            self._axes(p, box, tr)
            self._draw_slit(p, box, tr)


class _NumberDelegate(W.QStyledItemDelegate):
    """Short display labels, full precision in the editing line."""
    def displayText(self, value, locale):
        try:
            v = float(value)
            table = self.parent()
            room = table.columnWidth(0)-7
            for digits in (6, 5, 4, 3, 2):
                text = f'{v:.{digits}g}'
                if table.fontMetrics().horizontalAdvance(text) <= room:
                    return text
            return f'{v:.1g}'
        except ValueError:
            return value


class _Table(W.QTableWidget):
    pasteRequested = C.Signal()

    def __init__(self, rows, width):
        super().__init__(len(rows), len(_X))
        self.setAccessibleName('相对光强，行沿负 Y 到正 Y，列沿负 X 到正 X')
        self.setItemDelegate(_NumberDelegate(self))
        self.setSelectionMode(W.QAbstractItemView.ContiguousSelection)
        self.setAlternatingRowColors(True)
        self.setHorizontalHeaderLabels([str(x) for x in _X])
        self.setVerticalHeaderLabels([f'{y:.6g}' for y in sample_positions(len(rows), width)])
        self.horizontalHeader().setMinimumSectionSize(49)
        self.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.verticalHeader().setDefaultSectionSize(30)
        self.setMinimumHeight(82)
        self.fill(0, 0, rows)
        self.itemChanged.connect(self._update_tip)

    def _update_tip(self, item):
        with C.QSignalBlocker(self):
            item.setToolTip(f'I = {item.text()}')

    def fill(self, top, left, rows):
        with C.QSignalBlocker(self):
            for i, row in enumerate(rows, top):
                for j, value in enumerate(row, left):
                    item = W.QTableWidgetItem(_number(value))
                    item.setToolTip(f'I = {item.text()}')
                    item.setTextAlignment(Qt.AlignCenter)
                    self.setItem(i, j, item)

    def keyPressEvent(self, event):
        if event.matches(G.QKeySequence.Paste):
            self.pasteRequested.emit()
        elif event.matches(G.QKeySequence.Copy) and self.selectedRanges():
            r = self.selectedRanges()[0]
            lines = ['\t'.join(self.item(i, j).text() for j in range(r.leftColumn(), r.rightColumn()+1))
                     for i in range(r.topRow(), r.bottomRow()+1)]
            W.QApplication.clipboard().setText('\n'.join(lines))
        else:
            super().keyPressEvent(event)


def _paste_block(text):
    lines = text.splitlines()
    if not lines or not text.strip():
        raise ValueError('请先从表格复制光强数值。')
    rows = []
    for i, line in enumerate(lines, 1):
        fields = re.split(r'[\t,，;；]', line) if re.search(r'[\t,，;；]', line) else line.split()
        if not fields or rows and len(fields) != len(rows[0]):
            raise ValueError('粘贴区域须为完整矩形，不能有空行或缺列。')
        row = []
        for j, field in enumerate(fields, 1):
            try:
                v = float(field)
                if not isfinite(v) or v < 0:
                    raise ValueError
            except ValueError:
                raise ValueError(f'粘贴数据第 {i} 行、第 {j} 列应为非负有限数。') from None
            row.append(v)
        rows.append(row)
    return rows


class _Editor(W.QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.setWindowTitle('逐点编辑狭缝光强')
        self.setWindowFlag(Qt.WindowMaximizeButtonHint)
        available = panel.screen().availableGeometry()
        self.resize(min(980, available.width()-24), min(638, available.height()-54))
        compact = self.height() < 470 or self.width() < 580
        self.setStyleSheet('''
            QDialog {background: #f4f8fb}
            QLabel {color: #456379; font-size: 13px}
            QLabel#section {color: #163d54; font-size: 15px; font-weight: 600}
            QTableWidget {background: white; alternate-background-color: #f5f9fc; color: #153858;
                selection-background-color: #caeeea; selection-color: #10474b;
                gridline-color: #e1eaf0; border: 1px solid #ccdce6; font-family: "Segoe UI"; font-size: 13px}
            QTableWidget QLineEdit {padding: 0; min-height: 0; background: white; color: #153858}
            QHeaderView::section, QTableCornerButton::section {background: #e4eff5; color: #34566d;
                padding: 5px; border: 0; font-size: 12px}
            QPushButton {color: #17445a; background: white; border: 1px solid #b9cedb;
                border-radius: 4px; padding: 6px 13px; font-size: 13px}
            QPushButton:hover {background: #e2f6f4; border-color: #008e90}
            QPushButton#primary {background: #007e77; color: white; border-color: #007e77; padding: 6px 24px}
            QPushButton#primary:hover {background: #006865}
            QPushButton:disabled, QPushButton#primary:disabled {color: #78949f; background: #e2ebef; border-color: #d5e2e7}
        ''')
        self.original = [row[:] for row in panel.rows]
        self.slit_width, self.sag, self.column = panel.slit_width, panel.sag, panel.column
        self.map_on = True
        layout = W.QVBoxLayout(self)
        if compact:
            layout.setContentsMargins(8, 5, 8, 6)
        else:
            layout.setContentsMargins(18, 13, 18, 15)
        layout.setSpacing(4 if compact else 9)
        title = W.QHBoxLayout()
        title.addWidget(self._heading('XY 归一化光强'))
        title.addStretch()
        geometry = '圆弧半径 32 mm' if self.sag is None else f'抛物线弓高 {self.sag:g} mm'
        dimensions = f'13×{len(panel.rows)}'
        details = W.QLabel(dimensions if compact else f'{geometry}    ·    像方缝宽 {self.slit_width:g} mm    ·    {dimensions} 点')
        details.setToolTip(panel.info.toolTip())
        title.addWidget(details)
        layout.addLayout(title)
        self.plot = _SlitPlot(large=True)
        layout.addWidget(self.plot, 5)
        caption = W.QLabel(_FORMULAS if compact else _NORMALIZATION)
        caption.setToolTip(_NORMALIZATION)
        layout.addWidget(caption)
        tools = W.QHBoxLayout()
        tools.addWidget(self._heading('相对光强 I'))
        tools.addWidget(W.QLabel('行 ΔY · 列 X / mm' if compact else '行 ΔY / mm（相对中心线）    ·    列 X / mm'))
        tools.addStretch()
        self.paste_button = self._button('粘贴  Ctrl+V', self.paste)
        self.paste_button.setToolTip('整幅数据直接替换。局部矩形从选区左上角开始粘贴，首行为最小 ΔY。')
        tools.addWidget(self.paste_button)
        layout.addLayout(tools)
        self.table = _Table(panel.rows, self.slit_width)
        layout.addWidget(self.table, 4)
        if self.column is not None:
            self.table.horizontalHeaderItem(self.column).setForeground(G.QColor(_ACCENT))
            self.table.scrollToItem(self.table.item(0, self.column), W.QAbstractItemView.PositionAtCenter)
        self.note = W.QLabel()
        self.note.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        layout.addWidget(self.note)
        footer = W.QHBoxLayout()
        self.reset_button = self._button('重置同分布', self._reset)
        self.reset_button.setToolTip('应用后，所有 X 列将共用主界面的光强分布。')
        self.cancel_button = self._button('取消', self.reject)
        self.apply_button = self._button('应用', self.accept)
        self.apply_button.setObjectName('primary')
        footer.addWidget(self.reset_button)
        footer.addStretch()
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.apply_button)
        layout.addLayout(footer)
        self.plot.picked.connect(self._select)
        self.table.pasteRequested.connect(self.paste)
        self.table.itemChanged.connect(self._refresh)
        self._refresh()
        self.table.setFocus()

    @staticmethod
    def _heading(text):
        label = W.QLabel(text)
        label.setObjectName('section')
        return label

    @staticmethod
    def _button(text, slot):
        button = W.QPushButton(text)
        button.setAutoDefault(False)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(slot)
        return button

    def _select(self, i, j):
        self.table.setCurrentCell(i, j)
        self.table.setFocus()

    def _error(self, message):
        self.note.setStyleSheet('color: #aa411b')
        self.note.setText(message)
        self.note.setToolTip(message)

    def _read(self):
        rows = []
        for i in range(self.table.rowCount()):
            row = []
            for j in range(13):
                try:
                    v = float(self.table.item(i, j).text())
                    if not isfinite(v) or v < 0:
                        raise ValueError
                except ValueError:
                    raise ValueError(f'第 {i+1} 行、第 {j+1} 列（X = {_X[j]} mm）应为非负有限数。') from None
                row.append(v)
            rows.append(row)
        return rows

    def _refresh(self):
        self.note.setStyleSheet(f'color: {_TEAL}')
        self.note.setToolTip('')
        try:
            values = validate_map(self._read(), self.table.rowCount())
        except ValueError as exc:
            self._error(str(exc))
            values = None
        else:
            self.rows = values.tolist()
            self.note.setText('输入非负有限数，每列至少一个正值。' if self.width() < 520 else
                              '输入非负有限数，每列至少一个正值。点击上图可定位表格中的采样点。')
        self.apply_button.setEnabled(values is not None)
        self.plot.display(values, self.slit_width, self.sag, self.column)

    def paste(self):
        try:
            block = _paste_block(W.QApplication.clipboard().text())
            h, w = len(block), len(block[0])
            top = left = 0
            if (h, w) != (self.table.rowCount(), 13) and self.table.selectedRanges():
                anchor = self.table.selectedRanges()[0]
                top, left = anchor.topRow(), anchor.leftColumn()
            if top+h > self.table.rowCount() or left+w > 13:
                raise ValueError(f'粘贴范围超出 {self.table.rowCount()} 行 × 13 列，请检查选区起点。')
        except ValueError as exc:
            self._error(f'未粘贴。{exc}')
            return
        self.table.fill(top, left, block)
        self._select(top, left)
        self._refresh()

    def _reset(self):
        self.map_on = not self.map_on
        self.table.setEnabled(self.map_on)
        self.paste_button.setEnabled(self.map_on)
        self.reset_button.setText('重置同分布' if self.map_on else '继续逐点编辑')
        if self.map_on:
            self._refresh()
        else:
            # The host owns the shared profile. Never derive it from an arbitrary X column.
            self.rows = [row[:] for row in self.original]
            self.plot.display(None, self.slit_width, self.sag, None, '应用后将显示主界面的共用光强分布')
            self.note.setStyleSheet(f'color: {_TEAL}')
            self.note.setToolTip('')
            self.note.setText('所有 X 列将共用主界面的光强分布。')
            self.apply_button.setEnabled(True)

    def accept(self):
        if self.map_on:
            self._refresh()
        if self.apply_button.isEnabled():
            super().accept()


class SlitMapPanel(W.QWidget):
    """The host supplies the current 13 columns, including replicated shared profiles."""
    changed = C.Signal()

    def __init__(self):
        super().__init__()
        if W.QApplication.platformName() == 'offscreen' and not G.QFontDatabase.families():
            for name in ('msyh.ttc', 'msyhbd.ttc', 'segoeui.ttf'):
                G.QFontDatabase.addApplicationFont('C:/Windows/Fonts/' + name)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.setMaximumWidth(400)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.plot = _SlitPlot()
        layout.addWidget(self.plot)
        footer = W.QHBoxLayout()
        self.info = W.QLabel()
        self.info.setStyleSheet('font-size: 12px; color: #456379')
        self.info.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        footer.addWidget(self.info, 1)
        self.edit_button = W.QPushButton('逐点编辑…')
        self.edit_button.setAutoDefault(False)
        self.edit_button.setCursor(Qt.PointingHandCursor)
        self.edit_button.setStyleSheet('''
            QPushButton {font-size: 12px; padding: 4px 9px; color: #006f6c; background: #effaf8;
                         border: 1px solid #a3d5cf; border-radius: 4px}
            QPushButton:hover {background: #d6f3ee; border-color: #14958f}
            QPushButton:disabled {color: #899da6; background: #f2f6f8; border-color: #d6e3e9}
        ''')
        self.edit_button.clicked.connect(self._edit)
        footer.addWidget(self.edit_button)
        layout.addLayout(footer)
        self.set_data([[1.]*13 for _ in range(5)], 2.5, None, False)

    def set_data(self, rows, width, sag, enabled, column=6):
        """Refresh silently. An empty matrix means that the host input is invalid."""
        self.slit_width, self.sag = width, sag
        self.column = column if column in range(13) else None
        self.map_on = bool(enabled)
        try:
            if not 1 <= len(rows) <= 257:
                raise ValueError('请检查积分点数和狭缝光强。')
            values = validate_map(rows, len(rows))
        except ValueError as exc:
            values = None
            self.rows = []
            self.info.setText('光强数据无效')
            self.info.setToolTip(str(exc))
        else:
            self.rows = values.tolist()
            mode = '逐点' if self.map_on else '同分布'
            self.info.setText(f'归一化光强 · {mode} 13×{len(rows)}')
            self.info.setToolTip(f'X 列 × Y 行，表格按 {len(rows)} 行、13 列粘贴。\n{_NORMALIZATION}')
        self.edit_button.setEnabled(values is not None)
        self.plot.display(values, width, sag, self.column)

    def _edit(self):
        dialog = _Editor(self)
        if dialog.exec() == W.QDialog.Accepted:
            self.set_data(dialog.rows, self.slit_width, self.sag, dialog.map_on, self.column)
            self.changed.emit()
        dialog.deleteLater()
