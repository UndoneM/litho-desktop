"""Compact, inline editor for the exposure and optimization slit profile."""
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt
from litho.imaging.slit_profile import format_weights, parse_weights, preset_weights, resample_weights


class WeightPlot(W.QWidget):
    """A bar for each equal-width strip. Hover for that strip's dose fraction."""
    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedHeight(48)
        self.setMouseTracking(True)
        self.setAccessibleName('各积分点在总曝光剂量中的占比')
        self.fractions = []
        self.slit_width = 2.5

    def display(self, values):
        peak = max(values, default=0.)
        scaled = [v/peak for v in values] if peak else []
        total = sum(scaled)
        self.fractions = [v/total for v in scaled]
        self.update()

    def mouseMoveEvent(self, event):
        if self.fractions:
            i = min(len(self.fractions)-1, max(0, int(event.position().x()*len(self.fractions)/self.width())))
            n = len(self.fractions)
            h = (2*i+1-n)/n
            self.setToolTip(f'第 {i+1} 点 · Y = {h*self.slit_width/2:+.5g} mm（H = {h:+.5g}）\n占总剂量的 {self.fractions[i]:.3%}')
        super().mouseMoveEvent(event)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor('#f1f6f8'))
        if not self.fractions:
            return
        width = self.width()/len(self.fractions)
        labels = [f'{v:.1%}'.replace('.0%', '%') for v in self.fractions]
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        labelled = width >= max(p.fontMetrics().horizontalAdvance(label) for label in labels)+4
        height = self.height()-(19 if labelled else 5)
        peak = max(self.fractions)
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor('#12847e' if self.isEnabled() else '#9ab1b5'))
        gap = min(2., width*.12)
        if labelled:
            p.setPen(G.QColor('#34566d'))
            for i, label in enumerate(labels):
                p.drawText(C.QRectF(i*width, 0, width, 17), Qt.AlignCenter, label)
            p.setPen(Qt.NoPen)
        for i, fraction in enumerate(self.fractions):
            if fraction > 0.:
                h = max(1., height*(fraction/peak))
                p.drawRect(C.QRectF(i*width+gap, self.height()-h, width-2*gap, h))


class SlitEditor(W.QWidget):
    edited = C.Signal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 4)
        layout.setSpacing(4)
        self.title = W.QLabel()
        self.title.setObjectName('muted')
        layout.addWidget(self.title)
        self.text = W.QPlainTextEdit()
        self.text.setObjectName('slitWeights')
        self.text.setAccessibleName('从负 Y 到正 Y 的相对光强')
        self.text.setToolTip('按狭缝从 −Y 到 +Y 的顺序输入，支持空格、逗号、换行和从表格粘贴。\n数值须非负，至少一项为正。总剂量由「焦面与剂量」独立设置。')
        self.text.setTabChangesFocus(True)
        self.text.setTabStopDistance(32.)
        self.text.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.text.setStyleSheet('QPlainTextEdit{background:white;border:1px solid #b8ccd7;border-radius:4px;padding:3px} QPlainTextEdit:focus{border-color:#00887f} QPlainTextEdit:disabled{background:#edf2f5;color:#879da9}')
        layout.addWidget(self.text)
        self.plot = WeightPlot(self)
        layout.addWidget(self.plot)
        self.note = W.QLabel()
        self.note.setWordWrap(True)
        self.note.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        layout.addWidget(self.note)
        self.text.textChanged.connect(self._edit)
        self.profile = 'gauss'
        self.count = 5
        self.active = True
        self.values = []
        self.error = ''
        self._reference = []

    def weights(self):
        if self.profile == 'custom' and self.active:
            return list(self.values)
        return list(self._reference)

    def _set(self, values):
        with C.QSignalBlocker(self.text):
            self.text.setPlainText(format_weights(values))
        self._refresh()

    def _edit(self):
        self._refresh()
        if not self.error:
            self._reference = self.values
        self.edited.emit()

    def _refresh(self):
        try:
            self.values = parse_weights(self.text.toPlainText(), self.count)
            self.error = ''
        except ValueError as exc:
            self.error = str(exc)
            self.values = []
        self.plot.display(self.values)
        self.plot.setVisible(not self.error)
        self.note.setStyleSheet('font-size:12px;color:'+('#a63818' if self.error else '#476579'))
        self.note.setText(self.error or '按比例分配总剂量。悬停在柱上可查看占比。')

    def sync(self, profile, count, enabled, load=None):
        """Preserve a draft across presets. Only resample a valid sequence."""
        prev, old_count = self.profile, self.count
        self.profile, self.count, self.active = profile, count, enabled
        self.setVisible(profile == 'custom')
        self.setEnabled(enabled)
        self.title.setText(f'相对光强 · −Y → +Y   共 {count} 点')
        self.text.setFixedHeight(15 + self.text.fontMetrics().lineSpacing()*(2 if count <= 6 else 4))
        if load is not None:
            self._reference = list(load)
            self._set(self._reference)
        if profile != 'custom':
            return
        if not self.text.toPlainText().strip() and prev != 'custom' and load is None:
            self._reference = [float(f'{v:.7g}') for v in preset_weights(prev, count)]
            self._set(self._reference)
        elif old_count != count or prev != profile or load is not None:
            if self._reference and (load is not None or not self.error):
                try:
                    self._set(resample_weights(self._reference, count))
                except ValueError:
                    self._refresh()
            else:
                self._refresh()
                # A paste can precede the point-count edit. Once it matches,
                # keep that new measurement as the source for later resampling.
                if not self.error:
                    self._reference = self.values
            if old_count != count and not self.error and len(self._reference) != count:
                self.note.setText('已按新点数插值。悬停在柱上可查看剂量占比。')
