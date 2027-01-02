"""On-demand, read-only walkthroughs of the real simulation controls."""
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt

import litho.ui.tour_imaging as tour_imaging
import litho.ui.tour_optimization as tour_optimization
import litho.ui.tour_scan as tour_scan


_CARD_STYLE = '''
QFrame#guideCard {background:#102e43;border:1px solid #43958f;border-radius:13px}
#guideCard QLabel {background:transparent;color:#e0edf5;font-size:14px}
#guideCard QLabel#section {color:#78e5d2;font-weight:600;font-size:13px}
#guideCard QLabel#heading {color:#ffffff;font-weight:600;font-size:19px}
#guideCard QPushButton {background:#1b3c53;border:1px solid #436178;color:#edf6fa;
                        padding:6px 14px;border-radius:5px;font-weight:500}
#guideCard QPushButton:hover {background:#26536c;border-color:#6fabb9}
#guideCard QPushButton:disabled {color:#7994a5;background:#173449;border-color:#29485e}
#guideCard QPushButton#advance {background:#62e1cb;border-color:#62e1cb;color:#073d40;font-weight:600}
#guideCard QPushButton#advance:hover {background:#9af1de}
#guideCard QPushButton#leave {color:#c5d9e4;background:transparent;border-color:transparent;padding:3px 5px}
#guideCard QPushButton#leave:hover {background:#294c63;color:white}
#guideCard QPushButton:focus, #guideCard QPushButton#leave:focus {border-color:#e8fbff}
#guideCard QCheckBox {color:#d2e4ed;spacing:7px;padding:4px 0}
#guideCard QCheckBox:focus {color:#8bf5df}
'''


def _parents(widget, stop):
    while widget is not None and widget is not stop:
        yield widget
        widget = widget.parentWidget()


def _tab(tabs, index):
    # A real switch synchronises the scan plan and may invalidate an exposure
    # map. Only change Qt's displayed page while previewing it.
    if tabs.currentIndex() != index:
        with C.QSignalBlocker(tabs):
            tabs.setCurrentIndex(index)


def _rect(widget, host):
    return C.QRect(widget.mapTo(host, C.QPoint()), widget.size())


class Guide(W.QWidget):
    """One short-lived overlay. Never copy a layout, wafer surface or image."""

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.steps = (tour_imaging, tour_optimization, tour_scan)[host.mode].steps(host)
        self.steps.append((
            '先保存工作，再检查更新',
            '示教只介绍入口，不会联网。退出后手动点「检查更新」才会查询 GitHub 正式版。'
            '下载后会核对大小和 SHA-256。先保存配置并确认来源，再决定是否启动安装向导。便携版需另选安装目录。',
            host.update_btn,
        ))
        self.topic = host.nav.tabText(host.mode)
        self.index = -1
        self.spot = C.QRect()
        self._ended = False
        self._scrolls = {}
        self._tabs = {}
        self._comparison_extras = []
        self._folds = {}
        self._anchors = set()
        self._focus = host.focusWidget()
        self._player = host.plan.mirror_player if host.mode == 2 else None
        self._resume = self._player is not None and self._player.timer.isActive()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(self.topic + '示教')
        self.setAttribute(Qt.WA_NoMousePropagation)
        self.auto_timer = C.QTimer(self, singleShot=True)
        self.auto_timer.timeout.connect(self.advance)
        self.layout_timer = C.QTimer(self, singleShot=True)
        self.layout_timer.timeout.connect(self.reposition)
        self._make_card()

    def _make_card(self):
        self.card = W.QFrame(self)
        self.card.setObjectName('guideCard')
        self.card.setStyleSheet(_CARD_STYLE)
        shadow = W.QGraphicsDropShadowEffect(self.card)
        shadow.setBlurRadius(26)
        shadow.setOffset(0, 7)
        shadow.setColor(G.QColor(0, 13, 25, 90))
        self.card.setGraphicsEffect(shadow)
        layout = W.QVBoxLayout(self.card)
        layout.setContentsMargins(22, 15, 22, 19)
        layout.setSpacing(10)

        def button(text, callback, name=''):
            b = W.QPushButton(text, self.card)
            b.setObjectName(name)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(callback)
            return b

        header = W.QHBoxLayout()
        self.section = W.QLabel()
        self.section.setObjectName('section')
        header.addWidget(self.section, 1)
        self.leave = button('退出  Esc', self.finish, 'leave')
        header.addWidget(self.leave)
        layout.addLayout(header)
        self.heading = W.QLabel()
        self.heading.setObjectName('heading')
        self.body = W.QLabel()
        for label in (self.heading, self.body):
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            layout.addWidget(label)
        layout.addSpacing(1)
        track = W.QHBoxLayout()
        track.setSpacing(4)
        self.bars = []
        for _ in self.steps:
            segment = W.QFrame()
            segment.setFixedHeight(4)
            track.addWidget(segment, 1)
            self.bars.append(segment)
        layout.addLayout(track)
        layout.addSpacing(2)
        footer = W.QHBoxLayout()
        footer.setSpacing(9)
        self.auto = W.QCheckBox('自动播放')
        self.auto.setCursor(Qt.PointingHandCursor)
        self.auto.toggled.connect(self.schedule)
        self.prev = button('上一步', lambda: self.go(self.index-1))
        self.next = button('下一步', self.advance, 'advance')
        self.prev.setToolTip('上一步（←）')
        self.next.setToolTip('下一步或完成（→）')
        footer.addWidget(self.auto)
        footer.addStretch()
        footer.addWidget(self.prev)
        footer.addWidget(self.next)
        layout.addLayout(footer)

    def begin(self):
        if self._resume:
            self._player.pause()
        self.setGeometry(self.host.rect())
        self.show()
        self.raise_()
        self.next.setFocus()
        W.QApplication.instance().installEventFilter(self)
        self.go(0)

    def schedule(self):
        self.auto_timer.stop()
        if self.auto.isChecked() and self.index+1 < len(self.steps) and not self._ended:
            # Let long explanations stay on screen longer. Never dismiss the last one.
            self.auto_timer.start(max(8500, 180 * len(self.steps[self.index][1])))

    def advance(self):
        if self.index+1 == len(self.steps):
            self.finish()
        else:
            self.go(self.index+1)

    def go(self, index):
        if self._ended or not 0 <= index < len(self.steps):
            return
        self.index = index
        title, text, target = self.steps[index]
        last = index+1 == len(self.steps)
        self.section.setText(f'{self.topic}   ·   只读示教    {index+1} / {len(self.steps)}')
        self.heading.setText(title)
        self.body.setText(text)
        self.card.setAccessibleName(title)
        self.card.setAccessibleDescription(text)
        if (not index and self.host.focusWidget() is self.prev) or (last and self.host.focusWidget() is self.auto):
            self.next.setFocus()
        self.prev.setEnabled(index > 0)
        self.next.setText('完成' if last else '下一步')
        if last:
            self.auto.setChecked(False)
        self.auto.setEnabled(not last)
        for i, bar in enumerate(self.bars):
            color = '#62e1cb' if i == index else '#2a948e' if i < index else '#34556b'
            bar.setStyleSheet(f'background:{color};border:0;border-radius:2px')
        self._reveal(target)
        self.reposition()
        # Qt updates scroll ranges after the newly revealed layouts have settled.
        self.layout_timer.start(0)
        self.schedule()

    def _reveal(self, target):
        ancestors = list(_parents(target, self.host))
        self._anchors = set(ancestors)
        self.areas = [a for a in ancestors if isinstance(a, W.QScrollArea) and a is not target]
        for area in self.areas:
            for sb in (area.horizontalScrollBar(), area.verticalScrollBar()):
                self._scrolls.setdefault(sb, sb.value())
        for tabs in reversed(ancestors):
            if not isinstance(tabs, W.QTabWidget):
                continue
            for i in range(tabs.count()):
                if tabs.widget(i) in ancestors and tabs.isTabVisible(i) and tabs.isTabEnabled(i):
                    self._tabs.setdefault(tabs, tabs.currentIndex())
                    if tabs is self.host.tabs and i == 2 and tabs.currentIndex() != i:
                        # comparison_mode normally makes room for the gallery.
                        # Hide only the rows we can restore without emitting a tab change.
                        for row in (self.host.stats_box, self.host.browse, self.host.summary):
                            if not row.isHidden():
                                self._comparison_extras.append(row)
                                row.hide()
                    _tab(tabs, i)
                    break
        for button, panel in self.host.settings.sections:
            if panel in ancestors and not button.isChecked():
                self._folds[button] = False
                button.setChecked(True)
        self.target = target
        form = target.parentWidget().layout()
        self.field_label = form.labelForField(target) if isinstance(form, W.QFormLayout) else None

    def reposition(self):
        if self._ended or self.index < 0:
            return
        if not self.target.isVisible():
            # A report can disappear between steps. Highlight the action
            # that produces results without forcing any control to appear.
            w = self.host
            fallback = w.scanTabs.tabBar() if w.mode == 2 else (w.once, w.opt)[w.mode]
            self._reveal(fallback if fallback.isVisible() else w.tour_btn)
        for area in self.areas:
            layout = area.widget().layout()
            if layout:
                layout.activate()
            area.ensureWidgetVisible(self.target, 8, 44)
            # Leave some context around a field near the top or bottom edge.
            y = self.target.mapTo(area.viewport(), self.target.rect().center()).y()
            height = area.viewport().height()
            if y < 72 or y > height-72:
                scroll = area.verticalScrollBar()
                scroll.setValue(scroll.value()+y-height//2)
        rect = _rect(self.target, self.host)
        if self.field_label is not None and self.field_label.isVisible():
            rect = rect.united(_rect(self.field_label, self.host))
        for area in self.areas:
            rect = rect.intersected(_rect(area.viewport(), self.host))
        if not rect.isEmpty():
            rect = rect.adjusted(-5, -5, 5, 5).intersected(self.rect().adjusted(3, 3, -3, -3))
        self.spot = rect
        self._place_card()
        self.update()

    def _place_card(self):
        r = self.spot
        margin, gap = 18, 21
        width = min(484, self.width()-2*margin)
        # A wide central control can leave no space above or below. A narrower
        # card often fits alongside it, even with the log dock open.
        side = max(r.left(), self.width()-r.right()-1) - margin - gap
        vertical = max(r.top(), self.height()-r.bottom()-1) - margin - gap
        layout = self.card.layout()
        if layout.minimumSize().width() <= side < width and vertical < layout.totalHeightForWidth(width):
            width = side
        self.card.setFixedWidth(width)
        height = max(layout.totalHeightForWidth(width), self.card.minimumSizeHint().height())
        cx, cy = r.center().x(), r.center().y()
        def clamp(x, y):
            return C.QRect(max(margin, min(x, self.width()-margin-width)),
                           max(margin, min(y, self.height()-margin-height)), width, height)
        # Prefer the side facing the middle of the window. Clamp along edges
        # and choose a free side before ever covering a highlighted control.
        x, y = cx-width//2, cy-height//2
        positions = [clamp(r.right()+gap, y), clamp(r.left()-width-gap, y),
                     clamp(x, r.bottom()+gap), clamp(x, r.top()-height-gap)]
        def score(p):
            overlap = p.intersected(r.adjusted(-gap+2, -gap+2, gap-2, gap-2))
            return (max(0, overlap.width()) * max(0, overlap.height()),
                    (p.center()-self.rect().center()).manhattanLength())
        self.card.setGeometry(min(positions, key=score))

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        shade = G.QPainterPath()
        shade.addRect(C.QRectF(self.rect()))
        if not self.spot.isEmpty():
            shade.addRoundedRect(C.QRectF(self.spot), 7, 7)
        p.fillPath(shade, G.QColor(6, 22, 36, 171))
        if not self.spot.isEmpty():
            p.setPen(G.QPen(G.QColor('#36e0c5'), 2.5))
            p.drawRoundedRect(C.QRectF(self.spot), 7, 7)
        p.end()

    def eventFilter(self, obj, event):
        kind = event.type()
        # Even a signal-blocked tab change sends Show. The embedded plan's
        # showEvent normally revalidates (and can discard) a saved plan.
        if kind == C.QEvent.Show and obj is self.host.plan:
            return True
        if self._ended:
            return False
        if obj is self.host:
            if kind == C.QEvent.Resize:
                self.setGeometry(self.host.rect())
                self.layout_timer.start(0)
            elif kind == C.QEvent.WindowDeactivate:
                self.auto.setChecked(False)
        if kind in (C.QEvent.Move, C.QEvent.Resize, C.QEvent.Hide) and obj in self._anchors:
            self.layout_timer.start(0)
        if kind == C.QEvent.KeyPress and isinstance(obj, W.QWidget) and obj.window() is self.host:
            key = event.key()
            if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
                return False
            if key == Qt.Key_Escape:
                self.finish()
            elif key == Qt.Key_Left:
                if not event.isAutoRepeat():
                    self.go(self.index-1)
            elif key == Qt.Key_Right:
                if not event.isAutoRepeat():
                    self.advance()
            elif key in (Qt.Key_Return, Qt.Key_Enter):
                if not event.isAutoRepeat():
                    (obj if isinstance(obj, W.QAbstractButton) and self.isAncestorOf(obj) else self.next).click()
            elif key in (Qt.Key_Tab, Qt.Key_Backtab):
                controls = [w for w in (self.auto, self.prev, self.next, self.leave) if w.isEnabled()]
                i = controls.index(obj) if obj in controls else -1
                reverse = key == Qt.Key_Backtab or event.modifiers() & Qt.ShiftModifier
                controls[(i+(-1 if reverse else 1)) % len(controls)].setFocus(Qt.TabFocusReason)
            else:
                return False
            return True
        return False

    def closeEvent(self, event):
        self.finish()
        event.accept()

    def finish(self):
        if self._ended:
            return
        self._ended = True
        self.auto_timer.stop()
        self.layout_timer.stop()
        try:
            for row in self._comparison_extras:
                row.show()
            if self._comparison_extras:
                self.host.tabs.parentWidget().layout().activate()
            for tabs, i in reversed(self._tabs.items()):
                _tab(tabs, i)
            for button, state in self._folds.items():
                button.setChecked(state)
            if self._folds:
                self.host.settings.widget().layout().activate()
            for sb, value in self._scrolls.items():
                sb.setValue(value)
        finally:
            W.QApplication.instance().removeEventFilter(self)
            if self._resume and not self._player.timer.isActive():
                self._player.toggle()
            self.host.tour = None
            self.hide()
            focus = self._focus
            if focus is None or not focus.isVisible() or not focus.isEnabled():
                focus = self.host.tour_btn
            focus.setFocus()
            self.deleteLater()
