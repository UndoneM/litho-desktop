"""整版 CAD 窗口控制，保留原有画布和编辑面板。"""
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt


class FullScreen(C.QObject):
    def __init__(self, editor, bar):
        super().__init__(editor)
        self.editor = editor
        self._was_maximized = False
        editor.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        editor.setWindowFlag(Qt.WindowMinMaxButtonsHint, True)

        # 长 DBU 信息可让出空间，避免工具栏撑宽窄屏窗口。
        meta = getattr(editor, "meta", None)
        if isinstance(meta, W.QLabel):
            meta.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.button = W.QPushButton(editor)
        self.button.setAutoDefault(False)
        self.button.clicked.connect(self.toggle)
        bar.addWidget(self.button)

        self.f11 = G.QShortcut(G.QKeySequence(Qt.Key_F11), editor)
        self.f11.setAutoRepeat(False)
        self.f11.activated.connect(self.toggle)
        self.escape = G.QShortcut(G.QKeySequence(Qt.Key_Escape), editor)
        self.escape.setAutoRepeat(False)
        self.escape.activated.connect(self.exit)
        editor.installEventFilter(self)
        self._sync()

    def _sync(self):
        full = self.editor.isFullScreen()
        self.escape.setEnabled(full)
        self.button.setText("退出全屏" if full else "全屏")
        self.button.setToolTip("退出全屏 (F11 / Esc)" if full else "全屏 (F11)")

    def eventFilter(self, obj, event):
        if event.type() == C.QEvent.WindowStateChange:
            if self.editor.isFullScreen() and not event.oldState() & Qt.WindowFullScreen:
                self._was_maximized = bool(event.oldState() & Qt.WindowMaximized)
            self._sync()
        elif (event.type() == C.QEvent.KeyPress and event.key() == Qt.Key_Escape
              and event.isAutoRepeat()):
            # 按住 Esc 退出后，后续重复事件不能触发 QDialog.reject()。
            return True
        return False

    def toggle(self):
        if self.editor.isFullScreen():
            self.exit()
        else:
            self.editor.showFullScreen()

    def exit(self):
        # Qt 为同一顶层窗口保留 normalGeometry，包括从最大化进入全屏时。
        if self._was_maximized:
            self.editor.showMaximized()
        else:
            self.editor.showNormal()
