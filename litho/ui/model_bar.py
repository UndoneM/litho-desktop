"""Persistent physics controls shared by all three workspaces."""
from PySide6 import QtWidgets as W, QtCore as C
from PySide6.QtCore import Qt

from litho.core import precision


class ModelBar(W.QFrame):
    requested = C.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("models")
        self.setStyleSheet("""
            QFrame#models{background:#f9fcfd;border-bottom:1px solid #cedde6}
            #models QPushButton{padding:4px 11px;font-weight:500}
            #models QPushButton:checked{background:#116961;color:white;border:1px solid #116961}
            #models QPushButton:checked:hover{background:#095e58}
            #models QPushButton#details{color:#00665e;background:#e1f4ef;border-color:#86c5b9}
            #models QLabel#modelState{color:#426176;font-size:12px}
            #models QLabel#modelWarning{color:#904916;font-weight:600;font-size:12px}
        """)
        row=W.QHBoxLayout(self)
        row.setContentsMargins(15,5,14,5)
        row.setSpacing(6)
        caption=W.QLabel('计算精度')
        caption.setObjectName('caption')
        row.addWidget(caption)
        self.buttons={}
        self.group=W.QButtonGroup(self)
        tips={
            "fast":"标量衍射和几何阴影，适合快速检查版图与粗扫。",
            "engineering":"矢量成像、Jones 偏振与多层膜，适合较大窗口。",
            "high":"增加周期掩模 RCWA、六镜追迹、动态灵敏度和成像质量 ETC。请先检查窗口和截断阶数。"}

        def control(title, key):
            b=W.QPushButton(title)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _:self.requested.emit(key))
            row.addWidget(b)
            return b

        for mode,text in precision.LABELS.items():
            b=control(text,mode)
            b.setCheckable(True)
            b.setToolTip(tips[mode])
            self.group.addButton(b)
            self.buttons[mode]=b
        row.addSpacing(6)
        self.note=W.QLabel()
        self.note.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.note.installEventFilter(self)
        row.addWidget(self.note,1)
        self.backend=W.QComboBox()
        self.backend.setFocusPolicy(Qt.StrongFocus)
        self.backend.installEventFilter(self)
        for key,text in [('cpu','CPU'),('auto','自动'),('gpu','GPU')]:
            self.backend.addItem(text,key)
        self.backend.setToolTip('FFT 计算后端。自动优先使用本机 cuFFT，GPU 模式不可用时明确报错。')
        self.backend.setAccessibleName('FFT 计算后端')
        self.backend.activated.connect(lambda _:self.requested.emit('backend'))
        row.addWidget(W.QLabel("FFT"))
        row.addWidget(self.backend)
        details=control('模型设置…','details')
        details.setObjectName('details')
        details.setToolTip('选择物理效应、导入膜层或偏振、编辑五镜位姿和成像质量权重')
        self.case=control('小窗口算例','case')
        self.case.setToolTip('切换到独立的高精度曝光算例，可一键恢复切换前的配置。')

    def eventFilter(self, obj, event):
        if event.type()==C.QEvent.Resize and obj is self.note:
            self._fit()
        if event.type()==C.QEvent.Wheel and obj is getattr(self,'backend',None):
            return True
        return super().eventFilter(obj,event)

    def _fit(self):
        w=self.note
        w.setText(w.fontMetrics().elidedText(w.toolTip(),Qt.ElideRight,max(0,w.width()-3)))

    def sync(self,c,in_case):
        self.buttons[c.get('precision_mode','engineering')].setChecked(True)
        self.backend.setCurrentIndex(self.backend.findData(c.get('compute_backend','cpu')))
        self.case.setText('恢复原配置' if in_case else '小窗口算例')
        message=precision.describe(c)
        warn=False
        if c.get('em_on'):
            try:
                h=precision.required_order(c)
                if h>c['rcwa_order']:
                    warn=True
                    message=f"当前光源至少需要 ±{h} 级。请调整窗口或载入小窗口算例。"
            except (TypeError,ValueError,ArithmeticError):
                message="请检查照明方向、权重及波长。"
                warn=True
        name='modelWarning' if warn else 'modelState'
        w=self.note
        if w.objectName()!=name:
            w.setObjectName(name)
            w.style().unpolish(w)
            w.style().polish(w)
        w.setToolTip(message)
        self._fit()
