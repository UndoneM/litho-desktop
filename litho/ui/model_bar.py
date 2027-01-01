"""Persistent physics controls shared by all three workspaces."""
from PySide6 import QtWidgets as W, QtCore as C
from PySide6.QtCore import Qt

from litho.core import precision


EIG_SCOPE = ("CPU 模式只用 CPU。GPU 一般特征分解需「自动」或「GPU」后端及较新版 cuSOLVER Xgeev。"
             "强制 GPU 分解时缺少该接口会报错。")
BACKEND_SCOPE = "GPU 可加速 FFT、RCWA 矩阵乘法与线性方程求解。" + EIG_SCOPE
# 从 h = 8 起，单次稠密分解的立方规模超过 h = 3 的 200 倍。
HIGH_ORDER = 8


def rcwa_status(c, required):
    """编辑器和主窗口使用相同的覆盖与风险提示。"""
    method = c.get("rcwa_method", "full")
    h = c.get("rcwa_order", 3)
    adaptive = c.get("rcwa_adaptive", False)
    label = f"{precision.RCWA_METHODS[method]} RCWA · {'自适应上限' if adaptive else '截断'} h = {h}"
    if required > h:
        action = "缩小窗口或改用分区" if method == "full" else "减小局部边长"
        if required > precision.MAX_ORDER:
            action = f"已超上限 {precision.MAX_ORDER}，请{action}"
        else:
            action = f"请{action}，或评估成本后增阶"
        return f"{label}，通光至少需 h = {required}，禁止计算。{action}。", True

    message = f"{label} · 已覆盖（通光至少需 h = {required}）"
    warnings = []
    if h >= HIGH_ORDER:
        warnings.append("高阶求解耗时且占内存")
    if adaptive and h < max(1, required) + 2:
        warnings.append("增阶余量不足，无法验证全部源的收敛性")
    if warnings:
        message += " · " + "，".join(warnings)
    return message, bool(warnings)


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
            "high":"增加 RCWA、六镜追迹、动态灵敏度和成像质量 ETC。请先在模型设置中检查通光覆盖和稠密计算成本。"}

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
        self.backend.setToolTip(BACKEND_SCOPE + '\n自动模式下小矩阵优先用 CPU，GPU 失败时回退。强制 GPU 后端不可用时报错。')
        self.backend.setAccessibleName('FFT 和 RCWA 计算后端')
        self.backend.activated.connect(lambda _:self.requested.emit('backend'))
        row.addWidget(W.QLabel("计算后端"))
        row.addWidget(self.backend)
        details=control('模型设置…','details')
        details.setObjectName('details')
        details.setToolTip('设置 RCWA 方法、CPU 多光源线程数与一般特征分解，检查阶数和成本。\n编辑膜层、偏振、五镜位姿和成像质量权重。')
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
                required = precision.required_order(c)
                status, warn = rcwa_status(c, required)
                message = status if warn else f"{message}  ·  通光至少需 h = {required}"
            except (TypeError, ValueError, ArithmeticError) as exc:
                message = f"RCWA 无法评估通光阶数。{exc}"
                warn = True
        name='modelWarning' if warn else 'modelState'
        w=self.note
        if w.objectName()!=name:
            w.setObjectName(name)
            w.style().unpolish(w)
            w.style().polish(w)
        w.setToolTip(message)
        self._fit()
