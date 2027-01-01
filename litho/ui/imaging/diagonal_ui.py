"""Create an editable, periodically tiled diagonal line array in wafer coordinates."""
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QColor, QPixmap, QPolygonF

import litho.core.config as config
import litho.imaging.order_axes as order_axes
import litho.imaging.sampling as sampling
from litho.imaging.diagonal_examples import geometry


class DiagonalDialog(W.QDialog):
    def __init__(self, parent, c):
        super().__init__(parent)
        self.setWindowTitle("生成 ±45° 周期线阵")
        self.c = c
        self.params = None
        layout = W.QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 18, 20, 18)
        title = W.QLabel("斜线版图  /  晶圆侧尺寸")
        title.setStyleSheet("font-size:17px;font-weight:600;color:#007970")
        layout.addWidget(title)
        body = W.QHBoxLayout()
        layout.addLayout(body)
        panel = W.QFormLayout()
        panel.setVerticalSpacing(10)
        body.addLayout(panel, 1)
        self.axis = W.QComboBox()
        self.axis.addItems(order_axes.LABELS[2:])
        axis = order_axes.default_axis(c)
        self.axis.setCurrentIndex(int(axis == 3))
        self.axis.setToolTip("线条方向从 +X 轴逆时针量起，+Y 向上。\n"
                             "正衍射级次沿线条法向排列，+45° 对应 ↖，−45° 对应 ↗。")
        panel.addRow("线条方向", self.axis)
        self.cd, self.gap = W.QDoubleSpinBox(), W.QDoubleSpinBox()
        self.cd.setToolTip("线宽（CD，Critical Dimension）沿垂直于线条的方向测量。")
        self.gap.setToolTip("净间距（Space）是相邻两条线之间的边到边距离。")
        for box, title, k, digits in ((self.cd, "线宽（CD）", "cd", 3),
                                      (self.gap, "净间距（Space）", "gap", 4)):
            box.setDecimals(digits)
            box.setRange(.1 if k == "cd" else .0001, config.MAX_SIZE_NM)
            box.setSuffix(" nm")
            box.setValue(c[k] or c["cd"])
            panel.addRow(title, box)
        self.periods = W.QSpinBox()
        self.periods.setRange(1, 128)
        self.periods.setValue(len(c["layout"])//2 if axis >= 2 else 4)
        self.periods.setToolTip("沿正方形的一条边跨越几个完整周期。图案铺满正方形，四边可无缝拼接。")
        panel.addRow("每边周期数", self.periods)
        self.grid = W.QComboBox()
        for n in config.GRID_SIZES:
            self.grid.addItem(f"{n} × {n}", n)
        self.grid.setCurrentIndex(self.grid.findData(c["n"]))
        self.grid.setToolTip("计算网格指定每边的采样点数。像素步长等于版图边长除以每边采样点数。")
        panel.addRow("计算网格", self.grid)
        self.preview = W.QLabel()
        self.preview.setFixedSize(200, 200)
        body.addSpacing(10)
        body.addWidget(self.preview)
        self.notes = W.QLabel()
        self.notes.setWordWrap(True)
        self.notes.setToolTip("节距（Pitch）是相邻线条的中心距。线宽、净间距和节距都沿垂直于线条的方向测量。")
        self.notes.setMinimumHeight(62)
        self.notes.setStyleSheet("background:#dcefef;color:#115859;border-radius:6px;padding:8px")
        layout.addWidget(self.notes)
        info = W.QLabel("节距（Pitch）= 线宽 + 净间距。线栅占空比（Duty Cycle）= 线宽 ÷ 节距。\n"
                        "版图边长 = √2 × 节距 × 每边周期数，保证四边无缝拼接。照明、物镜和工艺设置保持不变。")
        info.setWordWrap(True)
        layout.addWidget(info)
        self.confirm = W.QCheckBox("用新线阵替换已有自定义版图")
        self.replace_existing = bool(c.get("layout"))
        self.confirm.setVisible(self.replace_existing)
        self.confirm.toggled.connect(self.update_view)
        layout.addWidget(self.confirm)
        actions = W.QDialogButtonBox()
        self.apply_btn = actions.addButton("生成到自定义版图", W.QDialogButtonBox.AcceptRole)
        actions.addButton("取消", W.QDialogButtonBox.RejectRole)
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        self.axis.currentIndexChanged.connect(self.update_view)
        self.grid.currentIndexChanged.connect(self.update_view)
        for widget in (self.periods, self.cd, self.gap):
            widget.valueChanged.connect(self.update_view)
        self.resize(525, 465)
        self.update_view()

    def update_view(self):
        axis = self.axis.currentIndex()+2
        cd, gap, count = self.cd.value(), self.gap.value(), self.periods.value()
        n = self.grid.currentData()
        current = geometry(axis, cd, gap, count)
        size = current["size"]
        image = QPixmap(400, 400)
        image.fill(QColor("#102838"))
        with QPainter(image) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#6be1c9"))
            for shape in current["layout"]:
                p.drawPolygon(QPolygonF([QPointF(200+390*x/size, 200-390*y/size)
                                         for x, y in shape["points"]]))
        self.preview.setPixmap(image.scaled(200, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        hint = "正级次沿法向 " + ("↖ 左上" if axis == 2 else "↗ 右上")
        msg = (f"节距（Pitch） {cd+gap:.6g} nm   ·   {hint}\n"
               f"边长 {size:.8g} nm   ·   像素步长 {size/n:.4g} nm/格   ·   {2*count} 条线")
        error = ""
        if not 32 <= size <= config.MAX_SIZE_NM:
            error = f"请调整尺寸或周期数，版图边长须在 32 至 {config.MAX_SIZE_NM} nm 之间。"
        elif n < (sampling.required_grid(self.c, size) or n+1):
            error = "当前网格不能覆盖光学带宽，请加密网格或减少周期数。"
        elif min(cd, gap)*n < size:
            error = "线宽或净间距不足一格，请加密网格或减少周期数。"
        if error:
            msg += "\n"+error
        elif min(cd, gap)*n < 8*size:
            msg += "\n最细尺寸不足 8 格，建议用更密的网格复核。"
        self.notes.setText(msg)
        self.apply_btn.setEnabled(not error and (not self.replace_existing or self.confirm.isChecked()))
        self.params = dict(self.c, **current, n=n) if not error else None


def edit(parent, c):
    if c.get("mask_reference"):
        raise ValueError("请先退出固定目标复测，再生成斜线版图。")
    dialog = DiagonalDialog(parent, c)
    try:
        if dialog.exec() and dialog.apply_btn.isEnabled():
            return dialog.params
    finally:
        dialog.deleteLater()
