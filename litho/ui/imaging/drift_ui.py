"""穿焦诊断。按原始空中像的物理坐标读数，不移动图形或改变显影。"""
import numpy as np
from PySide6 import QtWidgets as W, QtGui as G, QtCore as C

from litho.imaging import focus_drift as drift


class Plot(W.QWidget):
    def __init__(self, focus, traces):
        super().__init__()
        self.focus = np.asarray(focus)
        self.traces = traces
        self.setMinimumHeight(155)
        self.setAccessibleName("横轴离焦，纵轴为相对参考焦面的空中像 Y 重心变化，单位 nm")

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.fillRect(self.rect(), G.QColor("#f4f8fa"))
        box = C.QRectF(self.rect()).adjusted(70, 18, -36, -34)
        lo, hi = self.focus[0], self.focus[-1]
        lim = max(.01, max((abs(y) for _, ys in self.traces for y in ys if np.isfinite(y)), default=0.))
        def point(f, y):
            return C.QPointF(box.left() + box.width()*(f-lo)/max(1e-12,hi-lo),
                             box.center().y() - y/lim*box.height()/2)
        for sign in (-1, 0, 1):
            y = sign*lim
            p.setPen(G.QColor("#b2c6d2" if sign == 0 else "#dbe6ec"))
            p.drawLine(point(lo,y), point(hi,y))
            p.setPen(G.QColor("#395366"))
            p.drawText(C.QRectF(0,point(lo,y).y()-12,62,24),
                       C.Qt.AlignRight | C.Qt.AlignVCenter, f"{y:+.3g}")
        for x, text in [(box.left(),f"{lo:+g}"),(box.center().x(),"离焦 / nm"),(box.right(),f"{hi:+g}")]:
            p.drawText(C.QRectF(x-40,box.bottom()+4,80,24),C.Qt.AlignCenter,text)
        for color, ys in self.traces:
            p.setPen(G.QPen(G.QColor(color), 2.2))
            prev = None
            for f, y in zip(self.focus, ys):
                if not np.isfinite(y):
                    prev = None
                    continue
                pt = point(f,y)
                if prev is not None:
                    p.drawLine(prev,pt)
                if len(ys) < 40:
                    p.drawEllipse(pt,2,2)
                prev = pt
        p.end()


def show(parent, record, current):
    c, r = record["c"], record["result"]
    z = r["focus"]
    ref = drift.reference(z, c["focus"])
    xy = r["centroid_nm"]
    raw = xy - xy[ref]
    control = r.get("centroid_no_tmm_nm")
    dialog = W.QDialog(parent)
    dialog.setWindowTitle("穿焦漂移 · 空中像重心与显影线位")
    layout = W.QVBoxLayout(dialog)
    layout.setContentsMargins(18,14,18,14)

    def note(text, color="#395366", bold=False):
        w = W.QLabel(text)
        w.setWordWrap(True)
        w.setStyleSheet(f"color:{color};font-weight:{'600' if bold else '400'}")
        layout.addWidget(w)

    note(f"ΔY / nm　·　相对离焦 {z[ref]:+g} nm 的重心位置", "#153452", True)
    note("● 本次计算　"+drift.describe(z, xy), "#007e77", True)
    traces = [("#007e77",raw[:,1])]
    if control is not None:
        note("● 关闭投影镀膜　"+drift.describe(z, control), "#bc590d", True)
        delta = control - control[ref]
        traces.append(("#d67524",delta[:,1]))
    layout.addWidget(Plot(z, traces), 2)
    headings = ["离焦 / nm","重心 X","重心 Y","ΔX","ΔY"]
    if control is not None:
        headings += ["对照 ΔX","对照 ΔY"]
    lines=[k for k in ("h_center_nm","h_no_tmm_nm") if k in r]
    headings += ["H 线 Y","对照 H 线 Y"][:len(lines)]
    table = W.QTableWidget(len(z), len(headings))
    table.setHorizontalHeaderLabels(headings)
    table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.horizontalHeader().setMinimumSectionSize(82)
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    table.verticalHeader().hide()
    table.verticalHeader().setMinimumSectionSize(20)
    table.verticalHeader().setDefaultSectionSize(21)
    table.setVerticalScrollMode(W.QAbstractItemView.ScrollPerItem)
    table.setAlternatingRowColors(True)
    for i, f in enumerate(z):
        values = [f, *xy[i], *raw[i]]
        if control is not None:
            values.extend(delta[i])
        values.extend(r[k][i] for k in lines)
        for j, val in enumerate(values):
            if j and abs(val)<.00005:
                val=0.
            text = f"{val:+g}" if not j else f"{val:+.4f}" if np.isfinite(val) else "—"
            item = W.QTableWidgetItem(text)
            item.setTextAlignment(C.Qt.AlignCenter)
            table.setItem(i,j,item)
    table.selectRow(current)
    layout.addWidget(table, 3)
    if lines:
        first,last=r["h_center_nm"][[0,-1]]
        detail=f"从首个到末个焦面，线中心移动 {last-first:+.3f} nm。" if np.isfinite(last-first) else ""
        note(f"H 线 Y 为最下方 H 线中截面的显影中心，固定配置剂量 {c['dose']:g} mJ/cm²，不加随机抽样。"
             +detail+"破折号表示边缘无法可靠识别。","#153452",True)
    note("各列单位均为 nm。把全图像素看成小砝码，光强就是重量。重心随图案变形、边界裁切和背景变化，不能代替单根线的边缘位置或套刻误差。")
    available = c.get("tmm_on") and not drift.measured_pupil(c)
    if available:
        note("上下瞳区通过的能量不等时，离焦会使亮度重心横移。对照只关六镜投影镀膜，固定已计算的版图、照明、掩模模型和焦面。参考膜系未经机台标定。")
    elif drift.measured_pupil(c):
        note("本次采用实测 Jones 瞳，优先于六镜镀膜。请检查实测瞳的幅相分布、照明和像差。")
    else:
        note("本次未使用六镜投影镀膜。若重心变化明显，可检查照明偏心、掩模斜入射方向、波像差与截取边界。")
    if any(v.get("failed") for v in r.get("rcwa_reports",{}).values()):
        note("RCWA 尚未确认收敛。请提高截断阶数做复核。", "#985100")
    buttons = W.QDialogButtonBox(W.QDialogButtonBox.Close)
    buttons.button(W.QDialogButtonBox.Close).setText("关闭")
    buttons.rejected.connect(dialog.reject)
    if available and control is None:
        b = buttons.addButton("计算关闭六镜镀膜的对照", W.QDialogButtonBox.ActionRole)
        b.setObjectName("primary")
        b.clicked.connect(dialog.accept)
    layout.addWidget(buttons)
    area = parent.screen().availableGeometry()
    dialog.resize(min(900 if lines else 760,area.width()-32), min(735 if lines else 675,area.height()-60))
    try:
        accepted = dialog.exec() == W.QDialog.Accepted
        return accepted and available and control is None
    finally:
        dialog.deleteLater()
