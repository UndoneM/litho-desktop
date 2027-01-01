"""照明编辑与 SMO 对比共用的单位瞳和线性剂量色标。"""
import math

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPen

import litho.optimization.illumination_solve as illumination_solve


SIDE, RADIUS = 768, 318
_FACETS = illumination_solve.basis("annulus")
_FACET_KEYS = frozenset(map(tuple, _FACETS.round(12)))
_GRID = illumination_solve.basis("grid")
_GRID_KEYS = frozenset(map(tuple, _GRID.round(12)))
_STOPS = ((49, 76, 112), (40, 202, 206), (255, 230, 120))


def directions(points):
    """同一方向合并剂量，仅用于显示，不改动编辑器的原始强度。"""
    if not len(points):
        return np.empty((0, 3))
    xy, indices = np.unique(points[:, :2], axis=0, return_inverse=True)
    w = points[:, 2] / points[:, 2].max()
    totals = np.bincount(indices.ravel(), weights=w)
    return np.column_stack((xy, totals / totals.sum()))


def facet_subset(xy):
    return 0 < len(xy) <= len(_FACETS) and _FACET_KEYS.issuperset(map(tuple, xy.round(12)))


def editor_basis(points):
    xy = points[:, :2]
    if facet_subset(xy):
        return _FACETS
    # 单独的轴上点也属于方格，不能据此推断自由方格照明。
    if 0 < len(xy) <= len(_GRID):
        keys = set(map(tuple, xy.round(12)))
        if keys != {(0., 0.)} and keys <= _GRID_KEYS:
            return _GRID
    return None


def candidate_basis(value):
    if value is None:
        return None
    xy = np.asarray(value, dtype=float)
    if not xy.size:
        return None
    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all()
            or np.any(np.hypot(*xy.T) > 1 + 1e-12)):
        raise ValueError("照明候选须为单位瞳内的二维坐标")
    return np.unique(xy, axis=0)


def color(t):
    t = min(1., max(0., t)) * 2
    i = int(t > 1)
    return QColor(*(int(a + (b-a)*(t-i) + .5) for a, b in zip(_STOPS[i], _STOPS[i+1])))


def legend(peak):
    ramp = "".join(f'<font color="{color(i/8).name()}">■</font>' for i in range(9))
    return f"0% {ramp} {peak:.3%}"


def pupil(points, peak, basis=None, count=None):
    image = QImage(SIDE, SIDE, QImage.Format_RGB32)
    image.fill(QColor("#0a2032"))
    with QPainter(image) as p:
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(SIDE/2, SIDE/2)
        origin = QPointF()
        line = QColor("#416075")
        p.setPen(QPen(line, 3))
        p.drawEllipse(origin, RADIUS, RADIUS)
        if basis is not None and facet_subset(basis):
            p.setBrush(QColor("#010b12"))
            p.drawEllipse(origin, .2*RADIUS, .2*RADIUS)
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(origin, .9*RADIUS, .9*RADIUS)
        p.setPen(QPen(line, 3, Qt.DashLine))
        p.drawEllipse(origin, RADIUS/2, RADIUS/2)
        p.drawLine(-RADIUS, 0, RADIUS, 0)
        p.drawLine(0, -RADIUS, 0, RADIUS)
        font = p.font()
        font.setPixelSize(30)
        p.setFont(font)
        p.setPen(QColor("#accbdb"))
        p.drawText(QRectF(-40, -382, 80, 48), Qt.AlignCenter, "+Y")
        p.drawText(QRectF(334, -24, 50, 48), Qt.AlignCenter, "+X")

        # 高密度导入时整组缩小，前后两图始终采用同一点径。
        n = max(count or len(points), 0 if basis is None else len(basis), 1)
        r = min(13., max(.8, 210 / math.sqrt(n)))
        if basis is not None:
            p.setBrush(color(0))
            p.setPen(QPen(QColor("#638398"), min(2., r/5)))
            for x, y in basis:
                p.drawEllipse(QPointF(RADIUS*x, -RADIUS*y), r, r)
        p.setPen(QPen(QColor(234, 255, 255, 155), min(2., r/5)) if r >= 3 else Qt.NoPen)
        # 重叠时让较强的点在上层。
        previous = None
        for x, y, w in points[points[:, 2].argsort()]:
            if w != previous:
                p.setBrush(color(w / peak))
                previous = w
            p.drawEllipse(QPointF(RADIUS*x, -RADIUS*y), r, r)
    return image
