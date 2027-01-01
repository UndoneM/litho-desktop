"""Six-mirror viewer for ETC commands, with orthographic projection in a right-handed frame.

Nominal ray and approximate footprints from the NA 0.33 example in CN114217512B,
Tables 3–4 and Fig. 3. See tools/trace_mirror_reference.py. The substrates are
illustrative and do not feed the ETC calculation or the aerial image solver.
"""
from math import cos, sin, radians

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QSize, Signal
from PySide6.QtGui import (QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF,
                           QPainterPath)
from PySide6.QtWidgets import QWidget


# Right-handed viewer coordinates in mm: +Z up, mask above the wafer. The
# inversion of Y and Z together is a proper rotation. Use distinct ray hits
# and aperture centres because the mirrors are off-axis.
def _model(yz):
    y, z = np.array(yz, dtype=float).T
    return np.column_stack((np.zeros_like(y), -y-35., 738.6-z))


RAY = _model([(138., 0.), (67.7, 688.6), (-.1, 147.1), (-94.6, 903.7),
              (-212.5, 784.7), (-20., 1433.6), (33.9, 1141.7), (34.51, 1477.2)])
ORIGINS = RAY.copy()
ORIGINS[1:7] = _model([(64.5, 688.6), (1.5, 147.1), (-88.6, 901.8),
                        (-199., 777.1), (-18.1, 1433.5), (29.4, 1141.3)])
# Projected optical footprint spans, not mechanical blank dimensions.
_SPANS = np.array([[165, 125], [187, 191], [108, 53], [204, 73], [83, 70], [246, 227]], float)
MOVING = (1, 2, 3, 4, 6)
COLORS = ('#007e88', '#4063b3', '#994ca2', '#39833f', '#64798c', '#b64151')
_RADII = _SPANS[:, 0] / 2
_ANGLES = np.arange(64) * (2*np.pi/64)
_RING = np.array([np.cos(_ANGLES), np.sin(_ANGLES)]).T


def _unit(v):
    return v / np.linalg.norm(v)


def rotation(v):
    """Rigid right-hand rotation for a rotation vector in radians."""
    angle = np.linalg.norm(v)
    if angle == 0.:
        return np.eye(3)
    x, y, z = v / angle
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + sin(angle)*skew + 2*sin(angle/2)**2*(skew @ skew)


def _basis(i):
    # Outward normal bisects the two directions away from the nominal hit.
    p = RAY[i]
    normal = _unit(_unit(RAY[i-1]-p) + _unit(RAY[i+1]-p))
    u = np.array([1., 0., 0.])
    return np.column_stack((u, np.cross(normal, u), normal))


BASES = np.array([_basis(i) for i in range(1, 7)])


# The second local tangent projects onto the global Y axis; undo foreshortening
# once at the reference pose so rigid motion cannot resize any mirror.
_APERTURES = _SPANS / 2
_APERTURES[:, 1] /= np.abs(BASES[:, 1, 1])
_RIMS = _RING[None, :, :] * _APERTURES[:, None, :]


def display_gains(values, factor):
    """Use one scale per quantity over the entire field, never per mirror or frame."""
    if factor == 0:
        return 1., 1.
    q = np.asarray(values)[:, :30].reshape(-1, 6)
    def gain(group, span):
        peak = np.linalg.norm(group, axis=1).max(initial=0.)
        return max(1., min(1.e12, factor*span*1.e6/peak)) if peak > 1.e-12 else 1.
    return gain(q[:, :3], 43.), gain(q[:, 3:], .23)


def poses(sample, gains=(1., 1.)):
    """Map global translation (nm) and rotation vector (µrad) to model transforms."""
    centers, bases = ORIGINS[1:7].copy(), BASES.copy()
    tr, rot = gains
    for i, cmd in zip(MOVING, np.asarray(sample)[:30].reshape(5, 6)):
        centers[i-1] += cmd[:3]*(1.e-6*tr)
        bases[i-1] = rotation(cmd[3:]*(1.e-6*rot)) @ bases[i-1]
    return centers, bases


def _font(size, bold=False):
    f = QFont('Microsoft YaHei UI')
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def _poly(points):
    return QPolygonF([QPointF(x, y) for x, y in points])


def _line(p, a, b):
    p.drawLine(QPointF(*a), QPointF(*b))


def _grad(a, b, stops):
    gradient = QLinearGradient(QPointF(*a), QPointF(*b))
    for s, color in stops:
        gradient.setColorAt(s, QColor(color))
    return gradient


class MirrorScene(QWidget):
    """All pose and camera changes are display-only. No OpenGL dependency."""
    choose = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName('六镜物镜三维指令回放')
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip('左键拖动旋转，右键或中键平移，滚轮以指针为中心缩放。\n'
                        '单击镜体或编号看六轴指令，双击镜体看局部，双击空白复位。\n'
                        '几何参考 CN114217512B 表 3、4 和图 3。虚线为零位，金线为固定的参考光路。')
        self.sample = np.zeros(46)
        self.gains = (1., 1.)
        self.selected = 0
        self.rays = self.ghost = True
        self._pressed = None
        self._targets = []
        self.reset_view()

    def sizeHint(self):
        return QSize(430, 300)

    def minimumSizeHint(self):
        return QSize(232, 255)

    def reset_view(self, side=False):
        # Rows are screen right, screen up, and direction towards the observer.
        self.view = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        if not side:
            self.view = rotation(np.array([radians(17), radians(-24), 0.])) @ self.view
        self.zoom = 1.
        self.pan = np.zeros(2)
        self.pivot = np.zeros(3)
        self.update()

    def focus_mirror(self, i):
        if i not in range(1, 7):
            self.reset_view()
            return
        self.pivot = ORIGINS[i].copy()
        self.pan = np.zeros(2)
        self.zoom = float(np.clip(700 / (_RADII[i-1]+50), 1.6, 9.))
        self.update()

    def set_sample(self, sample, gains, selected):
        self.sample, self.gains, self.selected = sample, gains, selected
        self.update()

    def _center(self):
        return np.array([self.width()*.5, self.height()*.5+2.])

    def _project(self, points):
        cam = (np.asarray(points)-self.pivot) @ self.view.T
        scale = self.zoom*min((self.width()-42)/730., (self.height()-39)/1545.)
        return self._center() + self.pan + cam[..., :2]*[scale, -scale]

    def _hit(self, pos):
        for idx, region in reversed(self._targets):
            if region.contains(pos):
                return idx
        return 0

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
            self._pressed = self._last = event.position()
            self._drag = False
            self._turn = event.button() == Qt.LeftButton
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event):
        if self._pressed is None:
            return
        cur = event.position()
        if not self._drag and (cur-self._pressed).manhattanLength() < 3:
            return
        self._drag = True
        d = cur-self._last
        if self._turn:
            self.view = rotation(np.array([d.y(), d.x(), 0.])*.008) @ self.view
        else:
            self.pan += [d.x(), d.y()]
        self._last = cur
        self.update()

    def mouseReleaseEvent(self, event):
        if self._pressed is not None and self._turn and not self._drag:
            self.choose.emit(self._hit(event.position()))
        self._pressed = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            i = self._hit(event.position())
            self.choose.emit(i)
            self.focus_mirror(i)
            self._pressed = None
            self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, event):
        steps = event.angleDelta().y()/120. or event.pixelDelta().y()/100.
        z = float(np.clip(self.zoom*1.17**np.clip(steps, -8, 8), .35, 20.))
        at = np.array([event.position().x(), event.position().y()])-self._center()
        self.pan = at-(at-self.pan)*(z/self.zoom)
        self.zoom = z
        event.accept()
        self.update()

    def _draw_axes(self, p):
        point = np.array([36., self.height()-36.])
        p.setFont(_font(11, True))
        for j in np.argsort(self.view[2]):
            delta = self.view[:2, j]*[21., -21.]
            p.setPen(QPen(QColor(('#bf4755','#008272','#3968b0')[j]), 1.8))
            _line(p, point, point+delta)
            p.drawEllipse(QPointF(*(point+delta)), 2., 2.)
            pos = point+1.48*delta if np.linalg.norm(delta) > 7 else point+[-10., 10.]
            p.drawText(QRectF(*pos-8., 16., 16.), Qt.AlignCenter, 'XYZ'[j])

    def _draw_path(self, p):
        # This path stays at the nominal coordinates even at exaggerated gain.
        path = self._project(RAY)
        for a, b in zip(path, path[1:]):
            d = b-a
            if np.linalg.norm(d) < 1.:
                continue
            u = _unit(d)
            n = np.array([-u[1], u[0]])
            p.setPen(QPen(QColor(237, 182, 80, 66), 5.))
            _line(p, a, b)
            p.setPen(QPen(QColor('#cb831d'), 1.25))
            _line(p, a, b)
            m = a+.56*d
            p.setPen(Qt.NoPen)
            p.setBrush(QColor('#c37a17'))
            p.drawPolygon(_poly([m+u*4, m-u*3+n*3, m-u*3-n*3]))
        # Rectangular mask and circular wafer provide orientation landmarks.
        for idx, name in ((0, '掩模'), (7, '晶圆')):
            vertices = (np.array([[-76,-76], [76,-76], [76,76], [-76,76]]) if idx == 0 else _RING*80)
            shape = self._project(ORIGINS[idx]+np.column_stack((vertices, np.zeros(len(vertices)))))
            p.setPen(QPen(QColor('#7390ac'), 1.1))
            p.setBrush(QColor(165, 196, 216, 145))
            p.drawPolygon(_poly(shape))
            p.setFont(_font(11))
            p.setPen(QColor('#486984'))
            center = path[idx]
            p.drawText(QRectF(center[0]-21, center[1]+(-22 if idx==0 else 5), 42, 17), Qt.AlignCenter, name)

    def _draw_mirror(self, p, i, center, basis):
        rad = _RADII[i-1]
        hue = QColor(COLORS[i-1])
        selected = self.selected == i
        ring = center + _RIMS[i-1] @ basis[:, :2].T
        rear = ring - basis[:,2]*max(11., rad*.24)
        face, back = self._project(ring), self._project(rear)
        mid = self._project(center)
        # Draw a cylindrical substrate with a specular aperture and a keyed edge.
        # Convex hull is just the two semicircles and their side tangents.
        spans = np.concatenate((face, back))
        lo, hi = spans.min(axis=0), spans.max(axis=0)
        if hi[0] < -2 or hi[1] < -2 or lo[0] > self.width()+2 or lo[1] > self.height()+2:
            return
        delta = (back-face).mean(axis=0)
        outward = (face-mid) @ np.array([-delta[1], delta[0]])
        k = int(np.argmax(outward))
        ids = (np.arange(33)+k) % 64
        if (face[ids[16]]-mid) @ delta > 0:
            ids = (k-np.arange(33)) % 64
        hull = _poly(np.concatenate((face[ids], back[(ids+32) % 64])))
        light = _grad(lo, (hi[0], lo[1]), [(0,'#40576f'),(.26,'#9bb3c7'),(.62,'#47627a'),(1,'#213c54')])
        p.setPen(QPen(QColor('#355267'), 1.1))
        p.setBrush(light)
        p.drawPolygon(hull)
        front = bool(basis[:,2] @ self.view[2] >= 0)
        top = face if front else back
        surface = _grad(lo, hi, [(0,'#f5ffff'),(.28,'#86b3cc'),(.51,'#ecfbff'),(.82,'#6292ad'),(1,'#b3d0e1')]
                        if front else [(0,'#9cb3c6'),(.51,'#49657d'),(1,'#819db1')])
        p.setBrush(surface)
        p.setPen(QPen(hue, 2.4 if selected else 1.25))
        p.drawPolygon(_poly(top))
        c = top.mean(axis=0)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(247, 253, 255, 190 if front else 92), 1))
        p.drawPolygon(_poly(c + .84*(top-c)))
        # Tangent mark reveals roll, otherwise invisible on a round mirror.
        p.setPen(QPen(hue if front else QColor('#ecf6ff'), 2.0))
        _line(p, c+.42*(top[0]-c), top[0])
        if selected:
            p.setPen(QPen(hue, 1.6))
            _line(p, mid, self._project(center+basis[:,2]*(rad*.68+26)))
            # Show actual and reference normals at the same scale, so a rotation
            # is distinguishable from a translation even near a grazing view.
            base = self._project(ORIGINS[i])
            end = self._project(ORIGINS[i]+BASES[i-1,:,2]*(rad*.68+26))
            p.setPen(QPen(QColor('#778fa5'), 1.2, Qt.DashLine))
            _line(p, base, end)
            travel = mid-base
            if np.linalg.norm(travel) > 4.:
                u = _unit(travel)
                v = np.array([-u[1], u[0]])
                p.setPen(QPen(hue, 1.8))
                _line(p, base, mid)
                p.setBrush(hue)
                p.drawPolygon(_poly([mid, mid-5*u+2*v, mid-5*u-2*v]))
        hit = QPainterPath()
        hit.addPolygon(hull)
        self._targets.append((i, hit))
        self._targets.append((i, QRectF(mid[0]-6, mid[1]-6, 12, 12)))

    def _labels(self, p, centers):
        p.setFont(_font(12, True))
        occupied = []
        for i in (1, 2, 3, 4, 5, 6):
            center = centers[i-1]
            x, y = self._project(center)
            if not (0 <= x <= self.width() and 0 <= y <= self.height()):
                continue
            side = -1 if i in (1, 2, 6) else 1
            w = 61 if i == 5 else 36
            gap = 10+_RADII[i-1]*self.zoom*min((self.width()-42)/730., (self.height()-39)/1545.)
            gap = min(gap, self.width()*.26)
            for offset in (0, -23, 23, -46, 46, 69, -69):
                pos = np.clip(x+side*gap-(w if side<0 else 0), 3, self.width()-w-3)
                rect = QRectF(pos, np.clip(y-10+offset, 4, self.height()-25), w, 21)
                if not any(rect.adjusted(-2,-2,2,2).intersects(prev) for prev in occupied):
                    break
            occupied.append(rect)
            color = QColor(COLORS[i-1])
            p.setPen(QPen(color, 1., Qt.DotLine))
            _line(p, (x, y), (rect.center().x(), rect.center().y()))
            p.setPen(QPen(color, 1.))
            p.setBrush(color if i == self.selected else QColor('#ffffff'))
            p.drawRoundedRect(rect, 5., 5.)
            p.setPen(QColor('#ffffff') if i == self.selected else color)
            p.drawText(rect, Qt.AlignCenter, 'M5 固定' if i == 5 else f'M{i}')
            self._targets.append((i, rect))

    def _pose_readout(self, p):
        if self.selected not in MOVING:
            return
        idx = MOVING.index(self.selected)*6
        cmd = self.sample[idx:idx+6]
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(249, 252, 255, 229))
        p.drawRoundedRect(QRectF(4, 2, 185, 42), 5., 5.)
        p.setFont(_font(12, True))
        p.setPen(QColor(COLORS[self.selected-1]))
        p.drawText(QRectF(9, 6, self.width()-16, 17), Qt.AlignLeft, f'M{self.selected}  ·  合位移与转角')
        p.setPen(QColor('#284b69'))
        p.setFont(_font(12))
        p.drawText(QRectF(9, 24, self.width()-16, 17), Qt.AlignLeft,
                   f'{np.linalg.norm(cmd[:3]):.4g} nm   /   {np.linalg.norm(cmd[3:]):.4g} µrad')

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), _grad((0, 0), (0, self.height()), [(0,'#f7fbfe'),(1,'#eaf3fa')]))
            centers, bases = poses(self.sample, self.gains)
            self._targets = []
            if self.rays:
                self._draw_path(p)
            if self.ghost:
                p.setPen(QPen(QColor('#88a0b6'), 1., Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                for i in MOVING:
                    p.drawPolygon(_poly(self._project(ORIGINS[i]+_RIMS[i-1] @ BASES[i-1,:,:2].T)))
            for idx in np.argsort(centers @ self.view[2]):
                self._draw_mirror(p, int(idx+1), centers[idx], bases[idx])
            self._labels(p, centers)
            self._draw_axes(p)
            self._pose_readout(p)
        finally:
            p.end()
