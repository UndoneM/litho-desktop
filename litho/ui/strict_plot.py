"""严格衍射级次的归一化瞳图。坐标、级次和功率直接取自 solve。"""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from litho.ui.imaging.all_orders_ui import DARK, ORDER_COLORS


def _color(m):
    return QColor(ORDER_COLORS[m+2 if -2 <= m <= 2 else 5])


def _signed(m):
    return f"{m:+d}" if m else "0"


class StrictPlot(QWidget):
    read = Signal(str)
    picked = Signal(int)

    def __init__(self, parent=None, after=False):
        super().__init__(parent)
        self.after = after
        self.setMinimumSize(200, 180)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self._peer = None
        self._hover = self._press = None
        self.set_data(None)

    def link_view(self, other):
        """可选，前后图建好后调用一次，联动缩放、平移和复位。"""
        self._peer, other._peer = other, self
        self._view(self._zoom, self._offset)

    def set_data(self, result, show_outside=True, selected=None):
        self._inspect(None)
        self._press = None
        self._cache = None
        self._zoom, self._offset = 1., QPointF()
        self.result = result
        self._extent = (1., 1.)
        self.update()
        if result is None:
            self._x = self._y = self._codes = self._kind = None
            return

        inside = result["inside"]
        mask = np.ones_like(inside, dtype=bool) if show_outside else inside.copy()
        if selected is not None:
            mask &= result["mx"] == selected
        # 后图也用截止前的范围，以免相同坐标在两图上有不同的尺度。
        if show_outside and mask.any():
            self._extent = tuple(max(1., float(np.abs(result[k][mask]).max()))
                                 for k in ("u", "v"))
        if self.after:
            mask &= inside & (result["after"] > 0)
        rows = np.flatnonzero(mask).astype(np.int32)
        self._x, self._y = result["u"][rows], result["v"][rows]
        # 同一像素优先显示瞳内有功率的点，再按原始行号稳定消除并列。
        self._kind = inside.astype(np.int32)*2 + (result["before"] > 0)
        self._codes = self._kind[rows]*len(inside) + rows + 1

    def transform(self):
        w, h = self.width(), self.height()
        if self._peer is not None:
            w, h = min(w, self._peer.width()), min(h, self._peer.height())
        ex, ey = self._extent
        r = min((w/2-22)/ex, (h/2-22)/ey)*self._zoom
        return QPointF(self.width()/2, self.height()/2) - self._offset*r, r

    def _view(self, zoom, offset):
        for view in (self, self._peer):
            if view is not None:
                view._zoom, view._offset = zoom, offset
                view._inspect(None)
                view.update()

    def resizeEvent(self, event):
        self._inspect(None)
        if self._peer is not None:
            self._peer.update()

    def _layer(self):
        """每个视口只投影一次。探针查询局部像素，无需遍历全部照明点。"""
        c, r = self.transform()
        w, h = self.width(), self.height()
        key = w, h, c, r
        if self._cache is not None and key == self._cache[0]:
            return self._cache[1:]
        x = np.rint(c.x() + self._x*r).astype(np.int32)
        y = np.rint(c.y() - self._y*r).astype(np.int32)
        visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        bins = np.zeros(w*h, dtype=np.int32)
        np.maximum.at(bins, y[visible]*w+x[visible], self._codes[visible])
        pixels = np.flatnonzero(bins)
        merged = len(pixels) < np.count_nonzero(visible)
        n = len(self._kind)
        if pixels.size:
            bins[pixels] = (bins[pixels]-1) % n + 1
        hits = bins.reshape(h, w)
        ys, xs = np.divmod(pixels, w)
        rows = bins[pixels]-1
        if len(rows) <= 64:
            layer = [(QPointF(int(x), int(y)), int(i)) for x, y, i in zip(xs, ys, rows)]
        else:
            layer = self._bitmap(w, h, xs, ys, rows)
        self._cache = key, hits, layer, merged
        return hits, layer, merged

    def _bitmap(self, w, h, xs, ys, rows):
        m = self.result["mx"][rows]
        colors = np.where(np.abs(m) <= 2, m+3, 6)
        kinds = self._kind[rows]
        image = np.zeros((h+4, w+4), np.uint8)
        # 截止叉、空心零点和实心光点。最后补回所有中心，避免邻点覆盖。
        for k in range(4):
            use = kinds == k
            if not use.any():
                continue
            x, y = xs[use]+2, ys[use]+2
            code = colors[use]+6*(k % 2 == 0)
            if k < 2:
                for d in (-2, -1, 1, 2):
                    image[y+d, x+d] = image[y+d, x-d] = code
            else:
                d = 2 if k == 2 else 1
                image[y+d, x] = image[y-d, x] = code
                image[y, x+d] = image[y, x-d] = code
        image[ys+2, xs+2] = colors+6*(kinds % 2 == 0)
        q = QImage(image.data, w+4, h+4, w+4, QImage.Format_Indexed8)
        q.setColorTable([0]+[QColor(c).rgba() for c in ORDER_COLORS] +
                        [QColor(c).darker(155).rgba() for c in ORDER_COLORS])
        return q.copy(2, 2, w, h)

    def _markers(self, p, points):
        boxes = [QRectF(pt.x()-6, pt.y()-6, 12, 12) for pt, _ in points]
        for pt, i in points:
            m = int(self.result["mx"][i])
            color = _color(m)
            kind = self._kind[i]
            gap = min(((other-pt).manhattanLength() for other, j in points if j != i),
                      default=20)
            radius = min(4., max(1., gap*.33))
            if kind < 2:
                p.setPen(QPen(color if kind else color.darker(155), 1.6))
                for d in (radius, -radius):
                    delta = QPointF(radius, d)
                    p.drawLine(pt-delta, pt+delta)
            else:
                p.setBrush(color if kind == 3 else QColor(DARK))
                p.setPen(QPen(QColor(DARK) if kind == 3 else color, 1.5))
                p.drawEllipse(pt, radius, radius)
            if len(points) > 20:
                continue
            for dx, dy in ((0, -16), (0, 16), (21, 0), (-21, 0)):
                box = QRectF(pt.x()+dx-13, pt.y()+dy-9, 26, 18)
                if self.rect().contains(box.toAlignedRect()) and not any(
                        box.intersects(b) for b in boxes):
                    boxes.append(box)
                    p.fillRect(box, QColor(DARK))
                    p.setPen(color)
                    p.drawText(box, Qt.AlignCenter, _signed(m))
                    break

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(DARK))
            p.drawRoundedRect(QRectF(self.rect()), 8, 8)
            c, r = self.transform()
            p.setBrush(QColor("#112c46"))
            p.drawEllipse(c, r, r)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#30506a"), 1, Qt.DashLine))
            p.drawEllipse(c, r/2, r/2)
            p.setPen(QColor("#37546c"))
            for d in (QPointF(r, 0), QPointF(0, r)):
                p.drawLine(c-d, c+d)
            p.setPen(QColor("#769cb5"))
            p.drawEllipse(c, r, r)
            font = p.font()
            font.setPixelSize(12)
            p.setFont(font)
            p.setPen(QColor("#aac6dc"))
            p.drawText(QPointF(8, 16), "↑ +Y")
            p.drawText(QPointF(self.width()-39, self.height()-6), "+X →")
            if self.result is None:
                return
            _, layer, merged = self._layer()
            if isinstance(layer, QImage):
                p.drawImage(0, 0, layer)
            else:
                self._markers(p, layer)
            if merged:
                p.fillRect(5, self.height()-20, 103, 18, QColor(DARK))
                p.setPen(QColor("#aac6dc"))
                p.drawText(8, self.height()-6, "同像素仅示一点")

    def _hit(self, pos):
        if self.result is None:
            return None
        hits, layer, _ = self._layer()
        radius = 4 if isinstance(layer, QImage) else 7
        x, y = round(pos.x()), round(pos.y())
        if not (0 <= x < self.width() and 0 <= y < self.height()):
            return None
        left, top = max(0, x-radius), max(0, y-radius)
        ys, xs = np.nonzero(hits[top:y+radius+1, left:x+radius+1])
        if not xs.size:
            return None
        xs += left
        ys += top
        distances = (xs-x)**2 + (ys-y)**2
        j = distances.argmin()
        if distances[j] <= radius**2:
            return int(hits[ys[j], xs[j]])-1

    def _inspect(self, i):
        if self._hover == i:
            return
        self._hover = i
        if i is None:
            self.read.emit("")
            return
        a = self.result
        states = []
        if not a["inside"][i]:
            states.append("瞳外截止")
        if not a["before"][i]:
            states.append("零振幅")
        if not states:
            states.append("通过" if a["after"][i] > 0 else "物镜阻断")
        self.read.emit(f"光源 {int(a['beam'][i])+1}  m={_signed(int(a['mx'][i]))}  "
                       f"u={a['u'][i]:.6g}  v={a['v'][i]:.6g}  "
                       f"入射功率 {a['before'][i]:.6g}  通过功率 {a['after'][i]:.6g}  "
                       + " · ".join(states))

    def leaveEvent(self, event):
        self._inspect(None)

    def wheelEvent(self, event):
        c, r = self.transform()
        anchor = (event.position()-c)/r
        zoom = min(128., max(1., self._zoom*1.25**(event.angleDelta().y()/120)))
        offset = anchor+(self._offset-anchor)*(self._zoom/zoom)
        self._view(zoom, offset if zoom > 1 else QPointF())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self._press = None
        self._view(1., QPointF())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._press = event.position()
            self._start = self._offset
            self._dragged = False

    def mouseMoveEvent(self, event):
        if self._press is None:
            self._inspect(self._hit(event.position()))
            return
        delta = event.position()-self._press
        if self._dragged or delta.manhattanLength() >= 4:
            self._dragged = True
            self._view(self._zoom, self._start-delta/self.transform()[1])

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._press is not None:
            click = not self._dragged and (event.position()-self._press).manhattanLength() < 4
            self._press = None
            if click:
                i = self._hit(event.position())
                if i is not None:
                    self.picked.emit(int(self.result["mx"][i]))
