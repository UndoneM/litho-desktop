"""Full-mask GDS document service. All lengths are mask nm unless specified."""
from pathlib import Path
import math

import gdstk
import numpy as np
from PySide6 import QtGui as G, QtCore as C

import gds_patch
import gds_save
import gds_lod
from gds_window import WindowIndex
from gds_worker import Session, import_config

COLORS = ("#50dcca", "#ffbc62", "#91b5ff", "#ef90c7", "#aed676", "#bc9bf4")
BACKGROUND = "#0d2133"


def square(center, side):
    x, y = center
    return (x-side/2, y-side/2, x+side/2, y+side/2)


def grid_window(center, side, dbu):
    # Keep both sides on DBU boundaries to avoid cracks during replacement.
    units = max(1, round(side / dbu))
    return tuple((round(v/dbu - units/2) + units/2)*dbu for v in center), units*dbu


class EditedIndex:
    """Use exactly the same composite geometry for the CAD and optical paths."""
    def __init__(self, index, patches, roi=None):
        self.roi = roi
        self.index, self.patches = index, patches

    def polygons(self, specs, center, width):
        box = square(center, width)
        if self.roi is None:
            yield from gds_patch.iter_polys(self.index, specs, box, self.patches)
            return
        w,h = self.roi
        x,y = center
        roi = (x-w/2, y-h/2, x+w/2, y+h/2)
        for p in gds_patch.iter_polys(self.index, specs, roi, self.patches):
            if gds_patch._covers(roi,gds_patch._bounds(p)):
                yield p
            else:
                yield from gds_patch._boolean(p,[roi],"and")


def detailed(polygons, box, w, h, colors):
    display = G.QImage(w, h, G.QImage.Format_RGB32)
    display.fill(G.QColor(BACKGROUND))
    x0, y0, x1, y1 = box
    sx, sy = w/(x1-x0), h/(y1-y0)
    brush = {s: G.QColor(c) for s, c in colors.items()}
    with G.QPainter(display) as p:
        p.setPen(C.Qt.NoPen)
        p.setRenderHint(G.QPainter.Antialiasing)
        for item in polygons:
            p.setBrush(brush[item.layer, item.datatype])
            pts = item.points
            pts[:,0] = (pts[:,0]-x0)*sx
            pts[:,1] = (y1-pts[:,1])*sy
            # Qt's raster engine has a limited device-coordinate range.
            if np.abs(pts).max() > 20000:
                parts = gdstk.boolean(gdstk.Polygon(pts), gdstk.rectangle((0, 0), (w,h)),
                                      "and", precision=.0001)
                contours = (part.points for part in parts)
            else:
                contours = (pts,)
            for points in contours:
                p.drawPolygon(G.QPolygonF([C.QPointF(x, y) for x, y in points]))
    return bytes(display.constBits())


def render(index, colors, box, width, height, patches):
    """Return mapped RGB32 pixels. Overview brightness is never used for exposure."""
    w, h = int(width), int(height)
    if not (0 < w <= 4096 and 0 < h <= 4096):
        raise ValueError("预览尺寸无效")
    shapes, points = [], 0
    for shape in gds_patch.iter_polys(index, colors, box, patches):
        points += shape.size
        if len(shapes) >= 4500 or points > 55000:
            break
        shapes.append(shape)
    else:
        return detailed(shapes, box, w, h, colors), f"轮廓预览  ·  {len(shapes):,} 个候选图形"
    # For very dense areas the overview depicts the original hierarchy.
    # Show edit locations on top of the overview, never infer geometry from it.
    occ = gds_lod.overview(index, set(colors), box, w, h)
    ramp = np.arange(256) / 255
    ramp = np.where(ramp > 0, .25 + .75*np.sqrt(ramp), 0)
    base = np.array([51,33,13,255])
    hot = np.array([202,220,80,255])
    lut = np.rint(base + ramp[:,None]*(hot-base)).astype(np.uint8)
    return lut[occ].tobytes(), "源版图分布示意  ·  放大查看实际轮廓"


class Document(Session):
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.unit, precision = gdstk.gds_units(self.path)
        self.dbu = precision*1e9
        if not math.isfinite(self.dbu) or self.dbu <= 0:
            raise ValueError("GDS 数据库单位无效")
        super().__init__(self.path)
        self.patches = []

    def dispatch(self, op, args):
        if op == "cell":
            name, = args
            if name != self.name:
                self.index = self.name = None
                self.index = WindowIndex(self.cells[name])
                self.name = name
            return self.index.bounds
        if op == "view":
            return render(self.index, *args, self.patches)
        if op == "first":
            return self.index.first_center(*args)
        if op == "edit":
            spec, center, size, n = args
            center, size = grid_window(center, size, self.dbu)
            cfg = gds_patch.edit_config(self.index, spec, center, size, n, self.patches)
            return cfg, spec, center
        if op == "commit":
            cfg, spec, center = args
            patch = gds_patch.make_patch(cfg, spec, center, self.dbu)
            # Preview the actual vertices that can be represented in the file.
            for k, pts in enumerate(patch["polys"]):
                a = np.asarray(pts)/self.dbu
                patch["polys"][k] = (np.copysign(np.floor(np.abs(a)+.5), a)*self.dbu).tolist()
            self.patches.append(patch)
            return patch
        if op == "history":
            self.patches = args[0]
            return None
        if op == "extract":
            specs, center, wafer_size, mag, n, ink, *dims = args
            if dims and (len(dims)!=2 or not all(0 < v <= wafer_size for v in dims)):
                raise ValueError("曝光范围必须在计算域内")
            roi = tuple(v*mag for v in dims) if dims else None
            return import_config(dict(n=n), self.cells[self.name], specs, center,
                                 wafer_size, mag, index=EditedIndex(self.index, self.patches, roi),
                                 raster=ink)
        if op == "save":
            dest = Path(args[0]).resolve()
            if dest == self.path or (dest.exists() and self.path.samefile(dest)):
                raise ValueError("请另选文件名，保留原始 GDS。")
            gds_save.save_copy(self.library, self.name, self.patches, dest, original_unit=self.unit)
            return str(dest)
        raise ValueError("未知版图命令")


def serve(pipe, path):
    try:
        try:
            doc = Document(path)
            pipe.send(("open", (*doc.info(), doc.dbu)))
        except Exception as ex:
            pipe.send(("fatal", str(ex)))
            return
        while True:
            op, args = pipe.recv()
            try:
                result = doc.dispatch(op, args)
            except Exception as ex:
                pipe.send(("error", str(ex)))
            else:
                pipe.send((op, result))
                del result
    except (OSError, EOFError):
        pass
    finally:
        pipe.close()
