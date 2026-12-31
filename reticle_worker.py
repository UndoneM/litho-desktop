"""Full-mask GDS document service. All lengths are mask nm unless specified."""
from pathlib import Path
import math

import gdstk
import numpy as np
from PySide6 import QtGui as G, QtCore as C

import gds_patch
import gds_save
import gds_lod
from gds_compat import load_preview
from gds_navigation import navigation_bounds, locate_feature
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


def detailed(polygons, box, w, h, colors, *, with_stats=False, check=None):
    """Rasterize in device coordinates. Visibility marks never enter the index."""
    display = G.QImage(w, h, G.QImage.Format_RGB32)
    display.fill(G.QColor(BACKGROUND))
    x0, y0, x1, y1 = box
    sx, sy = w/(x1-x0), h/(y1-y0)
    brush = {s: G.QColor(c) for s, c in colors.items()}
    viewport = gdstk.rectangle((0, 0), (w, h))
    marked = visible = 0
    with G.QPainter(display) as p:
        for i,item in enumerate(polygons):
            if check is not None and not (i & 127):
                check()
            color = brush[item.layer, item.datatype]
            pts = item.points
            pts[:, 0] = (pts[:, 0]-x0)*sx
            pts[:, 1] = (y1-pts[:, 1])*sy
            poly = gdstk.Polygon(pts)
            (x, y), (u, v) = poly.bounding_box()
            if x >= w or y >= h or u <= 0 or v <= 0:
                continue
            # Clip before passing coordinates to Qt, including candidates
            # whose AABB intersects the view but whose contour misses it.
            if x < 0 or y < 0 or u > w or v > h:
                precision = max(1e-9, max(-x, -y, u, v)/1e16)
                parts = gdstk.boolean(poly, viewport, "and", precision=precision)
            else:
                parts = (poly,)
            for part in parts:
                (x, y), (u, v) = part.bounding_box()
                span = max(u-x, v-y)
                area = part.area()
                if area <= 0:
                    continue
                visible += 1
                if min(u-x, v-y) < 1:
                    # Snap only unresolved axes. Qt's cosmetic pen can
                    # round a horizontal edge into the next row or offscreen.
                    marked += 1
                    left, right = math.floor(x), math.ceil(u)
                    top, bottom = math.floor(y), math.ceil(v)
                    if u-x < 1:
                        left = min(w-1, int((x+u)/2))
                        right = left+1
                    if v-y < 1:
                        top = min(h-1, int((y+v)/2))
                        bottom = top+1
                    p.fillRect(left, top, right-left, bottom-top, color)
                    continue
                # A comb can have plenty of area but subpixel teeth.
                # Twice area / perimeter estimates width along folded edges.
                thin = area < span or (part.size > 4 and 2*area < part.perimeter())
                marked += thin
                p.setRenderHint(G.QPainter.Antialiasing, not thin)
                p.setPen(G.QPen(color, 0) if thin else C.Qt.NoPen)
                p.setBrush(color)
                p.drawPolygon(G.QPolygonF([C.QPointF(x, y) for x, y in part.points]))
    pixels = bytes(display.constBits())
    return (pixels, visible, marked) if with_stats else pixels


def render(index, colors, box, width, height, patches, *, check=None):
    """Return mapped RGB32 pixels. Overview brightness is never used for exposure."""
    w, h = int(width), int(height)
    if not (0 < w <= 4096 and 0 < h <= 4096):
        raise ValueError("预览尺寸无效")
    shapes, points = [], 0
    for shape in gds_patch.iter_polys(index, colors, box, patches):
        if check is not None and not (len(shapes) & 255):
            check()
        points += shape.size
        if len(shapes) >= 4500 or points > 55000:
            break
        shapes.append(shape)
    else:
        pixels, visible, marked = detailed(shapes, box, w, h, colors, with_stats=True, check=check)
        if not colors:
            return pixels, "未选择显示图层"
        if not visible:
            if index._root.specs.isdisjoint(colors) and not any(
                    tuple(p["spec"]) in colors and p["polys"] for p in patches):
                return pixels, "所选图层为空，无图形"
            return pixels, "当前视野内无图形"
        caption = f"轮廓预览  ·  {len(shapes):,} 个候选图形"
        if marked:
            caption += "  ·  亚像素图形以最小 1 像素标记示意"
        rgb = np.frombuffer(pixels, np.uint32)
        if rgb.min() == rgb.max():
            if rgb[0] == G.QColor(BACKGROUND).rgb():
                caption += "  ·  未绘出可见像素，请放大查看"
            else:
                caption += "  ·  视野内同色，请缩放或分层查看"
        return pixels, caption

    # The hierarchy excludes edits. A zero overview despite candidates
    # must not be presented as an empty layer or a complete rendering.
    occ = gds_lod.overview(index, set(colors), box, w, h, check=check)
    if check is not None:
        check()
    low, high = int(occ.min()), int(occ.max())
    if not high:
        # The first polygon alone may have exceeded the vertex budget.
        pixels = detailed(shapes or [shape], box, w, h, colors)
        return pixels, "源版图概览结果为零  ·  仅示意部分候选图形，请放大查看轮廓"
    caption = "源版图分布示意  ·  放大查看实际轮廓"
    if low == high:
        caption = "源版图分布示意  ·  当前尺度密集同色，放大查看实际轮廓"
    ramp = np.arange(256) / 255
    ramp = np.where(ramp > 0, .25 + .75*np.sqrt(ramp), 0)
    base = np.array([51,33,13,255])
    hot = np.array([202,220,80,255])
    lut = np.rint(base + ramp[:,None]*(hot-base)).astype(np.uint8)
    return lut[occ].tobytes(), caption


def ranked_tops(tops):
    """Rank nonempty hierarchies without expanding their references."""
    if len(tops)==1:
        return [tops[0].name], {}
    counts, active = {}, set()

    def count(cell):
        if not isinstance(cell,gdstk.Cell) or cell in active or len(active)>=64:
            return -1
        if cell in counts:
            return counts[cell]
        active.add(cell)
        total = len(cell.polygons)+len(cell.paths)
        for ref in cell.references:
            child = count(ref.cell)
            if child < 0:
                total = -1
                break
            total += child*max(1,ref.repetition.size)
        active.remove(cell)
        counts[cell] = total
        return total

    sizes = {cell.name: count(cell) for cell in tops}
    return sorted(sizes,key=lambda name:(-sizes[name],name)), sizes


class Document(Session):
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.library,self.notice = load_preview(self.path)
        self.cells = {cell.name:cell for cell in self.library.cells}
        if len(self.cells)!=len(self.library.cells):
            raise ValueError("GDS 中有重名的单元，请先消除重名。")
        self.name = self.index = None
        self.unit,precision = gdstk.gds_units(self.path)
        self.dbu = precision*1e9
        if not math.isfinite(self.dbu) or self.dbu <= 0:
            raise ValueError("GDS 数据库单位无效")
        self.patches = []

    def catalogue(self):
        tops, counts = ranked_tops(self.library.top_level())
        if not tops:
            raise ValueError("GDS 没有可用顶层单元，请检查是否存在循环引用。")
        names = tops + sorted(self.cells.keys()-set(tops))
        specs = sorted(self.library.layers_and_datatypes())
        if not specs:
            raise ValueError("库中没有支持的多边形或路径。纯文字和标注不能生成曝光图形。")
        return names,len(tops),specs,self.dbu,counts,self.notice

    def display_bounds(self, specs):
        box = navigation_bounds(self.index,specs)
        boxes = ([box] if box is not None else []) + [
            p["box"] for p in self.patches if tuple(p["spec"]) in specs and p["polys"]]
        if boxes:
            return tuple(fn(b[k] for b in boxes) for k,fn in enumerate((min,min,max,max)))

    def dispatch(self, op, args, *, check=None):
        if self.notice and op in ("edit","commit","history","save","extract"):
            raise ValueError("兼容预览仅供查看，不能编辑、曝光或另存。")
        if op == "inspect":
            self.dispatch("cell",args)
            specs = set(self.index._root.specs)
            specs.update(tuple(p["spec"]) for p in self.patches if p["polys"])
            return self.display_bounds(specs),sorted(specs)
        if op == "bounds":
            return self.display_bounds(set(args[0]))
        if op == "feature":
            return locate_feature(self.index,set(args[0]),self.patches)
        if op == "cell":
            name, = args
            if name != self.name:
                self.index = self.name = None
                self.index = WindowIndex(self.cells[name])
                self.name = name
            return self.index.bounds
        if op == "view":
            return render(self.index, *args, self.patches)
        if op == "frame":
            raw, caption = render(self.index, *args, self.patches, check=check)
            background = G.QColor(BACKGROUND).rgb()
            rgb = np.frombuffer(raw,np.uint32)
            return raw,caption,int(np.count_nonzero(rgb != background))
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


class _Superseded(Exception):
    """A newer viewport is available. Editing and extraction never use this path."""


def serve(pipe, path, generation=None):
    try:
        try:
            doc = Document(path)
            pipe.send(("open", doc.catalogue()))
        except Exception as ex:
            pipe.send(("fatal", str(ex)))
            return
        while True:
            op, args = pipe.recv()
            try:
                if op=="frame" and generation is not None and len(args)==5:
                    expected = args[-1]
                    def check():
                        if generation.value != expected:
                            raise _Superseded()
                    check()
                    result = doc.dispatch(op, args[:-1], check=check)
                    check()
                else:
                    result = doc.dispatch(op, args)
            except _Superseded:
                pipe.send(("superseded", None))
            except Exception as ex:
                pipe.send(("error", str(ex)))
            else:
                pipe.send((op, result))
                del result
    except (OSError, EOFError):
        pass
    finally:
        pipe.close()
