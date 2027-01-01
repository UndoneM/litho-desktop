"""Full-mask GDS document service. All lengths are mask nm unless specified."""
from pathlib import Path
from time import perf_counter
import math

import gdstk
import numpy as np
from PySide6 import QtGui as G, QtCore as C

import litho.cad.gds_patch as gds_patch
import litho.cad.gds_save as gds_save
import litho.cad.gds_lod as gds_lod
from litho.cad.gds_compat import load_preview
from litho.cad.gds_navigation import navigation_bounds, locate_feature
from litho.cad.gds_window import WindowIndex
from litho.cad.gds_worker import Session, import_config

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


def detailed(polygons, box, w, h, colors, *, with_stats=False, check=None, edges=False):
    """Rasterize in device coordinates. Visibility marks never enter the index."""
    display = G.QImage(w, h, G.QImage.Format_RGB32)
    display.fill(G.QColor(BACKGROUND))
    x0, y0, x1, y1 = box
    sx, sy = w/(x1-x0), h/(y1-y0)
    brush = {s: G.QColor(c) for s, c in colors.items()}
    # Keep the palette order for overlapping layers even when edited polygons
    # are yielded first. Only reorder bounded preview batches, never CAD data.
    if len(colors) > 1:
        rank = {spec: i for i, spec in enumerate(colors)}
        polygons = sorted(polygons, key=lambda poly: rank[poly.layer, poly.datatype])
    viewport = gdstk.rectangle((0, 0), (w, h))
    marked = visible = 0
    active_color = None
    with G.QPainter(display) as p:
        if edges:
            p.setRenderHint(G.QPainter.Antialiasing, True)
            p.setBrush(C.Qt.NoBrush)
        for i,item in enumerate(polygons):
            if check is not None and not (i & 127):
                check()
            color = brush[item.layer, item.datatype]
            pts = item.points
            # Avoid NumPy temporaries for short contours. Use the same
            # double operations, vertex order, clipping and area tests.
            short = item.size <= 8
            if short:
                pts = [((a-x0)*sx, (y1-b)*sy) for a, b in pts.tolist()]
            else:
                pts[:, 0] = (pts[:, 0]-x0)*sx
                pts[:, 1] = (y1-pts[:, 1])*sy
            # A filled layer may cover every feature underneath. Wireframe uses
            # the original path, avoiding artificial strokes along clip edges.
            if edges:
                if color is not active_color:
                    p.setPen(G.QPen(color, 0))
                    active_color = color
                safe = (all(-30000 < x < 30000 and -30000 < y < 30000 for x,y in pts)
                        if short else np.max(np.abs(pts)) < 30000)
                if safe:
                    p.drawPolygon(G.QPolygonF([C.QPointF(x,y) for x,y in pts]))
                    visible += 1
                    continue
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
                if edges:
                    # Very long edges are clipped explicitly before Qt; stroking
                    # the clipped polygon would invent an edge on the viewport.
                    _stroke_clipped(p, pts, w, h)
                    break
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
                if thin or color is not active_color:
                    p.setRenderHint(G.QPainter.Antialiasing, not thin)
                    p.setPen(G.QPen(color, 0) if thin else C.Qt.NoPen)
                    p.setBrush(color)
                    active_color = None if thin else color
                vertices = pts if part is poly and short else part.points
                p.drawPolygon(G.QPolygonF([C.QPointF(x, y) for x, y in vertices]))
    pixels = bytes(display.constBits())
    return (pixels, visible, marked) if with_stats else pixels


def _stroke_clipped(painter, pts, w, h):
    # Liang–Barsky clipping for coordinates outside Qt's raster range.
    x,y = pts[-1]
    for u,v in pts:
        dx,dy = u-x,v-y
        a,b = 0.,1.
        for step,offset in ((-dx,x),(dx,w-x),(-dy,y),(dy,h-y)):
            if step < 0:
                a = max(a,offset/step)
            elif step > 0:
                b = min(b,offset/step)
            elif offset < 0:
                a = 2.
        if a <= b:
            painter.drawLine(C.QLineF(x+a*dx,y+a*dy,x+b*dx,y+b*dy))
        x,y = u,v


def _preview_polygons(index, colors, box, patches):
    # Only the renderer may borrow these read-only root polygons. Extraction
    # and editing continue to receive independent transformed copies.
    root = index._root
    if patches or root.children or not all(table.plain for _, table in root.tables):
        yield from gds_patch.iter_polys(index, colors, box, patches)
        return
    query = gds_patch._box(box)
    selected = {gds_patch._spec(s) for s in colors}
    for spec, table in root.tables:
        if spec in selected:
            for poly in table.query(query):
                if gds_patch._hits(gds_patch._bounds(poly), query):
                    yield poly


def _collect(index, colors, box, patches, check, limit, vertices):
    shapes, points = [], 0
    for shape in _preview_polygons(index, colors, box, patches):
        if check is not None and not (len(shapes) & 127):
            check()
        points += shape.size
        if len(shapes) >= limit or points > vertices:
            return shapes, shape
        shapes.append(shape)
    return shapes, None


def _sample_visible(shapes, box, w, h):
    """Check projected spans, not the number of elements in the source file."""
    x,y,u,v = box
    sx,sy = w/(u-x), h/(v-y)
    for i in range(0,len(shapes),max(1,len(shapes)//96)):
        (a,b),(c,d) = shapes[i].bounding_box()
        if max((c-a)*sx,(d-b)*sy)>2:
            return True
    return False


def _other_regions(index, colors, box, w, h, check):
    """A dense first layer can hide isolated features in a later layer."""
    x,y,u,v = box
    dx,dy = (u-x)/3,(v-y)/3
    for j in range(3):
        for i in range(3):
            probe = (x+i*dx,y+j*dy,x+(i+1)*dx,y+(j+1)*dy)
            few,extra = _collect(index,colors,probe,[],check,6,55000)
            if _sample_visible(few or ([extra] if extra is not None else []),box,w,h):
                return True
    return False


def _overview(index, colors, box, w, h, check, progress):
    occ = gds_lod.overview(index, set(colors), box, w,h,check=check,progress=progress)
    if check is not None:
        check()
    low, high = int(occ.min()), int(occ.max())
    caption = "源版图分布示意  ·  放大查看实际轮廓"
    if low == high:
        caption = "源版图分布示意  ·  当前尺度密集同色，放大或选择精细轮廓"
    ramp = np.arange(256) / 255
    ramp = np.where(ramp > 0, .25 + .75*np.sqrt(ramp), 0)
    base = np.array([51,33,13,255])
    hot = np.array([202,220,80,255])
    lut = np.rint(base + ramp[:,None]*(hot-base)).astype(np.uint8)
    return lut[occ].view(np.uint32).reshape(h,w),caption,high


def _tiles(index, colors, box, w, h, patches, check, progress, partial, mode):
    """Render resolvable tiles first. Only dense *local* regions may fall back.

    Tile boundaries land on device pixels. The bleed keeps the clip boundary
    outside the displayed crop so adjacent tiles agree even with antialiasing.
    """
    x,y,u,v = box
    dx,dy = (u-x)/w,(v-y)/h
    out = np.empty((h,w),np.uint32)
    overview = None
    done = marked = coarse = 0
    # Source occupancy has no knowledge of edits. Redraw only touched
    # pixels from all visible layers, including later overlapping patches.
    edits = []
    for patch in patches:
        if tuple(patch["spec"]) not in colors or not gds_patch._hits(patch["box"], box):
            continue
        a,b,c,d = patch["box"]
        left = max(0, math.floor((max(x,a)-x)/dx))
        top = max(0, math.floor((v-min(v,d))/dy))
        right = min(w, math.ceil((min(u,c)-x)/dx))
        bottom = min(h, math.ceil((v-max(y,b))/dy))
        edits.append((left,top,right,bottom))

    masked = redrawn = False
    edit_budget = 40000

    def repair(l,t,r,b):
        nonlocal masked, redrawn, edit_budget, marked, coarse
        if not edits:
            return
        mask = np.zeros((b-t,r-l), bool)
        for left,top,right,bottom in edits:
            if left < r and right > l and top < b and bottom > t:
                mask[max(top,t)-t:min(bottom,b)-t, max(left,l)-l:min(right,r)-l] = True
        rows = np.flatnonzero(mask.any(axis=1))
        if not len(rows):
            return
        cols = np.flatnonzero(mask.any(axis=0))
        i,j = int(cols[0]),int(rows[0])
        k,m = int(cols[-1])+1,int(rows[-1])+1
        target = out[t+j:t+m,l+i:l+k]
        affected = mask[j:m,i:k]
        coarse -= int(np.count_nonzero(affected))
        # Match tile bleed and pixel pitch. Never substitute source pixels
        # when the edited crop itself exceeds the bounded detail query.
        if edit_budget:
            local = (x+(l+i-2)*dx, v-(t+m+2)*dy, x+(l+k+2)*dx, v-(t+j-2)*dy)
            shapes, extra = _collect(index, colors, local, patches, check,
                                     min(20000, edit_budget), 500000)
            edit_budget -= len(shapes)
            if extra is None:
                raw,_,small = detailed(shapes, local, k-i+4, m-j+4, colors,
                                       check=check, edges=mode==2, with_stats=True)
                pixels = np.frombuffer(raw,np.uint32).reshape(m-j+4,k-i+4)
                target[affected] = pixels[2:-2,2:-2][affected]
                marked += small
                redrawn = True
                return
        target[affected] = G.QColor(BACKGROUND).rgb()
        masked = True

    # The work cap prevents a repeated, nearly coincident array from expanding.
    remaining = 420000 if mode else 155000
    def tile(l,t,r,b):
        nonlocal remaining,done,overview,marked,coarse
        if check:
            check()
        tw,th = r-l,b-t
        margin = 2
        local = (x+(l-margin)*dx,v-(b+margin)*dy,x+(r+margin)*dx,v-(t-margin)*dy)
        pw,ph = tw+2*margin,th+2*margin
        # Reserve a small query even after the shared budget runs out.
        # A dense central cluster must not erase isolated shapes near the edge.
        budget = max(384,min(remaining, 17000 if mode else 6200))
        shapes, extra = _collect(index, colors, local, patches, check, budget,
                                 600000 if mode else 210000)
        if extra is not None:
            if (remaining and max(tw,th)>150 and
                    (mode or _sample_visible(shapes or [extra],local,pw,ph))):
                if tw>=th:
                    mid=(l+r)//2
                    tile(l,t,mid,b)
                    tile(mid,t,r,b)
                else:
                    mid=(t+b)//2
                    tile(l,t,r,mid)
                    tile(l,mid,r,b)
                return
            if overview is None:
                overview,_,_ = _overview(index,colors,box,w,h,check,None)
            out[t:b,l:r] = overview[t:b,l:r]
            coarse += tw*th
            repair(l,t,r,b)
            remaining = max(0,remaining-len(shapes))
        else:
            remaining = max(0,remaining-len(shapes))
            raw,_,small = detailed(shapes,local,pw,ph,colors,with_stats=True,check=check,
                                   edges=mode==2)
            marked += small
            pixels = np.frombuffer(raw,np.uint32).reshape(ph,pw)
            out[t:b,l:r] = pixels[margin:margin+th,margin:margin+tw]
        done += tw*th
        if progress:
            progress(done/(w*h))
        if partial and done < w*h:
            partial(l,t,out[t:b,l:r])
    cols, rows = math.ceil(w/460),math.ceil(h/380)
    tiles = [(i*w//cols,j*h//rows,(i+1)*w//cols,(j+1)*h//rows)
             for i in range(cols) for j in range(rows)]
    for rect in sorted(tiles,key=lambda a:(a[0]+a[2]-w)**2+(a[1]+a[3]-h)**2):
        tile(*rect)
    label = "分区轮廓" if mode!=2 else "分区边线"
    if coarse:
        label += f"  ·  视野约 {coarse/(w*h):.0%} 为密集区源图分布示意，请继续放大"
    elif marked:
        label += "  ·  亚像素图形以最小 1 像素标记示意"
    if mode==2 and not np.any(out != G.QColor(BACKGROUND).rgb()):
        label += "  ·  窗内没有可见边线，缩小或切换填充"
    if edits and index._root.specs.isdisjoint(colors):
        label += "  ·  所选源图层图形数为零，当前仅示意编辑部分"
    if masked:
        label = "紫框内过密编辑区已遮罩，空白不代表删除，请放大核对  ·  " + label
    elif redrawn:
        label = "紫框内已按编辑结果重绘  ·  " + label
    return out.tobytes(),label


def render(index, colors, box, width, height, patches, *, check=None,mode=0,progress=None,partial=None):
    """Return RGB32 pixels. Overview brightness is never used for exposure."""
    w,h = int(width),int(height)
    if not (0<w<=4096 and 0<h<=4096 and mode in (0,1,2)):
        raise ValueError("预览尺寸或显示模式无效")
    shapes,extra = _collect(index,colors,box,patches,check,4500,55000)
    if progress:
        progress(.08)
    if extra is None:
        pixels, visible, marked = detailed(shapes, box,w,h, colors, with_stats=True,
                                           check=check,edges=mode==2)
        if not colors:
            return pixels, "未选择显示图层"
        if not visible:
            if index._root.specs.isdisjoint(colors) and not any(
                    tuple(p["spec"]) in colors and p["polys"] for p in patches):
                return pixels, "所选图层为空，无图形"
            return pixels, "当前视野内无图形"
        caption = ("仅看边线" if mode==2 else "轮廓预览")+f"  ·  {len(shapes):,} 个候选图形"
        if marked:
            caption += "  ·  亚像素图形以最小 1 像素标记示意"
        rgb = np.frombuffer(pixels,np.uint32)
        if rgb.min()==rgb.max():
            if rgb[0] == G.QColor(BACKGROUND).rgb():
                caption += ("  ·  窗内没有可见边线，缩小或切换填充" if mode==2 else
                            "  ·  未绘出可见像素，请放大查看")
            else:
                caption += "  ·  视野内同色，请缩放或分层查看"
        return pixels, caption

    advance = (lambda f:progress(.08+.9*f)) if progress else None
    # A dense neighbour should never replace resolvable contours in another tile.
    # Small frames also need the patch-aware tile fallback.
    if mode or patches or (w*h>=32768 and (
            _sample_visible(shapes or [extra],box,w,h)
            or _other_regions(index,colors,box,w,h,check))):
        return _tiles(index,colors,box,w,h,patches,check,advance,partial,mode)
    pixels, caption, high = _overview(index,colors,box,w,h,check,advance)
    if not high:
        pixels = detailed(shapes or [extra], box,w,h,colors,check=check)
        return pixels, "源版图概览结果为零  ·  仅示意部分候选图形，请放大查看轮廓"
    return pixels.tobytes(), caption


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

    def dispatch(self, op, args, *, check=None, progress=None, partial=None):
        if self.notice and op in ("edit","commit","history","save","extract"):
            raise ValueError("兼容预览仅供查看，不能编辑、曝光或另存。")
        if op == "inspect":
            self.dispatch("cell",args,progress=progress)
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
                self.index = WindowIndex(self.cells[name], progress=progress, _from_gds=True)
                self.name = name
            return self.index.bounds
        if op == "view":
            return render(self.index, *args, self.patches)
        if op == "frame":
            mode = args[4] if len(args)>4 else 0
            raw, caption = render(self.index,*args[:4],self.patches,check=check,mode=mode,
                                  progress=progress,partial=partial)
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


def serve(pipe, path, generation=None, meter=None):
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
                def progress(f):
                    if meter is not None:
                        meter.value = min(99,max(0,int(f*100)))
                if op=="frame" and generation is not None and len(args) in (5,6):
                    expected = args[-1]
                    last = perf_counter()
                    pending = []
                    def partial(l,t,data):
                        nonlocal last
                        if meter is None:
                            return
                        pending.append((l,t,data.shape,data.tobytes()))
                        now = perf_counter()
                        if now-last >= .065 or len(pending)>=8:
                            check()
                            pipe.send(("tile",(expected,pending)))
                            pending.clear()
                            last = now
                    def check():
                        if generation.value != expected:
                            raise _Superseded()
                    check()
                    result = doc.dispatch(op,args[:-1],check=check,progress=progress,partial=partial)
                    check()
                else:
                    result = doc.dispatch(op,args,progress=progress)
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
