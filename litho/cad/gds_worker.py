"""GDSII 几何与独立读取进程。源版图库及空间索引仅驻留在读取进程内。"""
from copy import deepcopy
from pathlib import Path
import warnings

import gdstk
import numpy as np

import litho.imaging.layout as layout
from litho.cad.gds_window import WindowIndex

MAX_SHAPES = 20000
MAX_POINTS = 500000
PRECISION = .001


def read_library(path):
    path = Path(path)
    with path.open("rb") as stream:
        if stream.read(4) != b"\x00\x06\x00\x02":
            raise ValueError("缺少 GDSII 文件头")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        lib = gdstk.read_gds(path, unit=1e-9)
    if not lib.top_level() or not lib.layers_and_datatypes():
        raise ValueError("没有可用的顶层单元或图形层")
    return lib


def _check_size(count, points):
    if count > MAX_SHAPES or points > MAX_POINTS:
        raise ValueError("裁窗内超过 2 万图元或 50 万顶点。请缩小裁窗、减少图层或改用栅格模式。")


def _clip(polygons, size, limit=True):
    half = size / 2
    window = gdstk.rectangle((-half, -half), (half, half))
    count = points = 0
    for polygon in polygons:
        (x0, y0), (x1, y1) = polygon.bounding_box()
        if not np.isfinite([x0, x1, y0, y1]).all():
            raise ValueError("图形坐标非有限")
        if x1 <= -half or y1 <= -half or x0 >= half or y0 >= half:
            continue
        parts = [polygon]
        if max(abs(x0), abs(x1), abs(y0), abs(y1)) > half:
            if max(abs(x0), abs(x1), abs(y0), abs(y1)) > 1e12:
                raise ValueError("图形超出裁切精度范围")
            parts = gdstk.boolean(polygon, window, "and", precision=1e-6)
        for part in parts:
            if part.size >= 3 and part.area() > 0:
                count += 1
                points += part.size
                if limit:
                    _check_size(count, points)
                yield part


def _cad_shape(pts):
    # 保留 CAD 中可直接编辑的等腰三角形。
    if len(pts) == 3:
        left, right, tip = sorted(pts.tolist(), key=lambda p: (p[1], p[0]))
        if (left[1] == right[1] < tip[1] and
                abs((left[0]+right[0])/2 - tip[0]) < 1e-10):
            return [tip[0], (left[1]+tip[1])/2, right[0]-left[0], tip[1]-left[1], "triangle"]
    return {"points": pts.tolist()}


def import_config(c, cell, layers, center=(0., 0.), size=None, mag=1., *,
                  index=None, raster=False, progress=None):
    """center 和查询边长使用 GDS 本地 nm；size 为缩小后的晶圆侧 nm。"""
    size = layout.number(c.get("size", 256) if size is None else size, True)
    mag = layout.number(mag, True)
    x, y = map(layout.number, center)
    specs = set(layers)
    if not specs:
        raise ValueError("请至少选择一个图层")
    if index is None:
        index = WindowIndex(cell)
    local = index.polygons(specs, (x, y), layout.number(size*mag, True))
    polygons = (p.translate(-x, -y).scale(1/mag) for p in local)
    data = {"shapes": []}
    if raster:
        axis, _ = layout.grid(dict(c, size=size))
        bits = np.zeros((len(axis), len(axis)), bool)
    count = points = 0
    for part in _clip(polygons, size, limit=not raster):
        count += 1
        if progress and count % 10000 == 0:
            progress(f"正在处理裁窗内的图形 · {count:,} 个")
        if raster:
            layout.paint(bits, axis, _cad_shape(np.clip(part.points, -size/2, size/2)))
            continue
        pieces = ([part] if part.size <= 4096 else
                  part.fracture(max_points=4096, precision=PRECISION))
        if not pieces:
            raise ValueError("复杂多边形切分失败，请改用栅格模式")
        for piece in pieces:
            points += piece.size
            _check_size(len(data["shapes"])+1, points)
            data["shapes"].append(_cad_shape(np.clip(piece.points, -size/2, size/2)))
    if not count:
        raise ValueError("本窗口没有所选图形。可点「定位首个图形」，或更改中心、单元与图层。")
    if raster:
        if not bits.any():
            raise ValueError("图形没有覆盖任何采样点。请缩小裁窗或在主界面加密网格。")
        data["ink"] = layout.pack_ink(bits, size)
    return dict(deepcopy(c), pattern="custom", size=size, layout=data)


class Session:
    """复用源库，切换单元时只保留当前单元的索引。"""
    def __init__(self, path):
        self.library = read_library(path)
        self.cells = {cell.name: cell for cell in self.library.cells}
        if len(self.cells) != len(self.library.cells):
            raise ValueError("GDS 中存在重名的单元，请先消除重名")
        self.name = self.index = None

    def info(self):
        tops = {t.name for t in self.library.top_level()}
        names = sorted(self.cells, key=lambda name: (name not in tops, name))
        return names, len(tops), sorted(self.library.layers_and_datatypes())

    def preview(self, name, layers, center, size, mag, n, raster, locate, progress):
        if not layers:
            raise ValueError("请至少选择一个图层")
        cell = self.cells[name]
        if name != self.name:
            progress("正在建立单元索引…")
            self.index = self.name = None
            self.index = WindowIndex(cell)
            self.name = name
        if locate == "cell":
            if self.index.bounds is None:
                raise ValueError("单元为空")
            center = np.mean(self.index.bounds, axis=0).tolist()
        elif locate == "first":
            center = self.index.first_center(set(layers))
        center = tuple(round(float(v), 6) for v in center)
        if max(map(abs, center)) > 1e12:
            raise ValueError("中心超出支持的坐标范围")
        progress("正在提取所选图层和裁窗…")
        cfg = import_config({"n": n}, cell, layers, center, size, mag,
                            index=self.index, raster=raster, progress=progress)
        progress("正在按晶圆网格生成预览…")
        bits = layout.raster(cfg).astype(bool)
        return center, cfg, np.packbits(bits).tobytes(), float(bits.mean())


def run_worker(pipe, path):
    """原生 GDS 解析可能长时间占用 GIL，使用独立进程；父窗口只收元数据与当前裁窗。"""
    try:
        def progress(message):
            pipe.send(("progress", message))
        try:
            session = Session(path)
            pipe.send(("ready", session.info()))
        except Exception as exc:
            pipe.send(("failed", str(exc)))
            return
        while True:
            args = pipe.recv()
            if args is None:
                return
            try:
                result = session.preview(*args, progress)
            except Exception as exc:
                pipe.send(("error", str(exc)))
            else:
                pipe.send(("preview", result))
                del result
    except (EOFError, OSError):
        pass
    finally:
        pipe.close()
