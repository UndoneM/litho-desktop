"""全片曝光结果。保存规划和离焦步长设置，曝光数据随窗口释放。"""
from collections import Counter
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QLinearGradient, QImage

import litho.scanning.scan as scan

from litho.core import simulation_host
from litho.core.config import snapshot
from litho.ui.scanning.scan_ui import (
    _FOCUS, _backend_text, _can_send, _etc_summary, _matrix_origin, _matches_plan,
    _precision_report, _precision_text, _protect_scatter,
)


def _exposure_inputs(c, p, step):
    """比较地图用到的输入。p 由 scan.options 补齐，步长以当前控件为准。"""
    # 顶层 slit_column 和 slit_map 只选局部成像的光强。全片按物理 X 取 scan12c 的各列。
    keys = set("pattern size n mask_reference dose focus target wavelength na mag polarization "
               "source scan_tilt drift_x drift_y threshold "
               "precision_mode compute_backend em_on trace_on dynamic_jacobian "
               "jones_on tmm_on image_etc_on".split())
    keys.update(("edge_roughness_on", "defect_on", "dynamic_coating"))
    if c.get("edge_roughness_on"):
        keys.update(("edge_rms_nm", "edge_corr_nm", "edge_seed"))
    if c.get("defect_on"):
        keys.update("defect_x_nm defect_y_nm defect_radius_nm defect_height_nm defect_depth angle mask_axis ml_pairs ml_layers ml_substrate".split())
    if c.get("trace_on") or c.get("dynamic_jacobian") or c.get("dynamic_coating"):
        keys.add("mirror_pose")
    if c.get("em_on"):
        keys.update("absorber_n absorber_k mask_height angle mask_axis".split())
    if c.get("jones_on", True):
        keys.update(("jones_map", "source_jones"))
    if c.get("tmm_on") or c.get("em_on"):
        keys.update(("ml_layers", "ml_substrate"))
        if c.get("ml_layers") is None:
            keys.update(("ml_pairs", "tuned_coatings"))
    if c.get("image_etc_on"):
        keys.update("cd image_etc_span image_etc_steps image_cd_weight image_epe_weight image_focus_weight image_msd_weight".split())
    if c.get("pattern") == "custom":
        keys.add("layout")
    if c.get("pattern") != "custom" or c.get("mask_reference"):
        keys.update(("cd", "gap", "length", "count"))
    source = c.get("source", "disk")
    if source == "custom":
        keys.add("source_points")
    elif source != "point":
        keys.add("source_count")
        if source in ("disk", "ring"):
            keys.add("outer")
            if source == "ring":
                keys.add("inner")
        elif source in ("x", "y", "quad", "quad45"):
            keys.update(("pole", "radius"))
    inputs = {"focus_step": step}
    if c.get("em_on"):
        inputs.update({k:v for k,v in scan.rcwa_settings(c).items() if k != "rcwa_workers"})
    for switch, fields in (
            ("aberration_on", "coeff field_coeff arc_delta"), ("mask3d_on", "mask_height angle mask_axis"),
            ("jitter_on", "jitter"), ("apo_on", "apo_edge"), ("pupil_on", "pupil_map"),
            ("flare_on", "flare flare_sigma"), ("oob_on", "oob"), ("resist_on", "blur contrast"),
            ("stochastic_on", "absorption seed")):
        inputs[switch] = c.get(switch, switch != "stochastic_on")
        if inputs[switch]:
            keys.update(fields.split())
    if "arc_delta" in keys and c.get("arc_delta") is not None:
        keys.add("scan_count")
    inputs.update((k, c.get(k)) for k in keys)
    active = set("scheme extent route edge speed wait pre post segment_mm slit sag vmax aw am jerk "
                 "profile samples sub surface datum".split())
    if p["extent"] == "custom":
        active.add("centers")
    if p.get('slit_map_on'):
        active.discard('profile')
        active.update(('slit_map_on', 'slit_map'))
    elif p["profile"] == "custom":
        active.add("weights")
    if p["datum"] == "manual":
        active.add("origin")
    active.update({"matrix": ("matrix", "degree", "bow"), "poly": ("poly",),
                   "xyz": ("xyz", "xyz_method")}.get(p["surface"], ()))
    if p["surface"] == "xyz" and p["xyz_method"] == "fit":
        active.add("degree")
    code = p["scheme"]
    if code != "0":
        active.update(("mode", "smooth", "z_limit"))
        if p["mode"] == "plane":
            active.update(("x_limit", "y_limit"))
    if code in ("2", "3", "4"):
        active.add("mirror_gain")
        spec = p.get("objective_matrix")
        custom_dm = False
        if spec is not None:
            values = np.asarray(spec["values"], dtype=float)
            custom_dm = values.shape[-1] == 46
            inputs["units"] = spec["units"]
            # Z1 不参与成像，③④ 也不使用 DM 列。
            columns = 46 if code == "4" else 30
            inputs["response"] = values[..., 1:, :columns]
        if code == "4":
            active.add("dm_rate")
            if not custom_dm:
                active.add("dm_gain")
    if code in ("3", "4"):
        active.update(("mirror_stroke", "mirror_rate", "mirror_reg"))
    inputs.update(("scan12c."+k, p.get(k)) for k in active)
    return inputs


def _same_inputs(a, b):
    return a.keys() == b.keys() and all(
        np.array_equal(v, b[k]) if isinstance(v, np.ndarray) or isinstance(b[k], np.ndarray)
        else v == b[k] for k, v in a.items())


def _planning_inputs(planned):
    if planned is None:
        return None
    # scan.run 在曝光网格重算 NCE、时刻及光学响应，复用规划只需静态五镜指令。
    keys = ("grid", "_signature", "model", "reference", "fields", "curves", "trajectory",
            "commands", "stage_commands", "image_etc")
    inputs = {k: planned[k] for k in keys if k in planned}
    if planned.get("etc") is not None:
        inputs["etc"] = SimpleNamespace(static=planned["etc"].static)
    return inputs


def _expose(config, planned, solver, *, progress, cancel):
    # 将实际选用的求解入口一并提交。进程内回调无法序列化时留在工作线程。
    if planned is None:
        data = solver(config, progress, cancel)
    else:
        data = solver(config, progress, cancel, planned=planned)
    # 签名失配时 scan.run 会重算，只有确实复用才省去原规划和散点树的回传。
    if planned is not None and data.plan["planning"] is planned:
        data.plan["planning"] = data.plan["model"] = None
    return data


def _full_exposure(config, planned, progress, cancel):
    if simulation_host.should_isolate(config, scanning=True):
        args = (config, _planning_inputs(planned), calculate)
        if _can_send(_expose, args):
            data = simulation_host.run(_expose, args, progress, cancel)
            plan = data.plan
            if plan["planning"] is None:
                plan["planning"] = planned
                plan["model"] = planned["model"]
                if "image_etc" in plan:
                    plan["image_etc"] = planned["image_etc"]
            else:
                _protect_scatter(plan)
            return data
    if planned is None:
        return calculate(config, progress, cancel)
    return calculate(config, progress, cancel, planned=planned)


def _local_exposure(config, point, progress, cancel):
    import litho.scanning.wafer_imaging as wafer_imaging
    if simulation_host.should_isolate(config):
        plan, index = point
        # 精算仅用曝光点阵和光学指令，不传规划点阵及面形树。
        keys = ("grid", "_signature", "valid", "pos", "nce", "weights", "weights_by_x",
                "etc", "commands", "time", "trajectory")
        args = (config, {k: plan[k] for k in keys if k in plan}, index)
        if _can_send(wafer_imaging.local, args):
            return simulation_host.run(wafer_imaging.local, args, progress, cancel)
    return wafer_imaging.local(config, *point, progress, cancel)


class Exposure(QThread):
    progress = Signal(float, str)

    def __init__(self, parent, config):
        super().__init__(parent)
        self.config = config
        self.point = None
        self.planned = None
        self.export_path = None
        self.stop = Event()
        self.data = None
        self.error = ""
        self.last = 0.
        # 主界面销毁嵌入页时可能绕过 QDialog.done。
        parent.destroyed.connect(self.shutdown)

    def shutdown(self):
        self.stop.set()
        self.wait()

    def report(self, fraction, message):
        now = monotonic()
        if now - self.last >= .06 or fraction >= 1:
            self.last = now
            self.progress.emit(float(fraction), str(message))

    def run(self):
        try:
            if self.stop.is_set():
                return
            if self.export_path:
                self.data.export(self.export_path, self.stop.is_set, self.report)
            elif self.point:
                self.data = _local_exposure(self.config, self.point, self.report, self.stop.is_set)
            else:
                self.data = _full_exposure(self.config, self.planned, self.report, self.stop.is_set)
        except InterruptedError:
            self.stop.set()
        except Exception as exc:
            self.error = str(exc).replace("曝光成像 扫描点数", "扫描点数") or type(exc).__name__


def number(value):
    return f"{value:.8g}" if np.isfinite(value) else "—"


COLORS = ("#def6ef", "#79ded2", "#13aaa9", "#197da2", "#213974")
MISSING = "#dbe4ed"
INK = "#153452"


def palette():
    stops = np.array([QColor(c).getRgb() for c in COLORS])
    return np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(stops)), channel)
                     for channel in stops.T], axis=1).astype(np.uint8)


LUT = palette()


# 键的顺序也是 CSV 列序。短标签和释义只用于界面。
METRICS = dict(cd="关键尺寸（CD）", ler="线边粗糙度（LER）", lwr="线宽粗糙度（LWR）",
               epe="边缘位置误差（EPE）", focus="平均离焦", effective_focus="等效离焦 (Z4)",
               blur="几何轴向虚化", motion="横向漂移 RMS", error="离焦量化误差",
               effective_blur="等效轴向虚化 (Z4)", effective_motion="等效横向波动 (Z2/Z3)")

_METRIC_TIPS = {
    "cd": "关键尺寸（CD，Critical Dimension）\n线条取各截面的平均线宽，圆点测中心直径。",
    "ler": "线边粗糙度（LER，Line Edge Roughness）\n衡量单侧边缘的位置起伏，两侧分别去除直线趋势后合并计算 3σ。",
    "lwr": "线宽粗糙度（LWR，Line Width Roughness）\n衡量两侧边缘间距的起伏，取两侧去趋势残差之差的 3σ。",
    "epe": "边缘位置误差（EPE，Edge Placement Error）\n取显影边缘相对目标边缘的最大绝对偏差。",
    "focus": "平均离焦（Mean Defocus）\n对过缝期间的离焦量按光强加权平均，含设定离焦与扫描倾斜。",
    "effective_focus": _FOCUS + "\n显示过缝期间的光强加权均值。",
    "blur": "几何轴向虚化（Axial Blur）\n过缝期间离焦量的加权标准差，未计入 Z4。",
    "motion": "横向漂移均方根（RMS，Root Mean Square）\n仅统计外加横向漂移相对加权均值的二维偏差。",
    "error": "离焦量化误差取各有效样本量化前后的最大绝对离焦偏差。逐狭缝精算时为 0。",
    "effective_blur": "等效轴向虚化（Effective Axial Blur）为等效离焦的光强加权标准差。\n" + _FOCUS,
    "effective_motion": "外加漂移叠加波前倾斜项 Z2/Z3 的等效位移后，\n计算相对加权均值的二维均方根偏差（RMS，Root Mean Square）。",
}


_MEASURED = ("cd", "ler", "lwr", "epe")
_DIRECTION_KEYS = {f"{d}_{key}": (d, key) for d in ("H", "V") for key in _MEASURED}


def _failure(reason):
    text = str(reason or "").strip()
    # 各点的峰比不同，按同一失效模式计数。选点和 CSV 仍保留原始原因。
    if text.startswith("SRAF 辅助区峰比"):
        return "SRAF 辅助区峰比超限"
    return text or "未提供原因"


def calculate(config, progress, cancel, planned=None):
    import litho.scanning.wafer_imaging as wafer_imaging
    plan = scan.run(config, lambda v, m: progress(.12*v, m), cancel,
                    grid="exposure", planned=planned)
    if cancel():
        raise InterruptedError
    result = wafer_imaging.run(config, plan, lambda v, m: progress(.12+.88*v, m), cancel)
    data = Results(plan, result)
    data.backend = _backend_text(config)
    return data


class Results:
    def __init__(self, plan, result):
        self.scheme_code = plan.get("settings", {}).get("scheme", "")
        self.scheme = scan.SCHEMES.get(self.scheme_code, "")
        self.backend = ""
        self.plan = plan
        self.fields = plan["fields"]
        self.inside = np.asarray(plan["valid"], bool)
        self.stats = result["stats"]
        self.note = result["note"]
        self.rcwa_report = result.get("rcwa_report", "")
        self.grid = {key: np.asarray(result[key]).reshape(self.inside.shape)
                     for key in (*METRICS, "reason", "valid", "sraf_peak") if key in result}
        if "reason" not in self.grid:
            self.grid["reason"] = np.full(self.inside.shape, "")
        for key in METRICS:
            if key not in self.grid:
                self.grid[key] = np.full(self.inside.shape, np.nan)

        self.directional = {}
        directions = result.get("directional") or {}
        for direction in ("H", "V"):
            raw = directions.get(direction)
            if raw and "valid" in raw:
                grid = {k: np.asarray(raw[k]).reshape(self.inside.shape)
                        for k in (*_MEASURED, "valid", "reason") if k in raw}
                if "reason" not in grid:
                    grid["reason"] = np.full(self.inside.shape, "")
                self.directional[direction] = grid
        self.total = int(self.inside.sum())
        self.measurable = {}
        self.failures = {}
        for name, grid in [("目标", self.grid), *self.directional.items()]:
            valid = grid["valid"] = np.asarray(grid["valid"], bool)
            self.measurable[name] = int(np.count_nonzero(self.inside & valid))
            missing = self.inside & ~valid
            self.failures[name] = Counter(map(_failure, grid["reason"][missing]))

    def values(self, key):
        direction, metric = _DIRECTION_KEYS.get(key, (None, key))
        grid = self.directional[direction] if direction else self.grid
        inside = self.inside
        if metric in _MEASURED:
            # 分向图只看本方向的判据。SRAF 超限原始读数仍供选点和导出诊断。
            inside = inside & grid["valid"]
        return np.where(inside, grid[metric], np.nan)

    def diagnosis(self, *, full=False):
        lines = []
        for name, count in self.measurable.items():
            scope = "目标" if name == "目标" else f"{name} 向"
            title = f"{scope}可测 {count}/{self.total}"
            reasons = self.failures[name].most_common()
            if name != "目标" and reasons == [("该方向无目标", self.total)]:
                lines.append(f"{name} 向 · 该方向无目标")
                continue
            if full:
                lines.append(f"{title}　失效 {self.total-count} 点")
                lines.extend(f"    {reason}　{n} 点" for reason, n in reasons)
            elif reasons:
                reason, n = reasons[0]
                more = f"（另 {len(reasons)-1} 类）" if len(reasons) > 1 else ""
                lines.append(f"{title}  ·  {reason} {n} 点{more}")
            else:
                lines.append(title)
        return "\n".join(lines)

    def nearest(self, field, x, y):
        d = (self.plan["x"][field]-x)**2 + (self.plan["y"][field]-y)**2
        return (field, *np.unravel_index(np.where(self.inside[field], d, np.inf).argmin(), d.shape))

    def export(self, path, cancel=None, progress=None):
        path = Path(path)
        # 取消或写入失败时保留原文件。
        temporary = NamedTemporaryFile(dir=path.parent, mode="w", newline="", encoding="utf-8-sig",
                                      delete=False)
        try:
            with temporary as file:
                self._write_csv(file, cancel, progress)
            if cancel and cancel():
                raise InterruptedError
            Path(temporary.name).replace(path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)

    def _write_csv(self, file, cancel, progress):
        _, height, width = self.inside.shape
        rows = csv.writer(file)
        peaks = self.grid.get("sraf_peak")
        rows.writerow(["场序", "扫描方向", "行", "列", "X_mm", "Y_mm", "片内", "测量有效",
                       "原因", *(k+"_nm" for k in METRICS), "离焦步长_nm", "方案编号", "补偿方案",
                       "曝光网格", "每场点数"] + (["sraf_peak"] if peaks is not None else []))
        for idx in np.ndindex(self.inside.shape):
            i, r, c = idx
            if r == c == 0:
                if cancel and cancel():
                    raise InterruptedError
                if progress:
                    progress(i/len(self.fields), f"正在导出 CSV · 第 {i+1} / {len(self.fields)} 场")
            inside = self.inside[idx]
            vals = [self.grid[k][idx] for k in METRICS]
            rows.writerow([i+1, "+Y" if self.fields[i].sign > 0 else "-Y", r+1, c+1,
                           self.plan["x"][idx], self.plan["y"][idx], int(inside),
                           int(inside and self.grid["valid"][idx]),
                           self.grid["reason"][idx] if inside else "片外",
                           *(v if inside and np.isfinite(v) else "" for v in vals), self.stats["step"],
                           self.scheme_code, self.scheme, f"{width}×{height}", width*height]
                          + ([peaks[idx] if inside else ""] if peaks is not None else []))


class Map(Q.QWidget):
    picked = Signal(int, float, float)

    def __init__(self, detail=False):
        super().__init__()
        self.detail = detail
        self.data = None
        self.index = (0, 0, 0)
        self.setMinimumSize(200 if detail else 320, 240)
        self.setCursor(Qt.PointingHandCursor)

    def render_data(self, data, key, average, shared=None):
        if self.data is not data:
            self.data = data
            self._layers = {}
            self._geometry = None
            self._current = None
        layer = (key, average and not self.detail)
        if layer == self._current:
            return
        if layer not in self._layers:
            # 仅缓存当前曝光快照的显示图层。逐点地图与场内图共用只读场图。
            if shared is not None and shared.data is data and shared._current == layer:
                self._layers[layer] = shared._layers[layer]
            else:
                self._layers[layer] = self._build_layer(data, *layer)
        self.images, self.low, self.high = self._layers[layer]
        self._current = layer
        self.update()

    @staticmethod
    def _build_layer(data, key, average):
        values = data.values(key)
        if average:
            count = np.isfinite(values).sum(axis=(1, 2), keepdims=True)
            values = np.nansum(values, axis=(1, 2), keepdims=True) / np.where(count, count, np.nan)
        valid = np.isfinite(values)
        images = []
        low = high = np.nan
        if valid.any():
            low, high = values[valid].min(), values[valid].max()
        scale = np.full(values.shape, 127.)
        if high > low:
            scale[valid] = 255*(values[valid]-low)/(high-low)
        rgba = LUT[scale.astype(np.uint8)]
        rgba[~valid] = QColor(MISSING).getRgb()
        if values.shape[1:] == data.inside.shape[1:]:
            rgba[~data.inside] = (245, 249, 251, 255)
        for a in rgba:
            pixels = np.ascontiguousarray(a[::-1])
            h, w = pixels.shape[:2]
            images.append(QImage(pixels.data, w, h, 4*w, QImage.Format_RGBA8888).copy())
        return images, low, high

    def bounds(self):
        if self.detail:
            s = min((self.width()-8)/26, (self.height()-8)/33)
            w, h = 26*s, 33*s
        else:
            w = h = min(self.width()-10, self.height()-64)
        return QRectF((self.width()-w)/2, (self.height()-h-(0 if self.detail else 54))/2, w, h)

    def field_rect(self, i):
        return self.bounds() if self.detail else self._field_rects()[i]

    def _field_rects(self):
        size = self.size()
        if self._geometry != size:
            box = self.bounds()
            s = box.width()/300
            x, y = box.center().x(), box.center().y()
            self._rects = [QRectF(x+(f.x-13)*s, y-(f.y+16.5)*s, 26*s, 33*s)
                           for f in self.data.fields]
            self._geometry = size
        return self._rects

    def select_index(self, idx):
        old = self.index
        self.index = idx
        if self.detail:
            if old != idx:
                self.update()
        elif old[0] != idx[0]:
            for i in (old[0], idx[0]):
                if i < len(self.images):
                    self.update(self.field_rect(i).adjusted(-2, -2, 2, 2).toAlignedRect())

    def mousePressEvent(self, event):
        if self.data is None or event.button() != Qt.LeftButton:
            return
        pt = event.position()
        rects = self._field_rects() if not self.detail else None
        indices = [self.index[0]] if self.detail else reversed(range(len(self.images)))
        for i in indices:
            rect = self.bounds() if self.detail else rects[i]
            if rect.contains(pt):
                f = self.data.fields[i]
                x = f.x + 26*(pt.x()-rect.center().x())/rect.width()
                y = f.y - 33*(pt.y()-rect.center().y())/rect.height()
                if x*x+y*y <= 150**2 and self.data.inside[i].any():
                    self.picked.emit(i, x, y)
                return

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            box = self.bounds()
            p.setPen(QColor("#bdd4e0"))
            p.setBrush(QColor("#f0f7fa"))
            if self.detail:
                p.drawRect(box)
            else:
                p.drawEllipse(box)
            if self.data is None:
                p.setPen(QColor(INK))
                p.drawText(box, Qt.AlignCenter, "选择曝光场" if self.detail else "运行曝光后显示晶圆地图")
                return
            i, r, c = self.index
            if not self.detail:
                from PySide6.QtGui import QPainterPath
                path = QPainterPath()
                path.addEllipse(box)
                p.setClipPath(path)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#ffffff"), .7))
            dirty = QRectF(event.rect()).adjusted(-2, -2, 2, 2)
            fields = [(i, box)] if self.detail else enumerate(self._field_rects())
            for j, rect in fields:
                if not dirty.intersects(rect):
                    continue
                p.drawImage(rect, self.images[j])
                p.drawRect(rect)
            rect = self.field_rect(i)
            p.setPen(QPen(QColor("#ef7c24"), 2.5))
            if self.detail:
                _, rows, cols = self.data.inside.shape
                x = rect.left() + (c+.5)*rect.width()/cols
                y = rect.bottom() - (r+.5)*rect.height()/rows
                p.drawEllipse(QPointF(x, y), 6, 6)
                return
            p.drawRect(rect.adjusted(1, 1, -1, -1))
            p.setClipping(False)
            legend = QRectF(box.left(), box.bottom()+12, box.width(), 10)
            gradient = QLinearGradient(legend.topLeft(), legend.topRight())
            for j, color in enumerate(COLORS):
                gradient.setColorAt(j/(len(COLORS)-1), QColor(color))
            if self.high > self.low:
                p.fillRect(legend, gradient)
            else:
                p.fillRect(legend, QColor(COLORS[2] if np.isfinite(self.low) else MISSING))
            p.setPen(QColor(INK))
            label = legend.adjusted(0, 14, 0, 28)
            if not np.isfinite(self.low):
                p.drawText(label, Qt.AlignCenter, "全片无可用数值  ·  灰色为缺测")
                return
            p.drawText(label, Qt.AlignLeft, number(self.low))
            p.drawText(label, Qt.AlignRight, number(self.high))
            p.drawText(label, Qt.AlignCenter, "nm   ·   灰色为缺测")
        finally:
            p.end()


STYLE = """
QDialog { background: #f2f7fa; }
QWidget { font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif; color: #153452; font-size: 13px; }
QGroupBox { background: white; border: 1px solid #d2e2ed; border-radius: 8px;
            margin-top: 12px; padding-top: 12px; font-weight: bold; }
QGroupBox::title { left: 12px; top: 3px; }
QPushButton, QComboBox, QDoubleSpinBox { background: white; padding: 6px 10px;
            border: 1px solid #b9d1df; border-radius: 5px; }
QPushButton:hover { border-color: #078e94; }
QPushButton#run { background: #007e84; color: white; font-weight: bold; }
QPushButton:disabled, QPushButton#run:disabled, QComboBox:disabled { color: #8399aa; background: #e7eff4; }
QProgressBar { border: none; background: #dceaf0; border-radius: 4px; }
QProgressBar::chunk { background: #09a5a7; border-radius: 4px; }
"""


class Editor(Q.QDialog):
    request_plan = Signal()

    def __init__(self, parent, c, *, embedded=False):
        super().__init__(parent)
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        self.log = None
        self.planned = None
        self.embedded = embedded
        # The main window synchronizes the live inputs on tab activation.
        # config() detaches them before any exposure or export can use them.
        self.base = dict(c) if embedded else snapshot(c)
        self.result_config = self.job = self.data = None
        self.map_config = self.map_inputs = None
        self.local_metrics = None
        self.stale = False
        self.closing = False
        self.setWindowTitle("计算光刻研究工具 · 全片曝光结果")
        self.setStyleSheet(STYLE)
        self.resize(1100, 730)
        root = Q.QVBoxLayout(self)
        header = Q.QHBoxLayout()
        root.addLayout(header)
        title = Q.QLabel("全片曝光")
        title.setStyleSheet("font-size:20px; font-weight:bold")
        header.addWidget(title)
        self.summary = Q.QLabel()
        self.summary.setToolTip("若已在「曝光成像」页运行扫焦，请将选定剂量手动填入「焦面与剂量」，"
                                "返回晶圆页重新运行曝光。")
        header.addWidget(self.summary, 1)
        self.precision = Q.QLabel()
        header.addWidget(self.precision)
        self.run_btn = Q.QPushButton("运行曝光")
        self.run_btn.setObjectName("run")
        self.cancel_btn = Q.QPushButton("停止计算")
        self.step = Q.QDoubleSpinBox()
        self.step.setDecimals(4)
        self.step.setRange(0, 10000)
        self.step.setSingleStep(.1)
        self.step.setSuffix(" nm")
        self.step.setValue(c.get("scan12c", {}).get("focus_step", .1))
        self.step.setToolTip("0 为逐点精算，耗时可能很长。非零时按离焦步长量化复用成像。")
        header.addWidget(Q.QLabel("离焦步长"))
        header.addWidget(self.step)
        header.addWidget(self.run_btn)
        header.addWidget(self.cancel_btn)
        planning = Q.QHBoxLayout()
        root.addLayout(planning)
        self.scheme = Q.QLabel()
        self.scheme.setWordWrap(True)
        self.scheme.setStyleSheet("font-weight:bold; color:#007e84")
        planning.addWidget(self.scheme, 1)
        self.grids = Q.QLabel("曝光每场 13×19，共 247 点   ·   规划与 MA/MSD 默认 17×65")
        self.grids.setToolTip("单点过缝期间按光强加权。\nMA（Moving Average）加权均值。\n"
                              "MSD（Moving Standard Deviation）加权标准差。")
        planning.addWidget(self.grids)
        self.plan_btn = Q.QPushButton("设置扫描方案")
        self.plan_btn.clicked.connect(self.open_plan)
        planning.addWidget(self.plan_btn)
        self.step_hint = Q.QLabel("动态波前下建议离焦步长 0，避免量化误差")
        self.step_hint.setStyleSheet("color:#96500b")
        hints = Q.QHBoxLayout()
        root.addLayout(hints)
        self.matrix_info = Q.QLabel()
        self.matrix_info.setWordWrap(True)
        self.matrix_info.setToolTip("曝光轨迹补偿（ETC）\n方案③至⑤在双台调焦调平之外，还用物镜灵敏度矩阵计算调镜指令。")
        hints.addWidget(self.matrix_info, 1)
        hints.addWidget(self.step_hint)
        history = Q.QHBoxLayout()
        root.addLayout(history)
        self.stale_hint = Q.QLabel()
        self.stale_hint.setStyleSheet("color:#96500b; font-weight:bold")
        self.stale_hint.setWordWrap(True)
        history.addWidget(self.stale_hint, 1)
        self.history_exact = Q.QPushButton("按历史方案精算选点")
        self.history_csv = Q.QPushButton("导出历史 CSV")
        self.history_exact.clicked.connect(lambda: self.start(True))
        self.history_csv.clicked.connect(self.export)
        history.addWidget(self.history_exact)
        history.addWidget(self.history_csv)
        body = Q.QHBoxLayout()
        root.addLayout(body, 1)

        def panel(title, stretch):
            box = Q.QGroupBox(title)
            body.addWidget(box, stretch)
            return Q.QVBoxLayout(box)

        left = panel("晶圆地图   /   Ø 300 mm", 5)
        mid = panel("场内分布   /   26 × 33 mm", 3)
        right = panel("采样点读数   /   nm", 3)
        bar = Q.QHBoxLayout()
        left.addLayout(bar)
        self.metric_box = Q.QComboBox()
        for k, name in METRICS.items():
            self.metric_box.addItem(name, k)
            self.metric_box.setItemData(self.metric_box.count()-1, _METRIC_TIPS[k], Qt.ToolTipRole)
        for key, (direction, metric) in _DIRECTION_KEYS.items():
            self.metric_box.addItem(f"{direction} 向 · {METRICS[metric]}", key)
            tip = f"{direction} 向独立计量，只用于诊断，原目标判据和 CSV 保持不变。\n" + _METRIC_TIPS[metric]
            self.metric_box.setItemData(self.metric_box.count()-1, tip, Qt.ToolTipRole)
            self.metric_box.model().item(self.metric_box.count()-1).setEnabled(False)
        self.view = Q.QComboBox()
        self.view.addItems(["逐点地图", "场均值"])
        bar.addWidget(self.metric_box, 1)
        bar.addWidget(self.view)
        self.diagnosis = Q.QLabel()
        self.diagnosis.setTextFormat(Qt.PlainText)
        self.diagnosis.setWordWrap(True)
        self.diagnosis.hide()
        left.addWidget(self.diagnosis)
        self.wafer = Map()
        left.addWidget(self.wafer, 1)
        actions = Q.QHBoxLayout()
        left.addLayout(actions)
        actions.addWidget(Q.QLabel("+Y 向上，+X 向右"), 1)
        self.diagnose_btn = Q.QPushButton("计量诊断…")
        self.diagnose_btn.setToolTip("按片内采样点查看目标和各方向的失效原因统计与排查建议")
        self.diagnose_btn.clicked.connect(self.open_diagnosis)
        actions.addWidget(self.diagnose_btn)
        self.dose_btn = Q.QPushButton("焦面与剂量")
        self.dose_btn.setToolTip("前往「曝光成像」检查固定剂量与焦面，不自动改动配置")
        self.dose_btn.clicked.connect(self.open_dose)
        self.dose_btn.setVisible(embedded)
        actions.addWidget(self.dose_btn)
        self.field = Q.QComboBox()
        self.detail = Map(True)
        mid.addWidget(self.field)
        mid.addWidget(self.detail, 1)
        self.range_label = Q.QLabel("点击场内位置选择最近的片内采样点")
        self.range_label.setAlignment(Qt.AlignCenter)
        self.range_label.setToolTip("场内图按全片逐点范围着色，点击场内位置选点。")
        mid.addWidget(self.range_label)
        self.position = Q.QLabel("尚未选点")
        self.position.setWordWrap(True)
        right.addWidget(self.position)
        grid = Q.QGridLayout()
        right.addLayout(grid)
        self.labels = {}
        self.measure_title = Q.QLabel("目标计量")
        grid.addWidget(self.measure_title, 0, 0)
        grid.addWidget(Q.QLabel("地图"), 0, 1)
        grid.addWidget(Q.QLabel("精算"), 0, 2)
        for row, (key, name) in enumerate(METRICS.items(), 1):
            label = Q.QLabel(key.upper() if key in _MEASURED else name)
            label.setToolTip(_METRIC_TIPS[key])
            grid.addWidget(label, row, 0)
            for col in (1, 2):
                label = Q.QLabel("—")
                label.setToolTip(_METRIC_TIPS[key])
                label.setStyleSheet("color:#007e84; font-weight:bold")
                grid.addWidget(label, row, col)
                self.labels[key, col] = label
        self.reason = Q.QLabel()
        self.reason.setWordWrap(True)
        right.addWidget(self.reason)
        self.exact = Q.QPushButton("逐狭缝精算选点")
        right.addWidget(self.exact)
        self.previews = []
        pair = Q.QHBoxLayout()
        right.addLayout(pair)
        for title in ("空间像", "显影结果"):
            col = Q.QVBoxLayout()
            pair.addLayout(col)
            label = Q.QLabel("—")
            label.setFixedSize(100, 100)
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("background:#eef5f8")
            self.previews.append(label)
            col.addWidget(label, alignment=Qt.AlignCenter)
            caption = Q.QLabel(title)
            caption.setAlignment(Qt.AlignCenter)
            col.addWidget(caption)
        right.addStretch()
        self.info = Q.QLabel("从扫描设置读取布局、面形及补偿轨迹。离焦步长设为 0 时全片精算，耗时较长。")
        self.info.setWordWrap(True)
        root.addWidget(self.info)
        self.progress = Q.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(7)
        self.progress.setRange(0, 1000)
        root.addWidget(self.progress)
        footer = Q.QHBoxLayout()
        root.addLayout(footer)
        self.status = Q.QLabel("就绪")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.csv = Q.QPushButton("导出 CSV")
        self.save = Q.QPushButton("应用设置")
        self.close_btn = Q.QPushButton("关闭")
        for button in (self.csv, self.save, self.close_btn):
            footer.addWidget(button)
        for button in self.findChildren(Q.QPushButton):
            button.setAutoDefault(False)
        self.run_btn.clicked.connect(lambda: self.start(False))
        self.exact.clicked.connect(lambda: self.start(True))
        self.cancel_btn.clicked.connect(self.stop)
        self.csv.clicked.connect(self.export)
        self.save.clicked.connect(self.accept)
        self.close_btn.clicked.connect(self.reject)
        self.field.currentIndexChanged.connect(self.jump)
        self.metric_box.currentIndexChanged.connect(self.refresh)
        self.refresh()
        self.view.currentIndexChanged.connect(self.refresh_wafer)
        self.wafer.picked.connect(self.select)
        self.detail.picked.connect(self.select)
        self.step.valueChanged.connect(self.settings_changed)
        self.settings_changed()

    def reject(self):
        if self.isWindow():
            super().reject()

    def embed(self, log):
        self.embedded = True
        self.plan_btn.setText("返回规划页设置")
        self.dose_btn.setVisible(hasattr(self.window(), "nav"))
        self.log = log
        if self.isWindow():
            self.setWindowFlags(Qt.WindowType.Widget)
        self.save.hide()
        self.close_btn.hide()
        return self

    def open_dose(self):
        # 经主窗口导航切页，沿用其扫描设置同步和任务互斥。
        window = self.window()
        if self.job or not hasattr(window, "nav") or not hasattr(window, "settings"):
            return
        window.nav.setCurrentIndex(0)
        if window.nav.currentIndex() == 0:
            window.settings.expand(1)
            window.settings.items["dose"].setFocus()

    def open_diagnosis(self):
        if self.data is None:
            return
        data = self.data
        dose = (self.map_config or self.base).get("dose", 40)
        lines = [f"本图固定剂量 {dose:g} mJ/cm²  ·  仅统计片内点", data.diagnosis(full=True),
                 "每个点在每组中只计一次。目标依原判据汇总，记录首个失效原因。"
                 "H、V 分别计数，不能相加。可测只表示能提取指标，不代表工艺合格。",
                 "灰色与「—」表示缺测，不按零值参与场均值。圆点等目标可测 CD，但不报告线粗糙度。"]
        if not data.directional:
            lines.append("该结果没有分向地图，可逐狭缝精算选点，查看 H、V 计量。")
        reasons = set().union(*data.failures.values())
        if reasons:
            lines.append("先在场内选点，点击「逐狭缝精算选点」，对照空间像和显影结果。")
            if any("偏离" in r for r in reasons):
                lines.append("开口偏离时，核对显影边缘是否跨过目标中心，检查版图位置和横向漂移。")
            if any("未曝光" in r or "断线" in r for r in reasons):
                lines.append("断线或未曝光时，检查目标截面能否达到显影阈值，并比较不同剂量与焦面的结果。")
            if any("SRAF" in r for r in reasons):
                lines.append("辅助区峰比超限时，复核辅助条的位置和尺寸。保留的原始读数不计入地图。")
            if any("无目标" in r for r in reasons):
                lines.append("该方向无目标时，核对版图包含的线条方向和计量目标。")
        lines.append("扫描使用固定剂量，不随「曝光成像」页自动搜索。可在「焦面与剂量」设置范围，"
                     "运行扫焦查看工艺窗口，手动填入选定的剂量和中心离焦，再返回此页运行曝光。")
        Q.QMessageBox.information(self, "全片计量诊断", "\n\n".join(lines))

    def open_plan(self):
        if self.embedded:
            self.request_plan.emit()
            return
        import litho.ui.scanning.scan_ui as scan_ui
        # 规划编辑器在入口自行取得独立快照。
        config = scan_ui.edit(self, self._with_step())
        if config is not None:
            self.base = config
            self.settings_changed()

    def _matches_map(self, params):
        # 允许单独切换方案。分别按历史和当前方案比较，避免切换后
        # 隐藏原方案使用的矩阵，或漏掉新启用的 DM 列、增益等变化。
        original = self.data.scheme_code
        step = self.step.value()
        previous = dict(params, scheme=original)
        if not _same_inputs(self.map_inputs, _exposure_inputs(self.base, previous, step)):
            return False
        if original == params["scheme"]:
            return True
        saved = dict(self.data.plan["settings"], scheme=params["scheme"])
        return _same_inputs(_exposure_inputs(self.map_config, saved, step),
                            _exposure_inputs(self.base, params, step))

    def update_scheme(self):
        history = False
        if self.job:
            action = "正在导出" if self.job.export_path else "正在精算" if self.job.point else "正在运行"
            code = self.job.scheme_code
            c = self.job.config
            params = c.get("scan12c", {})
            self.scheme.setText(f"{action}方案 · {scan.SCHEMES[code]}")
        else:
            c = self.base
            try:
                params = scan.options(self.base)
                code = params["scheme"]
                if self.planned is not None and not _matches_plan(c, params, self.planned):
                    self.planned = None
                self.scheme.setText("当前方案 · " + scan.SCHEMES[code])
            except ValueError as exc:
                code = None
                self.planned = None
                params = {}
                self.scheme.setText(f"请检查规划设置 · {exc}")
            self.stale = self.data is not None and (
                code is None or self.map_inputs is None or
                not self._matches_map(params))
            history = self.data is not None and not self.stale and code != self.data.scheme_code
            # 跨越物镜启停边界时，将操作放在历史矩阵来源旁，避免误认当前方案。
            self.history_actions = history and ((code in ("2", "3", "4")) !=
                                                (self.data.scheme_code in ("2", "3", "4")))
            if self.stale:
                self._clear_local()
                self.stale_hint.setText("配置已变更，历史地图仅供查看。请重新运行曝光后再精算或导出。")
            elif history:
                origin = "未启用物镜补偿"
                if self.data.scheme_code in ("2", "3", "4"):
                    origin = _matrix_origin(self.map_config, self.map_config["scan12c"].get("objective_matrix"))
                self.stale_hint.setText(f"历史地图 · {self.data.scheme} · {origin}　精算和导出使用历史配置。")
            self.stale_hint.setVisible(self.stale or history)
        self.precision.setText(_precision_text(c, code))
        if not self.job and self.data is not None and not self.stale and not history:
            self.precision.setToolTip(self.info.toolTip())
        else:
            self.precision.setToolTip(_precision_report(c, code, params.get("objective_matrix")))
        if code in ("2", "3", "4"):
            source = _matrix_origin(c, params.get("objective_matrix"))
            self.matrix_info.setText(f"物镜矩阵 · {source}　到规划页「狭缝与 ETC」编辑")
        else:
            self.matrix_info.clear()
        self.matrix_info.setVisible(code in ("2", "3", "4"))
        self.step_hint.setVisible(code in ("3", "4"))

        extent = params.get("extent", "96")
        layout = {"96": "96 场 A", "shift": "96 场 B", "single": "单场",
                  "87": "87 场", "custom": "导入布局"}.get(extent, extent)
        self.summary.setText(f"{layout}  ·  固定剂量 {c.get('dose', 40):g} mJ/cm²  ·  焦面 {c.get('focus', 0):g} nm\n"
                             "扫描剂量不随「曝光成像」页自动搜索。")

    def settings_changed(self):
        self.update_scheme()
        self.controls()

    def _with_step(self):
        params = dict(self.base.get("scan12c", {}), focus_step=self.step.value())
        return dict(self.base, scan12c=params)

    def config(self):
        return snapshot(self._with_step())

    def controls(self):
        idle = self.job is None
        self.plan_btn.setEnabled(idle)
        self.dose_btn.setEnabled(idle and hasattr(self.window(), "nav"))
        self.diagnose_btn.setEnabled(idle and self.data is not None)
        self.run_btn.setEnabled(idle)
        self.save.setEnabled(idle)
        self.step.setEnabled(idle)
        self.cancel_btn.setText("停止导出" if self.job and self.job.export_path else "停止计算")
        self.cancel_btn.setEnabled(not idle)
        for w in (self.field, self.wafer, self.detail):
            w.setEnabled(idle and self.data is not None)
        ready = idle and self.data is not None and not self.stale
        for w in (self.csv, self.exact):
            w.setVisible(not self.history_actions)
            w.setEnabled(ready and not self.history_actions)
        for w in (self.history_csv, self.history_exact):
            w.setVisible(self.history_actions)
            w.setEnabled(ready and self.history_actions)

    def _map_ready(self):
        if self.job is not None or self.data is None:
            return False
        self.update_scheme()
        self.controls()
        return not self.stale

    def start(self, local, export_path=None):
        if self.job is not None:
            return
        if local or export_path:
            if not self._map_ready():
                return
            # 旧图操作始终使用产生该图的独立配置，避免重复校验大矩阵。
            config = self.map_config
            code = self.data.scheme_code
        else:
            current = self._with_step()
            try:
                params = scan.options(current)
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            config = snapshot(current)
            # options 会规范化部分标量，透传的嵌套值须指向任务快照。
            for key, value in current["scan12c"].items():
                if params.get(key) is value:
                    params[key] = config["scan12c"][key]
            code = params["scheme"]
        self.progress.setValue(0)
        self.job = Exposure(self, config)
        self.job.scheme_code = code
        if export_path:
            self.status.setText("正在导出 CSV…")
            self.job.export_path = export_path
            self.job.data = self.data
        elif local:
            self.status.setText("正在精算…")
            idx = int(np.ravel_multi_index(self.detail.index, self.data.inside.shape))
            self.job.point = (self.data.plan, idx)
        else:
            self.job.inputs = _exposure_inputs(config, params, self.step.value())
            if self.planned is not None and not _matches_plan(config, params, self.planned):
                self.planned = None
            self.job.planned = self.planned
            # 直接从晶圆页启动时也保留上次已完成的规划。仅改离焦步长无需重建 ETC 焦面表。
            if self.job.planned is None and self.data is not None:
                previous = self.data.plan.get("planning")
                if previous is not None and _matches_plan(config, params, previous):
                    self.job.planned = previous
            self.status.setText("复用规划，按当前光学配置曝光…" if self.job.planned is not None else "正在规划扫描…")
        self.update_scheme()
        self.job.progress.connect(self.report)
        self.job.finished.connect(self.finish)
        self.controls()
        if self.log:
            self.log("晶圆曝光 · "+self.status.text())
            if not export_path:
                self.log(f"晶圆曝光 · {scan.SCHEMES[code]} · {self.precision.text()}")
        self.job.start()

    def report(self, v, msg):
        if self.job and not self.job.stop.is_set():
            self.progress.setValue(round(1000*v))
            self.status.setText(msg)
            if self.log:
                self.log(f"晶圆曝光 {v:.0%} · {msg}")

    def stop(self):
        if self.job:
            self.job.stop.set()
            self.cancel_btn.setEnabled(False)
            self.status.setText("正在取消，请稍候…")

    def finish(self):
        job = self.job
        job.wait()
        self.job = None
        job.deleteLater()
        if self.closing:
            self.reject()
            return
        if job.stop.is_set() or job.error:
            failure = "导出失败" if job.export_path else "计算失败"
            self.status.setText("已取消" if job.stop.is_set() else f"{failure} · {job.error}")
            self.progress.setValue(0)
        elif job.export_path:
            self.status.setText(f"已导出全片逐点结果 · {job.export_path}")
            self.progress.setValue(1000)
        elif not job.point:
            self.map_config = job.config
            self.map_inputs = job.inputs
            self.show_result(job.data)
            self.progress.setValue(1000)
        self.update_scheme()
        if job.point and not job.stop.is_set() and not job.error:
            if self.stale or job.point[1] != np.ravel_multi_index(self.detail.index, self.data.inside.shape):
                self.status.setText("配置或选点已变更，原精算结果已作废。")
                self.progress.setValue(0)
            else:
                self.show_local(job.data)
                self.progress.setValue(1000)
        self.controls()
        if self.log:
            self.log("晶圆曝光 · "+self.status.text())

    def done(self, code):
        if self.job:
            self.closing = True
            self.stop()
            return
        if code == Q.QDialog.Accepted:
            self.result_config = self.config()
        super().done(code)


    def show_result(self, data):
        self.data = data
        self._clear_local()
        self.metric_box.blockSignals(True)
        for key, (direction, metric) in _DIRECTION_KEYS.items():
            index = self.metric_box.findData(key)
            available = metric in data.directional.get(direction, {})
            self.metric_box.model().item(index).setEnabled(available)
            if not available and self.metric_box.currentIndex() == index:
                self.metric_box.setCurrentIndex(self.metric_box.findData(metric))
        self.metric_box.blockSignals(False)
        self.diagnosis.setText(data.diagnosis())
        self.diagnosis.setToolTip(data.diagnosis(full=True))
        color = "#96500b" if data.measurable["目标"] < data.total else "#007478"
        self.diagnosis.setStyleSheet(f"color:{color}; font-weight:bold")
        self.diagnosis.show()
        self.diagnose_btn.setEnabled(self.job is None)
        self.field.blockSignals(True)
        self.field.clear()
        for i, f in enumerate(data.fields):
            self.field.addItem(f"第 {i+1} 场   {'↑' if f.sign > 0 else '↓'}   ({f.x:g}, {f.y:g}) mm")
            if not data.inside[i].any():
                self.field.model().item(i).setEnabled(False)
        self.field.blockSignals(False)
        self.refresh(update_point=False)
        fields = np.flatnonzero(data.inside.any(axis=(1, 2)))
        if fields.size:
            self.jump(int(fields[0]))
        stats = data.stats
        weights = data.plan.get("weights", [])
        n = len(weights)
        live = np.count_nonzero(weights)
        p = data.plan.get("settings", {})
        parts = f"{p['samples']} 区 × {p['sub']} 次" if p.get('sub', 1) > 1 else ""
        counts = [f"狭缝积分 {n} 点"] if n else []
        if parts:
            counts.append(parts)
        if p.get('slit_map_on') and data.plan.get('weights_by_x') is not None:
            lit = np.count_nonzero(data.plan['weights_by_x'], axis=1)
            span = str(lit.min()) if lit.min()==lit.max() else f"{lit.min()}–{lit.max()}"
            counts.append(f"逐列 {span} 点有光")
        elif live != n:
            counts.append(f"{live} 点有光")
        sampling = ' · '.join(counts)+' · ' if counts else ''
        dose = (self.map_config or self.base).get("dose", 40)
        self.info.setText(f"{sampling}地图方案 · {data.scheme}   ·   {len(data.fields)} 场   ·   本图剂量 {dose:g} mJ/cm²   ·   "
                          f"目标可测 {data.measurable['目标']}/{data.total} 点   ·   "
                          f"独立显影 {stats['unique']} 次   ·   光学计算 {stats['images']} 次   ·   "
                          f"步长 {stats['step']:g} nm   ·   最大离焦偏差 {number(stats['max_error'])} nm")
        report = _precision_report(self.map_config or self.base, data.scheme_code, p.get("objective_matrix"),
                                   data.plan, data.backend)
        if data.rcwa_report:
            report += "\n晶圆曝光 · " + data.rcwa_report
        self.info.setToolTip(report + "\n" + data.note)
        if self.log:
            self.log("晶圆曝光 · 地图方案 · " + data.scheme + " · " + report)
        etc = data.plan.get("image_etc")
        outcome = f" · 成像质量 ETC · {_etc_summary(etc)}" if etc else ""
        if stats.get("sraf_unsafe"):
            outcome += f" · SRAF 超限 {stats['sraf_unsafe']} 点"
        if not data.measurable["目标"]:
            self.status.setText(f"曝光完成{outcome}。目标无有效计量，CD、LER、LWR 和 EPE 地图缺测。"
                                "请精算选点检查显影，或打开「计量诊断」查看原因。")
        else:
            self.status.setText(f"曝光完成{outcome}，点击晶圆地图查看场内分布。")

    def refresh_wafer(self):
        if self.data is None:
            return
        self.wafer.render_data(self.data, self.metric_box.currentData(),
                               bool(self.view.currentIndex()), shared=self.detail)

    def refresh(self, *, update_point=True):
        self.metric_box.setToolTip(self.metric_box.currentData(Qt.ToolTipRole))
        if self.data is None:
            return
        key = self.metric_box.currentData()
        direction, metric = _DIRECTION_KEYS.get(key, ("目标", key))
        if direction != "目标" and metric not in self.data.directional.get(direction, {}):
            self.metric_box.setCurrentIndex(self.metric_box.findData(metric))
            return
        self.detail.render_data(self.data, key, False)
        self.refresh_wafer()
        if np.isfinite(self.detail.low):
            text = f"逐点色标 · nm\n{number(self.detail.low)}  —  {number(self.detail.high)}"
        elif metric in _MEASURED:
            msg = "无有效计量" if not self.data.measurable[direction] else "有效点未报告此指标"
            text = f"{direction} · {metric.upper()} 缺测\n{msg}"
        else:
            text = f"{METRICS[metric]}\n无可用数值"
        self.range_label.setText(text)
        if update_point:
            self._read_point()

    def jump(self, i):
        if i >= 0:
            f = self.data.fields[i]
            self.select(i, f.x, f.y)

    def select(self, i, x, y):
        idx = self.data.nearest(i, x, y)
        self.field.blockSignals(True)
        self.field.setCurrentIndex(i)
        self.field.blockSignals(False)
        for widget in (self.wafer, self.detail):
            widget.select_index(idx)
        plan = self.data.plan
        self.position.setText(f"第 {i+1} 场   /   行 {idx[1]+1}   列 {idx[2]+1}\n"
                              f"X {plan['x'][idx]:.3f}    Y {plan['y'][idx]:.3f} mm")
        self._clear_local()
        self._read_point()
        self.status.setText("点击场内位置可切换采样点，精算结果仅用于对比。")

    def _read_point(self):
        idx = self.detail.index
        direction, _ = _DIRECTION_KEYS.get(self.metric_box.currentData(), (None, None))
        grid = self.data.directional[direction] if direction else self.data.grid
        self.measure_title.setText(f"{direction} 向计量" if direction else "目标计量")
        for k in METRICS:
            source = grid if k in _MEASURED else self.data.grid
            self.labels[k, 1].setText(number(source[k][idx]) if k in source else "—")
            if self.local_metrics is not None:
                local = self.local_metrics
                if direction and k in _MEASURED:
                    local = local["metrics"].get(direction, {})
                self.labels[k, 2].setText(number(local.get(k, np.nan)))
        msg = str(grid["reason"][idx] or "")
        msg = msg or ("测量有效" if grid["valid"][idx] else "测量无效")
        if "sraf_peak" in self.data.grid and grid["valid"][idx]:
            msg += " · SRAF 辅助区峰比 " + number(self.data.grid["sraf_peak"][idx])
        self.reason.setText(f"地图 · {direction or '目标'}  {msg}")

    def _clear_local(self):
        self.local_metrics = None
        self.reason.setToolTip("")
        for k in METRICS:
            self.labels[k, 2].setText("—")
        for label in self.previews:
            label.setText("—")

    def show_local(self, result):
        from PySide6.QtGui import QPixmap
        # 保留选点读数以便切换方向，不持有大幅空间像或显影数组。
        self.local_metrics = {k: result[k] for k in METRICS if k in result}
        self.local_metrics["metrics"] = result.get("metrics") or {}
        self._read_point()
        for label, values in zip(self.previews, (result["image"], result["developed"]["resist"])):
            peak = max(float(np.max(values)), 1.)
            pixels = np.ascontiguousarray(np.clip(values/peak, 0, 1)*255, np.uint8)
            h, w = pixels.shape
            img = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format_Grayscale8)
            label.setPixmap(QPixmap.fromImage(img).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        msg = result["reason"] or ("测量有效" if result["valid"] else "测量无效")
        if "sraf_peak" in result and result["valid"]:
            msg += " · SRAF 辅助区峰比 " + number(result["sraf_peak"])
        details = []
        for direction in ("H", "V"):
            item = self.local_metrics["metrics"].get(direction)
            if item:
                detail = "可测" if item.get("valid") else _failure(item.get("reason"))
                msg += f" · {direction} {detail}"
                values = "  ".join(f"{k.upper()} {number(item.get(k, np.nan))}" for k in _MEASURED)
                details.append(f"精算 {direction} · {detail}\n{values} nm")
        self.reason.setToolTip("\n".join(details))
        if result.get("rcwa_report"):
            msg += " · " + result["rcwa_report"]
        self.status.setText("所选点精算完成 · 目标 "+msg)

    def export(self):
        if not self._map_ready():
            return
        path, _ = Q.QFileDialog.getSaveFileName(self, "导出全片逐点结果", "wafer.csv", "CSV 文件 (*.csv)")
        if path:
            self.start(False, export_path=path)


def edit(parent, c):
    dialog = Editor(parent, c)
    try:
        return dialog.result_config if dialog.exec() == Q.QDialog.Accepted else None
    finally:
        dialog.deleteLater()

