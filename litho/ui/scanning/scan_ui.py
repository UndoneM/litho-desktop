"""扫描规划与成像 ETC。结果只用于预览和导出，接受时仅写入参数。"""
from copy import deepcopy
from math import ceil
from litho.core import precision, simulation_host
from litho.core.config import snapshot
import csv
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import monotonic

import numpy as np
from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QSignalBlocker, QThread, QTimer, Signal
from PySide6.QtGui import QFontDatabase

import litho.scanning.scan as scan
from litho.scanning import stage_path, stage_sampling
import litho.imaging.slit_profile as slit_profile
import litho.scanning.wafer_inputs as wafer_inputs
from litho.ui.imaging.slit_map_ui import SlitMapPanel


INK, TEAL, GOLD = "#153858", "#007e88", "#c9771e"
STYLE = """
QDialog#scan {background: #f1f7fb}
QDialog#scan QWidget {font-family: "Microsoft YaHei UI", "Microsoft YaHei"; font-size: 13px}
QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton, QPlainTextEdit {color: #153858}
QDialog#scan QLabel#title {font-size: 19px; font-weight: 600}
QDialog#scan QComboBox#scheme {font-size: 15px; font-weight: 600; color: #005961;
  background: #ddf6f3; border: 2px solid #008992; padding: 6px 12px}
QLabel#note {color: #486984}
QLabel#weightsError {color: #a63818}
QComboBox#slitProfile:disabled {color: #647d91; background: #e5edf3}
QPlainTextEdit#slitWeights:focus {border-color: #008e9a}
QLabel#summary {color: #006975; background: #e0f5f5; border-radius: 5px; padding: 8px}
QTabWidget::pane, QScrollArea {background: white; border: 1px solid #ccdee9}
QTabBar::tab {background: #e6eff6; color: #335573; padding: 8px 12px}
QTabBar#scanViews::tab {padding: 8px 7px}
QTabBar::tab:selected {background: white; border-top: 3px solid #0099a5; color: #006d77}
QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QPushButton {
  background: white; padding: 5px; border: 1px solid #b7cfde; border-radius: 4px}
QPushButton:hover, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {border-color: #008e9a}
QPushButton:disabled {color: #859cab; background: #e5edf3}
QPushButton#primary {background: #007e88; color: white; padding: 7px 18px; border: none}
QPushButton#primary:hover {background: #00676f}
QPushButton#primary:disabled {color: #647d91; background: #e5edf3}
"""
CHOICES = {
    "extent": [("96", "96 场 A · 10 行"), ("shift", "96 场 B · 9 行"), ("87", "87 场 · 9 行"),
               ("single", "中心单场"), ("custom", "导入场中心")],
    "route": [("dp", "蛇形 · 方向动态规划"), ("nn", "最近邻 · 场序与方向"),
              ("alternate", "逐场交替"), ("up", "全部向上")],
    "edge": [("clip", "按晶圆交集裁剪"), ("full", "保留完整行程")],
    "mode": [("plane", "高度 + 双轴调平"), ("z", "仅高度")],
    "profile": [("gauss", "高斯"), ("flat", "均匀"), ("trap", "梯形"), ("custom", "自定义")],
    "sub": [(1, "每区 1 点（不细分）"), (3, "每区 3 点"), (6, "每区 6 点")],
    "surface": [("matrix", "碗形 + 残差矩阵"), ("poly", "多项式系数"),
                ("xyz", "XYZ 实测点"), ("flat", "零高度平面")],
    "xyz_method": [("direct", "直接使用测点"), ("fit", "多项式拟合")],
    "datum": [("center", "晶圆中心高度"), ("zero", "固定零位"), ("manual", "指定高度")],
}
KINDS = {"xyz": "晶圆面形 XYZ", "matrix": "面形矩阵", "poly": "面形多项式",
         "layout": "场中心坐标", "slit": "狭缝权重", "grid": "面内栅格偏差"}


def _button(box, name, callback, primary=False):
    b = Q.QPushButton(name)
    b.setAutoDefault(False)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(callback)
    box.addWidget(b)
    return b


def _label(text, name="note"):
    w = Q.QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(True)
    w.setTextFormat(Qt.TextFormat.PlainText)
    return w


def _combo_tips(box, tips):
    """下拉列表和收起后的当前项显示相同的释义。"""
    role = Qt.ToolTipRole
    for i, tip in enumerate(tips):
        box.setItemData(i, tip, role)

    def update_tip():
        box.setToolTip(box.currentData(role) or "")

    box.currentIndexChanged.connect(update_tip)
    update_tip()


def _value(v):
    return f"{v:.5g}" if np.isfinite(v) else "—"


def _matrix_origin(c, spec):
    if spec is None and c.get("dynamic_jacobian"):
        return "追迹动态 Jacobian（五镜）"
    from litho.scanning.objective_matrix import describe
    return describe(spec)


def _backend_text(c):
    """仅在实际成像后查询，进入页面不触发 GPU 探测。"""
    try:
        from litho.imaging.compute_backend import backend_status
        status = backend_status({"compute_backend": c.get("compute_backend", "cpu")})
    except (ImportError, RuntimeError, ValueError) as exc:
        return f"成像后端状态未知（{exc}）"
    active = status.get("active") or status.get("backend", "")
    extra = status.get("device") or status.get("reason")
    label = "FFT 成像后端 " if c.get("em_on") else "成像后端 "
    return label + active.upper() + (f"（{extra}）" if extra else "")


def _precision_text(c, code):
    mode = {"fast": "快速", "engineering": "工程", "high": "高精度"}.get(c.get("precision_mode"), "手动")
    backend = str(c.get("compute_backend", "cpu")).upper()
    goal = "成像质量 ETC" if c.get("image_etc_on") else "几何 NCE"
    if code == "0":
        goal += "（对照）"
    if c.get("em_on"):
        method = precision.RCWA_METHODS[c.get("rcwa_method", "full")]
        goal += f" · {method} RCWA"
    return f"{mode} · {backend} · {goal}"


def _rcwa_details(c):
    """只查询采样与分区几何，显示设置时不启动电磁求解或探测 GPU。"""
    settings = scan.rcwa_settings(c)
    local = settings["rcwa_method"] != "full"
    adaptive = settings["rcwa_adaptive"]
    lines = [
        f"相对容差 {settings['rcwa_tol']:g}" + ("" if adaptive else "（手动定阶，未启用）"),
        f"分区边长上限 {settings['rcwa_tile_nm']:g} nm（含重叠） · 每侧重叠 {settings['rcwa_overlap']*100:g}%"
        + ("" if local else "（全域未启用）"),
        f"混合严格块比例 {settings['rcwa_fraction']*100:g}%"
        + ("" if settings["rcwa_method"] == "hybrid" else "（未启用）"),
        f"FFT、RCWA 矩阵乘与线性方程设置 {str(c.get('compute_backend', 'cpu')).upper()} · "
        f"特征分解 {str(c.get('rcwa_eig','auto')).upper()} · 光源并行数 {settings['rcwa_workers'] or '自动'}",
    ]
    try:
        if local:
            from litho.imaging.rcwa_tiles import tile_geometry
            n = c.get("n", 256)
            side, overlap, count = tile_geometry(c, n)
            lines.append(f"实际分区 {count}×{count} 块 · 每块 {side}×{side} 像素"
                         f"（边长 {side*c.get('size', 256.)/n:g} nm） · 每侧重叠 {overlap} 像素")
        need = precision.required_order(c)
        coverage = "局部" if local else "全域"
        lines.append(f"{coverage}通光所需阶数 ±{need}" +
                     ("（当前阶数不足）" if need > settings["rcwa_order"] else ""))
        if adaptive and need <= settings["rcwa_order"]:
            from litho.imaging import source, rcwa_convergence
            beams = source.samples(c)
            lines.append(rcwa_convergence.budget_text(rcwa_convergence.preflight(c, beams), len(beams)))
    except (ImportError, ValueError, ArithmeticError) as exc:
        lines.append(f"无法估算通光阶数（{exc}）")
    return lines


def _etc_summary(report):
    focus = report.get("target_focus_nm")
    if focus is None or not np.isfinite(focus):
        text = "查表无有效焦面，保留几何方案" if report.get("note") else "未取得有效目标离焦"
    else:
        text = f"目标离焦 {_value(focus)} nm · 采用成像解 {report.get('changed_fields', '—')} 场"
    if report.get("sraf_unsafe"):
        text += f" · SRAF 超限排除 {report['sraf_unsafe']} 个焦面"
    if report.get("sraf_rejected_fields"):
        text += f" · SRAF 拦截 {report['sraf_rejected_fields']} 场候选解"
    return text


def _etc_result(report):
    """查表结果属于规划域，不能当成 13×19 曝光实测值。"""
    def fmt(obj, key):
        v = obj.get(key)
        return _value(v) if v is not None else "—"

    before, after = report.get("baseline") or {}, report.get("optimized") or {}
    direction = {"H": "H", "V": "V", "all": "全部"}.get(report.get("direction"))

    def pair(key):
        return f"{fmt(before, key)} → {fmt(after, key)}"

    return ("成像质量 ETC" + (f" · 计量方向 {direction}" if direction else "")
            + f" · 目标 CD {fmt(report, 'target_cd_nm')} nm · 目标离焦 "
            f"{fmt(report, 'target_focus_nm')} nm · 采用成像解 {report.get('changed_fields', '—')} 场\n"
            f"17×65 规划（基线 → 最终） · 查表估计损失 {pair('loss')}\n"
            f"几何 NCEz RMS {pair('nce_rms_nm')} nm · 等效离焦 RMS {pair('focus_rms_nm')} nm"
            + f"\n各点 MA 的 RMS {pair('ma_rms_nm')} nm · 垂向 MSD 的 RMS {pair('msd_rms_nm')} nm"
            + f"\n仅一处受光、MSD 不可估的点 {report.get('unresolved_points', 0)} 个"
            + (f"\n{report['note']}" if report.get("note") else ""))


def _precision_report(c, code, spec, result=None, backend=""):
    """页眉提示和任务日志共用同一套说明。旧工程只读已有设置。"""
    # 缺省偏振的旧工程沿用 Optics 标量路径。只补显示值，不改动输入或应用预设。
    display = c if "polarization" in c else dict(c, polarization="scalar")
    description = precision.describe(display)
    source = _matrix_origin(c, spec) if code in ("2", "3", "4") else "未启用物镜补偿"
    lines = [_precision_text(c, code), description, f"物镜矩阵 · {source}"]
    if c.get("em_on"):
        if not c.get("image_etc_on"):
            lines.append("几何规划不求解 RCWA，以下设置用于晶圆曝光。")
        lines.extend(_rcwa_details(c))
    if backend:
        lines.append(backend)
    if c.get("image_etc_on"):
        lines.append(f"成像目标 · CD 偏差 / EPE / 平均离焦 MA / 垂向虚化 MSD 权重 {c.get('image_cd_weight', 1):g} / "
                     f"{c.get('image_epe_weight', 1):g} / {c.get('image_focus_weight', .05):g} / "
                     f"{c.get('image_msd_weight', 0.):g} · "
                     f"查表 ±{c.get('image_etc_span', 60):g} nm，{c.get('image_etc_steps', 9)} 点")
    if code == "0":
        lines.append("对照方案不施加补偿。")
    elif not c.get("image_etc_on"):
        lines.append("几何规划 · 双台拟合面形，方案③至⑤另计光学离焦和五镜修正。")
    lines.append(f"{_FOCUS} NCEz 为几何残差，二者均未扣除成像目标。")
    if result is not None:
        report = result.get("image_etc")
        if report:
            lines.append(_etc_result(report))
            if report.get("rcwa_report"):
                lines.append("ETC 查表 · " + report["rcwa_report"])
        elif c.get("image_etc_on"):
            lines.append("未返回成像 ETC 统计。")
    return "\n".join(lines)


def _matches_plan(c, params, plan):
    return (plan.get("grid") == "plan" and
            plan.get("_signature") == scan._signature(c, params))


# 与 etc_optics 的刚体灵敏度列顺序一致，每面镜依次为 Tx Ty Tz Rx Ry Rz。
MIRROR_CHANNELS = (("M1", TEAL), ("M2", "#4063b3"), ("M3", "#994ca2"),
                   ("M4", "#39833f"), ("M6", "#b64151"))

_ETC = ("曝光轨迹补偿（ETC）\n方案②至⑤根据晶圆面形拟合双台调焦调平轨迹。\n"
        "方案③至⑤还计算五镜指令，方案⑤另含变形镜指令。")
_NCE = ("Z 向不可补偿误差（NCEz）\n本软件按几何残差计算，晶圆向上为正。\n"
        "NCEz = 晶圆高度 − 基准高度 − 合成台面高度。")
_FOCUS = ("等效离焦（Effective Defocus）为 f + 4√3 Z4/NA²。"
          "f 为设定离焦、扫描倾斜与 NCEz 之和，朝物镜为正。")
_MA = "MA（Moving Average）为单点过缝期间的光强加权均值。"
_MSD = "MSD（Moving Standard Deviation）为单点过缝期间的光强加权标准差。"
_NCE_STATS = f"{_NCE}\n{_MA}\n{_MSD}"
_WS = "晶圆台（WS，Wafer Stage）"
_RS = "掩模台（RS，Reticle Stage）"
_DM = "变形镜（DM，Deformable Mirror）"
_PV = "峰谷差（PV，Peak-to-Valley）是最大值与最小值之差。"

_SETTLE_TIP = (f"每场扫描前的匀速稳定段默认 {scan.DEFAULTS['wait']:g} ms，Y 轴持续移动。\n"
               "稳定段不属于扫描段，不参与本场有效曝光。")

_PARAM_TIPS = {
    "wait": _SETTLE_TIP + "设为 0 ms 时跳过稳定段。",
    "segment_mm": "每场按匀速扫描行程除以最大段长，向上取整后等分。含入场和退场缓冲，不含转场与稳定段。"
                  "各段按时间顺序编号，正反扫的段内参数 τ 均从 0 到 1。",
    "jerk": "加加速度（Jerk）是加速度随时间的变化率。",
    "samples": "沿像方缝宽等分，每个分区输入一个相对光强值。改变分区数时按原始光强插值。",
    "sub": "在每个分区内细分曝光时间，均分该区权重。时间子采样不改变分区中心间距或输入点数。",
    "sag": "弓高（Sag）是弧形狭缝两端相对中心沿 Y 方向的偏移量。",
    "mode": f"{_WS}\n{_RS}\n双台共同调焦，可同时校正两个方向的倾斜。",
    "share_z": f"{_RS}\n调焦与调平按晶圆等效量分担。掩模台的实际 Z 位移按倍率平方折算。",
    "dm_rate": _DM,
    "dm_gain": f"{_DM}\n内置模型中，单位指令在通道中心引起的 Z4 离焦系数变化量。",
}

MIRRORS = {
    "mirror_gain": "五镜行程倍率 ×",
    "mirror_stroke": "刚体动态余量 %",
    "mirror_rate": "五镜速率（行程/s）",
    "dm_rate": "DM 速率（行程/s）",
    "dm_gain": "DM 增益（Z4 nm）",
    "mirror_reg": "正则系数",
}


def _read_file(path, kind, units, progress=None, cancel=None):
    if kind == "layout":
        return wafer_inputs.load_layout(path, xy_unit=units["xy_unit"])
    if kind == "grid":
        return wafer_inputs.load_grid(path, **units)
    if kind == "slit":
        return wafer_inputs.load_slit(path)
    return wafer_inputs.load_surface(path, mode=kind, **units, cancel=cancel, progress=progress)


def _plan(config, progress=None, cancel=None):
    result = scan.run(config, progress=progress, cancel=cancel, grid="plan")
    # 在工作线程采样一次，切换场或视图时不再查询大规模 XYZ 数据。
    axis = np.linspace(-150, 150, 121)
    x, y = np.meshgrid(axis, axis)
    inside = x*x + y*y <= 150**2
    z = np.full_like(x, np.nan)
    if cancel and cancel():
        raise InterruptedError
    z[inside] = result["model"](x[inside], y[inside])
    return result, (x, y, z)


def _image_plan(config, *, progress, cancel):
    data = _plan(config, progress, cancel)
    # 后端实际选择及回退原因只在执行成像的进程中有效。
    return data, _backend_text(config)


def _can_send(operation, args):
    """只检查候选重任务。跳过协议 5 的数组缓冲区，避免复制大点阵。"""
    try:
        pickle.dumps((operation, args), protocol=5, buffer_callback=lambda buf: False)
    except (pickle.PicklingError, TypeError, AttributeError, ValueError, RuntimeError):
        # 旧规划可能持有任务回调。提交前退回原工作线程，不重试求解错误。
        return False
    return True


def _protect_scatter(plan):
    # cKDTree 反序列化后 data 和 indices 恢复为可写，公开属性只返回临时视图。
    index = getattr(plan["model"], "_tree", None)
    tree = getattr(index, "_ReadOnlyTree__tree", None)
    if tree is not None:
        tree.data.flags.writeable = tree.indices.flags.writeable = False


class Job(QThread):
    progress = Signal(float, str)

    def __init__(self, parent, operation, args):
        super().__init__(parent)
        self.operation, self.args = operation, args
        self.stop = Event()
        self.data = self.error = None
        self.backend = ""
        self.last_update = 0.

    def report(self, value, message):
        now = monotonic()
        if now - self.last_update >= .12:
            self.last_update = now
            self.progress.emit(value, message)

    def run(self):
        try:
            if not self.stop.is_set():
                image_plan = self.operation is _plan and self.args[0].get("image_etc_on")
                if (image_plan and simulation_host.should_isolate(self.args[0], scanning=True)
                        and _can_send(_image_plan, self.args)):
                    self.data, self.backend = simulation_host.run(
                        _image_plan, self.args, self.report, self.stop.is_set)
                    _protect_scatter(self.data[0])
                else:
                    self.data = self.operation(*self.args, progress=self.report, cancel=self.stop.is_set)
                    if image_plan and not self.stop.is_set():
                        self.backend = _backend_text(self.args[0])
                if self.operation is _plan and not self.stop.is_set():
                    # Load the non-GUI renderer before result delivery. Qt and
                    # actual figure construction stay on the application thread.
                    self.progress.emit(1., "正在准备规划图…")
                    import matplotlib.figure
                    import matplotlib.backends.backend_agg
        except InterruptedError:
            self.stop.set()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def _export_file(path, result, kind, command_hz=None, *, progress, cancel):
    if kind == "commands":
        stage_sampling.write_commands(path, result, command_hz, progress=progress, cancel=cancel)
        return Path(path)
    # 在目标目录写临时文件，取消或写入失败时保留原文件。
    dest = Path(path)
    with NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as file:
        temp = Path(file.name)
    try:
        if kind == "coefficients":
            from litho.scanning.stage_csv import write_coefficients
            write_coefficients(temp, result, progress=progress, cancel=cancel)
        else:
            export_csv(temp, result, kind == "path", progress=progress, cancel=cancel)
        if cancel():
            raise InterruptedError
        temp.replace(dest)
        return dest
    finally:
        temp.unlink(missing_ok=True)


_PHASES = (("transfer", "转场", GOLD), ("settle", "稳定", "#657794"), ("scan", "扫描", TEAL))
_COMMAND_TYPES = ("末列“类型”不表示曝光开关。指令表的 phase 对应轨迹表的“阶段”列。\n"
                  "0 匀速扫描（含匀速外拓，仅 phase=scan）\n"
                  "1 减速缓冲　2 加速转场（phase=transfer，按 WS 扫描轴 |vY| 的变化区分）\n"
                  "3 匀速稳定（phase=settle）\n"
                  "首场稳定段起点为 0 ms。稳定时间设为 0 时，从扫描起点计时。\n"
                  + _SETTLE_TIP)


def _compensation(r, i, phase, data):
    """扫描沿用原始合成值，转场和稳定段按双台分配关系折回晶圆侧。"""
    if phase == "scan":
        return r["trajectory"][i][:, 2:5]
    mag = stage_path._mag(r)
    z_ws, p_ws, r_ws = data[:, 3:6].T
    z_rs, p_rs, r_rs = data[:, 9:12].T
    return np.column_stack((z_rs / mag**2 - z_ws, r_ws - r_rs / mag, p_rs / mag - p_ws))


def _write_trajectory(out, r, progress, cancel):
    # 保留原 22 列的顺序和 Z 指令符号，仅追加各规划节点的运动类型。
    out.writerow(["场号", "阶段", "时间_ms", "X_mm", "Y_mm", "Z_nm", "X斜率_μrad", "Y斜率_μrad",
                  "z_ws_nm", "P_ws_urad", "R_ws_urad", "z_rs_nm", "P_rs_urad", "R_rs_urad",
                  "方案编号", "补偿方案", "X_ws_mm", "Y_ws_mm", "Yaw_ws_urad", "X_rs_mm", "Y_rs_mm", "Yaw_rs_urad",
                  "类型"])
    code = r["settings"]["scheme"]
    total = len(r["fields"])
    for i in range(total):
        if cancel and cancel():
            raise InterruptedError
        if progress:
            progress(i / total, f"正在导出轨迹 CSV · 第 {i+1}/{total} 场")
        parts = stage_path.segments(r, i)
        for phase, label, _ in _PHASES:
            data = parts[phase]
            if not len(data):
                continue
            codes = stage_sampling.command_types(r, i, phase, data[:, 0])
            combined = _compensation(r, i, phase, data)
            for j, (axes, plane, kind) in enumerate(zip(data, combined, codes, strict=True)):
                if j % 256 == 0 and cancel and cancel():
                    raise InterruptedError
                out.writerow([i+1, label, *axes[:3], *plane, *axes[3:6], *axes[9:12], code, scan.SCHEMES[code],
                              *axes[1:3], axes[6], *axes[7:9], axes[12], kind])
    if progress:
        progress(1., f"轨迹 CSV · 共 {total} 场")


def export_csv(path, result, trajectory=False, *, progress=None, cancel=None):
    """保留晶圆坐标，片外及无法估计的指标留空。"""
    r = result
    code = r["settings"]["scheme"]
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        out = csv.writer(file)

        if trajectory:
            _write_trajectory(out, r, progress, cancel)
            return
        total = r["valid"].size
        written = 0

        def row(values):
            nonlocal written
            if written % 256 == 0:
                if cancel and cancel():
                    raise InterruptedError
                if progress:
                    progress(written/total, f"正在导出 CSV · {written:,} / {total:,} 行")
            written += 1
            out.writerow([*values, code, scan.SCHEMES[code]])

        out.writerow(["场号", "行", "列", "X_mm", "Y_mm", "片内", "高度_nm", "NCEz_MA_nm", "NCEz_MSD_nm",
                      "等效离焦_MA_nm", "等效离焦_MSD_nm", "方案编号", "补偿方案"])
        for i, j, k in np.ndindex(r["valid"].shape):
            idx = i, j, k
            values = (r[key][idx] for key in ("height", "ma", "msd", "focus_ma", "focus_msd"))
            row([i+1, j+1, k+1, r["x"][idx], r["y"][idx], int(r["valid"][idx]),
                 *(x if np.isfinite(x) else "" for x in values)])


class Editor(Q.QDialog):
    def __init__(self, parent, c, *, embedded=False):
        super().__init__(parent)
        if embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        if Q.QApplication.platformName() == "offscreen" and "Microsoft YaHei UI" not in QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        self.setObjectName("scan")
        self.setStyleSheet(STYLE)
        self.setWindowTitle("计算光刻研究工具 · 扫描轨迹规划")
        if not embedded:
            self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1260, 820)
        self.log = None
        # The embedded view follows live exposure inputs. Detach only its
        # editable scan parameters here, then take a full snapshot in config().
        self._base = dict(c, scan12c=deepcopy(c.get("scan12c", {}))) if embedded else snapshot(c)
        self.result_config = self.result = None
        saved = self.base.get("scan12c", {})
        self.params = scan.DEFAULTS | saved
        self.params.setdefault("slit_map_on", False)
        self.params.setdefault("slit_map", [])
        self._map_source = self.params["slit_map"]
        if (saved.get("surface") == "xyz" and "mesh" in saved and "degree" in saved
                and "scheme" not in saved and "xyz_method" not in saved):
            self.params["xyz_method"] = "fit"
        self.params.pop("mesh", None)
        if self.params["mode"] == "off":
            self.params.update(mode="plane", scheme=saved.get("scheme", "0"))
        self.params["scheme"] = str(self.params["scheme"])
        self._matrix_source, self._custom_dm = self._matrix_info(self.params.get("objective_matrix"))
        self.job = None
        self.closing = self.pending_save = False
        self.redraw = QTimer(self)
        self.redraw.setSingleShot(True)
        self.redraw.timeout.connect(self.draw)
        self.overviews = {}
        self.inputs = {}
        self.busy = False
        self.point = (0, 0)
        root = Q.QVBoxLayout(self)
        header = Q.QHBoxLayout()
        root.addLayout(header)
        title = _label("扫描补偿方案", "title")
        title.setWordWrap(False)
        title.setToolTip(_ETC)
        header.addWidget(title)
        self.scheme = self.inputs["scheme"] = Q.QComboBox()
        self.scheme.setObjectName("scheme")
        self.scheme.setToolTip(_ETC)
        for code in "01234":
            self.scheme.addItem(scan.SCHEMES[code], code)
        index = self.scheme.findData(self.params["scheme"])
        self.scheme.setCurrentIndex(index if index >= 0 else self.scheme.findData("1"))
        self.scheme.currentIndexChanged.connect(self.changed)
        self.scheme.setMinimumWidth(300)
        header.addWidget(self.scheme, 1)
        self.precision = Q.QLabel()
        header.addWidget(self.precision)
        grid_note = Q.QLabel("规划 17×65 / 曝光 13×19")
        header.addWidget(grid_note)
        body = Q.QHBoxLayout()
        root.addLayout(body, 1)
        left = Q.QVBoxLayout()
        body.addLayout(left)
        self.settings = Q.QTabWidget()
        self.settings.setFixedWidth(346)
        left.addWidget(self.settings)
        self._controls()
        actions = Q.QHBoxLayout()
        left.addLayout(actions)
        self.run_btn = _button(actions, "计算扫描规划", self.start, True)
        self.stop_btn = _button(actions, "停止", self.stop)
        self.stop_btn.setEnabled(False)
        self.progress = Q.QProgressBar()
        self.progress.hide()
        left.addWidget(self.progress)
        right = Q.QVBoxLayout()
        body.addLayout(right, 1)
        self.summary = _label("", "summary")
        self.summary.setToolTip(_NCE_STATS)
        right.addWidget(self.summary)
        self.tabs = Q.QTabBar()
        self.tabs.setObjectName("scanViews")
        self.tabs.setExpanding(False)
        for name in ("全片点阵", "单点曝光", "扫描轨迹", "晶圆面形", "面内栅格", "镜组指令"):
            self.tabs.addTab(name)
        self.tabs.setTabToolTip(5, '查看镜组静态与动态指令、分镜时序曲线和三维运动回放。')
        right.addWidget(self.tabs)
        bar = Q.QHBoxLayout()
        right.addLayout(bar)
        self.nce_view = Q.QComboBox()
        self.track_view = Q.QComboBox()
        self.section_box = Q.QComboBox()
        self.mirror_view = Q.QComboBox()
        self.mirror_view.addItems(('指令总览', '分镜时序', '三维联动'))
        self.mirror_view.setToolTip('保留归一化总览，或按物理量比较各镜指令、回放三维位姿。')
        self.mirror_view.currentIndexChanged.connect(self._view_changed)
        bar.addWidget(self.mirror_view)
        self.mirror_component = Q.QComboBox()
        for label, key in [('动态增量', 'dynamic'), ('总指令', 'total'), ('静态基准', 'static')]:
            self.mirror_component.addItem(label, key)
        self.mirror_component.setToolTip('总指令 = 静态基准 + 扫描动态增量。选择动态增量更容易观察微小变化。')
        self.mirror_component.currentIndexChanged.connect(self.schedule_draw)
        bar.addWidget(self.mirror_component)
        self.mirror_wide = _button(bar, '展开视图', self._expand_mirrors)
        self.mirror_wide.setCheckable(True)
        self.mirror_wide.setToolTip('暂时收起规划配置，留出更大空间查看曲线和三维模型。再次点击恢复。')
        self.mirror_wide.setEnabled(False)
        for box, labels in (
            (self.nce_view, ("二维点阵", "三维 NCE")),
            (self.track_view, ("二维轨迹", "三维轨迹")),
            (self.section_box, ("时间曲线", "XOZ 截面", "YOZ 截面")),
        ):
            box.addItems(labels)
            box.currentIndexChanged.connect(self._view_changed)
            bar.addWidget(box)
        _combo_tips(self.nce_view, ("", _NCE))
        self.section_box.setToolTip("截面穿过左图所选点，XOZ 固定 Y 沿 X，YOZ 固定 X 沿 Y。Z 为当前指标值。")
        self.metric_box = Q.QComboBox()
        nce_modes = (("NCEz MA", "ma"), ("NCEz MSD", "msd"))
        nce_tips = (f"{_NCE}\n{_MA}", f"{_NCE}\n{_MSD}")
        for name, key in (*nce_modes, ("等效离焦 MA", "focus_ma"), ("等效离焦 MSD", "focus_msd")):
            self.metric_box.addItem(name, key)
        _combo_tips(self.metric_box, (*nce_tips, f"{_FOCUS}\n{_MA}", f"{_FOCUS}\n{_MSD}"))
        bar.addWidget(self.metric_box)
        self.stage_box = Q.QComboBox()
        stages = (("晶圆台 WS", "ws"), ("掩模台 RS", "rs"))
        self.stage_box.addItems(["合成补偿面", *(name for name, _ in stages)])
        _combo_tips(self.stage_box, ("双台指令折算到晶圆侧的补偿面。", _WS, _RS))
        self.stage_box.currentIndexChanged.connect(self.schedule_draw)
        bar.addWidget(self.stage_box)
        self.track_box = Q.QComboBox()
        self.nce_box = Q.QComboBox()
        for box, scope, modes, tips in (
            (self.track_box, "全程", stages, (f"{_WS}\n{_PV}", f"{_RS}\n{_PV}")),
            (self.nce_box, "全片", nce_modes, nce_tips),
        ):
            for label, suffix in ((scope, ""), ("当前场", "_field")):
                for name, key in modes:
                    box.addItem(f"{label} · {name}", key + suffix)
            _combo_tips(box, tips * 2)
            box.currentIndexChanged.connect(self.schedule_draw)
            bar.addWidget(box)
        self.all_nce = Q.QCheckBox("全片全部点")
        self.all_nce.setToolTip("显示所有有效规划点。拖动时按场抽样并保留极值，松手恢复。")
        self.all_nce.toggled.connect(self.schedule_draw)
        bar.addWidget(self.all_nce)
        self.view_hint = _label("拖动旋转 · 滚轮缩放")
        bar.addWidget(self.view_hint)
        self.reset_view = _button(bar, "重置视角", self._reset_view)
        bar.addStretch()
        self.field = Q.QSpinBox()
        self.field.setRange(1, 1)
        self.field.setPrefix("场 ")
        self.field.setKeyboardTracking(False)
        bar.addWidget(self.field)
        self._canvas = None
        self.mirror_player = None
        self._pick_ready = False
        self._plot_layout = right
        self.detail = _label("")
        right.addWidget(self.detail)
        self.nce_note = _label("")
        root.addWidget(self.nce_note)
        commands = self._command_controls()
        root.addWidget(commands)
        footer = Q.QHBoxLayout()
        root.addLayout(footer)
        self.exports = [_button(footer, "导出点阵 CSV", lambda: self.export(False)),
                        _button(footer, "导出轨迹 CSV", lambda: self.export(True)),
                        _button(footer, "导出六阶系数", lambda: self._save_csv("coefficients"), True),
                        self.command_btn]
        self.exports[1].setToolTip("按规划节点导出转场、稳定和扫描各段的双台六轴指令。"
                                   "不受指令频率影响，Z 保留原始指令符号。\n"
                                   "相邻阶段各保留一次共用端点，同一时刻可有两行。\n" + _COMMAND_TYPES)
        self.exports[2].setToolTip("导出各场匀速扫描段的 WS / RS 六轴系数 CSV（含前后缓冲）。"
                                   "按段内 τ 升幂排列，反扫时 τ 仍从 0 到 1。")
        footer.addStretch()
        self.cancel_btn = _button(footer, "取消", self.reject)
        self.save_btn = _button(footer, "确定", self.save, True)
        self._compact_items = (self.settings, self.run_btn, self.stop_btn, self.summary,
                               self.nce_note, commands, *self.exports, title, self.scheme, self.precision, grid_note)
        self.tabs.currentChanged.connect(self._view_changed)
        self._view_changed()
        self.metric_box.currentIndexChanged.connect(self.schedule_draw)
        self.field.valueChanged.connect(self.select)
        self.changed()
        self.initial_preview = not embedded

    @property
    def base(self):
        return self._base

    @base.setter
    def base(self, c):
        # 主窗口重新进入扫描页时替换公共设置，扫描参数仍由本页控件管理。
        self._base = c
        self.settings_changed()

    def settings_changed(self):
        if (self.result is not None and "_signature" in self.result and
                not _matches_plan(self.base, self.result["settings"], self.result)):
            self.changed()
            self._status("光学或规划输入已变更，请重新计算。")
        else:
            self._update_precision()

    def _update_precision(self):
        code = self.scheme.currentData()
        spec = self.params.get("objective_matrix")
        source = self._matrix_source
        if spec is None and self.base.get("dynamic_jacobian"):
            source = _matrix_origin(self.base, spec) + " · 内置变形镜"
        state = "当前生效" if code in ("2", "3", "4") else "当前暂不生效"
        self.matrix_info.setText(f"{source}\n{state} · 适用③④⑤，变形镜仅⑤")
        self.precision.setText(_precision_text(self.base, code))
        report = _precision_report(self.base, code, spec, self.result, self._backend)
        self.precision.setToolTip(report)
        self.summary.setToolTip(f"{_NCE_STATS}\n{report}")
        note = ("NCEz 为几何残差，晶圆向上为正。等效离焦另含 Z4、设定离焦和扫描倾斜。"
                "MA 为光强加权均值，MSD 为加权标准差。")
        if self.base.get("image_etc_on"):
            info = (self.result or {}).get("image_etc")
            target = "对照方案不施加补偿" if code == "0" else "按 CD、EPE 和离焦权重优化"
            if info:
                target = _etc_summary(info)
            elif self.result is not None:
                target = "未返回成像统计"
            note = f"成像质量 ETC · {target}　|　几何 NCEz 与等效离焦均未扣除目标。"
        self.nce_note.setText(note)
        self.nce_note.setToolTip(self.summary.toolTip())
        return report

    @property
    def canvas(self):
        """Only a result or an explicit plot request needs a Matplotlib canvas."""
        if self._canvas is None:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            canvas = FigureCanvasQTAgg(Figure(figsize=(7, 5)))
            canvas.figure.subplots_adjust(left=.09, right=.9, bottom=.14, top=.88, wspace=.46, hspace=.55)
            canvas.setMinimumSize(380, 280)
            canvas.mpl_connect("draw_event", self._canvas_drawn)
            canvas.mpl_connect("button_press_event", self.pick)
            canvas.hide()
            self._plot_layout.insertWidget(self._plot_layout.indexOf(self.detail), canvas, 1)
            self._canvas = canvas
        return self._canvas

    def reject(self):
        if self.isWindow():
            if self.busy:
                self.closing = True
                self.stop()
            else:
                super().reject()

    def embed(self, log):
        self.log = log
        self.initial_preview = False
        if self.isWindow():
            self.setWindowFlags(Qt.WindowType.Widget)
        self.cancel_btn.hide()
        self.save_btn.hide()
        return self

    def showEvent(self, event):
        super().showEvent(event)
        self.settings_changed()
        if self.initial_preview:
            self.start()

    def _page(self, name, tip=""):
        scroll = Q.QScrollArea()
        scroll.setWidgetResizable(True)
        content = Q.QWidget()
        content.setObjectName("settingsPage")
        content.setStyleSheet("QWidget#settingsPage {background-color: white}")
        scroll.setWidget(content)
        index = self.settings.addTab(scroll, name)
        self.settings.setTabToolTip(index, tip)
        form = Q.QFormLayout(content)
        form.setVerticalSpacing(10)
        form.setFieldGrowthPolicy(Q.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        return form

    def _add(self, form, key, label):
        value = self.params[key]
        if key in CHOICES:
            w = Q.QComboBox()
            for code, name in CHOICES[key]:
                w.addItem(name, code)
            w.setCurrentIndex(max(0, w.findData(value)))
            w.currentIndexChanged.connect(self.changed)
        elif key in scan.RANGES:
            if isinstance(scan.DEFAULTS[key], int):
                w = Q.QSpinBox()
            else:
                w = Q.QDoubleSpinBox()
                w.setDecimals(4 if key in ("origin", "bow", "x_limit", "y_limit") else 3)
                if key in ("slit", "sag", "pre", "post", "segment_mm", "smooth"):
                    w.setSingleStep(.1)
            w.setRange(*scan.RANGES[key])
            w.setValue(value)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self.changed)
        else:
            w = Q.QPlainTextEdit("" if key == "xyz" else value)
            w.setLineWrapMode(Q.QPlainTextEdit.LineWrapMode.NoWrap)
            w.setMaximumHeight(152)
            w.textChanged.connect(self.changed)
            w.setPlaceholderText(label)
            form.addRow(w)
            self.inputs[key] = w
            return
        self.inputs[key] = w
        form.addRow(label, w)
        if key in _PARAM_TIPS:
            form.labelForField(w).setToolTip(_PARAM_TIPS[key])
            w.setToolTip(_PARAM_TIPS[key])

    def _controls(self):
        f = self._page("场序")
        for key, label in (("extent", "曝光范围"), ("route", "扫描策略"),
                           ("edge", "边缘行程"), ("speed", "扫描速度 mm/s"), ("wait", "稳定等待 ms"),
                           ("pre", "入场缓冲 mm"), ("post", "退场缓冲 mm")):
            self._add(f, key, label)
        self._add(f, "segment_mm", "最大段长 mm")
        self.segment_info = _label("")
        self.segment_info.setToolTip(_PARAM_TIPS["segment_mm"])
        f.addRow(self.segment_info)
        for key, label in (("vmax", "速度上限 mm/s"),
                           ("aw", "晶圆加速度 m/s²"), ("am", "掩模加速度 m/s²"), ("jerk", "加加速度 m/s³")):
            self._add(f, key, label)
        f.addRow(_label("首场向 +Y。转场用九次 Bézier 曲线，按名义单轴速度、加速度和加加速度上界校验。"
                         "时间含稳定段，不含首场起步、对准与上下片。"))
        f = self._page("狭缝与 ETC", _ETC)
        self.matrix_btn = Q.QPushButton("编辑物镜灵敏度矩阵…")
        self.matrix_btn.setAutoDefault(False)
        self.matrix_btn.clicked.connect(self._edit_matrix)
        f.addRow(self.matrix_btn)
        self.matrix_info = _label("")
        f.addRow(self.matrix_info)
        for key, label in (("slit", "像方缝宽 mm"), ("sag", "弓高 mm"), ("samples", "沿 Y 分区")):
            self._add(f, key, label)
        self.slit_info = _label("")
        self.slit_info.setWordWrap(False)
        self.slit_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow(self.slit_info)
        self._add(f, "profile", "相对光强")
        self.inputs["profile"].setObjectName("slitProfile")
        weights = self.inputs["weights"] = Q.QPlainTextEdit()
        weights.setObjectName("slitWeights")
        weights.setAccessibleName("自定义相对光强")
        weights.setTabChangesFocus(True)
        weights.setTabStopDistance(32.)
        weights.setFixedHeight(82)
        f.addRow(weights)
        self.weights_hint = _label("")
        self.weights_hint.setWordWrap(False)
        self.weights_error = _label("", "weightsError")
        f.addRow(self.weights_hint)
        f.addRow(self.weights_error)
        self._load_weights(self.params["weights"])
        weights.textChanged.connect(self.changed)
        self.map_panel = SlitMapPanel()
        self.map_panel.changed.connect(self._map_edited)
        f.addRow(self.map_panel)
        self.restore_shared = Q.QPushButton("清除无效矩阵，恢复各列共用光强")
        self.restore_shared.setAutoDefault(False)
        self.restore_shared.clicked.connect(self._restore_shared)
        f.addRow(self.restore_shared)
        for key, label in (("sub", "时间子采样"), ("mode", "双台调平"), ("share_z", "掩模台分担 %"),
                           ("smooth", "平滑权重"), ("z_limit", "±Z nm"),
                           ("x_limit", "±X 斜率 μrad"), ("y_limit", "±Y 斜率 μrad")):
            self._add(f, key, label)
        self.expand = Q.QToolButton()
        self.expand.setText("五镜与变形镜（DM）参数")
        self.expand.setToolTip(_DM)
        self.expand.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.expand.setCheckable(True)
        f.addRow(self.expand)
        self.mirrors = Q.QWidget()
        group = Q.QFormLayout(self.mirrors)
        group.setContentsMargins(0, 0, 0, 0)
        for key, label in MIRRORS.items():
            self._add(group, key, label)
            self.inputs[key].setSingleStep(.01 if key == "dm_gain" else .1)
        f.addRow(self.mirrors)
        self.expand.toggled.connect(self._expand)
        self._expand(False)
        f.addRow(_label("弧缝朝 +Y，反扫保持形状。各区间均分自身权重。"
                         "按「场序」中的最大段长等分匀速行程，整场联合拟合六阶曲线。"))
        f = self._page("面形")
        for key, label in (("datum", "初始基准"), ("origin", "指定高度 nm"), ("surface", "面形模型"),
                           ("xyz_method", "XYZ 处理"), ("degree", "拟合总阶"), ("bow", "边缘弯曲 nm"),
                           ("matrix", "可留空，残差矩阵 nm"), ("poly", "每行 i,j,系数 nm"),
                           ("xyz", "每行 X mm,Y mm,Z nm")):
            self._add(f, key, label)
        self.xyz_info = _label("")
        f.addRow(self.xyz_info)
        self._set_xyz(self.params["xyz"])
        f.addRow(_label("矩阵左上角 (−150, +150) mm，右下角 (+150, −150) mm。矩阵拟合后叠加碗形。"
                         "多项式项为 c·(X/150)ⁱ·(Y/150)ʲ，总阶 ≤ 6。XYZ 可直接使用测点，或拟合以平滑局部起伏。"))
        f = self._page("导入")
        self.kind = Q.QComboBox()
        for key, name in KINDS.items():
            self.kind.addItem(name, key)
        f.addRow("数据类型", self.kind)
        self.xy_unit, self.z_unit = Q.QComboBox(), Q.QComboBox()
        for w, unit, label in ((self.xy_unit, "m", "X、Y"), (self.z_unit, "m", "高度 / 偏差")):
            w.addItems(["m", "mm", "um", "nm"])
            w.setCurrentText(unit)
            f.addRow(label, w)
        row = Q.QHBoxLayout()
        _button(row, "保存模板", self.template)
        self.load_btn = _button(row, "导入 CSV / MAT", self.load)
        f.addRow(row)
        f.addRow(_label("无单位时默认 m / m，显式表头单位优先。导入替换对应参数，点击计算检查结果。场中心按文件顺序起扫，"
                         "首行即首场。面内偏差仅供查看，不参与调焦或成像。"))
        self.imported = _label("")
        f.addRow(self.imported)
        row = Q.QHBoxLayout()
        _button(row, "清除栅格", self.clear_grid)
        f.addRow(row)

    @staticmethod
    def _matrix_info(spec):
        if spec is None:
            return "内置五镜与变形镜", False
        import litho.scanning.objective_matrix as objective_matrix
        shape = objective_matrix.matrix(spec).shape
        columns = shape[-1]
        scope = "逐场 5×13" if len(shape) == 4 else "全场相同"
        units = "物理单位" if spec["units"] == "physical" else "归一化"
        dm = "自定义变形镜" if columns == 46 else "内置变形镜"
        return f"自定义 · {scope} · {units} · {columns} 列\n{dm}", columns == 46

    def _edit_matrix(self):
        import litho.ui.scanning.objective_matrix_ui as objective_matrix_ui
        current = self.params.get("objective_matrix")
        accepted, spec = objective_matrix_ui.edit(
            self, deepcopy(current), dm_gain=self.inputs["dm_gain"].value())
        if not accepted:
            return
        try:
            source, custom_dm = self._matrix_info(spec)
        except ValueError as exc:
            Q.QMessageBox.warning(self, "物镜灵敏度矩阵无效", str(exc))
            return
        if spec == current:
            return
        self.params["objective_matrix"] = deepcopy(spec)
        self._matrix_source, self._custom_dm = source, custom_dm
        self.changed()

    def _expand(self, checked):
        self.expand.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.mirrors.setVisible(checked)

    def _load_weights(self, value):
        # 工程和导入文件共用此入口。保留原文，便于修正不完整的输入。
        if isinstance(value, list):
            value = ", ".join(map(str, value))
        text = "" if value is None else str(value)
        edit = self.inputs["weights"]
        with QSignalBlocker(edit):
            edit.setPlainText(text)
        self._weights_source = None
        if text.strip() or self.params["profile"] == "custom":
            self._weights_source = (edit.toPlainText(), self.params["samples"])

    def _map_edited(self):
        if not self.map_panel.map_on:
            self._restore_shared()
            return
        self._map_source = deepcopy(self.map_panel.rows)
        self.params.update(slit_map_on=True, slit_map=self._map_source)
        self.changed()

    def _restore_shared(self):
        self._map_source = []
        self.params.update(slit_map_on=False, slit_map=[])
        self.changed()

    def _slit_positions(self, count, width):
        positions = slit_profile.sample_positions(count, width)
        labels = [f"{y:+.5g}" if y else "0" for y in positions]
        span = "、".join(labels)
        if count > 5 or len(span) > 24:
            span = f"{labels[0]} … {labels[-1]}（悬停）"
        pitch = "分区中心间距" if count > 1 else "单分区宽度"
        self.slit_info.setText(f"像方{pitch}  {width:g} ÷ {count} = {width/count:.5g} mm\n"
                               f"−Y→+Y (mm)  {span}")
        self.slit_info.setToolTip("相对狭缝中心线的像方 Y 坐标 (mm)\n" + "\n".join(
            "    ".join(labels[i:i+5]) for i in range(0, count, 5)) + "\n时间子采样不改变分区间距。")

    def _update_slit(self):
        count = self.inputs["samples"].value()
        width = self.inputs["slit"].value()
        self._slit_positions(count, width)
        # 开关损坏时也先锁住共用设置，供用户显式恢复。
        active = self.params["slit_map_on"] is not False
        resizing = self.sender() is self.inputs["samples"]
        box = self.inputs["profile"]
        box.setEnabled(not active)
        # 只改当前项的显示文字，保留工程中的共用分布代码。切换选项时还原上一项。
        with QSignalBlocker(box):
            for i, (_, name) in enumerate(CHOICES["profile"]):
                label = "逐点光强" if active and i == box.currentIndex() else name
                if box.itemText(i) != label:
                    box.setItemText(i, label)
        box.setToolTip("逐点光强生效中。在「逐点编辑」中重置同分布，可恢复共用设置。" if active else
                       "各 X 列共用同一分布。选择「自定义」可按分区输入相对光强。")
        profile = box.currentData()
        edit = self.inputs["weights"]
        custom = profile == "custom" and not active
        edit.setVisible(custom)
        edit.setEnabled(custom)
        self.weights_hint.setVisible(custom)
        if self.sender() is edit:
            self._weights_source = (edit.toPlainText(), count)
        elif resizing and self._weights_source is not None:
            # 隐藏的有效草稿也随分区数更新，保存后再恢复共用时仍能使用。
            self._resize_weights(count)
        if profile != "custom":
            self._last_preset = profile

        error = ""
        try:
            if active:
                if self.params["slit_map_on"] is not True:
                    raise ValueError("逐点光强开关无效，请恢复共用设置。")
                if resizing and isinstance(self._map_source, list) and self._map_source:
                    # 每次从最近一次编辑的矩阵重采样，来回切换点数不丢失原值。
                    self.params["slit_map"] = slit_profile.resize_map(self._map_source, count)
                rows = slit_profile.validate_map(self.params["slit_map"], count).tolist()
            else:
                values = self._custom_weights(count) if custom else slit_profile.preset_weights(profile, count)
                rows = [[v]*13 for v in values]
        except ValueError as exc:
            rows, error = [], str(exc)
        self.weights_error.setText(error)
        self.weights_error.setVisible(bool(error))
        # 无效的矩阵不能进入逐点编辑器，仍须允许从扫描页恢复。
        self.restore_shared.setVisible(active and bool(error))
        self.map_panel.set_data(rows, width, self.inputs["sag"].value(), active, column=None)

    def _custom_weights(self, count):
        edit = self.inputs["weights"]
        hint = f"{count} 点 · −Y→+Y · 计算时自动归一化"
        self.weights_hint.setText(hint + "\n可粘贴一行或一列，数值须非负且不全为 0。")
        edit.setPlaceholderText(f"按 −Y→+Y 输入或粘贴 {count} 个相对光强值")
        edit.setToolTip(hint + "\n支持逗号、空格、分号、制表符和换行分隔。")
        if self._weights_source is None:
            values = slit_profile.preset_weights(self._last_preset, count)
            # 仅预设初值缩短小数尾数，实测值和用户粘贴的文本始终保留原精度。
            self._weights_source = (", ".join(f"{v:.12g}" for v in values), count)
            self._resize_weights(count)
            edit.setFocus()
            edit.selectAll()
        return slit_profile.parse_weights(edit.toPlainText(), count)

    def _resize_weights(self, count):
        # 从原始测量值插值，避免连续调节分区数时累积误差。
        edit = self.inputs["weights"]
        text, old_count = self._weights_source
        if old_count != count:
            try:
                values = slit_profile.parse_weights(text, old_count)
            except ValueError:
                # 允许先粘贴再改分区数，不覆盖未完成的输入。
                self._weights_source = (text, count)
            else:
                text = slit_profile.format_weights(slit_profile.resample_weights(values, count))
        if text != edit.toPlainText():
            with QSignalBlocker(edit):
                edit.setPlainText(text)

    def _set_xyz(self, value):
        self.large_xyz = isinstance(value, dict) or len(value) > 128000
        w = self.inputs["xyz"]
        with QSignalBlocker(w):
            w.setPlainText("" if self.large_xyz else value)
        self._count_xyz(value)
        self.xyz_info.setText(self.xyz_summary + "。重新导入可替换。" if self.large_xyz else "")

    def _count_xyz(self, value):
        try:
            count = wafer_inputs.xyz_count(value)
            self.xyz_summary = f"已载入 {count:,} 个 XYZ 测点" if count else ""
        except ValueError as exc:
            self.xyz_summary = f"XYZ 数据错误 · {exc}"

    def _update_imported(self):
        if self.sender() is self.inputs["xyz"] and not self.large_xyz:
            self._count_xyz(self.inputs["xyz"].toPlainText())
        lines = []
        if self.xyz_summary:
            lines.append(f"{self.xyz_summary} · {self.inputs['xyz_method'].currentText()}")
        for key, name in (("centers", "场中心"), ("grid", "面内栅格点")):
            count = len(self.params.get(key, []))
            if count:
                lines.append(f"已载入 {count:,} 个{name}")
        self.imported.setText("\n".join(lines))
        self.imported.setVisible(bool(lines))

    def changed(self):
        if self.busy:
            self.stop()
        get = lambda key: self.inputs[key].currentData()
        xyz = get("surface") == "xyz"
        for key in ("matrix", "poly", "xyz"):
            self.inputs[key].setVisible(get("surface") == key and not (key == "xyz" and self.large_xyz))
        self.xyz_info.setVisible(xyz and self.large_xyz)
        self.inputs["xyz_method"].setEnabled(xyz)
        self._update_slit()
        length = (33 + self.inputs["slit"].value() + 2*self.inputs["sag"].value()
                  + self.inputs["pre"].value() + self.inputs["post"].value())
        count = ceil(length / self.inputs["segment_mm"].value() - 1e-12)
        self.segment_info.setText(f"完整行程 {length:g} mm，等分 {count} 段（含前后缓冲）。"
                                  "边缘场按实际行程计算。")
        self.inputs["degree"].setEnabled(get("surface") == "matrix" or (xyz and get("xyz_method") == "fit"))
        self.inputs["bow"].setEnabled(get("surface") == "matrix")
        self.inputs["origin"].setEnabled(get("datum") == "manual")
        scheme = get("scheme")
        for key in ("mode", "z_limit", "smooth", "share_z"):
            self.inputs[key].setEnabled(scheme != "0")
        for key in ("x_limit", "y_limit"):
            self.inputs[key].setEnabled(scheme != "0" and get("mode") == "plane")
        self.inputs["mirror_gain"].setEnabled(scheme in ("2", "3", "4"))
        for key in ("mirror_stroke", "mirror_rate", "mirror_reg"):
            self.inputs[key].setEnabled(scheme in ("3", "4"))
        self.inputs["dm_rate"].setEnabled(scheme == "4")
        gain = self.inputs["dm_gain"]
        gain.setEnabled(scheme == "4" and not self._custom_dm)
        tip = f"{_DM}\n46 列矩阵已包含变形镜响应，不再乘增益。" if self._custom_dm else _PARAM_TIPS["dm_gain"]
        gain.setToolTip(tip)
        self.mirrors.layout().labelForField(gain).setToolTip(tip)
        self._update_imported()
        self.redraw.stop()
        self._point_artists = None
        self._trajectory_axes = None
        self._last_field = None
        self.overviews.clear()
        self.result = self.surface_preview = None
        self._update_command_info()
        self._backend = ""
        self._update_precision()
        self.mirror_wide.setEnabled(False)
        if self.mirror_wide.isChecked():
            self._expand_mirrors(False)
        if self.mirror_player is not None:
            self.mirror_player.clear()
        self.summary.setText("参数已变更，请重新计算。")
        self.detail.clear()
        for b in self.exports:
            b.setEnabled(False)
        self.reset_view.setEnabled(False)
        if self._canvas is not None:
            self._canvas.hide()

    def config(self):
        c = snapshot({key: val for key, val in self.base.items() if key != "scan12c"})
        c["scan12c"] = self.scan_params()
        return c

    def scan_params(self):
        """只复制扫描参数，返回可独立修改的 scan12c 字典。"""
        p = deepcopy(self.params)
        for key, w in self.inputs.items():
            if key == "xyz" and self.large_xyz:
                continue
            if isinstance(w, Q.QComboBox):
                p[key] = w.currentData()
            elif isinstance(w, Q.QPlainTextEdit):
                p[key] = w.toPlainText()
            else:
                p[key] = w.value()
        return p

    def clear_grid(self):
        self.params.pop("grid", None)
        self.changed()

    def _file_args(self, path):
        return path, self.kind.currentData(), dict(xy_unit=self.xy_unit.currentText(), z_unit=self.z_unit.currentText())

    def load_file(self, path):
        """同步入口，供非交互调用。"""
        if self.busy:
            return False
        args = self._file_args(path)
        self._apply_file(path, args[1], _read_file(*args))
        return True

    def _apply_file(self, path, kind, data):
        self.initial_preview = False
        if kind == "xyz":
            data = data | {"xyz_method": "direct"}
        if kind == "slit":
            # 导入的是沿 Y 的一组测量值，立即使用共用分布。
            self._map_source = []
            self.params.update(slit_map_on=False, slit_map=[])
        self.params.update(data)
        for key, val in data.items():
            if key == "xyz":
                self._set_xyz(val)
                continue
            if key == "weights":
                self._load_weights(val)
                continue
            w = self.inputs.get(key)
            if w is None:
                continue
            with QSignalBlocker(w):
                if isinstance(w, Q.QComboBox):
                    w.setCurrentIndex(w.findData(val))
                elif isinstance(w, Q.QPlainTextEdit):
                    w.setPlainText(val)
                else:
                    w.setValue(val)
        self.changed()
        self._status(f"已导入 {KINDS[kind]} · {Path(path).name}，请计算扫描规划。")

    def load(self):
        path, _ = Q.QFileDialog.getOpenFileName(self, "读取实测数据", "", "数据文件 (*.csv *.txt *.mat)")
        if path:
            self._start(_read_file, self._file_args(path))

    def template(self):
        kind = self.kind.currentData()
        path, _ = Q.QFileDialog.getSaveFileName(self, "保存模板", kind+".csv", "CSV (*.csv)")
        if path:
            try:
                Path(path).write_text(wafer_inputs.template_csv(kind), encoding="utf-8-sig")
            except OSError as exc:
                Q.QMessageBox.warning(self, "模板保存失败", str(exc))

    def _command_controls(self):
        commands = Q.QWidget()
        row = Q.QHBoxLayout(commands)
        row.setContentsMargins(0, 0, 0, 0)
        label = Q.QLabel("双台离线指令频率")
        row.addWidget(label)
        self.command_hz = self.inputs["command_hz"] = Q.QSpinBox()
        self.command_hz.setRange(*scan.RANGES["command_hz"])
        self.command_hz.setSuffix(" Hz")
        self.command_hz.setValue(self.params["command_hz"])
        self.command_hz.valueChanged.connect(self._update_command_info)
        label.setBuddy(self.command_hz)
        row.addWidget(self.command_hz)
        self.command_btn = _button(row, "导出指令 CSV", lambda: self._save_csv("commands"))
        self.command_info = _label("")
        row.addSpacing(6)
        row.addWidget(self.command_info, 1)
        tip = ("按固定频率导出 WS / RS 六轴离线指令，不改变规划或曝光。\n"
               "全程等周期采样，交界处的采样点归下一阶段。末时刻不在整拍上时不补点。\n"
               "扫描标识计数器按场计数。稳定段保持本场扫描总拍数 n，扫描从 n 逐拍倒数到 1，转场为 0。\n"
               "离线指令不能作为控制系统的实测反馈。\n" + _COMMAND_TYPES)
        self.command_hz.setToolTip(f"输入 {self.command_hz.minimum()}～{self.command_hz.maximum()} Hz 的整数。\n" + tip)
        self.command_btn.setToolTip(tip)
        return commands

    def _update_command_info(self):
        hz = self.command_hz.value()
        spacing = self.inputs["speed"].value() * 1000 / hz
        rows = stage_sampling.sample_count(self.result, hz) if self.result is not None else None
        estimate = "规划后显示预计行数" if rows is None else f"预计 {rows:,} 行"
        large = rows is not None and rows >= 1_000_000
        if large:
            estimate += "（大文件，请预留磁盘空间）"
        self.command_info.setStyleSheet("color: #a63818" if large else "")
        self.command_info.setText(f"周期 {1e6 / hz:.6g} μs　·　WS 匀速空间间隔 {spacing:.6g} μm　·　{estimate}")

    def export(self, trajectory):
        self._save_csv("path" if trajectory else "nce")

    def _save_csv(self, kind):
        title = {"coefficients": "导出六阶系数", "commands": "导出指令 CSV"}.get(kind, "导出结果")
        hz = self.command_hz.value() if kind == "commands" else None
        path, _ = Q.QFileDialog.getSaveFileName(self, title, f"scan_{kind}.csv", "CSV (*.csv)")
        self.settings_changed()
        if path and self.result is not None:
            self._start(_export_file, (path, self.result, kind, hz))

    def _status(self, text):
        self.summary.setText(text)
        if self.log:
            label = self.scheme.currentText()
            self.log("扫描规划 · " + (text if text.startswith(label) else f"{label} · {text}"))

    def _check_weights(self):
        if not self.weights_error.text():
            return True
        self.initial_preview = self.pending_save = False
        self.settings.setCurrentIndex(1)
        target = self.restore_shared if not self.restore_shared.isHidden() else self.inputs["weights"]
        target.setFocus()
        self.settings.currentWidget().ensureWidgetVisible(self.weights_error)
        self._status("请检查自定义相对光强 · " + self.weights_error.text())
        return False

    def start(self):
        if not self.busy and self._check_weights():
            self.settings_changed()
            self._start(_plan, (self.config(),))

    def _start(self, operation, args):
        if self.busy:
            return
        self.initial_preview = False
        self.job = Job(self, operation, args)
        self.job.progress.connect(self._report)
        self.job.finished.connect(self._finish)
        self._busy(True)
        message = {_plan: "正在计算扫描规划…", _read_file: "正在导入数据…", _export_file: "正在导出 CSV…"}
        self._status(message[operation])
        if self.log and operation is _plan:
            self.log(f"扫描规划 · {self.scheme.currentText()} · {self.precision.text()}")
        self.job.start()

    def _busy(self, active):
        self.busy = active
        self.mirror_wide.setEnabled(not active and self.result is not None)
        if active and self.mirror_wide.isChecked():
            self._expand_mirrors(False)
        if active and self.mirror_player is not None:
            self.mirror_player.pause()
        for w in (self.scheme, self.settings, self.command_hz, self.run_btn, self.save_btn):
            w.setEnabled(not active)
        self.stop_btn.setEnabled(active)
        self.progress.setValue(0)
        self.progress.setVisible(active)
        for w in self.exports:
            w.setEnabled(not active and self.result is not None)

    def _report(self, value, message):
        if self.job and not self.job.stop.is_set():
            self.progress.setValue(round(100*value))
            self._status(message)

    def stop(self):
        if self.job:
            self.job.stop.set()
            self.stop_btn.setEnabled(False)
            self.summary.setText("正在取消…")

    def _finish(self):
        job = self.job
        job.wait()
        self.job = None
        job.deleteLater()
        self._busy(False)
        save, self.pending_save = self.pending_save, False
        if self.closing:
            self.closing = False
            self.reject()
        elif job.operation is _export_file and job.data is not None:
            self._status(f"已导出 CSV · {job.data.name}")
        elif job.stop.is_set():
            self._status("已取消。" + ("保留上次结果。" if self.result is not None else ""))
        elif job.error:
            message = {_plan: "请检查参数", _read_file: "导入失败", _export_file: "导出失败"}
            self._status(f"{message[job.operation]} · {job.error}")
        elif job.operation is _read_file:
            self._apply_file(*job.args[:2], job.data)
        elif not _matches_plan(self.base, job.data[0]["settings"], job.data[0]):
            self.changed()
            self._status("计算期间配置已变更，规划已作废。")
        else:
            self._show_plan(*job.data, backend=job.backend)
            if save:
                self.save()

    def calculate(self):
        """同步入口，按钮及自动预览均走 start。"""
        if self.busy or not self._check_weights():
            return False
        self.initial_preview = False
        self.settings_changed()
        try:
            data = _plan(self.config())
        except (ValueError, TypeError, ArithmeticError, RuntimeError, np.linalg.LinAlgError, InterruptedError) as exc:
            self._status(f"请检查参数　{exc}")
            return False
        self._show_plan(*data, backend=_backend_text(self.base) if self.base.get("image_etc_on") else "")
        self.draw()
        return True

    def _show_plan(self, r, preview, backend=""):
        self.result, self.surface_preview = r, preview
        self._update_command_info()
        self._backend = backend
        report = self._update_precision()
        self.mirror_wide.setEnabled(True)
        if self.mirror_player is not None:
            self.mirror_player.clear()
        with QSignalBlocker(self.mirror_component):
            self.mirror_component.setCurrentIndex(0 if int(r['scheme']) >= 3 else 1)
        self._point_artists = None
        self._trajectory_axes = None
        self._last_field = None
        self.overviews.clear()
        transfer = sum(f.transfer for f in r["fields"])
        limited = sum(f.limited for f in r["fields"])
        inside = r["valid"]
        ma = r["ma"][inside]
        msd = r["msd"][np.isfinite(r["msd"])]
        peak = _value(abs(ma).max()) if ma.size else "—"
        spread = _value(msd.max()) if msd.size else "—"
        settings = r["settings"]
        weights = r.get("weights_by_x")
        if weights is None:
            weights = np.atleast_2d(r["weights"])
        total = weights.shape[1]
        lit = np.count_nonzero(weights, axis=1)
        counts = [len(curve) for curve in r.get("curves", ())]
        segments = ""
        if counts:
            low, high = min(counts), max(counts)
            span = str(low) if low == high else f"{low}～{high}"
            segments = f" · 每场等分 {span} 段"
        integration = f"狭缝积分 {settings['samples']} 分区 × {settings['sub']} 子采样 = {total} 点"
        if lit.min() < total:
            active = str(lit.min()) if lit.min() == lit.max() else f"每列 {lit.min()}～{lit.max()}"
            integration += f"（{active} 点有光）"
        self._status(f"{self.scheme.currentText()} · {len(r['fields'])} 场 · {inside.sum():,} 个片内点 · "
                     f"总计 {r['total']/1000:.3f} s · 转场 {transfer/1000:.3f} s\n"
                     + integration + segments + (f" · {limited} 场补偿系数触限" if limited else "")
                     + (" · 没有片内点" if not ma.size else
                        " · 单个有效样本无法估计 MSD" if not msd.size else "")
                     + f"\n基准 {r['reference']:.5g} nm · 几何 NCEz 最大 |MA| {peak} nm · 最大 MSD {spread} nm")
        if self.log:
            self.log(f"扫描规划 · {self.scheme.currentText()} · {report}")
        with QSignalBlocker(self.field):
            first = self.field.maximum() == 1
            self.field.setMaximum(len(r["fields"]))
            if first or not inside[self.field.value()-1].any():
                self.field.setValue(1 + int(inside.any(axis=(1, 2)).argmax()))
        for b in self.exports:
            b.setEnabled(True)
        self.reset_view.setEnabled(True)
        self.canvas.setVisible(not self._mirror_detail())
        self.select()

    def save(self):
        self.settings_changed()
        if self.busy:
            self.pending_save = self.job.operation is _plan
        elif self.result is None:
            self.pending_save = True
            self.start()
        else:
            self.result_config = self.config()
            self.accept()

    def _is_3d(self):
        tab = self.tabs.currentIndex()
        return ((tab == 0 and self.nce_view.currentIndex() == 1) or
                (tab == 2 and self.track_view.currentIndex() == 1))

    def _expand_mirrors(self, expanded=False):
        self.mirror_wide.setChecked(expanded)
        self.mirror_wide.setText('恢复布局' if expanded else '展开视图')
        for w in self._compact_items:
            w.setVisible(not expanded)

    def _mirror_detail(self):
        return self.tabs.currentIndex() == 5 and self.mirror_view.currentIndex() != 0

    def _view_changed(self):
        tab = self.tabs.currentIndex()
        interactive = self._is_3d()
        self.mirror_view.setVisible(tab == 5)
        self.mirror_component.setVisible(self._mirror_detail())
        self.mirror_wide.setVisible(self._mirror_detail())
        if not self._mirror_detail() and self.mirror_wide.isChecked():
            self._expand_mirrors(False)
        if self.mirror_player is not None and not self._mirror_detail():
            self.mirror_player.hide()
        if self._canvas is not None:
            self._canvas.setVisible(self.result is not None and not self._mirror_detail())
        self.nce_view.setVisible(tab == 0)
        self.track_view.setVisible(tab == 2)
        self.section_box.setVisible(tab == 1)
        height_index = self.metric_box.findData("height")
        if tab == 1 and height_index < 0:
            self._wafer_metric = self.metric_box.currentIndex()
            self.metric_box.addItem("晶圆面形高度", "height")
        elif tab != 1 and height_index >= 0:
            if self.metric_box.currentIndex() == height_index:
                self.metric_box.setCurrentIndex(self._wafer_metric)
            self.metric_box.removeItem(height_index)
        self.metric_box.setVisible(tab in (0, 1) and not interactive)
        self.stage_box.setVisible(tab == 2 and not interactive)
        self.track_box.setVisible(tab == 2 and interactive)
        self.nce_box.setVisible(tab == 0 and interactive)
        self.all_nce.setVisible(tab == 0 and interactive)
        self.view_hint.setVisible(interactive)
        self.reset_view.setVisible(interactive)
        self.field.setEnabled(tab != 3)
        self.detail.setToolTip({
            0: _NCE_STATS if interactive else f"{_NCE_STATS}\n{_FOCUS}",
            1: f"{_NCE_STATS}\n{_FOCUS}",
            2: f"{_WS}\n{_RS}\n{_PV}" if interactive else
               f"{_WS}\n{_RS}\n时间零点为本场匀速扫描起点，负时间为前序转场和稳定段。虚线标记等分边界。",
            3: f"{_PV}\n均方根（RMS，Root Mean Square）用于表示拟合残差的大小。",
            5: f"Tx、Ty、Tz 为平移，Rx、Ry、Rz 为转动。\n{_DM}",
        }.get(tab, ""))
        self.schedule_draw()

    def _reset_view(self):
        # 切场定时器尚未触发时也必须重建默认视角。
        self._last_field = None
        self.draw()

    def _canvas_drawn(self, event):
        # 切换期间旧画布可能因窗口调整先重绘一次。
        if not self.redraw.isActive():
            self._pick_ready = True

    def schedule_draw(self):
        self._pick_ready = False
        if self.result is not None:
            if self._mirror_detail() and self.mirror_player is not None:
                # Never let the previous field be exported while the label already shows a new one.
                self.mirror_player.pause()
                self.mirror_player.export.setEnabled(False)
            self.redraw.start(45)

    def select(self):
        if self.result is None:
            return
        if self.mirror_player is not None:
            self.mirror_player.pause()
        i = self.field.value()-1
        mask = self.result["valid"][i]
        j, k = np.indices(mask.shape)
        # 边缘场的几何中心可能在片外。优先选横、纵都有一定跨度的样本，
        # 仅改变初始光标，原始采样和用户手动选点保持不变。
        coverage = np.minimum(mask.sum(axis=1)[:, None], mask.sum(axis=0)[None, :])
        enough = min(7, coverage[mask].max(initial=0))
        available = mask & (coverage >= enough)
        dist = np.where(available, (j-(len(mask)-1)/2)**2+(k-(mask.shape[1]-1)/2)**2, np.inf)
        self.point = np.unravel_index(dist.argmin(), dist.shape)
        self.schedule_draw()

    def pick(self, event):
        r = self.result
        if r is None or self._is_3d():
            return
        # 屏幕点击须等待新坐标绘制完成。直接传入数据坐标时无需等 Qt 刷新。
        if not self._pick_ready and (self.redraw.isActive() or hasattr(event, "x")):
            return
        if event.inaxes is None or event.button != 1 or event.xdata is None or event.ydata is None:
            return
        x, y = event.xdata, event.ydata
        if hasattr(event, "x"):
            # 快速切场会复用坐标轴，丢弃切换前按旧变换生成的事件。
            px, py = event.inaxes.transData.transform((x, y))
            if abs(px-event.x) > 1 or abs(py-event.y) > 1:
                return
        tab = self.tabs.currentIndex()
        if event.inaxes == self.canvas.figure.axes[0] and tab in (0, 2, 4):
            for i, f in enumerate(r["fields"]):
                if abs(x-f.x) <= 13 and abs(y-f.y) <= 16.5:
                    self.field.setValue(i+1)
                    return
        if (tab == 0 and event.inaxes == self.canvas.figure.axes[1]) or (
                tab == 1 and event.inaxes == self.canvas.figure.axes[0]):
            i = self.field.value()-1
            if r["valid"][i].any():
                d = (r["x"][i]-x)**2+(r["y"][i]-y)**2
                d[~r["valid"][i]] = np.inf
                self.point = np.unravel_index(d.argmin(), d.shape)
                # 仅移动光标，不改变坐标，连续点击取最后一点。
                self.redraw.start(45)

    def draw(self):
        self.redraw.stop()
        r = self.result
        if r is None:
            return
        tab = self.tabs.currentIndex()
        i = self.field.value()-1
        f = r["fields"][i]
        fig = self.canvas.figure
        prefix = (f"第 {i+1} 场  {'↑' if f.sign > 0 else '↓'}    中心 ({f.x:g}, {f.y:g}) mm    "
                  f"扫描 {f.start:.2f} – {f.end:.2f} ms\n")
        if self._mirror_detail():
            if self.mirror_player is None:
                from litho.ui.scanning.mirror_playback import MirrorPlayback
                self.mirror_player = MirrorPlayback(self)
                self._plot_layout.insertWidget(self._plot_layout.indexOf(self.detail), self.mirror_player, 1)
            self._point_artists = self._trajectory_axes = self._last_field = None
            three = self.mirror_view.currentIndex() == 2
            self.mirror_player.load(r, i, self.mirror_component.currentData(), three)
            tip = ('左拖旋转 · 右拖平移 · 滚轮缩放 · 金线为零位参考光路 · 虚线为零位轮廓。' if three else
                   '曲线与光标按绝对时间对齐，仅含本场匀速段。平移单位 nm，转角单位 µrad。')
            self.detail.setText(prefix+tip)
            return
        if self._is_3d() and self._last_field not in (None, i) and fig.axes:
            ax = fig.axes[0]
            detail = None
            if tab == 0 and hasattr(ax, "_nce_edge"):
                import litho.ui.scanning.scan_nce3d as scan_nce3d
                fig._all_nce = self.all_nce.isChecked()
                detail = scan_nce3d.select_field(fig, r, i, self.nce_box.currentData())
            elif tab == 2 and getattr(ax, "_track_mode", None) == self.track_box.currentData():
                detail = ax._track_select(i)
                self.canvas.draw_idle()
            if detail is not None:
                self._last_field = i
                self.detail.setText(prefix+detail)
                return
        if (tab == 0 and not self._is_3d() and self._point_artists is not None
                and self._point_artists[0] == self.metric_box.currentData()):
            detail = self._update_points(r, i)
            self._last_field = i
            self.detail.setText(prefix+detail)
            self.canvas.draw_idle()
            return
        self._last_field = i
        if tab == 2 and not self._is_3d() and self._trajectory_axes is not None:
            self.detail.setText(prefix+self._update_trajectory(r, i))
            self.canvas.draw_idle()
            return
        self._point_artists = None
        self._trajectory_axes = None
        fig.clear()
        if tab == 2 and self._is_3d():
            import litho.ui.scanning.scan_track3d as scan_track3d
            detail = scan_track3d.draw(fig, r, i, self.track_box.currentData())
        elif tab == 0 and self._is_3d():
            import litho.ui.scanning.scan_nce3d as scan_nce3d
            self.all_nce.setEnabled(not self.nce_box.currentData().endswith("_field"))
            fig._all_nce = self.all_nce.isChecked()
            fig._cache_nce = True
            detail = scan_nce3d.draw(fig, r, i, self.nce_box.currentData())
        elif tab in (0, 1):
            detail = self._points(fig, r, i, tab)
        elif tab == 2:
            detail = self._trajectory(fig, r, i)
        elif tab == 3:
            prefix = ""
            detail = self._surface(fig, r)
        elif tab == 4:
            detail = self._grid(fig, r, i)
        else:
            detail = self._commands(fig, r, i)
        self.detail.setText(prefix+detail)
        for ax in fig.axes:
            ax.tick_params(colors=INK, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#a3becd")
            for label in (ax.title, ax.xaxis.label, ax.yaxis.label):
                label.set_fontfamily(["Microsoft YaHei", "DejaVu Sans"])
                label.set_color(INK)
                label.set_fontsize(10)
        if tab == 5 and r["etc"] is not None:
            # 静态指令为零时也保留动态曲线的颜色图例。
            for tick, (_, color) in zip(fig.axes[0].get_xticklabels(), MIRROR_CHANNELS):
                tick.set_color(color)
                tick.set_fontweight("bold")
                tick.set_fontsize(9)
        self.canvas.draw_idle()

    @staticmethod
    def _wafer(ax, f):
        from matplotlib.patches import Circle, Rectangle
        ax.set(xlim=(-170, 170), ylim=(-173, 173), aspect="equal", xlabel="X / mm", ylabel="Y / mm")
        ax.add_patch(Circle((0, 0), 150, fill=False, edgecolor=INK, lw=1))
        return ax.add_patch(Rectangle((f.x-13, f.y-16.5), 26, 33, fill=False, ec=GOLD, lw=2, zorder=5))

    def _points(self, fig, r, i, tab):
        from matplotlib.patches import Circle
        f = r["fields"][i]
        left, right = fig.subplots(1, 2)
        key = self.metric_box.currentData()
        vals = r[key]
        good = r["valid"] & np.isfinite(vals)
        upper = abs(vals[good]).max(initial=1e-10)
        signed = key.endswith("ma") or key == "height"
        colors = dict(cmap="RdBu_r" if signed else "viridis",
                      vmin=-upper if signed else 0, vmax=upper)
        if tab == 0:
            frame = self._wafer(left, f)
            left.set_title("全片 " + self.metric_box.currentText() + "  / nm")
            # 缓存全片概览，避免每次选点重绘十万个散点。场内图仍逐点显示。
            if key not in self.overviews:
                image = np.full((320, 320), np.nan)
                col = (r["x"][good]+160).astype(int)
                row = (r["y"][good]+160).astype(int)
                # 每个像素选绝对值最大的样本，保留局部峰值。
                values = vals[good]
                order = np.argsort(abs(values))
                image[row[order], col[order]] = values[order]
                self.overviews[key] = image
            left.imshow(self.overviews[key], origin="lower", extent=(-160, 160, -160, 160),
                        interpolation="nearest", **colors)
            local = right
        else:
            local = left
        local.set(aspect="equal", xlim=(f.x-13, f.x+13), ylim=(f.y-16.5, f.y+16.5),
                  xlabel="X / mm", ylabel="Y / mm", title=f"第 {i+1} 场  ·  {self.metric_box.currentText()} / nm")
        local.set_facecolor("#ecf2f6")
        local.add_patch(Circle((0, 0), 150, fc="white", ec="#9eafbe", lw=.8))
        xx, yy = r["x"][i], r["y"][i]
        samples = local.scatter(xx, yy, s=9, c="#c6d6e0", linewidths=0)
        use = good[i]
        dots = local.scatter(xx[use], yy[use], c=vals[i][use], s=min(65, 1100/len(xx)),
                             marker="s", linewidths=0, **colors)
        if good.any():
            fig.colorbar(dots, ax=local, shrink=.72, pad=.04)
        j, k = self.point
        idx = i, j, k
        cursor = local.scatter(xx[j, k], yy[j, k], s=120, facecolors="none", edgecolors=GOLD,
                               lw=2, visible=bool(r["valid"][idx]))
        if tab == 0:
            self._point_artists = key, frame, samples, dots, cursor
        if not r["valid"][idx]:
            return "当前场没有片内采样点，请切换场。"
        tip = "点击全片选场，点击场内选点。"
        if tab == 1 and self.section_box.currentIndex():
            tip = self._section(local, right, r, idx)
        elif tab == 1:
            tip = "灰柱为权重，点击左图换点。"
            if key == "height":
                tip = "左图为晶圆面形高度，右图时间曲线为几何 NCEz，灰柱为权重。"
            t = r["time"][idx]
            order = np.argsort(t)
            right.plot(t[order], r["nce"][idx][order], "-o", c=TEAL, ms=4)
            right.axhline(r["ma"][idx], ls="--", color=GOLD)
            right.set(title="几何 NCEz 与 MA（虚线）", xlabel="全程时间 / ms", ylabel="NCEz / nm")
            right.grid(alpha=.18)
            axis = right.twinx()
            weights = r["weights_by_x"][k] if r.get("weights_by_x") is not None else r["weights"]
            axis.vlines(t, 0, weights, color=INK, alpha=.24, lw=4)
            axis.set(ylim=(0, weights.max()*1.4), ylabel="归一权重")
        return self._point_detail(r, idx, tip)

    def _update_points(self, r, i):
        # 指标和规划不变，全片图与色条无需重建。
        key, frame, samples, dots, cursor = self._point_artists
        xx, yy = r["x"][i], r["y"][i]
        if self._last_field != i:
            f = r["fields"][i]
            frame.set_xy((f.x-13, f.y-16.5))
            dots.axes.set(xlim=(f.x-13, f.x+13), ylim=(f.y-16.5, f.y+16.5))
            dots.axes.title.set_text(f"第 {i+1} 场  ·  {self.metric_box.currentText()} / nm")
            use = r["valid"][i] & np.isfinite(r[key][i])
            samples.set_offsets(np.column_stack((xx.ravel(), yy.ravel())))
            dots.set_offsets(np.column_stack((xx[use], yy[use])))
            dots.set_array(r[key][i][use])
        j, k = self.point
        idx = i, j, k
        cursor.set_visible(bool(r["valid"][idx]))
        if not r["valid"][idx]:
            return "当前场没有片内采样点，请切换场。"
        cursor.set_offsets((xx[j, k], yy[j, k]))
        return self._point_detail(r, idx, "点击全片选场，点击场内选点。")

    @staticmethod
    def _point_detail(r, idx, tip):
        _, j, k = idx
        return (f"行 {j+1}  列 {k+1}    高度 {_value(r['height'][idx])} nm    "
                f"NCEz MA / MSD {_value(r['ma'][idx])} / {_value(r['msd'][idx])} nm    "
                f"等效离焦 MA / MSD {_value(r['focus_ma'][idx])} / {_value(r['focus_msd'][idx])} nm    {tip}")

    def _section(self, local, ax, r, idx):
        i, j, k = idx
        if self.section_box.currentIndex() == 1:
            axis, fixed, line = "X", "Y", (i, j, slice(None))
            guide = local.axhline
        else:
            axis, fixed, line = "Y", "X", (i, slice(None), k)
            guide = local.axvline
        coord = r[axis.lower()]
        offset = r[fixed.lower()][idx]
        guide(offset, color=GOLD, ls="--", lw=1)
        values = r[self.metric_box.currentData()]
        # 保留原采样位置，让片外和缺测点处的折线断开。
        z = values[line]
        z = np.where(r["valid"][line] & np.isfinite(z), z, np.nan)
        ax.plot(coord[line], z, "-o", color=TEAL, ms=4)
        ax.axvline(coord[idx], color=GOLD, ls="--", lw=1)
        if np.isfinite(values[idx]):
            ax.plot(coord[idx], values[idx], "o", color=GOLD, ms=8)
        if not np.isfinite(z).any():
            ax.text(.5, .6, "截面无有效数据", transform=ax.transAxes, ha="center",
                    color=INK, family=["Microsoft YaHei", "DejaVu Sans"])
        ax.set(title=f"{axis}OZ 截面 · {fixed} = {offset:g} mm", xlabel=f"{axis} / mm",
               ylabel=f"Z · {self.metric_box.currentText()} / nm")
        ax.grid(alpha=.18)
        return f"固定 {fixed} 沿 {axis}，点击左图换点。"

    def _trajectory(self, fig, r, i):
        from matplotlib.collections import LineCollection
        layout = fig.add_gridspec(3, 2, width_ratios=[1.2, 1])
        ax = fig.add_subplot(layout[:, 0])
        f = r["fields"][i]
        frame = self._wafer(ax, f)
        ax.set_title("晶圆台名义轨迹 · XY")
        paths = [stage_path.segments(r, j) for j in range(len(r["fields"]))]
        for phase, label, color in _PHASES:
            parts = [p[phase][:, 1:3] for p in paths if len(p[phase]) > 1]
            ax.add_collection(LineCollection(parts, colors=color, lw=1.2, label=label))
        # 长转场或较长的稳定等待可能使名义路径越过晶圆图的默认边界。
        ax.set_xlim(min(-170, ax.dataLim.xmin-5), max(170, ax.dataLim.xmax+5))
        ax.set_ylim(min(-173, ax.dataLim.ymin-5), max(173, ax.dataLim.ymax+5))
        for number, g in enumerate(r["fields"], 1):
            ax.text(g.x+2, g.y, str(number), fontsize=7, color=INK)
        arrow = ax.annotate("", (f.x, f.y+f.exit), (f.x, f.y+f.entry),
                            arrowprops=dict(arrowstyle="->", color=INK, lw=2))
        plots = []
        for j in range(3):
            plot = fig.add_subplot(layout[j, 1])
            lines = {key: plot.plot([], [], color=color, label=label)[0] for key, label, color in _PHASES}
            dividers = LineCollection([], transform=plot.get_xaxis_transform(), colors=TEAL,
                                      lw=.7, alpha=.28, linestyles=":", zorder=1)
            plot.add_collection(dividers, autolim=False)
            plot.grid(alpha=.2)
            plots.append((plot, lines, dividers))
        plots[-1][0].set_xlabel("相对扫描起点的时间 / ms")
        self._trajectory_axes = frame, arrow, plots, paths
        return self._update_trajectory(r, i)

    def _update_trajectory(self, r, i):
        frame, arrow, plots, paths = self._trajectory_axes
        f = r["fields"][i]
        frame.set_xy((f.x-13, f.y-16.5))
        arrow.xy = f.x, f.y+f.exit
        arrow.set_position((f.x, f.y+f.entry))
        stage = self.stage_box.currentIndex()
        units = (("−Z / nm", "P (X) / μrad", "R (Y) / μrad") if stage else
                 ("Z / nm", "X 斜率 / μrad", "Y 斜率 / μrad"))
        for phase, _, _ in _PHASES:
            data = paths[i][phase]
            if stage:
                start = 3 if stage == 1 else 9
                values = data[:, start:start+3] * (-1, 1, 1)
            else:
                values = _compensation(r, i, phase, data)
            for (_, lines, _), v in zip(plots, values.T):
                lines[phase].set_data(data[:, 0] - f.start, v)
        count = len(r["curves"][i])
        boundaries = [[(t, 0), (t, 1)] for t in np.linspace(0, f.duration, count+1)[1:-1]]
        for (plot, _, dividers), unit in zip(plots, units):
            dividers.set_segments(boundaries)
            plot.relim()
            plot.autoscale_view()
            plot.set_ylabel(unit)
        plots[0][0].title.set_text(self.stage_box.currentText() + ("  ·  系数触限" if f.limited else ""))
        length = abs(f.exit-f.entry)
        return (f"金色转场 {f.transfer:.2f} ms · 灰色稳定 {r['settings']['wait']:g} ms · "
                f"青色扫描 {length:.3f} mm（含缓冲，等分 {count} 段，每段 {length/count:.3f} mm）。"
                + ("图示高度为 −Z，CSV 保留原始 Z 指令。" if stage else "合成补偿面已折算到晶圆侧。"))

    def _surface(self, fig, r):
        a = fig.add_subplot(121)
        b = fig.add_subplot(122, projection="3d")
        model = r["model"]
        x, y, z = self.surface_preview
        im = a.imshow(z, extent=(-151.25, 151.25, -151.25, 151.25), origin="lower", cmap="viridis")
        fig.colorbar(im, ax=a, shrink=.65)
        a.set(xlabel="X / mm", ylabel="Y / mm", title="晶圆原始高度 / nm")
        b.plot_surface(x, y, z, cmap="viridis", lw=0, rcount=41, ccount=41)
        direct = model.coeff is None
        name = "XYZ 直接插值" if direct else "面形曲面"
        b.set(xlabel="X / mm", ylabel="Y / mm", zlabel="Z / nm", title=name+"  ·  拖动旋转")
        center = z[len(z)//2, len(z)//2]
        text = f"采样峰谷差（PV） {np.nanmax(z)-np.nanmin(z):.5g} nm    中心 {center:.5g} nm"
        if model.count:
            text += f"    {'直接插值' if direct else '拟合'} {model.count:,} 点"
            if not direct and np.isfinite(model.rms):
                text += f"    残差 RMS {model.rms:.5g} nm"
        if model.square:
            text += "    片内样本不足，已使用整张矩阵。"
        return text

    def _commands(self, fig, r, i):
        etc = r["etc"]
        if etc is None:
            ax = fig.subplots()
            ax.set_axis_off()
            ax.set_title("当前方案未启用镜组补偿")
            return "方案①②未启用镜组补偿。选④或⑤后计算扫描规划，再切换到「三维联动」可回放。"
        commands = r["commands"][i]
        ax = fig.add_subplot(211 if commands is not None else 111)
        labels = []
        for j, (mirror, color) in enumerate(MIRROR_CHANNELS):
            start = 6*j
            labels.append(f"{mirror}\n{start+1}–{start+6}")
            ax.axvspan(start+.5, start+6.5, color=color, alpha=.055, lw=0)
            ax.bar(np.arange(start+1, start+7), etc.static[start:start+6], color=color)
            if j:
                ax.axvline(start+.5, color="#b7cfde", lw=.8)
        ax.set_xticks(np.arange(3.5, 31, 6), labels)
        ax.set(xlim=(.5, 30.5), title="五镜静态指令 · 镜号与通道编号", ylabel="归一化行程")
        if not np.any(etc.static):
            ax.axhline(0, color=INK, lw=1)
            ax.set_title("五镜静态指令（全部为零）")
        tip = "每镜依次为 Tx、Ty、Tz、Rx、Ry、Rz。上方可切换「分镜时序」或「三维联动」。"
        if commands is None:
            return tip + "本场无动态增量。"
        ax = fig.add_subplot(212)
        field = r["fields"][i]
        t = r["trajectory"][i][:, 0] - field.start
        for j, (_, color) in enumerate(MIRROR_CHANNELS):
            ax.plot(t, commands[:, 6*j:6*j+6], color=color, alpha=.8, lw=.9)
        if r["scheme"] == "4":
            ax.plot(t, commands[:, 30:], color=GOLD, alpha=.8, lw=.9)
            tip += "金色为变形镜（DM）通道 31–46。"
        ax.set(title="动态指令增量 · 颜色与上图镜号对应", xlabel="场内时间 / ms", ylabel="归一化行程")
        return tip

    def _grid(self, fig, r, i):
        ax = fig.subplots()
        self._wafer(ax, r["fields"][i])
        if "grid_dx" not in r:
            ax.set_title("暂无面内栅格数据")
            return "请在导入页选择面内栅格偏差，载入 X、Y、ΔX、ΔY 四列数据。"
        grid = r["settings"]["grid"]
        a = np.asarray(grid[::max(1, (len(grid)+9999)//10000)])
        ax.scatter(a[:, 0], a[:, 1], s=5, c="#acc2d0")
        x, y = np.array([(g.x, g.y) for g in r["fields"]]).T
        dx, dy = r["grid_dx"], r["grid_dy"]
        size = np.hypot(dx, dy)
        arrows = ax.quiver(x, y, dx, dy, size, cmap="viridis", angles="xy", scale_units="xy",
                           scale=max(size.max(), 1e-12)/18, width=.004)
        fig.colorbar(arrows, ax=ax, shrink=.8)
        ax.set_title("场中心面内偏差模长 / nm  ·  箭头已放大")
        return (f"ΔX {dx[i]:.5g} nm    ΔY {dy[i]:.5g} nm    灰点为抽样测点，凸包外取最近邻。"
                "仅作对准参考，不参与调焦。")


def edit(parent, c):
    dialog = Editor(parent, c)
    try:
        return dialog.result_config if dialog.exec() == Q.QDialog.Accepted else None
    finally:
        dialog.deleteLater()

