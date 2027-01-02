"""Opt-in physics presets. Explicit switches are the source of truth.

The mode is the last preset chosen, not an instruction to overwrite edits at run
time. Only selecting high precision explicitly resets the RCWA order policy.
"""
from copy import deepcopy
from math import isfinite

import numpy as np

LABELS = {"fast": "快速", "engineering": "工程", "high": "高精度"}
MAX_ORDER = 20
DEFAULT_RCWA_WORKERS = 20
MAX_RCWA_WORKERS = 64
RCWA_PRESET = dict(rcwa_order=10, rcwa_adaptive=True)
RCWA_METHODS = {"full": "全域", "tiles": "重叠分区近似", "hybrid": "混合近似"}


def defaults():
    return dict(precision_mode="engineering", compute_backend="cpu",
                em_on=False, **RCWA_PRESET, absorber_n=.95, absorber_k=.03,
                rcwa_method="full", rcwa_tol=.01,
                rcwa_workers=DEFAULT_RCWA_WORKERS, rcwa_eig="auto", dynamic_coating=False,
                edge_roughness_on=False, edge_rms_nm=1., edge_corr_nm=10., edge_seed=42,
                defect_on=False, defect_x_nm=0., defect_y_nm=0., defect_radius_nm=12.,
                defect_height_nm=.5, defect_depth=5,
                rcwa_tile_nm=96., rcwa_overlap=.2, rcwa_fraction=.3,
                trace_on=False, dynamic_jacobian=False, mirror_pose=[0.] * 30,
                jones_on=False, tmm_on=False, tuned_coatings=True, ml_pairs=40, image_etc_on=False,
                image_etc_span=60., image_etc_steps=9, image_cd_weight=1.,
                image_epe_weight=1., image_focus_weight=.05, image_msd_weight=.05, opt_verify_top_k=0)


OPTIONAL = set(defaults()) | {"ml_layers", "ml_substrate", "jones_map", "source_jones"}


def _switches(mode):
    if mode not in LABELS:
        raise ValueError("请选择快速、工程或高精度。")
    high = mode == "high"
    return dict(precision_mode=mode, em_on=high, trace_on=high,
                dynamic_jacobian=high, image_etc_on=high, jones_on=mode != "fast",
                tmm_on=mode != "fast", mask3d_on=not high)


def legacy_rcwa_defaults(c):
    """旧电磁配置可能只保存截断阶数，缺项沿用原求解器默认值。"""
    if c.get("em_on") is True or "rcwa_order" in c or "rcwa_adaptive" in c:
        return dict(rcwa_order=3, rcwa_adaptive=False)
    return {}


def preset(c, mode):
    out = {**defaults(), **legacy_rcwa_defaults(c), **deepcopy(c), **_switches(mode)}
    if mode == "high":
        out.update(RCWA_PRESET)
    pol = c.get("polarization", "unpolarized")
    out["polarization"] = ("scalar" if mode == "fast" else
                           "unpolarized" if pol == "scalar" else pol)
    return out


def engineering_example():
    """新建工程的可测 H/V 标准样片，保留旧文件及显式输入的原始值。"""
    from .config import defaults as base
    return dict(preset(base(), "engineering"), cd=32., gap=32., count=2, length=110.,
                dose=37., target="both")


def benchmark(c=None):
    """A complete small, periodic local simulation. Never crop a user's CAD."""
    from litho.core import config
    d = preset(config.defaults(), "high")
    d.update(size=96., n=128, pattern="V", cd=32., gap=64., count=1, target="V",
             length=96., dose=65., source="point", source_count=1, scan_count=1,
             rounds=1, smo_mode="locked", smo_expand=False, opt_verify_top_k=3,
             focus_span=120., focus_steps=17, rcwa_order=5, rcwa_adaptive=False,
             scan12c={"extent": "single"})
    if c:
        d["compute_backend"] = c.get("compute_backend", "cpu")
    return d


def required_orders(c, beams):
    """Exact largest absolute index reaching a disk for each illumination.

    For a given axis the largest extent occurs on the closest integer line
    along the other axis. Use the same inclusive boundary as Optics._path.
    """
    f = c.get("size", 256.) * c.get("na", .33) / c.get("wavelength", 13.5)
    centers = np.asarray(beams, float)[:, :2] * f
    nearest = centers - np.rint(centers)
    half = np.sqrt(np.maximum(0., (1 + 3e-12)*f**2 - nearest[:, ::-1]**2))
    return np.floor(np.max(np.abs(centers) + half, axis=1)).astype(int)


def solver_orders(c, beams):
    """分区法在物理尺寸按像素对齐的局部周期上做模态截断。"""
    if c.get("rcwa_method", "full") != "full":
        from litho.imaging.rcwa_tiles import tile_geometry
        n = c.get("n", 256)
        side, _, _ = tile_geometry(c, n)
        c = dict(c, size=c.get("size", 256.) * side / n)
    return required_orders(c, beams)


def required_order(c):
    from litho.imaging.source import samples
    return int(solver_orders(c, samples(c)).max())


def check_coverage(c, beams):
    required = int(solver_orders(c, beams).max())
    limit = c.get("rcwa_order", 3)
    if required > limit:
        local = c.get("rcwa_method", "full") != "full"
        raise ValueError(
            ("局部周期" if local else "此窗口") +
            f"的通光级次至少需要 ±{required}，当前 RCWA 只保留 ±{limit}。"
            + ("请增大截断阶数，或" if required <= MAX_ORDER else f"已超出 ±{MAX_ORDER} 上限，请")
            + ("减小分区边长。" if local else "选取实际重复周期，或切换到重叠分区近似。")
            + "也可切换至工程模式或载入「小窗口算例」。"
            "增加像素数不会改变所需阶数。")
    return required


def _table(data, tail, name):
    try:
        a = np.asarray(data)
        if (a.ndim != len(tail) + (2 if name == "Jones 瞳" else 1)
                or a.shape[-len(tail):] != tail or not a.size
                or a.dtype.kind not in "uif" or not np.isfinite(a).all()):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须为有限实数表，末维形状为 {tail}。") from exc
    return a


def validate_rcwa(c):
    if c.get("rcwa_eig", "auto") not in ("auto", "cpu", "gpu"):
        raise ValueError("rcwa_eig 须为 auto、cpu 或 gpu。")
    workers = c.get("rcwa_workers", DEFAULT_RCWA_WORKERS)
    if type(workers) is not int or not 0 <= workers <= MAX_RCWA_WORKERS:
        raise ValueError(f"rcwa_workers 需要 0 至 {MAX_RCWA_WORKERS} 的整数。")
    method = c.get("rcwa_method", "full")
    if not isinstance(method, str) or method not in RCWA_METHODS:
        raise ValueError("未知的 RCWA 求解方式。")
    if type(c.get("rcwa_adaptive", False)) is not bool:
        raise ValueError("rcwa_adaptive 须为布尔值。")
    h = c.get("rcwa_order", 3)
    if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or not 1 <= h <= MAX_ORDER:
        raise ValueError(f"rcwa_order 须为 1 至 {MAX_ORDER} 的整数。")
    for key, lo, hi in (("rcwa_tol", 1e-6, .2), ("rcwa_tile_nm", 8., 32768.),
                        ("rcwa_overlap", .05, .4), ("rcwa_fraction", .01, 1.)):
        if key in c and (type(c[key]) not in (float, int) or not lo <= c[key] <= hi):
            raise ValueError(f"{key} 必须在 {lo:g} 与 {hi:g} 之间。")


def validate(c):
    validate_rcwa(c)
    for k, lo, hi in (("edge_rms_nm", 0., 100.), ("edge_corr_nm", .1, 1e4),
                      ("defect_x_nm", -32768., 32768.), ("defect_y_nm", -32768., 32768.),
                      ("defect_radius_nm", .1, 32768.), ("defect_height_nm", -10., 10.)):
        if k in c and (type(c[k]) not in (int, float) or not lo <= c[k] <= hi):
            raise ValueError(f"{k} 必须在 {lo:g} 与 {hi:g} 之间。")
    if c.get("precision_mode", "engineering") not in LABELS:
        raise ValueError("未知的计算精度配置。")
    if c.get("compute_backend", "cpu") not in ("auto", "cpu", "gpu"):
        raise ValueError("计算后端须为自动、CPU 或 GPU。")
    for k in ("trace_on", "dynamic_jacobian", "em_on", "jones_on", "tmm_on", "tuned_coatings",
              "image_etc_on", "dynamic_coating", "edge_roughness_on", "defect_on"):
        if k in c and type(c[k]) is not bool:
            raise ValueError(f"{k} 须为布尔值。")
    for key, lo, hi in (("ml_pairs", 0, 500), ("edge_seed", 0, 2147483647), ("defect_depth", 1, 1000),
                        ("image_etc_steps", 3, 41), ("opt_verify_top_k", 0, 100000)):
        if key in c and (type(c[key]) is not int or not lo <= c[key] <= hi):
            raise ValueError(f"{key} 须为 {lo} 至 {hi} 的整数。")
    for k in ("absorber_n", "absorber_k", "image_etc_span", "image_cd_weight",
              "image_epe_weight", "image_focus_weight", "image_msd_weight"):
        if k in c and (type(c[k]) not in (float, int) or not isfinite(c[k]) or c[k] < 0
                       or (k in ("absorber_n", "image_etc_span") and c[k] == 0)):
            raise ValueError(f"请检查 {k} 的数值和单位。")
    if c.get("image_etc_on") and not c.get("image_msd_weight",0.) and not any(c.get(k, 1.) for k in
            ("image_cd_weight", "image_epe_weight", "image_focus_weight")):
        raise ValueError("成像质量 ETC 的权重不能全部为零。")
    if "mirror_pose" in c:
        _table([c["mirror_pose"]], (30,), "五镜位姿")
    if c.get("jones_map") is not None and np.size(c["jones_map"]):
        _table(c["jones_map"], (2, 2, 2), "Jones 瞳")
    if c.get("source_jones") is not None and np.size(c["source_jones"]):
        s = _table(c["source_jones"], (2, 2), "逐源偏振")
        if np.any(np.all(s == 0, axis=(1, 2))):
            raise ValueError("逐源偏振不能是零向量。")
    if "ml_layers" in c or "ml_substrate" in c:
        from litho.imaging.multilayer import reflection
        reflection(c, 0.)
    return c


def describe(c):
    mode = c.get("precision_mode", "engineering")
    modified = any(c.get(k, False) != v for k, v in _switches(mode).items()
                   if k != "precision_mode")
    pol = c.get("polarization", "unpolarized")
    modified |= (mode == "fast") != (pol == "scalar")
    measured = c.get("jones_on") and c.get("jones_map") is not None and len(c["jones_map"])
    polarized = c.get("jones_on") and c.get("source_jones") is not None and len(c["source_jones"])
    if pol == "scalar" and (c.get("em_on") or c.get("jones_on") or c.get("tmm_on")):
        pol = "unpolarized"
    parts = [LABELS[mode] + (" · 自定" if modified else ""),
             "逐源偏振" if polarized else {"scalar":"标量", "x":"X 线偏振",
                                     "y":"Y 线偏振", "unpolarized":"非偏振矢量"}[pol]]
    if measured:
        parts.append("导入 Jones 瞳")
    elif c.get("tmm_on"):
        parts.append("逐场镜姿镀膜" if c.get("dynamic_coating") else "六镜膜系近似")
    if c.get("edge_roughness_on"):
        parts.append("掩模边缘粗糙度")
    if c.get("defect_on"):
        parts.append("膜内缺陷近似")
    if c.get("em_on"):
        method = RCWA_METHODS[c.get("rcwa_method", "full")]
        order = f"±{c.get('rcwa_order', 3)}"
        if c.get("rcwa_adaptive"):
            order = f"自适应上限 {order} / 容差 {c.get('rcwa_tol', .01):.3g}"
        parts.append(f"{method} RCWA {order}")
    else:
        parts.append("几何阴影" if c.get("mask3d_on", True) else "薄掩模")
    if c.get("trace_on"):
        parts.append("六镜追迹")
    if c.get("dynamic_jacobian"):
        parts.append("动态灵敏度" if not c.get("scan12c", {}).get("objective_matrix") else "导入灵敏度")
    if c.get("image_etc_on"):
        parts.append("成像质量 ETC")
    return "  ·  ".join(parts)
