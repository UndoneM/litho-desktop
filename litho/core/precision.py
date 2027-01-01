"""V2.0 opt-in physics presets. Explicit switches are the source of truth.

The mode is the last preset chosen, not an instruction to overwrite edits at run
time. Missing switches reproduce the previous desktop engine and CPU numerics.
"""
from copy import deepcopy
from math import isfinite

import numpy as np

LABELS = {"fast": "快速", "engineering": "工程", "high": "高精度"}


def defaults():
    return dict(precision_mode="engineering", compute_backend="cpu",
                em_on=False, rcwa_order=3, absorber_n=.95, absorber_k=.03,
                trace_on=False, dynamic_jacobian=False, mirror_pose=[0.] * 30,
                jones_on=False, tmm_on=False, tuned_coatings=True, ml_pairs=40, image_etc_on=False,
                image_etc_span=60., image_etc_steps=9, image_cd_weight=1.,
                image_epe_weight=1., image_focus_weight=.05, opt_verify_top_k=0)


OPTIONAL = set(defaults()) | {"ml_layers", "ml_substrate", "jones_map", "source_jones"}


def _switches(mode):
    if mode not in LABELS:
        raise ValueError("请选择快速、工程或高精度。")
    high = mode == "high"
    return dict(precision_mode=mode, em_on=high, trace_on=high,
                dynamic_jacobian=high, image_etc_on=high, jones_on=mode != "fast",
                tmm_on=mode != "fast", mask3d_on=not high)


def preset(c, mode):
    out = {**defaults(), **deepcopy(c), **_switches(mode)}
    pol = c.get("polarization", "unpolarized")
    out["polarization"] = ("scalar" if mode == "fast" else
                           "unpolarized" if pol == "scalar" else pol)
    return out


def benchmark(c=None):
    """A complete small, periodic local simulation. Never crop a user's CAD."""
    from litho.core import config
    d = preset(config.defaults(), "high")
    d.update(size=96., n=128, pattern="V", cd=32., gap=64., count=1, target="V",
             length=96., dose=65., source="point", source_count=1, scan_count=1,
             rounds=1, smo_mode="locked", smo_expand=False, opt_verify_top_k=3,
             focus_span=120., focus_steps=17, rcwa_order=5,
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


def required_order(c):
    from litho.imaging.source import samples
    return int(required_orders(c, samples(c)).max())


def check_coverage(c, beams):
    required = int(required_orders(c, beams).max())
    limit = c.get("rcwa_order", 3)
    if required > limit:
        raise ValueError(
            f"此窗口的通光级次至少需要 ±{required}，当前 RCWA 只保留 ±{limit}。"
            + ("请增大截断阶数，或" if required <= 7 else "已超出 ±7 上限，请")
            + "在 CAD 中选取更小的周期单元。也可切换至工程模式或载入「小窗口算例」。"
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


def validate(c):
    if c.get("precision_mode", "engineering") not in LABELS:
        raise ValueError("未知的计算精度配置。")
    if c.get("compute_backend", "cpu") not in ("auto", "cpu", "gpu"):
        raise ValueError("计算后端须为自动、CPU 或 GPU。")
    for k in ("trace_on", "dynamic_jacobian", "em_on", "jones_on", "tmm_on", "tuned_coatings", "image_etc_on"):
        if k in c and type(c[k]) is not bool:
            raise ValueError(f"{k} 须为布尔值。")
    for key, lo, hi in (("rcwa_order", 1, 7), ("ml_pairs", 0, 500),
                        ("image_etc_steps", 3, 41), ("opt_verify_top_k", 0, 100000)):
        if key in c and (type(c[key]) is not int or not lo <= c[key] <= hi):
            raise ValueError(f"{key} 须为 {lo} 至 {hi} 的整数。")
    for k in ("absorber_n", "absorber_k", "image_etc_span", "image_cd_weight",
              "image_epe_weight", "image_focus_weight"):
        if k in c and (type(c[k]) not in (float, int) or not isfinite(c[k]) or c[k] < 0
                       or (k in ("absorber_n", "image_etc_span") and c[k] == 0)):
            raise ValueError(f"请检查 {k} 的数值和单位。")
    if c.get("image_etc_on") and not any(c.get(k, 1.) for k in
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
        parts.append("六镜膜系近似")
    parts.append(f"RCWA ±{c.get('rcwa_order', 3)}" if c.get("em_on") else
                 "几何阴影" if c.get("mask3d_on", True) else "薄掩模")
    if c.get("trace_on"):
        parts.append("六镜追迹")
    if c.get("dynamic_jacobian"):
        parts.append("动态灵敏度" if not c.get("scan12c", {}).get("objective_matrix") else "导入灵敏度")
    if c.get("image_etc_on"):
        parts.append("成像质量 ETC")
    return "  ·  ".join(parts)
