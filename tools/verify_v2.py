r"""V2 小窗口独立交叉验证，在仓库根目录加载环境后运行。

    $env:PYTHONPATH = (Resolve-Path .deps).Path
    python -B -m tools.verify_v2 --report
    python -B -m tools.verify_v2 film rcwa_uniform

退出码 1 表示失败，2 表示仅有覆盖缺口，0 表示所选项全部通过。
--report 只写 tmp/v210/qa/verify_v2.json。无需 GUI、安装或外部数据。
"""
import argparse
from copy import deepcopy
from importlib import import_module
import json
from math import comb
import os
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np

BASE = dict(n=128, size=64., wavelength=13.5, na=.33, mag=4., angle=6.,
            compute_backend="cpu", source="point", polarization="x",
            scan_on=False, mask3d_on=False, apo_on=False, pupil_on=False,
            flare_on=False, oob_on=False, jitter_on=False, stochastic_on=False,
            pattern="V", target="V", count=1, length=64., cd=24., gap=40.,
            resist_on=True, blur=0., dose=34., threshold=12., contrast=8.)
TAU = 2*np.pi
CASES = {}
QA = Path(__file__).resolve().parents[1]/"tmp/v210/qa"


class Gap(Exception):
    """接口尚未上线，或设备明确不可用。"""


def case(fn):
    CASES[fn.__name__] = fn
    return fn


def module(name):
    path = "litho." + name
    try:
        return import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name != path:
            raise
        raise Gap(f"缺少 {path}") from exc


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def error(actual, ref, tol=2e-11):
    a, b = np.asarray(actual), np.asarray(ref)
    require(a.shape == b.shape, f"形状 {a.shape}，期望 {b.shape}")
    d = float(np.max(np.abs(a-b)))
    require(d <= tol, f"最大绝对误差 {d:.6g}，上限 {tol:g}")
    return d


@case
def presets():
    p = module("core.precision")
    config = module("core.config")
    require(p.defaults()["tuned_coatings"] is True, "逐镜调谐默认值不符")
    manual = config.validate(p.preset(dict(BASE, tuned_coatings=False), "engineering"))
    require(manual["tuned_coatings"] is False, "预设覆盖了调谐开关")
    legacy = config.validate(dict(pattern="V", polarization="y", mask3d_on=False))
    require(legacy["polarization"] == "y" and not legacy["mask3d_on"]
            and not any(legacy.get(k) for k in ("em_on", "trace_on", "jones_on", "tmm_on",
                                               "dynamic_jacobian", "image_etc_on")),
            "旧配置被自动套用预设")
    old = dict(BASE, polarization="y", ml_layers=[], rcwa_order=2)
    before = deepcopy(old)
    for name in ("fast", "engineering", "high"):
        c = p.preset(old, name)
        require(c is not old and old == before and c["precision_mode"] == name, name)
        require((c["polarization"] == "scalar") == (name == "fast"), "偏振 " + name)
        for key in ("jones_on", "tmm_on", "em_on", "trace_on",
                    "dynamic_jacobian", "image_etc_on"):
            expected = name == "high" or (name == "engineering" and key in ("jones_on", "tmm_on"))
            require(c[key] == expected, f"{name} {key}")
        summary = p.describe(c)
        require(any("一" <= ch <= "鿿" for ch in summary), f"缺少中文摘要 {summary}")
    for c in (old, dict(p.preset(old, "high"), em_on=False, tmm_on=False,
                        polarization="y", compute_backend="cpu")):
        validated = config.validate(c)
        for key in ("polarization", "ml_layers", "rcwa_order", "compute_backend",
                    "em_on", "tmm_on"):
            if key in c:
                require(validated.get(key) == c[key], f"校验覆盖手动值 {key}")
    for h in (1, 8, 20):
        p.validate(dict(BASE, rcwa_order=h))
    for h in (0, 21, 2.5, True):
        try:
            p.validate(dict(BASE, rcwa_order=h))
        except ValueError:
            continue
        raise AssertionError(f"接受了非法阶数 {h}")
    return {"modes": 3, "manual": True, "legacy": True}


def dft(n):
    t = np.arange(n)
    return np.exp(-1j*TAU*np.outer(t, t)/n)


def fft_test(mode):
    backend = module("imaging.compute_backend")
    c = dict(compute_backend=mode)
    status = backend.backend_status(c)
    rng = np.random.default_rng(2048)
    a = (rng.normal(size=(2, 7, 10)) + 1j*rng.normal(size=(2, 7, 10)))[:, :, ::2]
    original = a.copy()
    if mode == "gpu" and not status["available"]:
        try:
            backend.fft2(a, c)
        except RuntimeError as exc:
            raise Gap(f"强制 GPU 不可用，已拒绝静默回退。{exc}") from exc
        raise AssertionError("强制 GPU 不可用却返回了结果")
    expected = ("gpu" if status["gpu_available"] else "cpu") if mode == "auto" else mode
    require(status["active"] == expected and status["available"], str(status))
    b = backend.fft2(a, c)
    forward = error(b, dft(7) @ original @ dft(5))
    inverse = error(backend.fft2(b, c, inverse=True), original)
    error(a, original, 0.)
    return dict(active=expected, device=status["device"], forward=forward, inverse=inverse)


@case
def cpu():
    return fft_test("cpu")


@case
def auto():
    return fft_test("auto")


@case
def gpu():
    result = fft_test("gpu")
    backend = module("imaging.compute_backend")
    # 不替换计算，记录真实调用，防止只在 FFT 单测中用 GPU。
    calls = []
    fft2 = backend.fft2

    def observe(a, c, inverse=False):
        calls.append((c.get("compute_backend"), inverse))
        return fft2(a, c, inverse=inverse)

    with patch.object(backend, "fft2", observe):
        result["image"] = vector_test("gpu")
    require(set(calls) == {("gpu", False), ("gpu", True)}, "成像未调用强制 GPU 正逆变换")
    result["fft_calls"] = len(calls)
    return result


def lift(x, y):
    # 入射面与方位基分解，再将径向单位矢量沿球面转动。
    r = np.hypot(x, y)
    u, v = (x/r, y/r) if r else (1., 0.)
    z = np.sqrt(1-r*r)
    return np.outer([z*u, z*v, -r], [u, v]) + np.outer([-v, u, 0.], [-v, u])


def vector_test(mode):
    optics = module("imaging.optics")
    # 斜向三束相干合成，额外二次谐波在瞳外。首像素中心为相位原点。
    y, x = np.indices((BASE["n"],)*2)
    t = TAU*(x-y)/BASE["n"] + .37
    mask = .5 + .32*np.cos(t) + .08*np.sin(2*t)
    s = BASE["wavelength"]/BASE["size"]
    peak = {}
    for pol, indices in (("scalar", [None]), ("x", [0]), ("y", [1]), ("unpolarized", [0, 1])):
        c = dict(BASE, polarization=pol, compute_backend=mode)
        engine = optics.Optics(c, mask)
        errors = []
        for f in (-31., 0., 57.):
            ref = np.zeros_like(mask)
            for i in indices:
                field = 0.
                for m, a in ((-1, .16), (0, .5), (1, .16)):
                    v = np.ones(1) if i is None else lift(m*s, -m*s)[:, i]
                    phase = -TAU*f*np.sqrt(1-2*(m*s)**2)/c["wavelength"] - m*t
                    field += a*v[:, None, None]*np.exp(1j*phase)
                ref += np.sum(abs(field)**2, axis=0)/len(indices)
            errors.append(error(engine.image(f), ref))
        peak[pol] = max(errors)
    return peak


@case
def vector():
    return vector_test("cpu")


def film_ref(s, layers, substrate, wl):
    """切向 E/H 特征矩阵，从基底回推到真空，验证复数而非仅反射率。"""
    def admittance(n):
        q = np.sqrt(complex(n*n - s*s))
        return q, n*n/q

    result = []
    for k, y0 in enumerate(admittance(1.)):
        state = np.array([1., admittance(substrate)[k]])
        for n, thickness in reversed(layers):
            q, yp = admittance(n)
            y = (q, yp)[k]
            phase = TAU*q*thickness/wl
            a, b = np.cos(phase), -1j*np.sin(phase)
            state = np.array([[a, b/y], [b*y, a]]) @ state
        e, h = state
        result.append((y0*e-h)/(y0*e+h))
    return np.array(result)


@case
def film():
    reflection = module("imaging.multilayer").reflection
    bare = dict(ml_layers=[], ml_substrate=[1.5, 0])
    normal = error(reflection(bare, 0.), [-.2, -.2])
    brewster = error(reflection(bare, 1.5/np.hypot(1, 1.5))[1], 0.)
    angles = np.array([[0., -.18], [.37, 1.04]])
    errors = {}
    for name, c, layers, sub, wl in (
        ("single", dict(bare, ml_layers=[[.91, .016, 8.3]]), [(.91+.016j, 8.3)], 1.5, 14.2),
        ("default", {}, [(.999+.00182j, 4.17), (.923+.00622j, 2.78)]*40, .999+.00182j, 13.5)
    ):
        ref = np.array([film_ref(s, layers, sub, wl) for s in angles.flat])
        actual = np.asarray(reflection(c, angles, wavelength=wl))
        errors[name] = error(actual, ref.T.reshape(2, *angles.shape))
    return dict(normal=normal, brewster=brewster, **errors)


def measured(u, v):
    return np.array([[.65+.12j*u, .15j-.12*v], [.1*(1+u*v), .4+.2*v-.15j*u]])


def as_pairs(a):
    a = np.asarray(a)
    return np.stack((a.real, a.imag), axis=-1).tolist()


def film_xy(sx, sy, rs, rp):
    radius = np.hypot(sx, sy)
    u = np.array([sx, sy])/radius if radius else np.array([1., 0.])
    return rs*np.eye(2) + (rp-rs)*np.outer(u, u)


@case
def jones():
    j = module("imaging.jones")
    x, y = np.array([0., .13, -.25]), np.array([0., -.21, .09])
    z = np.sqrt(1-x*x-y*y)
    mask = np.tile([[.8, .3j], [.15, .6]], (len(x), 1, 1))
    src = np.array([1., 2j])
    table = as_pairs([[measured(u, v) for u in (-1, 1)] for v in (-1, 1)])
    c = dict(BASE, jones_on=True, source_jones=as_pairs([src]), tmm_on=True,
             ml_layers=[], ml_substrate=[1.6, .02])
    c["jones_map"] = table
    expected = []
    for a, b, m in zip(x, y, mask):
        pupil = measured(a/c["na"], b/c["na"])
        expected.append(lift(a, b) @ pupil @ m @ src/np.sqrt(5))
    field = np.array(expected).T
    return dict(measured=error(j.vectors(c, x, y, z, 0, mask), field),
                power=error(j.clear_power(c, x, y, z, 0, mask), np.sum(abs(field)**2, axis=0)))


PERIODS = (6.960, 6.970, 7.748, 7.143, 7.123, 6.944)


def six_ref(pupil, layers, substrate, *, na=.33, tuned=False):
    """从公开处方脚本取七段射线，全局 xyz 中用镜面法线反射电场。

    不调用引擎的追迹、偏振基变换或反射系数。切向电场约定下，法线
    Householder 反射保留切向方向，故 s、p 的复振幅都无需额外负号。
    """
    from tools import trace_mirror_reference as ref

    start = np.tile([0., ref.MASK_Y, 0.], (len(pupil), 1))
    # 小口径取内圈，超处方口径只将镀膜映射到中心场满 0.33。
    dxy = -start[:, :2]/np.hypot(ref.MASK_Y, ref.PUPIL_DZ) - min(na, .33)*ref.MAG*pupil
    d = np.column_stack((dxy, np.sqrt(1-np.sum(dxy**2, axis=1))))
    _, rays = ref.trace(start, d)
    fields = []
    angles = np.empty((6, len(pupil)))
    for k, path in enumerate(rays.transpose(1, 0, 2)):
        field = lift(*path[0, :2])
        for i, (incoming, outgoing) in enumerate(zip(path, path[1:])):
            normal = incoming-outgoing
            normal /= np.linalg.norm(normal)
            s = np.cross(normal, incoming)
            angles[i, k] = np.linalg.norm(s)
            s /= np.linalg.norm(s)
            # 直接按各镜实际 Si/Mo 厚度构造特征矩阵，真空波长固定。
            stack = layers
            if tuned:
                stack = [(.999+.00182j, .6*PERIODS[i]), (.923+.00622j, .4*PERIODS[i])]*40
            rs, rp = film_ref(angles[i, k], stack, substrate, 13.5)
            field = rp*field + (rs-rp)*np.outer(s, s @ field)
            field -= 2*np.outer(normal, normal @ field)
        fields.append(lift(*path[-1, :2]).T @ field)
    return np.asarray(fields), np.rad2deg(np.arcsin(angles))


@case
def mirror_tmm():
    j = module("imaging.jones")
    pupil = np.array([[0., 0.], [.25, .50], [-.72, .12], [.5, 0.], [0., -.45],
                      [.6, .8], [0., -1.], [-1., 0.]])
    shared = [(.999+.00182j, 4.17), (.923+.00622j, 2.78)]*40
    custom = [(.88+.021j, 2.6), (1.14+.004j, 3.5)]
    imported = dict(ml_layers=[[n.real, n.imag, d] for n, d in custom],
                    ml_substrate=[1.6, .02], ml_pairs=3)
    silicon = .999+.00182j
    errors = {}
    power = {}
    for key, cfg, layers, sub, tuned in (
        ("bare", dict(ml_layers=[], ml_substrate=[1.6, .02]), [], 1.6+.02j, False),
        ("stack", {}, None, silicon, True),
        ("shared", dict(tuned_coatings=False), shared, silicon, False),
        ("enabled", dict(tuned_coatings=True), None, silicon, True),
        ("small", dict(na=.22), None, silicon, True),
        ("large", dict(na=.45), None, silicon, True),
        ("import_on", dict(imported, tuned_coatings=True), custom, 1.6+.02j, False),
        ("import_off", dict(imported, tuned_coatings=False), custom, 1.6+.02j, False),
        ("zero_pairs", dict(ml_pairs=0, ml_substrate=[1.6, .02]), [], 1.6+.02j, False)
    ):
        c = dict(BASE, tmm_on=True, **cfg)
        before = deepcopy(c)
        x, y = c["na"]*pupil.T
        z = np.sqrt(1-x*x-y*y)
        m, angles = six_ref(pupil, layers, sub, na=c["na"], tuned=tuned)
        expected = np.stack([lift(a, b) @ v for a, b, v in zip(x, y, m)])
        field = np.stack([j.vectors(dict(c, polarization=pol),
                                    x, y, z, 0).T for pol in ("x", "y")], axis=2)
        require(c == before, f"{key} 原始膜层被修改")
        scale = abs(expected).max()
        errors[key+"_relative"] = error(field/scale, expected/scale, 1e-8)
        power[key] = float(np.sum(abs(field[0])**2)/2)
    return dict(chief_deg=angles[:, 0].round(6).tolist(), tuned_power=power["stack"],
                shared_power=power["shared"], **errors)


@case
def coating_grid():
    """同一批瞳点先逐光线计算，再触发默认大视野插值，含圆周、两种膜系。"""
    coating = module("imaging.coating_pupil")
    rng = np.random.default_rng(123)
    theta = rng.uniform(0, TAU, 160)
    r = np.sqrt(rng.uniform(0, 1, len(theta)))
    r[-16:] = 1.
    pupil = np.column_stack((np.cos(theta), np.sin(theta)))*r[:, None]
    result = {}
    for tuned in (True, False):
        c = dict(BASE, size=768., tuned_coatings=tuned)
        shared = [(.999+.00182j, 4.17), (.923+.00622j, 2.78)]*40
        expected, _ = six_ref(pupil, shared, .999+.00182j, tuned=tuned)
        xy = .33*pupil.T
        scale = abs(expected).max()
        for mode, size in (("direct", 64.), ("dense", 768.)):
            field = coating.sample(dict(c, size=size), *xy)
            result[f"{mode}_{tuned}"] = error(field/scale, expected/scale, 1e-8)
    return result


@case
def coating_image():
    """三束斜光栅实测逐镜开关在 Optics 中的清场归一、偏振、相位与缓存。"""
    optics = module("imaging.optics")
    y, x = np.indices((128, 128))
    phase = TAU*(x+y)/128
    mask = .5 + .32*np.cos(phase)
    s = np.arange(-1, 2)*13.5/64
    pupil = np.column_stack((s, s))/.33
    shared = [(.999+.00182j, 4.17), (.923+.00622j, 2.78)]*40
    images, errors = [], []
    for state in (None, False, True):
        c = dict(BASE, tmm_on=True)
        if state is not None:
            c["tuned_coatings"] = state
        matrices, _ = six_ref(pupil, shared, .999+.00182j, tuned=state is not False)
        field = 0.
        for i, a in enumerate((.16, .5, .16)):
            vec = lift(s[i], s[i]) @ matrices[i, :, 0]
            field += a*vec[:, None, None]*np.exp(-1j*(i-1)*phase)
        expected = np.sum(abs(field)**2, axis=0)/np.linalg.norm(matrices[1, :, 0])**2
        image = optics.Optics(c, mask).image()
        errors.append(error(image, expected, 2e-11))
        images.append(image)
    error(images[0], images[2])
    change = float(abs(images[0]-images[1]).max())
    require(change > 1e-4, "调谐切换未影响像面")
    return dict(peak=max(errors), switch_delta=change)


@case
def mask_coating():
    """投影镜调谐不改变掩模。默认膜堆显式展开后应给出相同复衍射级。"""
    rcwa = module("imaging.rcwa")
    mask = np.zeros((16, 16))
    mask[1:9, 4:11] = 1
    c = dict(BASE, rcwa_order=2, rcwa_adaptive=False, mask_height=23., em_on=True, tmm_on=True)
    explicit = dict(c, ml_layers=[[.999, .00182, 4.17], [.923, .00622, 2.78]]*40)
    ref = rcwa.solve(explicit, mask, .31, -.42)
    return {str(tuned): error(rcwa.solve(dict(c, tuned_coatings=tuned), mask, .31, -.42),
                              ref, 1e-9) for tuned in (True, False)}


@case
def jones_image():
    """同方向两个独立偏振态，透过率不同，全局清场归一后检验逐源图。"""
    optics = module("imaging.optics")
    module("imaging.jones")
    src = np.array([[1., 0.], [1., -1j]])
    weights = np.array([.25, .75])
    c = dict(BASE, jones_on=True, source="custom", source_jones=as_pairs(src),
             source_points=[[0., 0., 1.], [0., 0., 3.]],
             jones_map=as_pairs([[measured(u, v) for u in (-1, 1)] for v in (-1, 1)]))
    t = np.tile(TAU*np.arange(c["n"])/c["n"], (c["n"], 1))
    mask = .5 + .3*np.cos(t)
    clear, parts = [], []
    for state in src:
        state = state/np.linalg.norm(state)
        clear.append(np.linalg.norm(measured(0., 0.) @ state)**2)
        field = 0.
        for m, a in ((0, .5), (-1, .15), (1, .15)):
            x = m*c["wavelength"]/c["size"]
            vec = lift(x, 0.) @ measured(x/c["na"], 0.) @ state
            field += a*vec[:, None, None]*np.exp(-1j*m*t)
        parts.append(np.sum(abs(field)**2, axis=0))
    parts = np.asarray(parts)/(weights @ clear)
    engine = optics.Optics(c, mask)
    return dict(parts=error(engine.components(), parts),
                image=error(engine.image(), np.einsum("i,ijk->jk", weights, parts)))


EM = dict(BASE, em_on=True, rcwa_order=2, rcwa_adaptive=False, mask_height=23., absorber_n=.95,
          absorber_k=.03, ml_layers=[[.92, .015, 5.7]], ml_substrate=[1.47, .01])


def uniform_ref(c, sx, sy, opened):
    # 横向场以负指数合成，正角的主光线向 +轴传播。源坐标仍按正号叠加。
    chief = -np.sin(np.deg2rad(c["angle"]))
    axis = c.get("mask_axis", "x")
    x = sx*c["na"]/c["mag"] + (chief if axis == "x" else 0.)
    y = sy*c["na"]/c["mag"] + (chief if axis == "y" else 0.)
    material = 1. if opened else complex(c["absorber_n"], c["absorber_k"])
    layers = [(material, c["mask_height"])]
    layers += [(complex(n, k), d) for n, k, d in c["ml_layers"]]
    return film_xy(x, y, *film_ref(np.hypot(x, y), layers, complex(*c["ml_substrate"]),
                                    c["wavelength"]))


@case
def coverage():
    """逐个整数点穷举入瞳的最大方形阶数，含离轴、边界和超出 h=7 的窗口。"""
    p = module("core.precision")
    optics = module("imaging.optics")
    y, x = np.mgrid[-20:21, -20:21]
    needed = []
    for size, sx, sy in ((64., .85, 0.), (81., -.46, .78), (135., 0., .3),
                         (13.5*3/.33, 0., 0.), (256., .72, -.15)):
        c = dict(EM, size=size, source="custom", source_points=[[sx, sy, 1.]])
        scale = 13.5/(size*.33)
        passed = np.hypot(x*scale+sx, y*scale+sy) <= 1+1.5e-12
        h = int(np.maximum(abs(x), abs(y))[passed].max())
        require(p.required_order(c) == h, f"{size} nm 窗口应覆盖 ±{h}")
        needed.append(h)
        c["rcwa_order"] = min(20, h-1)
        try:
            optics.Optics(c, np.ones((128, 128))).image()
        except ValueError as exc:
            require("RCWA" in str(exc), str(exc))
        else:
            raise AssertionError(f"±{h} 未覆盖却完成了成像")
    return dict(required_orders=needed)


@case
def rcwa_uniform():
    rcwa = module("imaging.rcwa")
    sx, sy, h = .31, -.42, EM["rcwa_order"]
    result = {}
    for opened in (True, False):
        ref = uniform_ref(EM, sx, sy, opened)
        expected = np.zeros((2*h+1, 2*h+1, 2, 2), complex)
        expected[h, h] = ref
        if opened:
            result["clear"] = error(rcwa.clear(EM, sx, sy), ref)
        a = rcwa.solve(EM, np.full((16, 16), int(opened)), sx, sy)
        result["open" if opened else "absorber"] = error(a, expected, 2e-9)
    return result


@case
def rcwa_power():
    """所有保留级次均在真空传播、在基底倏逝，故两列的功率 Gram 矩阵应为 I。"""
    rcwa = module("imaging.rcwa")
    c = dict(EM, angle=36., absorber_n=.88, absorber_k=0., ml_layers=[],
             ml_substrate=[.2, 0.])
    mask = np.ones((16, 16))
    mask[1:9, 3:13] = 0
    mask[6:14, 3:7] = 0
    a = rcwa.solve(c, mask, 0., 0.)
    b = rcwa.solve(c, np.roll(mask, (3, -2), axis=(0, 1)), 0., 0.)
    h = c["rcwa_order"]
    y, x = np.mgrid[-h:h+1, -h:h+1]
    side = float(np.sum(abs(a[(x != 0) | (y != 0)])**2))
    require(side > 1e-4, "图形未产生可测非零级")
    phase = np.exp(1j*TAU*(3*y-2*x)/16)
    flat = a.reshape(-1, 2)
    gram = flat.conj().T @ flat
    return dict(side_power=side, energy=error(gram, np.eye(2), 2e-8),
                shift=error(b, phase[..., None, None]*a, 2e-8))


def te_grating(h, angle=6., source=0.):
    """一维 TE 独立解。直接对 Helmholtz 一阶系统取矩阵指数，基底无膜。"""
    from scipy.linalg import expm

    orders = np.arange(-h, h+1)
    x = -np.sin(np.deg2rad(angle)) + source*.33/4 + orders*13.5/256
    q = np.sqrt(1-x*x+0j)
    substrate = np.sqrt((1.47+.01j)**2-x*x)
    # 16 个等宽像素中的 [3,9) 开口，中心位于 5.5。
    diff = orders[:, None]-orders
    rect = 3/8*np.sinc(diff*3/8)*np.exp(1j*TAU*diff*5.5/16)
    eps = (.95+.03j)**2
    eye = np.eye(len(q))
    op = eps*eye + (1-eps)*rect - np.diag(x*x)
    zero = np.zeros_like(op)
    propagate = expm(1j*TAU*23/13.5*np.block([[zero, eye], [op, zero]]))
    # 底面只出射，顶面是已知入射加未知反射。
    match = np.hstack((-np.diag(substrate), eye)) @ propagate
    incoming = np.vstack((eye, np.diag(q)))[:, h]/np.sqrt(q[h])
    reflected = np.vstack((eye, -np.diag(q)))
    return np.sqrt(q)*np.linalg.solve(match @ reflected, -match @ incoming)


@case
def grating():
    rcwa = module("imaging.rcwa")
    mask = np.zeros((16, 16))
    mask[:, 3:9] = 1
    low, errors = [], []
    for h in (3, 5, 7):
        c = dict(EM, rcwa_order=h, ml_layers=[], polarization="y")
        orders = rcwa.solve(c, mask, 0., 0.)
        expected = np.zeros((2*h+1, 2*h+1, 2), complex)
        expected[h, :, 1] = te_grating(h)
        errors.append(error(orders[..., 1], expected, 1e-9))
        low.append(orders[h, h-1:h+2, 1, 1])
    changes = np.max(abs(np.diff(low, axis=0)), axis=1)
    require(changes[1] < changes[0], f"本光栅增阶未收敛 {changes}")
    return dict(te_peak=max(errors), delta_35=float(changes[0]), delta_57=float(changes[1]))


@case
def rcwa_direction():
    """±75° 离轴 TE，反向时 ±1 中恰有一个换成倏逝级。近场保留，像面舍弃。"""
    rcwa = module("imaging.rcwa")
    optics = module("imaging.optics")
    mask = np.zeros((16, 16))
    mask[:, 3:9] = 1
    h = EM["rcwa_order"]
    errors = []
    for sign in (1, -1):
        angle, source = sign*75., sign*.16
        amp = te_grating(h, angle, source)
        # 以实际向 +轴的传播方向余弦判断，不借用求解器的方向或裁瞳。
        orders = np.arange(-h, h+1)
        physical = np.sin(np.deg2rad(angle)) - (source*.33+orders*13.5/64)/4
        passed = (abs(physical) < 1) & (abs(source*.33+orders*13.5/64) <= .33)
        require(set(orders[passed]) == {0, sign}, "方向算例未形成单边通光")
        require(abs(amp[h-sign]) > 1e-4, "倏逝级过弱，无法检验桥接裁剪")
        for axis, pol, sx, sy, pattern, te in (
            ("x", "y", source, 0., mask, 1), ("y", "x", 0., source, mask.T, 0)
        ):
            c = dict(EM, n=16, angle=angle, mask_axis=axis, polarization=pol,
                     source="custom", source_points=[[sx, sy, 1.]], ml_layers=[])
            actual = rcwa.solve(c, pattern, sx, sy)
            row = actual[h, :] if axis == "x" else actual[:, h]
            near = error(row[:, te, te], amp, 1e-9)
            clear = uniform_ref(c, sx, sy, True)
            error(rcwa.clear(c, sx, sy), clear)
            t = TAU*np.arange(16)/16
            field = amp[passed] @ np.exp(-1j*np.outer(orders[passed], t))
            ref = np.tile(abs(field/clear[te, te])**2, (16, 1))
            image = optics.Optics(c, pattern).image()
            far = error(image, ref if axis == "x" else ref.T, 2e-8)
            errors.append((near, far))
    return dict(near_peak=max(a for a, _ in errors), image_peak=max(b for _, b in errors))


@case
def rcwa_image():
    """均匀吸收区对透明区的绝对功率比，改变材料后必须重新计算。"""
    module("imaging.rcwa")
    optics = module("imaging.optics")
    mask = np.zeros((EM["n"],)*2)
    ratios, errors = [], []
    for k in (.03, .005, .03):
        c = dict(EM, absorber_k=k)
        def power(opened):
            return np.linalg.norm(uniform_ref(c, 0., 0., opened)[:, 0])**2
        ratio = float(power(False)/power(True))
        ratios.append(ratio)
        errors.append(error(optics.Optics(c, mask).image(), np.full_like(mask, ratio), 2e-8))
    require(abs(ratios[0]-ratios[1]) > .01, "材料变化不敏感")
    return dict(ratios=ratios, peak=max(errors))


def reference_translation(pose, na=.33, slit=0.):
    """纯平移，沿原始 Q-bfs 曲面作割线求交，独立积分实追瞳的 Z2–Z4。

    与生产代码共用公开几何参数和 200 mm 参考球约定。
    使用不同瞳网格、复步长法线、直接求和，不调用生产追迹或 Zernike 拟合。
    """
    from scipy.optimize import newton
    from tools import trace_mirror_reference as ref

    u, weights = np.polynomial.legendre.leggauss(11)
    phi = TAU*(np.arange(24)+.3)/24
    pupil = (np.sqrt((1+u[:, None])/2)*np.exp(1j*phi)).ravel()
    xy = np.column_stack((pupil.real, pupil.imag))
    y = ref.MASK_Y*ref.MAG + slit*ref.FIELD_HEIGHT/2
    start = np.array([0., y/ref.MAG, 0.])
    chief = -start[:2]/np.hypot(start[1], ref.PUPIL_DZ)
    dxy = chief - na*ref.MAG*xy
    image = np.array([0., y, ref.Z[-1]])

    def segments(translations):
        point = start
        direction = np.column_stack((dxy, np.sqrt(1-np.sum(dxy**2, axis=1))))
        lengths = []
        for i, shift in enumerate(translations):
            origin = point - shift - [0., 0., ref.Z[i+1]]

            def residual(t):
                local = origin + t[:, None]*direction
                return local[:, 2] - ref.sag(i, np.sum(local[:, :2]**2, axis=1))

            t = newton(residual, -origin[..., 2]/direction[:, 2], tol=1e-10)
            lengths.append(t)
            point = point + t[:, None]*direction
            _, grad = ref.surface(i, (point-shift)[:, :2], False)
            normal = np.column_stack((-grad, np.ones(len(t))))
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            direction -= 2*np.sum(normal*direction, axis=1)[:, None]*normal
        diff = image-point
        proj = diff[:, 2]*direction[:, 2] + np.sum(diff[:, :2]*direction[:, :2], axis=1)
        lengths.append(proj - np.sqrt(proj**2 - np.sum(diff**2, axis=1) + 200.**2))
        return np.array(lengths)

    delta = np.zeros((6, 3))
    delta[[0, 1, 2, 3, 5]] = pose.reshape(5, 6)[:, :3]*1e-6
    opd = (segments(delta)-segments(np.zeros_like(delta))).sum(axis=0)*1e6
    basis = np.array([2*pupil.real, 2*pupil.imag, np.sqrt(3)*(2*abs(pupil)**2-1)])
    return basis @ (np.repeat(weights/48, 24)*opd)


STROKE = np.tile([100., 100., 50., 2., 2., 5.], 5)


@case
def mirrors():
    trace = module("imaging.mirror_trace")
    pose = np.zeros(30)
    pose[::6] = [7., 0., -8., 3., 0.]
    pose[2::6] = [11., -17., 6., 8., -12.]
    c = dict(BASE, trace_on=True, mirror_pose=pose.tolist())
    error(trace.wave_delta({}), np.zeros(64))
    wave = trace.wave_delta(c)
    error(wave[0], 0.)
    ref = reference_translation(pose, na=.33)
    peak = error(wave[1:4], ref, 1e-5)
    jac = trace.jacobian(c, 4., -.25)
    require(jac.shape == (64, 30) and np.isfinite(jac).all(), "Jacobian 形状或数值")
    # 每个可动镜分别施加混合六自由度扰动，步长不同于生产差分。
    relative = {}
    for k, name in enumerate(("M1", "M2", "M3", "M4", "M6")):
        q = np.zeros(30)
        q[k*6:k*6+6] = [6., -4., 7., .16, -.12, .22]
        plus = trace.wave_delta(c, 4., -.25, q)
        minus = trace.wave_delta(c, 4., -.25, -q)
        actual = (plus-minus)/2
        signal = np.linalg.norm(actual)
        require(signal > 1e-5, f"{name} 缺少响应")
        rel = float(np.linalg.norm(actual-jac @ q)/signal)
        require(rel < 5e-4, f"{name} 方向差分相对误差 {rel:g}")
        relative[name] = rel
    return dict(z234_nm=wave[1:4].tolist(), peak_nm=peak, jacobian_relative=relative)


def restricted_moments(coeff, fraction):
    """将目标圆瞳波前重新积分到实追圆。倾斜、离焦无惩罚，三项矩必须守恒。

    只需 m=0,1 的项，其他角频率在整圆积分为零。保留高径阶对低阶的贡献。
    """
    u, w = np.polynomial.legendre.leggauss(12)
    r = np.sqrt((1+u)/2)
    out = np.zeros(3)
    for g in range(1, 8):
        # Fringe 第 g 组的最后三项分别为 cos(theta)、sin(theta)、旋转对称项。
        end = (g+1)**2
        tilt = radial_poly(g, 1, r*fraction)*np.sqrt(4*g)
        focus = radial_poly(g, 0, r*fraction)*np.sqrt(2*g+1)
        out[:2] += coeff[end-3:end-1]*(w @ (r*tilt))/2
        out[2] += coeff[end-1]*(w @ (np.sqrt(3)*u*focus))/2
    return out


@case
def target_na():
    trace = module("imaging.mirror_trace")
    pose = np.zeros(30)
    pose[[0, 8, 12, 20, 26]] = [7., -17., -8., 8., -12.]
    results = {}
    for slit, na, limit in ((0., .33, .33), (0., .231, .33), (-.8, .33, .33),
                            (.5, .33, .2805), (1., .33, .231), (1., .20, .231)):
        error(trace.trace_na(slit), limit)
        actual = min(na, limit)
        c = dict(BASE, na=na, mirror_pose=pose.tolist())
        w = trace.wave_delta(c, slit=slit)
        measured = reference_translation(pose, actual, slit)
        sub = restricted_moments(w, actual/na)
        results[f"slit={slit:g},na={na:g}"] = error(sub, measured, 1e-5)
        if slit == 1.:
            # 同一缝位置改变目标 NA，检查缓存分离和 Jacobian 的目标瞳单位。
            q = pose*.45
            prediction = trace.jacobian(c, slit=slit) @ q
            delta = (trace.wave_delta(c, slit=slit, q=q)-trace.wave_delta(c, slit=slit, q=-q))/2
            rel = np.linalg.norm(prediction-delta)/np.linalg.norm(delta)
            require(rel < 5e-4, f"NA={na} Jacobian 相对误差 {rel:g}")
    return dict(moment_error_nm=results)


@case
def dynamic():
    trace = module("imaging.mirror_trace")
    etc = module("scanning.etc_optics")
    pose = np.zeros(30)
    pose[[2, 15, 25]] = [9., .04, -5.]
    c = dict(BASE, trace_on=True, dynamic_jacobian=True, mirror_pose=pose.tolist(),
             precision_mode="high", aberration_on=False)
    model = etc.prepare(c, dict(scheme="4"), [0.], [0.], [1.])
    q = model.static*STROKE
    require(np.linalg.norm(q) > 1e-4, "无静态修正，无法核对重算点")
    wave = error(model.wave[0, 0], trace.wave_delta(c, q=q), 1e-8)
    jac = error(model.sensitivity[0, 0, :, :30], trace.jacobian(c, q=q)*STROKE, 1e-8)
    return dict(wave_nm=wave, jacobian_nm_per_stroke=jac)


def line_image(f, dx=0.):
    """64 nm 周期、24 nm 亮线。由离散矩形的几何级数求两个一级振幅。"""
    n = BASE["n"]
    t = TAU*((np.arange(n)+.5)/n - .5 - dx/64)
    amp = 2*np.sin(np.pi*3/8)/(n*np.sin(np.pi/n))
    phase = TAU*f/13.5*(1-np.sqrt(1-(13.5/64)**2))
    row = abs(3/8 + amp*np.cos(t)*np.exp(1j*phase))**2
    return np.tile(row, (n, 1))


@case
def exposure():
    scan = module("scanning.scan")
    wafer = module("scanning.wafer_imaging")
    settings = dict(scheme="0", extent="single", surface="poly", poly="0,0,11",
                    datum="zero", profile="custom", samples=3, weights="1,2,5",
                    focus_step=0.)
    c = dict(BASE, polarization="scalar", scan12c=settings, focus=3.,
             drift_x=4.5, scan_tilt=42.)
    plan = scan.run(c)
    e = scan.run(c, grid="exposure", planned=plan)
    require(e["planning"] is plan and e["valid"].shape == (1, 19, 13), "未复用规划")
    weights = np.array([1., 2., 5.])/8
    f = np.array([-14., 14., 42.])
    ref = sum(w*line_image(z, dx) for w, z, dx in zip(weights, f, (-3., 0., 3.)))
    local = wafer.local(c, e, 123)
    grid = wafer.run(c, e)
    error(local["focuses"], f)
    error(local["weights"], weights)
    error(e["nce"], np.full((1, 19, 13, 3), 11.))
    error(grid["effective_focus"], np.full(247, weights @ f))
    error(grid["effective_blur"], np.full(247, np.sqrt(weights @ (f-weights @ f)**2)))
    return dict(image=error(local["image"], ref),
                dose=error(local["developed"]["latent"], ref*c["dose"]),
                focus_nm=float(local["effective_focus"]))


def line_cd(f, dose):
    # 连续边界根，对照像素上显影后插值的 CD，容差为 0.1 个像素。
    a = 3/8
    phase = TAU*f/13.5*(1-np.sqrt(1-(13.5/64)**2))
    b = 2*np.sin(np.pi*a)/np.pi
    r = (np.sqrt(12/dose-(a*np.sin(phase))**2)-a*np.cos(phase))/b
    return 64/np.pi*np.arccos(r)


@case
def image_etc():
    scan = module("scanning.scan")
    wafer = module("scanning.wafer_imaging")
    settings = dict(scheme="2", extent="single", surface="flat", samples=3, focus_step=0.)
    c = dict(BASE, polarization="scalar", scan12c=settings, image_etc_on=True,
             image_etc_span=60., image_etc_steps=9, image_cd_weight=1.,
             image_epe_weight=1., image_focus_weight=.05)
    plan = scan.run(c)
    if "image_etc" not in plan:
        raise Gap("scan.run 未返回 image_etc")
    info = plan["image_etc"]
    axis = np.linspace(-60, 60, 9)
    error(info["focus_nm"], axis)
    require(np.all(info["valid"]), "单线焦面查表失印")
    cd = line_cd(axis, c["dose"])
    cd_err = error(info["cd_nm"], cd, .05)
    epe_err = error(info["epe_nm"], abs(cd-24)/2, .025)
    loss = (info["cd_nm"]-24)**2 + info["epe_nm"]**2 + .05*(axis/60)**2
    error(info["loss"], loss)
    goal = float(info["target_focus_nm"])
    error(abs(goal), 30.)
    before, after = info["baseline"]["loss"], info["optimized"]["loss"]
    require(info["changed_fields"] == 1 and after < before, "未改善单场成像损失")
    error(before, loss[4], 1e-8)
    error(after, np.mean(np.interp(plan["focus_ma"], axis, loss)), 1e-8)
    e = scan.run(c, grid="exposure", planned=plan)
    require(e["planning"] is plan, "曝光阶段未复用成像解")
    error(e["focus_ma"], np.full((1, 19, 13), goal), 1e-5)
    actual = wafer.local(c, e, 123)
    image_err = error(actual["image"], line_image(goal), 1e-7)
    error(actual["metrics"]["V"]["cd"], line_cd(goal, c["dose"]), .05)
    changed = scan.run(dict(c, dose=28.), grid="exposure", planned=plan)
    require(changed["planning"] is not plan, "改变剂量后复用了过期规划")
    error(changed["image_etc"]["target_focus_nm"], 0.)
    return dict(cd_error_nm=cd_err, epe_error_nm=epe_err, target_nm=goal,
                image=image_err, loss_before=float(before), loss_after=float(after))


@case
def etc_fallback():
    scan = module("scanning.scan")
    settings = dict(scheme="1", extent="single", surface="poly", datum="zero",
                    poly="0,0,9\n1,1,75", samples=3)
    c = dict(BASE, scan12c=settings, polarization="scalar", dose=.1)
    reference = scan.run(c)
    require("image_etc" not in reference, "未启用却生成查表")
    trial = scan.run(dict(c, image_etc_on=True))
    item = trial["image_etc"]
    require(not np.any(item["valid"]) and item["changed_fields"] == 0 and item["note"],
            "失印时未报告回退")
    off = scan.run(dict(BASE, image_etc_on=True, scan12c=dict(settings, scheme="0")))
    require(off["image_etc"]["changed_fields"] == 0, "方案 0 被改变")
    geom = np.broadcast_to(off["height"][..., None], off["nce"].shape)
    return dict(no_print=error(trial["nce"], reference["nce"]), scheme0=error(off["nce"], geom))


def radial_poly(g, m, r):
    n = 2*g-m
    return sum((-1)**j*comb(n-j, j)*comb(n-2*j, g-j)*r**(n-2*j)
               for j in range(g-m+1))


def fringe_x(coeff, x):
    """在 X 轴直接用径向多项式展开，正弦项为零，x 可带符号。"""
    value = 0.
    k = 0
    for g in range(8):
        for m in range(g, -1, -1):
            n = 2*g-m
            radial = radial_poly(g, m, x)
            value += coeff[k]*radial*np.sqrt((n+1)*(2 if m else 1))
            k += 2 if m else 1
    return value


def high_test(mode):
    """高精度单场，按指令时刻独立合成 TE 光栅经过逐镜镀膜后的三束矢量光。"""
    p = module("core.precision")
    scan = module("scanning.scan")
    wafer = module("scanning.wafer_imaging")
    trace = module("imaging.mirror_trace")
    pose = np.zeros(30)
    pose[[2, 15, 25]] = [9., .04, -5.]
    settings = dict(scheme="4", extent="single", surface="poly", datum="zero",
                    poly="0,0,15\n1,0,200\n2,0,600\n1,1,800", samples=1, focus_step=0.)
    c = p.preset(dict(EM, compute_backend=mode, polarization="y", ml_layers=[], mirror_pose=pose.tolist(),
                      dose=16., scan12c=settings), "high")
    # 独立 TE 光栅参考与曝光计算使用相同的固定截断阶数。
    c.update(rcwa_order=EM["rcwa_order"], rcwa_adaptive=False)
    e = scan.run(c, grid="exposure")
    info = e["image_etc"]
    require(info["changed_fields"] == 1, "未采用成像解")
    col, row = 9, 9
    index = row*13+col
    t = e["time"][0, row, col, 0]
    q = np.array([np.interp(t, e["trajectory"][0][:, 0], channel)
                  for channel in e["commands"][0].T])
    require(np.any(q[:30]) and np.any(q[30:]), "动态刚体或变形镜指令为零")
    static = e["etc"].static*STROKE
    x = (col-6)*2.
    wave = trace.wave_delta(c, x, 0., static) + trace.jacobian(c, x, 0., static) @ (q[:30]*STROKE)
    # 4×4 变形镜的高斯响应只加到 Z4。
    u, v = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 4))
    wave[3] += .15*np.exp(-((x/13-u)**2+v**2)/.36).ravel() @ q[30:]
    geom = e["nce"][0, row, col, 0]
    focus = geom + 4*np.sqrt(3)/c["na"]**2*wave[3]
    local = wafer.local(c, e, index)
    error(e["focus_ma"][0, row, col], focus, 1e-8)
    error(local["effective_focus"], focus, 1e-8)

    h = c["rcwa_order"]
    amp = te_grating(h)
    pupil = np.array([[-1., 0.], [0., 0.], [1., 0.]])*13.5/(64*c["na"])
    matrices, _ = six_ref(pupil, [], 1.47+.01j)
    field = 0.
    for m in (-1, 0, 1):
        s = m*13.5/64
        opd = fringe_x(wave, s/c["na"]) + geom*(1-np.sqrt(1-s*s))
        # 独立光栅的中心在 5.5/16，版图中心在 63.5/128。
        phase = opd/13.5 + m*((63.5-np.arange(128))/128 - 5.5/16)
        vec = lift(s, 0.) @ matrices[m+1, :, 1]
        field += amp[h+m]*vec[:, None]*np.exp(1j*TAU*phase)
    clear = uniform_ref(c, 0., 0., True)[1, 1]
    norm = np.linalg.norm(clear*matrices[1, :, 1])**2
    ref = np.tile(np.sum(abs(field)**2, axis=0)/norm, (128, 1))
    require(local["metrics"]["V"]["valid"], "曝光点失印")
    return dict(image=error(local["image"], ref, 2e-8), focus_nm=float(focus),
                cd_nm=float(local["metrics"]["V"]["cd"]))


@case
def high_exposure():
    return high_test("cpu")


@case
def high_gpu():
    status = module("imaging.compute_backend").backend_status(dict(compute_backend="gpu"))
    if not status["available"]:
        raise Gap(status["reason"])
    return high_test("gpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="case", help=", ".join(CASES))
    parser.add_argument("--report", action="store_true", help="保存 JSON 结果及失败栈")
    args = parser.parse_args()
    if set(args.cases)-CASES.keys():
        parser.error("可选项 " + ", ".join(CASES))
    QA.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "MPLCONFIGDIR"):
        os.environ[key] = str(QA)
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    results = {}
    for name in args.cases or CASES:
        try:
            result = dict(status="PASS", metrics=CASES[name]())
        except Gap as exc:
            result = dict(status="GAP", reason=str(exc))
        except Exception as exc:
            result = dict(status="FAIL", reason=f"{type(exc).__name__} {exc}",
                          traceback=traceback.format_exc())
        results[name] = result
        print(result["status"], name, result.get("metrics", result.get("reason")), flush=True)
    counts = {k: sum(r["status"] == k for r in results.values()) for k in ("PASS", "FAIL", "GAP")}
    print(counts)
    if args.report:
        path = QA/"verify_v2.json"
        path.write_text(json.dumps(dict(counts=counts, results=results), ensure_ascii=False,
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 1 if counts["FAIL"] else 2 if counts["GAP"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
