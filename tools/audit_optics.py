"""独立解析校验。运行方法、判据和已知问题见 NUMERICS.md。"""
import argparse
from math import acos, pi, sqrt
from time import perf_counter

import numpy as np

import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.imaging.process as process
import litho.imaging.resist as resist
import litho.imaging.source as source


L, WL, NA = 256., 13.5, .33
BASE = dict(n=128, size=L, wavelength=WL, na=NA, source="point",
            polarization="scalar", scan_on=False, apo_on=False, mask3d_on=False,
            flare_on=False, oob_on=False, jitter=0, blur=0, resist_on=True,
            stochastic_on=False, threshold=12., contrast=8.)
LINES = dict(BASE, n=256, pattern="V", count=4, cd=24., gap=40., length=L,
             focus=0., focus_span=120., focus_steps=7, dose=35., dose_mode="range",
             dose_min=31., dose_max=39., dose_steps=5, tolerance=.05, target="V")


def axis(n):
    return (np.arange(n) + .5) * (L / n) - L / 2


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def error(actual, expected, limit=2e-12):
    # 允许一维剖面与二维图逐行比较，禁用默认相对容差及 NaN 相等。
    delta = float(np.max(np.abs(np.asarray(actual) - expected)))
    check(delta <= limit, f"最大绝对误差 {delta:.9g} 超出 {limit:g}")
    return delta


def oblique():
    """二维实振幅光栅。零级和一对斜向级次，另加一对瞳外级次。"""
    x = axis(128)
    t = 2*pi*(3*x + 4*x[:, None])/L
    mask = .5 + .35*np.cos(t) + .1*np.sin(2*t)
    tilt_x, tilt_y, z4 = .8, -.35, .73
    coeff = [1.7, tilt_x, tilt_y, z4] + [0.]*60
    u = t - 2*pi/L * (3*tilt_x + 4*tilt_y)*2/NA
    s = 5*WL/L
    z = sqrt(1-s*s)
    peak = 0.
    for pol, ratio in (("scalar", 0.), ("x", 9/25), ("y", 16/25),
                       ("unpolarized", .5)):
        engine = optics.Optics(dict(BASE, coeff=coeff, polarization=pol), mask)
        for f in (-61., 0., 43.):
            phase = 2*pi/WL * (f*(1-z) + 2*sqrt(3)*z4*(s/NA)**2)
            # 两侧级次的横向分量同号，纵向分量反号。
            ref = (.25 + .35*(1-ratio*(1-z))*np.cos(u)*np.cos(phase)
                   + .35**2*(np.cos(u)**2 - ratio*s*s*np.cos(2*u)))
            im = engine.image(f)
            check(im.shape == mask.shape and im.dtype == np.float64, "光强网格或类型错误")
            peak = max(peak, error(im, ref))
    print(f"斜光栅四种偏振、Z2–Z4、正负离焦   最大光强误差 {peak:.3g}")


def disk():
    """一级频移 q>1，正负一级互斥。单侧通过概率由两圆交叠面积给出。"""
    r, q = .8, 8*WL/(L*NA)
    a = (q*q+r*r-1)/(2*q)
    p = (r*r*acos(a/r) + acos(q-a) - q*sqrt(r*r-a*a))/(pi*r*r)
    cos = np.cos(2*pi*8*axis(128)/L)
    mask = np.tile(.5+.4*cos, (128, 1))
    ref = .25 + p*(.08+.4*cos)
    print(f"圆盘光源   单侧通过概率 {p:.9f}")
    for count in (21, 64, 256, 1024, 4096):
        cfg = dict(BASE, source="disk", outer=r, source_count=count)
        points = source.samples(cfg)
        engine = optics.Optics(cfg, mask)
        im = engine.image()
        if count == 21:
            parts = engine.components()
            check(parts.shape == (len(points), 128, 128), "逐源图尺寸错误")
            error(np.einsum("i,ijk->jk", points[:, 2], parts), im)
        delta = error(im, ref, .002 if count == 4096 else .05)
        print(f"  目标 {count:4d}   实际 {len(points):4d}   最大光强误差 {delta:.6g}")


def scan():
    """匀速扫描、周期散射与抖动对光强谐波的连续传递率。"""
    freq, travel = 4/L, 13.
    t = 2*pi*freq*axis(128)
    mask = np.tile(.5+.4*np.cos(t), (128, 1))
    ref = np.full_like(t, .33)
    for j, amplitude in ((1, .4), (2, .08)):
        k = 2*pi*j*freq
        gain = np.sinc(2*j*freq*travel)*np.exp(-.5*(k*3)**2)
        gain *= (.8+.2*np.exp(-.5*(k*15)**2))/1.1
        ref += amplitude*gain*np.cos(j*t)
    for n in (5, 10, 20, 40, 80):
        cfg = dict(BASE, scan_on=True, scan_count=n, profile="flat", drift_x=travel,
                   jitter=3., flare_on=True, flare=.2, flare_sigma=15.,
                   oob_on=True, oob=.1)
        im = optics.Optics(cfg, mask).image()
        error(im.mean(), .33)
        delta = error(im, ref, .15/n**2)
        print(f"匀速扫描 {n:2d} 点   最大光强误差 {delta:.6g}")


def exposure():
    """正弦剂量经连续高斯扩散，及无扩散时阈值两侧的响应。"""
    for n in (128, 256, 512):
        cos = np.cos(2*pi*5*axis(n)/L)
        im = np.tile(.4+.3*cos, (n, 1))
        cfg = dict(BASE, n=n, blur=5.)
        d = resist.develop(cfg, im, 40.)
        dose = 16 + 12*np.exp(-.5*(2*pi*5*5/L)**2)*cos
        delta = error(d["latent"], dose, .002)
        error(d["latent"].mean(), 16.)
        error(d["resist"], dose**8/(dose**8+12**8), .0004)
        check(d["binary"].dtype == bool and np.all(d["binary"] == (dose >= 12)),
              "正弦剂量阈值轮廓错误")
        print(f"胶扩散 n={n:3d}   最大剂量误差 {delta:.6g} mJ/cm²")
    uniform = np.ones((128, 128))
    for dose in (np.nextafter(12., 0.), 12., np.nextafter(12., 13.)):
        d = resist.develop(BASE, uniform, dose)
        check(np.all(d["binary"] == (dose >= 12.)), "直接输入的阈值开口异常")
        error(d["resist"], .5)


# 周期为 64 nm 的 3/8 占空比二值光栅。仅 0、±1 级通过。
P, A = 64., 3/8
B = 2*np.sin(pi*A)/pi
SLOPE = 2*pi/WL*(1-sqrt(1-(WL/P)**2))


def line_image(x, focus, amplitude=B):
    v = -amplitude*np.cos(2*pi*x/P)
    return A*A + v*v + 2*A*v*np.cos(SLOPE*focus)


def line_cd(focus, dose):
    phase = SLOPE*focus
    root = np.sqrt(12/dose - (A*np.sin(phase))**2)
    return P/pi*np.arccos((root-A*np.cos(phase))/B)


def spatial():
    exact = line_cd(0., 34.)
    print(f"二值光栅   连续 CD {exact:.9f} nm")
    for n in (128, 256, 512, 1024):
        cfg = dict(LINES, n=n)
        mask = layout.raster(cfg)
        im = optics.Optics(cfg, mask).image()
        d = resist.develop(cfg, im, 34.)
        v = resist.measure(cfg, mask, d)["V"]
        check(v["valid"], "未识别光栅")
        error([v["ler"], v["lwr"]], 0.)
        error(v["epe"], abs(v["cd"]-24)/2)
        di = error(im, line_image(axis(n), 0.), .002*(128/n)**2)
        dc = error(v["cd"], exact, .07*(128/n)**2)
        print(f"  n={n:4d}   最大光强误差 {di:.6g}   CD 误差 {dc:.6g} nm")


def off_grid():
    """固定周期，改用不能在所有网格上精确表示的 24.6 nm 线宽。"""
    duty = 24.6/P
    exact = P/pi*acos((sqrt(12/34)-duty)/(2*np.sin(pi*duty)/pi))
    for n in (128, 256, 512, 1024):
        cfg = dict(LINES, n=n, cd=24.6, gap=39.4)
        m = layout.raster(cfg)
        d = resist.develop(cfg, optics.Optics(cfg, m).image(), 34.)
        cd = resist.measure(cfg, m, d)["V"]["cd"]
        error(m.mean()*P, 24.6, L/n)
        error(cd, exact, L/n)
        print(f"非对齐 n={n:4d}   栅格宽 {m.mean()*P:g} nm   CD 偏差 {cd-exact:+.6g} nm")


def photon_noise():
    """无扩散均匀场的泊松剂量矩。能量从 eV 换算，独立检查面积单位。"""
    photon_j = 1239.841984332 / WL * 1.602176634e-19
    for n in (128, 256, 512):
        cfg = dict(BASE, n=n, absorption=.5, seed=42)
        d = resist.develop(cfg, np.ones((n, n)), 40., stochastic=True)
        mu = 40e-3 * ((L/n)*1e-7)**2 * .5 / photon_j
        counts = d["latent"] * mu / 40
        error(counts, counts.round(), 1e-9)
        error(counts.mean(), mu, 6*sqrt(mu)/n)
        error(counts.var(), mu, 6*sqrt(mu+2*mu**2)/n)
        print(f"光子 n={n:3d}   理论均值 {mu:.5f}   样本均值 {counts.mean():.5f}   方差 {counts.var():.5f}")


def run(cfg):
    return process.run(cfg, layout.raster(cfg), lambda *_: None, lambda: False)


def matrix():
    """连续解评价总误差，有限等比级数与分段线性反演单独检查离散实现。"""
    f = np.arange(-120., 121., 40.)
    d = np.arange(31., 40., 2.)
    r = run(LINES)
    np.testing.assert_array_equal(r["focus"], f)
    np.testing.assert_array_equal(r["dose"], d)
    check(r["images"].shape == (7, 256, 256), "焦面图尺寸错误")
    continuous = line_cd(f[:, None], d)
    delta = error(r["cd"], continuous, .025)
    discrete = []
    # 每周期 64 个格点，边缘对齐像素边界。仅在中心峰左侧单调段反解阈值位置。
    b = B/np.sinc(1/64)
    for i, focus in enumerate(f):
        profile = line_image(axis(256), focus, b)
        error(r["images"][i], profile)
        flank = profile[16:32]
        check(np.all(np.diff(flank) > 0) and flank[0] < 12/d.max() < 12/d.min() < flank[-1],
              "剂量范围超出单调段")
        discrete.append(-2*np.interp(12/d, flank, np.arange(-15.5, 0.)))
    dc = error(r["cd"], discrete)
    score = np.abs(np.array(discrete)/24-1)
    np.testing.assert_array_equal(r["passed"], score <= .05)
    check(tuple(r["best"]) == np.unravel_index(score.argmin(), score.shape),
          "工艺矩阵最优索引错误")
    error(r["dof"], 80.)
    print(f"7×5 曝光矩阵   最大 CD 误差   连续 {delta:.6g} nm   离散 {dc:.3g} nm")
    print(f"  最优索引 {r['best']}   采样焦深 {r['dof']:g} nm")
    auto = run(dict(LINES, dose_mode="auto", focus_span=0.))
    i, j = auto["best"]
    # 设计边缘位于相邻像素中心的正中间，线性反演恰为两点均值。
    edge = line_image(np.array([11.5, 12.5]) + P/2, 0., b).mean()
    optimal = 12/edge
    error(auto["dose"][j], optimal, 1e-4)
    error(auto["cd"][i, j], 24., 1e-4)
    print(f"零焦自动剂量 {auto['dose'][j]:.8f} mJ/cm²   离散解 {optimal:.8f} mJ/cm²")
    # 固定 35 mJ/cm²，中心 CD 在容差内，两端减小到 0.95 倍设计宽度。
    v = B*np.cos(pi*24*.95/P)
    width = 2*acos((12/35-A*A-v*v)/(2*A*v))/abs(SLOPE)
    print(f"固定剂量 35 mJ/cm²   连续焦深 {width:.6f} nm")
    for steps in (7, 13, 25, 49):
        step = 240/(steps-1)
        dof = run(dict(LINES, dose_mode="fixed", focus_steps=steps))["dof"]
        error(dof, 2*step*np.floor(width/(2*step)))
        print(f"  步长 {step:2g} nm   采样焦深 {dof:g} nm")


def three_widths(image, dose):
    """线条贯穿全高，独立反演任意一行的六个阈值交点。"""
    profile = image[128]*dose
    k = np.flatnonzero(np.diff(profile >= 12))
    check(len(k) == 6, "三条线应有六个阈值交点")
    x = axis(256)[k] + (12-profile[k])/(profile[k+1]-profile[k])
    return np.diff(x)[::2]


def line_tolerance():
    """组均值在公差内、单线超差。分别检查固定、范围和自动剂量。"""
    cfg = dict(LINES, cd=20., gap=24., count=3, focus_span=0., dose_mode="fixed")
    r = run(cfg)
    im = r["images"][0]
    widths = three_widths(im, 35.)
    check(abs(widths.mean()-20) < 1 and widths[1] < 19, "逐线超差算例失去区分度")
    group = resist.measure(cfg, layout.raster(cfg), resist.develop(cfg, im, 35.))["V"]
    error([group["cd_min"], group["cd"], group["cd_max"]],
          [widths.min(), widths.mean(), widths.max()])
    check(not r["passed"][0, 0], "方向平均值掩盖了中线超差")
    error(r["cd"][0, 0], widths[1])
    print(f"逐线 CD {widths} nm   平均 {widths.mean():.5f} nm   中线超差，判定不合格")
    sweep = run(dict(cfg, dose_mode="range", dose_min=35., dose_max=41., dose_steps=7))
    for j, dose in enumerate(sweep["dose"]):
        w = three_widths(im, dose)
        deviation = abs(w-20)
        error(sweep["cd"][0, j], w[deviation.argmax()])
        check(sweep["passed"][0, j] == (deviation.max() <= 1), "剂量扫描逐线判定错误")
    auto = run(dict(cfg, dose_mode="auto"))
    i, j = auto["best"]
    optimum = auto["dose"][j]
    w = three_widths(im, optimum)
    error(w.min()+w.max(), 40., 1e-7)
    check(auto["passed"][i, j] and np.all(abs(w-20) <= 1), "自动剂量未满足逐线公差")
    print(f"逐线自动剂量 {optimum:.8f} mJ/cm²   CD 范围 {w.min():.5f}–{w.max():.5f} nm")


def boundaries():
    """记录临界条件和接口偏差，便于模块更新后复核。"""
    issues = []
    for n in (128, 256, 512):
        cfg = dict(n=n)
        im = optics.Optics(cfg, np.ones((n, n))).image()
        delta = error(im, 1.)
        for dose in (np.nextafter(12., 0.), 12., np.nextafter(12., 13.)):
            d = resist.develop(cfg, im, dose)
            np.testing.assert_array_equal(d["latent"], dose)
            np.testing.assert_array_equal(d["binary"], dose >= 12.)
            if dose == 12.:
                opened = d["binary"].mean()
                np.testing.assert_array_equal(d["resist"], .5)
        print(f"全亮场 n={n:3d}   最大光强误差 {delta:.3g}   恰达阈值开口 {opened:.6%}")
    try:
        run({})
    except KeyError as exc:
        issues.append(f"process.run 空配置缺少默认键 {exc}")
    for name, cfg in (("单焦面", dict(LINES, focus_span=0.)),
                      ("全失效", dict(LINES, dose_mode="fixed", dose=1.))):
        value = run(cfg)["dof"]
        if not isinstance(value, (float, np.floating)):
            issues.append(f"{name} dof={value!r}，契约要求 float")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="边界或接口问题也返回非零状态")
    args = parser.parse_args()
    start = perf_counter()
    for test in (oblique, disk, scan, exposure, photon_noise, spatial, off_grid, matrix, line_tolerance):
        test()
    issues = boundaries()
    for issue in issues:
        print("需复核  " + issue)
    print(f"解析与收敛检查通过，边界或接口异常 {len(issues)} 项，用时 {perf_counter()-start:.2f} 秒")
    return int(args.strict and bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
