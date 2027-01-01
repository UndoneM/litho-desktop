"""V2.2 双台独立回算。加载仓库环境后运行 python -B -m tools.verify_stage22。

只用公开接口生成规划、执行曝光和导出 CSV。按物理坐标重新计算各缝内
样本的时刻与台面残差，不调用规划器的样条求值、台指令转换或统计函数。
"""
import csv
from math import ceil, sqrt
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.polynomial.polynomial import polyder
from scipy.interpolate import BPoly

from litho.scanning import scan, stage_csv, stage_path, wafer_imaging


# u=(.8X+.6Y)/150，v=(-.6X+.8Y)/150。圆片上 500u³+250v² 的极值
# 在 ±(120,90)，也是 96 场规划网格的实测点，连续面和离散面 PV 均为 1000 nm。
CURVED = "3,0,256\n2,1,576\n1,2,432\n0,3,108\n2,0,90\n1,1,-240\n0,2,160"
PLANE = "0,0,42\n1,0,180\n0,1,-300"
AXES = ("X", "Y", "Z", "P", "R", "Yaw")
UNITS = ("mm", "mm", "nm", "µrad", "µrad", "µrad")
COMMAND = [2, 3, 4, 8, 9, 10]
HEADER = ("field_id segment_id stage axis unit y_start_mm y_end_mm "
          "t_start_ms t_end_ms c0 c1 c2 c3 c4 c5 c6 1/n").split()


def settings(**options):
    p = dict(extent="custom", centers=[[-26, 0], [0, 0], [65, 148.5], [-65, -148.5]],
             route="alternate", edge="clip", scheme="1", surface="poly", poly=CURVED,
             datum="zero", share_z=37., pre=.75, post=1.25, wait=3., speed=640.,
             slit=2.5, sag=1., profile="custom", samples=3, weights="2,1,5", sub=1)
    return dict(mag=5., focus=7., scan_tilt=-3., n=128, pattern="H", source="point",
                scan12c=p | options)


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def close(label, actual, expected, tol=1e-8):
    a, b = np.asarray(actual), np.asarray(expected)
    check(a.shape == b.shape, f"{label} 形状 {a.shape}，预期 {b.shape}")
    delta = np.abs(a-b)
    peak = delta.max(initial=0.)
    if not peak <= tol:
        ix = np.unravel_index(delta.argmax(), delta.shape)
        raise AssertionError(f"{label} 最大绝对差 {peak:.6g} > {tol:g}，"
                             f"位置 {tuple(map(int, ix))}，实测 {a[ix]}，预期 {b[ix]}")
    return float(peak)


def evaluate(coeff, u):
    """全场时间比例 → 局部 τ，以显式幂和求值，末端归入最后一段。"""
    s = np.asarray(u)*len(coeff)
    check(np.all((s >= -1e-9) & (s <= len(coeff)+1e-9)), "取值超出扫描区间")
    j = np.clip(np.floor(s).astype(int), 0, len(coeff)-1)
    powers = (s-j)[..., None]**np.arange(7)
    return np.einsum("...d,...da->...a", powers, coeff[j])


def expected_coefficients(c, f, curve):
    """从 V2.1 合成平面定义独立构造十二轴的每个幂次。"""
    m, b = c["mag"], c["scan12c"]["share_z"]/100
    k = len(curve)
    a = np.zeros((k, 7, 12))
    step = (f.exit-f.entry)/k
    y = f.entry+step*np.arange(k)
    a[:, 0, 0], a[:, 0, 1], a[:, 0, 7] = f.x, f.y+y, m*y
    a[:, 1, 1], a[:, 1, 7] = step, m*step
    z, sx, sy = curve.transpose(2, 0, 1)
    a[..., 2], a[..., 3], a[..., 4] = -(1-b)*z, -(1-b)*sy, (1-b)*sx
    a[..., 8], a[..., 9], a[..., 10] = m*m*b*z, m*b*sy, -m*b*sx
    return a


def read_csv(r, dest):
    """按 CSV 自身的场、段、轴、时空边界读取，逐行验证单位及 1/n。"""
    progress = []
    stage_csv.write_coefficients(dest, r, progress=lambda v, msg: progress.append(v))
    check(progress and progress[-1] == 1 and np.all(np.diff(progress) >= 0), "导出进度异常")
    blocks = []
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        check(next(rows) == HEADER, "系数 CSV 表头变化")
        for i, f in enumerate(r["fields"]):
            k = len(r["curves"][i])
            data = np.empty((k, 12, 12))
            for j, a in np.ndindex(k, 12):
                row = next(rows, [])
                label = [str(i+1), str(j+1), ("WS", "RS")[a//6], AXES[a % 6], UNITS[a % 6]]
                check(len(row) == len(HEADER) and row[:5] == label,
                      f"CSV 预期 {label}，实测 {row[:5]}")
                data[j, a] = row[5:]
            y = f.entry+(f.exit-f.entry)*np.arange(k+1)/k
            t = f.start+f.duration*np.arange(k+1)/k
            bounds = np.column_stack((y[:-1], y[1:], t[:-1], t[1:]))
            close(f"场 {i+1} CSV 边界", data[:, :, :4], np.repeat(bounds[:, None], 12, 1))
            close("CSV 1/n", data[:, :, -1], np.full((k, 12), 1/k), 1e-15)
            blocks.append((data[:, 0, :4], data[:, :, 4:11].transpose(0, 2, 1)))
        check(next(rows, None) is None, "系数 CSV 存在多余行")
    return blocks


def reconstruct(c, r, i, bounds, coeff):
    """从缝形、晶圆高度与导出双台指令重建 NCEz，返回其最大绝对差。"""
    f, p, m = r["fields"][i], c["scan12c"], c["mag"]
    valid = r["valid"][i]
    x, y = r["x"][i, valid, None], r["y"][i, valid, None]
    if p["poly"] == PLANE:
        height = 42+1.2*x-2*y
    else:
        height = 500*((.8*x+.6*y)/150)**3 + 250*((-.6*x+.8*y)/150)**2
    close("解析面形", r["height"][i, valid], height[:, 0])
    dx = x-f.x
    pos = np.array([-2/3, 0., 2/3])
    dy = p["sag"]*(dx/13)**2 + p["slit"]/2*pos
    local = y-f.y-dy
    t = f.start+(local-f.entry)*1000/(f.sign*p["speed"])
    close("曝光时刻", r["time"][i, valid], t)
    j = np.searchsorted(bounds[:, 3], t, side="left")
    y0, y1, t0, t1 = np.moveaxis(bounds[j], -1, 0)
    tau = (local-y0)/(y1-y0)
    close("CSV 局部时间与位移", (t-t0)/(t1-t0), tau)
    check(np.all((tau >= -1e-9) & (tau <= 1+1e-9)), "CSV 样本段号错误")
    q = np.einsum("...d,...da->...a", tau[..., None]**np.arange(7), coeff[j])
    wz, wp, wr, rz, rp, rr = np.moveaxis(q[..., COMMAND], -1, 0)
    nce = height + wz-rz/m**2 - dx*(wr-rr/m) + dy*(wp-rp/m)
    error = close("CSV 双台 NCEz", r["nce"][i, valid], nce)
    w = np.array([2., 1., 5.])/8
    mean = nce @ w
    close("NCEz MA", r["ma"][i, valid], mean)
    close("NCEz MSD", r["msd"][i, valid], np.sqrt((nce-mean[:, None])**2 @ w))
    return error


def endpoint(coeff, dt, end):
    # 用 τ 幂次的阶乘直接计算物理时间导数，在扫描端点不做差分。
    powers = np.arange(7)
    factors = np.ones(7)
    state = []
    for d in range(5):
        weights = factors if end else np.where(powers == d, factors, 0.)
        state.append(weights @ coeff / dt**d)
        factors *= powers-d
    return np.array(state)


def settle_reference(coeff, dt, times):
    """从扫描入口倒推一步。用 Hermite 边界条件确定稳定段及转场的目标状态。"""
    entry = endpoint(coeff, dt, False)
    slopes = entry*(-dt)**np.arange(5)[:, None]
    slopes[0] = 0.  # 以入口为原点，避免对高基准高度直接求高阶导数。
    # 第 5 个控制点取决于入口的一至四阶导数，之后保持此高度和角度。
    stop = np.zeros_like(slopes)
    stop[0] = BPoly.from_derivatives([0., 1.], [slopes, stop]).c[4, 0]
    curve = BPoly.from_derivatives([0., 1.], [slopes, stop])
    u = np.minimum(times/dt, 1.)
    values = curve(u)+entry[0]
    state = np.array([curve(u[0], nu=d)/(-dt)**d for d in range(5)])
    state[0] += entry[0]
    if u[0] == 1.:
        # 延拓已结束，常值段各阶导数严格为零，避免转场时长四次方放大舍入误差。
        state[1:] = 0.
    # 两个 Y 始终匀速，不参与调平的延拓。
    for axis in (1, 7):
        values[:, axis] = entry[0, axis]-times*entry[1, axis]
        state[:, axis] = entry[:, axis]
        state[0, axis] = values[0, axis]
    return values, state


def transfer_reference(left, right, duration, u, span):
    """以独立的边界插值器对照九次转场，位移项贯穿全程，导数项可提前归零。"""
    zero = np.zeros_like(left)
    start, stop = zero.copy(), zero.copy()
    start[0], stop[0] = left[0], right[0]
    values = BPoly.from_derivatives([0., 1.], [start, stop])(u)
    for state, sign, time in ((left, 1, u), (right, -1, 1-u)):
        deriv = state.copy()
        deriv[0] = 0.

        def hermite(width):
            scaled = deriv*(sign*duration*width)**np.arange(5)[:, None]
            return BPoly.from_derivatives([0., 1.], [scaled, zero])

        curve = hermite(1.)
        delta = curve(time)
        # 对 Z/P/R 分别寻找使两台导数项均落在跨度内的最长二分区间。
        for j in range(3):
            axes = [COMMAND[j], COMMAND[j+3]]
            bound = span[[j, j+3]]
            width, local = 1., curve
            while np.any(abs(local.c[:, 0, axes]) > bound):
                width /= 2
                local = hermite(width)
            if width < 1.:
                delta[:, axes] = local(np.minimum(time/width, 1.))[:, axes]
        values += delta
    return values


def verify_transfer(c, r, i, transfer, right):
    prev, f = r["fields"][i-1:i+1]
    coeff = expected_coefficients(c, prev, r["curves"][i-1])
    left = endpoint(coeff[-1], prev.duration/len(coeff), True)
    close("转场时间", transfer[[0, -1], 0], [prev.end, prev.end+f.transfer])
    close("双台转场端点", transfer[[0, -1], 1:], np.stack((left[0], right[0])))
    # 转场可在短过渡区间加密，按时刻找回原路由节点，再逐点验证全部新增节点。
    route = f.path[:-3]
    ix = np.argmin(abs(transfer[:, 0, None]-route[:, 0]), axis=0)
    close("V2.1 名义路径", transfer[ix, :3], route)
    u = (transfer[:, 0]-prev.end)/f.transfer
    span = np.maximum(np.ptp(np.vstack(r["stage_commands"][i-1:i+1]), axis=0), 1e-12)
    reference = transfer_reference(left, right, f.transfer, u, span)
    return close("双台转场解析值", transfer[:, 1:], reference, 1e-7)


def verify_field(c, r, i, coeff):
    f, p = r["fields"][i], c["scan12c"]
    h = sqrt(150**2-max(0., abs(f.x)-13)**2)
    lo, hi = max(-16.5, -h-f.y), min(16.5, h-f.y)
    a, b = (lo, hi) if f.sign > 0 else (hi, lo)
    pad = p["slit"]/2+p["sag"]
    close("含缓冲起止位置", [f.entry, f.exit],
          [a-f.sign*(pad+p["pre"]), b+f.sign*(pad+p["post"])])
    speed = f.sign*p["speed"]/1000
    close("匀速时间", f.duration, (f.exit-f.entry)/speed)
    k = ceil(abs(f.exit-f.entry)/p.get("segment_mm", 4.))
    curve = r["curves"][i]
    check(curve.shape == (k, 7, 3), f"曲线形状 {curve.shape}，预期 ({k},7,3)")
    expected = expected_coefficients(c, f, curve)
    close("双台系数", stage_path.stage_coefficients(r, i), expected)
    close("CSV 系数", coeff, expected)
    # τ 到时间的换算在正反扫均用正时长。
    jumps = []
    for d in range(6):
        q = polyder(coeff, d, axis=1, scl=k/f.duration)
        jumps.append(close(f"段间 D{d}", q[:-1].sum(1), q[1:, 0], 1e-6))

    t, y, z, sx, sy = r["trajectory"][i].T
    close("轨迹首末时刻", t[[0, -1]], [f.start, f.end])
    check(np.all(np.diff(t) > 0), "轨迹时间未严格递增")
    close("名义 Y", y, f.entry+speed*(t-f.start))
    u = (y-f.entry)/(f.exit-f.entry)
    close("合成轨迹", evaluate(curve, u), np.column_stack((z, sx, sy)))
    axes = evaluate(coeff, u)
    close("CSV 回算指令", axes[:, COMMAND], r["stage_commands"][i])
    parts = stage_path.segments(r, i)
    check(isinstance(parts, dict) and set(parts) == {"transfer", "settle", "scan"}, "分段键错误")
    for name, part in parts.items():
        check(isinstance(part, np.ndarray) and part.ndim == 2 and part.shape[1] == 13
              and part.dtype.kind == "f" and np.isfinite(part).all()
              and np.all(np.diff(part[:, 0]) > 0), f"{name} 数组或时间错误")
    close("扫描节点", parts["scan"], np.column_stack((t, axes)))
    wait = p["wait"]
    settle = parts["settle"]
    if wait:
        close("稳定段时间", settle[[0, -1], 0], [f.start-wait, f.start])
        values, start = settle_reference(expected[0], f.duration/k, f.start-settle[:, 0])
        close("稳定段", settle[:, 1:], values)
    else:
        start = endpoint(expected[0], f.duration/k, False)
        check(not len(settle), "零等待仍有稳定段")
    transfer = parts["transfer"]
    if len(settle):
        close("稳定与扫描接点", settle[-1], parts["scan"][0])
    if i:
        close("转场接点", transfer[-1], (settle if wait else parts["scan"])[0])
        transfer_error = verify_transfer(c, r, i, transfer, start)
    else:
        check(not len(transfer), "首场不应有转场")
        close("首场开始", f.start, wait)
        transfer_error = 0.
    return max(jumps), transfer_error


def verify_case(c):
    p = c["scan12c"]
    plan = scan.run(c)
    exposure = scan.run(c, grid="exposure", planned=plan)
    check(exposure["planning"] is plan, "曝光没有复用规划")
    fields = plan["fields"]
    count = 96 if p["extent"] == "96" else len(p["centers"])
    check(len(fields) == count, "场数错误")
    if p["route"] == "alternate":
        check([f.sign for f in fields] == [(-1)**i for i in range(count)], "正反扫顺序错误")
    if p["extent"] == "96":
        close("整片高度极值", [np.nanmin(plan["height"]), np.nanmax(plan["height"])], [-500, 500])
    else:
        close("场中心", [[f.x, f.y] for f in fields], p["centers"])
    for r, shape in ((plan, (count, 65, 17)), (exposure, (count, 19, 13))):
        check(r["valid"].shape == shape, "采样网格形状错误")
        check(np.array_equal(r["valid"], r["x"]**2+r["y"]**2 <= 150**2), "片内掩码错误")
        check(np.isnan(r["nce"][~r["valid"]]).all(), "片外 NCEz 应为 NaN")
    with tempfile.TemporaryDirectory(prefix="stage22-") as folder:
        blocks = read_csv(plan, Path(folder)/"双台系数.csv")
    joins, errors = [], []
    for i, (bounds, coeff) in enumerate(blocks):
        try:
            joins.append(verify_field(c, plan, i, coeff))
            errors.append([reconstruct(c, r, i, bounds, coeff) for r in (plan, exposure)])
        except AssertionError as exc:
            raise AssertionError(f"场 {i+1} 方向 {fields[i].sign:+}，{exc}") from exc
    counts = list(map(len, plan["curves"]))
    jump, transfer_error = np.max(joins, axis=0)
    err_plan, err_exp = np.max(errors, axis=0)
    print(f"{count} 场，段长上限 {p.get('segment_mm', 4):g} mm，{min(counts)}–{max(counts)} 段，"
          f"CSV {sum(counts)*12} 行，时间 D0–5 最大跳变 {jump:.3g}，"
          f"转场最大差 {transfer_error:.3g}，"
          f"规划/曝光 NCEz 最大回算误差 {err_plan:.3g}/{err_exp:.3g} nm", flush=True)
    return plan, exposure


class Stage22(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(scan.options({})["segment_mm"], 4.)
        for value in (.49999, 40.00001, np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                scan.options(settings(segment_mm=value))

    def test_ceil_boundary(self):
        # 39.5 mm 正好 10 段及刚超过 10 段。后者与整数的差高于浮点舍入量。
        for limit in (3.95, 3.9499999999999):
            with self.subTest(segment_mm=limit):
                plan = scan.run(settings(centers=[[0, 0]], segment_mm=limit))
                f = plan["fields"][0]
                self.assertEqual(len(plan["curves"][0]), ceil(abs(f.exit-f.entry)/limit))

    def test_full_wafer(self):
        for options in ({}, {"segment_mm": .5}, {"segment_mm": 40.}):
            with self.subTest(**options):
                plan, grid = verify_case(settings(extent="96", route="dp", **options))
                self.assertEqual(plan["valid"].sum(), 90744)
                self.assertEqual(grid["valid"].sum(), 20272)
                self.assertEqual({f.sign for f in plan["fields"]}, {-1, 1})
                self.assertLess(np.nanmean(plan["nce"]**2), np.nanmean(plan["height"]**2))

    def test_linear_extension(self):
        # 拟合精度诊断阈值由本脚本选定，独立于指令和 CSV 数值一致性的容差。
        for limit, smooth, tol in ((4., 1.5, .001), (.5, 1.5, .05), (.5, 0., .05)):
            with self.subTest(segment_mm=limit, smooth=smooth):
                c = settings(poly=PLANE, smooth=smooth, segment_mm=limit, pre=4., post=6.)
                plan, _ = verify_case(c)
                errors, rates = [], []
                u = np.linspace(0., 1., 1001)
                for f, curve in zip(plan["fields"], plan["curves"], strict=True):
                    y = f.y+f.entry+(f.exit-f.entry)*u
                    exact = np.tile([0., 1.2, -2.], (len(y), 1))
                    exact[:, 0] = 42+1.2*f.x-2*y
                    errors.append(np.max(abs(evaluate(curve, u)-exact), axis=0))
                    dt = f.duration/len(curve)
                    for end in (False, True):
                        state = endpoint(curve[-1 if end else 0], dt, end)
                        rates.append(abs(state[1, 0]+2*f.sign*c["scan12c"]["speed"]/1000))
                worst = np.max(errors, axis=0)
                print(f"坡面 smooth={smooth:g}，最大误差 Z {worst[0]:.6g} nm，"
                      f"Sx/Sy {worst[1]:.6g}/{worst[2]:.6g} µrad，"
                      f"端点 dZ/dt {max(rates):.6g} nm/ms", flush=True)
                i, axis = np.unravel_index(np.argmax(errors), np.shape(errors))
                self.assertLessEqual(worst[axis], tol, f"场 {i+1} 坡面外拓 {('Z', 'Sx', 'Sy')[axis]}")
                self.assertLessEqual(max(rates), tol, "坡面端点 dZ/dt 偏差 (nm/ms)")

    def test_execution(self):
        for limit, wait, share in ((.5, 3., 37.), (2.5, 0., 0.), (40., 3., 100.)):
            with self.subTest(segment_mm=limit):
                c = settings(segment_mm=limit, wait=wait, share_z=share)
                plan, grid = verify_case(c)
                changed = dict(c, scan12c=c["scan12c"] | {"segment_mm": 4.})
                fresh = scan.run(changed, grid="exposure", planned=plan)
                self.assertIsNot(fresh["planning"], plan)
                self.assertEqual(len(fresh["curves"][0]), 10)
                for i in range(2):
                    index = i*19*13+9*13+6
                    point = wafer_imaging.local(c, grid, index)
                    focus = grid["nce"][i, 9, 6]+c["focus"]+grid["pos"]*c["scan_tilt"]
                    close("逐缝离焦", point["focuses"], focus)
                    self.assertTrue(np.isfinite(point["image"]).all() and np.ptp(point["image"]) > 0)

    def test_batch_and_plot(self):
        from matplotlib.figure import Figure
        from litho.ui.scanning import scan_track3d

        c = settings(focus_step=0.)
        plan = scan.run(c)
        grid = scan.run(c, grid="exposure", planned=plan)
        result = wafer_imaging.run(c, grid)
        use = grid["valid"]
        self.assertEqual(result["stats"]["points"], use.sum())
        self.assertEqual(result["stats"]["max_error"], 0.)
        focus = grid["nce"][use]+c["focus"]+np.array([2., 0., -2.])
        w = np.array([2., 1., 5.])/8
        mean = focus @ w
        close("整批曝光离焦", result["focus"][use.ravel()], mean)
        close("整批曝光虚化", result["blur"][use.ravel()], np.sqrt((focus-mean[:, None])**2 @ w))
        print(f"逐点执行 {use.sum()} 点，计量有效 {result['valid'].sum()} 点", flush=True)
        for mode, col in (("ws_field", 1), ("rs_field", 7)):
            fig = Figure()
            scan_track3d.draw(fig, plan, 1, mode)
            xyz = np.column_stack(fig.axes[0].lines[0].get_data_3d())
            rows = stage_path.segments(plan, 1)["scan"]
            close(mode, xyz, rows[:, col:col+3]*[1., 1., -1.])


if __name__ == "__main__":
    unittest.main(verbosity=2)
