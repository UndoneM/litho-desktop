r"""V2.1 小窗口 RCWA 空中像对照，在仓库根目录加载环境后运行。

    $env:PYTHONPATH = (Resolve-Path .deps).Path
    python -B -m tools.verify_rcwa21
    python -B -m tools.verify_rcwa21 --gpu --repeat 3 --json
    python -B -m tools.verify_rcwa21 --tile-nm 48 --overlap .2 --fraction 1

--json 只向标准输出写 JSON。每次测量重建成像器，三个焦面共享一次掩模求解。
vs_full6 统一对照 CPU 全域 ±6 阶，vs_cpu 对照同一方法的 CPU 结果。
vs_fixed 为同后端同阶全域对照，自适应按其阶数上限比较。
仅沿一个方向变化的两组条纹额外比较固定 ±20 阶与上限 ±20 阶的自适应解。
"""
import argparse
import json
import os
import platform
from statistics import median
from time import perf_counter

import numpy as np
import scipy

from litho.core import precision
from litho.imaging import compute_backend, source
from litho.imaging.optics import Optics


BASE = dict(n=128, size=96., wavelength=13.5, na=.33, mag=4., angle=6.,
            mask_axis="x", mask_height=60., absorber_n=.95, absorber_k=.03, ml_pairs=40,
            source="point", polarization="unpolarized", em_on=True, mask3d_on=False,
            scan_on=False, aberration_on=False, trace_on=False, jones_on=False, tmm_on=False,
            apo_on=False, pupil_on=False, flare_on=False, oob_on=False, jitter_on=False,
            rcwa_tile_nm=64., rcwa_overlap=.2, rcwa_fraction=.3)
FOCUS_NM = (0., -50., 50.)
# 分区、混合与全域 3 阶同阶。用 5→6 阶的变化检查对照本身对截断的敏感性。
METHODS = {
    "full6": dict(rcwa_method="full", rcwa_order=6, rcwa_adaptive=False),
    "full3": dict(rcwa_method="full", rcwa_order=3, rcwa_adaptive=False),
    "tiles": dict(rcwa_method="tiles", rcwa_order=3, rcwa_adaptive=False),
    "hybrid": dict(rcwa_method="hybrid", rcwa_order=3, rcwa_adaptive=False),
    "full5": dict(rcwa_method="full", rcwa_order=5, rcwa_adaptive=False),
    "adaptive": dict(rcwa_method="full", rcwa_order=6, rcwa_adaptive=True),
}
# 条纹可消去平移不变轴上的非零级，避免在二维拐角上做昂贵的 20 阶稠密求解。
STRIPE_METHODS = {
    "full20": dict(rcwa_method="full", rcwa_order=precision.MAX_ORDER, rcwa_adaptive=False),
    "adaptive20": dict(rcwa_method="full", rcwa_order=precision.MAX_ORDER, rcwa_adaptive=True),
}
LIMITS = ("有限阶全域对照非真值。误差仅适用于本组周期图形、材料、照明和采样，"
          "不可泛化。自适应容差针对复振幅增阶变化，不能保证空中像误差。")
TIMING = ("后端预热后，每轮清空电磁响应缓存。计时含 Optics 构造和三个焦面成像，"
          "报告中位数和末轮图像误差。特征分解在 CPU 上执行。")
METRIC = ("相对 L2 = ‖待测强度 − 对照强度‖₂ / ‖对照强度‖₂，"
          "最大绝对差为逐像素强度差绝对值的最大值。均按焦面独立计算。")


def patterns():
    """0.75 nm/像素。普通条纹周期 48 nm，L 形外边长 60 nm，两者开口宽 24 nm。"""
    y, x = np.indices((BASE["n"], BASE["n"]))
    stripes = (x % 64 >= 16) & (x % 64 < 48)
    corner = (x >= 24) & (x < 104) & (y >= 24) & (y < 104) & ((x < 56) | (y < 56))
    # 名义周期 16 nm、占空比 1/2，按像素中心取样。高次谐波可在增阶时突然进入。
    dense = ((x + .5) * 6 / BASE["n"]) % 1 < .5
    return {"条纹": stripes, "二维拐角": corner, "密集条纹": dense}


def errors(images, reference):
    """逐焦面比较原始清场归一强度，分母为同一焦面的整图 L2 范数。"""
    if images.shape != reference.shape or images.ndim != 3:
        raise ValueError("空中像须为相同形状的三维焦面序列")
    diff = images - reference
    norm = np.linalg.norm(reference, axis=(1, 2))
    if not np.isfinite(diff).all() or not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("空中像非有限或对照全暗，无法计算相对误差")
    return dict(relative_l2=(np.linalg.norm(diff, axis=(1, 2)) / norm).tolist(),
                max_abs=np.max(np.abs(diff), axis=(1, 2)).tolist())


def measure(c, mask, repeat):
    if repeat < 1:
        raise ValueError("重复次数至少为 1")
    times = []
    drift = 0.
    for i in range(repeat):
        compute_backend.clear_response_cache()
        start = perf_counter()
        optics = Optics(c, mask)
        frames = [optics.image(z) for z in FOCUS_NM]
        times.append(1000 * (perf_counter() - start))
        images = np.stack(frames)
        # 固定为轴上单点源。读本次成像诊断，避免重算或把阶数上限当作实际阶数。
        info, = optics.electromagnetic.reports.values()
        del optics, frames
        if info["method"] != c["rcwa_method"] or info["adaptive"] != c["rcwa_adaptive"]:
            raise RuntimeError("成像器实际使用的 RCWA 方法与请求不符")
        if info.get("reason") == "solver_failed":
            raise RuntimeError(f"自适应求解失败，{info['message']}")
        if i == 0:
            first = images
        else:
            drift = max(drift, float(np.max(np.abs(images - first))))
    return images, dict(times_ms=times, median_ms=median(times), repeat_max_abs=drift,
                        solver=info)


def gpu_status(requested):
    if not requested:
        return dict(status="disabled")
    info = compute_backend.backend_status(dict(compute_backend="gpu"))
    if info["active"] != "gpu":
        return dict(status="skipped", reason=info["reason"])
    from litho.imaging import rcwa_cuda
    try:
        rcwa_cuda.get_backend()
    except RuntimeError as exc:
        return dict(status="skipped", reason=str(exc))
    return dict(status="enabled", device=info["device"])


def evaluate(*, repeat=1, gpu=False, tol=.01, tile_nm=BASE["rcwa_tile_nm"],
             overlap=BASE["rcwa_overlap"], fraction=BASE["rcwa_fraction"]):
    from litho.imaging.rcwa_tiles import tile_geometry

    base = dict(BASE, rcwa_tol=tol, rcwa_tile_nm=tile_nm,
                rcwa_overlap=overlap, rcwa_fraction=fraction)
    beams = source.samples(base)
    local = dict(base, **METHODS["tiles"])
    precision.validate(local)
    side, margin, count = tile_geometry(local, base["n"])
    status = gpu_status(gpu)
    backends = ["cpu", "gpu"] if status["status"] == "enabled" else ["cpu"]
    cases = patterns()
    for backend in backends:
        warm = dict(base, compute_backend=backend, **METHODS["full3"])
        measure(warm, cases["条纹"], 1)

    rows = []
    for name, mask in cases.items():
        frames = {}
        methods = METHODS | STRIPE_METHODS if np.all(mask == mask[:1]) else METHODS
        for method, settings in methods.items():
            for backend in backends:
                c = dict(base, compute_backend=backend, **settings)
                precision.validate(c)
                images, result = measure(c, mask, repeat)
                frames[backend, method] = images
                if backend == "gpu":
                    result["vs_cpu"] = errors(images, frames["cpu", method])
                if settings["rcwa_adaptive"] or settings["rcwa_method"] != "full":
                    fixed = "full" + str(c["rcwa_order"])
                    result["vs_fixed"] = errors(images, frames[backend, fixed])
                rows.append(dict(pattern=name, method=method, backend=backend,
                                 vs_full6=errors(images, frames["cpu", "full6"]), **result))
    return dict(config=base, methods=METHODS | STRIPE_METHODS, focus_nm=FOCUS_NM, repeat=repeat,
                reference="cpu/full6", full_required=precision.required_orders(base, beams).tolist(),
                local_required=precision.solver_orders(local, beams).tolist(),
                tiles=dict(side_px=side, overlap_px=margin, per_axis=count),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                gpu=status, timing=TIMING, metric=METRIC, limitations=LIMITS, results=rows)


def summary(report):
    tile, gpu = report["tiles"], report["gpu"]
    print("96 nm 周期窗口，128×128，轴上点源，非偏振。统一对照为 CPU 全域 ±6 阶。")
    print("条纹周期 48 nm，二维拐角外边长 60 nm，密集条纹名义周期 16 nm。")
    print(f"局部边长 {tile['side_px']} px，每侧重叠 {tile['overlap_px']} px，"
          f"每轴 {tile['per_axis']} 块，混合严格块目标比例 {report['config']['rcwa_fraction']:.2%}。")
    if tile["per_axis"] == 1:
        print("当前分区覆盖整个窗口，仅用于单块一致性检查。")
    print(f"分区与混合均为 ±3 阶，增阶为全域自适应，数字表示上限，容差 {report['config']['rcwa_tol']:g}。")
    print("条纹另测 ±20 阶。自适应达到上限时与该定阶解相同，误差为零也可能尚未收敛。")
    if gpu["status"] == "skipped":
        print("跳过 GPU，" + gpu["reason"])
    elif gpu["status"] == "enabled":
        print("GPU", gpu["device"])
    print(f"每项 {report['repeat']} 轮。{report['timing']}")
    print(report["metric"])
    print("末三列取跨焦面最大值。同阶列对照同后端定阶全域，自适应按上限对照。"
          "CPU 列为同方法 GPU 相对 CPU 的 L2 比。")
    labels = dict(full6="全域6 ", full3="全域3 ", full5="全域5 ", tiles="分区  ",
                  hybrid="混合  ", adaptive="增阶6 ", full20="全域20", adaptive20="增阶20")
    pattern = None
    for row in report["results"]:
        if row["pattern"] != pattern:
            pattern = row["pattern"]
            print(f"\n【{pattern}】")
            print("方法   后端  耗时/ms      相对 L2（0 / -50 / +50 nm）     最大绝对差     同阶       CPU")
        err = row["vs_full6"]
        rel = " / ".join(f"{v:8.3%}" for v in err["relative_l2"])
        paired = f"{max(row['vs_cpu']['relative_l2']):.3g}" if "vs_cpu" in row else "—"
        fixed = f"{max(row['vs_fixed']['relative_l2']):.3%}" if "vs_fixed" in row else "—"
        info = row["solver"]
        detail = ""
        if info["adaptive"]:
            state = "复谱变化达标" if info["converged"] else info.get("warning", "未确认收敛")
            detail = f"±{info['order']} 阶，{state}"
        elif info["method"] != "full":
            detail = f"严格块 {info['strict_tiles']}/{info['total_tiles']}"
        print(f"{labels[row['method']]} {row['backend'].upper()} "
              f"{row['median_ms']:8.2f}   {rel}   {max(err['max_abs']):10.3g}"
              f"  {fixed:>9}  {paired:>9} {detail}".rstrip())
    if report["repeat"] > 1:
        print("各轮相对首轮最大绝对差", f"{max(r['repeat_max_abs'] for r in report['results']):.3g}")
    print(report["limitations"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", action="store_true", help="追加同一算法的 GPU 对照，不可用时注明原因")
    parser.add_argument("--repeat", type=int, default=1, help="各配置重复测量次数，默认 1")
    parser.add_argument("--tol", type=float, default=.01, help="自适应相对容差，默认 0.01")
    parser.add_argument("--tile-nm", type=float, default=BASE["rcwa_tile_nm"],
                        help="含重叠的最大边长，默认 64 nm，达到 96 nm 时为单块")
    parser.add_argument("--overlap", type=float, default=BASE["rcwa_overlap"],
                        help="单侧重叠比例，默认 0.2")
    parser.add_argument("--fraction", type=float, default=BASE["rcwa_fraction"],
                        help="混合严格块比例，默认 0.3")
    parser.add_argument("--json", action="store_true", help="输出 JSON，误差数组顺序同 focus_nm")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("重复次数至少为 1")
    try:
        precision.validate_rcwa(dict(rcwa_tol=args.tol, rcwa_tile_nm=args.tile_nm,
                                     rcwa_overlap=args.overlap, rcwa_fraction=args.fraction))
    except ValueError as exc:
        parser.error(str(exc))
    if args.gpu:
        os.environ.setdefault("CUDA_CACHE_DISABLE", "1")
    report = evaluate(repeat=args.repeat, gpu=args.gpu, tol=args.tol,
                      tile_nm=args.tile_nm, overlap=args.overlap, fraction=args.fraction)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        summary(report)


if __name__ == "__main__":
    main()
