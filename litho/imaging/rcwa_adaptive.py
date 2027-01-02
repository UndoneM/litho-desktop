"""逐照明点增阶，估计物镜可接收的复 Jones 系数的截断误差。"""
from numbers import Integral, Real

import numpy as np
from scipy import fft, ndimage

from litho.core import precision


# 真空传播级按单位入射功率归一。总功率低于双精度舍入尺度时，
# 用固定振幅下限，避免暗场中的微小数值噪声主导相对误差。
_AMPLITUDE_FLOOR = np.sqrt(np.finfo(float).eps)


def _period(rows):
    """沿首轴的最小整像素周期。只认逐像素相等，微小缺陷也会打破平移对称。"""
    n = len(rows)
    for p in range(1, n//2 + 1):
        if n % p == 0 and np.array_equal(rows[:p], rows[p:2*p]):
            if np.array_equal(rows[2*p:], rows[p:-p]):
                return p
    return n


def _structure(mask):
    """返回主峰阶、最远显著峰阶、各变化轴在全窗口中的谐波步长。"""
    a = np.asarray(mask)
    if (a.ndim != 2 or not a.size or a.dtype.kind not in "biufc"
            or not np.all((a == 0) | (a == 1))):
        raise ValueError("RCWA 需要非空二维 0/1 掩模")
    ny, nx = a.shape
    py = _period(a)
    px = _period(a[:py].T)
    if py == px == 1:
        # 恒定掩模没有结构谐波，沿用普通的逐阶确认。
        return 0, 0, (1,)

    ry, rx = ny//py, nx//px
    steps = tuple(sorted({r for p, r in ((py, ry), (px, rx)) if p > 1}))
    # 在原胞上取实 FFT，按定阶卷积的像素积分 sinc 修正振幅。
    # 去掉 DC 后按峰值比较，互补的亮场和暗场图形共用同一保护阶。
    cell = a[:py, :px].real.astype(np.float64, copy=False)
    amp = np.abs(fft.rfft2(cell, norm="forward", workers=1))
    amp[0, 0] = 0.
    # h 只依赖 |my|、|mx|。合并两种斜向，保证在 DC 轴和 Nyquist
    # 边界找局部峰时，转置掩模不会改变邻域。
    row = np.arange(py//2 + 1)
    amp = np.maximum(amp[:len(row)], amp[-row])
    amp *= np.sinc(fft.rfftfreq(py))[:, None]
    amp *= np.sinc(fft.rfftfreq(px))
    # 仅保护功率达到最强非 DC 峰 10% 的局部峰。保留半占空条纹
    # 的三次谐波，避免把单调衰减的谱尾或微弱采样旁瓣也当作远峰。
    peak = amp.max()
    maxima = ndimage.maximum_filter(amp, size=3, mode="nearest")
    y, x = np.nonzero((amp >= maxima*(1 - 1e-12)) & (amp >= np.sqrt(.1)*peak))
    orders = np.maximum(y*ry, x*rx)
    main = orders[amp[y, x] >= peak*(1 - 1e-12)].max()
    return int(main), int(orders.max()), steps


def _passing_orders(c, sx, sy, h):
    from litho.imaging.rcwa import _geometry

    x, y, step, _ = _geometry(c, sx, sy)
    f = c.get("size", 256.) * c.get("na", .33) / c.get("wavelength", 13.5)
    j, i = np.ogrid[-h:h+1, -h:h+1]
    # 与 Optics._path 的含边界圆瞳和 Electromagnetic.vectors 的传播条件一致。
    pupil = (sy + j/f)**2 + (sx + i/f)**2 <= 1 + 3e-12
    propagating = np.hypot(x + step*i, y + step*j) < 1.
    row, col = np.nonzero(pupil & propagating)
    return row - h, col - h


def solve_adaptive(c, mask, sx, sy, cancel, solve_fixed):
    """返回最后一次有效的原尺寸矩阵和逐阶记录，首阶无残差。

    同一照明点始终比较相同的通光级次，四个复偏振分量一起计算
    ||J_h - J_prev||₂ / max(||J_h||₂, 振幅下限)。prev 为上一实际求解阶。
    主峰 peak_order 进入后连续两次有效增阶达标且已覆盖最远显著峰
    guard_order，才允许提前结束。history 只记录实际求解的阶数。
    上限不足以覆盖圆瞳时只解上限阶并标明覆盖不足。数值求解失败时
    保留已有解，首阶失败或取消则直接抛出异常。
    """
    # 定阶模块也可调用本入口，延迟导入以免循环依赖。
    from litho.imaging.rcwa import _check

    _check(cancel)
    limit = c.get("rcwa_order", 3)
    tol = c.get("rcwa_tol", .01)
    if (isinstance(limit, bool) or not isinstance(limit, Integral)
            or not 1 <= limit <= precision.MAX_ORDER):
        raise ValueError(f"rcwa_order 须为 1..{precision.MAX_ORDER} 的整数")
    if isinstance(tol, bool) or not isinstance(tol, Real) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("rcwa_tol 须为正的有限相对误差")

    required = int(precision.required_orders(c, [[sx, sy]])[0])
    limit = int(limit)
    start = min(limit, max(1, required))
    j, i = _passing_orders(c, sx, sy, start)
    peak, guard, steps = _structure(mask)
    history = []
    previous = None
    streak = 0
    reason = "insufficient_coverage" if required > limit else "order_limit"
    failure = {}
    for h in range(start, limit + 1):
        _check(cancel)
        # 精确重复超胞中，入射零级只耦合到各变化轴重复数的整数倍。
        # 无新增谐波时跳过求解，但始阶和用户上限始终返回实际阶尺寸。
        effective = any(h % step == 0 for step in steps)
        if not effective and h != start and h != limit:
            continue
        try:
            cfg = dict(c, rcwa_order=h, rcwa_adaptive=False)
            candidate = solve_fixed(cfg, mask, sx, sy, cancel)
            _check(cancel)
            if candidate.shape != (2*h+1, 2*h+1, 2, 2):
                raise ValueError(f"RCWA 第 {h} 阶 Jones 矩阵尺寸错误")
            if not np.isfinite(candidate).all():
                raise FloatingPointError("RCWA 模态解非有限")
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            if previous is None:
                raise
            reason = "solver_failed"
            failure = dict(failed_order=h, message=str(exc))
            break

        current = candidate[j+h, i+h].astype(np.complex128, copy=False)
        error = None
        if previous is not None:
            scale = max(np.linalg.norm(current), _AMPLITUDE_FLOOR)
            error = float(np.linalg.norm(current - previous) / scale)
            if effective and h > peak:
                streak = streak + 1 if error <= tol else 0
        history.append(dict(order=h, error=error, effective=effective and previous is not None,
                            eligible=effective and previous is not None and h > peak, streak=streak))
        matrix = candidate
        previous = current
        if h >= guard and streak >= 2:
            reason = "converged"
            break

    # 上限可能落在两个重复谐波之间。空增阶产生的近零变化不能替代有效比较。
    eligible = [r for r in history if r["eligible"]]
    floor = max(1, required, peak)
    for _ in range(2):
        floor = min((floor//step + 1)*step for step in steps)
    info = dict(order=history[-1]["order"], error=history[-1]["error"], history=history,
                valid_steps=len(eligible), effective_error=eligible[-1]["error"] if eligible else None,
                minimum_limit=max(floor, guard), streak=streak,
                converged=reason == "converged", reason=reason, required_order=required,
                peak_order=peak, guard_order=guard, **failure)
    if reason == "order_limit":
        if limit < guard:
            info["warning"] = f"上限 {limit} 阶未覆盖掩模显著频谱峰 {guard} 阶，未确认收敛"
        else:
            info["warning"] = f"达到上限 {limit} 阶，主峰后未连续两次有效增阶达标，未确认收敛"
    elif reason == "insufficient_coverage":
        info["warning"] = f"上限 {limit} 阶未覆盖通光所需的 {required} 阶，未确认收敛"
    return matrix, info
