"""大网格确定性显影。所有分块共享只读入射剂量，独占输出行。"""
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import litho.imaging.resist as resist


def develop(c, image, dose, cancel=lambda: False):
    """与 resist.develop 同值。仅在调用线程检查取消，回退路径在调用前后检查。"""
    def check():
        if cancel():
            raise InterruptedError("显影已取消")

    def original():
        check()
        result = resist.develop(c, image, dose, stochastic=c.get("stochastic_on", False))
        check()
        return result

    check()
    if (c.get("stochastic_on", False) or not isinstance(image, np.ndarray)
            or image.ndim != 2 or len(image) < 1024):
        return original()

    a, dx = resist._grid(c, image)
    minimum = a.min()
    if minimum < -1e-12:
        raise ValueError("光强不能为负")
    energy = resist._positive(c.get("dose", 40) if dose is None else dose, "曝光剂量", True)
    threshold = resist._positive(c.get("threshold", 12), "显影阈值")
    enabled = c.get("resist_on", True)
    sigma = resist._positive(c.get("blur", 2), "扩散长度", True) / dx if enabled else 0
    if sigma > 8:
        return original()  # FFT 周期热核不可分块
    check()

    # Clear 和常量捷径只能由整图决定，不能逐块调用 resist._diffuse。
    if minimum >= 1 - resist._CLEAR_TOL and a.max() <= 1 + resist._CLEAR_TOL:
        incident = np.full(a.shape, energy)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            incident = np.maximum(a, 0, order="C")
            incident *= energy
    if not np.isfinite(incident).all():
        raise ValueError("曝光剂量超出数值范围")
    radius = int(4 * sigma + 0.5)  # scipy.ndimage 默认 truncate=4
    if radius and incident.min() == incident.max():
        radius = 0
    check()
    latent = np.empty_like(incident) if radius else incident
    binary = np.empty(a.shape, dtype=bool)
    response = np.empty_like(incident)
    if enabled:
        gamma = resist._positive(c.get("contrast", 8), "胶对比度")
        log_threshold = np.log(threshold)
    n = len(a)

    def block(start):
        stop = min(start + 128, n)
        rows = slice(start, stop)
        if radius:
            lo, hi = start - radius, stop + radius
            source = (incident[lo:hi] if lo >= 0 and hi <= n
                      else incident[np.arange(lo, hi) % n])
            filtered = resist.ndimage.gaussian_filter(source, sigma, mode="wrap")
            latent[rows] = filtered[radius:-radius]
            if not np.isfinite(latent[rows]).all():
                raise ValueError("扩散后剂量超出数值范围")
        np.greater_equal(latent[rows], threshold, out=binary[rows])
        out = response[rows]
        if enabled:
            with np.errstate(divide="ignore", over="ignore"):
                np.log(latent[rows], out=out)
                out -= log_threshold
                out *= gamma
                resist.expit(out, out=out)
        else:
            out[:] = binary[rows]

    pool = ThreadPoolExecutor(max_workers=8)
    try:
        pending = [pool.submit(block, i) for i in range(0, n, 128)]
        for future in as_completed(pending):
            check()
            future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    check()
    return dict(latent=latent, resist=response, binary=binary, threshold=threshold)
