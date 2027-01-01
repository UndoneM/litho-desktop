"""工艺窗口内实际 SRAF 区域及其一像素周期邻域的显影安全检查。"""
import numpy as np
from scipy import ndimage as ndi

import litho.imaging.resist as resist


def check_window(cfg, images, doses, bars, cancel):
    """返回 [焦面, 剂量] 的最大有效剂量 / 显影阈值，无辅助条时返回零。"""
    def check():
        if cancel is not None and cancel():
            raise InterruptedError("辅助条安全检查已取消")

    check()
    mask = np.asarray(bars, dtype=bool)
    if (mask.ndim != 2 or mask.shape[0] != mask.shape[1]
            or len(mask) != cfg.get("n", len(mask)) or len(mask) < 2):
        raise ValueError("辅助层应为与计算网格一致的方阵")
    dose = np.asarray(doses, dtype=float)
    if dose.ndim != 1 or not np.isfinite(dose).all() or (dose < 0).any():
        raise ValueError("剂量应为一维有限非负数组")
    if isinstance(images, np.ndarray):
        aligned = images.ndim == 3 and images.shape[1:] == mask.shape
    else:
        aligned = all(np.shape(image) == mask.shape for image in images)
    if not aligned:
        raise ValueError("各焦面图与辅助层尺寸须一致")

    peaks = np.zeros((len(images), len(dose)), dtype=float)
    if not peaks.size or not mask.any():
        return peaks

    guard = ndi.maximum_filter(mask, size=3, mode="wrap")
    settings = dict(cfg, stochastic_on=False)
    threshold = float(settings.get("threshold", 12))
    # 确定性潜像随剂量线性缩放。逐焦面归约，不缓存潜像栈或复制保护区像素。
    for i, image in enumerate(images):
        check()
        field = resist.develop(settings, image, 1.)["latent"]
        maximum = field.max(where=guard, initial=0.)
        del field
        with np.errstate(over="ignore"):
            np.multiply(dose, maximum, out=peaks[i])
            peaks[i] /= threshold
        if not np.isfinite(peaks[i]).all():
            raise ValueError("辅助条峰值超出数值范围")
    check()
    return peaks
