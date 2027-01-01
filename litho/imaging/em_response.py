"""Bridge periodic mask scattering, projection-pupil Jones matrices and Abbe imaging."""
from hashlib import blake2b
from copy import deepcopy

import numpy as np

from litho.core.precision import check_coverage
from litho.imaging import jones
from litho.imaging.compute_backend import cached_response


def _frozen(v):
    if isinstance(v, dict):
        return tuple(sorted((k, _frozen(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(map(_frozen, v))
    return v


_MASK_KEYS = ("size", "mag", "angle", "mask_axis", "na", "wavelength", "mask_height",
              "absorber_n", "absorber_k", "ml_pairs", "ml_layers", "ml_substrate", "rcwa_order")


class Electromagnetic:
    """One immutable optical configuration. Only the mask response is shared.

    Source *weights*, defocus, dose, Zernikes and Jones pupil do not enter
    the mask boundary problem. All of them remain active during propagation.
    """
    def __init__(self, c, mask, beams, cancel):
        self.c = dict(c)
        for name in ("ml_layers", "ml_substrate", "source_jones"):
            if name in c:
                self.c[name] = deepcopy(c[name])
        c = self.c
        self.per_source = False
        self.beams = beams
        self.cancel = cancel
        self.em = c.get("em_on", False)
        self.order = c.get("rcwa_order", 3)
        if c.get("jones_on", True) and c.get("source_jones") is not None:
            states = c["source_jones"]
            self.per_source = len(states) > 0
            if len(states) and len(states) != len(beams):
                raise ValueError(f"逐源偏振有 {len(states)} 行，当前有 {len(beams)} 个正权光源。"
                                 "请重新导入对应的表，或关闭逐源偏振。")
        if c.get("jones_on", True) and c.get("jones_map") is not None:
            self.c["jones_map"] = np.array(c["jones_map"], float, copy=True)
        if self.em:
            if not (isinstance(self.order, (int, np.integer)) and 1 <= self.order <= 7):
                raise ValueError("RCWA 阶数须为 1 到 7。")
            check_coverage(c, beams)
            if not np.all((mask == 0) | (mask == 1)):
                raise ValueError("RCWA 需要 0/1 二值掩模，请先将灰度图转为二值版图。")
            self.mask = np.ascontiguousarray(mask.real, dtype=np.uint8)
            self.key = _frozen({k: c[k] for k in _MASK_KEYS if k in c})
            self.mask_id = (self.mask.shape, blake2b(self.mask, digest_size=24).digest())

    def clear_power(self):
        """Full-open zero order, including relative source throughput."""
        x, y = self.beams[:, :2].T * self.c.get("na", .33)
        z = np.sqrt(np.maximum(0., 1.-x*x-y*y))
        if not self.em and not self.per_source:
            return jones.clear_power(self.c, x, y, z, 0)
        power = np.zeros(len(x))
        for k, (sx, sy, _) in enumerate(self.beams):
            if self.cancel is not None and self.cancel():
                raise InterruptedError("清场定标已取消")
            clear = None
            if self.em:
                from .rcwa import clear as zero
                clear = cached_response(("open", self.key, sx, sy),
                                        lambda: zero(self.c, sx, sy))[None]
            power[k] = jones.clear_power(self.c, x[k:k+1], y[k:k+1], z[k:k+1], k, clear)[0]
        return power

    def vectors(self, index, x, y, z, i, j):
        mask_jones = None
        if self.em:
            from .rcwa import solve, _geometry
            sx, sy = self.beams[index, :2]
            key = ("pattern", self.key, self.mask_id, sx, sy)
            matrix = cached_response(key, lambda: solve(self.c, self.mask, sx, sy, self.cancel))
            if np.any(np.maximum(np.abs(i), np.abs(j)) > self.order):
                raise ValueError("RCWA 截断不足，无法合成全部通光级次。")
            mask_jones = matrix[j+self.order, i+self.order]
            # 倏逝级参与近场耦合，没有向物镜传播的远场功率。
            u, v, step, _ = _geometry(self.c, sx, sy)
            mask_jones[np.hypot(u+step*i, v+step*j) >= 1.] = 0.
        return jones.vectors(self.c, x, y, z, index, mask_jones)
