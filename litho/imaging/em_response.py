"""Bridge periodic mask scattering, projection-pupil Jones matrices and Abbe imaging."""
from hashlib import blake2b
from copy import deepcopy
from collections import OrderedDict
import json
from threading import Lock

import numpy as np

from litho.core import precision
from litho.imaging import jones, rcwa_convergence
from litho.imaging.compute_backend import cached_response
from litho.imaging.rcwa_linalg import capture_backends


def _frozen(v):
    if isinstance(v, dict):
        return tuple(sorted((k, _frozen(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(map(_frozen, v))
    return v


_MASK_KEYS = ("size", "mag", "angle", "mask_axis", "na", "wavelength", "mask_height",
              "absorber_n", "absorber_k", "ml_pairs", "ml_layers", "ml_substrate",
              "compute_backend", "rcwa_eig", "rcwa_order", "rcwa_method", "rcwa_adaptive",
              "rcwa_tol", "rcwa_tile_nm", "rcwa_overlap", "rcwa_fraction",
              "defect_on", "defect_x_nm", "defect_y_nm", "defect_radius_nm",
              "defect_height_nm", "defect_depth")


def _solve(c, mask, sx, sy, cancel):
    from . import rcwa
    from .rcwa_adaptive import solve_adaptive

    method = c.get("rcwa_method", "full")
    adaptive = c.get("rcwa_adaptive", False)
    stats = dict(order=0, min_order=precision.MAX_ORDER, checked=0, failed=0, reused=0,
                 error=None, effective_error=None, causes={}, converged=None, method=method, adaptive=adaptive,
                 limit=int(c.get("rcwa_order", 3)), tolerance=float(c.get("rcwa_tol", .01)),
                 required_order=int(precision.solver_orders(c, [[sx, sy]])[0]))
    # 仅在同一照明点、同一物理尺寸、加窗前按块复用。最多约 27 MiB。
    repeated = OrderedDict()

    def local(cfg, patch, u, v, stop):
        rcwa._check(stop)
        if method != "full":
            key = blake2b(np.ascontiguousarray(patch), digest_size=24).digest()
            if key in repeated:
                repeated.move_to_end(key)
                stats["reused"] += 1
                return repeated[key]
        # 纯均匀层由解析解给出，不把重复的零差异当作增阶证据。
        uniform = (not cfg.get("mask_height", 60.) or
                   (cfg.get("absorber_n", .95) == 1. and cfg.get("absorber_k", .03) == 0.) or
                   not patch.any() or patch.all())
        if adaptive and not uniform:
            matrix, record = solve_adaptive(cfg, patch, u, v, stop, rcwa.solve)
            if record["reason"] == "insufficient_coverage":
                raise ValueError("局部 RCWA 未覆盖通光级次，请检查分区和阶数。")
            stats["checked"] += 1
            rcwa_convergence.add_check(stats, record)
            if not record["converged"]:
                stats["failed"] += 1
            if record["error"] is not None:
                stats["error"] = max(stats["error"] or 0., record["error"])
            stats["converged"] = stats["failed"] == 0
            if method == "full":
                stats.update(record)
            elif record["reason"] == "solver_failed":
                stats["message"] = record.get("message", "局部模态求解失败")
        else:
            matrix = rcwa.solve(cfg, patch, u, v, stop)
        used = matrix.shape[0] // 2
        stats["order"] = max(stats["order"], used)
        stats["min_order"] = min(stats["min_order"], used)
        if method != "full":
            if len(repeated) >= 256:
                repeated.popitem(last=False)
            repeated[key] = matrix
        return matrix

    rcwa._check(cancel)
    with capture_backends() as backends:
        if method == "full":
            matrix = local(c, mask, sx, sy, cancel)
        else:
            from .rcwa_tiles import solve_tiles
            matrix, info = solve_tiles(c, mask, sx, sy, cancel, local)
            stats.update({k: v for k, v in info.items() if k not in stats})
            if not stats["order"]:
                stats["min_order"] = 0
        stats["backend"] = " / ".join(sorted(backends)) or "均匀层解析解"
    if c.get("defect_on"):
        from .mask_physics import apply_defect
        matrix = apply_defect(c, mask, sx, sy, matrix, cancel)
        stats["buried_defect"] = "local multilayer correction"
    stats["spectrum_order"] = matrix.shape[0] // 2
    rcwa_convergence.label(stats)
    rcwa._check(cancel)
    return matrix, stats


def solve_mask(c, mask, sx, sy, cancel=None):
    """逐源诊断入口，谱的索引中心由返回矩阵尺寸决定。"""
    from .rcwa import _check
    _check(cancel)
    precision.validate_rcwa(c)
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or mask.shape[0] != mask.shape[1]:
        raise ValueError("成像窗口须为非空正方形")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("RCWA 需要 0/1 二值掩模")
    c = dict(c, n=mask.shape[0])
    precision.check_coverage(c, [[sx, sy]])
    if c.get("edge_roughness_on"):
        from .mask_physics import roughen
        mask = roughen(c, mask)
    return _solve(c, np.ascontiguousarray(mask.real, dtype=np.uint8), sx, sy, cancel)


def format_reports(reports):
    if not reports:
        return ""
    rows = list(reports.values())
    method = rows[0]["method"]
    name = precision.RCWA_METHODS[method]
    lo = min(r["min_order"] for r in rows)
    hi = max(r["order"] for r in rows)
    parts = [f"RCWA {name} · {len(rows)} 个源",
             f"实际 h = {lo}" + (f"–{hi}" if hi > lo else "") if hi else "仅解析项"]
    if method != "full":
        parts.append(f"每源局部 RCWA {rows[0]['strict_tiles']}/{rows[0]['total_tiles']} 块")
        parts.append(f"重复块累计复用 {sum(r['reused'] for r in rows)} 次")
    verdict = rcwa_convergence.summarize(reports)
    if verdict:
        parts.append(verdict["headline"])
    if rows[0]["adaptive"]:
        checked = sum(r["checked"] for r in rows)
        failed = sum(r["failed"] for r in rows)
        errors = [r["effective_error"] for r in rows if r.get("effective_error") is not None]
        if checked:
            if not verdict or method != "full":
                parts.append(f"{failed}/{checked} 次未确认收敛" if failed else "通光复谱连续两次达标")
            if errors:
                parts.append(f"最大末次有效相对变化 {max(errors):.3%}")
            if any(r.get("message") for r in rows):
                parts.append("有数值求解失败，保留最后有效阶")
    parts.extend(sorted({r["backend"] for r in rows}))
    return " · ".join(parts)


class Electromagnetic:
    """One immutable optical configuration. Only the mask response is shared.

    Source *weights*, defocus, dose, Zernikes and Jones pupil do not enter
    the mask boundary problem. All of them remain active during propagation.
    """
    def __init__(self, c, mask, beams, cancel):
        self.c = dict(c)
        for name in ("ml_layers", "ml_substrate", "source_jones", "mirror_pose"):
            if name in c:
                self.c[name] = deepcopy(c[name])
        c = self.c
        self.per_source = False
        self.beams = beams
        self.cancel = cancel
        self.em = c.get("em_on", False)
        self.order = c.get("rcwa_order", 3)
        self.reports = {}
        self.on_source = None
        self.workers = 1
        # 只统计本引擎真正执行的求解。不能把缓存内的历史 GPU 标签作为本次使用证据。
        self._execution_lock = Lock()
        self._executed = {}
        if c.get("jones_on", True) and c.get("source_jones") is not None:
            states = c["source_jones"]
            self.per_source = len(states) > 0
            if len(states) and len(states) != len(beams):
                raise ValueError(f"逐源偏振有 {len(states)} 行，当前有 {len(beams)} 个正权光源。"
                                 "请重新导入对应的表，或关闭逐源偏振。")
        if c.get("jones_on", True) and c.get("jones_map") is not None:
            self.c["jones_map"] = np.array(c["jones_map"], float, copy=True)
        if self.em:
            precision.validate_rcwa(c)
            precision.check_coverage(c, beams)
            if not np.all((mask == 0) | (mask == 1)):
                raise ValueError("RCWA 需要 0/1 二值掩模，请先将灰度图转为二值版图。")
            self.mask = np.ascontiguousarray(mask.real, dtype=np.uint8)
            from .source_pool import worker_plan
            self.workers, self._source_bytes, self.schedule = worker_plan(c, self.mask, beams)
            self.key = _frozen({k: c[k] for k in _MASK_KEYS if k in c})
            self.mask_id = (self.mask.shape, blake2b(self.mask, digest_size=24).digest())

    def clear_power(self, slit_pos=None):
        """Full-open zero order, including relative source throughput."""
        cfg = self.c if slit_pos is None else dict(self.c, _slit_pos=slit_pos)
        x, y = self.beams[:, :2].T * self.c.get("na", .33)
        z = np.sqrt(np.maximum(0., 1.-x*x-y*y))
        if not self.em and not self.per_source:
            return jones.clear_power(cfg, x, y, z, 0)
        power = np.zeros(len(x))
        for k, (sx, sy, _) in enumerate(self.beams):
            if self.cancel is not None and self.cancel():
                raise InterruptedError("清场定标已取消")
            clear = None
            if self.em:
                from .rcwa import clear as zero
                clear = cached_response(("open", self.key, sx, sy),
                                        lambda: zero(self.c, sx, sy))[None]
            power[k] = jones.clear_power(cfg, x[k:k+1], y[k:k+1], z[k:k+1], k, clear)[0]
        return power

    def response(self, index, cancel):
        """只求解或读取掩模谱。工作线程不接触进度回调和逐源报告。"""
        sx, sy = self.beams[index, :2]
        key = ("pattern", self.key, self.mask_id, sx, sy)

        def compute():
            from .source_pool import gpu_lane, reserve_source
            with reserve_source(self._source_bytes, cancel, self.c):
                m, info = _solve(self.c, self.mask, sx, sy, cancel)
            gpu = any(part.startswith("GPU 矩阵乘") for part in info["backend"].split(" / "))
            with self._execution_lock:
                self._executed[int(index)] = gpu_lane() if gpu else None
            # 谱与诊断一起缓存，命中时保留真实阶数和未收敛警告。
            raw = json.dumps(info, ensure_ascii=False, allow_nan=False,
                             default=lambda v: v.tolist()).encode("utf8")
            return m, np.frombuffer(raw, dtype=np.uint8)

        return cached_response(key, compute, cancel=cancel)

    def execution_summary(self):
        """本次新求解的照明点和使用过的 CUDA 流数。流数不等于设备同时执行的内核数。"""
        with self._execution_lock:
            slots = tuple(self._executed[i] for i in self.reports if i in self._executed)
        lanes = [value for value in slots if value is not None]
        solved = len(slots)
        text = f"RCWA 本次新求解 {solved} 个源 · 复用响应 {len(self.reports)-solved} 个源"
        if lanes:
            streams = len(set(lanes) - {0})
            mode = f"使用 {streams} 条独立 CUDA 流" if streams else "CUDA 串行"
            text += f" · {len(lanes)} 个源使用 GPU 矩阵运算 · {mode}"
        return text

    def vectors(self, index, x, y, z, i, j, *, take=None, slit_pos=None):
        mask_jones = None
        if self.em:
            from .rcwa import _geometry, _check
            sx, sy = self.beams[index, :2]
            _check(self.cancel)
            matrix, details = self.response(index, self.cancel) if take is None else take(index)
            _check(self.cancel)
            if int(index) not in self.reports:
                # 命中缓存后重新绑定当前曝光的源权重。不同 SMO 候选可共享复谱。
                row = json.loads(details.tobytes())
                row.update(sx=float(sx), sy=float(sy), weight=float(self.beams[index, 2]),
                           source_count=len(self.beams))
                self.reports[int(index)] = row
            if self.on_source is not None and slit_pos is None:
                self.on_source(index, len(self.beams), self.reports[int(index)])
                _check(self.cancel)
            h = matrix.shape[0] // 2
            if np.any(np.maximum(np.abs(i), np.abs(j)) > h):
                raise ValueError("RCWA 截断不足，无法合成全部通光级次。")
            mask_jones = matrix[j+h, i+h]
            # 倏逝级参与近场耦合，没有向物镜传播的远场功率。
            u, v, step, _ = _geometry(self.c, sx, sy)
            mask_jones[np.hypot(u+step*i, v+step*j) >= 1.] = 0.
        cfg = self.c if slit_pos is None else dict(self.c, _slit_pos=slit_pos)
        return jones.vectors(cfg, x, y, z, index, mask_jones)
