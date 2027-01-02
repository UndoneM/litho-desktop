"""部分相干 Abbe 周期成像。长度用晶圆侧 nm，数组 [y,x]，行增大朝 +Y。

采用网页的正指数掩模分析、负指数场合成，因而正的线性瞳相位使像向正轴移动。
计算域周期延拓，孤立图形请预留暗边并检查扩大视野、加密像素和光源后的收敛。
矢量模型可选逐源偏振、Jones 瞳及周期吸收层 RCWA。未模拟胶内驻波。
散射和带外响应是等效卷积，无法替代光谱、材料和设备标定。
"""
from contextlib import nullcontext
from math import fsum

import numpy as np
from scipy import fft
from scipy.ndimage import minimum_filter1d, map_coordinates
import litho.imaging.source as source
import litho.imaging.zernike as zernike
from litho.imaging import compute_backend, slit_fields

_TAU = 2 * np.pi


def _accumulate(total, term, correction):
    """可选 Kahan 补偿求和，term 为本次可复用临时数组。"""
    if correction is None:
        total += term
        return total
    term -= correction
    updated = total + term
    np.subtract(updated, total, out=correction)
    correction -= term
    return updated


def _vectors(x, y, z, pol):
    """方向余弦到三个电场分量。非偏振的两组场独立计强度。"""
    if pol == "scalar":
        return np.ones((1, x.size))
    q = 1 / (1 + z)
    xy = -x*y*q
    a = np.array([1 - x*x*q, xy, -x])
    b = np.array([xy, 1 - y*y*q, -y])
    if pol == "x":
        return a
    if pol == "y":
        return b
    if pol == "unpolarized":
        return np.concatenate((a, b)) / np.sqrt(2)
    raise ValueError(f"未知偏振方式 {pol!r}")


def _number(value, name, lo=-np.inf, hi=np.inf):
    v = float(value)
    if not np.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{name} 必须为有限数且位于 [{lo}, {hi}]")
    return v


def _pupil_parameters(c):
    edge = _number(c.get("apo_edge", .95), "apo_edge", 0, 1) if c.get("apo_on", True) else 1
    if c.get("pupil_map") is not None and c.get("pupil_on", True):
        p = np.array(c["pupil_map"], dtype=float)
        if p.size:
            if p.ndim != 2 or not np.isfinite(p).all() or p.min() < 0:
                raise ValueError("瞳振幅须为非负有限二维表")
            return edge, p
    return edge, None


def _pupil_factors(edge, pupil, x, y):
    """成像和瞳图共用的解析与实测振幅。通光范围由调用方裁剪。"""
    analytic = 1 - (1-edge)*np.minimum(1, x*x+y*y)
    if pupil is None:
        return analytic, None
    rows, cols = pupil.shape
    measured = map_coordinates(pupil, [(y+1)*(rows-1)/2, (x+1)*(cols-1)/2],
                               order=1, mode="nearest")
    return analytic, measured


def _shadow(mask, c, pitch):
    """单侧几何遮挡，沿入射方向取振幅模的滑动最小值，保留当地相位。
    高度按掩模侧输入，经倍率折算为晶圆侧阴影。忽略出射角、边壁和衍射耦合。
    """
    axis = {"x": 1, "y": 0}.get(c.get("mask_axis", "x"))
    if axis is None:
        raise ValueError("mask_axis 须为 x 或 y")
    angle = _number(c.get("angle", 6), "angle", -90, 90)
    mag = _number(c.get("mag", 4), "mag", 0)
    if not mag or abs(angle) == 90:
        raise ValueError("倍率须为正且入射角绝对值须小于90度")
    distance = _number(c.get("mask_height", 60), "mask_height", 0)
    width = min(mask.shape[0]-1, distance * abs(np.tan(np.deg2rad(angle))) / mag / pitch)
    if not width:
        return mask
    k = int(width)
    a = np.abs(mask)
    sign = 1 if angle >= 0 else -1
    b = minimum_filter1d(a, k+1, axis=axis, mode="wrap", origin=k//2)
    if sign < 0:
        b = np.roll(b, -k, axis)
    b -= (width-k) * np.maximum(0, b - np.roll(a, sign*(k+1), axis))
    return mask * np.divide(b, a, out=np.zeros_like(a), where=a > 0)


class Optics:
    """固定掩模和照明的成像器，配置改变后重建。focus 为绝对离焦，朝物镜为正。

    全亮场按所有方向的加权零级功率统一归一；各方向保留相对透过率。
    oob 为相对带内的均匀带外剂量比，按总清场剂量定标。flare 用周期高斯核。
    pupil_map 行列从 -1 到 +1，双线性插值，乘在切趾振幅上。
    可选 drift_x、drift_y、scan_tilt 为扫描半程位移和离焦量（nm）。
    """
    def __init__(self, c, mask, cancel=None, *, collect_power=False):
        self.cancel = cancel
        self._backend = {"compute_backend": c.get("compute_backend", "cpu")}
        self.electromagnetic = None
        self._check()
        n = self.n = int(c.get("n", 256))
        if n < 2 or n != c.get("n", 256):
            raise ValueError("n 须为至少 2 的整数")
        a = np.asarray(mask, dtype=np.complex128)
        if a.shape != (n, n) or not np.isfinite(a).all():
            raise ValueError("掩模须为 n×n 有限实数或复数")
        size = self.size = _number(c.get("size", 256), "size", 0)
        wavelength = _number(c.get("wavelength", 13.5), "wavelength", 0)
        self.na = _number(c.get("na", .33), "na", 0, 1)
        if min(size, wavelength, self.na) <= 0:
            raise ValueError("视野、波长和 NA 须为正")
        self.k = _TAU / wavelength
        self.F = size * self.na / wavelength
        # 强度频率为任意两个通光级次之差，上限 2F。严格排除 Nyquist 重合。
        if not 0 < self.F or 4*self.F >= n - 1e-10:
            raise ValueError("采样不足，请增大 n 至大于 4×size×na/wavelength")
        h = int(np.floor(2*self.F + 1e-10))
        self.m = fft.next_fast_len(2*h+1)
        self.freq = np.arange(-h, h+1)
        if c.get("edge_roughness_on"):
            from .mask_physics import roughen
            a = roughen(c, a)
        # RCWA 已解吸收层几何，再做阴影卷积会重复计算。
        if not c.get("em_on") and c.get("mask3d_on", True):
            self._check()
            a = _shadow(a, c, size/n)
        self._thin_defect = None
        if c.get("defect_on") and not c.get("em_on") and c.get("defect_height_nm", .5):
            from copy import deepcopy
            self._thin_defect = (deepcopy({k:v for k,v in c.items()
                if k.startswith(("defect_", "ml_")) or k in
                ("mag","na","wavelength","angle","size","mask_height","mask_axis")}), a.copy())
        # 样点振幅的傅里叶级数。输入、输出共用同一个首像素中心，原点相位抵消。
        self._check()
        spectrum = compute_backend.fft2(a, self._backend, inverse=True)
        self._check()
        self.spec = spectrum[np.ix_(self.freq, self.freq)]
        if collect_power:
            # Only the order inspector needs samples beyond the pupil cutoff.
            power = np.abs(spectrum)
            np.square(power, out=power)
            self.full_power = fft.fftshift(power)
            del power
            self._check()
        del spectrum
        self.pol = c.get("polarization", "scalar")
        self.edge, self.pupil = _pupil_parameters(c)
        self.beams = np.array(source.samples(c), dtype=float, copy=True)
        # 显式传入场点的扫描引擎只算该点。普通曝光按正权狭缝位置分别追迹。
        self._field_resolved = slit_fields.field_resolved(c)
        self._field_vectors = {}
        self._pupil_collector = None
        if self._field_resolved:
            c = dict(c, _field_x_mm=c.get("_field_x_mm", slit_fields.column_x_mm(c)))
        x, y, w = self.beams.T
        self.clear_by_source = self._amp(x, y)**2
        if (c.get("em_on") or c.get("jones_on") or c.get("tmm_on") or
                ("jones_on" not in c and ("jones_map" in c or "source_jones" in c))):
            from .em_response import Electromagnetic
            self.electromagnetic = Electromagnetic(c, a, self.beams, cancel)
            self.clear_by_source *= self.electromagnetic.clear_power()
        self.clear = fsum(w * self.clear_by_source)
        if not np.isfinite(self.clear) or self.clear <= 0:
            raise ValueError("全亮场无有效透射，无法归一化")
        if c.get("em_on") and self.clear <= np.finfo(float).eps**2 * 1024:
            raise ValueError("RCWA 全亮场功率已接近浮点噪声，无法可靠归一化。请检查反射率、入射角和偏振。")
        groups = {}
        drift = np.array([_number(c.get(key, 0), key) for key in
                          ("drift_x", "drift_y", "scan_tilt")])
        for pos, weight, coeff in zernike.fields(c):
            if weight:
                # 单场曝光关闭扫描后仍用原位置追迹并计算三轴漂移。
                pos = c.get("_slit_field_pos", pos)
                if slit_fields.trace_enabled(c):
                    coeff = np.asarray(coeff) + slit_fields.trace_coeff(c, pos)
                # 除活塞外其余系数相同且漂移相同的视场可合并。
                key = ((0., *coeff[1:]), *tuple(pos*drift))
                if self._field_resolved:
                    key += (float(pos),)
                groups.setdefault(key, []).append(weight)
        self.fields = {key: fsum(weights) for key, weights in groups.items()}
        if not self.fields:
            raise ValueError("扫描权重为空")
        self._field_scale = {}
        if self._field_resolved:
            # 强度按实际扫描权重积分。每个缝位置以同一镜姿、该处清场为 1，
            # 与晶圆逐点曝光和成像 ETC 的定标约定一致。
            apo = self._amp(x, y)**2
            for key in self.fields:
                self._check()
                pos = key[4]
                clear = (self.clear if not pos else
                         fsum(w * apo * self.electromagnetic.clear_power(pos)))
                if not np.isfinite(clear) or clear <= np.finfo(float).eps**2*1024:
                    raise ValueError(f"狭缝位置 {pos:g} 的清场功率过小，无法归一化。")
                self._field_scale[pos] = self.clear/clear
        f = self.freq / size
        r = 2*np.pi**2 * (f[:, None]**2 + f**2)
        jitter = _number(c.get("jitter", 0), "jitter", 0) if c.get("jitter_on", True) else 0
        self.transfer = np.exp(-r*jitter**2)
        if c.get("flare_on", True):
            frac = _number(c.get("flare", .03), "flare", 0, 1)
            sigma = _number(c.get("flare_sigma", 60), "flare_sigma", 0)
            self.transfer *= 1 + frac*np.expm1(-r*sigma**2)
        if c.get("oob_on", True):
            self.transfer /= 1 + _number(c.get("oob", .01), "oob", 0)
            self.transfer[h, h] = 1
        self._cache = {}
        self._phases = {}
        self._remaining = 128 << 20
        self._last = None

    def _check(self):
        if self.cancel is not None and self.cancel():
            raise InterruptedError("成像已取消")

    def _amp(self, x, y):
        a, measured = _pupil_factors(self.edge, self.pupil, x, y)
        if measured is not None:
            a *= measured
        return a

    def _prefetch(self, indices):
        em = self.electromagnetic
        if em is None or em.workers == 1 or len(self._cache) == len(self.beams):
            return nullcontext(None)
        from .source_pool import prefetch
        missing = (k for k in indices if k not in self._cache)
        return prefetch(missing, em.workers, em.response, self.cancel)

    def _path(self, index, *, take=None):
        if index in self._cache:
            return self._cache[index]
        em = self.electromagnetic
        if (take is None and em is not None and em.workers > 1 and index >= 0
                and self._pupil_collector is None):
            # 晶圆扫描和自由照明 SMO 直接逐个调用 _path / _power。
            # 一批仅准备能放进原光路缓存的项，不持有跨调用的线程池或额外谱表。
            cost = 1500 + 168*(int(2*self.F)+2)**2
            count = min(em.workers, self._remaining//cost, len(self.beams)-index)
            if count > 1:
                indices = range(index, index+count)
                with self._prefetch(indices) as batch:
                    path = self._build_path(index, batch)
                    for k in indices[1:]:
                        if k not in self._cache:
                            self._check()
                            self._build_path(k, batch)
                    return path
        return self._build_path(index, take)

    def _build_path(self, index, take):
        sx, sy, _ = self.beams[index]
        u = self.freq / self.F
        ix, iy = sx + u, sy + u
        row, col = np.nonzero(iy[:, None]**2 + ix**2 <= 1 + 3e-12)
        x, y = ix[col], iy[row]
        i, j = self.freq[col], self.freq[row]
        rho = np.minimum(1, np.hypot(x, y))
        theta = np.arctan2(y, x)
        t = (self.na*rho)**2
        z = np.sqrt(1-t)
        # 晶圆向物镜移动 f 时 ΔZ=-f。去掉轴上公共相位后为 k f (1-z)，
        # 用 t/(1+z) 避免近轴相减损失精度。波前 OPD 仍以 +kW 叠加。
        slope = self.k*t/(1+z)
        collector = self._pupil_collector
        if collector is not None and self.electromagnetic is not None and self.electromagnetic.em:
            # 预取队列只取一次，同一份掩模谱用于入瞳、中心场和各狭缝场。
            take = collector.response(index, take)
        if self.electromagnetic is None:
            vec = _vectors(self.na*x, self.na*y, z, self.pol)
        else:
            vec = self.electromagnetic.vectors(index, self.na*x, self.na*y, z, i, j, take=take)
        # RCWA 已包含复衍射振幅，不重复乘薄掩模频谱。
        amplitude = 1. if self.electromagnetic and self.electromagnetic.em else self.spec[row, col]
        if self._thin_defect is not None:
            from .mask_physics import thin_defect
            cfg, mask = self._thin_defect
            modified = thin_defect(cfg, mask, sx, sy, self.cancel)
            amplitude = compute_backend.fft2(modified, self._backend, inverse=True)[j, i]
        amp = amplitude * self._amp(x, y) / np.sqrt(self.clear)
        path = (j % self.m, i % self.m, i, j, rho, theta, slope, vec, amp)
        if collector is not None:
            collector.entrance(index, x, y, i, j, amplitude)
        cost = sum(a.nbytes for a in path) + 1500
        if cost <= self._remaining:
            self._cache[index] = path
            self._remaining -= cost
        return path

    def _field_paths(self, index, path):
        """按成像顺序给出每个场的矢量和清场定标权重，瞳面补算无需合成像面。"""
        _, _, i, j, rho, _, _, reference_vec, amp = path
        collector = self._pupil_collector
        for field_id, (params, weight) in enumerate(self.fields.items()):
            self._check()
            key = index, field_id
            if self._field_resolved and len(params) == 5 and params[4] != 0.:
                weight *= self._field_scale[params[4]]
                if key not in self._field_vectors:
                    sx, sy = self.beams[index, :2]
                    vec = self.electromagnetic.vectors(index, self.na*(sx+i/self.F),
                            self.na*(sy+j/self.F), np.sqrt(1-(self.na*rho)**2), i, j,
                            slit_pos=params[4], take=collector.take if collector else None)
                    if vec.nbytes+160 <= self._remaining:
                        self._field_vectors[key] = vec
                        self._remaining -= vec.nbytes+160
                else:
                    vec = self._field_vectors[key]
            else:
                vec = reference_vec
            if collector is not None:
                collector.exit(index, field_id, vec, amp, weight)
            yield key, params, weight, vec

    def _power(self, index, focus, *, take=None):
        self._check()
        path = self._path(index, take=take)
        row, col, i, j, rho, theta, slope, vec, amp = path
        self._check()
        power = np.zeros((self.m, self.m))
        # 限制大网格下同时分配的偏振通道数
        block = max(1, (1 << 20)//power.size)
        # 小网格通常一次处理全部通道，沿用每个扫描场的检查频率。
        poll = self.cancel is not None and (self.n >= 1024 or block < len(vec))
        grid = np.zeros((min(block, len(vec)), self.m, self.m), complex)
        correction = np.zeros_like(power) if len(self.fields) > 16 else None
        defocus = np.exp(1j*slope*focus)
        for key, params, weight, vec in self._field_paths(index, path):
            coeff, dx, dy, dz = params[:4]
            base = self._phases.get(key)
            if base is None:
                base = amp
                if dx or dy or dz or any(coeff):
                    phase = slope*dz + (_TAU/self.size)*(i*dx+j*dy)
                    if any(coeff):
                        phase += self.k*zernike.wave(rho, theta, list(coeff))
                    base = amp*np.exp(1j*phase)
                    cost = base.nbytes + 320
                    if cost <= self._remaining:
                        self._phases[key] = base
                        self._remaining -= cost
            field = base * defocus
            for start in range(0, len(vec), block):
                if poll:
                    self._check()
                part = vec[start:start+block]
                g = grid[:len(part)]
                g[:, row, col] = part*field
                if poll:
                    self._check()
                e = compute_backend.fft2(g, self._backend)
                if poll:
                    self._check()
                term = weight*np.sum(e.real**2 + e.imag**2, axis=0)
                power = _accumulate(power, term, correction)
        return power

    def _expand(self, power):
        # 先在无混叠的小网格积分，再补零合成全分辨率图，保持直流值。
        self._check()
        small = np.ix_(self.freq % self.m, self.freq % self.m)
        full = np.zeros((self.n, self.n), complex)
        spectrum = compute_backend.fft2(power, self._backend, inverse=True)
        self._check()
        band = spectrum[small]
        del spectrum
        full[np.ix_(self.freq, self.freq)] = band*self.transfer
        del band
        self._check()
        out = compute_backend.fft2(full, self._backend).real
        self._check()
        if not np.isfinite(out).all():
            raise FloatingPointError("成像结果非有限，请检查参数和全亮场透射率")
        return np.maximum(out, 0.)

    def components(self, focus=0.0):
        """源顺序同 source.samples。返回值占用 8×N×n² 字节。"""
        focus = _number(focus, "focus")
        self._check()
        out = np.empty((len(self.beams), self.n, self.n))
        indices = range(len(self.beams))
        with self._prefetch(indices) as take:
            for index in indices:
                out[index] = self._expand(self._power(index, focus, take=take))
        return out

    def image(self, focus=0.0):
        """不分配逐源全图，返回可独立修改的强度图。"""
        focus = _number(focus, "focus")
        self._check()
        last = self._last
        if last is not None and last[0] == focus:
            return last[1].copy()
        total = np.zeros((self.m, self.m))
        correction = np.zeros_like(total) if len(self.beams) > 16 else None
        with self._prefetch(range(len(self.beams))) as take:
            for index, weight in enumerate(self.beams[:, 2]):
                total = _accumulate(total, weight*self._power(index, focus, take=take), correction)
        result = self._expand(total)
        self._last = focus, result.copy()
        return result

    def images(self, focuses):
        """批量绝对焦面，输出形状 (焦面数,n,n)。"""
        values = list(focuses)
        out = np.empty((len(values), self.n, self.n))
        for k, f in enumerate(values):
            out[k] = self.image(f)
        return out

