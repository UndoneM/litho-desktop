"""实际曝光的逐源、逐级次功率。坐标为方向余弦 / NA，数组行向 +Y、列向 +X。

每格为相对单位照明的功率，不是密度。入瞳在掩模后、投影瞳前，出瞳含
Jones 和标量振幅透过率。两者都只计单位瞳内的传播级，不做清场归一。
mean_image 按成像器逐场定标，以 Parseval 等式求空中像的空间均值。
"""
from math import fsum
from weakref import proxy

import numpy as np

from . import layout, source
from .optics import Optics


_RADIUS = 256
_BLOCK = 65536


def _deposit(x, y, planes, check=None):
    """功率双线性分摊到相邻中心。圆外中心不接收功率，边缘剩余权重重新归一。"""
    for start in range(0, len(x), _BLOCK):
        sl = slice(start, start+_BLOCK)
        if check is not None:
            check()
        u, v = x[sl]*_RADIUS, y[sl]*_RADIUS
        i, j = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        dx, dy = u-i, v-j
        total = np.zeros_like(u)
        neighbors = []
        for col, wx in ((i, 1-dx), (i+1, dx)):
            for row, wy in ((j, 1-dy), (j+1, dy)):
                w = wx*wy
                valid = (w > 0) & (col*col+row*row <= _RADIUS**2)
                total[valid] += w[valid]
                neighbors.append((valid, row[valid]+_RADIUS, col[valid]+_RADIUS, w[valid]))
        for valid, rows, cols, weights in neighbors:
            weights /= total[valid]
            for grid, power in planes:
                # 同一源的多级次也可能落入同一格。
                np.add.at(grid, (rows, cols), weights*power[sl][valid])


def _illumination(beams, origin):
    axis = np.linspace(-1., 1., 2*_RADIUS+1)
    grid = np.zeros((len(axis), len(axis)))
    x, y, w = beams.T
    _deposit(x, y, [(grid, w)])
    return dict(axis=axis, source=grid, source_power=float(grid.sum()),
                source_count=len(beams), preview=origin == "preview", origin=origin,
                notes=[f"照明按 {len(beams)} 个正权源点归一。功率按实际落点双线性分配到邻格，"
                       "边缘仅分配到单位瞳内。"])


def source_preview(c):
    """只读取当前照明，不构造掩模、成像器或电磁响应。"""
    return _illumination(source.samples(c), "preview")


def _incident_power(em, index, matrix, i, j):
    """镜前功率不能从镜后反推。按实际谱中心索引，同一态先相干叠加。"""
    from . import jones, rcwa

    h = matrix.shape[0]//2
    u, v, step, _ = rcwa._geometry(em.c, *em.beams[index, :2])
    states = jones._incident(em.c, index)
    power = np.empty(len(i))
    for start in range(0, len(i), _BLOCK):
        sl = slice(start, start+_BLOCK)
        rcwa._check(em.cancel)
        a, b = i[sl], j[sl]
        field = matrix[b+h, a+h] @ states
        field[np.hypot(u+step*a, v+step*b) >= 1.] = 0.
        power[sl] = np.sum(abs(field)**2, axis=(1, 2))
    return power


class _Collector:
    """按源顺序消费首焦面光路。只暂存当前源的复谱，分批投射功率。"""

    def __init__(self, engine, origin):
        self.engine = proxy(engine)
        self.report = _illumination(engine.beams, origin)
        self.report.update(entrance=np.zeros_like(self.report["source"]),
                           exit=np.zeros_like(self.report["source"]))
        self.weights = tuple(engine.fields.values()) if engine._field_resolved else (1.,)
        self.means = np.zeros(len(engine.beams))
        self.completed = 0
        self.pending = []
        self.pending_size = 0
        self._response = None
        engine._pupil_collector = self

    def response(self, index, take):
        op = self.engine
        self._response = (op.electromagnetic.response(index, op.cancel)
                          if take is None else take(index))
        return self.take

    def take(self, index):
        if index != self.completed:
            raise RuntimeError("瞳面采集与逐源求解顺序不一致")
        return self._response

    def entrance(self, index, x, y, i, j, amplitude):
        op = self.engine
        self.x, self.y = x, y
        if self._response is None:
            before = abs(amplitude)**2
        else:
            before = _incident_power(op.electromagnetic, index, self.take(index)[0], i, j)
        before *= op.beams[index, 2]
        self.before = before
        self.after = None
        self.field_means = []

    def exit(self, index, field_id, vec, amp, scaled_weight):
        # 静态瞳的场间差异只有相位，功率只需统计一次。
        if field_id >= len(self.weights):
            return
        op = self.engine
        power = np.empty(len(amp))
        for start in range(0, len(amp), _BLOCK):
            sl = slice(start, start+_BLOCK)
            if start:
                op._check()
            power[sl] = np.sum(abs(vec[:, sl]*amp[sl])**2, axis=0)
        power *= op.beams[index, 2]
        # amp 已除 sqrt(clear)。图上恢复物理功率，像均值沿用成像器的场定标。
        weight = self.weights[field_id]
        self.field_means.append(float(power.sum()) * (scaled_weight if op._field_resolved else 1.))
        power *= op.clear * weight
        if self.after is None:
            self.after = power
        else:
            self.after += power
        if field_id+1 != len(self.weights):
            return
        self.means[index] = fsum(self.field_means)
        self.completed += 1
        last = self.completed == len(self.means)
        # 小视野每源只有几个级次。合并投射，避免为每个方向单独构造四邻域。
        self.pending.append((self.x, self.y, self.before, self.after))
        self.pending_size += len(self.x)
        self._response = self.x = self.y = self.before = self.after = None
        if last or self.pending_size >= 8192 or len(self.pending) >= 256:
            x, y, before, after = (self.pending[0] if len(self.pending) == 1 else
                                   map(np.concatenate, zip(*self.pending)))
            self.pending.clear()
            self.pending_size = 0
            _deposit(x, y, [(self.report["entrance"], before), (self.report["exit"], after)],
                     check=op._check)
        if last:
            op._pupil_collector = None
            self._summarize()

    def propagate(self, index, take):
        """补算只走投影光路。静态瞳的不同波前无需重复统计。"""
        op = self.engine
        op._check()
        path = op._path(index, take=take)
        for _ in op._field_paths(index, path):
            if not op._field_resolved:
                break

    def _summarize(self):
        out = self.report
        op = self.engine
        op._check()
        entrance, exit_power = float(out["entrance"].sum()), float(out["exit"].sum())
        mean = fsum(self.means)
        if not np.isfinite([entrance, exit_power, mean]).all():
            raise FloatingPointError("瞳面功率非有限，请检查掩模、偏振和瞳透过率")
        out.update(entrance_power=entrance, exit_power=exit_power, mean_image=mean)
        notes = out["notes"]
        notes.append("入瞳为掩模衍射后通过单位瞳的功率，出瞳含投影瞳透过率。两图均未除以清场功率。")
        if op._field_resolved:
            notes.append(f"动态六镜按 {len(self.weights)} 个正权狭缝位置积分，像均值逐场清场归一。")
        else:
            notes.append(f"清场功率 {op.clear:.8g}，像均值为出瞳功率除以清场功率。")
        if op.electromagnetic is not None and op.electromagnetic.em:
            from .em_response import format_reports
            notes.append(format_reports(op.electromagnetic.reports))

    def finish(self):
        """首焦面完成后即可提取报告，无需保留成像器。"""
        if "mean_image" not in self.report:
            raise RuntimeError("瞳面采集未完成，请先完成首个焦面的曝光")
        return self.report


def collect(engine):
    """在新建的 Optics 首次 image 前挂接。替代成像器无逐源光路时返回 None。"""
    if not isinstance(engine, Optics):
        return None
    if engine._pupil_collector is not None or engine._cache or engine._last is not None:
        raise ValueError("请在首次成像前初始化一次瞳面采集")
    return _Collector(engine, "exposure")


def calculate(c, mask=None, *, progress=None, cancel=None):
    """按配置或传入的实际掩模补算。优化后传最终照明配置和最终掩模。"""
    def check():
        if cancel is not None and cancel():
            raise InterruptedError("瞳面计算已取消")

    def notify(fraction, message):
        if progress is not None:
            progress(fraction, message)
        check()

    check()
    notify(0., "准备瞳面光路")
    engine = Optics(c, layout.raster(c) if mask is None else mask, cancel=cancel)
    collector = _Collector(engine, "calculate")
    count = len(engine.beams)
    # 不跨焦面复用，无需留存逐源光路和逐场矢量。
    engine._remaining = 0
    with engine._prefetch(range(count)) as take:
        for index in range(count):
            collector.propagate(index, take)
            if (index+1) % max(1, count//100) == 0:
                notify(.99*(index+1)/count, f"瞳面功率 · 照明点 {index+1}/{count}")
    report = collector.finish()
    notify(1., "瞳面功率计算完成")
    return report
