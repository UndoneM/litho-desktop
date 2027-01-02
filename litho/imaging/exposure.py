"""纯数值任务入口，独立计算进程无需构造 Qt 窗口或传输图形对象。"""
import time

import numpy as np

from litho.core import config, precision
from litho.imaging import compute_backend, focus_drift, layout, optics, process, slit_budget
from litho.optimization import optimize


def execute(payload, kind, *, progress, cancel):
    if kind == 'section':
        return axial_stack(payload, progress, cancel)
    return calculate(payload, kind, progress, cancel)


def calculate(c,kind,notify,stop):
    started=time.perf_counter()
    backend = compute_backend.backend_status(c)
    if not backend['available']:
        raise RuntimeError("无法使用指定的 GPU。"+backend['reason'])
    notify(0., 'FFT · ' + (backend['device'] or backend['active'].upper()) +
           (' · ' + backend['reason'] if backend['reason'] else ''))
    if c.get("em_on"):
        h=c["rcwa_order"]
        method=precision.RCWA_METHODS[c.get("rcwa_method","full")]
        notify(0., f"RCWA · {method} · 单次最多 {(2*h+1)**2} 个二维谐波 · 两个正交入射态 · 复反射振幅")
    # Check the final sweep budget before rasterization or the first optimization round.
    if kind != "single":
        process._axes(c)
    actual=layout.raster(c)
    cfg=config.snapshot(c)
    goal,bars=layout.reference(c,actual)
    if c.get('mask_reference'):
        if kind=='opt':
            raise ValueError('当前是固定目标复测。请用曝光成像复算，或先选择「改用当前图为目标」再优化。')
        cfg['pattern']=c['mask_reference']['pattern']
        notify(0.,'按原设计计量 · 使用回编后的实际掩模')
    if not np.any(actual):raise ValueError('实际掩模没有反射区域。')
    if not np.any(goal):raise ValueError('空版图。请先在 CAD 中绘制，或选择标准图案。')
    opt=None
    if kind=='opt':
        if not any(c[k] for k in ('smo_on','opc_on','sraf_on')):raise ValueError('请在联合优化中至少选中一个算法。')
        opt=optimize.run(c,goal,lambda f,t:notify(.68*f,t),stop)
        actual=opt['mask'];bars=opt['sraf']
        cfg.update(source='custom',source_points=opt['source_points'])
        if stop():raise InterruptedError()
        opt['baseline']=optics.Optics(dict(c,source='custom',source_points=opt['initial_source_points']),goal,cancel=stop).image(c['focus'])
        opt['after_image']=optics.Optics(cfg,actual,cancel=stop).image(c['focus'])
    if kind=='single':
        cfg.update(focus_span=0.,focus_steps=1,dose_mode='fixed')
    offset=.68 if opt is not None else 0
    result=process.run(cfg,actual,lambda f,t:notify(offset+(1-offset)*f,t),stop,
                       target_mask=goal,assist_mask=bars,collect_pupil=True)
    if stop():raise InterruptedError()
    power=result.get('pupil_energy')
    if power is not None:
        notify(1.,f"瞳面功率 · 照明 {power['source_power']:.6g} · 入瞳 {power['entrance_power']:.6g} · "
               f"出瞳 {power['exit_power']:.6g} · 空中像均值闭合差 {power['closure_error']:.3g}")
    budget=result['slit_budget']=slit_budget.geometry(cfg,stop)
    notify(1.,f"光学虚化 · 近轴解析 · 配置焦面 {cfg['focus']:+g} nm · "+slit_budget.brief(budget))
    if len(result['focus']) > 1:
        centers=focus_drift.measure(result['images'],cfg['size'],stop)
        result['centroid_nm']=centers
        probe=focus_drift.h_probe(cfg)
        if probe is not None:
            lines=[]
            for image in result['images']:
                if stop():raise InterruptedError()
                lines.append(focus_drift.h_center(cfg,image,probe))
            result['h_center_nm']=np.asarray(lines)
        notify(1.,focus_drift.describe(result['focus'],centers)+'（全视窗，非单线位置）')
    if c.get('em_on'):
        cache=compute_backend.response_cache_info()
        notify(1., f"电磁响应缓存（进程累计） · 命中 {cache['hits']} · 新算 {cache['misses']}")
    actual_backend=compute_backend.backend_status(c)
    if actual_backend['active']!=backend['active']:
        notify(1., '自动切换至 CPU · '+actual_backend['reason'])
    return dict(original=c,c=cfg,backend=actual_backend,result=result,sraf=bars,mask=actual,goal=goal,opt=opt,kind=kind,seconds=time.perf_counter()-started)

def axial_stack(record, notify, stop):
    """补算多个离焦面的光强，保留原单焦面曝光的掩模、光源、计量与剂量。"""
    cfg, initial = record['c'], record['original']
    span, nf = initial['focus_span'], initial['focus_steps']
    if span <= 0 or nf < 2:
        span, nf = 80., 9
    cfg = dict(cfg, focus_span=span, focus_steps=nf+(nf%2==0), dose_mode='fixed')
    n, focus, *_ = process._axes(cfg)
    images = np.empty((len(focus), n, n))
    engine = optics.Optics(cfg, record['mask'], cancel=stop)
    for i, z in enumerate(focus):
        if stop():
            raise InterruptedError()
        if i == len(focus)//2:
            images[i] = record['result']['images'][0]
        else:
            images[i] = engine.image(float(z))
        if not np.isfinite(images[i]).all():
            raise ValueError('截面光强存在非有限值，请检查输入。')
        notify((i+1)/len(focus), f"空中像截面   {i+1}/{len(focus)}   离焦 {z:+g} nm")
    return focus, images
