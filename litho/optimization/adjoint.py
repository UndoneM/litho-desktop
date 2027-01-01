"""周期薄掩模 ILT 的实振幅伴随。长度为晶圆侧 nm，数组按 [y, x] 排列。

部分相干梯度优化参考 Ma & Arce, JOSA A 25, 2960 (2008),
doi:10.1364/JOSAA.25.002960。离焦和像差的影响参见 Liu et al.,
Opt. Lett. 38, 2168 (2013), doi:10.1364/OL.38.002168。这里直接逐源
积分，使用本程序的离散 Optics 和 Hill 胶模型，不采用平均相干近似或级数展开。

仅对连续实振幅求导。光源、扫描权重、瞳和清场定标均固定。关闭 RCWA、
几何阴影和随机曝光，二值化、制造约束和高精度复核由外层执行。
"""
import numpy as np

from litho.imaging import optics, resist, zernike
from litho.imaging.compute_backend import fft2


def _amplitude(a, name):
    a = np.asarray(a)
    if a.dtype.kind not in "buif" or a.ndim != 2 or len(a) < 2 or a.shape[1] != len(a):
        raise ValueError(f"{name}须为 n×n 实数方阵，n 至少为 2")
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError(f"{name}须为 [0, 1] 内的有限振幅")
    return a


def _exposure(c, engine, image, doses, goal, roi):
    """各剂量共享成像与扩散算子的伴随，先在有效剂量域累加残差。"""
    from .optimize import _smooth

    loss = 0.
    grad = np.zeros_like(image)
    gamma = float(c.get("contrast", 8))
    for dose in doses:
        engine._check()
        dev = resist.develop(c, image, dose)
        response = dev["resist"][roi]
        latent = dev["latent"][roi]
        diff = response - goal[roi]
        loss += float(np.mean(diff**2))
        # dR/dL = gamma R(1-R)/L。精确暗点取零，避免 0/0。
        slope = np.divide(response*(1-response), latent, out=np.zeros_like(response),
                          where=latent > 0)
        diff *= slope
        diff *= 2*gamma*dose/diff.size
        grad[roi] += diff
        del dev, response, latent, diff, slope

    engine._check()
    sigma = float(c.get("blur", 2))/(engine.size/engine.n)
    # 周期高斯自伴随。大半径分支不能用 resist._diffuse 裁去负梯度。
    if sigma >= 8*engine.n:
        grad.fill(grad.mean())
    elif sigma >= .125:
        grad = _smooth(grad, sigma, c.get("compute_backend", "cpu"))
    grad[image <= 0] = 0.  # Optics._expand 的非负截断
    return loss, grad


def _backprop(engine, focus, grad, spectral_grad):
    """逆向经过强度传递、小网格场合成和复数瞳，累加到通带内。"""
    engine._check()
    backend = engine._backend
    m, freq = engine.m, engine.freq
    # _expand 的伴随是全图分析、取通带、乘实传递函数、小图合成。
    # 省去 n²/m²，与场合成伴随的 m² 及掩模分析伴随的 1/n² 恰好抵消。
    small = np.zeros((m, m), complex)
    band = fft2(grad, backend, inverse=True)[np.ix_(freq, freq)]
    small[np.ix_(freq % m, freq % m)] = band * engine.transfer
    power_grad = fft2(small, backend).real
    del small, band

    h = len(freq)//2
    block = max(1, (1 << 20)//(m*m))
    for index, (sx, sy, source_weight) in enumerate(engine.beams):
        engine._check()
        row, col, i, j, rho, theta, slope, vec, amp = engine._path(index)
        # amp 已含掩模频谱。独立计算瞳振幅，保留频谱恰为零处的导数。
        pupil = engine._amp(sx+i/engine.F, sy+j/engine.F) / np.sqrt(engine.clear)
        defocus = np.exp(1j*slope*focus)
        grid = np.zeros((min(block, len(vec)), m, m), complex)
        for (coeff, dx, dy, dz), weight in engine.fields.items():
            engine._check()
            phase = defocus
            if dx or dy or dz or any(coeff):
                shift = slope*dz + (2*np.pi/engine.size)*(i*dx+j*dy)
                if any(coeff):
                    shift += engine.k*zernike.wave(rho, theta, coeff)
                phase = np.exp(1j*shift)*defocus
            # 重算当前场，避免为每一源、扫描位置和偏振保存整幅复场。
            for start in range(0, len(vec), block):
                engine._check()
                part = vec[start:start+block]
                g = grid[:len(part)]
                g[:, row, col] = part*(amp*phase)
                field = fft2(g, backend)
                field *= power_grad
                engine._check()
                back = fft2(field, backend, inverse=True)[:, row, col]
                # d|E|² = 2 Re(conj(E) dE)，Jones 向量也须取共轭。
                term = np.sum(part.conj()*back, axis=0) * (pupil*phase).conj()
                spectral_grad[j+h, i+h] += (2*source_weight*weight)*term


def loss_gradient(c, mask, target, cancel=None):
    """返回 (平均软响应平方误差, 对 mask 的实梯度)，梯度未经投影或归一化。

    mask 和固定原设计 target 均为 [0,1] 方阵，目标以 target >= 0.5 二值化。
    source='custom' 时 source_points 各行为 (sx, sy, 强度)。按 optimize 的
    HV 目标区、focus ± opt_df 和 dose × (1 ± opt_de) 等权计入标称与边缘工况。
    resist_on=False 时保留 Hill 软阈值但禁用扩散。精确暗点采用零梯度约定，
    极低对比度下暗点可能不可微。cancel() 为真时抛出 InterruptedError。
    """
    from .optimize import _region

    if cancel is not None and cancel():
        raise InterruptedError("薄掩模优化已取消")
    mask = _amplitude(mask, "掩模")
    goal = _amplitude(target, "目标") >= .5
    if mask.shape != goal.shape:
        raise ValueError("掩模与目标尺寸必须相同")
    cfg = dict(c, em_on=False, mask3d_on=False, stochastic_on=False, resist_on=True,
               dynamic_coating=False, edge_roughness_on=False, defect_on=False)
    cfg.setdefault("n", len(mask))
    if not c.get("resist_on", True):
        cfg["blur"] = 0.
    if "source" not in c and c.get("source_points") is not None and np.size(c["source_points"]):
        cfg["source"] = "custom"

    focus = optics._number(c.get("focus", 0), "focus")
    dose = optics._number(c.get("dose", 40), "dose", 0)
    df = optics._number(c.get("opt_df", 0), "opt_df", 0)
    de = optics._number(c.get("opt_de", 0), "opt_de", 0)
    if de >= 1:
        raise ValueError("opt_de 须小于 1")
    focuses = (focus, focus-df, focus+df) if df else (focus,)
    doses = (dose, dose*(1-de), dose*(1+de)) if de else (dose,)
    roi = _region(cfg, len(mask))
    engine = optics.Optics(cfg, mask, cancel=cancel)
    spectral_grad = np.zeros_like(engine.spec)
    loss = 0.
    for z in focuses:
        image = engine.image(z)
        engine._last = None  # 各焦面只访问一次，释放 Optics 缓存的全图副本。
        value, grad = _exposure(cfg, engine, image, doses, goal, roi)
        del image
        loss += value
        _backprop(engine, z, grad, spectral_grad)
        del grad

    engine._check()
    spectrum = np.zeros(mask.shape, complex)
    spectrum[np.ix_(engine.freq, engine.freq)] = spectral_grad
    count = len(focuses)*len(doses)
    gradient = fft2(spectrum, engine._backend).real / count
    engine._check()
    if not np.isfinite(loss) or not np.isfinite(gradient).all():
        raise FloatingPointError("薄掩模损失或梯度非有限")
    return loss/count, gradient
