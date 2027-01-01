# 从版图到工艺窗口

[返回源码导航](../README.md) · [工艺窗口测试](../../tests/imaging/test_process.py)

在仓库根目录运行这段代码，用默认版图算一个焦面、一个剂量。

```python
from litho.core import config
from litho.imaging import layout, process

c = dict(config.defaults(), focus_span=0, focus_steps=1, dose_mode="fixed")
mask = layout.raster(c)
r = process.run(c, mask)
print(r["images"].shape, r["passed"].shape)  # (1, 256, 256) (1, 1)
```

## 一张图怎样算出来

1. [layout.py](layout.py#L213) 把标准图案或自定义版图采样成 `n × n` 的二值振幅掩模。像素间距为 `size / n` nm，数组按 `[y, x]` 排列，行号增大朝 +Y。采样只看像素中心，细线可能消失。
2. [Optics(c, mask).image(focus)](optics.py#L80) 按[光源方向和权重](source.py#L70)、[各场波像差](zernike.py#L59)和[狭缝光强分布](slit_profile.py)合成空中像。计算域周期重复，孤立图形要留暗边。光学采样要求 `n > 4 × size × na / wavelength`，可用 [sampling.required_grid()](sampling.py#L11) 查满足带宽要求的最小可选网格。
3. [resist.py](resist.py#L58) 的 `develop()` 将光强与剂量（mJ/cm²）转成有效剂量 `latent`、开口响应 `resist` 和二值图 `binary`。`measure()` 对照目标量出关键尺寸（CD）和边缘位置误差（EPE）等指标。

## 怎样读扫焦结果

[process.run()](process.py#L428) 在工艺窗口计算中关闭随机抽样。每个焦面 `focus[i]` 只存一张光强图 `images[i]`。改变剂量 `dose[j]` 后，读对应的 `cd[i, j]` 和 `passed[i, j]`。

`found` 只表示有可测点，判断最佳点是否合格要看 `r["passed"][r["best"]]`。焦深 `dof` 取最佳剂量下包含最佳点的连续合格焦面跨度，`clipped` 表示合格段触及扫描边界。

查看[衍射级次](../ui/imaging/orders_ui.py)时，[exact_orders.py](exact_orders.py) 算理想无限周期一维线栅，[grid_orders.py](grid_orders.py) 按实际掩模频谱统计二维级次，[pupil_orders.py](pupil_orders.py) 把通光频点投到瞳面。

## 掩模求解器

- [em_response.py](em_response.py) 把每个方向的复振幅送入投影光瞳，同时记录真实后端、截断阶数和未确认收敛的情况。
- [rcwa.py](rcwa.py) 求解单层周期二值掩模并调用下方平面膜系。沿一轴完全不变时，仅求解被激发的模态块。
- [rcwa_linalg.py](rcwa_linalg.py) 分派 CPU、自动和强制 GPU 模式。[rcwa_cuda.py](rcwa_cuda.py) 只在需要时加载本机 CUDA 12，求解复双精度矩阵积和 LU 线性方程。
- [rcwa_adaptive.py](rcwa_adaptive.py) 用通光复谱增量、显著结构谐波和精确重复周期判断是否提前停止。
- [rcwa_tiles.py](rcwa_tiles.py) 对局部周期块做重叠合成。其近似误差和配置方法见[求解说明](../../docs/RCWA_21.md)。
