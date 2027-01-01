# V2.1 光刻模型的原始资料与复核基准

本页区分三类证据。**原始资料**说明物理方法、公开设计或特定样品的测量结果。**本地实现**以链接的代码为准。**复核值**来自下列指定输入，限于核对约定、离散误差和回归。未用量产机台、实测掩模或晶圆数据标定端到端误差。

| 要核查的问题 | 优先比较的量 | 结论边界 |
| --- | --- | --- |
| 二维矢量 RCWA 是否稳定 | 同一传播级的复场、各偏振总反射功率随截断阶数的变化 | 入瞳级次齐全仍需检查耦合收敛 |
| Mo/Si 反射与偏振是否一致 | 同参考面的复振幅、强度和相对相位 | 反射率吻合不能单独验证相位 |
| 六镜扰动是否合理 | 顶点坐标、光线可逆性、波前增量及差分步长敏感性 | 只检验公开几何和估计子瞳下的小扰动 |
| 成像质量是否改善 | 同条件复算的 CD、EPE、错印面积及连续合格焦段 | 搜索目标下降不能证明全场工艺窗口或良率提高 |

## 1. 二维周期掩模与矢量衍射

- Peng 与 Morris（1995），[Efficient implementation of rigorous coupled-wave analysis for surface-relief gratings](https://doi.org/10.1364/JOSAA.12.001087)。支持用耦合波与边界匹配处理表面浮雕光栅，关注数值稳定性。
- Li（1997），[New formulation of the Fourier modal method for crossed surface-relief gratings](https://doi.org/10.1364/JOSAA.14.002758)，式 (33)–(35)、第 7 节例 1 与例 3。支持二维交叉光栅的矢量模态求解，说明介电常数跳变处的 Fourier 因子分解和截断方式会改变收敛速度。表 1 可作无损介质基准，表 4、5 的金属斜晶格不可直接套用到方形周期。

**本地实现**　[`rcwa.solve`](../litho/imaging/rcwa.py) 处理方形周期、单层等高二值吸收体，下方按级次接平面膜系。像素内常值积分给出介电常数卷积矩阵，截断后求逆并求解切向场模态。这里采用普通 Fourier 展开，未逐项实现 Li 的改进因子分解。每轴保留 `-h…h`，`h=rcwa_order`，范围 1–20。矩阵索引为 `[my+h, mx+h, 出偏振, 入偏振]`。传播级按法向功率归一，给定单位入射态时应把各输出偏振的模方相加。倏逝级参与耦合，不能计入远场功率。

### 外部数值基准 · Li 表 1

法向入射、电场沿方格边，入射介质与高折射率方块的折射率均为 1.5，出射介质与另一种方块均为 1。每小格边长 1.25λ，高度 λ。表 1 给出 **透射效率**，九项合计约 89.934%。无损条件下由能量守恒推得总反射率约 **10.066%**。该值含原表舍入和有限截断误差。

本地入口固定真空入射。将所有折射率除以 1.5、光栅周期及高度乘以 1.5，保持真空波长、相对折射率及光学厚度。取四格方形超胞，周期为 3.75λ，`size` 是除以缩小倍率后的晶圆侧长度。下面直接调用求解器，不裁投影瞳，不做清场归一。

```python
import numpy as np
from litho.imaging import rcwa

lam = 13.5
mask = np.array([[1, 0], [0, 1]])
for h in (3, 5, 7, 10, 12):
    c = dict(wavelength=lam, angle=0, mag=4, size=3.75*lam/4,
             mask_height=1.5*lam, absorber_n=2/3, absorber_k=0,
             ml_layers=[], ml_substrate=[2/3, 0], rcwa_order=h)
    J = rcwa.solve(c, mask, 0, 0)
    my, mx = np.indices(J.shape[:2]) - h
    propagating = mx**2 + my**2 < 3.75**2
    print(h, 100 * np.sum(abs(J[propagating, :, 0])**2))
```

| 每轴半宽 h | 横向级次数 | 本地总反射率 | 相对表 1 推算值的差（百分点） |
| ---: | ---: | ---: | ---: |
| 3 | 49 | 10.3995% | +0.3335 |
| 5 | 121 | 10.2899% | +0.2239 |
| 7 | 225 | 10.2304% | +0.1644 |
| 10 | 441 | 10.1783% | +0.1123 |
| 12 | 625 | 10.1558% | +0.0898 |

论文采用 441 级及不同的因子分解。这里只核对总量，未复现逐级透射或相位。即使此例随增阶接近参考值，也不能给金属边缘、窄缝或任意 EUV 图形指定统一误差上限。实际复核还应固定图形和源点，分别增加阶数和细化几何，记录零级、关键非零级及交叉偏振的复数差。以首像素中心为原点，沿列方向循环右移一像素应使各级乘以 `exp(+2πi mx/Nx)`，功率不变。

## 2. EUV 多层膜复反射与 Jones 偏振

- Parratt（1954），[Surface Studies of Solids by Total Reflection of X-Rays](https://doi.org/10.1103/PhysRev.95.359)。分层介质的界面反射递推可作独立算法对照。下文按本地时间因子和切向场定义写出 s、p 两种导纳。
- Uschakow 等（2013），[EUV Ellipsometry on Mo/Si Multilayers](https://doi.org/10.1088/1742-6596/425/15/152011)。图 1 对比偏离法线 5°、10°、20° 的反射谱。20° 下该样品的 s、p 峰值分别为 66.8%（13.08 nm）、58%（13.03 nm）。图 2 的 20° 相对相位延迟在 12.98 nm 过零，纵轴以 nm 表示，乘 `2π/λ` 才是弧度。该实验支持同时检查两种偏振的幅值和相对相位，不能确定共同绝对相位。
- Sheng 等（2019），[Co-optimization method to reduce the pattern distortion caused by polarization aberration in anamorphic EUV lithography](https://doi.org/10.1364/AO.58.003718)。支持把偏振像差对图形畸变的影响纳入成像评价。文中变倍各向异性的 EUV 系统与这里的等倍率参考模型不同。

**本地实现**　[`multilayer.reflection`](../litho/imaging/multilayer.py) 用缩放特征矩阵求顶面切向电场反射系数。取 `exp(−iωt)`、向基底为 +z、`N=n+iκ`，法向有 `rs=rp`。与反射 p 轴翻转的文献比较前需统一基向和相位差顺序。[`jones.vectors`](../litho/imaging/jones.py) 先作用掩模矩阵，再作用投影瞳。启用且非空的 Jones 图优先。否则开启 `tmm_on` 时，[`coating_pupil.sample`](../litho/imaging/coating_pupil.py) 按中心场零位的物理瞳方向逐镜更新入射角和局部 s/p 基。默认按各镜主光线调谐参考膜厚，可关闭调谐以比较统一周期。镀膜瞳不随场点和位姿重算，几何光程另计。非偏振光的两个正交入射态等权、独立计强度。

### 解析极限与独立递推

1. 真空直接入射无损裸基底 `ml_layers=[]`、`ml_substrate=[1.5,0]`。法向两振幅均为 −0.2，反射率均为 0.04。增加厚 λ/4 的真空层后顶面振幅均为 +0.2。裸基底在 `θ=arctan(1.5)` 时 p 反射为零。RCWA 全开口还须计入从吸收层顶面到膜顶的真空往返相位。
2. 取 `u=sin θ`、`q=sqrt(N²−u²)`，选向下衰减或正向传播支。设 `Ys=q`、`Yp=N²/q`。从半无限基底内的 `r=0` 开始逐界面向上算。上介质 a、下层 b 的界面系数为 `f=(Ya−Yb)/(Ya+Yb)`。先令 `z=r exp(4πi qb db/λ)`，再令 `r=(f+z)/(1+fz)`。基底厚度按零处理。此式用于远离截止的检查点。
3. 本地默认从真空侧依次为 40 对 Si（0.999 + 0.00182i，4.17 nm）和 Mo（0.923 + 0.00622i，2.78 nm），半无限 Si 基底。λ = 13.5 nm，偏离法线 6°，独立递推得到 `rs ≈ −0.858816273 − 0.000426362i`、`rp ≈ −0.854543522 + 0.007438587i`。只有六次同角、共面反射的理想特例才可直接用 `(|rs|¹²+|rp|¹²)/2` 检验非偏振功率，逐镜追迹不应套用这个值。本次 0°、6°、15° 两种复振幅与特征矩阵的最大绝对差小于 7×10⁻¹⁵，比较时使用未舍入值。
4. 在中心场零位，取 `tmm_on=True`、无实测图、单位掩模、关闭分镜调谐（`tuned_coatings=False`）及 `na=0.33`。令 `A=coating_pupil.sample(c,x,y)`，非偏振 `jones.clear_power` 应等于每个 2×2 矩阵四个元素模方和的一半。方向余弦 `(x,y)=(0,0)` 时本次复算为 `6.41053×10⁻⁵`，该值在成像清场归一化之前。

默认常数固定，扫波长仅改变相位传播项。未拟合实测色散、互扩散、粗糙度及盖层。以上数值只用于同输入复算，不能当作图 1 的样品拟合、真实六镜透过率或整机曝光剂量标定。

## 3. 六镜折叠光路与波前灵敏度

- Yan 等（2022），[Design of an extreme ultraviolet lithography projection objective with a grouping design method through forward and reverse real ray tracing](https://doi.org/10.1364/AO.469274)。可对照六镜分组、正逆向真实光线追迹及优化后的成像评价。表 1 列初始非球面系数，表 2 给出最终设计的 13.5 nm、NA 0.33、四倍缩小、26 mm × 2 mm 弧场和 RMS 波前误差 ≤ 0.1982 nm。不能用初始系数验证最终性能。作者说明底层数据未公开。
- Forbes（2010），[Robust, efficient computational methods for axially symmetric optical aspheres](https://doi.org/10.1364/OE.18.019700)，式 (2.6)–(2.7) 和附录 A。支持 Q-bfs 面形基函数和数值求值，不提供本机镜面参数。
- **本地处方来源为公开专利** [CN114217512B 原件](https://patentimages.storage.googleapis.com/22/47/a5/4e0b5797698e54/CN114217512B.pdf#page=8)，PDF 第 8–9 页 [0060]–[0079]、图 3–4。表 1 为照明侧数据，表 3 给出成像面顺序、带符号间隔和曲率半径，表 4 给出 Q-bfs 参数。表 1 只用于估算瞳匹配。上述论文和专利均不能证明该处方对应某台量产设备。

**本地实现**　[几何参考脚本](../tools/trace_mirror_reference.py) 按掩模 → M1…M6 → 晶圆追迹。[`mirror_trace`](../litho/imaging/mirror_trace.py) 固定四倍缩小、设计 NA 0.33，以目标 NA 定义单位圆。中心场可追迹 0.33，正缝侧的有效范围线性收缩到最低 0.231，在物理子瞳上据此正则拟合。以理想像点为球心、200 mm 为参考球半径，按相同入瞳光线计算当前位姿相对零位的光程差，去活塞后拟合 64 项单位 RMS Fringe 系数。M5 参与反射但固定，另五镜各六自由度，转心取估算足迹中心。

**复核步骤**

1. 掩模顶点 z = 0，依次累加表 3 间隔。六镜顶点和晶圆 z 应为 `688.99, 147.14, 887.88, 726.32, 1433.05, 1140.18, 1477.20` mm。禁止按 z 大小重排。该序列描述母面顶点，实际光线交点另算。
2. 用下方 `--check` 核对正反追迹、切向分量连续性和面形残差。参考脚本保留估计瞳缘在 M3、M4、M6 的归一化半径外样点，不能据此判定全口径无遮挡。子瞳拟合也不能外推为满瞳波前。
3. 中心场全零位姿下 `wave_delta({})` 应为零向量。取 M1 的 Tz、Rx，分别用 ±10 nm、±0.25 μrad 对 `wave_delta` 作中心差分，与 `jacobian({})` 的第 3、4 列比较。原半步为 20 nm、0.5 μrad。以半步减半所得列为分母，分别计算差向量二范数与对应列二范数之比，本次约为 1.07e-06、6.41e-09。这是步长敏感性，不能当作物理误差界。

零位增量为零源于相减定义。即便光线可逆，也不能据此声称复现专利 [0079] 的全场主光线畸变小于 0.10 nm、波像差小于 0.20 nm，或得到真实执行器的灵敏度与行程。

## 4. 成像质量优化与独立复评

- Rosenbluth 等（2002），[Optimum mask and source patterns to print a given shape](https://doi.org/10.1117/1.1448500)。支持围绕目标图形联合选择掩模和照明。
- Rosenbluth 与 Seong（2006），[Global optimization of the illumination distribution to maximize integrated process window](https://doi.org/10.1117/12.656950)。支持将曝光与焦面容限作为独立优化目标。文中积分工艺窗口与单一剂量下的连续合格焦段含义不同。
- Evanschitzky 等（2011），[Compensation of mask induced aberrations by projector wavefront control](https://doi.org/10.1117/12.879207)。可对照通过投影波前补偿掩模引入的成像误差。文中的 193 nm 浸没式仿真不能给出本地 EUV 的补偿量或精度。

| 本地入口 | 实际评价量 | 必须另行复核 |
| --- | --- | --- |
| [光源、边缘和辅助图形优化](../litho/optimization/optimize.py) | 在选定焦面、剂量上平均目标与连续胶响应的区域均方差，另计二值多印、漏印和最坏错印面积 | 固定初始目标及区域，复算全图和最坏工况。RCWA 模式下若 `opt_verify_top_k>0`，预筛可能漏掉更优候选，记录 `screened` 和 `tested` |
| [成像 ETC](../litho/scanning/image_etc.py) | 中心列静态波前查表，有效点损失为 `wc·(CD−目标CD)² + we·EPE² + wf·(离焦/半宽)²`，CD 和边缘放置误差 EPE 均以 nm 计 | 比较相同片内点的几何残差、等效离焦 RMS 和损失，再用[晶圆曝光](../litho/scanning/wafer_imaging.py)复算边场及动态高阶像差。查表均无有效点时回退几何方案 |
| [工艺窗口](../litho/imaging/process.py) | 最佳剂量下包含最佳点的连续合格焦段，插值焦深单列 | 固定 CD/EPE 容差和失效判据，保留断印、缺测及扫焦截断标志，禁止跨失效点拼接 |

**最小计量基准**　全图 2×2 像素、每像素 4 nm²，目标为上排两点，结果为左列两点。多印和漏印各 4 nm²，错印共 8 nm²。固定剂量下焦面为 `[−20,−10,0,10,20]` nm，合格标记为 `[真,真,假,真,真]`，最佳点为 −10 nm 时，采样焦深为 10 nm。

**建议的留出验证**　保存原图、候选图、实际源点和权重、偏振表、膜系、波前、阈值及搜索工况。先用相同物理开关复算，再在相邻焦面和剂量之间补测中点，加入未参与搜索的边场和图形方向。分别报告有效点数、最坏 CD 偏差、最大 EPE、辅助图形误印和连续焦深。若加密网格、光源、扫描采样或提高 RCWA 阶数后方案排序反转，应报告排序不稳定。有限候选与确定性显影不足以证明全局最优、随机缺陷率或量产良率。

## 复算入口

在主工作区用 PowerShell 运行。第 1 节的 Python 片段也使用同一环境。单元测试只覆盖本地行为，文献对照需按上述输入单独计算。

```powershell
$env:PYTHONPATH = (Resolve-Path .deps).Path
New-Item -ItemType Directory -Force tmp\v210 | Out-Null
$env:TMP = $env:TEMP = $env:MPLCONFIGDIR = "$PWD\tmp\v210"
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
python -B -m tools.trace_mirror_reference --check
python -B -m unittest tests.imaging.test_rcwa tests.imaging.test_multilayer tests.imaging.test_jones
python -B -m unittest tests.imaging.test_mirror_trace tests.scanning.test_image_etc
python -B -m unittest tests.imaging.test_process tests.optimization.test_optimize
```
