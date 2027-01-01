# 计算光刻工具 参考资料

本文保留 V1.96 的基线条件与接口说明。V2.0 新增的精度开关、成像 ETC 和参数示例见[精度与求解](V2_MODELS.md)，物理依据和交叉验证见[算法依据](V2_REFERENCES.md)。

以下文献按三个主界面排列，供查阅物理背景和评价方法。计算步骤与符号见 [模型手册](HANDBOOK.md)，算法、阈值和默认参数以本地实现为准。

## 曝光成像

### 投影光学与狭缝积分

1. Ansys OpticStudio，*Zernike Fringe Coefficients* 与 *Zernike Standard Coefficients*。用于核对项序和归一化。前者列出 37 项。桌面版按 Fringe 顺序扩至 64 项，在满圆瞳上逐项归一到单位均方根。导入时还需核对波长、光程差单位与坐标方向。
2. Micron，*Introduction to Photolithography*，第 30 页。用于对照胶面靠近物镜时离焦为正的约定。与沿光传播方向为正的数据比较时需换号。
3. EUV Lithography Symposium，ASML 2011 年报告第 21 页，ZEISS 2012 年报告第 8、13、17、19 页，ASML 2013 年报告第 5、11 页。可对照照明瞳形、投影光学、散射光与波前误差。公开图表不能确定本程序所用离散源权重、瞳振幅或散射核。
4. ASML，US6924884B2，式（1）至（3）。用于理解一次曝光期间离焦均值与波动的区别。「曝光成像」 直接累加各扫描位置的强度，未在此步骤求解晶圆台调平轨迹。

### NXE:3400B 参考照明

- Christophe Smeets（ASML），*EUV Lithography Industrialization Progress*，2016 年广岛 EUV Lithography Symposium，第 24 页「NXE:3400B illuminator: increased pupil flexibility at full throughput」。按该页左、中、右三列分别自上而下编号 01–07、08–14、15–22。配置标识 `nxe01` 至 `nxe22` 和中文名称由本程序定义。
- ZEISS 与 ASML Brion，*Flexible illumination for ultra-fine resolution with 0.33 NA EUV lithography*，同次会议，第 10–13 页。对照连续轮廓、叶形双极（Leafshape Dipoles）、四极（Quasar）、六极（Hexapoles）及 30°、22° 旋转双极。叶形采用报告中 λ = 13.5 nm、NA = 0.33、节距 26 nm 的归一化级距作为固定圆心距。

公开图用于辨认轮廓与方向。环带半径、曲边拟合参数和等权采样见 [数值核验](NUMERICS.md)。这些近似没有引入实机逐点强度、镜面分配或透过率标定，不能由点数、覆盖面积或图中 dB 推算机台吞吐量。全源图的级次分带、混合格判色和动态范围由本程序定义，读图方法见 [模型手册](HANDBOOK.md)。

### 显影与计量

5. Chris Mack，*The Basics of Microlithography*。可对照曝光、烘烤和显影的物理过程。桌面版用高斯扩散和剂量响应曲线概括薄胶行为。响应指数、剂量阈值和等于阈值时的开口判定以 `resist.develop` 为准。
6. NIST，*Issues in Line Edge and Linewidth Roughness Metrology*。比较线边缘粗糙度和线宽粗糙度时应同时报告测量长度与采样间距。手册所述截面筛选和去趋势方式由程序定义。
7. De Bisschop，2022，*Empirical correlator for stochastic local CD uniformity in extreme ultraviolet lithography*，DOI 10.1117/1.JMM.21.3.033201。用于区分重复图形之间的局部尺寸离散与单条线沿长度方向的起伏。像素泊松抽样只覆盖光子计数波动。

## 光源与掩模优化

规则锤头、严格矩形和自由探索是本程序的候选生成方式。掩模侧 40、32、20 nm 分别是主图形最小宽度、最小间距和辅助图形最小宽度的换算示例。下列文献讨论方法背景，具体制造限值需查实际工艺规则。换算与适用范围见 [模型手册](HANDBOOK.md)。

8. Rosenbluth 等，2002，*Optimum mask and source patterns to print a given shape*，DOI 10.1117/1.1448500。讨论从目标图形反求掩模和照明。桌面版在有限方向上调权，可试加零权重点和预设方向。候选分组、试加权重比例与接受条件由程序设定。
9. Rosenbluth 与 Seong，2006，*Global optimization of the illumination distribution to maximize integrated process window*。用于区分工艺窗口优化与有限工况下的轮廓拟合。后者的损失下降不能证明焦深增加。
10. Jayaram 等，2007，*Automatic assist feature placement optimization based on process-variability reduction*，DOI 10.1117/12.748035。另见同组 2009 年论文 *Automatic SRAF size optimization during OPC*，DOI 10.1117/12.814679。分别讨论辅助图形放置与校正过程中尺寸的调整。
11. Melvin 等，2006，*Identification of subresolution assist features that are susceptible to imaging through process*，DOI 10.1117/12.692464。用于理解为何要跨工况检查辅助图形误印。程序采用的 0.90 阈值比是内部筛选条件。
12. Xu 等，2022，*Exploration of alternative mask for 0.33NA extreme ultraviolet single patterning at pitch 28-nm metal design*，DOI 10.1117/1.JMM.21.2.024401，第 2.2、3.1.1 节及图 4。可对照掩模结构、图形相关焦移与共同工艺窗口。单侧几何遮挡无法复现该文的三维掩模电磁响应。
13. Melville 等，2010，*Demonstrating the benefits of source-mask optimization and enabling technologies through experiment and simulations*，DOI 10.1117/12.846716。可对照像素化照明实验与仿真评价。程序对全亮场归一，未由候选权重推算设备通量或曝光时间。

## 扫描曝光

### 轨迹规划

14. ASML，NXE 3400B 产品资料。可对照其中的 300 mm 晶圆、26 × 33 mm 曝光场及 96 场产能条件。程序中两种 96 场和一种 87 场布局均为示例，实际场中心可另行导入。
15. Shinano 等，2013，*Optimizing Movement Sequences for Step-and-Scan Lithography Equipment*，第 4.4 节。对应按转场时间选取最近邻的思路。程序另提供固定场序的扫描方向动态规划，未求解全局最短访问路线。
16. ASML，US20030164702 与 US6486939B1。分别涉及相邻场换向和受速度、加速度、加加速度约束的运动。九次 Bézier 转场曲线、导数上界和候选时长序列均为本地估时方法。

### 六镜三维回放

- 北京理工大学，[CN114217512B](https://patents.google.com/patent/CN114217512B/zh)，[说明书 PDF](https://patentimages.storage.googleapis.com/22/47/a5/4e0b5797698e54/CN114217512B.pdf#page=9)，表 1、表 3、表 4，图 3、图 4。示例取 NA 0.33、四倍缩小。镜序、顶点间距和面形系数来自公开表格。入瞳匹配、主光线、通光包络与展示用镜心为估算。部分边缘样本超出面形归一化半径，脚本单独报告。这些数据仅用于几何示意，不能用其残余像差预测实机成像。
- G. W. Forbes，[Optics Express 18 (2010)](https://doi.org/10.1364/OE.18.019700)，式 (2.6)–(2.7) 及附录 A。Q-bfs 的归一化约定另参看 [Advanced Optical Technologies，式 (29)](https://doi.org/10.1515/aot-2019-0011)。在源码根目录运行 `python -B -m tools.trace_mirror_reference --check` 可复算光路、检查逆向反射残差和加密采样前后的差值。`--literal` 供核对专利印刷公式的差异。脚本以从掩模到晶圆为 Z 正向，显示端使用 `(X, −Y−35, 738.6−Z)` mm，保持右手系并令晶圆位于下方。
- M. Lowisch 等，ZEISS，[Optics for the NXE:3300](https://euvlsymposium.lbl.gov/pdf/2012/pres/M.%20Lowisch.pdf#page=13)，2012 年，第 13 页。用于对照折叠光路的示意布局，未从演示图推断量产设备的装配尺寸。

### 晶圆曝光

17. ASML，EP1037117A2，图 20 及调平相关说明。结合条目 4 的 US6924884B2，可对照狭缝内平面拟合与曝光期间的离焦统计。桌面版采用弧形狭缝、曝光加权和整场样条平滑，不能据此推定实际控制器参数。
18. ASML，US8976355B2，图 4 至 6。用于区分晶圆面内栅格畸变与轴向面形。桌面版按场中心查询导入的偏移，未将偏移反馈到曝光轨迹。

## 实现核查入口

| 核查内容 | 本地实现 |
| --- | --- |
| 几何、源点与场系数 | [`layout.raster`](../litho/imaging/layout.py)、[`source.samples`](../litho/imaging/source.py)、[`zernike.wave`](../litho/imaging/zernike.py)、`zernike.fields` |
| 22 种参考照明轮廓、对称采样与图谱 | [`nxe3400._limits`](../litho/imaging/nxe3400.py)、`nxe3400.samples`、[`nxe_gallery._thumbnail`](../litho/ui/imaging/nxe_gallery.py) |
| 全源分带、落点、功率反查与 dB 显示 | [`pupil_orders.project`](../litho/imaging/pupil_orders.py)、`pupil_orders.probe`、[`all_orders_ui._prepare`](../litho/ui/imaging/all_orders_ui.py)、`AllOrders.colour_image` |
| 瞳内级次、相位、全亮场归一与强度滤波 | [`optics.Optics`](../litho/imaging/optics.py) |
| 剂量、边缘、粗糙度与失效统计 | [`resist.develop`](../litho/imaging/resist.py)、`resist.measure`、`resist.statistics` |
| 合格判据与连续焦段 | [`process._score`](../litho/imaging/process.py)、`process.metrics`、`process._intervals`、`process._auto`、`process.window` |
| 候选生成、工况复算与接受条件 | [`optimize._initial_source`](../litho/optimization/optimize.py)、`optimize._expand_trials`、`optimize.run` |
| 面形、场序与转场 | [`scan.surface`](../litho/scanning/scan.py)、`scan.route`、`scan._linker` |
| 动态调平与几何残差 | [`scan.illumination`](../litho/scanning/scan.py)、`scan._fit`、`scan.run` |
| 面内偏移与弧场波前 | [`wafer_inputs.grid_offsets`](../litho/scanning/wafer_inputs.py)、[`wafer_imaging._profiles`](../litho/scanning/wafer_imaging.py) |
| 地图曝光与局部精算 | [`wafer_imaging.run`](../litho/scanning/wafer_imaging.py)、`wafer_imaging.local` |

[数值核验](NUMERICS.md) 记录了全亮场临界剂量、线宽插值和采样焦深的复算方法。全亮场舍入处理与逐线判定以当前 [`resist.py`](../litho/imaging/resist.py)、[`process.py`](../litho/imaging/process.py) 及 [`test_resist.py`](../tests/imaging/test_resist.py)、[`test_process.py`](../tests/imaging/test_process.py) 为准。晶圆曝光可用 [`test_wafer_imaging.py`](../tests/scanning/test_wafer_imaging.py) 核对狭缝积分及缓存步长的影响。

## V1.90 衍射级次与空间频率

- [MIT 2.71 · Lecture 14](https://ocw.mit.edu/courses/2-71-optics-spring-2014/da64653098bef719b4537bb2d149c95d_MIT2_71S14_lec14_notes.pdf#page=6)　周期函数的傅里叶级数与衍射级次。
- [University of New Mexico · Fourier Optics](https://msbahae.unm.edu/Courses/Optics%20Lab/Fourier%20Optics%20Manual%202015.pdf)　二维空间频谱、矩形孔与远场衍射。按参考级距划带和划格为本软件的数据分析约定。

## 扫描计量中的 NCE

- [ASML · Non-correctable error in metrology, US12416868B2](https://patents.google.com/patent/US12416868B2/en)　图 5 说明如何用测得的面形高度与曝光高度之差描述调平残差。本软件的 NCEz 以规划补偿面为基准，具体符号和加权方式见 [扫描接口](SCAN_API.md)。
