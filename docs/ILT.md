# 计算光刻研究工具 V2.2 · 伴随梯度、逆向光刻与曲线 OPC

**怎样读一次优化结果？** 先看 `history` 中「边缘」阶段的 `accepted` 和 `method`，再看终态 `after` 的错印面积与各工况记录。伴随梯度只负责提出改动。只有二值候选通过几何检查、按当前光源重新成像和显影，并满足外层采纳条件，才会改变主图。

在「光源与掩模联合优化」中勾选「光学邻近效应校正（OPC）」后，选择「掩模优化方法」。关闭 `opc_on` 会跳过整个主图阶段。光源优化 `smo_on` 和辅助图形 `sraf_on` 可独立开关。

| `opc_method` | 主图候选从哪里来 | 适合先看什么 |
| --- | --- | --- |
| `classic`（默认） | 分段移边、线端与角点等几何修正 | 建立基准，查看规则直边和锤头的效果 |
| `ilt` | 在当前边缘附近连续优化实振幅，再投影成二值图 | 定位哪些局部增减能减小显影误差 |
| `curve` | 同一伴随迭代，加大空间平滑并将等值线回栅格 | 研究圆角、弯曲边界和制造约束之间的取舍 |

## 一轮优化里，哪些物理量会变

[联合优化器](../litho/optimization/optimize.py) 以输入振幅 ≥ 0.5 固定期望印出的图形。每轮依次执行已开启的阶段。先用当前主图和辅助条优化光源，再以已采纳的光源优化主图，最后在新主图上尝试增删或移动辅助条。下一轮继承这些结果。光源随阶段更新，原设计始终不变。仅 `HV` 预设的 `H`、`V` 分别取左、右半幅作为目标区，其余情况按全图评分。

**内层用可微的周期薄掩模。外层按实际配置复核，优化评分和工艺窗口扫描均关闭光子随机抽样。** 下表区分了伴随求导和最终能决定采纳的计算。两者之间还可能有一次 RCWA 候选预筛。

| 项目 | [内层伴随](../litho/optimization/adjoint.py) | [外层成像](../litho/imaging/optics.py)与[显影](../litho/imaging/resist.py) |
| --- | --- | --- |
| 三维掩模 | 关闭 `em_on` 和 `mask3d_on`，不求 RCWA 或几何阴影的导数 | 按选定 RCWA 方法与阶数复算。关闭 RCWA 时才按 `mask3d_on` 施加阴影，避免重复计算 |
| 投影镜镀膜 | 关闭 `dynamic_coating`，保留配置中的静态 TMM 或实测 Jones 瞳 | 按实际场点、镜姿及镀膜开关计算。动态镀膜依赖 `tmm_on`，启用的实测 Jones 瞳优先 |
| 边缘与膜内缺陷 | 关闭 `edge_roughness_on` 和 `defect_on` | 按实际开关、`edge_seed` 及缺陷参数重算。详见[掩模边缘与膜内缺陷](MASK_PHYSICS.md) |
| 光子抽样 | `stochastic_on=False` | 评分与扫窗保持确定性。界面可另看单次随机显影，不能用它复现优化损失 |
| 光刻胶 | 始终用 Hill 软响应。原设 `resist_on=False` 时令扩散长度为零 | 遵循 `resist_on`。关闭时用无扩散硬阈值，开启时用软响应计损失、硬阈值计错印 |
| 光源、像差和扫描 | 固定本阶段的正权源点及权重，保留适用的偏振、瞳、波像差、扫描权重、抖动、杂散光和带外项 | 以候选对应的光源、主图与辅助条重新计算，使用原配置的成像模型 |

所以，即使连续振幅的损失下降，二值化后也可能因阴影、粗糙度、缺陷或其他物理效应被拒绝。开启高精度选项不会让内层自动获得对应的电磁梯度。

## 可复现的三方法对照

先固定光源，关闭辅助图形，仅改变主图方法。以下代码从同一份 HV 设计出发。`opt_df=12` 表示中心离焦上下各 12 nm，`opt_de=0.10` 表示标称剂量上下各 10%。半幅为零时该轴只取中心点，两个半幅默认均为零。优化共评估 1、3 或 9 个等权工况。

```python
from litho.core import config
from litho.imaging import layout
from litho.optimization import optimize

base = dict(config.defaults(), n=128, source_count=7, rounds=1,
            smo_on=False, opc_on=True, sraf_on=False, mask_rule="regular",
            opt_df=12., opt_de=0.10)
goal = layout.raster(base)
for method in ("classic", "ilt", "curve"):
    c = config.validate(dict(base, opc_method=method))
    r = optimize.run(c, goal, None, None)
    h = r["after"]
    print(method, h["method"], len(r["source_points"]), len(h["conditions"]), h["loss"],
          h["error_nm2"], h["worst_nm2"], h.get("rejection_reasons", {}))
```

在 V2.2 的 CPU 实算中，此例像素为 2 nm，标称剂量为 40 mJ/cm²。表中面积均为晶圆侧 nm²，损失是九工况平均值。环形光源的 `source_count=7` 是目标点数，本例实际生成 8 个正权点。稀疏采样和单轮搜索只用于快速对照。

| 方案 | 采纳的主图变化 | 平均损失 | 标称错印 | 最坏错印 |
| --- | --- | ---: | ---: | ---: |
| 原设计 | 无 | 0.047991 | 3756 | 4692 |
| `classic` | 规则锤头 | 0.023138 | 1884 | 2600 |
| `ilt` | 整边投影 | 0.044956 | 3480 | 4320 |
| `curve` | 整边投影 | 0.044956 | 3480 | 4320 |

本例中掩模规则排除了 10 个 ILT 候选和 9 个曲线 OPC 候选，两种方法最后都采纳了整边移动。若要看平滑尺度的作用，可固定光源与目标，分别用 2、4、8 nm 运行 `curve`，记录被排除的数量、入选方法和各工况错印。只看最终图形可能看不出连续解的差异。

## 伴随梯度怎样得到

### 从当前掩模算出损失

设 $T$ 为固定二值目标，$\Omega$ 为目标区，$u$ 为当前连续主图，$B$ 为固定辅助层。传给 `adjoint.loss_gradient(c, mask, target, cancel=None)` 的掩模为 $m=\max(u,B)$，取值在 $[0,1]$。返回标量损失和与掩模同形状的实梯度，数组按 `[y, x]` 排列。辅助条参与成像，目标中不加入辅助条。

把源点、扫描位置和独立场分量合记为 $j$。$A_{j,z}$ 是焦面 $z$ 下从薄掩模到复场的线性算子，含频谱取样、瞳、偏振、相位与清场归一化。各源共用按当前权重合成的清场功率。$w_j$ 表示相应的源与扫描权重。$P$ 包含强度频谱传递和从小网格到全网格的重建。各项按强度相加。

$$
E_{j,z}=A_{j,z}m,\qquad
I_z=\max\left(0,\ P\left[\sum_j w_j |E_{j,z}|^2\right]\right).
$$

用 $G$ 表示周期高斯扩散，$d$ 为剂量，$\tau$ 为显影阈值，$\gamma$ 为胶对比度。对工况集合 $\mathcal C$ 中的每个焦面与剂量组合，计算有效剂量 $L$、软响应 $R$ 和平均平方误差 $J$。

$$
L_{z,d}=G(d I_z),\qquad
R_{z,d}=\frac{L_{z,d}^{\gamma}}{L_{z,d}^{\gamma}+\tau^\gamma},
\qquad
J=\frac{\sum_{(z,d)\in\mathcal C}\sum_{p\in\Omega}
(R_{z,d}(p)-T(p))^2}{|\mathcal C|\,|\Omega|}.
$$

### 从显影残差反传到每个像素

对 $L>0$，$\partial R/\partial L=\gamma R(1-R)/L$。令 $\odot$ 表示逐点乘法，$A^*$ 表示算子 $A$ 的离散伴随，复场算子取共轭转置。目标区以外的显影残差置零。同一焦面的不同剂量共用一幅强度图，可先合并它们的导数。

$$
q_z=P^*\left[
\mathbf 1_{I_z>0}\odot G^*\left(
\sum_{d:(z,d)\in\mathcal C}
\frac{2d\,\mathbf 1_\Omega}{|\mathcal C|\,|\Omega|}
\odot(R_{z,d}-T)\odot
\frac{\gamma R_{z,d}(1-R_{z,d})}{L_{z,d}}
\right)\right],
$$

$$
\nabla_m J=2\,\operatorname{Re}\sum_{z,j}
w_j A_{j,z}^*(q_z\odot E_{j,z}).
$$

这里 $G^*=G$。精确暗点取零导数，非正强度的截断区也取零。最后一式来自复场强度的微分 $\delta |E|^2=2\operatorname{Re}(\overline E\,\delta E)$。一次反传同时给出全部像素的灵敏度，计算量仍随源点、扫描位置和焦面数增长。求导到连续振幅为止，后续取整、连通性判断和采纳条件都在求导之外。

## 连续解怎样变成候选

| 参数 | 默认值与范围 | 调整建议 |
| --- | --- | --- |
| `ilt_steps` | 6，整数 1–100 | 每轮主图阶段的迭代上限。先看 `tested` 和未采纳原因，再决定是否增加 |
| `ilt_step` | 0.15，0.001–1 | 初始最大振幅步长，无长度单位。二值结果跳变过大时可先减半 |
| `curve_radius` | 4.0，0.1–200 晶圆 nm | 仅 `curve` 生效。先换算成像素，半径远小于一格时应先加密网格 |
| `rounds` | 3，界面范围 1–100 | 联合优化外层轮数。每轮可改变光源和辅助条，与伴随步数分开设置 |

[候选生成器](../litho/optimization/ilt.py) 以晶圆像素间距 $\Delta=\mathrm{size}/n$ 和光学尺度 $\ell=\min(\lambda/\mathrm{NA},\mathrm{size})$ 确定允许移动的区域。

1. **限定更新区域。** 在当前二值主图上取半径为 $\max(1,\mathrm{round}(0.12\ell/\Delta))$ 像素的方形邻域。邻域内明暗并存的像素构成边缘带。自由模式输入的灰度像素也可参与更新。只保留目标区内的像素，排除辅助条及其周围两像素。
2. **投影梯度下降。** 将区外梯度清零后做周期高斯平滑。`ilt` 的标准差为 $\max(0.6,0.035\ell/\Delta)$ 像素。`curve` 还要求它至少为 $r/2$，其中 $r=\mathrm{curve\_radius}/\Delta$。再次清除区外梯度及会使饱和像素越界的分量，记为 $g_k$。更新为

   $$
   u_{k+1}=\operatorname{clip}_{[0,1]}
   \left(u_k-\eta_k\frac{g_k}{\lVert g_k\rVert_\infty}\right).
   $$

   若当前损失高于上一步，下一次更新所用步长减半。这里没有回溯重算。无可用梯度时提前停止。
3. **二值化。** 在允许直接修改轮廓的模式下，依次尝试 0.5、0.35、0.65、0.2、0.8 五个振幅等值。`ilt` 对各阈值结果做周期 3×3 中值滤波。这些值控制掩模开口，与胶显影阈值 $\tau$ 分属两个环节。
4. **曲线回栅格。** `curve` 先对连续解做标准差为 $r$ 像素的高斯扩散，再取等值线。每个像素行在中心上下各 1/4 像素处采样，对水平交点做线性插值，累加两条扫描线在像素内的亮区长度。平均覆盖率至少一半即置亮，跨周期接缝同样处理。扩散与阈值投影借鉴平均曲率运动的思想，用于抑制尖角。`curve_radius` 是平滑尺度，**无法保证最终每处曲率半径都达到输入值**。输出为栅格，未拟合矢量样条。

### 规则如何改变形状

`mask_rule` 与 `opc_method` 独立。`regular`、`strict` 都要求起始二值版图通过[周期规则](../litho/optimization/mask_rules.py)。`mask_min_width`、`mask_min_gap`、`mask_min_bar` 用掩模侧 nm，换算成像素时分别除以 $\mathrm{mag}\,\Delta$ 再向上取整，至少一格。若 $\Delta=2$ nm、倍率为 4，默认的 40、32、20 nm 分别对应 5、4、3 像素。主图露出的台阶边长至少为主图和辅助条最小宽度中的较小者，此例为 3 像素。

- **`regular` 规则锤头** 允许直接轮廓、按最小肩宽分块的面积投影和整边投影。分块后仍须复查横纵线宽、间距、肩宽与辅助条隔离。
- **`strict` 严格矩形** 只从矩形连通分量提出整条直边的一像素位移。选了 `curve` 也可能只得到矩形。已有非矩形不会自动改造成矩形。
- **`free` 自由探索** 跳过上述最小尺寸检查。适合观察约束对解的影响，不能据此认定可制造。

两种伴随方法都按周期八连通检查主图。候选与当前主图的亮区须逐一重叠对应，防止新增孤岛、整块消失、断线或合并。新暗区须与原暗区相交，防止在主图内单独挖孔。独立辅助条由 SRAF 阶段处理。

## 外层怎样复核和采纳

1. **筛除不可用图形。** 跳过未改变主图、重复、侵入辅助条保护区、违反几何或连通规则的候选。若开启 RCWA 且 `opt_verify_top_k=K>0`，仅当 OPC 或 SRAF 阶段剩余候选超过 $K$ 时才预筛。以当前 RCWA 标称强度加上关闭 RCWA 后候选相对当前图的强度差，负值截为零，按标称显影损失排序。预筛只关闭 RCWA 并沿用外层其余确定性配置，与伴随内层不同。`K=0` 关闭预筛，可用于核对漏选。
2. **逐工况重算。** 以当前光源和合并后的主图、辅助层重建成像器。若任一工况在辅助区及其一像素邻域出现显影，或有效剂量与阈值之比 `sraf_peak` 超过 0.9，立即拒绝。通过的方案须算完全部优化工况。
3. **比较四项面积和损失。** 每个错印像素计 $\Delta^2$ nm²。候选的目标区平均显影损失必须比当前值低超过 $10^{-12}$，同时目标区和全图各自的标称、最坏错印面积都不得增加。对应字段为 `error_nm2`、`worst_nm2`、`full_error_nm2`、`full_worst_nm2`。从合格候选中选损失最低者。各工况的最大值不增加，仍可能有某个非最坏工况变差。
4. **独立扫窗。** `optimize.run` 的 `after["conditions"]` 只覆盖 `opt_df` 与 `opt_de` 定义的优化采样点。[主窗](../main.py) 另用最终光源和掩模调用 [process.run](../litho/imaging/process.py)，按 `focus_span`、`focus_steps` 和 `dose_mode` 等设置扫窗。此时再检查 CD、EPE、焦深和辅助条安全性。工艺窗口的合格判定与平均损失下降是两个不同问题。

若要在脚本中复现主窗的终态扫窗，可接在示例的循环内，或在循环后复算最后一组。保留原始 `goal` 和单独的辅助层，避免把校正图当成计量目标。

```python
from litho.imaging import process

cfg = dict(c, source="custom", source_points=r["source_points"])
window = process.run(cfg, r["mask"], target_mask=goal, assist_mask=r["sraf"])
```

## 无改善时先查哪里

查看 `r["history"]` 中 `stage == "边缘"` 的记录。开启 SRAF 时，`after` 通常是辅助图形阶段。`screened` 是实际参与预筛的数量，`tested` 是进入原配置复核的数量。`ilt` 和 `curve` 的 `rejection_reasons` 按原因计数，已采纳时也可能列出其他候选的淘汰原因。

| 现象 | 建议 |
| --- | --- |
| 二值化未改变主图，或没有可行投影 | 检查目标区是否含边缘、`strict` 下是否有可移动的矩形，再尝试加密网格或增加内迭代上限 |
| 规则排除多，曲线都变成直边 | 核对倍率和取整后的最小肩宽。用同一目标对照 `regular` 和 `free`，另做 [CAD 制造规则检查](MRC.md) |
| 伴随有下降，复核却错印增加或损失未下降 | 先固定光源，比较薄掩模与实际模型，逐项开启阴影、动态镀膜、粗糙度、缺陷或 RCWA，定位差异。保留真实配置做最终判断 |
| 辅助区超限或窗口边缘失效 | 先关闭 SRAF 做对照，再检查高剂量和离焦端。加密最终扫窗，逐个查看 `conditions` |
| RCWA 结果对候选数或阶数敏感 | 用 `opt_verify_top_k=0` 对照，检查 `rcwa_report` 与未收敛提示。参见 [RCWA 说明](RCWA_21.md) |

**适用边界。** 这是局部周期视场上的受限搜索，不能保证全局最优。加密网格、扩大视场、增加源点与扫描位置后应复查结果。固定 `edge_seed` 只代表一个粗糙度样本，研究稳健性时应独立改变边缘种子、缺陷参数和光子抽样种子，分别做统计。优化中的周期轴向规则与有限 CAD 窗口检查范围不同，两者都不能替代制造签核或实测良率验证。

在仓库根目录可运行 `python -B -m unittest tests.optimization.test_adjoint tests.optimization.test_ilt`。[伴随测试](../tests/optimization/test_adjoint.py) 用中心差分核对连续模型的方向导数，[优化测试](../tests/optimization/test_ilt.py) 独立复算终态曝光和显影，覆盖当前光源与辅助层、规则投影、几何阴影、硬阈值及 RCWA 预筛。两类测试分别检验梯度和最终决策。

## 论文与实现的对应关系

1. X. Ma、G. Arce，[Binary mask optimization for inverse lithography with partially coherent illumination](https://doi.org/10.1364/JOSAA.25.002960)，JOSA A 25，2960–2970（2008）。部分相干照明下的梯度优化与二值掩模问题。V2.2 按离散源点直接积分。
2. G. Scranton，[Adjoint based optimization to enable single mirror optic for extreme ultraviolet lithography](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2017/EECS-2017-229.html)，UC Berkeley 硕士论文，UCB/EECS-2017-229（2017）。讨论如何由像面误差得到掩模灵敏度。本文公式针对本程序的离散光学算子和胶模型。
3. S. Liu 等，[Convolution-variation separation method for efficient modeling of optical lithography](https://doi.org/10.1364/OL.38.002168)，Optics Letters 38，2168–2170（2013）。讨论离焦和像差变化的建模。V2.2 直接逐焦面计算，未用文中的级数展开。
4. B. Merriman、J. K. Bence、S. J. Osher，[Motion of Multiple Junctions: A Level Set Approach](https://doi.org/10.1006/jcph.1994.1105)，Journal of Computational Physics 112，334–363（1994）。扩散产生曲率相关运动的数学背景。这里对连续解做一次平滑并尝试多个等值，未求解完整的界面演化方程。
5. S. Zheng 等，[Curvilinear Optical Proximity Correction via Cardinal Spline](https://doi.org/10.1109/DAC63849.2025.11133367)，DAC（2025）。可对照阅读曲线表示、控制点与曲率规则。V2.2 使用栅格等值线，没有样条控制点优化或解析曲率保证。
