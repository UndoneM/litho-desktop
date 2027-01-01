# 扫描曝光 · 晶圆成像接口

V2.2 的晶圆地图在原目标指标之外提供 [H、V 分方向计量与失效摘要](#分方向计量与失效摘要)。精度开关和成像 ETC 见[精度与求解](V2_MODELS.md)，物理依据见[算法依据](V2_REFERENCES.md)。

`wafer_imaging.run` 和 `wafer_imaging.local` 的参数名沿用 `plan`，请传入 **13 × 19 曝光结果**。直接传入默认的 17 × 65 [规划结果](SCAN_API.md)会抛出 `ValueError`。规划页「单点曝光」的行列索引不能直接用于局部精算，请在曝光点阵中重新选点。已有规划时可按下例复用。省略 `planned` 时，`scan.run` 会先完成规划。

```python
import numpy as np

from litho.core import config
from litho.scanning import scan, wafer_imaging

c = config.defaults()
c["scan12c"] = dict(extent="single", scheme="2", focus_step=0.1)
planned = scan.run(c)
exposure = scan.run(c, grid="exposure", planned=planned)
result = wafer_imaging.run(c, exposure)
index = int(np.flatnonzero(exposure["valid"])[0])
point = wafer_imaging.local(c, exposure, index)
```

## 配置变更与签名检查

`scan.run` 生成的曝光点阵带有 `_signature`。将它传给 `wafer_imaging.run` 或 `wafer_imaging.local` 时，若当前配置与点阵签名不匹配，成像接口会报错，不会自动重算轨迹。没有签名的点阵无法通过该机制确认配置一致性。

- 修改方案、最大段长 `scan12c.segment_mm`、面形、NA、设定离焦、波前或漂移等[参与签名的参数](SCAN_API.md#先规划再按曝光位置求值)后，先执行 `exposure = scan.run(c, grid="exposure", planned=planned)`。这一步会检查旧规划，必要时自动重新规划。局部精算前请按新点阵重新确认索引。
- `scan12c.focus_step` 只影响地图的离焦量化。关闭成像 ETC 时，仅改剂量或图形也可沿用曝光点阵并重新成像。开启 `image_etc_on` 后，剂量、计量目标、版图和光学模型等均参与规划签名，修改后须先更新曝光点阵。

## 地图、局部精算与索引

- `run(c, plan, progress=None, cancel=None, mask=None)` 返回全片地图字典。
- `local(c, plan, index, progress=None, cancel=None, mask=None)` 只计算一个片内点，越界或片外索引会抛出 `ValueError`。局部结果独立返回，地图保持原值。
- `progress(fraction, message)` 报告进度，`cancel()` 为真时抛出 `InterruptedError`。`mask` 缺省为 `layout.raster(c)`，也可传入非空方阵。复掩模保留传播相位，计量用振幅确定目标区域。有 `mask_reference` 时使用参考图形计量。
- 地图按 `(场, 行, 列)` 的 C 顺序展平。零基索引为 `(field * 19 + row) * 13 + column`，包含片外占位。可用 `result["cd"].reshape(exposure["valid"].shape)` 恢复点阵。选择局部精算点应检查 `exposure["valid"]`，它表示片内位置。`result["valid"]` 表示显影后目标测量成功，片内点也可能测量失败。

下列字段在地图中为长度 `场数 × 247` 的一维数组，在局部结果中为标量。长度单位均为 nm。片外数值为 NaN，`valid=False`，`reason="片外"`。

| 字段 | 含义 |
|---|---|
| `cd, ler, lwr, epe` | 线宽、边缘粗糙度、线宽粗糙度、边缘位置误差。按计量目标选择，双方向使用合并指标 `all`，具体规则见下节 |
| `valid, reason` | 目标测量有效标志和原因。不可用指标为 NaN，SRAF 超限可保留有限读数 |
| `focus, blur` | 未量化逐样本离焦的加权均值和标准差。仅一个正权样本时 `blur` 为 NaN |
| `effective_focus` | 计入近轴 Z4 的加权等效离焦，对应曝光网格的 `focus_ma` |
| `effective_blur` | 等效轴向虚化 · 含 Z4。逐样本等效离焦的加权标准差，对应曝光网格的 `focus_msd` |
| `motion` | 设定横向漂移相对其加权均值的二维均方根偏差，仅统计 `pos × (drift_x, drift_y)` |
| `effective_motion` | 等效横向波动 · 含 Z2/Z3。设定漂移叠加波前倾斜引起的等效位移后，相对加权均值的二维均方根偏差 |
| `error` | 正权样本中最大绝对离焦量化偏差，局部精算为 0 |

两接口均返回方法说明 `note`。局部另返回二维强度 `image`、完整显影结果 `developed`、完整计量结果 `metrics`，以及按原缝内顺序排列的 `focuses, weights`。这两条向量保留零权位置，实际传播只计算正权样本。

## 分方向计量与失效摘要

晶圆曝光按 `c["dose"]` 的固定剂量显影，不在地图上自动搜索剂量。地图中每个点的目标、H 向和 V 向计量共用一次显影。局部精算另行显影，不覆盖地图。H、V 表示线条走向，H 沿 Y 测宽，V 沿 X 测宽，与扫描的 ±Y 方向无关。

| 读取位置 | 判据 |
|---|---|
| `result["valid"]` 等顶层字段 | 原目标。通常 `target="H"` 或 `"V"` 取对应方向，`"both"` 取 `all`。开启成像 ETC 后与焦面查表使用同一原图判据，单向线条按原图方向，HV 按所选目标，圆点及自绘图按 `all`。 |
| `result["directional"]["H"]`、`result["directional"]["V"]` | 两个独立字典，各含 `cd, ler, lwr, epe, valid, reason`。数组与顶层地图按同一索引展平，片外保留 NaN、`False` 和「片外」。 |
| `point["metrics"][key]`，key 取 `"H"`、`"V"` 或 `"all"` | `local` 对所选点精算得到的分向及合并计量。局部结果的顶层字段仍按原目标取值。 |

`all` 合并原图实际存在的目标。CD 按截面数加权，任一参与目标失效会使合并结果失效，记录首个原因。HV 共同目标要求两向均可测。若原图仅有 H 线条，V 向会报告「该方向无目标」，这与有 V 线条但未印出含义不同。自绘图的 `all` 还将全图栅格误差计入 EPE。

**如何读失效摘要**　`run` 的 `note` 和最终进度消息给出各方向有效点数与片内点数。某方向完全不可测时附主要原因，存在有效点但某指标全部缺测时列出缺少的指标。原目标无有效计量时另行提示。`stats["points"]` 为片内点数，`stats["unique"]` 为实际显影次数，缓存命中不减少统计点数。按点重算失效分布可用下例。

```python
from collections import Counter
import numpy as np

inside = exposure["valid"].ravel()
for name, m in [("目标", result), *result["directional"].items()]:
    valid = inside & m["valid"]
    failed = inside & ~m["valid"]
    cd = m["cd"][valid & np.isfinite(m["cd"])]
    print(name, valid.sum(), inside.sum(), Counter(m["reason"][failed]))
    print("平均 CD / nm", cd.mean() if cd.size else "缺测")
```

每组分母均为片内点数，同一点可在两向同时失效，不能把 H、V 计数相加。`valid=True` 仅表示可测，圆点等目标的 LER、LWR 仍可为 NaN。统计某项指标时须同时检查本组有效性及该项是否有限。

有辅助条保护区时，`sraf_peak` 为辅助区及一像素邻域内确定性潜像峰值与显影阈值的比。超过 0.9 时目标及各方向均记为无效，原始读数可能仍为有限值，供排查使用。地图 `stats["sraf_unsafe"]` 统计超限点数。界面「计量诊断…」将不同峰比的超限原因合并计数，选点和 CSV 保留原始原因。

**晶圆曝光 CSV**　切换方向图只改变诊断视图。「导出 CSV」仍导出原目标逐点结果，场序、行、列从 1 开始，含片外占位。`扫描方向` 表示 `+Y` 或 `-Y`。请结合「片内」「测量有效」「原因」筛选，非有限指标留空。需要分方向数组时直接读取 `directional`。

**可复算示例**　下例使用固定剂量 25 mJ/cm² 和 128 × 128 网格。此时 H 向全部可测，V 向因开口不足两个像素而失效，HV 共同目标也失效。该结果仅适用于这组输入。

```python
from litho.scanning import scan, wafer_imaging

c = dict(n=128, pattern="HV", source="point", dose=25., target="both",
         scan12c=dict(extent="single", surface="flat", scheme="1", focus_step=0.))
grid = scan.run(c, grid="exposure")
m = wafer_imaging.run(c, grid)
assert m["stats"]["points"] == 247
assert m["directional"]["H"]["valid"].sum() == 247
assert not m["directional"]["V"]["valid"].any()
assert not m["valid"].any()
```

## 物镜指令与曝光波前

在规划前将[物镜灵敏度矩阵](SCAN_API.md#物镜灵敏度矩阵)写入 `c["scan12c"]["objective_matrix"]`。矩阵数值和单位参与规划签名。更换标定或恢复内置后，重新生成曝光点阵，再将同一份新点阵交给地图和局部精算。成像接口从点阵读取波前与指令，无需再次导入矩阵。

对方案 3、4，令 j 为曝光点的场内 X 列，s 为缝内样本，q(t) 为本场动态指令在该样本曝光时刻的线性插值。该样本使用的波前系数为

```text
Z = etc.wave[j,s,:] + etc.sensitivity[j,s,:,:] @ q(t)
```

`etc.wave` 已包含静态修正，方案 2 直接使用这一项。灵敏度已换算到指令单位，勿再乘标称行程或叠加静态指令。方案 4 使用 30 列标定时，后 16 列仍来自内置变形镜。使用 46 列时，后 16 列来自标定表，已包含完整响应，无需再乘 `dm_gain`。

自定义逐场矩阵按场内 X 和缝内 `pos[s]` 双线性插值，越界取边界值。这里的 Y 与曝光点阵的 19 行坐标不同。内置模型在连续 X 上求值，规划阶段的非节点差异可通过动态指令传到曝光结果。比较不同标定时，即使等效离焦和横向波动接近，也应在相同位置复核 CD、EPE。Z5–64 的耦合会进入光学传播，下面的等效量只反映低阶项。

## 轴向虚化、横向波动与实际成像

令 `s` 为缝内样本，`Z2、Z3、Z4` 为该位置和时刻的晶圆侧波前系数（数组下标 1、2、3，单位 nm），包含所选方案的静态和动态修正。下式中 `E` 表示按归一化曝光权重求均值，`std` 表示加权标准差，`R` 对二维位移先去均值再取均方根。所有诊断量均使用未量化的正权样本。

```text
f[s] = NCEz[s] + c["focus"] + pos[s] × c["scan_tilt"]
ΔZ[s] = −f[s]
f_eff[s] = f[s] + 4√3 × Z4[s] / NA²
focus = E(f)                  blur = std(f)
effective_focus = E(f_eff)    effective_blur = std(f_eff)

U[s] = pos[s] × (drift_x, drift_y)
U_eff[s] = U[s] + (2 / NA) × (Z2[s], Z3[s])
R(V) = √E(‖V − E(V)‖²)
motion = R(U)                 effective_motion = R(U_eff)
```

离焦 f 以晶圆靠近物镜为正，ΔZ 沿出射光传播方向为正。`NCEz` 已减去过缝时刻的合成补偿面，单台轨迹图的 `−z_ws`、`−z_rs` 不再加入传播。配置项 `c["focus"]` 是设定离焦，局部结果 `focuses` 保存逐样本的 f，返回的 `focus` 是其加权均值。

正 Z4 会增大等效离焦。若 Z4 在缝内恒定，它只改变均值，`effective_blur` 与 `blur` 相同。恒定的 Z2/Z3 只产生整体平移，`effective_motion` 与 `motion` 相同。波前随样本变化时，等效波动可能增大，也可能因补偿而减小。应先逐样本合并再统计，不能将各项标准差直接相加。

**符号自检**　令 NA = 0.33、NCEz = +20 nm、设定离焦 +10 nm、扫描倾斜为零。样本离焦为 +30 nm，对应 ΔZ = −30 nm。若所有样本的 Z4 分别取恒定的 +0.2、0、−0.2 nm，三次 `effective_focus` 应依次约为 +42.72、+30.00、+17.28 nm。

**传播与诊断分开计算。** 令 k = 2π/λ，q = √(1 − NA²ρ²)。每个样本的离焦与波前相位为 `φ = k f(1 − q) + kW`，其中 f 取实际传播离焦（地图可量化 NCEz），W 已含 Z4。用 `f_eff` 替代 f 同时保留完整波前会重复计入 Z4。同理，无需在外加漂移中再叠加 Z2/Z3 位移。等效波动不能直接解释为图像线宽变化、边缘误差或实际点扩散函数宽度。

- 曝光结果的 `pos` 和当前场内 X 列的 `weights_by_x[column]` 决定时间积分，`weights` 仅为中心列。顶层 `scan_on, scan_count` 不再生成第二套积分点。`field_coeff` 与可选 `arc_delta` 沿缝内 Y 按等宽小区中心线性插值，端部取最近端值。`arc_delta` 输入维度仍为 `(scan_count,13,64)`。
- 方案 0、1 使用公共波前和场差。方案 2～4 的 `etc.wave` 已含静态五镜修正。方案 3、4 再按各点的绝对曝光时刻在本场轨迹节点间线性插值 46 项指令，并通过对应列和样本的灵敏度叠加动态波前。反扫保持缝内空间顺序。关闭输入像差不会自动关闭动态补偿。
- 各光源方向及缝内样本按强度加权，积分后才显影和测量。传播忽略公共活塞。场中心实测栅格偏移不作为缝内运动。每个点使用同一幅局部掩模，地图反映该图形在各采样位置的表现，不能据此还原整片连续图形或真实设备闭环误差。

## 地图复用和误差范围

`scan12c.focus_step` 默认 0.1 nm，须为非负有限数。地图在加入设定离焦及倾斜前，对各正权样本的 NCEz 就近量化。步长为 0 或调用 `local` 时保留原值。量化只影响传播、显影和计量，诊断统计使用原值。精算仍采用同一曝光网格、缝内离散样本及光学模型。

光强和计量缓存限于一次调用，可跨场复用。计量复用要求采样离焦序列和光学状态匹配，动态波前不同的点即使平均离焦相同也可能分别计算。开启 `stochastic_on` 时各点共用配置中的随机种子，不宜把地图当作独立噪声试验。

地图的 `stats` 包含片内点数 `points`、实际显影次数 `unique`、单样本光强缓存未命中次数 `images`、最大离焦偏差 `max_error` 和步长 `step`。缓存淘汰后可能重复计算。`max_error` 不能作为 CD、EPE 或模型总误差上界。需要核对线宽时，可在同一索引比较地图和局部精算结果，并先检查两者的测量有效性。
