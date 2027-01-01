# 从网页 CAD 到桌面联合优化与复测

> **V2.1 离焦注记**　复算历史优化工况时，先核对焦面中心和逐样本离焦的方向。对称扫焦半幅仍按非负值输入。 现行约定见[模型手册](HANDBOOK.md#从掩模到空间像)。靠近物镜为正，沿出射光轴的位移 ΔZ = −f，传播相位为 k f(1 − q) + kW，近轴等效离焦为 f_eff = f + 4√3 Z4/NA²。

本文说明如何导入网页版图、运行光源与掩模联合优化，以及如何确认回编或重新载入后仍在测量同一个设计。文中的尺寸默认指晶圆侧，掩模制造规则另标单位。

**初审基线为桌面 V1.4**（标签 `v1.4`，提交 `12b20a8155c65d1689bef20dde99909acc2b76a3`）。**修复复核针对标识为 V1.5 的桌面源码**。网页对照版本以 Zernike-Pages 的 `site/index.html` 为准，SHA-256 为 `78B1E8B55A27AEF15A82D35E01796174862681B426F82B1448A3025BAA6887AE`。可按本文列出的函数名定位实现。验证范围包括桌面源码测试、离屏 Qt 和网页计算内核，未覆盖安装包或浏览器全流程自动化。

## V1.5 用户操作

### 1. 导入网页独立矢量版图

在网页 CAD 中选择「保存版图 JSON」，在桌面选择「载入配置」。也可以把以下内容保存为 UTF-8 JSON 文件，直接用来检查导入结果。

```json
{
  "size114": 512,
  "rects": [[0, 0, 24, 136]],
  "raster116": null
}
```

载入后应显示 **自定义版图、边长 512 nm**，中心有一个宽 24 nm、高 136 nm 的矩形。当前网格数、光源、焦面和剂量保持不变。若原先正在固定目标复测，新版图会清除旧的 `mask_reference`。边长变化后请重新核对每格尺寸。

- `Window.open → project_io.load_config → _web_layout` 接收边长 256、512、768、1024 nm，1 至 512 个完整位于边界内的图元。矩形用四个数表示中心 X、中心 Y、宽、高。椭圆或三角形在末尾加 `"ellipse"` 或 `"triangle"`。两端均以中心为原点，Y 向上。
- 导入保留矢量几何。两端的网格位置、边界采样和 FFT 周期存在差异，像素与曝光结果仍可能不同。任何非 null 的位图层、没有边长的裸数组、网页整套曝光配置和优化结果包均不支持直接导入。混合版图请保留原文件，避免丢失位图内容。
- 桌面完整配置会替换当前设置。V1.1–V1.4 旧配置可导入，由 `config.validate` 补齐新参数。旧版 `smo_expand` 开启时迁移为 `legacy`，关闭时迁移为 `locked`，缺失的 `epe_limit` 取 0。未知格式、不完整配置和损坏的参考位图会被拒绝。

### 2. 运行联合优化

1. 在「光源与掩模优化」中选择 SMO（照明权重）、OPC（主图形修正）、SRAF（亚分辨率辅助图形）中的一项或多项，点击「运行联合优化」。只有同时调整照明和掩模时才构成源掩模联合搜索。
2. 选择光源起点。V1.5 默认 `grid` 全瞳方格、`uniform` 均匀起步、60 次光源内迭代。比较页的“优化前”对应搜索实际使用的起始照明。希望从当前照明出发时，可选 `preset` 映射到候选方向，或用 `locked` 限定已有亮点。
3. 检查掩模规则。默认线宽、间距、辅助条宽分别为掩模侧 40、32、20 nm。像素下限为 `ceil(掩模尺寸 × n / 版图边长 / 缩小倍率)`。例如 4×、256 nm、128 格时分别为 5、4、3 格。CAD 的只读检查 `drc_ui.analyze` 使用晶圆侧 nm，另查孤岛、越界和边界净距。
4. 明确验证范围。桌面 `opt_df=0`、`opt_de=0` 默认只检查名义点。要比较网页离焦 ±50 nm、剂量 ±5% 的九工况，桌面填 `opt_df=50`、`opt_de=0.05`。这两个半幅独立于后续扫焦和剂量范围。
5. 查看 `optimization.json` 中各阶段的实际测试数 `tested`、几何淘汰 `rejected_geometry`、辅助区不安全 `rejected_print`、未达收益条件 `no_gain` 与采纳方法 `method`。候选生成阶段也会预筛选，计数不能代表全部可能几何形状。

### 3. 选对回编和复算入口

|目的|操作|核对内容|
|---|---|---|
|只比较照明|点击「只采用优化光源」，再运行曝光|使用优化后的源点，保留当前版图。|
|手改优化掩模|点击「编辑优化版图」，在 CAD 中确认，再「单焦面曝光」或「运行扫焦」|界面提示「固定原目标」。先做一次无修改复测，再改图比较。|
|在新会话复算|导出优化结果，重新载入同批 `exposure.json` 或 `optimized_layout.json`|两者均保存实际掩模、优化源和计量参考。使用相同网格、焦面、剂量及随机开关。|
|从原始输入重跑|载入 `settings.json`，再次优化|恢复该次运行的输入。自由模式的实际起始源可在 `illumination.csv` 核对。|
|把修正图作为新设计|点击「改用当前图为目标」|解除参考锁定，之后可重新优化。原辅助条可能成为新目标的一部分。|

`layout.replay` 将实际开口保存为 `layout.ink`，将原目标、原辅助层和原图案类型分别保存为 `mask_reference.ink`、`.sraf`、`.pattern`。`layout.reference` 取原辅助层与当前开口的交集。`main.calculate` 按实际掩模曝光，以原设计和原图案类型计量，固定目标状态下禁止再次优化。**手工新增或移到原辅助层以外的开口不会自动标记为 SRAF**，应另行检查误印。

复核导出数据时，先核对 `arrays.npz` 的 `goal`、`mask`、`sraf` 和 `images`，再按焦面、剂量对齐 `window.csv` 的 CD、EPE、`passed` 与 `sraf_peak_ratio`。优化前后对照为名义点无噪声结果，曝光页可能显示最佳点或单次随机显影。比较时请关闭随机抽样并选回同一采样点。

## V1.4 初审结论与 V1.5 修复范围

优先级沿用初审。P0 影响输入或比较结果可信度，P1 影响运行和验证范围，P2 涉及交互与交换能力。表中状态描述 V1.5 源码。

|初审项目|V1.4 可观察现象|V1.5 状态和复核入口|
|---|---|---|
|P0 回编及重载|回编把优化后开口当成新目标。单独载入 `exposure.json` 缺少修正掩模，载入 `optimized_layout.json` 缺少原目标。|**已修复**。新导出的优化配置和 `Window.edit_result` 共用 `layout.replay`。旧文件缺失的数据不会自动恢复。|
|P0 文件识别|上面的 512 nm 网页文件会被当作默认 256 nm 的 H+V 图案。|**已修复**。`project_io.load_config` 识别完整桌面配置和独立纯矢量版图，网页文件只更新版图相关项。|
|P1 初始源|扩展搜索能从空源或全暗源起步，但主程序构造对照图时又读取无效原源，抛出 ValueError。|**基线重建已修复**。`main.calculate` 使用 `optimize.run` 返回的 `initial_source_points`。文件导入仅在启用 SMO、`grid` 或 `annulus` 且 `uniform` 时允许空自定义点表。非空全零权重表仍会被导入器拒绝。|
|P1 辅助区安全|后续工艺窗口扫描未按独立辅助层复核。|**已修复到扫描采样点**。`process.run → sraf_check.check_window` 覆盖辅助条及周期一格邻域，峰值比大于 0.90 的采样点不合格。窗口外和采样点之间仍需加密复核。|
|P1 规则搜索|结构化 OPC 从原目标重建，非矩形可能没有候选，分组操作可能撤回前轮修改。|**已扩展**。`mask_rules.structured` 从当前主图增量修改，regular 支持非矩形局部边与直角，strict 保留矩形限制。`assist_rules.proposals` 增加补齐、移动和删除辅助条。仍有候选预算。|
|P2 结果交互|缺少单独采用优化源的入口和独立辅助层导出。|**部分补齐**。`Window.adopt_source`、`illumination.csv` 和 `arrays.npz` 可分别核查源和辅助层。回编使用位图，原矢量对象身份不会还原。|

### 如何复核 V1.4 旧结果

若保留了同一批次的 `arrays.npz` 和 `exposure.json`，可用后者的光源与曝光参数，显式传入前者的实际掩模和原目标。请在当前仓库根目录运行下例，将 `folder` 改为该批文件的导出目录。

```python
import json
from pathlib import Path

import numpy as np

from litho.imaging import process

folder = Path("tmp/export")
cfg = json.loads((folder / "exposure.json").read_text(encoding="utf-8-sig"))
with np.load(folder / "arrays.npz", allow_pickle=False) as data:
    result = process.run(cfg, data["mask"], target_mask=data["goal"])
    np.testing.assert_allclose(result["images"], data["images"])
```

复现历史窗口判定请使用 V1.4 源码。V1.4 数组未单存 SRAF，无法只靠新增像素区分主图修正和辅助条。需要复核辅助区时，应从原配置重新运行并保留 `opt["sraf"]`。

## 两端仍有差异的工作流

### 联合优化如何执行

网页的联合优化入口是 `config73 / read88 / correction78` 组装的 `selected` 任务，由 Worker 执行 `compute73`。`joint78` 负责焦面与剂量搜索。桌面入口为 `Window.start → Worker.run → main.calculate → optimize.run`。两端都逐阶段提出候选、重新曝光并按指标决定是否采纳。

|环节|网页对照版本|桌面 V1.5|
|---|---|---|
|顺序与采样|每轮 **SRAF → 照明 → OPC**。默认计算周期为边长的 1.5 倍，FFT 网格取满足采样要求的 2 的幂，在版图区评分。|每轮 **照明 → OPC → SRAF**。周期网格覆盖版图。HV 可用 `_region` 选择左半 H 或右半 V，仍保留全图误差约束。|
|光源|网页 `fly73` 内的 `candidates`、`solve73` 计算方向响应并投影调权，试六档混合系数，整源复核。可用 `facet77` 处理复眼通量。|`illumination_solve.basis / start / proposals` 提供全瞳、参考环带、均匀或预设起步。受限和旧模式另走 `_source_trial / _expand_trials`。候选池和起始权重需要分别核对。|
|OPC|`opc73` 可设步长、步数、评估预算和最小边。首轮可分割，末轮可由 `serif78` 追加角点和线端补偿，`verify` 用全源验收。|`mask_rules._local / _symmetric` 与 `segment_opc` 用整格移边、中段修正、局部增减及规则锤头。strict 只处理满足条件的实心矩形。free 经 `_edge_trials / _end_trials`，跳过硬几何门槛。与网页可调分割、锤头和角点预算无逐项对应关系。|
|SRAF|`geometry88 / scan88` 可调条宽、长度、两类间隙、条数、预算和峰限。超过 12 个正权方向时，`searchWeights` 近似初筛，辅助候选前 8 组用全源复核。开启辅助条强制九工况。|`assist_rules.proposals / _assist_trials / straight_bars` 结合规则和欠印残差生成候选。规则模式校验主宽、条宽、暗隙和肩部，峰值比上限固定 0.90。默认优化仍只验名义点。|
|采纳判据|`stack / evaluate78 / accepts` 比较多工况平均软阈值损失，稳健或角点模式提高边缘和特定角点权重。名义和最坏错印均不得增加。|`run.evaluate` 以无噪声显影计算目标区平均平方损失，要求损失下降且目标区、全图的名义和最坏错印四项均不升高。窗口另查 CD、EPE 和辅助区。|

两端都不能从损失下降推出每个焦面、剂量都改善，或连续焦深一定增大。桌面 V1.5 新配置的 `epe_limit` 默认 4 nm，旧配置迁移时默认关闭这项额外限制。对比合格率前应统一判据。

### CAD、交互与文件交换

- **几何编辑**。网页 `cad73` 支持吸附、缩放、标尺、画笔、图片和文字。桌面 `Canvas.finish_polygon`、`Editor.array / align / rotate / mirror / undo / redo` 增加多边形、阵列和批量变换。网页有位图时只允许预览或仅优化照明，桌面 `layout.raster` 合并图层后可尝试掩模优化，仍受网格和几何规则限制。
- **规则检查**。桌面 `mask_rules.valid / _geometry / _long_enough` 检查横纵周期连续段及主辅邻接，不能保证任意角度的欧氏净空。网页的图元最小边和辅助条间距也不能替代完整制造规则检查。
- **交换格式**。桌面 `gds_ui.import_config / write_gds` 支持 GDS 图层、数据类型和倍率，`source_ui.Editor.import_file / export` 支持照明 CSV。网页 `save72` 保存整套曝光配置，`render73` 导出含主图、修正图、辅助条和历史的结果包。两种网页文件都与独立 CAD 版图的结构不同，桌面没有完整的双向转换。
- **手改与交互**。网页 `enableHand114` 锁定边长、优化源、原目标和计算网格，用 `handMask114` 预览名义点。桌面固定目标后可单点或扫焦，允许修改参数。改变边长或网格时参考层会按物理尺寸重新采样。桌面 `Window.mark / complete` 允许保留上次结果，面板参数变化后请确认导出的 `settings.json` 属于预期运行。

## 可复现实验

### A. 桌面无修改回编

从对应版本的 `config.defaults()` 开始。用 `numpy` 创建 128 × 128 零数组 `a`，设 `a[30:98, 58:70] = 1`，以 `layout={"ink": layout.pack_ink(a, 256)}` 输入。设 `n=128`、`size=256`、`pattern="custom"`、三项全开、`rounds=2`、`focus=0`、`focus_span=0`、`focus_steps=1`、`dose_mode="fixed"`、`dose=40`。分别使用 `mask_rule="regular"` 和 `"free"`。V1.5 本次对照另设 `smo_mode="legacy"`、`epe_limit=0`。

运行联合优化。V1.4 通过「编辑优化版图」原样确认后单焦面曝光。V1.5 用 `layout.replay` 生成配置，经 JSON 序列化和反序列化后调用 `main.calculate` 的 `single` 模式。对同一显影二值图，分别取优化记录和复测记录中的目标。每格 4 nm²，错印面积为 `4 * np.count_nonzero(binary != goal)`。

|版本与规则|辅助像素|目标变化像素|优化时错印 nm²|复测时错印 nm²|名义光强最大绝对差|
|---|---:|---:|---:|---:|---:|
|V1.4 regular|114|234|192|1096|0|
|V1.4 free|194|278|128|1240|0|
|V1.5 regular|225|0|172|172|0|
|V1.5 free|194|0|128|128|0|

验收重点是**同一次运行在无修改回载前后的目标、掩模、光源和曝光图一致**。不同版本的候选生成已改变，跨版本错印值不必相同。V1.4 单独载入旧 `exposure.json` 时，以上两例相对修正图的光强最大绝对差分别约为 0.194183 和 0.158703。

### B. 桌面窗口安全与初始光源

- **窗口复测**。参照 [`FreeIllumination.test_manual_replay_and_safety_map`](../tests/optimization/test_joint15.py)，使用默认 HV、128 格、3 轮、关闭 SMO、名义剂量 60 mJ/cm²，焦面 3 点，剂量范围 40–200 mJ/cm² 取 3 点。导出再载入，逐项对比 mask、goal、sraf、images、CD、EPE、passed 和峰值比。峰值比大于 0.90 的点应全部不合格。
- **初始光源**。V1.4 用实验 A 的版图，仅开 SMO，扩展方向、1 轮，自定义点表分别为 `[]` 和 `[[0,0,0],[0.5,0,0]]`，可复现基线重建失败。V1.5 的 `test_independent_and_dark_start` 通过计算接口比较轴上点、空点表和全暗点表的均匀自由起步结果。文件入口的限制由 [[`test_project_io.py`](../tests/core/test_project_io.py)](../tests/core/test_project_io.py) 单独覆盖。

### C. 网页计算内核

在网页 `compute73` 中使用 `mode="selected"`，边长 256 nm、`grid77=256`、默认周期 384 nm，中心矩形 24 × 136 nm。标量、单场、无像差，波长 13.5 nm、NA 0.33、焦面 0、剂量 40、阈值 12、扩散 2 nm。瞳边振幅 100%，关闭杂散光、带外光、漂移、振动和掩模阴影。源点为 `[[0,0,1],[0.65,0,0]]`，极点半径 0。

三项全开一轮，`df=50`、`de=5`。辅助条宽 4 nm、主图间隙 12 nm、长度 48 nm、条间距 6 nm、组预算 8、最多 2 条、峰限 0.9。OPC 两步，步长 2 nm，预算 16，最小边 2 nm，不分割、不加角点。

初审实测评估 8 组，采纳 2 条，峰值比约 0.219634，权重保持 `[1,0]`。名义错印从 274.5 降至 189 nm²，最坏错印从 387 降至 301.5 nm²。用返回的掩模和正权源按 `handMask114` 预览，名义错印仍为 189 nm²，曝光数组逐值一致。收益来自辅助条。此例与实验 A 的周期、光源和响应模型不同，不宜据此比较两端优劣。

### 运行桌面回归测试

安装项目依赖后，在仓库根目录运行以下命令。无图形界面时可设置环境变量 `QT_QPA_PLATFORM=offscreen`。

```bash
python -B -m unittest tests.core.test_project_io tests.optimization.test_joint15 tests.optimization.test_assist15 tests.optimization.test_opc15 tests.optimization.test_sraf_check
```

V1.5 复核时，上述专项测试共通过 34 项。下面是 V1.4 初审所用模块在当前分支的入口。若要复现初审的 95 项测试，请在 [v1.4](https://github.com/UndoneM/litho-desktop/tree/v1.4) 根目录运行，去掉各模块名的 `tests.分组名.` 前缀。

```bash
python -B -m unittest tests.cad.test_cad_ui tests.imaging.test_layout tests.cad.test_drc_ui tests.cad.test_gds_ui tests.optimization.test_optimize tests.optimization.test_rules14 tests.optimization.test_optimization_ui tests.imaging.test_source tests.imaging.test_process
```
