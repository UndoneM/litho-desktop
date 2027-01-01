# 计算光刻工具 · 接口约定

本文保留 V1.96 的基线条件与接口说明。V2.0 新增的精度开关、成像 ETC 和参数示例见[精度与求解](V2_MODELS.md)，物理依据和交叉验证见[算法依据](V2_REFERENCES.md)。

本文用模块短名表示函数。按[源码运行说明](../README.md#源码运行)配置环境后，从仓库根目录导入相应的包。例如，`config.defaults()` 使用 `from litho.core import config`，`scan.run(c)` 使用 `from litho.scanning import scan`。

曝光成像、优化和扫描分别在 [`litho.imaging`](../litho/imaging/)、[`litho.optimization`](../litho/optimization/) 和 [`litho.scanning`](../litho/scanning/)。版图编辑与 GDS 读写见 [`litho.cad`](../litho/cad/)，其他桌面界面见 [`litho.ui`](../litho/ui/)。

## 共享配置与坐标

使用 Python 3.13。完整配置 `c` 为可序列化为 JSON 的字典。桌面默认值见 `config.defaults()`，模块独立调用时的缺省值以各函数实现为准。编辑器 `edit(parent, c)` 返回完整新配置，取消时返回 `None`，不修改传入配置。

图像为 n × n 数组，默认 n = 256，可选 128、256、512、1024、2048。默认边长 `size` 为 256 nm。像素中心坐标为 `(arange(n) - (n-1)/2) * size/n`。掩模振幅用 float64 表示，0 暗、1 亮。H 为水平亮线，V 为竖直亮线。

**V2.1 离焦约定**　晶圆靠近物镜为正离焦 f，沿出射光传播方向的轴向位移 ΔZ = −f。令 k = 2π/λ，q = √(1 − NA²ρ²)，波前光程差为 W。略去公共相位后，传播相位为 `φ = k f(1 − q) + kW`。第四项 Fringe 系数 Z4 即 `coeff[3]`，单位 nm。近轴等效离焦 `f_eff = f + 4√3 Z4/NA²` 用于诊断，传播时保留 f 与完整 W。详见[模型手册](HANDBOOK.md#从掩模到空间像)。

## 曝光成像

**layout.raster**(c) -> np.ndarray (n,n) 透光率0~1振幅。pattern='H'/'V'/'HV'/'dot'/'custom'，cd=20,gap=24,count=3,length=110，HV 坐标约定：H中心(-size/4,0)，V中心(+size/4,0)，H沿X长不超过size*.45，V组总宽不超过size*.46，超限提示；count每组。custom数据键 layout。cad_ui.edit。

**source.samples**(c) -> np.ndarray(N,3) 每行sx,sy,w 归一化瞳坐标，权重和1；source='disk','ring','x','y','quad','quad45','custom','point'，outer=.8,inner=.45,pole=.65,radius=.18,source_count=49,source_points=[[x,y,w],...]，source_ui.edit。

**zernike.wave**(rho,theta,coeff) -> np.ndarray nm，同形数组输入，角度rad, coeff是64项list索引0=Z1，Fringe RMS归一化。zernike.fields(c) -> list[tuple[float,float,list]] 元素(y归一化-1..1,权重归一,coeff)，scan_on=True,scan_count=5,profile='gauss'/'flat'/'trap'/'custom',weights=[],coeff=[0]*64,field_coeff=[]或多行系数，aberration_on=True。wave_ui.edit。

**optics.Optics**(c,mask)；实例.image(focus=0.0) -> np.ndarray 强度；.components(focus=0.0) -> (N,n,n) 每源未乘权重强度,含扫描积分。focus nm向物镜正；wavelength=13.5,na=.33,mag=4,polarization='unpolarized'/'scalar'/'x'/'y',apo_on=True,apo_edge=.95（振幅）,mask3d_on=True,mask_height=60,angle=6,mask_axis='x'/'y',flare_on=True,flare=.03,flare_sigma=60,oob_on=True,oob=.01,jitter=0.6 (nm RMS),另支持pupil_map二维list振幅归一化瞳坐标。用source.samples和zernike.fields/wave。不改变clear field归一。

**resist.develop**(c,image,dose,stochastic=False) -> dict {'latent':二维有效剂量或归一化响应,'resist':二维亮线显影结果0..1,'binary':二维bool}，dose mJ/cm²默认40；blur=2 nm,threshold=12 mJ/cm²,contrast=8,seed=42,resist_on=True,stochastic_on=False。resist.measure(c,mask,developed) -> dict {'H':{...},'V':{...},'all':{...}}，各有cd,ler,lwr,epe (nm),valid(bool),无效可nan；自绘可仅all有效。所有结果可增加指标。

**process.run**(c,mask,progress,cancel) -> dict {'focus':1d array, 'dose':1d array,'images':3d ndarray焦面,n,n,'cd','ler','lwr','epe','passed':各2d焦面,剂量,'best':(焦面index,剂量index),'dof':float nm}。调用optics/resist。focus=0,dose=40,focus_span=80半宽,focus_steps=9,dose_mode='auto'/'fixed'/'range',dose_min=25,dose_max=55,dose_steps=13,tolerance=.1相对,target='both'/'H'/'V'。进度与取消回调见下节。

## 光源与掩模优化

「优化配置」的 `mask_rule` 可取 `regular`（规则锤头，默认）、`strict`（严格矩形）或 `free`（自由探索）。严格矩形保留非矩形主图形，规则锤头可调整局部直边，`free` 跳过三项尺寸检查。主图形最小线宽 `mask_min_width`、最小间距 `mask_min_gap`、辅助条最小宽度 `mask_min_bar` 均以掩模侧 nm 输入，默认分别为 40、32、20。按 `ceil(d / (mag * (size / n)))` 分别换算为像素数。`size` 及设计 CD 仍使用晶圆侧 nm。保存配置时保留原始尺寸，避免加载后重复折算。详见 [模型手册](HANDBOOK.md)。

**optimize.run**(c,mask,progress,cancel) -> dict {'mask':优化后二维振幅,'source_points':list,'history':list[dict],...}，progress(fraction 0..1,中文msg),cancel()返回bool，取消抛InterruptedError；开关smo_on,opc_on,sraf_on在桌面默认配置中均为 True,rounds=3,focus=0,dose=40,target='both'/'H'/'V'。最终成像由主程序重算。使用optics.Optics。

桌面新配置以 `smo_mode=grid`、`smo_seed=uniform`、`smo_steps=60` 起步。可选 `annulus`、`locked`、`legacy` 和映射初值 `preset`。`initial_source_points` 为实际初始点，`source_basis` 保存自由搜索候选坐标。`history` 记录各轮采纳方法与相对目标的面积变化，`sraf` 为单独的辅助层。三种规则均保留被测的离散显影安全约束。

`process.run` 可传 `target_mask` 与 `assist_mask`。存在辅助条时返回 `sraf_peak` 二维峰值比矩阵。新配置 `epe_limit=4` nm，零表示停用额外门槛。固定计量目标由 `layout.replay` 写入 `mask_reference`。导入范围及兼容性见 [工作流](AUDIT_WORKFLOW.md)。

## 整版 GDS 预览

`Document.catalogue()` 返回单元名列表、顶层数、全库层号与数据类型对、DBU（nm）、顶层估算计数字典和读取提示。单顶层跳过估算。提示非空时仅允许浏览，后台拒绝 `edit/commit/history/save/extract`。显示诊断与亚像素标记只用于预览。

## 扫描曝光

`scan_ui.edit` 和 `wafer_ui.edit` 共用扫描设置。先用 `p=scan.run(c)` 完成 17×65 规划与几何、等效离焦诊断。再用 `plan=scan.run(c,grid="exposure",planned=p)` 获取 13×19 曝光点阵供成像调用。带签名的曝光点阵与当前规划参数不符时会拒绝混用。

| 阶段 | 入口 | 接口说明 |
| --- | --- | --- |
| 导入实测数据 | `wafer_inputs` | [格式、模板与单位](INPUT_API.md) |
| 轨迹规划 | `scan.run(c)` | [场序、时间与几何残差](SCAN_API.md) |
| 晶圆曝光 | `wafer_imaging.run(c, plan)`、`wafer_imaging.local(c, plan, index)` | [地图、量化与局部精算](IMAGE_API.md) |
