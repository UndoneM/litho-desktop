# 扫描曝光与网页的历史差异复核

> **V2.1 离焦注记**　第 1 节所述桌面端从等效离焦中减去 Z4 项的行为仅适用于当时版本。原网页光轴坐标、显示开关和 CSV 列仍按原文解释。 现行约定见[模型手册](HANDBOOK.md#从掩模到空间像)。靠近物镜为正，沿出射光轴的位移 ΔZ = −f，传播相位为 k f(1 − q) + kW，近轴等效离焦为 f_eff = f + 4√3 Z4/NA²。

> **V2.22 时序注记**　桌面端的匀速稳定段默认改为 6 ms。本文实验 C、D 保留历史基准 5 ms，复现时显式设置 `wait=5`。中心单场在历史设置下从 5 ms 扫描到 84 ms，在新默认值下从 6 ms 扫描到 85 ms。多场转场距离也随稳定时间改变，需重新规划总时长。

本文保留 V1.4–V1.5 的原始审查基线。V1.6 已增加四种 ETC、散点直接插值和双网格，更新结果见 [当前实测](AUDIT.md) 与 [轨迹规划](SCAN_API.md)。

本报告比较扫描轨迹、狭缝积分、曝光轨迹补偿（ETC）和晶圆地图。**撤回初审中“网页将晶圆高度符号写反”的判断。** 两端按同一物理位置换算后，零像差算例的离焦一致。后续复核确认了网页动态 ETC 的轨迹不一致，以及两种 CSV 导出使用不同符号约定的问题。

## 审查基线与修复状态

|对象|原审查版本|
|---|---|
|桌面端|LithoDesktop V1.4，Git 标签 `v1.4`，提交 `12b20a8155c65d1689bef20dde99909acc2b76a3`|
|网页端|《光学与机械：从成像基础到计算光刻 · 可视化示教》，Zernike-Pages 的 `site/index.html`，第 12 C 节及关联的双台控制模型|
|网页快照 SHA-256|`78b1e8b55a27aef15a82d35e01796174862681b426f82b1448a3025baa6887ae`|

V1.4 指桌面端版本。网页以文件哈希标识，行尾转换也会改变哈希。“原网页”均指该快照。修复已在独立副本验证，并随桌面 V1.5 的配套网页更新集成。下列基线实验使用网页提交 28d96ad。

|优先级|结论|影响|
|---|---|---|
|P1|动态方案④⑤把求解中的临时高度增量写入轨迹表，曝光仍读取原样条|同一时刻的轨迹、动画和曝光结果无法互相核对，控制参考在段间可能跳变|
|P2|场内 CSV 跟随显示开关，整片 CSV 保留原始光轴符号|相同物理状态可导出相反读数，原列名未标明约定|
|P3|两端高斯权重的舍入精度不同|整片规划统计量有微小差异|

## 1. 高度和离焦的符号复核

### 为什么撤回初审判断

初审把网页的原始光轴位置 `Z₀` 与桌面端的 `focus` 直接按相同数值比较，又把网页内部的 `focus` 当作界面显示的离焦。两步都漏掉了方向换算。

- 本报告统一采用**靠近物镜为正离焦**。晶圆坐标系（WCS）高度向上为正。记晶圆高度减初始基准为 Δh。
- 网页输入“扫焦中心位置 Z₀”沿出射光轴向下为正。桌面端设定 `focus = +10 nm` 对应网页 `Z₀ = −10 nm`。
- 网页 `prepare91.raw` 取 `surface = −Δh`，`sample` 取 `planNCE = Δh − planned`。关闭反馈和其他误差时，内部光轴增量 `dz = −planNCE`。几何残差 NCEz 始终向上为正。
- `local91` 对样本的原始等效离焦 `Z₀ + dz − 4√3·Z4/NA²` 做曝光加权。地图经 `selected91` 换算，配对均值和 `view94` 的残差图也应用离焦开关。原始光轴数值与显示值需分开记录。

忽略转角、反馈和其他误差，晶圆台与掩模台的实体位移均取向上为正，缩小倍率为 M。单个样本的近轴诊断公式为

$$
D_{\text{near}} = \Delta h + z_{\mathrm{WS}} - \frac{z_{\mathrm{RS}}}{M^2} - Z_0 + \frac{4\sqrt{3}}{\mathrm{NA}^2} Z_4 .
$$

例如晶圆表面升高 20 nm，同时晶圆台下移 20 nm，两项相抵。内部合成补偿量不能直接作为晶圆台实体位移。公式中的 Z4 项用于近轴诊断，衍射计算仍使用完整波前。

### 实验 A · 用同一物理位置对照两端

1. 在网页 12 C 选择单场、方案①不补偿、理想运动，关闭刀片、噪声、照度调制及附加误差。NA 设为 0.33，采用零基准，关闭中心预对焦。用多项式 `0,0,20` 构造等高面。若按中心对焦，常量会被扣除。
2. 将波前清零，设定下表的 Z₀。选择完整扫描，在中心点读取离焦 D 和规划 NCEz MA。快速规划不计算成像离焦。第三行改用 `0,0,-20`，第四行恢复正高度并仅加 Z4。
3. 桌面端用下文 Python 示例复核第二行。离线 Edge 实测使用网页 `local91` 与 `selected91`。表中各量均以 nm 计。

|Δh|网页输入 Z₀|Z4|原始 focus|靠近为正的 D|规划 MA|
|---:|---:|---:|---:|---:|---:|
|20|10|0|−10|10|20|
|20|−10|0|−30|30|20|
|−20|10|0|30|−30|−20|
|20|10|0.1|−16.361986|16.361986|20|

第二行与桌面端均得到 **+30 nm**。初审在桌面引擎上比较 +30 和 −10 nm 得到的强度差，只能说明图像对离焦敏感。它不能证明网页高度方向有误。对于非零 Z4，桌面 `effective_focus` 减去 Z4 项，网页靠近为正的 D 加上该项。跨端比较还需核对光程差（OPD）与波前符号，不能据此断言两端成像完全等价。

## 2. 场内和整片 CSV 的符号约定（P2）

网页全站开关由 `sign121` 管理。设 `D(x) = d·x`，位置显示为 `z(x) = d·relative·x`。全新浏览器配置默认 `d = −1`、`relative = +1`，已有设置会从 `optical-sign124` 恢复。“离焦定义”改变 d，“位置同向/反向”只改变 relative。开关不改变物理运动、相位、NCEz、标准差或均方根。

### 实验 B · 不重新计算，切换四种显示组合

保留实验 A 第一行的结果，从“光刻机定义 / 同向”开始，依次点击位置、离焦定义、位置开关。每次导出场内地图与全部采样 CSV，按场号和坐标匹配中心点。下表中的位置示例单独计算 `sign121.z(-10)`，表示向上 10 nm 的位移。其余列对应同一曝光点，单位 nm。

|离焦定义 / 位置关系|位置示例|地图 D|原场内 focus|原整片 focus_nm|本次修复的场内 focus 和整片新增列|
|---|---:|---:|---:|---:|---:|
|光刻机 / 同向|10|10|10|−10|10|
|光刻机 / 反向|−10|10|10|−10|10|
|一般光学 / 反向|10|−10|−10|−10|10|
|一般光学 / 同向|−10|−10|−10|−10|10|

原网页 `maps90` 导出已经转换过的显示行，`save90` 的点击处理函数从原始结果导出。**只有原场内 CSV 的符号随离焦定义改变。** 旧场内文件如果缺少导出时的开关记录，仅凭 `focus` 列名无法可靠还原方向。

|导出项|本次修复及兼容性|
|---|---|
|场内 `maps90-*.csv`|保留 `focus` 列名，按建图时的 d 将显示值换回靠近物镜为正。使用“一般光学定义”导出的旧流程需调整。|
|完整 `exposure-map.csv`|保留旧列及顺序，`focus_nm` 仍沿原始光轴，远离物镜为正。在 `reason` 后追加 `focus_near_positive_nm = −focus_nm`，缺测留空。读取程序应按列名查找，不再假定 `reason` 是末列。|
|快速规划 CSV|不增加成像离焦列。规划与反馈 NCEz 字段的定义不变。|

## 3. 动态 ETC 的临时高度增量（P1）

### 原网页如何产生两套 Z 值

1. `prepare91` 调用 `fit128`，将连续样条保存在 `series.curves`，并在各时刻写出轨迹表。
2. 动态方案④⑤的 `optics94` 在四轮镜片求解中用加权残差估算临时高度增量 `trim`。原网页把它按双台分担比例写回 `a.z`、`a.maskZ` 和动画残差，却没有更新样条。
3. 曝光采样 `sample` 及 Web Worker 仍通过 `power128` 读取原样条。`stage93` 将修改后的段起点和原曲线交给 `exposure106`。控制模型 `plant104` 用段起点加样条增量求位置，导致本段末值与下一段起点可能不一致。

### 实验 C · 在同一时刻比较轨迹表和曝光

下文 Node.js 示例包含零灵敏度隔离实验。单场弓形系数 `bow = 250 nm`，Z₀ = 10 nm，M = 4，双台 Z 各分担 50%，选方案④。将镜片灵敏度置零，保留四轮求解，从而单独观察 `trim`。中心点在 44.5 ms 时高度和两方向力臂均为零，故轨迹表的合成 Z 应等于 `−planNCE`。

原网页轨迹表给出 −9.511708430 nm，曝光采样隐含 −9.567356463 nm，差 **0.055648033 nm**。这是单点差值。下表是整个匀速段内各节点或控制采样的最大绝对差，单位 nm。段末差分别检查两台实体轴再取最大，未折算倍率。

|单场算例|合成 Z 与样条|段末与下一段起点|晶圆 Z 控制参考与样条|
|---|---:|---:|---:|
|④ 零灵敏度隔离|0.912524|7.300189|0.456262|
|②、③ 对照|0|< 2 × 10⁻¹⁴|< 3 × 10⁻¹⁵|
|④ 动态五镜|0.817479|6.539835|0.408740|
|⑤ 动态五镜与变形镜|0.804772|6.438175|0.402386|

复核动态方案时，使用网页自身的 `sensitivity94(columns, o)` 替代零矩阵，方案④⑤分别对应 `o.scheme = '3'` 和 `'4'`。在浏览器开发者工具中进入 `prepare91`，在调用 `optics94` 后检查下列量。控制参考另在 `exposure106` 返回时读取。

- 第 j 个节点令 `u = j / (series.length − 1)`。对比表值 `a.z + a.maskZ / M²` 与同一 u 上两条 `power128` 样条的合成值。
- 对两台分别求相邻表值之差，减去同区间对应样条的增量。取绝对值最大项，即段末不连续量。
- 从六轴结果的 Z 轴 `traces` 读取时间与晶圆参考位置。单场匀速段为 5 至 84 ms，按 `u = (t − 5) / 79` 取晶圆 Z 样条，参考位置由 mm 乘 10⁶ 转成 nm 后比较。

### 本次修复与验证范围

保留四轮镜片求解、镜片指令 `q94` 和求解期间的 `trim`。求解结束后，双台行值沿用 `fit128` 的原样条，动画从残差与平面中撤回临时增量，保留镜片响应。若今后需要把增量作为实际运动指令，必须重新拟合并验证限幅、端点和连续性。

在离线 Edge 单场测试中，本次修复使上表三列依次降至 0、低于 2 × 10⁻¹⁴ nm、低于 3 × 10⁻¹⁵ nm。主线程与独立 Worker 的规划 MA、MSD、离焦和 CD 一致。修复前后的拟合系数、时序、镜片指令和测试点曝光结果一致，六轴仿真中 Z 同步误差序列的最大变化为 2.11 × 10⁻¹⁵ nm。

原曝光采用的运动样条及物理方向保持不变。轨迹表、动画、控制器绝对参考位置和相关导出中的错误读数会改变。以上结果只覆盖指定单场仿真，未验证实际设备或整片闭环稳定性。

## 4. 扫描几何与整片地图

### 实验 D · 比较场序、采样与规划残差

网页 `centers`、`route92` 对应桌面 `scan.centers`、`_field`、`_linker` 和 `route`。两端均以场内最靠近 Y 轴的位置求最长晶圆弦，按弓高加半缝宽外扩。九次 Bézier 转场约束晶圆 X/Y 和掩模 Y。网页 `fit128` 与桌面 `_fit` 用六次样条联合拟合高度和两个方向的斜率，最多十段，每段不超过 4 mm。

下文示例采用倍率 4、动态规划、首场正扫、边缘裁剪、速度 500 mm/s、每场等待 5 ms、前后缓冲各 1 mm、缝宽 2.5 mm、弓高 1 mm。两端得到相同的下表结果。

|布局|总时长（ms）|片内点|反扫场|
|---|---:|---:|---:|
|96 A|14541.129565|20272|48|
|shift|14637.480852|20326|48|
|87|13502.781763|20025|43|

**坐标与点序。** 每场 13 列 × 19 行，列从 −12 到 +12 mm，行从 −Y 到 +Y。96 A 共 23712 格，片外 3440 格。网页另排任务次序，桌面按场、行、列展平。跨端按场中心与晶圆 X/Y 匹配。桌面 `Map.render_data` 翻转图像行，`mousePressEvent` 反转屏幕 Y。面形矩阵的首行对应 +Y。网页 `stage93` 的名义实体台位置取 −X、−Y 和 −M·局部 Y，与弧缝在晶圆上的路径方向相反。

**时序与积分。** 网页 `start` 是稳定段起点，桌面 `Field.start` 是匀速扫描起点。单场分别为 0 和 5 ms，结束均为 84 ms。固定点曝光时刻可按下式复算，长度单位为 mm，速度为 mm/s。

```text
slit_y = sag × (local_x / 13)² + pos × slit / 2
t_ms = scan_start_ms + sign × (local_y − slit_y − entry) × 1000 / speed
```

桌面中心五点按缝内 Y 递增排列，时刻为 46.5、45.5、44.5、43.5、42.5 ms。网页 `local91.time` 只记录中心弧时刻 44.5 ms。将权重设为 1∶3、每区细分三份，两场交替扫描。正反扫相邻时差分别为 −0.833333 和 +0.833333 ms。空间权重始终为前三项各 1/12、后三项各 1/4，反扫时无需再反转权重。

**残差统计。** MA 为单点缝内曝光加权均值，MSD 为对应的加权标准差。对方案②、弓形系数 25 nm、无刀片、照度调制、噪声或反馈的 96 A，分别对片内各点的 MA 和 MSD 取空间均方根。

|实现|MA 的均方根（nm）|MSD 的均方根（nm）|
|---|---:|---:|
|原网页|0.054990036234|0.026867692762|
|桌面 V1.4|0.054990039167|0.026867692544|

网页 `params` 将高斯权重舍入至六位小数，桌面 `illumination` 保留双精度。单场中心用相同全精度权重时，MA 为 −0.042800309 nm，MSD 为 0.023330012 nm，两端差均小于 3 × 10⁻¹⁶ nm。整片表格只比较汇总值。单正权样本的 MSD 在网页为 `null`，桌面为 `NaN`。

桌面另跑了 96 A 平片整片成像。20272 个片内点均有有效量测，光学计算与独立显影各一次，量化误差为零。`wafer_imaging._expose` 先累加强度再显影，地图默认按 0.1 nm 量化残差，`local` 精算。精确比较非平片时设 `focus_step=0`。本次未比较网页整片显影、最近邻路线或网页专有的离线预求解路线。

## 5. 机台数据与控制器的适用范围

|环节|跨端比较时需要核对的内容|
|---|---|
|扫描权重|网页 `params` 可继承权重或由 `light104` 覆盖，`refine92` 平分父区间曝光量。桌面 `machine.parse/apply` 将光强乘驻留时间写入顶层，供 `zernike.fields` 使用。整片 `scan.run` 独立读取 `scan12c`。下例的局部权重为 1/7、6/7，整片仍使用五点高斯。要共用权重，可由 `wafer_inputs.load_slit` 导入 1、6。|
|波前与瞳|桌面 `machine.parse` 将波前换算为 nm，强度瞳转振幅时取平方根。多行绝对波前写入 `field_coeff`，公共项归零。`_profiles` 按规划位置插值并叠加 `arc_delta`。网页按 `wave` 选择数据再缩放、叠加额外项。对照时检查各行各列最终的 Z1 至 Z64。|
|遮挡与剂量|网页 `blade92` 的透光率参与拟合和积分，`local91` 按实际透光调整剂量。桌面使用固定归一权重。对照时关闭四刀片、逐点剂量调制、横向漂移和扫描倾斜。|
|面形与栅格|网页 `scatter100` 使用八近邻距离平方倒数插值，命中测点时返回原值。桌面 XYZ 用全局多项式拟合。3 × 3 测点仅中心为 100 nm 时，中心分别为 100 和 55.555556 nm（二阶拟合）。桌面 `grid_offsets` 仅显示中心偏移，网页 `retGrid/wafGrid` 参与面内误差。|
|地图指标|网页 `blur` 是横向二维运动均方根，对应桌面 `motion` 的类别。桌面 `blur` 是轴向标准差。网页 `focusMSD` 含逐样本 Z4，桌面 `blur` 不含。导出时区分缺测、片外与零值。|

网页 `start128` 仅在完整计算、启用驱动并选择闭环时生成 `response104`。`tracking104` 插值六轴同步误差，`sample` 用 Z 和两个转角修正反馈残差。无响应时 `result128` 留空反馈列。

桌面 V1.4 的 `_linker` 约束名义运动，`_fit` 限制合成面样条系数，`trajectory` 只包含匀速段。桌面规划不包含双台分配、交叉反馈、机械振动或动态物镜求解。`limited=False` 不能证明闭环可行，规划 NCEz 也不能代替反馈值。接口细节见 [扫描规划](SCAN_API.md)、[数据导入](INPUT_API.md) 和 [整片成像](IMAGE_API.md)。

## 6. 可复现的数值实验

### 网页基线 · Node.js

在 Zernike-Pages 根目录运行以下 PowerShell 代码。需要上述原始网页快照和 Node.js，审查使用 Node.js 24.14.1。示例先校验文件，再按函数名提取该快照的计算函数，依次输出布局、单点与整片统计、散点高度、常高输入和实验 C 的隔离结果。浏览器显示开关和 CSV 按实验 A、B 在页面中验证。

```powershell
@'
const fs = require('node:fs')
const crypto = require('node:crypto')
const html = fs.readFileSync('site/index.html', 'utf8')
const hash = crypto.createHash('sha256').update(html).digest('hex')
if (hash !== '78b1e8b55a27aef15a82d35e01796174862681b426f82b1448a3025baa6887ae')
  throw Error('Expected the original audit snapshot')
const names = ['controls127','route92','centers','blade92','scatter100',
               'height93','optics94','fit128','power128','prepare91','local91']
const code = names.map(name => {
  const start = html.indexOf('\nfunction ' + name + '(')
  const end = html.indexOf('\n}', start)
  if (start < 0 || end < 0) throw Error(name)
  return html.slice(start + 1, end + 2)
}).join('\n')
const run=`
const o={extent:'96',route:'dp',speed:500,vmax:1200,aw:50,am:200,jerk:30000,wait:5,pre94:1,post94:1,edge94:'clip',sag:1,slit:2.5,
surfaceOn:'1',model:{bow:25,coeff:[]},scheme:'1',comp:'on',servo:'1',tiltOn:'1',smooth:1.5,limitZ:1e8,angleLimit:1e4,angleY103:1e4,shareZ:50,share:50,limitXY:100,limitY103:100,angleZ103:10,quick128:true}
for(const k of 'freq tau yawM yawW zBias pitchW rollW zMask pitchM rollM'.split(' '))o[k]=0
const columns=Array.from({length:13},()=>({mag:4,na:.33,focus:10,fields:[-.8,-.4,0,.4,.8].map(pos=>({pos,w:Math.exp(-2*pos**2),a:Array(64).fill(0)}))}))
const env={o,columns,cache:new Map()}
for(o.extent of ['96','shift','87']){
 const d=centers(o),r=route92(d,o,4)
 let n=0
 for(const [X,Y] of d)for(let j=-9;j<=9;j++)for(let k=-6;k<=6;k++)n+=Math.hypot(X+2*k,Y+33*j/19)<=150
 console.log(o.extent,r.total,n,r.fields.filter(f=>f.sign<0).length)
}
const job={...route92([[0,0]],o,4).fields[0],id:1,index:6,x:0,y:0,X:0,Y:0}
const center=local91(env,job)
console.log(center.planMA,center.planMSD,center.time)
for(const c of columns)for(const f of c.fields)f.w=+f.w.toFixed(6)
env.cache.clear()
console.log(local91(env,job).planMA,local91(env,job).planMSD)
console.log(scatter100({pts:[-10,-10,0,0,-10,0,-10,0,0,-10,10,0,0,0,100,10,-10,0,0,10,0,10,0,0,10,10,0],count:9},0,0))
o.extent='96'
const dims=centers(o),path=route92(dims,o,4)
let count=0,S=0,B=0
env.cache.clear()
dims.forEach(([cx,cy],i)=>{
 for(let j=-9;j<=9;j++)for(let k=-6;k<=6;k++){
 const x=k*2/13,y=j*2/19,X=cx+13*x,Y=cy+16.5*y
 if(Math.hypot(X,Y)>150)continue
 const v=local91(env,{...path.fields[i],id:i+1,index:(j+9)*13+k+6,x,y,X,Y})
 count++;S+=v.planMA**2;B+=v.planMSD**2
 }
})
console.log(count,Math.sqrt(S/count),Math.sqrt(B/count))
o.model={bow:0,terms:[[0,0]],coeff:[20]};o.comp='off'
console.log(prepare91(env,job).sample(44.5,0,0))
Object.assign(o,{scheme:'3',comp:'on',mirrorGain103:1,rate94:1,dmRate94:1,reg94:1,bias94:Array(30).fill(0),stroke94:100,model:{bow:250,coeff:[]}})
for(const c of columns)for(const f of c.fields)f.g94=Array.from({length:64},()=>Array(30).fill(0))
const p=prepare91(env,job),s=p.series,a=s[(s.length-1)/2]
const z=a.z+a.maskZ/16, nce=p.sample(a.time,0,0).planNCE
console.log(a.time,z,-nce,Math.abs(z+nce))
console.log(Math.max(...s.map((v,j)=>{
  const u=j/(s.length-1)
  return Math.abs(v.z+v.maskZ/16-power128(s.curves.z,u)-power128(s.curves.maskZ,u)/16)
})))
`
new Function(code+'\n'+run)()
'@ | node
```

### 桌面基线 · Python

原审查使用 [v1.4](https://github.com/UndoneM/litho-desktop/tree/v1.4) 和 Python 3.13.12，五个测试模块共 41 项通过。下列命令适用于当前分支。按[源码运行说明](../README.md#源码运行)配置环境后，在仓库根目录运行离屏回归。

```powershell
$env:QT_QPA_PLATFORM='offscreen'
python -B -m unittest tests.scanning.test_scan tests.core.test_machine tests.scanning.test_wafer_inputs tests.scanning.test_wafer_imaging tests.scanning.test_wafer_ui
```

下例复核实验 A、D 及机台数据。当前版本[先规划，再按曝光位置求值](SCAN_API.md#先规划再按曝光位置求值)。`grid="exposure"` 返回 13 × 19 曝光点阵，规划使用 17 × 65 点阵，因此 MA、MSD 与 V1.4 表中的数值有差异。散点算例显式选择二阶拟合。

要复现历史数值，请在 `v1.4` 根目录直接导入 `machine`、`scan` 和 `wafer_imaging`（别名 `wi`），让 `exposure(c)` 返回当时的 `scan.run(c)`，并省略 `xyz_method`。

```powershell
@'
import numpy as np

from litho.core import machine
from litho.scanning import scan, wafer_imaging as wi

def exposure(c):
    return scan.run(c, grid="exposure")

for e in ['96', 'shift', '87']:
    r = exposure(dict(scan12c=dict(extent=e, wait=5)))
    print(np.sqrt(np.nanmean(r['ma']**2)), np.sqrt(np.nanmean(r['msd']**2)))
    print(e, r['total'], r['valid'].sum(), sum(f.sign < 0 for f in r['fields']))

r = exposure(dict(scan12c=dict(extent='single', wait=5)))
print(r['ma'][0, 9, 6], r['msd'][0, 9, 6], r['time'][0, 9, 6])

c = dict(n=128, pattern='H', source='point', focus=10,
         scan12c=dict(extent='single', mode='off', surface='poly', poly='0,0,20', datum='zero'))
v = wi.local(c, exposure(c), 123)
print('near-positive focus (nm)', v['focus'])
assert np.isclose(v['focus'], 30)

weights = machine.parse('scan', '-0.5,1,1\n0.5,3,2', unit='relative')
d = machine.apply(c, {'scan': weights})
print(d['weights'], exposure(d)['weights'])
d['scan12c'] = dict(extent='96', surface='flat')
v = wi.run(d, exposure(d))
print(v['stats'], np.isfinite(v['focus']).sum(), v['valid'].sum())

axis = [-10, 0, 10]
xyz = '\n'.join(f'{x},{y},{100 if x == y == 0 else 0}' for x in axis for y in axis)
q = dict(surface='xyz', xyz_method='fit', degree=2, xyz=xyz)
print(scan.surface(scan.options(dict(scan12c=q)))(0, 0))

q = dict(extent='custom', centers=[[0, 0], [26, 0]], route='alternate', wait=5,
         samples=2, sub=3, profile='custom', weights='1,3')
r = exposure(dict(scan12c=q))
print(r['weights'], np.diff(r['time'][:, 9, 6]))
'@ | python -B -
```
