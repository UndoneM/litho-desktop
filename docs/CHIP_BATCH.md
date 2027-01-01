# V2.2 全芯片离线分块批次

在一台电脑上调用 `prepare` 生成任务，在共享目录上启动一个或多个 `work`，最后由一台电脑调用 `merge`。只有合并返回 `status="complete"` 才表示所有块都已通过校验。桌面「全芯片分块」窗口使用同一套[批次接口](../litho/distributed/batch.py)。

**启动前请关闭 `edge_roughness_on` 和 `defect_on`。** 批次会拒绝这两种设置，原因见下文。初次使用建议先在小版图上验证采样、耗时、内存和共享盘写入。

## PowerShell 操作

每台 Windows 电脑使用相同版本的源码、依赖和计算设置。下面使用本仓库开发环境，按实际路径调整仓库、掩模和共享目录。单机可将 `CHIP_FOLDER` 换成本地 G 盘目录。多台电脑应指向同一个可读写目录，各机盘符可以不同。

```powershell
Set-Location 'G:\Zernike-work\LithoDesktop'
$env:PYTHONPATH = (Resolve-Path .deps).Path
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:CHIP_FOLDER = '\\fileserver\litho\die-001'
```

### 1. 在一台电脑生成任务

输入掩模侧 GDSII 文件。示例使用顶层单元 DIE 的 7/2 层。只有一个顶层单元时可省略 `top`。用 `layer=7` 选择第 7 层的全部数据类型，省略图层则取该单元所有图形的并集。

```powershell
$env:CHIP_GDS = 'G:\layouts\die.gds'
@'
import os
from litho.core.config import defaults
from litho.distributed import batch

c = dict(defaults(), mag=4., size=256., n=256, focus=0., dose=40.,
         edge_roughness_on=False, defect_on=False)
result = batch.prepare(os.environ["CHIP_GDS"], os.environ["CHIP_FOLDER"], c,
                       top="DIE", layer=(7, 2), core_nm=512., halo_nm=64.)
print(result)
'@ | python -B -
```

核对 `bounds_nm`、`nx`、`ny`、`total` 和 `pixel_nm`。任务按编号生成，无需预先写入每块的文件。相同 GDS 内容、配置和分块方案可复用已有批次。换版图、换参数或加大 halo 时，请另选一个任务目录。

### 2. 在每台电脑启动 Worker

各机先执行上面的环境设置，再运行下面的命令。传入准备时的目录，保留其下的 `job` 子目录结构。Worker 从快照读取版图和配置，无需访问原始 GDS。

```powershell
python -B -c "import os; from litho.distributed.batch import work; print(work(os.environ['CHIP_FOLDER']))"
```

### 3. 在一台电脑合并

```powershell
python -B -c "import os; from litho.distributed.batch import merge; print(merge(os.environ['CHIP_FOLDER']))"
```

三个函数均返回字典，支持关键字参数 `progress(fraction, message)` 和 `cancel()`。进度介于 0 和 1，表示本次调用的进度。取消回调返回真时抛出 `InterruptedError`，已写完的分块保留。原生 GDS 读取等操作可能要等到下一个检查点才能停止。

## 并发、失败和续算

共享盘须支持跨主机字节锁、目录一致性和同目录原子改名。Windows Worker 使用 `job/batch.lock` 的不同字节领取分块，进程退出或文件句柄关闭后由系统释放锁。不要删除锁文件、编辑快照或通过本地同步副本并发计算。Windows 和 POSIX 的锁实现不同，请勿混用。批次不启动网络服务。

| 返回状态 | 处理方法 |
| --- | --- |
| `ready` | 批次已准备好。检查 `reused` 是否复用了旧任务。 |
| Worker 的 `complete` 或 `pending` | 本轮扫描已结束。`processed` 是本机新增数，`skipped` 是已有块数，`busy` 是扫描时被其他进程占用的块数。等待同伴结束，再合并核验。 |
| `failed` | 每块本轮最多尝试两次。查看 `errors`，解决故障后重新运行 Worker。进程崩溃后也可直接重启。 |
| `busy` | 已有其他进程合并，稍后再试。 |
| `incomplete` | 查看 `missing`、`missing_tiles` 或 `invalid`。合并会隔离检测到的损坏块为 `.bad` 文件。重跑 Worker 补齐，再合并。 |
| 合并的 `complete` | 按返回的 `preview`、`preview_npz`、`summary`、`hotspots_csv` 路径查看结果。 |

## 边界和物理模型

- **坐标和网格**　按所选图形的全局包围盒分块。GDS 坐标先换成掩模侧 nm，再除以 `mag`。核心边长、单侧 halo、离焦量和输出坐标均为晶圆侧 nm。输入 `size/n` 给出最大采样间距，核心像素数向上取整，实际间距为 `core_nm/core_px`。单侧 halo 按实际间距向上取整。示例的计算窗口为 640 × 640 像素，保留 512 × 512 核心。
- **块边界**　所有块以全局包围盒左下角为共同原点，采样点位于像素中心。窗口包含相邻块的真实几何，包围盒外按空掩模处理。先在含 halo 的方窗上成像和显影，再裁掉 halo。末行末列只保留覆盖剩余区域的像素，末格向上取整，中心可能落到包围盒外。空白块也参与计算。
- **接缝复核**　光学传播和光刻胶扩散采用窗口周期边界。有限 halo 只能降低周期回绕的影响。`halo_nm=0` 可运行，但没有邻块上下文。建议在相同格距下增加 halo，对照接缝附近的空中像、开口和 EPE。开启 `stochastic_on` 时，每块单独用批次种子和块号采样，重试可复现，重叠区不共享噪声。
- **曝光条件**　所有块固定使用同一 `focus` 和 `dose`，不逐块寻优。含 halo 的单边网格须为 2–4096 格，并满足光学带宽及启用时的 RCWA 级次要求。每个 Worker 需要能容纳源库、层级索引和单块计算。核心数组压缩前约占每像素 10 字节，规划时另计文件开销和共享盘吞吐。

### 暂不支持的掩模选项

| 开关 | 拒绝原因 |
| --- | --- |
| `edge_roughness_on` | 每个窗口独立生成和定标周期位移场。即使用同一种子，同一段边缘在相邻窗口中的位移也可能不同，产生不连续接缝。 |
| `defect_on` | 缺陷位置相对当前视场中心定义。逐块套用同一位置会在不同块重复放置同一个缺陷。 |

只要开关为真，即使 RMS 或缺陷高度为零，`prepare` 也会在复制 GDS 前拒绝。旧清单启用这些选项时，`work` 和 `merge` 同样抛出 `ValueError`。请关闭相应开关，在新目录重新准备。需要研究这些效应时可使用[单窗口掩模模型](MASK_PHYSICS.md)。

### 动态镀膜

`dynamic_coating=True` 与 `tmm_on=True` 同时开启时，动态六镜处方要求 `mag=4` 且 `NA ≤ 0.33`。启用 `jones_on` 并提供非空实测 `jones_map` 时，实测瞳优先。关闭 `tmm_on` 时不计算六镜镀膜。这两种情况下不触发动态处方的倍率和 NA 限制。

每块使用相同的 `mirror_pose` 和狭缝配置。**分块中心不会自动转换为曝光场坐标。** 关闭 `scan_on` 时使用中心场。开启时，成像器逐个计算正权狭缝位置，按各处清场定标后加权积分。横向场点默认为 0 mm，启用 `slit_map_on` 时由 `slit_column` 选定，为 `(slit_column - 7) × 2` mm。射线超出面形适用半径时，对应 Jones 瞳置零并发出 `PupilDomainWarning`。请查看 Worker 的运行告警，合并摘要不统计这类射线。

## 结果和热点

- `job/source.gds` 和 `job/manifest.json` 保存输入快照和批次清单。`job/tiles/` 下的压缩 NPZ 按左下角起始、先 X 后 Y 的顺序从 0 编号。每块含 `mask`、空中像 `image`、显影响应 `resist`、开口 `binary` 和计量 JSON `stats`。
- `job/merged-*/preview.npz` 保存四通道按全局像素分箱的均值，最长边不超过 1536 像素。数组按 `[y, x]` 索引，行向 +Y 增长。`preview.png` 将 +Y 显示在上方，白色表示显影开口，灰度表示开口占比。
- `summary.json` 汇总最大栅格 EPE、漏印和多印像素、不匹配占比、热点块数。`hotspots.csv` 列出超限块及受窗口限制的块，每块记录一个峰值位置。漏印点到最近目标暗像素中心、多印点到最近目标亮像素中心的距离用于估算 EPE。块内最大值严格超过正的 `epe_limit` 时标为热点，限值为 0 时用 `cd × tolerance`。`limited=True` 表示距离只能给出下界，需扩大窗口复核。热点块数不等于独立缺陷数量。

在已初始化的仓库环境中可运行回归测试。

```powershell
python -B -m unittest tests.distributed.test_batch tests.ui.test_chip_batch tests.imaging.test_dynamic_coating -v
```
