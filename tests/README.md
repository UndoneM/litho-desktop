# 选择验证脚本

按[源码运行说明](../README.md#源码运行)准备 Python 3.13、`.deps` 和 `tmp`，在仓库根目录打开 PowerShell。以衍射级次为例，第一条测试命令检查界面切换，第二条核对一维和二维算法。

```powershell
$env:PYTHONPATH = (Resolve-Path .deps).Path
$env:QT_QPA_PLATFORM = "offscreen"
python -B -m unittest tests.imaging.test_order_modes_ui
python -B -m unittest tests.imaging.test_exact_orders tests.imaging.test_grid_orders
```

## 按改动选测试

`ui/` 测[示教与视图恢复](ui/test_guided_tour.py)等公共交互。各业务页面的测试与对应的计算测试放在同一目录。单独运行一个文件时，把仓库相对路径 `tests/imaging/test_process.py` 写成模块名 `tests.imaging.test_process`。

| 改动 | 验证交互 | 验证数据或计算 |
| --- | --- | --- |
| 配置载入、保存与导出 | [主窗口异步读写](ui/test_main_io187.py) | [工程与网页版图导入](core/test_project_io.py)、[结果文件和取消写入](core/test_desktop_io.py) |
| CAD 与整版 GDS | [局部编辑](cad/test_cad_ui.py)、[整版编辑、重开与提取](cad/test_reticle_integration.py) | [GDS 保存与单位](cad/test_gds_save.py)、[版图栅格化](imaging/test_layout.py) |
| 扫焦、选点与大图浏览 | [工艺窗口](ui/test_analysis_ui.py)、[预览与全图切换](ui/test_result_browser.py)、[截面联动](ui/test_viewer_sections.py) | [空中像](imaging/test_optics.py)、[显影与计量](imaging/test_resist.py)、[最佳工况与焦深](imaging/test_process.py) |
| 衍射级次 | [模式切换与选格](imaging/test_order_modes_ui.py)、[全照明点瞳图](imaging/test_all_orders_ui.py) | [一维解析解](imaging/test_exact_orders.py)、[二维分格](imaging/test_grid_orders.py)、[瞳面投射](imaging/test_pupil_orders.py) |
| 光源与掩模优化 | [对照图与迭代明细](optimization/test_optimization_ui.py) | [联合搜索](optimization/test_optimize.py)、[显影复算](optimization/test_replay_resist.py)、[辅助条安全性](optimization/test_sraf_check.py) |
| 轨迹规划与晶圆曝光 | [规划、取消与导出](scanning/test_scan_ui16.py)、[地图与选点](scanning/test_wafer_ui.py) | [轨迹与残差](scanning/test_scan.py)、[晶圆积分与离焦量化](scanning/test_wafer_imaging.py) |
| 镜组回放 | [时间轴联动](scanning/test_mirror_playback.py)、[六镜姿态](scanning/test_mirror_scene.py) | [指令插值和 CSV](scanning/test_mirror_series.py)、[物镜矩阵与补偿](scanning/test_objective_scan.py) |

改动涉及**狭缝光强**时，逐点编辑看[局部光强图](imaging/test_slit_map_ui.py)和[扫描规划控件](scanning/test_scan_profile_ui.py)。核对参数传递看 [test_profile_transport.py](imaging/test_profile_transport.py)，核对按列加权看[轨迹规划](scanning/test_scan_2d_weights.py)和[晶圆积分](scanning/test_wafer_2d_weights.py)。

## 何时扩大验证范围

| 要验证的范围 | 在仓库根目录运行 |
| --- | --- |
| [桌面启动、示教、衍射与扫描页面](../main.py) | `python -B main.py --smoke-test` |
| [从版图、光源编辑到成像与优化的小规模联测](../tools/regression.py) | `python -B -m tools.regression` |
| [主窗口执行计算、切回最佳工况并导出文件](../tools/verify_desktop.py) | `python -B -m tools.verify_desktop` |
| [用独立参考解复核成像精度](../tools/audit_optics.py)，判据见[数值核验](../docs/NUMERICS.md) | `python -B -m tools.audit_optics --strict` |
| [单独测量 4096 × 4096 图像的浏览耗时](ui/test_viewer_speed.py) | `python -B -m tests.ui.test_viewer_speed --bench` |
| 运行全部 `unittest` 用例 | `python -B -m unittest discover -v` |

[原生 GDS 概览测试](cad/test_gds_native_preview.py)需要 Windows 和 `tmp/native/gds_preview.exe`，缺少时会跳过。可先运行[编译脚本](../scripts/build-preview.ps1)。
