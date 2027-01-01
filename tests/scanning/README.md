# 轨迹、补偿与晶圆地图测试

按数据流排查全片扫描结果。

| 环节 | 先检查什么 |
| --- | --- |
| 面形输入 | [散点插值](test_scatter_surface.py)与[大规模 XYZ 数据](test_scan_dense_xyz.py)分别核对面形和批量计算。 |
| 规划与补偿 | [轨迹与残差](test_scan.py)、[狭缝加权](test_scan_2d_weights.py)、[物镜响应](test_objective_scan.py)检查规划阶段。 |
| 曝光与计量 | [晶圆成像](test_wafer_imaging.py)和[曝光权重](test_wafer_2d_weights.py)检查规划结果怎样参与曝光。 |
| 时序与画面 | [镜组指令](test_mirror_series.py)、[联动回放](test_mirror_playback.py)和[六镜三维图](test_mirror_scene.py)分别验证数据和显示。 |

对比两套地图时，先检查使用了哪套[采样点阵](../../docs/IMAGE_API.md)。

按[测试环境说明](../README.md)准备依赖，在仓库根目录运行这组示例。

```powershell
python -B -m unittest tests.scanning.test_scan_2d_weights tests.scanning.test_wafer_2d_weights
```
