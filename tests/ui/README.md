# 公共桌面交互测试

这里检查主窗口以及各功能共用的交互。

- 拖动焦面或剂量后，新旧结果是否错位，缩略预览是否误入导出文件，见[结果浏览](test_result_browser.py)。
- 切换轴向截面和图像选点，见[主窗口截面](test_main_axial.py)与[查看器联动](test_viewer_sections.py)。
- 进入示教、用键盘翻页再退出，见[示教状态恢复](test_guided_tour.py)。

单个功能的控件测试跟着业务模块放置，例如[狭缝光强编辑](../imaging/test_slit_map_ui.py)、[优化对照](../optimization/test_optimization_ui.py)和[晶圆选点](../scanning/test_wafer_ui.py)。

按[测试环境说明](../README.md)准备依赖，在仓库根目录运行这组示例。

```powershell
python -B -m unittest tests.ui.test_guided_tour tests.ui.test_result_browser
```
