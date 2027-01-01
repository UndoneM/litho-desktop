# 桌面界面

[曝光成像](imaging/README.md) · [光源与掩模优化](optimization/README.md) · [扫描曝光](scanning/README.md) · [选择验证脚本](../../tests/README.md)

主窗口在 [main.py](../../main.py)。改参数控件看 [Settings](../../main.py#L227)，查按钮打开哪个编辑器看 [Window.editor()](../../main.py#L1027) 和 `_EDITOR_MODULES`。单焦面曝光、扫焦和优化由 [Worker.run()](../../main.py#L191) 调用 `calculate()`，再由 [Window.present()](../../main.py#L1211) 显示结果。扫描任务由两个扫描子页分别启动。

| 要查的问题 | 从哪里看 |
| --- | --- |
| 图像缩放、十字线或截面选点 | [viewer.py](viewer.py) 处理图像和剖面联动。单焦面曝光后补算轴向截面看 [axial_stack()](../../main.py#L137)。 |
| 拖动焦面或剂量滑块时大图未刷新 | [result_browser.py](result_browser.py) 的 `preview()` 生成缩略预览，`full_frame()` 取全分辨率结果。计量和导出不使用缩略图。 |
| 工艺窗口选点、曲线或导出 | [analysis_ui.py](analysis_ui.py) 处理图上选点和 PNG/SVG 导出。最佳工况与焦深判定看 [process.py](../imaging/process.py)。 |
| 打开工程、保存配置或导出整组结果 | [FileTask](../../main.py#L160) 在后台调用 [desktop_io.py](../core/desktop_io.py)。配置和网页 CAD 矢量版图的读取规则见 [project_io.py](../core/project_io.py)。 |
| 导入机台数据 | [machine_ui.py](machine_ui.py) 预览实测数据，[machine.py](../core/machine.py) 解析单位并应用数据。 |
| 编辑局部版图或整版掩模 | 局部版图编辑见 [cad_ui.py](../cad/cad_ui.py)，整版 GDS 见 [reticle_cad.py](../cad/reticle_cad.py)。 |
| 改术语提示、标题栏或窗口缩放行为 | [ui_terms.py](ui_terms.py) 存放术语释义，[window_chrome.py](window_chrome.py) 处理系统标题栏和窗口边缘命中检测。 |

示教的高亮、翻页和退出恢复由 [guided_tour.py](guided_tour.py) 控制。改步骤文字或指向的控件，分别看 [tour_imaging.py](tour_imaging.py)、[tour_optimization.py](tour_optimization.py) 和 [tour_scan.py](tour_scan.py)。用 [test_guided_tour.py](../../tests/ui/test_guided_tour.py) 检查翻页和退出后视图是否恢复。
