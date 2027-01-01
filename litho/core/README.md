# 配置、实测数据与结果文件

[返回源码导航](../README.md) · [配置导入测试](../../tests/core/test_project_io.py)

主窗口和计算模块用字典 `c` 传递参数。要查主面板参数的字段名、单位、默认值或可选范围，先看 [config.py](config.py) 的 `groups`。例如 `size` 是晶圆侧版图边长（nm），`n` 是每边的采样点数。

## 一份配置从哪里来

- **从代码创建**　[defaults()](config.py#L47) 生成默认配置。`validate(c)` 补齐缺项，校验参数并返回新字典。`snapshot(c)` 只负责复制，避免后续编辑影响已经交给计算任务的数据。
- **从 JSON 载入**　[project_io.load_config(path, current)](project_io.py#L170) 识别完整桌面配置和网页 CAD 独立矢量版图。桌面配置整体替换当前设置，支持迁移[旧版字段](project_io.py#L13-L25)，不接受零散参数。网页导入按 `size114` 和 `rects` 更新尺寸和图形，清除原计量目标 `mask_reference`，其余参数沿用 `current`。网页位图层无法导入。
- **从机台数据导入**　[机台数据窗口](../ui/machine_ui.py) 调用 [machine.py](machine.py) 的 `parse()` 从 CSV 或制表符文本读取瞳图、照明、波像差或扫描光强，再用 `apply()` 返回更新后的配置。文本未声明单位时需指定单位。多场波像差与扫描光强同时导入时，场数须一致。

## 保存配置和导出结果有什么区别

[desktop_io.py](desktop_io.py) 的 `load_config()` 调用上述 JSON 读取器。`save_config()` 先写临时文件，成功后替换所选配置。主窗口的[导出结果](../../main.py#L1395)调用 [export_results()](desktop_io.py#L170)，为已完成的曝光新建目录。

其中 `settings.json` 保存运行前的输入，`exposure.json` 用于复算实际曝光。做过优化时，后者带有优化光源、实际掩模和原计量目标。逐点计量看 `window.csv`，掩模、光强和选中点的显影数组看 `arrays.npz`。
