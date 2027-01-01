# 版图编辑与 GDS 裁窗

[返回源码导航](../README.md) · [整版编辑与另存测试](../../tests/cad/test_reticle_integration.py)

从[主窗口](../../main.py#L1027)打开编辑器时，`edit(parent, c)` 接收当前配置的副本。确认后，主窗口载入返回的配置。取消则保留原设置。

| 入口 | 编辑或提取的内容 |
| --- | --- |
| [版图 CAD](cad_ui.py#L1238) | 在晶圆侧以 nm 绘制局部图形。矢量图元放在 `layout.shapes`，图片、文字和笔迹共用二值位图 `layout.ink`。确认后 `pattern` 为 `custom`。 |
| [整版导航](reticle.py) | `tile()` 把当前版图做成带倍率的位图实例，按毫米坐标放入 `reticle.blocks`。选定位置后，`extract()` 取出局部位图。 |
| [整版 GDS](reticle_cad.py) | 打开有单元层级的 GDS 文件，选单元、图层和窗口。可以将选区送去曝光，也可以在掩模侧局部编辑后另存整版。 |

局部版图由 [layout.raster()](../imaging/layout.py#L213) 合并矢量和位图，生成曝光掩模。[drc_ui.analyze()](drc_ui.py#L93) 只读检查采样后的线宽、间距、孤岛和边界，结果受网格精度影响。

## 提取曝光窗口和另存整版有何区别

裁窗时，中心坐标用 GDS 本地 nm，边长 `size` 用晶圆侧 nm。例如 `mag=4` 时，256 nm 的曝光窗口对应掩模上 1024 nm。

- **提取曝光窗口**　版图 CAD 中的[「GDS 版图」](gds_ui.py#L129)和[整版选区曝光](reticle_cad.py#L1137)都用 [gds_worker.import_config()](gds_worker.py#L69) 从[层级索引](gds_window.py#L544)提取所选层。裁出的图形展平为矢量或位图，原层级、文字和属性不随之导入。[write_gds()](gds_ui.py#L89) 导出当前视场时只写一个图层。
- **另存整版**　[reticle_worker.Document](reticle_worker.py#L435) 维护原版图和编辑记录。[gds_patch.py](gds_patch.py) 记录单层窗口替换，[gds_save.save_copy()](gds_save.py#L551) 按源文件精度处理命中的引用分支，写入新文件，拒绝覆盖已有文件。

[快速预览](gds_preview_ui.py)和[缩略概览](gds_lod.py)只用于定位。出现[兼容预览](gds_compat.py)提示时，当前文件只能查看，无法编辑、提取曝光窗口或另存。
