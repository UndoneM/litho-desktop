# 版图裁窗与预览测试

整版 GDS 缩放后看不清，先分清问题出在概览、局部细节还是取样范围。

- [原生概览](test_gds_native_preview.py)检查多顶层、嵌套旋转、阵列和坐标方向。需要先[编译预览程序](../../scripts/README.md)。
- [矩形查询](test_gds_rect_query.py)将旋转阵列的局部查询与展平后的几何结果对照。缩放和平移时的细节见[局部预览](test_gds_lod_detail.py)。
- [整版联测](test_reticle_integration.py)覆盖编辑、另存、重新打开和提取。改动局部图案后可追加[栅格化测试](../imaging/test_layout.py)。

按[测试环境说明](../README.md)准备依赖，在仓库根目录运行这组示例。

```powershell
python -B -m unittest tests.cad.test_gds_rect_query tests.cad.test_reticle_integration
```
