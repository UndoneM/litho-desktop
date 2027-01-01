# 从衍射到显影的成像测试

同样是“线条没印出来”，可以按计算顺序缩小排查范围。

1. 用[版图](test_layout.py)和[采样](test_sampling.py)检查输入掩模是否已经丢线。
2. 用[理想线栅](test_exact_orders.py)、[二维级次](test_grid_orders.py)和[瞳面投射](test_pupil_orders.py)核对通光，再看[空中像](test_optics.py)。
3. 图上有光强起伏却量不到线宽时，查[光刻胶与计量](test_resist.py)。最佳剂量、焦面和焦深的判定见[工艺窗口](test_process.py)。

改了狭缝光强，还要看[参数如何传到曝光、优化与扫描](test_profile_transport.py)。

按[测试环境说明](../README.md)准备依赖，在仓库根目录运行这组示例。

```powershell
python -B -m unittest tests.imaging.test_optics tests.imaging.test_resist tests.imaging.test_process
```
