# 光源和掩模修正测试

先在[联合优化](test_optimize.py)中找完整算例，再根据优化结果选择专项测试。

- 照明点没有重新分配，检查[自由照明与初始光源](test_joint15.py)。
- 线端锤头、内缩或长边出现不连贯的修改，检查[分段 OPC](test_segment_opc.py)。
- 辅助条附近出现额外显影，先看[辅助图形及周边保护区](test_sraf_check.py)，再对照[显影复算](test_replay_resist.py)。
- 需要确认前后对照图和逐轮记录是否对应同一次计算，检查[结果窗口](test_optimization_ui.py)。

按[测试环境说明](../README.md)准备依赖，在仓库根目录运行这组示例。

```powershell
python -B -m unittest tests.optimization.test_segment_opc tests.optimization.test_sraf_check
```
