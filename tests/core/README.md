# 配置与文件读写测试

这三组测试分别回答三个问题。

- [机台测量值](test_machine.py)导入后，瞳面方向、单位和场点数是否正确？
- [工程文件](test_project_io.py)重新打开后，哪些参数应恢复，单独导入网页版图时哪些设置应保留？
- [计算结果](test_desktop_io.py)保存到磁盘时，文件是否完整，取消写入时会发生什么？

如果问题只在打开窗口后出现，再看[主窗口异步读写](../ui/test_main_io187.py)。

按[测试环境说明](../README.md)准备依赖，在仓库根目录运行这组示例。

```powershell
python -B -m unittest tests.core.test_machine tests.core.test_project_io tests.core.test_desktop_io
```
