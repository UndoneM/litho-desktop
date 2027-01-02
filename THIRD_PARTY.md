# 计算光刻研究工具 V2.26 第三方依赖归属说明

本程序使用下列第三方软件及资源。各组件的著作权、商标及其他权利归相应作者、贡献者和权利人所有。各组件的授权范围、版权声明、免责条款及例外以相应版本的原始许可文件为准。

## 主要组件

| 组件 | 用途 | 许可及归属线索 |
| --- | --- | --- |
| Python | 解释器与标准库 | Python Software Foundation 及贡献者，见 `licenses/Python` |
| NumPy、SciPy | 数组、数值计算、优化和插值 | BSD 类许可，发行包还包含其他数值库和编译器运行库的独立声明 |
| Matplotlib | 图表、曲线及图形输出 | Matplotlib 许可，字体等资源另见 `licenses/resources` |
| h5py、HDF5 | 读取 HDF5 和 MAT 数据 | h5py 的 BSD 类许可及 HDF5 等随附声明 |
| PySide6-Essentials、Shiboken6、Qt 6 | 桌面界面、Python 绑定、窗口与图形插件 | The Qt Company 及其他贡献者，详见下文 |
| pyqtgraph | 交互式绘图 | MIT，CET 色图另附 CC BY 归属说明 |
| gdstk | GDS 版图读写和几何处理 | Boost Software License 1.0 |
| Colorama | 终端颜色兼容 | BSD 类许可 |
| PyInstaller | 可执行文件引导及运行时支持 | 见 `licenses/PyInstaller` 中的许可正文和例外条款 |

可选的 GPU 后端按需加载用户本机安装的 NVIDIA CUDA Toolkit 运行库。cuFFT 用于傅里叶变换，cuBLAS 和 cuSOLVER 用于 RCWA 矩阵乘法与线性方程求解。特征分解在 CPU 上运行。打包脚本不分发 CUDA Toolkit，相关组件的许可与归属见本机安装材料。

## 随附文件与核对范围

- `licenses/INDEX.txt` 列出本次识别的组件、本地版本、文件来源和待核对项。各 Python 发行包按名称分目录存放原始文本。间接依赖以索引为准。
- `licenses/resources` 保留应用内字体、色图等资源的原始相对路径。`licenses/runtime` 收录本地环境可匹配到的原生运行库许可。Microsoft 运行库、Qt 插件与其他二进制组件还需按实际发布文件核对。
- PySide6-Essentials 与 Shiboken6 的本地元数据列出 `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`。随附的 `LicenseRef-Qt-Commercial.txt` 是商业许可提示。各 Qt 模块、插件及内含第三方代码须分别核对。目录中的通用 GNU 许可文本供查阅，不代表已取得商业授权或已完成源码提供等发布事项。
- 版本信息取自构建环境和随包元数据。索引为本地收集记录，无法证明所有二进制文件的来源与许可均已核实。发布前请核对待办项、适用许可、对应源码及修改说明等材料。

## 维护者使用方法

在构建该应用的 Python 环境中，从项目根目录执行 `python -B -m tools.collect_licenses`。脚本只读取本地文件，将本说明及许可文件复制到已有的 `dist-v226/计算光刻研究工具/`。无需联网，不调用打包程序。

请保留同一构建的 `tmp/v226/build/work/LithoDesktop`、`.deps`、`.builddeps` 和 Python 安装环境。重复运行会更新同名文件和索引，保留其他已有文件。每次重新生成应用目录后需重新收集。
