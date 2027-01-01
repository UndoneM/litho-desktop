# 编译 GDS 预览助手

从源码运行桌面程序时，若要启用大版图快速概览，或刚修改了 [gds_preview.cpp](../native/gds_preview.cpp)，可单独运行 [build-preview.ps1](build-preview.ps1)。编译需要 Visual Studio Build Tools 的 MSVC x64 工具和 Windows SDK。在仓库根目录打开 PowerShell，运行以下命令。

```powershell
.\scripts\build-preview.ps1
```

脚本从 [installer.iss](../installer.iss) 读取产品名和版本，编译 `tmp/native/gds_preview.exe` 并核对版本信息。

完整打包时，[build.ps1](../build.ps1) 会自动调用此脚本。[LithoDesktop.spec](../LithoDesktop.spec) 要求该助手存在，并将它放入应用的 `_internal` 目录。安装版和免安装版均已包含助手。
