# Code signing policy

**V2.28 的安装包、主程序和 GDS 预览助手尚未正式签名。** 如需检查下载是否完整，请在 [GitHub Releases](https://github.com/UndoneM/litho-desktop/releases) 找到对应版本的 SHA-256 清单。文件摘要可用于核对下载内容，无法证明发布者身份。请勿为运行本程序而将测试证书加入受信任的根证书列表。

The Windows installer, main executable and GDS preview helper for v2.28 have not been signed with a production certificate. The project has prepared a signing workflow. It does not currently claim a signing certificate or sponsorship.

## 安装与更新 / Installation and updates

- **安装版**　在同一 Windows 账户下运行 V2.28 安装包，向导默认沿用已登记的 V2.27 或 V2.26 安装目录和桌面快捷方式选项。目录名可能仍为 `LithoDesktop-v227` 或 `LithoDesktop-v226`，请在安装前核对路径。安装完成后，从开始菜单的「计算光刻研究工具」启动，查看窗口标题确认版本。
- **便携版（ZIP）**　程序内下载的是安装包，需另行安装。请勿选择便携版解压目录。若已有安装版，向导会默认升级该安装版。要继续使用便携版，请从发布页下载新版 ZIP，解压到新目录并从那里启动。

Run the V2.28 installer under the same Windows account to reuse the registered V2.27 or V2.26 folder and desktop shortcut preference by default. Check the destination before installing. The in-app download installs or upgrades the installed copy. Keep it separate from your portable folder. To stay portable, extract the new ZIP to a new folder and launch it there.

## Build and review

- [UndoneM](https://github.com/UndoneM) maintains this repository. The proposed approval process requires a maintainer to review external contributions, the exact source revision, build scripts and dependencies before approving a release. Signing roles must be confirmed before production use.
- [Windows Authenticode](https://github.com/UndoneM/litho-desktop/actions/workflows/windows-sign.yml) runs only on manual dispatch from `main`. The default build checks the application, installer and portable archive without requesting signatures or publishing files.
- Production signing requires two approvals. First, the maintainer checks the main executable and the project's native GDS preview helper. After these signatures are verified, the installer is built and submitted for separate approval. The workflow checks the product, version, certificate fingerprint, timestamp and executable content against the local build. Third-party DLLs are outside the signing request.
- A signed release must pass installation and launch checks before publication. The portable ZIP contains the same application binaries. The ZIP itself and the automatically generated uninstaller are outside this signing workflow. See the [release checklist](https://github.com/UndoneM/litho-desktop/tree/main/signing) and [third-party notices](https://github.com/UndoneM/litho-desktop/blob/main/THIRD_PARTY.md).

## Privacy policy

计算光刻研究工具 V2.28 在本机处理版图、光学参数、晶圆面形与仿真结果。程序不会自动向维护者发送项目数据、使用统计或崩溃报告。导出的结果可能包含配置、日志、文件路径和程序窗口截图，请在分享前检查。启动失败时，临时目录可能留有 `Litho-error.log`。点击「检查更新」时，程序会向 GitHub 查询最新正式版。选择下载后，程序会从 GitHub 下载安装包，核对大小和 SHA-256，启动安装向导前会再次请求确认。点击帮助中的外部链接会打开浏览器。使用网盘或网络共享目录时，文件由你选择的服务处理。

LithoDesktop v2.28 processes layouts, optical parameters, wafer data and simulation results locally. The application does not automatically send analytics, project files or crash reports to its maintainers. Exports may include settings, logs, file paths and an application window screenshot. Review them before sharing. A startup failure can leave `Litho-error.log` in the system temporary directory. Checking for updates contacts GitHub for the latest stable release. If you choose to download the installer, the application checks its size and SHA-256 digest and asks for confirmation before starting the wizard. External help links open in your browser when clicked. Files saved to network shares or cloud-synced folders are subject to the policies of the storage providers you select.
