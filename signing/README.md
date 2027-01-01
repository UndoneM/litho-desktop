# Windows 代码签名与验收

[Windows Authenticode](https://github.com/UndoneM/litho-desktop/actions/workflows/windows-sign.yml) 已在 GitHub Actions 中启用。计算光刻研究工具 V2.21 的安装包、主程序和 GDS 预览助手尚未正式签名。当前流程不会自动发布或替换下载文件。另见 [Code signing policy](../CODE_SIGNING.md)。

## 工作流中的脚本

[Windows 构建与签名工作流](../.github/workflows/windows-sign.yml) 按以下阶段调用本目录的脚本。

- **准备文件**　[stage.ps1](stage.ps1) 在 `App` 和 `Setup` 阶段分别检查并暂存应用和安装包。`CheckZip` 核对未签名便携包中的两个程序，`Final` 复核签名和便携包内容并生成 `SHA256SUMS.txt`。
- **请求签名前**　[check_verifier.py](check_verifier.py) 检查验签工具能否正确拒绝未签名的主程序和预览助手。
- **收到签名文件后**　[accept-signed.ps1](accept-signed.ps1) 核对证书、时间戳和产品信息，并调用 [compare_payload.py](compare_payload.py) 比对签名前后的程序内容。同一批文件全部通过后才替换本地构建产物。

## 申请前

- 仓库为 `UndoneM/litho-desktop`，许可证为 MIT。请项目维护者本人核实 [SignPath Foundation 的项目要求](https://signpath.org/terms) 并完成[申请](https://signpath.org/apply)。不要将私钥、令牌或身份证件提交到这个仓库。
- 维护者需要核对构建工作流、依赖的许可证与来源，确认发布审批人和签名策略。使用受保护的发布分支，并按获批服务的要求配置 GitHub 集成。签名服务尚未批准时，不应宣布获得赞助或使用其证书。
- [工作流源码](../.github/workflows/windows-sign.yml) 只接受本仓库 `main` 分支上的手动运行。选择 **Run workflow** 并保持签名选项关闭，可从源码构建主程序、GDS 预览助手和安装包，检查独立启动、产品元数据、验签工具和便携 ZIP 内两份程序的一致性。默认 `sign=false`，不会上传二进制文件、发送签名请求或生成公开下载。

## 获批后的设置

在 GitHub Actions 中将服务提供的 API 令牌作为机密 `SIGNPATH_API_TOKEN` 保存。仓库变量应使用批准后的真实值。

| 仓库变量 | 含义 |
|---|---|
| `SIGNPATH_ORGANIZATION_ID` | SignPath 组织 ID |
| `SIGNPATH_PROJECT` | 项目 slug |
| `SIGNPATH_POLICY` | 含人工批准的正式签名策略 slug |
| `SIGNPATH_APP_CONFIG` | 第一个 ZIP 只允许 `计算光刻研究工具.exe` 和 `_internal/gds_preview.exe`，保留路径 |
| `SIGNPATH_SETUP_CONFIG` | 第二个 ZIP 只允许 `LithoDesktop-Setup-x64.exe` |
| `SIGNPATH_CERT_SHA256` | 从获批服务的独立可信渠道核对的签名证书 SHA-256 指纹，64 个十六进制字符，无空格。换证后重新核对 |

SignPath 应限制到受信的工作流、仓库与分支。上述两个配置必须检查产品名、版本、文件路径和来源，添加 SHA-256 Authenticode 签名及可信时间戳，返回与输入相同的目录结构。云端工作流的目标包括主程序、预览助手及安装程序。它不会单独签署 Inno Setup 在编译中生成的卸载器。

## 发布时

1. 在 Actions 的 Windows Authenticode 中检查所选提交，手动运行并开启 `sign`。第一个审批针对应用程序及 GDS 助手，核实来源和版本后再批准。
2. `accept-signed.ps1` 验证 Windows 信任、时间戳、指定证书、产品名和版本。`compare_payload.py` 验证嵌入签名和 Authenticode 摘要，确保签名后仍对应本次构建的文件。通过检查后才把它们打入安装程序。
3. 核对并批准第二次安装包签名。流程复核签名，检查便携包内两个程序与签名版本逐字节一致，为安装包和 ZIP 生成 SHA-256。两次审批各最多等待 45 分钟。
4. 从该次运行下载 `signed-windows-…`，在干净的 Windows 机器上试装和启动。核对安装后的主程序与预览助手、安装包的发布者和签名状态，确认后再发布新版本。不要用中间的 unsigned 包替换公开下载。

## 本人复核

在 PowerShell 使用 `Get-AuthenticodeSignature -LiteralPath <文件路径>`。查看 `Status`、`SignerCertificate` 和 `TimeStamperCertificate`，并与维护者公布的证书指纹核对。自签名测试副本不符合这里的正式签名验收条件。请勿为通过检查而改变系统根证书或受信任发布者列表。
