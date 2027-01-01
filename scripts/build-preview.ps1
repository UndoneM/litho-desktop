[CmdletBinding()]
param([switch]$ReleaseBuild)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'native\gds_preview.cpp'
$work = Join-Path $root 'tmp\native'
if ($ReleaseBuild) { $work = Join-Path $root 'tmp\v210\native' }
$exe = Join-Path $work 'gds_preview.exe'
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "缺少源文件 $source" }

# 从安装程序读取同一份产品标识，避免资源依赖构建机的语言和代码页。
$installer = Get-Content -LiteralPath "$root\installer.iss" -Raw -Encoding UTF8
if ($installer -notmatch '(?m)^#define\s+Product\s+"([^"]+)"') { throw 'installer.iss 缺少 Product 定义。' }
$product = $Matches[1]
if ($installer -notmatch '(?m)^#define\s+Version\s+"([0-9]+\.[0-9]+)"') { throw 'installer.iss 缺少有效的 Version 定义。' }
$productVersion = $Matches[1]
$fixedVersion = "$productVersion.0.0".Replace('.', ',')

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) { throw "未找到 Visual Studio 安装检测工具 $vswhere" }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw '未找到安装了 x64 C++ 工具的 Visual Studio Build Tools。' }
$version = (Get-Content -LiteralPath "$vs\VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt" -Raw).Trim()
$vc = "$vs\VC\Tools\MSVC\$version"
$bin = "$vc\bin\Hostx64\x64"
foreach ($tool in 'cl.exe', 'link.exe', 'cvtres.exe') {
    if (-not (Test-Path -LiteralPath "$bin\$tool" -PathType Leaf)) { throw "缺少 MSVC x64 工具 $bin\$tool" }
}
$kits = Get-ItemPropertyValue -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' -Name KitsRoot10
$sdk = Get-ChildItem -LiteralPath "$kits\Lib" -Directory |
    Where-Object {
        $_.Name -like '10.*' -and
        (Test-Path -LiteralPath "$($_.FullName)\um\x64\kernel32.lib") -and
        (Test-Path -LiteralPath "$($_.FullName)\ucrt\x64\libucrt.lib") -and
        (Test-Path -LiteralPath "$kits\Include\$($_.Name)\um\Windows.h") -and
        (Test-Path -LiteralPath "$kits\Include\$($_.Name)\um\verrsrc.h") -and
        (Test-Path -LiteralPath "$kits\bin\$($_.Name)\x64\rc.exe" -PathType Leaf) -and
        (Test-Path -LiteralPath "$kits\bin\$($_.Name)\x64\rcdll.dll" -PathType Leaf)
    } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1 -ExpandProperty Name
if (-not $sdk) { throw '未找到包含 x64 库、头文件和资源编译器 (rc.exe、rcdll.dll) 的 Windows SDK。' }
$rc = "$kits\bin\$sdk\x64\rc.exe"

$include = "$kits\Include\$sdk"
$settings = @{
    TEMP = $work
    TMP = $work
    TMPDIR = $work
    PATH = "$bin;$env:PATH"
    INCLUDE = "$vc\include;$include\ucrt;$include\shared;$include\um;$include\winrt"
    LIB = "$vc\lib\x64;$kits\Lib\$sdk\ucrt\x64;$kits\Lib\$sdk\um\x64"
}
$previous = @{}
New-Item -ItemType Directory -Path $work -Force | Out-Null
Push-Location -LiteralPath $work
try {
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    # UTF-16LE（带 BOM）可让 rc.exe 在非中文 Windows 上保留中文字符串。
    @"
#include <verrsrc.h>
LANGUAGE 0x04, 0x02
VS_VERSION_INFO VERSIONINFO
FILEVERSION $fixedVersion
PRODUCTVERSION $fixedVersion
FILEFLAGSMASK VS_FFI_FILEFLAGSMASK
FILEOS VOS_NT_WINDOWS32
FILETYPE VFT_APP
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "080404B0"
        BEGIN
            VALUE "FileDescription", "$product GDS 概览助手"
            VALUE "FileVersion", "$productVersion.0.0"
            VALUE "InternalName", "gds_preview"
            VALUE "OriginalFilename", "gds_preview.exe"
            VALUE "ProductName", "$product"
            VALUE "ProductVersion", "$productVersion"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0804, 1200
    END
END
"@ | Set-Content -LiteralPath 'gds_preview.rc' -Encoding Unicode
    & $rc /nologo /fo gds_preview.res gds_preview.rc
    if ($LASTEXITCODE -ne 0) { throw '预览助手版本资源编译失败。' }
    & "$bin\cl.exe" /nologo /std:c++17 /O2 /MT /utf-8 /EHsc $source gds_preview.res /Fegds_preview.exe /link /SUBSYSTEM:CONSOLE
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw '预览助手编译失败。'
    }
    $info = [Diagnostics.FileVersionInfo]::GetVersionInfo($exe)
    if ($info.ProductName -cne $product -or $info.ProductVersion -cne $productVersion) {
        throw "预览助手的产品名称或版本与 installer.iss 不一致：$exe"
    }
    Write-Host "已生成 $exe"
}
finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
    Pop-Location
}
