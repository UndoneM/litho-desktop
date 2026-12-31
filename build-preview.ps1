[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'gds_preview.cpp'
$work = Join-Path $PSScriptRoot 'tmp\native'
$exe = Join-Path $work 'gds_preview.exe'
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "缺少源文件 $source" }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw '未找到安装了 x64 C++ 工具的 Visual Studio Build Tools。' }
$version = (Get-Content -LiteralPath "$vs\VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt" -Raw).Trim()
$vc = "$vs\VC\Tools\MSVC\$version"
$bin = "$vc\bin\Hostx64\x64"
$kits = Get-ItemPropertyValue -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' -Name KitsRoot10
$sdk = Get-ChildItem -LiteralPath "$kits\Lib" -Directory |
    Where-Object {
        $_.Name -like '10.*' -and
        (Test-Path -LiteralPath "$($_.FullName)\um\x64\kernel32.lib") -and
        (Test-Path -LiteralPath "$($_.FullName)\ucrt\x64\libucrt.lib") -and
        (Test-Path -LiteralPath "$kits\Include\$($_.Name)\um\Windows.h")
    } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1 -ExpandProperty Name
if (-not $sdk) { throw '未找到完整的 x64 Windows SDK。' }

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
    & "$bin\cl.exe" /nologo /std:c++17 /O2 /MT /utf-8 /EHsc $source /Fegds_preview.exe /link /SUBSYSTEM:CONSOLE
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw '预览助手编译失败。'
    }
    Write-Host "已生成 $exe"
}
finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
    Pop-Location
}
