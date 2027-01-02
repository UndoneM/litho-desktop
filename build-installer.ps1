# 运行 .\build-installer.ps1 只打包当前 dist-v227。更新应用请先运行 .\build.ps1。
[CmdletBinding()]
param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'tmp\v227\installer'
$app = Join-Path $PSScriptRoot 'dist-v227\计算光刻研究工具\计算光刻研究工具.exe'
$scriptFile = Join-Path $PSScriptRoot 'installer.iss'
$package = Join-Path $work 'innosetup-7.1.1-x64.exe'
$url = 'https://github.com/jrsoftware/issrc/releases/download/is-7_1_1/innosetup-7.1.1-x64.exe'
$expected = '8A5A6711C3766A6E5FB74F280BA0E3551E719CE94538D901FDBD1F8F9920B3F0'

function Assert-LithoReleaseVersion([string]$File) {
    $info = (Get-Item -LiteralPath $File).VersionInfo
    if (([string]$info.ProductName).TrimEnd(' ') -cne '计算光刻研究工具' -or
        ([string]$info.ProductVersion).TrimEnd(' ') -cne '2.27') {
        throw "产品名称或版本与 V2.27 不一致：$File"
    }
}

Assert-LithoReleaseVersion $app
Assert-LithoReleaseVersion (Join-Path (Split-Path -Parent $app) '_internal\gds_preview.exe')
New-Item -ItemType Directory -Path $work -Force | Out-Null
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
$oldTmpDir = $env:TMPDIR
try {
    $env:TEMP = $env:TMP = $env:TMPDIR = $work
    & $Python -B "$PSScriptRoot\package_release.py" --verify
    if ($LASTEXITCODE -ne 0) { throw "发布目录检查失败，请先运行 build.ps1。" }
    if (-not (Test-Path -LiteralPath $package -PathType Leaf)) {
        & curl.exe --fail --location --silent --show-error --proto '=https' --retry 2 --output "$package.part" $url
        if ($LASTEXITCODE -ne 0) { throw '下载 Inno Setup 失败。' }
        Move-Item -LiteralPath "$package.part" -Destination $package
    }

    # 每次都核验缓存，再从已验证的官方包展开便携编译器。
    if ((Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash -ne $expected) {
        throw "Inno Setup SHA256 不匹配，请检查缓存 $package"
    }
    $sig = Get-AuthenticodeSignature -LiteralPath $package
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.GetNameInfo('SimpleName', $false) -ne 'Pyrsys B.V.') {
        throw "Inno Setup 签名或发布者验证失败 $($sig.Status)"
    }
    $compilerDir = Join-Path $work 'InnoSetup-7.1.1'
    $options = '/PORTABLE=1 /CURRENTUSER /NOICONS /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="{0}"' -f $compilerDir
    $proc = Start-Process -FilePath $package -ArgumentList $options -WorkingDirectory $work -WindowStyle Hidden -Wait -PassThru
    if ($proc.ExitCode -ne 0) { throw "展开编译器失败，退出码 $($proc.ExitCode)" }

    $log = Join-Path $work 'compile.log'
    & "$compilerDir\ISCC.exe" -ni $scriptFile > $log
    if ($LASTEXITCODE -ne 0) { throw "安装包编译失败，详见 $log" }
    Assert-LithoReleaseVersion (Join-Path $PSScriptRoot '..\计算光刻研究工具-2.27\LithoDesktop-Setup-x64.exe')
    Get-Content -LiteralPath $log -Tail 3
}
finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    $env:TMPDIR = $oldTmpDir
}
