# 在 Windows PowerShell 中运行 .\build.ps1。重复构建会替换 dist-v223 下的同名应用目录。
[CmdletBinding()]
param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'tmp\v223\build'
$tools = Join-Path $PSScriptRoot '.builddeps'
$deps = Join-Path $PSScriptRoot '.deps'
$settings = @{
    TEMP = $work
    TMP = $work
    TMPDIR = $work
    PYINSTALLER_CONFIG_DIR = "$work\pyinstaller"
    MPLCONFIGDIR = "$work\matplotlib"
    PYTHONPATH = "$deps;$tools"
    PYTHONNOUSERSITE = '1'
    PYTHONDONTWRITEBYTECODE = '1'
    QT_QPA_PLATFORM = 'offscreen'
    QT_API = 'pyside6'
    PYQTGRAPH_QT_LIB = 'PySide6'
}

$previous = @{}
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($file in 'main.py', 'LithoDesktop.spec', '.deps\PySide6', '.deps\pyqtgraph') {
        if (-not (Test-Path -LiteralPath $file)) { throw "缺少打包所需的文件或目录 $file" }
    }
    New-Item -ItemType Directory -Path $work -Force | Out-Null
    foreach ($key in $settings.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }

    & $Python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else 1)"
    if ($LASTEXITCODE -ne 0) { throw '请用 -Python 指定现有的 Python 3.13 解释器。' }

    if (-not (Test-Path -LiteralPath "$tools\PyInstaller\__main__.py")) {
        & $Python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: `
            --target $tools 'PyInstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.11'
        if ($LASTEXITCODE -ne 0) { throw '安装本地打包依赖失败。' }
    }

    & $Python -c "import PyInstaller, PySide6.QtWidgets, pyqtgraph, numpy, scipy, h5py, gdstk, matplotlib.backends.backend_qtagg"
    if ($LASTEXITCODE -ne 0) { throw '打包依赖或应用依赖无法导入。' }

    & $Python -B .\package_release.py --check
    if ($LASTEXITCODE -ne 0) { throw '发布输入检查失败。' }
    & "$PSScriptRoot\scripts\build-preview.ps1" -ReleaseBuild
    # 仅在收集动态库时隔离 PATH，避免其他应用的同名 DLL 混入安装包。
    $pythonExe = (Get-Command -Name $Python -CommandType Application | Select-Object -First 1).Source
    $pythonDir = Split-Path -Parent $pythonExe
    $baseDir = (& $pythonExe -c 'import sys; print(sys.base_prefix)').Trim()
    $originalPath = $env:Path
    try {
        $env:Path = "$pythonDir;$baseDir;$baseDir\Library\bin;$deps\PySide6;$deps\shiboken6;$env:SystemRoot\System32;$env:SystemRoot;$PSHOME"
        & $pythonExe -m PyInstaller --clean --noconfirm --workpath "$work\work" `
            --distpath "$PSScriptRoot\dist-v223" LithoDesktop.spec
    }
    finally { $env:Path = $originalPath }
    $exe = Join-Path $PSScriptRoot 'dist-v223\计算光刻研究工具\计算光刻研究工具.exe'
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw '构建失败，请查看上方 PyInstaller 日志。'
    }

    # 从独立的工作目录启动，避免误用开发机的 Python、Qt 插件或项目文件。
    $testDir = New-Item -ItemType Directory -Path "$work\smoke" -Force
    $errorLog = Join-Path $testDir.FullName 'Litho-error.log'
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $exe
    $start.Arguments = '--smoke-test'
    $start.WorkingDirectory = $testDir.FullName
    $start.UseShellExecute = $false
    $start.WindowStyle = 'Hidden'
    $envMap = $start.EnvironmentVariables
    foreach ($key in @($envMap.Keys)) {
        if ($key -match '^(PYTHON|PYQTGRAPH|CONDA|VIRTUAL_ENV|QT_|MPL|_PYI)') {
            $envMap.Remove($key)
        }
    }
    $envMap['TEMP'] = $testDir.FullName
    $envMap['TMP'] = $testDir.FullName
    $envMap['TMPDIR'] = $testDir.FullName
    $envMap['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    $envMap['QT_QPA_PLATFORM'] = 'offscreen'
    $envMap['APPDATA'] = $testDir.FullName
    $envMap['LOCALAPPDATA'] = $testDir.FullName
    $started = Get-Date
    $test = [Diagnostics.Process]::Start($start)
    try {
        if (-not $test.WaitForExit(120000)) {
            $test.Kill()
            throw '独立启动测试超时。'
        }
        if ($test.ExitCode -ne 0) { throw "独立启动测试失败，退出码 $($test.ExitCode)" }
    }
    catch {
        if ((Test-Path -LiteralPath $errorLog) -and (Get-Item -LiteralPath $errorLog).LastWriteTime -ge $started) {
            Get-Content -LiteralPath $errorLog -Encoding UTF8 | Write-Host
        }
        throw
    }
    finally { $test.Dispose() }
    & $Python -B .\package_release.py --prepare
    if ($LASTEXITCODE -ne 0) { throw '准备示例、文档和许可证失败。' }
    Write-Host "独立启动测试通过，已生成 $exe"
}
finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
    Pop-Location
}
