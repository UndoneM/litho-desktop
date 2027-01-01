# The cloud signer returns only the project-owned executables. Never copy its entire directory.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('App', 'Setup')][string]$Stage,
    [Parameter(Mandatory)][string]$SignedDirectory,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$CertificateSha256
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$definition = Get-Content -LiteralPath "$repo\installer.iss" -Raw -Encoding UTF8
if ($definition -notmatch '(?m)^#define Version "(\d+\.\d+)"') { throw 'Cannot determine app version.' }
$version = $Matches[1]
$product = '计算光刻研究工具'
if ($Stage -eq 'App') {
    $root = Join-Path $repo ("dist-v{0}\{1}" -f $version.Replace('.', '').PadRight(3, '0'), $product)
    $names = @("$product.exe", '_internal\gds_preview.exe')
} else {
    $root = Join-Path (Split-Path -Parent $repo) "$product-$version"
    $names = @('LithoDesktop-Setup-x64.exe')
}
$keys = @()
foreach ($name in $names) {
    $candidate = Join-Path $SignedDirectory $name
    $original = Join-Path $root $name
    $item = Get-Item -LiteralPath $candidate
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected link: $name" }
    $sig = Get-AuthenticodeSignature -LiteralPath $candidate
    if ($sig.SignatureType -ne 'Authenticode' -or $sig.Status -ne 'Valid' -or !$sig.TimeStamperCertificate) {
        throw "A trusted and timestamped Authenticode signature is required: $name ($($sig.Status))"
    }
    if ($sig.SignerCertificate.GetCertHashString([Security.Cryptography.HashAlgorithmName]::SHA256) -ne $CertificateSha256) {
        throw "Unexpected publisher certificate: $name"
    }
    if (([string]$item.VersionInfo.ProductName).TrimEnd(' ') -cne $product -or ([string]$item.VersionInfo.ProductVersion).TrimEnd(' ') -cne $version) {
        throw "Unexpected product metadata: $name"
    }
    & python -B "$PSScriptRoot\compare_payload.py" $original $candidate
    if ($LASTEXITCODE -ne 0) { throw "Signature payload verification failed: $name" }
    $keys += (Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash
    Write-Host "Verified $name ($($sig.SignerCertificate.Subject))"
}
# A rejected file must not replace even the first binary in the application directory.
for ($i = 0; $i -lt $names.Count; $i++) {
    $target = Join-Path $root $names[$i]
    Copy-Item -LiteralPath (Join-Path $SignedDirectory $names[$i]) -Destination $target -Force
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $keys[$i]) { throw 'Copy verification failed.' }
}
