[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('App', 'Setup', 'CheckZip', 'Final')][string]$Stage,
    [ValidatePattern('^[0-9a-fA-F]{64}$')][string]$CertificateSha256
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$definition = Get-Content -LiteralPath "$repo\installer.iss" -Raw -Encoding UTF8
if ($definition -notmatch '(?m)^#define Version "(\d+\.\d+)"') { throw 'Missing version from installer.iss' }
$version = $Matches[1]
$product = '计算光刻研究工具'
$app = Join-Path $repo ("dist-v{0}\{1}" -f $version.Replace('.', '').PadRight(3, '0'), $product)
$output = Join-Path (Split-Path -Parent $repo) "$product-$version"
$setup = 'LithoDesktop-Setup-x64.exe'
$portable = 'LithoDesktop-Windows-x64.zip'
$target = Join-Path $repo "tmp\v226\signing-input\$Stage"
if (Test-Path -LiteralPath $target) { throw "Use a clean signing workspace: $target" }
$files = [ordered]@{}
if ($Stage -in 'App', 'CheckZip', 'Final') {
    $files["$product.exe"] = Join-Path $app "$product.exe"
    $files['_internal\gds_preview.exe'] = Join-Path $app '_internal\gds_preview.exe'
}
if ($Stage -in 'Setup', 'Final') { $files[$setup] = Join-Path $output $setup }
foreach ($file in $files.Values) {
    $v = (Get-Item -LiteralPath $file).VersionInfo
    if (([string]$v.ProductName).TrimEnd(' ') -cne $product -or ([string]$v.ProductVersion).TrimEnd(' ') -cne $version) { throw "Wrong product or version: $file" }
    $sig = Get-AuthenticodeSignature -LiteralPath $file
    if ($Stage -eq 'Final') {
        if ($sig.Status -ne 'Valid' -or $sig.SignatureType -ne 'Authenticode' -or !$sig.TimeStamperCertificate -or
            $sig.SignerCertificate.GetCertHashString([Security.Cryptography.HashAlgorithmName]::SHA256) -ne $CertificateSha256) {
            throw "Refusing to stage unverified file: $file"
        }
    } elseif ($sig.Status -ne 'NotSigned') { throw "Expected clean signing input: $file" }
    Write-Host "Checked $file"
}
if ($Stage -in 'CheckZip', 'Final') {
    $zipPath = Join-Path $output $portable
    $zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        foreach ($key in $files.Keys) {
            if ($key -eq $setup) { continue }
            $member = "$product/" + $key.Replace('\', '/')
            $entries = @($zip.Entries | Where-Object { $_.FullName.Replace('\', '/') -eq $member })
            if ($entries.Count -ne 1 -or $entries[0].FullName -cne $member) { throw "Missing or ambiguous archive member: $key" }
            $entry = $entries[0]
            $stream = $entry.Open()
            try { $hash = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash } finally { $stream.Dispose() }
            if ($hash -ne (Get-FileHash -LiteralPath $files[$key]).Hash) { throw "Unexpected archive member: $key" }
        }
    } finally { $zip.Dispose() }
    if ($Stage -eq 'CheckZip') {
        Write-Host 'Portable ZIP matches both unsigned application executables.'
        return
    }
    $files = [ordered]@{ $setup = (Join-Path $output $setup); $portable = $zipPath }
}
foreach ($key in $files.Keys) {
    $dest = Join-Path $target $key
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
    Copy-Item -LiteralPath $files[$key] -Destination $dest
}
if ($Stage -eq 'Final') {
    $files.Keys | ForEach-Object { (Get-FileHash -LiteralPath (Join-Path $target $_)).Hash.ToLowerInvariant() + '  ' + $_ } |
        Set-Content -LiteralPath "$target\SHA256SUMS.txt" -Encoding ascii
}
