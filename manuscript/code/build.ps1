param([string]$Tectonic = 'tectonic')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$buildDirectory = Join-Path $projectRoot 'verification\build'
New-Item -ItemType Directory -Path $buildDirectory -Force | Out-Null
Push-Location -LiteralPath $projectRoot
try {
    foreach ($document in @('main.tex','supplementary.tex')) {
        & $Tectonic --keep-logs --outdir $buildDirectory $document
        if ($LASTEXITCODE -ne 0) { throw "Compilation failed: $document" }
        $pdfName = [IO.Path]::ChangeExtension($document,'.pdf')
        Copy-Item -LiteralPath (Join-Path $buildDirectory $pdfName) -Destination (Join-Path $projectRoot $pdfName) -Force
    }
} finally { Pop-Location }
