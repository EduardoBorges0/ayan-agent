$ErrorActionPreference = 'Stop'

$frameworks = @('Framework64', 'Framework')
$compiler = $frameworks |
    ForEach-Object { Join-Path $env:WINDIR "Microsoft.NET\$_\v4.0.30319\csc.exe" } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
    Select-Object -First 1

if (-not $compiler) {
    throw 'Compilador C# do .NET Framework 4 indisponível.'
}

$source = Join-Path $PSScriptRoot 'desktop\launcher\AyanLauncher.cs'
$outputDir = Join-Path $PSScriptRoot 'dist'
$output = Join-Path $outputDir 'Ayan.exe'
[void][System.IO.Directory]::CreateDirectory($outputDir)

& $compiler /nologo /target:winexe /optimize+ /codepage:65001 /reference:System.Windows.Forms.dll "/out:$output" $source
if ($LASTEXITCODE -ne 0) { throw 'Falha ao gerar o Ayan.exe.' }

Write-Host "Interface desktop: $output"
