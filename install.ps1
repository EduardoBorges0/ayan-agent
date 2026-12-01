[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$MinPython = [version]'3.11'

function Find-Python {
    $ErrorActionPreference = 'Continue'
    $candidates = @(
        @{ Exe = 'py'; Args = @('-3') },
        @{ Exe = 'python'; Args = @() }
    )
    foreach ($candidate in $candidates) {
        if (-not (Get-Command $candidate.Exe -ErrorAction SilentlyContinue)) { continue }
        $pyArgs = $candidate.Args
        $version = & $candidate.Exe @pyArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $version -and ([version]$version -ge $MinPython)) {
            return $candidate
        }
    }
    return $null
}

function Install-Ayan {
    $root = $PSScriptRoot
    Write-Host "A instalar o backend do Ayan em $root"

    $python = Find-Python
    if (-not $python) {
        throw "Não encontrei o Python $MinPython ou superior. Instala-o a partir de https://www.python.org/downloads/ e volta a correr este instalador."
    }

    $venvPython = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path $venvPython)) {
        Write-Host 'A criar o ambiente Python (.venv)...'
        $pyArgs = $python.Args
        & $python.Exe @pyArgs -m venv (Join-Path $root '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Falha ao criar o .venv.' }
    }

    Write-Host 'A instalar as dependências...'
    & $venvPython -m pip install --quiet --disable-pip-version-check -r (Join-Path $root 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Falha ao instalar as dependências.' }

    Write-Host 'A arrancar o servidor em http://127.0.0.1:8000 (Ctrl+C para parar).'
    Write-Host 'O servidor exige AYAN_API_TOKEN (mínimo 32 caracteres) no .env ou no ambiente.'
    Push-Location $root
    try {
        & $venvPython -m uvicorn app_router:app --host 127.0.0.1 --port 8000
        if ($LASTEXITCODE -ne 0) { throw 'O servidor terminou com erro.' }
    }
    finally {
        Pop-Location
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    Install-Ayan
}
