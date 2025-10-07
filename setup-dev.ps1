<#
  ATWII Portfolio - One-command developer setup (PowerShell)
  Usage:  powershell -ExecutionPolicy Bypass -File .\setup-dev.ps1
  Flags:  -SkipClient  -SkipPhp  -SkipPython
#>

param(
  [switch]$SkipClient,
  [switch]$SkipPhp,
  [switch]$SkipPython
)

function Write-Info($msg){ Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-OK($msg){ Write-Host "✔ $msg" -ForegroundColor Green }
function Write-Warn($msg){ Write-Host "! $msg" -ForegroundColor Yellow }
function Write-Err($msg){ Write-Host "✖ $msg" -ForegroundColor Red }

function Test-Cmd($name){
  $c = Get-Command $name -ErrorAction SilentlyContinue
  if(-not $c){ Write-Err "Missing dependency: $name"; exit 1 }
}

Write-Info "Checking prerequisites"
Test-Cmd node
$nodeV = (node -v).TrimStart('v')
if([version]$nodeV -lt [version]'18.0.0'){ Write-Err "Node >= 18 required, found $nodeV"; exit 1 }
Write-OK "Node $nodeV"

Test-Cmd npm
Write-OK "npm $((npm -v))"

if(-not $SkipPhp){
  Test-Cmd php
  $phpV = php -r 'echo PHP_MAJOR_VERSION.".".PHP_MINOR_VERSION;'
  if([version]$phpV -lt [version]'8.2'){ Write-Err "PHP >= 8.2 required, found $phpV"; exit 1 }
  Write-OK "PHP $phpV"
  Test-Cmd composer
  Write-OK "Composer ready"
}

if(-not $SkipPython){
  # choose best python launcher
  $pyexe = (Get-Command python3 -ErrorAction SilentlyContinue) ?? (Get-Command py -ErrorAction SilentlyContinue) ?? (Get-Command python -ErrorAction SilentlyContinue)
  if(-not $pyexe){ Write-Err "Python 3.10+ required"; exit 1 }
  $py = $pyexe.Source
  $pyV = & $py - << 'PY'
import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
  if([version]$pyV -lt [version]'3.10'){ Write-Err "Python >= 3.10 required, found $pyV"; exit 1 }
  Write-OK "Python $pyV ($py)"
}

# Client
if(-not $SkipClient){
  if(Test-Path "client/package.json"){
    Write-Info "Installing client deps"
    Push-Location client
    if(Test-Path "package-lock.json"){ npm ci } else { npm install }
    Pop-Location
    Write-OK "Client deps installed"
  } else {
    Write-Warn "client/ missing or no package.json — skipping"
  }
}

# Laravel
if(-not $SkipPhp){
  if(Test-Path "api-php/composer.json"){
    Write-Info "Installing Laravel deps"
    Push-Location api-php
    composer install --no-interaction --prefer-dist | Out-Null

    if(-not (Test-Path ".env") -and (Test-Path ".env.example")){
      Copy-Item .env.example .env
      Write-OK "Copied .env"
    }

    $envContent = Get-Content .env -Raw
    if(-not ($envContent -match "^APP_KEY=.*")){ php artisan key:generate | Out-Null; Write-OK "Generated APP_KEY" }

    if(-not ($envContent -match "^LLM_SERVICE_URL=")){
      Add-Content .env "`nLLM_SERVICE_URL=http://127.0.0.1:8001"
      Write-OK "Added LLM_SERVICE_URL to .env"
    }
    Pop-Location
    Write-OK "Laravel ready"
  } else {
    Write-Warn "api-php/ missing or no composer.json — skipping"
  }
}

# Python
if(-not $SkipPython){
  if(Test-Path "llm-service"){
    Write-Info "Setting up Python (llm-service)"
    Push-Location llm-service

    if(-not (Test-Path "requirements.txt")){
@"
fastapi==0.115.0
uvicorn[standard]==0.30.6
sse-starlette==1.8.2
python-multipart==0.0.12
pydantic==2.9.1
pydantic-settings==2.5.2
black==24.8.0
ruff==0.6.2
"@ | Set-Content requirements.txt -Encoding UTF8
      Write-OK "Wrote default requirements.txt"
    }

    # Create venv
    $venvPath = ".venv"
    if(-not (Test-Path $venvPath)){
      & $py -m venv $venvPath
      Write-OK "Created virtualenv .venv"
    }

    # Activate and install
    $pip = Join-Path $venvPath "Scripts\pip.exe"
    & $pip install --upgrade pip
    & $pip install -r requirements.txt
    Pop-Location
    Write-OK "Python deps installed"
  } else {
    Write-Warn "llm-service/ not found — skipping"
  }
}

Write-Info "All set! ✅"
Write-Host "Next steps:"
Write-Host "  1) Start Python:  cd llm-service; .\.venv\Scripts\activate; uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload"
Write-Host "  2) Start Laravel: cd api-php; php artisan serve --host 127.0.0.1 --port 8000"
Write-Host "  3) Start React:   cd client; npm run dev"
Write-Host "Dev URLs:"
Write-Host "  FastAPI:  http://127.0.0.1:8001/health"
Write-Host "  Laravel:  http://127.0.0.1:8000/api/health"
Write-Host "  React:    http://127.0.0.1:5173"