#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# ATWII Portfolio - One-command developer setup (bash)
# Usage: bash setup-dev.sh [--skip-client] [--skip-php] [--skip-python]
# ------------------------------------------------------------

SKIP_CLIENT=0
SKIP_PHP=0
SKIP_PY=0
for arg in "$@"; do
  case "$arg" in
    --skip-client) SKIP_CLIENT=1 ;;
    --skip-php)    SKIP_PHP=1 ;;
    --skip-python) SKIP_PY=1 ;;
    *) echo "Unknown arg: $arg"; exit 1 ;;
  esac
done

print_h() { printf "\n\033[1;36m==> %s\033[0m\n" "$1"; }
print_ok(){ printf "\033[0;32m✔ %s\033[0m\n" "$1"; }
print_warn(){ printf "\033[0;33m! %s\033[0m\n" "$1"; }
print_err(){ printf "\033[0;31m✖ %s\033[0m\n" "$1"; }

check_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    print_err "Missing dependency: $1"
    exit 1
  fi
}

version_ge() { # compare two dotted versions: version_ge 18.0 "$NODE_V"
  # shellcheck disable=SC2046
  [ "$(printf '%s\n' "$1" "$2" | sort -V | head -n1)" = "$1" ]
}

append_env_if_missing() { # append key=val if key not present
  local file="$1"; local key="$2"; local val="$3"
  touch "$file"
  if ! grep -qE "^${key}=" "$file"; then
    echo "${key}=${val}" >> "$file"
    print_ok "Appended ${key} to $(basename "$file")"
  fi
}

# -------------------------
# Prerequisite checks
# -------------------------
print_h "Checking prerequisites"

# Node
check_cmd node
NODE_V=$(node -v | sed 's/^v//')
if ! version_ge "18.0.0" "$NODE_V"; then
  print_err "Node >= 18 required, found $NODE_V"
  exit 1
fi
print_ok "Node $NODE_V"

# npm
check_cmd npm
print_ok "npm $(npm -v)"

# PHP & Composer
if [ $SKIP_PHP -eq 0 ]; then
  check_cmd php
  PHP_V=$(php -r 'echo PHP_MAJOR_VERSION.".".PHP_MINOR_VERSION;')
  if ! version_ge "8.2" "$PHP_V"; then
    print_err "PHP >= 8.2 required, found $PHP_V"
    exit 1
  fi
  print_ok "PHP $PHP_V"

  check_cmd composer
  print_ok "Composer $(composer --version | awk '{print $3}')"
fi

# Python
if [ $SKIP_PY -eq 0 ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
  check_cmd "$PY"
  PY_V=$($PY -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  if ! version_ge "3.10" "$PY_V"; then
    print_err "Python >= 3.10 required, found $PY_V"
    exit 1
  fi
  print_ok "Python $PY_V ($PY)"
fi

# -------------------------
# Client (React)
# -------------------------
if [ $SKIP_CLIENT -eq 0 ]; then
  if [ -d "client" ] && [ -f "client/package.json" ]; then
    print_h "Installing client (React) deps"
    pushd client >/dev/null
    if [ -f package-lock.json ]; then npm ci; else npm install; fi
    print_ok "Client deps installed"
    popd >/dev/null
  else
    print_warn "client/ not found or missing package.json — skipping"
  fi
fi

# -------------------------
# Laravel (PHP API)
# -------------------------
if [ $SKIP_PHP -eq 0 ]; then
  if [ -d "api-php" ] && [ -f "api-php/composer.json" ]; then
    print_h "Installing Laravel (api-php) deps"
    pushd api-php >/dev/null
    composer install --no-interaction --prefer-dist

    # Ensure .env exists
    if [ ! -f ".env" ] && [ -f ".env.example" ]; then
      cp .env.example .env
      print_ok "Copied .env from .env.example"
    fi

    # Generate APP_KEY if empty
    if ! grep -qE "^APP_KEY=.+$" .env; then
      php artisan key:generate
      print_ok "Generated APP_KEY"
    fi

    # Ensure LLM service URL (for local dev)
    append_env_if_missing ".env" "LLM_SERVICE_URL" "http://127.0.0.1:8001"

    print_ok "Laravel ready"
    popd >/dev/null
  else
    print_warn "api-php/ not found or missing composer.json — skipping"
  fi
fi

# -------------------------
# Python (FastAPI LLM/RAG)
# -------------------------
if [ $SKIP_PY -eq 0 ]; then
  if [ -d "llm-service" ]; then
    print_h "Setting up Python (llm-service)"
    pushd llm-service >/dev/null

    # Create requirements if missing (safe defaults for Week 1)
    if [ ! -f "requirements.txt" ]; then
      cat > requirements.txt <<'REQ'
fastapi==0.115.0
uvicorn[standard]==0.30.6
sse-starlette==1.8.2
python-multipart==0.0.12
pydantic==2.9.1
pydantic-settings==2.5.2
black==24.8.0
ruff==0.6.2
REQ
      print_ok "Wrote default requirements.txt"
    fi

    # Create venv
    if [ ! -d ".venv" ]; then
      $PY -m venv .venv
      print_ok "Created virtualenv .venv"
    fi

    # Activate and install
    # shellcheck source=/dev/null
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
    deactivate || true
    print_ok "Python deps installed"
    popd >/dev/null
  else
    print_warn "llm-service/ not found — skipping"
  fi
fi

print_h "All set! ✅"
echo "Next steps:"
echo "  1) Start Python:  cd llm-service && source .venv/bin/activate && uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload"
echo "  2) Start Laravel: cd api-php && php artisan serve --host 127.0.0.1 --port 8000"
echo "  3) Start React:   cd client && npm run dev"
echo "Dev URLs:"
echo "  FastAPI:  http://127.0.0.1:8001/health"
echo "  Laravel:  http://127.0.0.1:8000/api/health"
echo "  React:    http://127.0.0.1:5173"
