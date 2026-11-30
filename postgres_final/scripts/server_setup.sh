#!/usr/bin/env bash
# Один раз на сервере финала: окружение как на платформе (Python 3.12 + версии из requirements.txt).
#   bash ~/alfa_agent/scripts/server_setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -x "$HOME/venv/bin/python" ]; then
  if command -v python3.12 >/dev/null && python3.12 -m venv "$HOME/venv" 2>/dev/null; then
    echo "venv: python3.12 -m venv"
  else  # нет модуля venv/ensurepip — ставим uv
    command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
    export PATH="$HOME/.local/bin:$PATH"
    rm -rf "$HOME/venv"; uv venv --python 3.12 "$HOME/venv"
  fi
fi
if "$HOME/venv/bin/python" -m pip --version >/dev/null 2>&1; then
  PIP=("$HOME/venv/bin/python" -m pip install -q)
else
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  PIP=(uv pip install --python "$HOME/venv/bin/python")
fi
# Только то, что импортирует агент (полный requirements.txt тянет torch/autogluon — для прогона не нужны).
"${PIP[@]}" numpy==1.26.4 scipy==1.12.0 pandas==2.2.3 pyarrow==19.0.1 joblib==1.4.2 threadpoolctl==3.6.0 \
  scikit-learn==1.5.2 catboost==1.2.8 lightgbm==4.6.0 xgboost==2.1.4 pydantic==2.10.6 psutil==6.1.1
"$HOME/venv/bin/python" -c "import pandas, lightgbm, catboost, xgboost, sklearn; print('окружение готово:', pandas.__version__)"
if [ ! -f "$ROOT/.env" ]; then
  cat > "$ROOT/.env" <<'EOF'
# Заполни и сохрани (файл в .gitignore). Хост/порт БД — из разведки сервера.
PGHOST=localhost
PGPORT=5432
PGUSER=hack_reader
PGPASSWORD=
OPENAI_BASE_URL=https://alfahack-gateway26.ru/v1
OPENAI_MODEL=qwen/qwen3.8-27b
OPENAI_API_KEY=
EOF
  chmod 600 "$ROOT/.env"
  echo "Создан шаблон $ROOT/.env — впиши PGPASSWORD и OPENAI_API_KEY"
fi
