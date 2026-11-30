#!/usr/bin/env bash
# Локальный прогон агента с LLM через Ollama (на ноутбуке).
#   bash scripts/run_local_ollama.sh <папка_задачи_или_task.md> [бюджет_сек] [модель]
# Папка задачи — либо с train.csv/test.csv/task.md (CSV-режим), либо только task.md, а реквизиты БД
# в переменных PGHOST/PGPORT/PGUSER/PGPASSWORD/PGDATABASE (режим PostgreSQL, как в финале).
set -euo pipefail
TASK="${1:?укажи папку задачи или task.md}"
BUDGET="${2:-1200}"
MODEL="${3:-${OLLAMA_MODEL:-qwen3.5:4b}}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -d "$TASK" ] && TASK="$TASK/task.md"

if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Ollama не отвечает на 127.0.0.1:11434 — запусти: ollama serve   (или открой приложение Ollama)" >&2
  exit 1
fi
if ! curl -s http://127.0.0.1:11434/api/tags | grep -q "\"${MODEL}\""; then
  echo "Модели $MODEL нет — качаю: ollama pull $MODEL" >&2
  ollama pull "$MODEL"
fi

export OPENAI_BASE_URL=http://127.0.0.1:11434 OPENAI_MODEL="$MODEL" AUTOML_PROVIDER=ollama
export OLLAMA_NUM_CTX="${OLLAMA_NUM_CTX:-16384}"
cd "$(dirname "$TASK")"
echo "Задача: $TASK | бюджет ${BUDGET}s | модель $MODEL | лог: $(pwd)/agent_runs/*/agent.log" >&2
python "$ROOT/solution.py" "$TASK" --time-budget "$BUDGET" > report.json
echo "Готово: $(pwd)/submission.csv, отчёт $(pwd)/report.json" >&2
