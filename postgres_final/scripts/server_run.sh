#!/usr/bin/env bash
# Прогон агента на сервере финала (настоящие БД, Qwen организаторов) — как на платформе.
#   bash scripts/server_run.sh <база> [holdout|real] [бюджет_сек]
#   bash scripts/server_run.sh hack_final_task1 holdout 7200   # скрытый кусок train -> честный скор без отправок
#   bash scripts/server_run.sh hack_final_task2 real            # настоящий test -> submission.csv для отправки
# Реквизиты — в ~/alfa_agent/.env (один раз):
#   PGHOST=...  PGPORT=5432  PGUSER=hack_reader  PGPASSWORD=...
#   OPENAI_BASE_URL=https://alfahack-gateway26.ru/v1  OPENAI_MODEL=qwen/qwen3.8-27b  OPENAI_API_KEY=...
# Без LLM: OFFLINE=1 bash scripts/server_run.sh ...
set -euo pipefail
DB="${1:?укажи базу: hack_final_task1 или hack_final_task2}"
MODE="${2:-holdout}"
BUDGET="${3:-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$HOME/venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3.12 || command -v python3)"
if [ -f "$ROOT/.env" ]; then set -a; . "$ROOT/.env"; set +a; fi
export PGDATABASE="$DB"
RUN="$HOME/runs/$(date +%Y%m%d-%H%M%S)-$DB-$MODE"
mkdir -p "$RUN"
cd "$RUN"
if [ -f "$ROOT/tasks/$DB.md" ]; then cp "$ROOT/tasks/$DB.md" task.md; fi
ARGS=()
[ -f task.md ] && ARGS+=(task.md)
[ -n "$BUDGET" ] && ARGS+=(--time-budget "$BUDGET")
[ "${OFFLINE:-0}" = "1" ] && ARGS+=(--offline)
[ -n "${NJOBS:-}" ] && ARGS+=(--n-jobs "$NJOBS")   # два прогона параллельно на 8 CPU: NJOBS=4
# Второй скрытый кусок под сезон test: AGENT_DEV_HOLDOUT=window:2024-07-01:2025-01-01 bash scripts/server_run.sh ...
if [ "$MODE" = "holdout" ]; then export AGENT_DEV_HOLDOUT="${AGENT_DEV_HOLDOUT:-auto}"; else unset AGENT_DEV_HOLDOUT; fi
echo "прогон: $RUN (режим $MODE, python $PY)"
nohup "$PY" "$ROOT/solution.py" "${ARGS[@]}" > report.json 2> log.txt &
echo "PID $! — лог: tail -f $RUN/log.txt"
if [ "$MODE" = "holdout" ]; then
  echo "после завершения: $PY $ROOT/scripts/score_holdout.py $RUN"
fi
