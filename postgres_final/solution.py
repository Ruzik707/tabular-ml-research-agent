"""Точка входа платформы.

Финал: данные лежат в PostgreSQL. Запуск без аргументов (или с путём к task.md/описанию задачи):
    python solution.py [task.md]
Агент сам находит реквизиты БД (PGHOST/PGUSER/PGPASSWORD/PGDATABASE, DATABASE_URL, DB_*/POSTGRES_* и т. п.,
.env/json рядом с решением или задачей), исследует схему, соединяет таблицы и запускает AutoResearch.
Если рядом с task.md лежат train.csv/test.csv — работает по-старому, с CSV.

LLM настраивается как в baseline.py: OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL.
Лимит платформы — 2 часа на задачу. Бюджет агента считается от старта процесса: по умолчанию 6600 с
(AGENT_TIME_LIMIT=7200 минус запас AGENT_TIME_MARGIN=600 на финальное дообучение и запись файла).
"""

from __future__ import annotations

import time

PROCESS_START = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from agent_runner import Agent  # noqa: E402  — модули лежат рядом: платформа не копирует подпапки ZIP

_OUTPUTS: list[Path] = []  # куда пишется ответ — для кода выхода при падении


def _has_csv(task_path: Path | None) -> bool:
    if task_path is None or not task_path.is_file():
        return False
    folder = task_path.parent

    def found(stem):  # выгрузки прошлых запусков (agent_work/agent_runs) — не данные задачи
        return any(p for p in folder.rglob(f"{stem}*.csv")
                   if not {"agent_work", "agent_runs", ".automl"} & set(p.relative_to(folder).parts))
    return found("train") and found("test")


def _writable_dir(*candidates: Path) -> Path:
    for folder in candidates:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write_probe"
            probe.write_text("ok")
            probe.unlink()
            return folder
        except OSError:
            continue
    return Path(tempfile.mkdtemp(prefix="agent_"))


def _submission_paths(task_path: Path | None) -> list[Path]:
    """Основной путь + копии: явная переменная, рядом с task.md, текущий каталог."""
    paths = []
    for name in ("SUBMISSION_PATH", "OUTPUT_PATH", "AGENT_SUBMISSION_PATH"):
        value = os.getenv(name)
        if value:
            p = Path(value)
            paths.append(p / "submission.csv" if p.suffix.lower() != ".csv" else p)
    if os.getenv("OUTPUT_DIR"):
        paths.append(Path(os.environ["OUTPUT_DIR"]) / "submission.csv")
    if task_path is not None and task_path.exists():
        paths.append((task_path if task_path.is_dir() else task_path.parent) / "submission.csv")
    paths.append(Path.cwd() / "submission.csv")
    unique = []
    for p in paths:
        p = p.resolve()
        if p not in unique:
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                unique.append(p)
            except OSError:
                continue
    return unique


def _hard_deadline(at_seconds: float, outputs: list[Path]) -> None:
    """Страховка от зависания (долгий fit, SQL): за AGENT_HARD_MARGIN до лимита процесс завершается сам.
    Ответ к этому моменту уже на диске — запись атомарная (os.replace), файл либо прежний, либо новый.
    Таймер-поток, а не SIGALRM: os._exit срабатывает и пока главный поток внутри C-кода бустинга."""
    def stop():
        done = any(p.is_file() and p.stat().st_size > 0 for p in outputs)
        print(f"Жёсткий лимит {at_seconds:.0f} с от старта: выход, submission {'есть' if done else 'НЕТ'}",
              file=sys.stderr, flush=True)
        os._exit(0 if done else 1)

    timer = threading.Timer(max(1.0, at_seconds - (time.time() - PROCESS_START)), stop)
    timer.daemon = True
    timer.start()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AutoResearch-агент для табличных задач (CSV или PostgreSQL)")
    parser.add_argument("task_path", nargs="?", default=None, help="task.md / описание задачи (необязательно)")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="бюджет от старта процесса, с (по умолчанию лимит 7200 минус запас 600)")
    parser.add_argument("--offline", action="store_true", help="без LLM, только эвристический плейбук")
    parser.add_argument("--multi-agent", action="store_true", default=os.getenv("AGENT_MULTI_AGENT", "1") == "1",
                        help="две роли LLM (данные / модели) и портфель баз (по умолчанию включён; AGENT_MULTI_AGENT=0 — прежний цикл)")
    # Этапы новой архитектуры multi-agent — отдельные переключатели, чтобы измерить вклад каждого
    # (по умолчанию: память в контексте ролей включена, ревьюер и автор кода — выключены, пока польза не измерена).
    parser.add_argument("--memory", action=argparse.BooleanOptionalAction, default=None,
                        help="подборка из памяти гипотез в контексте ролей (AGENT_MEMORY, по умолчанию 1)")
    parser.add_argument("--review", action=argparse.BooleanOptionalAction, default=None,
                        help="выборочный ревьюер гипотез перед очередью (AGENT_REVIEW, по умолчанию 0)")
    parser.add_argument("--author", action=argparse.BooleanOptionalAction, default=None,
                        help="автор кода новой операции в изоляции (AGENT_AUTHOR, по умолчанию 0)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--work-dir", default=os.getenv("AGENT_WORK_DIR"), help="куда выгрузить таблицы из БД")
    parser.add_argument("--folds", type=int, default=int(os.getenv("AGENT_FOLDS", 2)),
                        help="число валидационных фолдов (временных периодов или повторов holdout)")
    for name in ("url", "host", "port", "user", "password", "dbname", "sslmode"):
        parser.add_argument(f"--db-{name}", default=None)
    args = parser.parse_args(argv)

    limit = float(os.getenv("AGENT_TIME_LIMIT", 7200))
    margin = float(os.getenv("AGENT_TIME_MARGIN", 600))
    total = args.time_budget or float(os.getenv("AGENT_TIME_BUDGET") or (limit - margin))
    total = min(total, limit - 120)  # даже явный бюджет не выходит за лимит платформы

    task_path = Path(args.task_path).resolve() if args.task_path else None
    if task_path is None:  # описание задачи могло лечь рядом: task.md в текущем каталоге или рядом с решением
        for candidate in (Path.cwd() / "task.md", HERE / "task.md"):
            if candidate.is_file():
                task_path = candidate
                break
    if task_path is not None and task_path.is_dir():
        md = sorted(task_path.glob("*.md"))
        task_path = md[0] if md else None
    outputs = _submission_paths(task_path)
    _OUTPUTS[:] = outputs
    _hard_deadline(limit - float(os.getenv("AGENT_HARD_MARGIN", 240)), outputs)

    if _has_csv(task_path):
        agent_task = task_path
    else:
        from agent_db import prepare

        base = Path(args.work_dir) if args.work_dir else None
        workdir = _writable_dir(*(p for p in (base, Path.cwd() / "agent_work", HERE / "agent_work",
                                               Path(tempfile.gettempdir()) / "agent_work") if p is not None))
        workdir = workdir / time.strftime("%Y%m%d-%H%M%S")
        cli = {"url": args.db_url, "host": args.db_host, "port": args.db_port, "user": args.db_user,
               "password": args.db_password, "dbname": args.db_dbname, "sslmode": args.db_sslmode}
        prepared = prepare(task_path, workdir, cli=cli, log=lambda m: print(m, file=sys.stderr, flush=True),
                           search_dirs=[d for d in {HERE, Path.cwd(), task_path.parent if task_path else None} if d],
                           fallback_paths=outputs)
        agent_task = prepared.task_md
        if prepared.report.get("event_time"):  # валидация по времени события, а не по «месяцу» или дате справочника
            os.environ.setdefault("AGENT_TIME_COLUMN", f"{prepared.report['event_time']}__ts_days")

    budget = max(60.0, total - (time.time() - PROCESS_START))
    agent = Agent(agent_task, time_budget=budget, seed=args.seed, n_jobs=args.n_jobs,
                  offline=args.offline, run_dir=args.run_dir, n_folds=args.folds, submission_paths=outputs,
                  multi_agent=args.multi_agent, memory=args.memory, review=args.review, author=args.author)
    report = agent.run()
    report["process_seconds"] = round(time.time() - PROCESS_START, 1)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 — сообщение в лог, ранний ответ-заглушка уже записан
        traceback.print_exc()
        # Ответ на диске (заглушка/safety/final) — код 0: платформа может считать ненулевой код падением
        # и не смотреть на файл. Ненулевой — только если файла нет.
        try:
            written = any(p.is_file() and p.stat().st_size > 0 for p in (_OUTPUTS or _submission_paths(None)))
        except Exception:  # noqa: BLE001
            written = False
        raise SystemExit(0 if written else 1)
