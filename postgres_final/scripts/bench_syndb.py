"""Стенд: агент на синтетических БД (tests/make_synthetic_db.py) -> настоящая метрика на ответах test.

python scripts/bench_syndb.py BENCH_DIR [--names syn_ads,...] [--budget 300] [--tag base] [--llm]
Каждая задача — чистая папка с task.md (как на платформе), реквизиты PG — в окружении.
Итог: BENCH_DIR/results.csv (дописывается) и таблица в stdout.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
METRIC = {"syn_ads": ("ap", average_precision_score, True), "syn_emergency": ("mae", mean_absolute_error, False),
          "syn_churn": ("roc_auc", roc_auc_score, True), "syn_noisy": ("mae", mean_absolute_error, False),
          "syn_clean": ("mae", mean_absolute_error, False)}


def score(name: str, task_dir: Path, sub_path: Path) -> dict:
    ans = pd.read_csv(task_dir / "answers.csv")
    sub = pd.read_csv(sub_path)
    key, target = ans.columns[0], ans.columns[1]
    m = ans.merge(sub, on=key, suffixes=("", "_p"), how="left")
    assert len(m) == len(ans) and m[f"{target}_p"].notna().all(), "в ответе не хватает строк"
    label, fn, _ = METRIC[name]
    out = {label: float(fn(m[target], m[f"{target}_p"]))}
    if "noisy" in ans.columns:  # шумные метки test: метрика и против «грязных» ответов
        out[f"{label}_vs_noisy"] = float(fn(m["noisy"], m[f"{target}_p"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--names", default=",".join(METRIC))
    ap.add_argument("--budget", type=float, default=300)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--port", default="55432")
    args = ap.parse_args()
    bench = Path(args.bench)
    rows = []
    for name in args.names.split(","):
        src = bench / name
        work = bench / "_runs" / f"{args.tag}__{name}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        shutil.copy(src / "task.md", work / "task.md")
        env = dict(os.environ, PGHOST="localhost", PGPORT=args.port, PGUSER="postgres", PGPASSWORD="",
                   PGDATABASE=name, AGENT_TIME_LIMIT=str(args.budget + 120), AGENT_TIME_MARGIN="60")
        if not args.llm:
            for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
                env.pop(k, None)
        t0 = time.time()
        cmd = [sys.executable, str(ROOT / "solution.py"), "task.md"] + ([] if args.llm else ["--offline"])
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        (work / "stderr.log").write_text(proc.stderr)
        row = {"tag": args.tag, "task": name, "exit": proc.returncode, "seconds": round(time.time() - t0)}
        try:
            row.update(score(name, src, work / "submission.csv"))
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
        print(row, flush=True)
    res = pd.DataFrame(rows)
    path = bench / "results.csv"
    res.to_csv(path, mode="a", header=not path.exists(), index=False)


if __name__ == "__main__":
    main()
