"""Скор прогона в режиме отложенной выборки (AGENT_DEV_HOLDOUT=auto) и нормированный балл как в кейсе.

python scripts/score_holdout.py <папка_прогона>
Папка прогона — каталог, где лежит submission.csv; ответы ищутся в agent_work/*/holdout_answers.csv рядом.
Метрика — та, которую агент сам вывел из условия (context.json). Сравнивайте версии кода по этому числу
на одном и том же отрезке (он детерминирован: последний по времени кусок train).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_metrics import METRICS  # noqa: E402


def main(run: str) -> None:
    run = Path(run)
    answers_path = sorted(run.glob("agent_work/*/holdout_answers.csv"))[-1]
    work = answers_path.parent
    context = sorted(work.glob("agent_runs/*/context.json"))[-1]
    task = json.loads(context.read_text())["task"]
    metric, target = task["metric"], task["target"]
    answers = pd.read_csv(answers_path)
    sub = pd.read_csv(run / "submission.csv")
    id_col = answers.columns[0]
    sample = pd.read_csv(work / "sample_submission.csv")
    assert list(sub.columns) == list(sample.columns), f"колонки {list(sub.columns)} != {list(sample.columns)}"
    assert (sub[id_col].astype(str).to_numpy() == sample[id_col].astype(str).to_numpy()).all(), "порядок не как в sample"
    merged = sub.merge(answers, on=id_col, suffixes=("_pred", ""))
    y, p = merged[target], merged[f"{target}_pred"]
    m = METRICS[metric]
    if m.task_type == "regression":
        value = m.fn(y.to_numpy(float), p.to_numpy(float))
    else:
        classes = [str(c) for c in task["classes"]]
        if task.get("output_mode") == "proba":
            proba = np.c_[1 - p.to_numpy(float), p.to_numpy(float)]
        else:
            proba = (p.astype(str).to_numpy()[:, None] == np.asarray(classes)[None, :]).astype(float)
        value = m.fn(y.astype(str).to_numpy(), proba, classes)
    print(f"{metric} на скрытом куске: {value:.5f} ({'больше' if m.maximize else 'меньше'} — лучше), строк {len(merged)}")
    report = json.loads((work / "db_report.json").read_text()) if (work / "db_report.json").exists() else {}
    print("джойны:", [(j["table"], j["mode"]) for j in report.get("joins", [])])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
