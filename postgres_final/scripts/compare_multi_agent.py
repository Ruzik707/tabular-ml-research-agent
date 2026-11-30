"""Стенд сравнения режимов: offline / control (обычный цикл) / multi (две роли) на одной задаче.

python scripts/compare_multi_agent.py TASK_DIR OUT_DIR [--budget 600] [--seed 42] [--modes offline,control,multi]
       [--scenario auto|time|group|stratified|random] [--holdout 0.2] [--holdout-by COL] [--group-by COL]
       [--diagnostic-refit]

Протокол (оценивается ТОТ ФАЙЛ, который выдал штатный запуск):
1. Из train.csv задачи отрезается внешний holdout по сценарию задачи:
   time — последние периоды по --holdout-by (доля --holdout уникальных значений времени);
   group — целиком отложенные сущности --group-by (новые сущности, как в test);
   stratified — стратифицированная доля для классификации; random — случайная доля для регрессии;
   auto — time при --holdout-by, group при --group-by, иначе stratified/random по типу задачи.
2. Признаки holdout становятся test.csv штатного запуска (sample_submission — с его ID), метки лежат отдельно в
   OUT_DIR/holdout_labels.csv, вне входов агента.
3. Каждый режим запускается в СВОЁМ каталоге (work_<mode>): при сбое режим не унаследует чужой submission.
4. Метрика считается по фактическому submission.csv режима, строки сопоставляются по ID. Проверяется контракт:
   все ID на месте, без дублей и пропусков, вероятности в [0, 1], классы из train, запуск уложился в бюджет.
5. Сохраняются: коммит, параметры, границы фолдов (folds.npz), предсказания фолдов (fold_preds), итоговый файл,
   состав ансамбля и фактически выполненные refit/seed (report.json). В сводке раздельно: CV принятого лидера,
   CV ансамбля и holdout итогового файла.
--diagnostic-refit — отдельный диагностический эксперимент: члены финала дообучаются заново и предсказывают holdout
(это НЕ оценка выданного файла; поле diagnostic_refit_holdout).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent_metrics import METRICS  # noqa: E402


# ---------------------------------------------------------------- внешний holdout

def _task_meta(task_dir: Path) -> dict:
    from agent_task import discover

    task, _, _ = discover(task_dir / "task.md")
    return task.summary() | {"classes": [str(c) for c in task.classes]}


def _time_values(col: pd.Series) -> pd.Series:
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9:
        return num
    return pd.to_datetime(col, errors="coerce")


def split_holdout(train: pd.DataFrame, meta: dict, scenario: str, frac: float, seed: int,
                  by: str | None, group: str | None) -> tuple[np.ndarray, str]:
    """Маска строк holdout и описание того, что он имитирует."""
    rng = np.random.default_rng(seed)
    if scenario == "auto":
        scenario = "time" if by else "group" if group else ("stratified" if meta["task_type"] != "regression" else "random")
    if scenario == "time":
        if not by:
            raise SystemExit("--scenario time требует --holdout-by")
        t = _time_values(train[by])
        periods = np.sort(t.dropna().unique())
        cut = periods[max(0, int(len(periods) * (1 - frac)))]
        return (t >= cut).to_numpy(), f"time: последние {frac:.0%} периодов по '{by}' (с {cut})"
    if scenario == "group":
        if not group:
            raise SystemExit("--scenario group требует --group-by")
        ids = train[group].astype(str).unique()
        held = set(rng.choice(ids, size=max(1, int(len(ids) * frac)), replace=False))
        return train[group].astype(str).isin(held).to_numpy(), f"group: {len(held)} сущностей '{group}' целиком в holdout"
    if scenario == "stratified":
        y = train[meta["target"]].astype(str)
        mask = np.zeros(len(train), bool)
        for _, idx in y.groupby(y).groups.items():
            idx = np.asarray(list(idx))
            take = max(1, int(round(len(idx) * frac))) if len(idx) > 1 else 0
            mask[rng.choice(idx, size=take, replace=False)] = True
        return mask, f"stratified: {frac:.0%} каждого класса"
    return rng.random(len(train)) < frac, f"random: {frac:.0%} строк"


def prepare(task_dir: Path, out: Path, meta: dict, args) -> dict:
    """Готовит входы (без меток holdout) и метки отдельно. Возвращает описание holdout."""
    train = pd.read_csv(task_dir / "train.csv", dtype={meta["id_col"]: str} if meta.get("id_col") else None)
    test_cols = list(pd.read_csv(task_dir / "test.csv", nrows=0).columns)
    sample = pd.read_csv(task_dir / "sample_submission.csv", dtype=str) if (task_dir / "sample_submission.csv").exists() else None
    mask, note = split_holdout(train, meta, args.scenario, args.holdout, args.seed, args.holdout_by, args.group_by)
    id_col, target = meta.get("id_col"), meta["target"]
    holdout = train[mask].reset_index(drop=True)
    if not id_col or id_col not in holdout.columns:  # ID только в test: нумеруем строки holdout сами
        id_col = id_col or "row_id"
        holdout.insert(0, id_col, [f"h{i}" for i in range(len(holdout))])
    inputs = out / "inputs"
    if inputs.exists():
        shutil.rmtree(inputs)
    inputs.mkdir(parents=True)
    train[~mask].to_csv(inputs / "train.csv", index=False)
    holdout[[c for c in test_cols if c in holdout.columns]].to_csv(inputs / "test.csv", index=False)
    if sample is not None:
        fake = pd.DataFrame({c: [sample[c].iloc[0]] * len(holdout) for c in sample.columns})
        fake[id_col if id_col in fake.columns else sample.columns[0]] = holdout[id_col].astype(str).to_numpy()
        fake.to_csv(inputs / "sample_submission.csv", index=False)
    for name in ("task.md", "data_dictionary.csv"):
        if (task_dir / name).exists():
            shutil.copy(task_dir / name, inputs / name)
    holdout[[id_col, target]].to_csv(out / "holdout_labels.csv", index=False)  # вне входов агента
    return {"note": note, "rows": int(mask.sum()), "train_rows": int((~mask).sum()), "id_col": id_col}


# ---------------------------------------------------------------- запуск и оценка файла

MULTI_MODES = {"multi": ("0", "0", "0"), "memory": ("1", "0", "0"), "review": ("1", "1", "0"),
               "author": ("1", "1", "1")}


def run_mode(mode: str, out: Path, budget: float, seed: int, env: dict) -> dict:
    work = out / f"work_{mode}"
    run_dir = out / f"run_{mode}"
    for d in (work, run_dir):
        if d.exists():
            shutil.rmtree(d)
    shutil.copytree(out / "inputs", work)
    cmd = [sys.executable, str(ROOT / "solution.py"), str(work / "task.md"), "--time-budget", str(budget),
           "--seed", str(seed), "--run-dir", str(run_dir)]
    env = dict(env, AGENT_SAVE_PREDS="1", AGENT_SAVE_FOLDS="1")
    if mode == "offline":
        cmd.append("--offline")
    elif mode == "control":
        env["AGENT_MULTI_AGENT"] = "0"
    elif mode in MULTI_MODES:
        # текущий multi-agent -> память -> память + ревью -> память + ревью + автор: одна модель API, данные, фолды
        # и бюджет; меняется только переключатель этапа
        env["AGENT_MULTI_AGENT"] = "1"
        cmd.append("--multi-agent")
        env.update({k: v for k, v in zip(("AGENT_MEMORY", "AGENT_REVIEW", "AGENT_AUTHOR"), MULTI_MODES[mode])})
    started = time.time()
    with open(out / f"{mode}.stderr", "w") as err, open(out / f"{mode}.stdout", "w") as so:
        code = subprocess.call(cmd, cwd=work, env=env, stdout=so, stderr=err)
    wall = time.time() - started
    sub = work / "submission.csv"
    keep = out / f"submission_{mode}.csv"
    if sub.exists():
        shutil.copy(sub, keep)
    return {"mode": mode, "exit": code, "wall_seconds": round(wall, 1), "run_dir": str(run_dir),
            "submission": str(keep) if sub.exists() else None, "within_budget": bool(wall <= budget + 60)}


def score_file(path: str | None, labels: pd.DataFrame, meta: dict, id_col: str) -> dict:
    """Метрика по фактическому файлу + проверка контракта ответа."""
    if not path or not Path(path).exists():
        return {"contract_ok": False, "contract_errors": ["нет submission.csv"]}
    sub = pd.read_csv(path, dtype={id_col: str})
    errors = []
    if id_col not in sub.columns:
        return {"contract_ok": False, "contract_errors": [f"нет колонки {id_col}"]}
    if sub[id_col].duplicated().any():
        errors.append(f"дубли ID: {int(sub[id_col].duplicated().sum())}")
    ids = labels[id_col].astype(str)
    missing = set(ids) - set(sub[id_col])
    extra = set(sub[id_col]) - set(ids)
    if missing:
        errors.append(f"нет {len(missing)} ID из holdout")
    if extra:
        errors.append(f"лишние ID: {len(extra)}")
    sub = sub.drop_duplicates(id_col).set_index(id_col).reindex(ids)
    target, classes = meta["target"], [str(c) for c in meta.get("classes") or []]
    out: dict = {}
    y = labels[target]
    if meta["task_type"] == "regression":
        pred = pd.to_numeric(sub[target], errors="coerce").to_numpy(float)
        if np.isnan(pred).any():
            errors.append(f"пропуски в прогнозе: {int(np.isnan(pred).sum())}")
        ok = ~np.isnan(pred)
        out["holdout_metric"] = round(float(METRICS[meta["metric"]].fn(y.to_numpy(float)[ok], pred[ok])), 6)
    else:
        mode = meta.get("output_mode")
        y = y.astype(str).to_numpy()
        if mode == "proba_multi":
            proba = sub[[c for c in classes]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            kind = "вероятности по классам"
        elif mode == "proba":
            p = pd.to_numeric(sub[target], errors="coerce").to_numpy(float)
            proba = np.column_stack([1 - p, p])
            kind = "вероятность положительного класса"
        else:
            lab = sub[target].astype(str).to_numpy()
            unknown = sorted(set(lab) - set(classes))
            if unknown:
                errors.append(f"неизвестные классы в ответе: {unknown[:5]}")
            proba = (lab[:, None] == np.asarray(classes)[None, :]).astype(float)
            kind = "метки"
        if np.isnan(proba).any():
            errors.append(f"пропуски в прогнозе: {int(np.isnan(proba).any(axis=1).sum())} строк")
        if mode in ("proba", "proba_multi") and ((proba < -1e-9) | (proba > 1 + 1e-9)).any():
            errors.append("вероятности вне [0, 1]")
        proba = np.nan_to_num(proba)
        out["answer_kind"] = kind
        out["holdout_metric"] = round(float(METRICS[meta["metric"]].fn(y, proba, classes)), 6)
        if len(classes) == 2:  # бинарная: отдельно метрика по вероятностям и по меткам (что бы ни было в файле)
            try:
                out["holdout_roc_auc"] = round(float(METRICS["roc_auc"].fn(y, proba, classes)), 6)
                out["holdout_f1_at_file"] = round(float(METRICS["f1"].fn(y, proba, classes)), 6)
            except Exception:  # noqa: BLE001 — один класс в holdout
                pass
    out["contract_ok"] = not errors
    out["contract_errors"] = errors
    return out


def collect(run_dir: Path) -> dict:
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    journal = [json.loads(line) for line in (run_dir / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    recs = [r for r in journal if "id" in r]
    ok = [r for r in recs if r.get("status") == "ok"]
    best = report.get("best") or {}
    outcomes: dict[str, int] = {}
    for r in recs:
        outcomes[r.get("outcome", r.get("status"))] = outcomes.get(r.get("outcome", r.get("status")), 0) + 1
    by_source: dict[str, list] = {}
    for r in recs:
        by_source.setdefault(r.get("source"), []).append(r)
    requests = [r for r in journal if r.get("kind") == "role_request"]
    return {"cv_leader": best.get("score"), "cv_leader_folds": best.get("fold_scores"), "leader_id": best.get("id"),
            "cv_ensemble": report.get("ensemble_scores"), "best_cv_candidate": report.get("best_cv_candidate"),
            "final_members": report.get("final_members"), "final_counts": report.get("final_counts"),
            "final_refits": report.get("final_refits"), "feature_scope": report.get("feature_scope"),
            "experiments": len(recs), "unique_ok_experiments": len(ok), "outcomes": outcomes,
            "by_source": {k: {"runs": len(v), "ok": sum(x.get("status") == "ok" for x in v),
                              "improved": sum(x.get("outcome") == "improved" for x in v)} for k, v in by_source.items()},
            "role_requests": {s: sum(r.get("status") == s for r in requests) for s in {r.get("status") for r in requests}},
            "llm": report.get("llm"), "elapsed": report.get("elapsed_seconds"), "multi_agent": report.get("multi_agent"),
            **hypothesis_metrics(run_dir)}


def hypothesis_metrics(run_dir: Path) -> dict:
    """Метрики пользы памяти/ревью/автора по журналу (старый формат тоже читается):
    повторы и почти эквивалентные опыты (число и секунды), содержательно разные проверки, исходы гипотез,
    сколько ревью реально изменили постановку и сколько времени на них ушло, полезные операции автора."""
    from agent_memory import HypothesisMemory

    try:
        mem = HypothesisMemory.from_journal(run_dir / "experiments.jsonl")
        out = {"hypotheses": mem.summary()}
    except Exception as exc:  # noqa: BLE001
        out = {"hypotheses_error": f"{type(exc).__name__}: {exc}"}
    journal = [json.loads(x) for x in (run_dir / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    reviews = [r for r in journal if r.get("kind") == "review"]
    if reviews:
        revised = {r.get("revised_to") for r in reviews if r.get("revised_to")}
        runs = {r.get("proposal_id"): r for r in journal if "id" in r and r.get("proposal_id")}
        out["review"] = {"calls": len(reviews), "changed_setup": len(revised), "seconds": round(sum(r.get("seconds") or 0 for r in reviews), 1),
                         "statuses": {s: sum(r.get("status") == s for r in reviews) for s in {r.get("status") for r in reviews}},
                         "revised_improved_vs_base": sum(bool((runs.get(p) or {}).get("vs_base", {}).get("confirmed")) for p in revised)}
    gen = [r for r in journal if r.get("kind") == "generated_op"]
    if gen:
        accepted = {r.get("version") for r in gen if r.get("status") == "accepted"}
        used = [r for r in journal if "id" in r and any(op.get("op") == "generated" for op in (r.get("spec") or {}).get("features", []))]
        out["author"] = {"ideas": len(gen), "statuses": {s: sum(r.get("status") == s for r in gen) for s in {r.get("status") for r in gen}},
                         "accepted_versions": sorted(v for v in accepted if v),
                         "experiments_with_generated": len(used),
                         "useful": sum(bool((r.get("vs_base") or {}).get("confirmed")) or r.get("outcome") == "improved" for r in used)}
    return out


def diagnostic_refit(run_dir: Path, out: Path, seed: int, meta: dict, id_col: str, labels: pd.DataFrame) -> dict:
    """Диагностика (не оценка выданного файла): члены финала дообучаются заново на train стенда."""
    from agent_runner import Agent

    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    members, counts = report.get("final_members") or [], report.get("final_counts") or {}
    journal = [json.loads(x) for x in (run_dir / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    by_id = {r["id"]: r for r in journal if "id" in r}
    tmp = out / f"diag_{run_dir.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(out / "inputs", tmp)
    agent = Agent(tmp / "task.md", time_budget=3600, seed=seed, offline=True, run_dir=str(tmp / "run"))
    agent.setup()
    preds, weights = [], []
    for m in members:
        preds.append(np.mean([agent._refit(by_id[m], seconds=600, seed=seed + s)[0] for s in range(3)], axis=0))
        weights.append(counts.get(m, 1))
    if not preds:
        return {}
    blend = np.average(np.stack(preds), axis=0, weights=np.asarray(weights, float))
    agent.write_submission(blend, note="diagnostic refit")
    res = score_file(str(agent.submission_path), labels, meta, id_col)
    shutil.rmtree(tmp, ignore_errors=True)
    return {"diagnostic_refit_holdout": res.get("holdout_metric")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--budget", type=float, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modes", default="offline,control,multi", help="offline,control,multi,memory,review,author")
    ap.add_argument("--scenario", default="auto", choices=["auto", "time", "group", "stratified", "random"])
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--holdout-by", default=None, help="столбец времени: holdout = последние периоды")
    ap.add_argument("--group-by", default=None, help="столбец сущности: holdout = целые сущности")
    ap.add_argument("--diagnostic-refit", action="store_true")
    args = ap.parse_args()
    task_dir = Path(args.task_dir).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = _task_meta(task_dir)
    hold = prepare(task_dir, out, meta, args)
    labels = pd.read_csv(out / "holdout_labels.csv", dtype={hold["id_col"]: str})
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    header = {"commit": commit or None, "args": vars(args), "task": meta, "holdout": hold,
              "env": {k: v for k, v in os.environ.items() if k.startswith("AGENT_") or k in ("OPENAI_MODEL", "OPENAI_BASE_URL")}}
    results = []
    for mode in args.modes.split(","):
        info = run_mode(mode, out, args.budget, args.seed, dict(os.environ))
        info.update(score_file(info["submission"], labels, meta, hold["id_col"]))
        run_dir = Path(info["run_dir"])
        if (run_dir / "report.json").exists():
            info.update(collect(run_dir))
            if args.diagnostic_refit:
                try:
                    info.update(diagnostic_refit(run_dir, out, args.seed, meta, hold["id_col"], labels))
                except Exception as exc:  # noqa: BLE001
                    info["diagnostic_refit_error"] = f"{type(exc).__name__}: {exc}"
        results.append(info)
        (out / "summary.json").write_text(json.dumps({**header, "results": results}, ensure_ascii=False, indent=1,
                                                     default=str), encoding="utf-8")
    print(f"holdout: {hold['note']}, {hold['rows']} строк; метрика {meta['metric']} ({'max' if meta['maximize'] else 'min'})")
    for r in results:
        llm = r.get("llm") or {}
        print(f"{r['mode']:8s} exit={r['exit']} contract={'ok' if r.get('contract_ok') else r.get('contract_errors')} "
              f"in_budget={r['within_budget']} cv_leader={r.get('cv_leader')} cv_ensemble={r.get('cv_ensemble')} "
              f"holdout_file={r.get('holdout_metric')} ok_exps={r.get('unique_ok_experiments')} "
              f"llm_calls={llm.get('calls')} cost={llm.get('cost_rub')}")


if __name__ == "__main__":
    main()
