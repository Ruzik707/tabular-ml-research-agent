"""Разбор гипотез LLM и упоров в лимиты по папке запуска (agent_runs/<время> или run_dir).

python scripts/analyze_hypotheses.py RUN_DIR [RUN_DIR ...] [--samples 8]

Гипотезы (оба режима):
- опора на факты: числа из observation/hypothesis, которые реально есть в запросе к LLM (не выдуманы),
  и упомянутые столбцы, которые есть в данных;
- соответствие гипотезы и spec: обещанное в тексте (log1p, частоты, пропуски, семейство, веса...) есть в изменении;
- исход: принят/шум/не лучше/дубликат/ошибка; выигрыш относительно базы и его согласованность по фолдам.
Лимиты: токены и рубли против лимитов, размер промпта против окна, обрезанные ответы (finish=length),
таймауты/ошибки, сброшенные предложения (очередь, лимит на ответ), раунды, отданные плейбуку из-за темпа расходов.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

WINDOW_TOKENS = 64000
OUTPUT_TOKENS = 8192

# слово в гипотезе -> признак того, что это есть в изменении spec
PROMISES = {
    r"log1p|логарифм": lambda c: "log1p" in c,
    r"частот": lambda c: "freq_encode" in c,
    r"пропуск|missing": lambda c: "missing_flags" in c or "to_nan" in c,
    r"отношени|ratio|делени": lambda c: "ratio" in c,
    r"дискрет|бин|квантил": lambda c: '"bin"' in c,
    r"групп|group_stats|внутри": lambda c: "group_stats" in c,
    r"target.?encod|среднее таргет|te по": lambda c: "target_encode" in c,
    r"лаг|прошл\w+ период": lambda c: "target_lag" in c or '"lag"' in c,
    r"catboost": lambda c: "catboost" in c,
    r"xgboost": lambda c: "xgboost" in c,
    r"lightgbm": lambda c: "lightgbm" in c or "num_leaves" in c,
    r"histgb|histgradient": lambda c: "histgb" in c,
    r"линейн|ridge|lasso|логистич": lambda c: "linear" in c or "alpha" in c or "penalty" in c or '"C"' in c,
    r"вес\w* класс|balanced": lambda c: "class_weight" in c,
    r"регуляриз": lambda c: any(k in c for k in ("reg_", "l2_", "alpha", "lambda", "penalty", '"C"', "l1_")),
    r"learning.?rate|темп обучения|скорост\w+ обучения": lambda c: "learning_rate" in c,
    r"глубин|depth": lambda c: "depth" in c or "num_leaves" in c or "max_leaf" in c,
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def numbers(text: str) -> list[str]:
    return [n for n in re.findall(r"\d+[.,]\d+|\d{2,}", text or "") if not re.fullmatch(r"0+", n)]


def analyze(run: Path, samples: int) -> dict:
    journal = read_jsonl(run / "experiments.jsonl")
    calls = read_jsonl(run / "llm_calls.jsonl")
    report = json.loads((run / "report.json").read_text(encoding="utf-8")) if (run / "report.json").exists() else {}
    context = json.loads((run / "context.json").read_text(encoding="utf-8")) if (run / "context.json").exists() else {}
    log = (run / "agent.log").read_text(encoding="utf-8", errors="replace") if (run / "agent.log").exists() else ""
    columns = set((context.get("profile") or {}).get("features", {}))
    records = {r["id"]: r for r in journal if "id" in r}
    maximize = (report.get("task") or {}).get("maximize", True)
    sign = 1 if maximize else -1
    requests = {}
    for c in calls:
        requests.setdefault(c.get("request_id") or c.get("call"), "")
        requests[c.get("request_id") or c.get("call")] += c.get("request", "")

    # ---- гипотезы: multi-agent (proposal) и контроль (round.experiments -> record.proposal)
    hyps = []
    for j in journal:
        if j.get("kind") == "proposal" and j.get("status") not in (None, "not_run"):
            rec = next((r for r in records.values() if r.get("proposal_id") == j.get("proposal_id")), None)
            hyps.append({"role": j.get("role"), "hypothesis": j.get("hypothesis") or "", "observation": j.get("observation") or "",
                         "change": j.get("change"), "status": j.get("status"), "reason": j.get("reason"), "record": rec,
                         "request": requests.get(j.get("request_id"), "")})
    by_slot = {(r["proposal"]["round"], r["proposal"]["index"]): r for r in records.values() if r.get("proposal")}
    call_text = {c.get("call"): c.get("request", "") for c in calls}
    for j in journal:
        if "round" in j and j.get("researcher") == "llm" and j.get("experiments"):
            req = "".join(call_text.get(n, "") for n in j.get("llm_calls") or [])
            for i, e in enumerate(j["experiments"]):
                rec = by_slot.get((j["round"], i))
                hyps.append({"role": "single", "hypothesis": e.get("hypothesis") or "", "observation": e.get("expected") or "",
                             "change": e.get("spec"), "status": "run" if rec else "not_run", "record": rec, "request": req})

    rows = []
    for h in hyps:
        text = f"{h['hypothesis']} {h['observation']}"
        change = json.dumps(h["change"], ensure_ascii=False)
        nums = numbers(text)
        grounded = [n for n in nums if n in h["request"] or n.replace(",", ".") in h["request"]]
        named = {c for c in columns if len(c) > 2 and c in text}
        promised = [p for p in PROMISES if re.search(p, h["hypothesis"], re.I)]
        kept = [p for p in promised if PROMISES[p](change)]
        rec = h["record"] or {}
        vs = rec.get("vs_base") or {}
        gain = vs.get("delta") if vs.get("delta") is not None else rec.get("delta_vs_best")
        deltas = vs.get("fold_deltas") or []
        rows.append({**h, "nums": len(nums), "grounded": len(grounded), "named_cols": len(named),
                     "promised": len(promised), "kept": len(kept),
                     "outcome": rec.get("outcome") or (h["status"] if h["status"] != "run" else rec.get("status")),
                     "gain": None if gain is None else gain * sign,
                     "fold_agree": None if not deltas else sum(d * sign > 0 for d in deltas) / len(deltas)})

    def share(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 3) if xs else None

    executed = [r for r in rows if r["outcome"] in ("improved", "noise", "no_improvement")]
    summary_h = {
        "proposals": len(rows),
        "by_role": dict(Counter(r["role"] for r in rows)),
        "status": dict(Counter(r["outcome"] or r["status"] for r in rows)),
        "with_numbers_share": share(r["nums"] > 0 for r in rows),
        "numbers_grounded_share": share(r["grounded"] / r["nums"] for r in rows if r["nums"]),
        "mentions_real_column_share": share(r["named_cols"] > 0 for r in rows),
        "spec_matches_promise_share": share(r["kept"] / r["promised"] for r in rows if r["promised"]),
        "executed": len(executed),
        "better_than_base_share": share((r["gain"] or 0) > 0 for r in executed),
        "accepted_share": share(r["outcome"] == "improved" for r in executed),
        "median_gain_vs_base": None if not executed else round(statistics.median(r["gain"] or 0 for r in executed), 6),
        "fold_consistent_gain_share": share(r["fold_agree"] == 1 for r in executed if r["fold_agree"] is not None),
    }
    by_role = {}
    for role in sorted({r["role"] for r in rows}):
        ex = [r for r in executed if r["role"] == role]
        by_role[role] = {"proposals": sum(r["role"] == role for r in rows), "executed": len(ex),
                         "better_than_base": sum((r["gain"] or 0) > 0 for r in ex), "accepted": sum(r["outcome"] == "improved" for r in ex),
                         "median_gain": None if not ex else round(statistics.median(r["gain"] or 0 for r in ex), 6)}
    themes = Counter()
    for r in rows:
        for p in PROMISES:
            if re.search(p, r["hypothesis"], re.I):
                themes[p.split("|")[0]] += 1

    # ---- лимиты
    llm = report.get("llm") or {}
    prompt_tokens = [c.get("prompt_tokens") or 0 for c in calls]
    finish = Counter(c.get("finish_reason") or "?" for c in calls)
    limits = {
        "tokens_used": llm.get("tokens"), "cost_rub": llm.get("cost_rub"), "llm_calls": llm.get("calls"),
        "token_cap_hit": "исчерпан бюджет токенов" in log or "LLM недоступна" in log,
        "pace_throttled_rounds": log.count("Темп расходов"),
        "max_prompt_tokens": max(prompt_tokens) if prompt_tokens else None,
        "prompt_share_of_window": round(max(prompt_tokens) / WINDOW_TOKENS, 3) if prompt_tokens else None,
        "median_prompt_tokens": int(statistics.median(prompt_tokens)) if prompt_tokens else None,
        "finish_reasons": dict(finish), "truncated_answers": finish.get("length", 0),
        "call_errors": sum(bool(c.get("error")) for c in calls),
        "role_timeouts": sum(j.get("status") == "timeout" for j in journal if j.get("kind") == "role_request"),
        "invalid_responses": sum(j.get("status") == "invalid_response" for j in journal if j.get("kind") == "role_request")
        + sum(bool(j.get("llm_error")) for j in journal if "round" in j and j.get("researcher")),
        "dropped_proposals": dict(Counter(j.get("reason", "")[:30] for j in journal
                                          if j.get("kind") == "proposal" and j.get("status") == "dropped")),
        "skipped_in_rounds": sum(len(j.get("skipped", [])) for j in journal),
        "elapsed": report.get("elapsed_seconds"),
    }
    examples = sorted([r for r in rows if r["outcome"] in ("improved", "noise", "no_improvement", "invalid_spec")],
                      key=lambda r: -(r["gain"] or -1))
    pick = examples[:samples // 2] + examples[-(samples - samples // 2):] if len(examples) > samples else examples
    return {"run": str(run), "mode": report.get("mode"), "hypotheses": summary_h, "by_role": by_role,
            "themes": dict(themes.most_common(10)), "limits": limits,
            "examples": [{"role": r["role"], "outcome": r["outcome"], "gain": r["gain"], "fold_agree": r["fold_agree"],
                          "hypothesis": r["hypothesis"][:200], "observation": r["observation"][:160],
                          "change": json.dumps(r["change"], ensure_ascii=False)[:160], "reason": (r.get("reason") or "")[:120]}
                         for r in pick]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()
    out = [analyze(Path(r), args.samples) for r in args.runs]
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
