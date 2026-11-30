"""Отчёт о решениях LLM: что она видела, как рассуждала, что предложила и чем это кончилось.

Собирается только из файлов запуска (llm_calls.jsonl, experiments.jsonl, report.json), поэтому
работает и для прерванного запуска:  python agent_llm_report.py agent_runs/<время>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

MAX_REASONING = 20_000


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    # split("\n"), а не splitlines(): внутри JSON-строк могут быть U+2028 и подобные разделители.
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:  # оборванная последняя строка
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _fence(text: str, lang: str = "") -> str:
    ticks = "`" * max([3] + [len(m) + 1 for m in re.findall(r"`{3,}", text)])
    return f"{ticks}{lang}\n{text}\n{ticks}"


def _line(text, limit: int = 500) -> str:
    return " ".join(str(text if text is not None else "—").split())[:limit] or "—"


def _code(value, limit: int = 1500) -> str:
    text = _dump(value).replace("`", "'")
    return f"`{text[:limit]}`" + (" … обрезано" if len(text) > limit else "")


def _facts(call: dict) -> list[str]:
    """Главное из запроса: факты хоста и диагностика лучшей модели (полный запрос — в llm_calls.jsonl)."""
    try:
        payload = json.loads(call.get("request", ""))
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(payload, dict):
        return []
    out = [f"- {_line(f)}" for f in payload.get("host_findings") or []]
    best = payload.get("best") or {}
    if best:
        out.append(f"- Лучшая модель на тот момент: {best.get('id')}, score {best.get('score')}")
        if best.get("diagnostics"):
            out += ["", "<details><summary>Диагностика ошибок, которую видела LLM</summary>", "",
                    _fence(json.dumps(best["diagnostics"], ensure_ascii=False, indent=1)[:6000], "json"), "", "</details>"]
    return out


def _call_section(call: dict) -> list[str]:
    head = f"**Вызов LLM №{call.get('call', '?')}**: {call.get('seconds', '?')} с, промпт {call.get('prompt_tokens', '?')} токенов"
    if call.get("finish_reason"):
        head += f", завершение: {call['finish_reason']}"
    out = [head]
    if call.get("error"):
        out += ["", f"Ошибка вызова: {_line(call['error'])}"]
    reasoning = call.get("reasoning") or ""
    if reasoning:
        cut = f"\n… обрезано, всего {len(reasoning)} символов" if len(reasoning) > MAX_REASONING else ""
        out += ["", f"<details><summary>Рассуждения LLM ({len(reasoning)} символов)</summary>", "",
                _fence(reasoning[:MAX_REASONING] + cut), "", "</details>"]
    else:
        out += ["", "Рассуждений нет: выключены (`AGENT_THINK=1` включает) или провайдер их не вернул."]
    if call.get("note"):
        out += ["", f"Примечание: {_line(call['note'])}"]
    return out


def _experiment(index: int, proposed: dict, record: dict | None, skipped: str | None) -> list[str]:
    out = [f"#### Предложение {index + 1}", "",
           f"- **Гипотеза:** {_line(proposed.get('hypothesis'))}",
           f"- **Ожидание:** {_line(proposed.get('expected'))}",
           f"- **Предложенная спецификация:** {_code(proposed.get('spec'))}"]
    if record is None:
        return out + [f"- **Решение агента:** не запускалось — {skipped or 'запуск прерван или причина не записана'}", ""]
    out.append(f"- **Что реально изменилось ({record.get('id')}):** {_code(record.get('applied'))}")
    if record.get("status") != "ok":
        return out + [f"- **Решение агента:** отклонено с ошибкой — {_line(record.get('error'))}", ""]
    before = record.get("best_before") or {}
    out.append(f"- **Метрика:** {before.get('score', '—')} ({before.get('id', '—')}) → {record.get('score')}; "
               f"разница {record.get('delta_vs_best')}; по фолдам {record.get('fold_scores')}")
    vs = record.get("vs_base")
    if vs:
        out.append(f"- **Относительно модели, которую видела LLM ({vs['id']}, {vs['score']}):** разница {vs['delta']} — гипотеза "
                   + ("подтвердилась" if vs["confirmed"] else "не подтвердилась")
                   + " (лучшая сменилась, пока LLM думала, или гипотеза проверялась на быстрой LightGBM)")
    return out + [f"- **Решение агента:** {record.get('verdict')}", ""]


def build(run_dir) -> str:
    run_dir = Path(run_dir)
    calls = _read_jsonl(run_dir / "llm_calls.jsonl")
    journal = _read_jsonl(run_dir / "experiments.jsonl")
    try:
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        report = {}
    by_call = {c["call"]: c for c in calls if "call" in c}
    records = {r["id"]: r for r in journal if "id" in r}
    rounds = [r for r in journal if "round" in r and "researcher" in r]
    skipped = {(r["round"], s["index"]): s["reason"] for r in journal for s in r.get("skipped", [])}
    by_slot = {(r["proposal"]["round"], r["proposal"]["index"]): r for r in records.values() if r.get("proposal")}

    out = ["# Отчёт о решениях LLM", ""]
    if not report:
        out += ["> Запуск не завершён: report.json нет, итог ниже неполный.", ""]
    task = report.get("task") or {}
    if task:
        out.append(f"Метрика: **{task.get('metric')}** ({'больше' if task.get('maximize') else 'меньше'} — лучше).  ")
    llm = report.get("llm") or {}
    if llm:
        out.append(f"LLM: {llm.get('model')}, ответов {llm.get('calls')}, токенов {llm.get('tokens')}, {llm.get('cost_rub')} ₽.")
    out += ["", "> Рассуждения и гипотезы — слова модели, они не доказывают причину предложения. "
                "Решение принимает агент по метрике на своей валидации.", "",
            "## Кто дал результат", "",
            "| Источник | Опытов | Успешно | Ошибок | Стали лучшими |", "|---|---|---|---|---|"]
    for source in sorted({str(r.get("source")) for r in records.values()}):
        rs = [r for r in records.values() if str(r.get("source")) == source]
        ok = sum(r.get("status") == "ok" for r in rs)
        wins = sum(str(r.get("verdict", "")).startswith("улучшение") for r in rs)
        out.append(f"| {source} | {len(rs)} | {ok} | {len(rs) - ok} | {wins} |")

    hyps = [r for r in journal if r.get("kind") == "hypothesis"]
    if hyps:  # память гипотез (новый формат); старые журналы без этих записей читаются как раньше
        counts: dict[str, int] = {}
        for h in hyps:
            counts[h.get("status", "?")] = counts.get(h.get("status", "?"), 0) + 1
        out += ["", "## Исходы гипотез", "",
                "improved/worse/equal/mixed — измерено относительно базы на тех же фолдах; not_run — не обучалось "
                "(очередь, бюджет, конец поиска) и не считается свидетельством против идеи.", "",
                "| Исход | Гипотез |", "|---|---|"]
        out += [f"| {k} | {v} |" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]
    reviews = [r for r in journal if r.get("kind") == "review"]
    if reviews:
        changed = sum(bool(r.get("revised_to")) for r in reviews)
        out += ["", f"Ревьюер: {len(reviews)} вызовов, изменил постановку опыта {changed} раз, "
                    f"{round(sum(r.get('seconds') or 0 for r in reviews))} с."]
    gen = [r for r in journal if r.get("kind") == "generated_op"]
    if gen:
        out += ["", "Автор кода: " + ", ".join(f"{_line((r.get('idea') or {}).get('name'), 60)} — {r.get('status')}"
                                             for r in gen)]
    out += ["", "## Финальное решение", ""]
    if report:
        best = report.get("best") or {}
        out += [f"Лучшая одиночная модель: **{best.get('id')}**, score {best.get('score')}.", ""]
        out += [f"- {_line(n)}" for n in report.get("final_notes") or []]
        counts = report.get("final_counts") or {}
        for member in report.get("final_members") or []:
            r = records.get(member, {})
            out.append(f"- **{member}** (источник: {r.get('source', '?')}, вес {counts.get(member, '?')}, "
                       f"score {r.get('score')}): {_line(r.get('hypothesis'))}")
        lost = [m for m in counts if m not in (report.get("final_members") or [])]
        if lost:
            out.append(f"- **Отобраны, но не вошли в финал** (не хватило времени или дообучение упало, см. agent.log): {', '.join(lost)}")
        out += ["", "Источник показывает, кто предложил последний шаг; признаки внутри модели могли прийти из прежних опытов.", ""]

    out += ["## Раунды", ""]
    shown = set()
    for r in rounds:
        numbers = r.get("llm_calls") or []
        shown.update(numbers)
        out += [f"### Раунд {r['round']} — {r['researcher']}", ""]
        for i, n in enumerate(numbers):
            call = by_call.get(n, {"call": n})
            facts = _facts(call) if i == 0 else []
            if facts:
                out += ["**Что видела LLM:**", "", *facts, ""]
            out += [*_call_section(call), ""]
        if r.get("llm_error"):
            out += [f"LLM не дала предложения: {_line(r['llm_error'])}. Раунд сделал offline-плейбук.", ""]
        out += [f"**Анализ ({r['researcher']}):** {_line(r.get('analysis'), 2000)}", ""]
        if r.get("stop"):
            out += ["Исследователь попросил остановить поиск (stop=true).", ""]
        for i, proposed in enumerate(r.get("experiments") or []):
            out += _experiment(i, proposed, by_slot.get((r["round"], i)), skipped.get((r["round"], i)))
    orphans = [c for c in calls if c.get("call") not in shown]
    if orphans:
        out += ["## Вызовы без раунда", "", "Ответ не успел попасть в решение либо запуск записан старой версией.", ""]
        for c in orphans:
            out += [*_call_section(c), "", _fence(str(c.get("response", ""))[:6000]), ""]
    return "\n".join(out)


def write(run_dir) -> Path:
    path = Path(run_dir) / "llm_report.md"
    path.write_text(build(run_dir), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write(sys.argv[1]))
