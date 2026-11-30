"""Выборочный ревьюер гипотез (этап 2, флаг --review / AGENT_REVIEW=1).

Место в потоке: после дешёвых проверок хоста (формат, поля роли, база, дубль, бюджет) и до очереди.
Дубли, невалидные поля и заведомо не помещающиеся в бюджет задачи на платное ревью не попадают.

Ревьюер подключается только если (причина пишется в журнал):
- expensive  — ожидаемое время опыта велико для оставшегося бюджета (по измеренным длительностям семейства);
- dependent  — изменения зависят друг от друга (два аспекта с interaction, смена семейства вместе с
               преобразованием таргета/весами, offset);
- contradiction — утверждение противоречит доступной диагностике или текст не совпадает с конфигурацией (exp_065).
Обычное одиночное изменение идёт напрямую.

Ограничения: таймаут одного ревью, общий лимит запросов, одна доработка на гипотезу, отдельный слот
параллельности (ревью не забирает пропускную способность у ролей и финала). Сбой ревью — исходная валидная идея
идёт обычным путём. После ревью переписки с data/model нет: ревьюер отвечает хосту, хост проверяет снова.
"""

from __future__ import annotations

import json
import os
import threading
import time

import numpy as np

from agent_budget import TruncatedResponse, fit_payload, output_limit
from agent_llm import extract_json
from agent_memory import text_config_mismatch
from agent_schemas import ReviewAnswer, review_json_schema

REVIEW_PROMPT = """[role=reviewer] Ты — ревьюер ОДНОЙ гипотезы в автономном AutoML-агенте. Хост уже проверил формат, базу и
дубли. Тебя позвали по причине из поля review_reasons. Ответь, как честно и дёшево проверить гипотезу:
- keep — проверить как есть;
- refine — уточнить изменение (тот же смысл, но конфигурация точнее соответствует тексту гипотезы / сравнение честнее);
- cheaper — более дешёвая проверка той же гипотезы (например, на быстрой базе или по одному аспекту).
change (для refine/cheaper) — изменение ТОЙ ЖЕ базы в тех же полях роли, что и исходное. Не придумывай новые идеи.
Похожие записи памяти — с других баз или прошлых опытов: эффект той же операции на другой базе может отличаться.
Ответ — ТОЛЬКО JSON: {"decision": "keep|refine|cheaper", "reason": "…", "change": {…}, "comparison": "…"}. По-русски."""


def expected_seconds(agent, family: str | None) -> float:
    """Ожидаемое время опыта: медиана измеренных длительностей семейства, иначе медиана всех опытов."""
    mem = getattr(agent, "memory", None)
    times = mem.family_seconds(family) if mem is not None else []
    if not times:
        times = [h["seconds"] for h in agent.history if h.get("status") == "ok" and (h.get("spec") or {}).get("family") == family]
    return float(np.median(times)) if times else float(agent._avg_experiment_seconds())


def search_seconds_left(agent) -> float:
    return max(0.0, agent.remaining - agent._refit_estimate() - 10)


def review_reasons(agent, role: str, change: dict, base_spec: dict, spec: dict, aspects: list, item: dict) -> list[str]:
    reasons = []
    left = search_seconds_left(agent)
    exp_s = expected_seconds(agent, spec.get("family"))
    share = float(os.getenv("AGENT_REVIEW_EXPENSIVE_SHARE", 0.08))
    if left > 0 and exp_s > share * left:
        reasons.append(f"expensive: ожидается ~{exp_s:.0f}s при {left:.0f}s поиска (> {share:.0%})")
    family_changed = change.get("family") and change["family"] != base_spec.get("family")
    tied = [k for k in ("target_transform", "offset", "class_weight") if k in change and change[k] != base_spec.get(k, "none")]
    if len(aspects) >= 2:
        reasons.append(f"dependent: {len(aspects)} аспекта вместе ({', '.join(aspects)[:120]})")
    elif family_changed and tied:
        reasons.append(f"dependent: смена семейства вместе с {tied}")
    if role == "data":
        from agent_features import OPS_DOC, TARGET_OPS_DOC

        text = " ".join(str(item.get(k) or "") for k in ("hypothesis", "expected_effect"))
        mismatch = text_config_mismatch(text, change, agent.all_X.columns, list(OPS_DOC) + list(TARGET_OPS_DOC))
        if mismatch:
            reasons.append("contradiction: " + "; ".join(mismatch)[:200])
    else:
        skew = (agent.profile.get("target") or {}).get("skew")
        if change.get("target_transform") not in (None, "none") and skew is not None and abs(skew) < 1.0:
            reasons.append(f"contradiction: преобразование таргета при skew {skew}")
        diag = (agent.best or {}).get("diagnostics") or {}
        fvv = diag.get("fit_vs_valid") or {}
        if isinstance(fvv, dict) and "overfit" in json.dumps(fvv, ensure_ascii=False).lower():
            capacity = {"num_leaves", "max_depth", "depth", "max_leaf_nodes"} & set(change.get("params") or {})
            if capacity:
                reasons.append("contradiction: диагностика говорит о переобучении, а изменение трогает ёмкость модели")
    return reasons


class Reviewer:
    def __init__(self, llm, log, run_dir=None):
        self.llm, self.log, self.run_dir = llm, log, run_dir
        self.max_requests = int(os.getenv("AGENT_REVIEW_MAX", 20))
        self.timeout = float(os.getenv("AGENT_REVIEW_TIMEOUT", 120))
        self.requests = 0
        self.lock = threading.Lock()  # один ревью за раз, отдельно от слотов ролей
        self.stats = {"requests": 0, "ok": 0, "changed": 0, "keep": 0, "refine": 0, "cheaper": 0, "timeout": 0,
                      "invalid_response": 0, "llm_error": 0, "seconds": 0.0, "skipped_limit": 0,
                      "reasons": {"expensive": 0, "dependent": 0, "contradiction": 0}}

    def can_review(self) -> bool:
        return self.llm is not None and self.llm.available and self.requests < self.max_requests

    def review(self, payload: dict) -> dict:
        """Синхронный вызов (идёт в отдельном потоке поиска). Исключение = сбой ревью."""
        def trim_memory(p):
            mem = p.get("comparable_memory") or {}
            for k in ("similar_on_other_bases", "useful_results", "recent_rejections"):
                mem.pop(k, None)

        messages, info = fit_payload(REVIEW_PROMPT, payload,
                                     [("profile", lambda p: p.pop("data_summary", None)), ("memory", trim_memory)])
        if not info["fits"]:
            raise ValueError(f"запрос ревью не влезает в окно входа ({info['input_tokens']} токенов, {info['method']})")
        started = time.time()
        text = self.llm.chat(messages, max_tokens=min(2000, output_limit()), schema=review_json_schema())
        finish = self.llm.last_finish
        if self.run_dir is not None:
            with open(self.run_dir / "llm_calls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"call": f"review:{payload.get('proposal_id')}", "role": "reviewer",
                                    "seconds": round(time.time() - started, 1), "input": info,
                                    "usage": self.llm.last_usage, "finish_reason": finish,
                                    "request": messages[-1]["content"], "response": text}, ensure_ascii=False) + "\n")
        if finish == "length":
            raise TruncatedResponse("ответ ревьюера оборван по лимиту выхода")
        return ReviewAnswer.model_validate(extract_json(text)).model_dump()
