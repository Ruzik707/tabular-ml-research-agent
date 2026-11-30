"""Общий бюджет одного вызова API для всех LLM-ролей (data, model, ревьюер, автор кода).

Жёсткие пределы API организаторов: вход ≤ 64 000 токенов, выход (ответ + reasoning) ≤ 8 192 токенов.

Счёт токенов:
- если доступен совместимый токенизатор (AGENT_TOKENIZER_FILE — tokenizer.json модели, библиотека `tokenizers`),
  считаем им — method="tokenizer";
- иначе — консервативная оценка по символам (2.4 символа на токен по 209 вызовам API, минимум был 2.44) с запасом
  10% — method="estimate". Это ОЦЕНКА, а не измерение: в журнал так и пишется. После каждого ответа API известно
  фактическое prompt_tokens — коэффициент символов на токен подстраивается в осторожную сторону (calibrate).

fit_payload урезает запрос по шагам (сначала далёкая история и лишние детали профиля), сохраняя базу, контракт
ответа и результаты нужных фолдов: шаги передаёт вызывающий код, неурезаемые поля он просто не трогает.
"""

from __future__ import annotations

import json
import os
import threading

INPUT_LIMIT = 64_000
OUTPUT_LIMIT = 8_192

_CHARS_PER_TOKEN = [2.4]  # осторожная оценка; только уменьшается по фактам API
_LOCK = threading.Lock()
_TOKENIZER = [None, False]  # (объект, уже пробовали)


class TruncatedResponse(ValueError):
    """Ответ оборван по лимиту выхода (finish_reason=length): исполняемых задач из него не создаём."""


def _tokenizer():
    if _TOKENIZER[1]:
        return _TOKENIZER[0]
    _TOKENIZER[1] = True
    path = os.getenv("AGENT_TOKENIZER_FILE")
    if path and os.path.isfile(path):
        try:
            from tokenizers import Tokenizer  # type: ignore

            _TOKENIZER[0] = Tokenizer.from_file(path)
        except Exception:  # noqa: BLE001 — нет библиотеки или файла: остаётся оценка
            _TOKENIZER[0] = None
    return _TOKENIZER[0]


def count_tokens(messages: list[dict]) -> tuple[int, str]:
    """(токенов, method): method = tokenizer | estimate. Оценка завышена намеренно (запас 10% + служебные токены)."""
    text_parts = [str(m.get("content", "")) for m in messages]
    tok = _tokenizer()
    if tok is not None:
        try:
            n = sum(len(tok.encode(t).ids) for t in text_parts) + 8 * len(messages)
            return n, "tokenizer"
        except Exception:  # noqa: BLE001
            pass
    chars = sum(len(t) for t in text_parts)
    return int(chars / _CHARS_PER_TOKEN[0] * 1.1) + 16 * len(messages), "estimate"


def calibrate(messages: list[dict], prompt_tokens: int | None) -> None:
    """Фактическое число токенов от API: если символов на токен меньше, чем мы думали, — оценка становится строже."""
    if not prompt_tokens:
        return
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    if chars < 2000:
        return
    ratio = chars / prompt_tokens
    with _LOCK:
        if ratio < _CHARS_PER_TOKEN[0]:
            _CHARS_PER_TOKEN[0] = max(1.2, ratio * 0.97)


def input_limit() -> int:
    return min(INPUT_LIMIT, int(os.getenv("AGENT_CONTEXT_TOKENS") or INPUT_LIMIT))


def output_limit() -> int:
    return min(OUTPUT_LIMIT, int(os.getenv("AGENT_MAX_OUTPUT_TOKENS") or OUTPUT_LIMIT))


def fit_payload(system: str, payload: dict, steps: list, limit_tokens: int | None = None) -> tuple[list[dict], dict]:
    """Собирает messages [system, user=JSON payload] и урезает payload шагами, пока не влезет в лимит входа.

    steps — список (имя, функция(payload)), от наименее ценного к более ценному. Возвращает (messages, info):
    info = {input_tokens, method, limit, trimmed: [имена шагов], fits: bool}. fits=False — даже после всех шагов
    запрос не влез: вызывающий код не отправляет его (не платим за заведомый отказ)."""
    limit = int((limit_tokens or input_limit()) * 0.95)
    dump = lambda: json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))  # noqa: E731
    messages = [{"role": "system", "content": system}, {"role": "user", "content": dump()}]
    tokens, method = count_tokens(messages)
    trimmed = []
    for name, step in steps:
        if tokens <= limit:
            break
        try:
            step(payload)
        except Exception:  # noqa: BLE001 — шаг урезания не должен ронять запрос
            continue
        trimmed.append(name)
        messages[1]["content"] = dump()
        tokens, method = count_tokens(messages)
    return messages, {"input_tokens": tokens, "method": method, "limit": limit, "trimmed": trimmed,
                      "fits": tokens <= limit}


def usage_breakdown(usage: dict | None) -> dict:
    """Доступная разбивка usage: вход, выход, reasoning (если провайдер её отдаёт), кэш, стоимость."""
    usage = usage or {}
    out = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost") if usage.get(k) is not None}
    details = usage.get("completion_tokens_details") or {}
    if details.get("reasoning_tokens") is not None:
        out["reasoning_tokens"] = details["reasoning_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        out["cached_tokens"] = cached
    return out
