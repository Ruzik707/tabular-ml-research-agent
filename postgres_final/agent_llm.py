"""Минимальный OpenAI-совместимый клиент (те же переменные окружения, что в baseline.py).

Без зависимостей: urllib. Ответ ждём как JSON в тексте — так надёжнее,
чем native tool calls у разных провайдеров.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLM:
    # Последний ответ — свой у каждого потока: в режиме --multi-agent роли спрашивают LLM параллельно.
    last_reasoning = property(lambda s: getattr(s._local, "reasoning", ""), lambda s, v: setattr(s._local, "reasoning", v))
    last_finish = property(lambda s: getattr(s._local, "finish", ""), lambda s, v: setattr(s._local, "finish", v))
    last_note = property(lambda s: getattr(s._local, "note", ""), lambda s, v: setattr(s._local, "note", v))
    last_prompt_tokens = property(lambda s: getattr(s._local, "prompt_tokens", 0),
                                  lambda s, v: setattr(s._local, "prompt_tokens", v))
    last_usage = property(lambda s: getattr(s._local, "usage", {}), lambda s, v: setattr(s._local, "usage", v))

    def __init__(self, timeout: float | None = None, max_total_tokens: int | None = None):
        self._local = threading.local()
        self._lock = threading.Lock()  # общий учёт токенов/рублей между потоками ролей
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        # Платформа может не передать OPENAI_MODEL (по инструкции он необязателен) — тогда без модели агент
        # молча ушёл бы в offline. Есть ключ -> модель организаторов по умолчанию.
        self.model = os.getenv("OPENAI_MODEL") or ("qwen/qwen3.8-27b" if self.api_key else "")
        self.base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        # Локальная Ollama: нативный /api/chat (можно выключить «thinking» и задать размер контекста).
        self.provider = os.getenv("AUTOML_PROVIDER") or ("ollama" if ":11434" in self.base_url else "openai")
        # AGENT_THINK=1 — включить рассуждения и сохранить их для llm_report.md (дольше и дороже, только для разбора).
        self.think = os.getenv("AGENT_THINK", "0") == "1"
        self.num_ctx = int(os.getenv("OLLAMA_NUM_CTX", 28672 if self.think else 16384))
        ollama = self.provider == "ollama"
        # Окно Qwen организаторов: 64k токенов входа и 8192 токена выхода за запрос (рассуждения входят в выход).
        # Для локальной Ollama окно = num_ctx (вход и выход вместе), ответ — прежние 4000.
        self.context_tokens = int(os.getenv("AGENT_CONTEXT_TOKENS") or (self.num_ctx if ollama else 64000))
        self.max_output_tokens = int(os.getenv("AGENT_MAX_OUTPUT_TOKENS") or (4000 if ollama else 8192))
        if not ollama:  # жёсткие пределы API: больше не бывает, даже если переменная окружения просит
            from agent_budget import INPUT_LIMIT, OUTPUT_LIMIT

            self.context_tokens = min(self.context_tokens, INPUT_LIMIT)
            self.max_output_tokens = min(self.max_output_tokens, OUTPUT_LIMIT)
        # рассуждения тратят тот же лимит ответа: у API больше 8192 не бывает
        self.think_tokens = int(os.getenv("AGENT_THINK_TOKENS") or (16000 if ollama else self.max_output_tokens))
        self.last_reasoning = ""
        self.last_finish = ""
        self.last_note = ""
        # Qwen организаторов по умолчанию «думает»: на коротком запросе 295 из 300 токенов ушли в reasoning, ответ
        # пустой; выходные токены в ~30 раз дороже входных. reasoning.enabled=false проверен на прокси — 0 токенов
        # рассуждений, тот же ответ. Переопределяется AGENT_EXTRA_BODY (например '{}' — вернуть рассуждения).
        try:
            default_body = json.dumps({"reasoning": {"enabled": self.think}})
            self.extra_body = json.loads(os.getenv("AGENT_EXTRA_BODY", default_body))
        except json.JSONDecodeError:
            self.extra_body = {}
        # ₽ на один запуск. 0 — без лимита (по умолчанию): у запусков на платформе нет лимита, кроме времени.
        # Для своих проверок лимит задаётся явно (AGENT_MAX_COST); при исчерпании раунды делает offline-плейбук.
        self.max_cost = float(os.getenv("AGENT_MAX_COST", 0))
        self.cost = 0.0
        # Схема ответа: у Ollama работает, а шлюз организаторов с ней терял features/extends_best и портил ключи
        # (0 из 3 целых ответов с рассуждениями, 1 из 3 без них; без схемы — 3 из 3). JSON проверяет pydantic.
        self.structured = os.getenv("AGENT_STRUCTURED", "1" if self.provider == "ollama" else "0") != "0"
        self.timeout = timeout or float(os.getenv("AGENT_LLM_TIMEOUT", 900 if self.provider == "ollama" else 240))
        # Лимит токенов по умолчанию выключен (0): единственный лимит — рубли (AGENT_MAX_COST). 400 тыс. токенов
        # отключали LLM при 11–17 ₽ из 25. AGENT_MAX_TOKENS > 0 — включить явно.
        self.max_total_tokens = int(max_total_tokens if max_total_tokens is not None else os.getenv("AGENT_MAX_TOKENS", 0))
        # Тариф шлюза, ₽ за 1 млн токенов: если провайдер не вернёт usage.cost, стоимость считаем сами —
        # иначе без лимита токенов расход ничем не был бы ограничен.
        self.price_in = float(os.getenv("AGENT_PRICE_IN", 7.0))
        self.price_out = float(os.getenv("AGENT_PRICE_OUT", 210.0))
        self.estimated_cost_calls = 0
        self.used_tokens = 0
        self.calls = 0
        self.last_prompt_tokens = 0

    # Символов на токен в промптах агента (русский текст + JSON): по 209 вызовам API медиана 2.78, минимум 2.44.
    CHARS_PER_TOKEN = 2.4

    def prompt_chars(self) -> int:
        """Лимит всего запроса в символах: AGENT_PROMPT_CHARS, иначе 36 000 для Ollama (окно 16k вместе с ответом),
        иначе 90% окна входа API по осторожной оценке символов на токен (64k токенов -> ~138 тыс. символов)."""
        if os.getenv("AGENT_PROMPT_CHARS"):
            return int(os.getenv("AGENT_PROMPT_CHARS"))
        if self.provider == "ollama":
            return 36000
        return int(self.context_tokens * self.CHARS_PER_TOKEN * 0.9)

    @property
    def available(self) -> bool:
        tokens_ok = self.max_total_tokens <= 0 or self.used_tokens < self.max_total_tokens
        cost_ok = self.max_cost <= 0 or self.cost < self.max_cost
        return bool(self.model) and tokens_ok and cost_ok

    def chat(self, messages: list[dict], max_tokens: int | None = None, temperature: float = 0.4, retries: int = 2,
             schema: dict | None = None) -> str:
        """schema — JSON Schema ответа: Ollama получает её в `format` (жёстко ограничивает вывод),
        OpenAI-совместимый API — в `response_format`, только при AGENT_STRUCTURED=1. Если провайдер отвергнет response_format/extra_body (HTTP 400) — повтор без них."""
        self.last_reasoning = self.last_finish = self.last_note = ""
        self.last_prompt_tokens = 0
        self.last_usage = {}
        max_tokens = min(max_tokens or self.max_output_tokens, self.max_output_tokens)
        think, answer_tokens = self.think, max_tokens
        if think:
            max_tokens = max(max_tokens, self.think_tokens)
            if self.provider != "ollama":
                max_tokens = min(max_tokens, self.max_output_tokens)  # жёсткий потолок выхода API
        if self.provider != "ollama":
            from agent_budget import count_tokens

            n_in, method = count_tokens(messages)
            if n_in > self.context_tokens:
                # не платим за заведомый отказ провайдера: запрос не влезет в окно входа
                raise LLMError(f"запрос ~{n_in} токенов ({method}) больше окна {self.context_tokens}")
        if not self.available:
            raise LLMError("LLM недоступна: нет OPENAI_MODEL или исчерпан бюджет токенов/рублей")
        if self.provider == "ollama":
            url = self.base_url.removesuffix("/v1") + "/api/chat"
            body = {"model": self.model, "messages": messages, "stream": False, "think": think,
                    "options": {"num_ctx": self.num_ctx, "num_predict": max_tokens, "temperature": temperature}}
            if schema is not None and self.structured:
                body["format"] = schema
        else:
            url = f"{self.base_url}/chat/completions"
            body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                    **self.extra_body}
            if schema is not None and self.structured:
                body["response_format"] = {"type": "json_schema",
                                           "json_schema": {"name": "proposal", "schema": schema}}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = None
        for attempt in range(retries + 1):
            try:
                request = urllib.request.Request(url,
                                                 data=json.dumps(body).encode("utf-8"), headers=headers)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                with self._lock:
                    self.calls += 1
                if self.provider == "ollama":
                    if "error" in data:
                        raise LLMError(f"Ollama: {data['error']}")
                    with self._lock:
                        self.used_tokens += int(data.get("prompt_eval_count", 0)) + int(data.get("eval_count", 0))
                    self.last_prompt_tokens = int(data.get("prompt_eval_count", 0))
                    message = data["message"]
                    content = self._remember(message, message.get("thinking"), data.get("done_reason"))
                    if not content.strip() and think and attempt < retries:
                        think = self._answer_without_thinking(body, answer_tokens)
                        continue
                    return content
                usage = data.get("usage") or {}
                if usage.get("cost") is not None:
                    call_cost = float(usage["cost"])  # прокси организаторов отдаёт стоимость в рублях
                else:
                    prompt_t = int(usage.get("prompt_tokens") or sum(len(m["content"]) for m in messages) / self.CHARS_PER_TOKEN)
                    out_t = int(usage.get("completion_tokens") or max_tokens)
                    call_cost = (prompt_t * self.price_in + out_t * self.price_out) / 1e6
                    self.estimated_cost_calls += 1
                with self._lock:
                    self.cost += call_cost
                    self.used_tokens += int(usage.get("total_tokens") or
                                            (sum(len(m["content"]) for m in messages) + max_tokens) // 3)
                self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)
                from agent_budget import calibrate, usage_breakdown

                self.last_usage = usage_breakdown(usage)
                calibrate(messages, self.last_prompt_tokens)
                message = data["choices"][0]["message"]
                content = self._remember(message, message.get("reasoning") or message.get("reasoning_content"),
                                         data["choices"][0].get("finish_reason"))
                if not content.strip() and think and attempt < retries and self.available:
                    think = self._answer_without_thinking(body, answer_tokens)
                    continue
                return content
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                last = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code == 400 and self.provider != "ollama" and ("response_format" in body or self.extra_body):
                    # провайдер не знает необязательных полей — убираем их и повторяем
                    body.pop("response_format", None)
                    for k in self.extra_body:
                        body.pop(k, None)
                    self.extra_body = {}
                    continue
                if exc.code == 400 and self.provider == "ollama" and think and "think" in detail.lower():
                    self.think = False  # модель не умеет рассуждать отдельно — работаем дальше без этого
                    think = self._answer_without_thinking(body, answer_tokens)
                    continue
                if exc.code < 500 and exc.code != 429:
                    break
                time.sleep(2 * (attempt + 1))
            # OSError: URLError, TimeoutError, обрыв соединения; HTTPException: RemoteDisconnected, IncompleteRead;
            # остальное — ответ неожиданной формы. Любой сбой LLM должен стать LLMError, а не остановить поиск.
            except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError, AttributeError) as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
        raise LLMError(f"LLM не ответила: {type(last).__name__}: {str(last)[:300]}".replace(self.api_key or "\0", "***"))

    def _remember(self, message: dict, reasoning, finish) -> str:
        """Запоминает рассуждения для журнала и возвращает сам ответ."""
        content = message.get("content") or ""
        if not reasoning:
            reasoning = "\n\n".join(re.findall(r"<think>(.*?)</think>", content, flags=re.DOTALL))
        if reasoning:
            self.last_reasoning = "\n\n".join(x for x in (self.last_reasoning, str(reasoning).strip()) if x)
        self.last_finish = str(finish or "")
        return content

    def _answer_without_thinking(self, body: dict, max_tokens: int) -> bool:
        """Рассуждения съели лимит или не поддержаны: тот же запрос без них, чтобы раунд не пропал."""
        if self.provider == "ollama":
            body["think"] = False
            body["options"]["num_predict"] = max_tokens
        else:
            if "reasoning" in body:
                body["reasoning"] = {"enabled": False}
            body["max_tokens"] = max_tokens
        self.last_note = "с рассуждениями ответа не было; сделан повторный запрос без рассуждений"
        return False


def extract_json(text: str) -> dict:
    """Достаём JSON-объект из ответа (убираем <think>, ```json и прочий текст)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced + ([text[text.index("{"): text.rindex("}") + 1]] if "{" in text and "}" in text else [])
    for chunk in candidates:
        try:
            value = json.loads(chunk)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    raise ValueError("в ответе нет валидного JSON-объекта")
