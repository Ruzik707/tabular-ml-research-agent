"""Тестовый OpenAI-совместимый LLM-сервер для режима --multi-agent (и для контрольного режима).

Запуск: python tests/fake_multi_llm_server.py PORT [DELAY_SECONDS] [--chaos]
- роль определяется по метке [role=data] / [role=model] в системном промпте; без метки — ответ в старом
  формате (контрольный режим), с теми же идеями, что и у ролей, чтобы сравнение проверяло механику поиска;
- предложения строятся из того, что видно в запросе (портфель баз, профиль признаков), детерминированно;
- --chaos: второй ответ роли data — битый текст (и на повтор тоже) => invalid_response; второй ответ роли
  model приходит через FAKE_SLOW секунд (по умолчанию 60) => таймаут роли; плюс повтор и несуществующий столбец.
Это проверка работы системы, а не качество гипотез: «идеи» сервера — перебор операций по кругу.
"""

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAOS = "--chaos" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DELAY = float(ARGS[1]) if len(ARGS) > 1 else 0.0
SLOW = float(__import__("os").getenv("FAKE_SLOW", 60))
lock = threading.Lock()
calls = {"data": 0, "model": 0, "single": 0}
history: dict[str, list] = {"data": []}


def payload_of(messages):
    for m in reversed(messages):
        if m["role"] == "user":
            try:
                return json.loads(m["content"])
            except json.JSONDecodeError:
                continue
    return {}


def columns(payload):
    prof = payload.get("data_profile") or {}
    lines = next((v for k, v in prof.items() if k.startswith("features")), [])
    num, cat, miss = [], [], []
    for line in lines:
        name, _, rest = line.partition(": ")
        (cat if rest.startswith(("category", "object")) else num).append(name)
        if "miss=" in rest:
            miss.append(name)
    return num, cat, miss


def data_ideas(payload, n):
    num, cat, miss = columns(payload)
    num = [c for c in num if not re.search(r"(^id$|_id$)", c)]
    ideas = []
    for c in cat[:4]:
        ideas.append(("частотное кодирование категории", f"категория {c} в профиле", {"op": "freq_encode", "cols": [c]}))
    if miss:
        ideas.append(("индикаторы пропусков", f"пропуски в {miss[:3]}", {"op": "missing_flags", "cols": miss[:10]}))
    for c in num[:3]:
        ideas.append(("log1p тяжёлого хвоста", f"range признака {c}", {"op": "log1p", "cols": [c]}))
    if len(num) >= 2:
        ideas.append(("отношение двух числовых", f"{num[0]} и {num[1]} в топе важности", {"op": "ratio", "pairs": [[num[0], num[1]]]}))
        ideas.append(("статистики строки", "числовые признаки одной шкалы", {"op": "row_stats", "cols": num[:4], "name": "fake"}))
    for c in num[:2]:
        ideas.append(("квантильная дискретизация", f"нелинейность по {c}", {"op": "bin", "cols": [c], "q": 8}))
    return ideas[n % max(len(ideas), 1):] + ideas[:n % max(len(ideas), 1)]


PARAMS = {"lightgbm": [{"num_leaves": 15}, {"num_leaves": 63, "min_child_samples": 10}, {"learning_rate": 0.05}],
          "catboost": [{"depth": 4}, {"depth": 8}], "xgboost": [{"max_depth": 4}, {"max_depth": 8}],
          "histgb": [{"max_leaf_nodes": 15}, {"learning_rate": 0.2}], "extratrees": [{"min_samples_leaf": 3}],
          "linear": [{}]}


def model_ideas(payload, n):
    task = payload.get("task") or {}
    focus = next((b for b in payload.get("portfolio", []) if b["id"] == payload.get("focus_base_id")), None) or {}
    fam = (focus.get("spec") or {}).get("family", "lightgbm")
    ideas = []
    for p in PARAMS.get(fam, [{}]):
        if p:
            ideas.append((f"тюнинг {fam}: {p}", f"fit_vs_valid у базы {focus.get('id')}", {"params": p}))
    others = [f for f in ("histgb", "xgboost", "lightgbm", "linear") if f != fam]
    for f in others:
        ideas.append((f"смена семейства на {f}", f"results_by_family: {f} ещё мало проверен", {"family": f}))
    if task.get("task_type") == "classification":
        ideas.append(("мягкие веса классов", "per_class: слабые редкие классы", {"class_weight": "sqrt_balanced"}))
    else:
        ideas.append(("log1p таргета", "skew таргета в data_summary", {"target_transform": "log1p"}))
    return ideas[n % len(ideas):] + ideas[:n % len(ideas)]


def role_answer(role, payload, n):
    focus = payload.get("focus_base_id")
    ids = [b["id"] for b in payload.get("portfolio", [])]
    proposals = []
    if role == "data":
        focus_spec = next((b["spec"] for b in payload.get("portfolio", []) if b["id"] == focus), {})
        have = {json.dumps(o, sort_keys=True) for o in focus_spec.get("features", [])}
        for hyp, obs, op in data_ideas(payload, n):
            if json.dumps(op, sort_keys=True) in have:
                continue
            proposals.append({"base_experiment_id": focus, "hypothesis": hyp, "observation": obs,
                              "expected_effect": "небольшое улучшение метрики", "change": {"features": [op]}})
            if len(proposals) >= 2:
                break
        other = [i for i in ids if i != focus]
        if other and proposals:  # явная ссылка на другую сохранённую базу
            proposals.append({**proposals[0], "base_experiment_id": other[0],
                              "hypothesis": proposals[0]["hypothesis"] + " (на альтернативной базе)"})
        if history["data"] and n % 3 == 2:  # повтор прошлого предложения => хост должен отсеять как дубликат
            proposals.insert(0, history["data"][0])
        if CHAOS and n == 3:
            proposals.append({"base_experiment_id": focus, "hypothesis": "несуществующий столбец", "observation": "проверка",
                              "expected_effect": "ошибка валидации", "change": {"features": [{"op": "log1p", "cols": ["no_such_col"]}]}})
        history["data"].extend(proposals[:1])
        extra = {"new_operations": [{"name": "rolling_mean", "description": "скользящее среднее по времени",
                                     "observation": "в ошибках виден тренд"}]} if n == 1 else {}
        return {"analysis": f"[fake data #{n}] ошибки сосредоточены в сегментах из focus_diagnostics", "proposals": proposals,
                "stop": False, **extra}
    for hyp, obs, change in model_ideas(payload, n)[:2]:
        proposals.append({"base_experiment_id": focus, "hypothesis": hyp, "observation": obs,
                          "expected_effect": "проверка семейства/параметров", "change": change})
    if n == 2:  # два аспекта с объяснением взаимодействия
        proposals.append({"base_experiment_id": focus, "hypothesis": "медленнее lr и больше терпение", "observation": "best_iteration мал",
                          "expected_effect": "чуть лучше", "change": {"early_stopping_rounds": 300, "params": {"learning_rate": 0.03}},
                          "interaction": "меньший learning_rate требует большего терпения early stopping"})
    return {"analysis": f"[fake model #{n}] сравнение семейств по фолдам", "proposals": proposals, "stop": False}


def single_answer(payload, n):
    """Контрольный режим (старый формат): те же идеи, по очереди data / model, extends_best от лучшей."""
    best = payload.get("best") or {}
    fake = {"data_profile": payload.get("data_profile"), "task": payload.get("task"), "focus_base_id": best.get("id"),
            "portfolio": [{"id": best.get("id"), "spec": best.get("spec") or {}}]}
    ideas = (data_ideas(fake, n)[:1] + model_ideas(fake, n)[:1])
    exps = []
    for hyp, _, change in ideas:
        spec = {"extends_best": True, **({"features": [change]} if "op" in change else change)}
        exps.append({"hypothesis": hyp, "expected": "небольшое улучшение", "spec": spec})
    return {"analysis": f"[fake single #{n}]", "experiments": exps, "stop": False}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = body["messages"][0]["content"]
        role = "data" if "[role=data]" in system else "model" if "[role=model]" in system else "single"
        with lock:
            calls[role] += 1
            n = calls[role]
        time.sleep(DELAY)
        payload = payload_of(body["messages"])
        if CHAOS and role == "data" and n in (2, 3):
            text = "не JSON, а рассуждение без фигурных скобок"
        else:
            if CHAOS and role == "model" and n == 2:
                time.sleep(SLOW)
            k = n - 2 if CHAOS and role == "data" and n > 3 else n
            text = json.dumps(role_answer(role, payload, k) if role != "single" else single_answer(payload, n), ensure_ascii=False)
        prompt = sum(len(m["content"]) for m in body["messages"]) // 3
        completion = len(text) // 3
        payload = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                             # условная цена как у шлюза организаторов: ~7 ₽ / 1M входа, ~210 ₽ / 1M выхода
                             "cost": prompt * 7e-6 + completion * 210e-6}}
        data = json.dumps(payload).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(ARGS[0] if ARGS else 8766)), Handler).serve_forever()
