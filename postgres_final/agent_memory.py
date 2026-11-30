"""Память гипотез внутри прогона (этап 1).

Источник фактов — существующий журнал experiments.jsonl; хост — единственный писатель. Память связывает через
стабильные ID исходное предложение (proposal_id = req_NNN.i[.j]), фактическую конфигурацию после нормализации
(канонический ключ) и результат (exp_id). Для каждого предложения хост пишет ровно одну конечную запись
{"kind": "hypothesis", ...}: роль, база, наблюдение, гипотеза, фактическое изменение, статус и причина, метрики и
дельты по фолдам (полная точность), продолжительность, протокол измерения.

Исходы различаются (status):
- измерено относительно базы (родителя): improved / worse / equal (практически равно) / mixed (фолды в разные стороны);
- не измерено: duplicate, invalid_spec, rejected_rule, train_error, not_run (очередь, бюджет, поздний ответ,
  конец поиска), new_operation.
Не обученная идея (not_run) — не свидетельство против гипотезы: в подборку «неудач» она не попадает.

Сравнение с родителем и с глобальным лидером хранится раздельно (vs_base / vs_leader): выводы могут расходиться
(случай exp_061/exp_065 — лучше родителя-альтернативы, но хуже лидера).

Чтение старых журналов (from_journal) — для анализа и сравнения режимов: поля, которых в старом формате нет,
получают разумные значения по умолчанию. Межзадачной базы знаний здесь нет: память живёт внутри прогона.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

MEASURED = ("improved", "worse", "equal", "mixed")
NOT_MEASURED = ("duplicate", "invalid_spec", "rejected_rule", "train_error", "not_run", "new_operation")
# outcome опыта хоста -> исход памяти (tie/noise — измерено, но практически равно или в пределах шума)
_NOT_RUN_ALIASES = {"dropped", "not_run", "late_response", "late_answer_ignored", "abandoned_at_stop",
                    "cancelled_at_finish", "over_budget", "revised"}


def protocol_of(agent) -> dict:
    """Протокол измерения: датасет, метрика, схема фолдов. Результаты разных протоколов несравнимы по числам."""
    t = agent.task
    folds = agent.split.get("folds") or []
    sizes = [(len(f), len(v)) for f, v in folds]
    raw = json.dumps({"rows": int(agent.n_train), "cols": sorted(map(str, t.feature_cols)), "target": t.target},
                     sort_keys=True)
    return {"dataset_id": hashlib.md5(raw.encode()).hexdigest()[:12], "metric": t.metric, "maximize": bool(t.maximize),
            "folds": f"{agent.split.get('kind')}:{len(folds)}:{hashlib.md5(json.dumps(sizes).encode()).hexdigest()[:8]}"}


def classify(fold_deltas: list[float] | None, maximize: bool, base_score: float | None, eq_rel: float | None = None) -> str | None:
    """Исход по дельтам фолдов относительно базы (полная точность). None — нечего сравнивать.
    equal — все фолды в пределах допуска (доля eq_rel от |метрики базы|) или разнонаправленные с почти нулевым средним."""
    if not fold_deltas:
        return None
    # тот же допуск, что у хоста (Agent._min_gain, AGENT_MIN_REL_GAIN), чтобы «практически равно» совпадало с tie
    eq_rel = float(os.getenv("AGENT_EQUAL_REL") or os.getenv("AGENT_MIN_REL_GAIN") or 1e-5) if eq_rel is None else eq_rel
    tol = max(1e-12, eq_rel * abs(base_score or 0.0))
    sign = 1 if maximize else -1
    d = [sign * float(x) for x in fold_deltas]
    mean = sum(d) / len(d)
    if all(abs(x) <= tol for x in d):
        return "equal"
    if all(x > 0 for x in d):
        return "improved" if mean > tol else "equal"
    if all(x < 0 for x in d):
        return "worse" if mean < -tol else "equal"
    return "equal" if abs(mean) <= tol else "mixed"


def _ops_of(spec: dict | None) -> list[str]:
    return [str(op.get("op")) for op in (spec or {}).get("features", []) if isinstance(op, dict)]


def _cols_of(op: dict) -> list[str]:
    cols = op.get("cols") or op.get("by") or [c for pair in op.get("pairs") or [] for c in pair] or []
    return [str(c) for c in (cols if isinstance(cols, list) else [cols])]


def change_signature(base_spec: dict | None, spec: dict | None) -> dict:
    """Фактическое изменение конфигурации относительно базы (по нормализованным спецификациям)."""
    base_spec, spec = base_spec or {}, spec or {}
    have = {json.dumps(o, sort_keys=True) for o in base_spec.get("features", [])}
    now = {json.dumps(o, sort_keys=True) for o in spec.get("features", [])}
    added = [json.loads(x) for x in sorted(now - have)]
    removed = [json.loads(x) for x in sorted(have - now)]
    model = {}
    for k in ("family", "target_transform", "offset", "class_weight", "early_stopping_rounds"):
        if spec.get(k) != base_spec.get(k) and (spec.get(k), base_spec.get(k)) not in {("none", None), (None, "none")}:
            model[k] = spec.get(k)
    p0 = base_spec.get("params", {}) if base_spec.get("family") == spec.get("family") else {}
    params = {k: v for k, v in (spec.get("params") or {}).items() if p0.get(k) != v}
    if params:
        model["params"] = params
    ops = sorted({f"+{o.get('op')}" for o in added} | {f"-{o.get('op')}" for o in removed})
    cols = sorted({c for o in added + removed for c in _cols_of(o)})
    kinds = sorted(set(model) | ({"features"} if added or removed else set()))
    return {"added_ops": [f"{o.get('op')}{_cols_of(o)[:6]}" for o in added],
            "removed_ops": [f"{o.get('op')}{_cols_of(o)[:6]}" for o in removed], "model": model,
            "ops": ops, "cols": cols, "kinds": kinds}


def canonical_key(spec: dict | None) -> str | None:
    """Канонический ключ конфигурации: нормализованная спецификация с отсортированными ключами словарей.
    Порядок операций признаков сохраняется (он влияет на результат)."""
    return json.dumps(spec, sort_keys=True) if spec else None


class HypothesisMemory:
    def __init__(self, maximize: bool, protocol: dict | None = None, writer=None, eq_rel: float | None = None):
        self.maximize = maximize
        self.protocol = protocol or {}
        self.writer = writer  # agent.journal; None — только чтение (анализ старых журналов)
        self.eq_rel = eq_rel
        self.entries: dict[str, dict] = {}
        self.order: list[str] = []
        self.by_base: dict[str, list[str]] = {}
        self.by_family: dict[str, list[str]] = {}
        self.by_op: dict[str, list[str]] = {}
        self.by_key: dict[str, str] = {}
        self.by_scheme: dict[str, list[str]] = {}
        self.leader_history: list[str] = []

    # ---------- запись (только хост) ----------
    def _index(self, e: dict) -> None:
        pid = e["proposal_id"]
        if pid not in self.entries:
            self.order.append(pid)
        self.entries[pid] = e
        for idx, key in ((self.by_base, e.get("base_id")), (self.by_family, (e.get("spec") or {}).get("family")),
                         (self.by_scheme, (e.get("protocol") or {}).get("folds"))):
            if key is not None and pid not in idx.setdefault(key, []):
                idx[key].append(pid)
        for op in set(e.get("change_sig", {}).get("ops") or []) | {f"~{k}" for k in e.get("change_sig", {}).get("model", {})}:
            if pid not in self.by_op.setdefault(op, []):
                self.by_op[op].append(pid)
        key = e.get("key")
        if key and e["status"] in MEASURED + ("train_error", "queued", "running"):
            self.by_key.setdefault(key, pid)

    def open(self, pid: str, **fields) -> dict:
        """Предложение принято хостом в работу (очередь/ревью): статус queued, конечного ещё нет."""
        e = self.entries.get(pid) or {"proposal_id": pid, "protocol": self.protocol}
        e.update({k: v for k, v in fields.items() if v is not None})
        e.setdefault("status", "queued")
        e["status"] = fields.get("status", e["status"])
        if e.get("spec") is not None and e.get("base_spec") is not None:
            e["change_sig"] = change_signature(e["base_spec"], e["spec"])
        e["key"] = canonical_key(e.get("spec"))
        self._index(e)
        return e

    def close(self, pid: str, status: str, reason: str = "", record: dict | None = None, leader: dict | None = None,
              **fields) -> dict:
        """Конечный статус предложения. Пишется в журнал один раз; повторное закрытие игнорируется."""
        e = self.entries.get(pid) or {"proposal_id": pid, "protocol": self.protocol}
        if e.get("final"):
            return e
        e.update({k: v for k, v in fields.items() if v is not None})
        status = "not_run" if status in _NOT_RUN_ALIASES else status
        if record is not None:
            e.update(self._from_record(record, leader))
            if record.get("status") == "ok":
                status = e.get("outcome_vs_base") or status
            elif record.get("outcome") == "duplicate":
                status, reason = "duplicate", reason or record.get("error", "")
            elif record.get("outcome") == "invalid_spec":
                status, reason = "invalid_spec", reason or record.get("error", "")
            else:
                status, reason = "train_error", reason or record.get("error", "")
        e["status"] = status
        e["reason"] = str(reason or e.get("reason") or "")[:500]
        if e.get("spec") is not None and e.get("base_spec") is not None:
            e["change_sig"] = change_signature(e["base_spec"], e["spec"])
        e["key"] = canonical_key(e.get("spec"))
        e["final"] = True
        self._index(e)
        if self.writer is not None:
            self.writer(self._public(e))
        return e

    def _from_record(self, r: dict, leader: dict | None = None) -> dict:
        out = {"exp_id": r.get("id"), "spec": r.get("spec"), "seconds": r.get("seconds"),
               "score": r.get("score_raw", r.get("score")), "fold_scores": r.get("fold_scores_raw", r.get("fold_scores")),
               "source": r.get("source"), "applied": r.get("applied")}
        vs = r.get("vs_base") or {}
        if vs:
            deltas = vs.get("fold_deltas_raw") or vs.get("fold_deltas")
            out.update(base_id=vs.get("id") or r.get("base_id"), base_score=vs.get("score_raw", vs.get("score")),
                       delta_vs_base=vs.get("delta_raw", vs.get("delta")), fold_deltas_vs_base=deltas,
                       outcome_vs_base=classify(deltas, self.maximize, vs.get("score"), self.eq_rel) if deltas else
                       (None if vs.get("delta") is None else
                        ("improved" if vs.get("confirmed") else "worse" if (vs["delta"] * (1 if self.maximize else -1)) < 0 else "equal")))
        lb = r.get("leader_before") or r.get("best_before") or {}
        if lb and r.get("fold_scores"):
            lead_folds = lb.get("fold_scores")
            mine = r.get("fold_scores_raw", r.get("fold_scores"))
            deltas = [a - b for a, b in zip(mine, lead_folds)] if lead_folds and len(lead_folds) == len(mine) else None
            out.update(leader_id=lb.get("id"), delta_vs_leader=r.get("delta_vs_best_raw", r.get("delta_vs_best")),
                       fold_deltas_vs_leader=deltas,
                       outcome_vs_leader=classify(deltas, self.maximize, lb.get("score"), self.eq_rel) if deltas else
                       ("improved" if r.get("outcome") == "improved" else None))
        if r.get("status") == "ok" and out.get("outcome_vs_base") is None:
            # нет базы (хост/плейбук): родитель — лидер на момент опыта
            out["outcome_vs_base"] = out.get("outcome_vs_leader") or (
                "improved" if r.get("outcome") == "improved" else
                "equal" if r.get("outcome") in ("noise", "tie") else "worse")
            out.setdefault("base_id", lb.get("id"))
        return {k: v for k, v in out.items() if v is not None}

    def observe(self, record: dict, base_spec: dict | None = None) -> None:
        """Опыт без предложения роли (хост, плейбук): в памяти под своим exp_id."""
        pid = record.get("proposal_id") or record["id"]
        if record.get("proposal_id"):
            return  # опыты ролей закрывает поиск — с наблюдением, гипотезой и базой предложения
        self.close(pid, "measured", record=record, role=record.get("source"), hypothesis=record.get("hypothesis"),
                   base_spec=base_spec, elapsed=record.get("elapsed"))

    @staticmethod
    def _public(e: dict) -> dict:
        drop = {"base_spec", "final", "key"}
        out = {"kind": "hypothesis", **{k: v for k, v in e.items() if k not in drop}}
        out["config_key"] = hashlib.md5((e.get("key") or "").encode()).hexdigest()[:12] if e.get("key") else None
        return out

    # ---------- чтение ----------
    def duplicate_of(self, key: str | None) -> dict | None:
        """Точный дубль по канонической конфигурации — только среди обученных/обучаемых. not_run дублем не считается."""
        pid = self.by_key.get(key) if key else None
        e = self.entries.get(pid) if pid else None
        if e and e["status"] in MEASURED + ("train_error", "queued", "running"):
            return e
        return None

    def family_seconds(self, family: str | None) -> list[float]:
        return [float(self.entries[p]["seconds"]) for p in self.by_family.get(family, [])
                if self.entries[p]["status"] in MEASURED and self.entries[p].get("seconds")]

    def _view(self, e: dict, same_base: bool) -> dict:
        sig = e.get("change_sig") or {}
        out = {"id": e.get("exp_id") or e["proposal_id"], "proposal_id": e["proposal_id"], "base": e.get("base_id"),
               "role": e.get("role"), "change": {k: v for k, v in (("added", sig.get("added_ops")), ("removed", sig.get("removed_ops")),
                                                                     ("model", sig.get("model"))) if v},
               "status": e["status"]}
        if e.get("hypothesis"):
            out["hypothesis"] = str(e["hypothesis"])[:160]
        if e["status"] in MEASURED:
            r = lambda v: None if v is None else float(f"{v:.6g}")  # noqa: E731 — округление только при показе
            out["delta_vs_base"] = r(e.get("delta_vs_base"))
            if e.get("fold_deltas_vs_base"):
                out["fold_deltas_vs_base"] = [r(x) for x in e["fold_deltas_vs_base"]]
            if e.get("outcome_vs_leader") and e.get("outcome_vs_leader") != e["status"]:
                out["vs_leader"] = e["outcome_vs_leader"]
            out["seconds"] = e.get("seconds")
        elif e.get("reason"):
            out["reason"] = e["reason"][:160]
        if not same_base:
            out["note"] = "другая база: эффект той же операции здесь может отличаться — это подсказка, не вывод"
        return out

    def _similarity(self, e: dict, ops: set, cols: set, kinds: set, family: str | None) -> float:
        sig = e.get("change_sig") or {}
        s = 3.0 * len(ops & set(sig.get("ops") or []))
        s += 1.0 * len(cols & set(sig.get("cols") or []))
        s += 2.0 * len(kinds & set(sig.get("kinds") or []) - {"features"})
        if family and (e.get("spec") or {}).get("family") == family:
            s += 1.0
        return s

    def select(self, role: str, base_id: str, base_spec: dict | None = None, change_spec: dict | None = None,
               k_same: int = 6, k_other: int = 4, k_rej: int = 4, k_useful: int = 3) -> dict:
        """Подборка для запроса: сначала результаты на той же базе, затем близкие изменения на других базах,
        несколько полезных результатов и недавние причины отказа. Ранние записи прогона участвуют наравне —
        отбор по релевантности, а не по свежести."""
        same_proto = lambda e: (e.get("protocol") or {}).get("dataset_id") in (None, self.protocol.get("dataset_id"))  # noqa: E731
        fam = (base_spec or {}).get("family")
        want = change_signature(base_spec, change_spec) if change_spec else {"ops": [], "cols": [], "kinds": []}
        ops, cols, kinds = set(want["ops"]), set(want["cols"]), set(want["kinds"])
        role_kinds = {"data": {"features"}, "model": {"family", "params", "target_transform", "offset", "class_weight",
                                                      "early_stopping_rounds"}}.get(role, set())
        same, other, useful, rejected, untested = [], [], [], [], []
        for n, pid in enumerate(self.order):
            e = self.entries[pid]
            if not e.get("final") or not same_proto(e):
                continue
            sig_kinds = set((e.get("change_sig") or {}).get("kinds") or [])
            if e["status"] in MEASURED or e["status"] == "train_error":
                rel = self._similarity(e, ops, cols, kinds, fam) + (1.0 if sig_kinds & role_kinds else 0.0) + 0.3 * n / max(len(self.order), 1)
                if e.get("base_id") == base_id:
                    same.append((rel, e))
                elif sig_kinds & role_kinds:
                    other.append((rel, e))
                if e["status"] == "improved":
                    useful.append((rel, e))
            elif e["status"] in ("invalid_spec", "rejected_rule", "duplicate") and e.get("role") == role:
                rejected.append(e)
            elif e["status"] == "not_run" and e.get("role") == role and e.get("base_id") == base_id:
                untested.append(e)
        same.sort(key=lambda t: -t[0])
        other.sort(key=lambda t: -t[0])
        useful.sort(key=lambda t: -t[0])
        out = {"same_base": [self._view(e, True) for _, e in same[:k_same]],
               "similar_on_other_bases": [self._view(e, False) for _, e in other[:k_other]],
               "useful_results": [self._view(e, e.get("base_id") == base_id) for _, e in useful[:k_useful]],
               "recent_rejections": [{"proposal_id": e["proposal_id"], "status": e["status"],
                                      "change": (e.get("change_sig") or {}).get("added_ops") or str(e.get("change"))[:120],
                                      "reason": e.get("reason", "")[:160]} for e in rejected[-k_rej:]]}
        if untested:
            out["not_tested_yet"] = [{"proposal_id": e["proposal_id"], "change": str(e.get("change"))[:120],
                                      "reason": e.get("reason", "")[:100]} for e in untested[-3:]]
            out["not_tested_note"] = "эти идеи не обучались (очередь/бюджет) — это не свидетельство против них"
        return out

    def state(self) -> dict:
        counts: dict[str, int] = {}
        for e in self.entries.values():
            if e.get("final"):
                counts[e["status"]] = counts.get(e["status"], 0) + 1
        return {"hypotheses": len(self.order), "by_status": dict(sorted(counts.items())),
                "protocol": self.protocol}

    def summary(self) -> dict:
        """Для сравнения режимов: повторы и почти эквивалентные опыты (число и секунды), содержательно разные проверки."""
        seen_sig: dict[str, str] = {}
        repeats = near = distinct = 0
        repeat_s = near_s = 0.0
        for pid in self.order:
            e = self.entries[pid]
            if not e.get("final"):
                continue
            if e["status"] == "duplicate":
                repeats += 1
                repeat_s += float(e.get("seconds") or 0)
                continue
            if e["status"] not in MEASURED:
                continue
            sig = e.get("change_sig") or {}
            norm = json.dumps([(e.get("spec") or {}).get("family"), sorted(sig.get("ops") or []), sorted(sig.get("cols") or []),
                               sorted((sig.get("model") or {}).keys()),
                               {k: v for k, v in (sig.get("model") or {}).items() if k != "params"}], sort_keys=True, default=str)
            if norm in seen_sig and e["status"] == "equal":
                near += 1
                near_s += float(e.get("seconds") or 0)
            elif norm not in seen_sig:
                distinct += 1
                seen_sig[norm] = pid
        st = self.state()["by_status"]
        return {"repeats": repeats, "repeat_seconds": round(repeat_s, 1), "near_equivalent": near,
                "near_equivalent_seconds": round(near_s, 1), "distinct_checks": distinct, "by_status": st}

    # ---------- старые журналы ----------
    @classmethod
    def from_journal(cls, path, maximize: bool | None = None, protocol: dict | None = None) -> "HypothesisMemory":
        """Читает experiments.jsonl любого формата. Если в журнале есть записи kind=hypothesis — берёт их;
        иначе собирает память из записей предложений и опытов (старый формат) со значениями по умолчанию."""
        rows = []
        for line in Path(path).read_text(encoding="utf-8", errors="replace").split("\n"):
            try:
                v = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(v, dict):
                rows.append(v)
        if maximize is None:
            maximize = _guess_maximize(rows)
        mem = cls(maximize, protocol or {})
        by_exp = {r["id"]: r for r in rows if "id" in r}
        hyp = [r for r in rows if r.get("kind") == "hypothesis"]
        if hyp:
            for r in hyp:
                e = {k: v for k, v in r.items() if k != "kind"}
                e["final"] = True
                e.setdefault("status", "not_run")
                e["key"] = canonical_key(e.get("spec"))
                mem._index(e)
            return mem
        proposals: dict[str, dict] = {}
        for r in rows:
            if r.get("kind") == "proposal" and r.get("proposal_id"):
                proposals[r["proposal_id"]] = {**proposals.get(r["proposal_id"], {}), **r}
        for pid, p in proposals.items():
            status = p.get("status") or "not_run"
            base = by_exp.get(p.get("base_experiment_id")) or {}
            fields = dict(role=p.get("role"), request_id=p.get("request_id"), base_id=p.get("base_experiment_id"),
                          hypothesis=p.get("hypothesis"), observation=p.get("observation"), change=p.get("change"),
                          spec=p.get("spec"), base_spec=base.get("spec"), elapsed=p.get("elapsed"))
            if status == "queued":
                continue  # закроется записью опыта ниже (или останется not_run)
            mem.close(pid, status, p.get("reason", ""), **fields)
        for r in rows:
            if "id" not in r:
                continue
            pid = r.get("proposal_id") or r["id"]
            p = proposals.get(pid, {})
            base_id = r.get("base_id") or (r.get("vs_base") or {}).get("id") or (r.get("best_before") or {}).get("id")
            base_spec = (by_exp.get(base_id) or {}).get("spec")
            mem.close(pid, "measured", record=r, role=r.get("role") or r.get("source"), hypothesis=r.get("hypothesis"),
                      observation=r.get("observation") or p.get("observation"), change=p.get("change"),
                      base_spec=base_spec, request_id=r.get("request_id"))
        for pid, p in proposals.items():  # queued, но опыта нет: поиск закончился раньше
            if pid not in mem.entries:
                base = by_exp.get(p.get("base_experiment_id")) or {}
                mem.close(pid, "not_run", "запись опыта не найдена (поиск завершился до запуска)", role=p.get("role"),
                          base_id=p.get("base_experiment_id"), hypothesis=p.get("hypothesis"), change=p.get("change"),
                          spec=p.get("spec"), base_spec=base.get("spec"))
        return mem


def _guess_maximize(rows: list[dict]) -> bool:
    """Старый журнал не хранит направление метрики: восстанавливаем по «улучшениям» (delta_vs_best у improved)."""
    for r in rows:
        if r.get("outcome") == "improved" and r.get("delta_vs_best"):
            return r["delta_vs_best"] > 0
        if str(r.get("verdict", "")).startswith("улучшение") and r.get("delta_vs_best"):
            return r["delta_vs_best"] > 0
    return True


_COL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def text_config_mismatch(text: str, change: dict, known_cols, op_names) -> list[str]:
    """Расхождение текста гипотезы и конфигурации (случай exp_065): текст называет столбцы или операции,
    которых в изменении нет. Возвращает список несоответствий."""
    text = str(text or "")
    used_cols = {c for op in change.get("features") or [] if isinstance(op, dict) for c in _cols_of(op)}
    used_ops = {str(op.get("op")) for op in change.get("features") or [] if isinstance(op, dict)}
    named_cols = {w for w in _COL_RE.findall(text) if w in set(map(str, known_cols))}
    named_ops = {w for w in _COL_RE.findall(text) if w in set(op_names) and w not in {"bin", "diff", "drop"}}
    out = []
    missing_cols = sorted(named_cols - used_cols)
    if used_cols and missing_cols:
        out.append(f"в тексте упомянуты столбцы {missing_cols[:5]}, которых нет в изменении {sorted(used_cols)[:5]}")
    missing_ops = sorted(named_ops - used_ops)
    if used_ops and missing_ops:
        out.append(f"в тексте упомянуты операции {missing_ops}, а в изменении {sorted(used_ops)}")
    return out
