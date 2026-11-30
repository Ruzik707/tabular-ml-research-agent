"""Режим --multi-agent: python -m pytest tests/test_multi_agent.py -q

Проверяется хост без настоящей LLM: роли подменены заглушками.
- ответ, пришедший после смены лидера, применяется к базе, которую исследователь видел при запросе;
- повтор полной конфигурации отсеивается до обучения (порядок операций признаков различается);
- невалидный ответ и таймаут одной роли не мешают другой роли;
- проверка предложения: поля роли, число аспектов, неизвестная база, несуществующий столбец, custom-код.
"""

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_multi import MultiAgentSearch  # noqa: E402
from agent_researcher import normalize_spec  # noqa: E402
from agent_runner import Agent  # noqa: E402


def make_task(folder: Path, n=900, m=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"num_a": rng.normal(size=n + m), "num_b": rng.exponential(2, size=n + m),
                       "seg": rng.choice(list("ABCDE"), size=n + m)})
    df.loc[rng.random(n + m) < 0.1, "num_b"] = np.nan
    df["y"] = 3 * df.num_a + df.seg.map(dict(zip("ABCDE", range(5)))) + rng.normal(scale=0.5, size=n + m)
    df.insert(0, "row_id", np.arange(n + m))
    df.iloc[:n].to_csv(folder / "train.csv", index=False)
    df.iloc[n:].drop(columns="y").to_csv(folder / "test.csv", index=False)
    df.iloc[n:][["row_id"]].assign(y=0.0).to_csv(folder / "sample_submission.csv", index=False)
    (folder / "task.md").write_text("Регрессия: предсказать `y`. Метрика — RMSE. Идентификатор — row_id.", encoding="utf-8")
    return folder / "task.md"


class FakeLLM:
    model = "stub"
    available = True
    cost = 0.0
    max_cost = 0.0
    timeout = 30
    calls = used_tokens = 0


class StubRole:
    """Роль-заглушка: answer(payload) -> dict | исключение; gate — ждать события перед ответом."""

    def __init__(self, answer, gate: threading.Event | None = None, delay: float = 0.0):
        self.answer, self.gate, self.delay = answer, gate, delay
        self.round_calls: list = []
        self.payloads: list = []

    def propose(self, payload):
        self.payloads.append(payload)
        if self.gate is not None:
            self.gate.wait(30)
        time.sleep(self.delay)
        return self.answer(payload)


def proposal(base, change, hyp="гипотеза", obs="наблюдение из диагностики", **extra):
    return {"base_experiment_id": base, "hypothesis": hyp, "observation": obs, "expected_effect": "лучше", "change": change,
            **extra}


class MultiAgentHostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.task_md = make_task(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self):
        run_dir = Path(tempfile.mkdtemp(dir=self.tmp.name))
        agent = Agent(self.task_md, time_budget=600, offline=True, run_dir=str(run_dir), multi_agent=True)
        agent.setup()
        agent.llm = FakeLLM()
        base = agent.run_experiment("бейзлайн", {"family": "lightgbm"}, "host")
        self.assertEqual(base["status"], "ok")
        return agent, base

    def wait(self, search, timeout=10):
        deadline = time.time() + timeout
        while search.inflight and time.time() < deadline:
            search._collect()
            time.sleep(0.05)
        search._collect()

    def test_answer_uses_base_seen_at_request_after_leader_change(self):
        agent, base = self.agent()
        gate = threading.Event()
        change = {"features": [{"op": "freq_encode", "cols": ["seg"]}]}
        role = StubRole(lambda p: {"analysis": "", "proposals": [proposal("", change)], "stop": False}, gate=gate)
        search = MultiAgentSearch(agent, roles={"data": role})
        search._dispatch()
        req = search.inflight["data"]
        self.assertEqual(req.focus_id, base["id"])
        # Пока «LLM думает», хост находит нового лидера другого семейства.
        other = agent.run_experiment("линейная", {"family": "linear"}, "offline")
        agent.best = {"id": other["id"], "score": other["score"], "fold_scores": other["fold_scores"],
                      "spec": other["spec"], "seconds": other["seconds"], "best_iteration": None, "diagnostics": {}}
        gate.set()
        self.wait(search)
        self.assertEqual(len(search.queue), 1)
        item = search.queue[0]
        self.assertEqual(item.base_id, base["id"])
        self.assertEqual(item.leader_at_request, base["id"])
        self.assertEqual(item.spec, normalize_spec({"extends_best": True, **change}, agent.task, base["spec"]))
        self.assertEqual(item.spec["family"], "lightgbm")
        record = search.execute(search._pick())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["base_id"], base["id"])
        self.assertEqual(record["vs_base"]["id"], base["id"])
        self.assertEqual(record["leader_at_run"], other["id"])
        self.assertEqual(len(record["vs_base"]["fold_deltas"]), len(agent.split["folds"]))
        self.assertEqual(record["spec"]["family"], "lightgbm")

    def test_duplicates_are_rejected_before_training(self):
        agent, base = self.agent()
        a = {"op": "freq_encode", "cols": ["seg"]}
        b = {"op": "log1p", "cols": ["num_b"]}
        done = agent.run_experiment("freq", {"extends_best": True, "features": [a]}, "offline")
        self.assertEqual(done["status"], "ok")
        answer = {"analysis": "", "stop": False, "proposals": [
            proposal(base["id"], {"features": [a]}),                    # уже проверено (done)
            proposal(base["id"], {"features": [b]}),                    # новое
            proposal(base["id"], {"features": [b]}),                    # повтор внутри ответа
            proposal(done["id"], {"features": [b]}),                    # [a, b]
            proposal(base["id"], {"features": [b, a]}, interaction="лог хвоста и частота сегмента независимы"),  # [b, a]
        ]}
        search = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: answer)})
        search.max_props, search.queue_size = 10, 20
        n_before = len(agent.history)
        search._dispatch()
        self.wait(search)
        self.assertEqual(len(agent.history), n_before)  # ни одного обучения на этапе подготовки
        self.assertEqual(search.counts.get("duplicate"), 2)
        self.assertEqual(len(search.queue), 3)
        keys = [p.key for p in search.queue]
        self.assertEqual(len(set(keys)), 3)  # [a, b] и [b, a] — разные полные конфигурации
        records = [search.execute(search._pick()) for _ in range(3)]
        outcomes = sorted(r["outcome"] for r in records)
        # [b, a] даёт те же фактические входы, что [a, b]: отпечаток входов ловит повтор тоже до обучения
        self.assertIn("duplicate", outcomes)
        dup = next(r for r in records if r["outcome"] == "duplicate")
        self.assertNotIn("fold_scores", dup)
        again = agent.run_experiment("повтор", done["spec"], "offline")
        self.assertEqual(again["outcome"], "duplicate")

    def test_invalid_answer_and_timeout_do_not_stop_other_role(self):
        agent, base = self.agent()

        def broken(payload):
            raise ValueError("в ответе нет валидного JSON-объекта")

        good = StubRole(lambda p: {"analysis": "", "stop": False, "proposals": [
            proposal(p["focus_base_id"], {"params": {"num_leaves": 15}}, obs="fit_vs_valid: переобучение")]})
        search = MultiAgentSearch(agent, roles={"data": StubRole(broken), "model": good})
        search._dispatch()
        self.wait(search)
        self.assertEqual(search.role_stats["data"]["invalid_response"], 1)
        self.assertEqual(len(search.queue), 1)
        self.assertEqual(search.execute(search._pick())["status"], "ok")
        # таймаут: роль data отвечает дольше лимита, модельная роль продолжает работать
        slow = threading.Event()
        search.roles["data"] = StubRole(lambda p: {"analysis": "", "proposals": [], "stop": False}, gate=slow)
        search.roles["model"] = StubRole(lambda p: {"analysis": "", "stop": False, "proposals": [
            proposal(p["focus_base_id"], {"params": {"num_leaves": 24}}, obs="best_iteration")]})
        search.role_timeout = 0.3
        search._dispatch()
        time.sleep(0.6)
        self.wait(search, timeout=2)
        slow.set()
        self.assertEqual(search.role_stats["data"]["timeout"], 1)
        self.assertEqual(len(search.queue), 1)
        self.assertEqual(search.execute(search._pick())["status"], "ok")
        search._dispatch()  # после таймаута роль снова спрашивается
        self.assertIn("data", search.inflight)

    def test_proposal_validation(self):
        agent, base = self.agent()
        bid = base["id"]
        answer = {"analysis": "", "stop": False, "new_operations": [{"name": "rolling", "description": "окно"}],
                  "proposals": [
                      proposal(bid, {"family": "catboost", "features": [{"op": "bin", "cols": ["num_a"]}]}),  # чужое поле
                      proposal(bid, {"features": [{"op": "freq_encode", "cols": ["seg"]},
                                                  {"op": "log1p", "cols": ["num_b"]},
                                                  {"op": "missing_flags", "cols": ["num_b"]}]}),  # 3 аспекта -> разбить
                      proposal(bid, {"features": [{"op": "freq_encode", "cols": ["seg"]},
                                                  {"op": "log1p", "cols": ["num_b"]}]}),          # 2 без interaction -> разбить
                      proposal("exp_999", {"features": [{"op": "log1p", "cols": ["num_b"]}]}),     # нет такой базы
                      proposal(bid, {"features": [{"op": "log1p", "cols": ["no_such"]}]}),         # нет столбца
                      proposal(bid, {"features": [{"op": "custom", "code": "def transform(df):\n    return df"}]}),
                      proposal(bid, {"features": [{"op": "log1p", "cols": ["num_b"]}]}, obs=""),   # нет наблюдения
                      proposal(bid, {"features": [{"op": "log1p", "cols": ["num_b"]}]}),           # уже в очереди
                  ]}
        search = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: answer)})
        search.max_props, search.queue_size = 10, 20
        search._dispatch()
        self.wait(search)
        # невалидны: чужое поле, нет базы, нет столбца, нет наблюдения
        self.assertEqual(search.counts.get("invalid_spec"), 4)
        self.assertEqual(search.counts.get("new_operation"), 2)  # custom + идея в new_operations
        # 3 аспекта и 2 аспекта без interaction не отклоняются, а раскладываются на опыты по одному аспекту
        self.assertEqual(search.counts.get("split"), 2)
        self.assertEqual(search.counts.get("queued"), 3)
        self.assertEqual(search.counts.get("duplicate"), 3)  # части второго разбиения и последнее предложение
        self.assertTrue(all(len(p.aspects) == 1 for p in search.queue))
        statuses = [j for j in map(__import__("json").loads, (agent.run_dir / "experiments.jsonl").read_text().splitlines())
                    if j.get("kind") == "proposal"]
        self.assertTrue(all(s["role"] == "data" and s["base_experiment_id"] for s in statuses))

    def test_leader_keeps_share_and_is_never_exhausted(self):
        agent, base = self.agent()
        alt = agent.run_experiment("hgb", {"extends_best": True, "family": "histgb"}, "offline")
        search = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: {})})
        leader = agent.best["id"]
        search.portfolio.stat(leader)["streak"] = 99  # много неудач подряд от лидера
        self.assertFalse(search.portfolio.exhausted(leader))
        bases = search.portfolio.bases()
        self.assertGreaterEqual(len(bases), 2)
        search.runs, search.alt_runs = 10, 8  # лидеру досталось 2 из 10 запусков
        self.assertEqual(search._focus("data", bases)["id"], leader)

    def test_model_rules_and_duplicate_cooldown(self):
        agent, base = self.agent()
        lin1 = agent.run_experiment("lin", {"extends_best": True, "family": "linear"}, "offline")
        lin2 = agent.run_experiment("lin2", {"extends_best": True, "family": "linear", "params": {"alpha": 10.0}}, "offline")
        self.assertEqual((lin1["status"], lin2["status"]), ("ok", "ok"))
        bid = agent.best["id"]
        lin_best = min(lin1["score"], lin2["score"])
        gap = (lin_best - agent.best["score"]) / agent.best["score"]
        answer = {"analysis": "", "stop": False, "proposals": [
            proposal(bid, {"family": "linear"}, obs="results_by_family"),         # семейство уже проигрывает
            proposal(bid, {"target_transform": "log1p"}, obs="skew"),              # skew синтетики ≈ 0
        ]}
        search = MultiAgentSearch(agent, roles={"model": StubRole(lambda p: answer)})
        search._dispatch()
        self.wait(search)
        if gap > search.family_gap:
            self.assertGreaterEqual(search.counts.get("rejected_rule", 0), 1)
        self.assertEqual(search.counts.get("queued", 0), 0)
        self.assertTrue(any(r["status"] == "rejected_rule" for r in search.rejections["model"]))
        # ответ из одних повторов закрывает базу для роли на 3 запроса
        a = {"op": "freq_encode", "cols": ["seg"]}
        done = agent.run_experiment("freq", {"extends_best": True, "features": [a]}, "offline")
        leader = agent.best["id"]
        dup = {"analysis": "", "stop": False, "proposals": [proposal(leader, {"features": [a]})] * 2} \
            if done["status"] == "ok" and agent.best["id"] != done["id"] else None
        if dup:
            search2 = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: dup)})
            search2._dispatch()
            self.wait(search2)
            self.assertIn(("data", leader), search2.cooldown)
            ctx = search2.context("data", search2.portfolio.bases()[0], search2.portfolio.bases())
            self.assertTrue(any("freq_encode" in line for line in ctx["tried_on_focus_base"]["already_tried_from_this_base"]))

    def test_role_contexts_differ(self):
        agent, base = self.agent()
        agent.run_experiment("freq", {"extends_best": True, "features": [{"op": "freq_encode", "cols": ["seg"]}]}, "offline")
        agent.run_experiment("hgb", {"extends_best": True, "family": "histgb"}, "offline")
        search = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: {}), "model": StubRole(lambda p: {})})
        bases = search.portfolio.bases()
        data = search.context("data", bases[0], bases)
        model = search.context("model", bases[0], bases)
        self.assertIn("data_profile", data)
        self.assertNotIn("data_profile", model)
        self.assertIn("results_by_family", model)
        self.assertNotIn("results_by_family", data)
        # опыт с freq_encode — либо в релевантной истории, либо сам стал фокусной базой (тогда он не «история»)
        self.assertTrue(any("freq_encode" in str(h["change"]) for h in data["relevant_history"])
                        or "freq_encode" in json.dumps(bases[0]["spec"]))
        self.assertTrue(all("family" in h["change"] or "params" in h["change"] for h in model["relevant_history"]))


if __name__ == "__main__":
    unittest.main()
