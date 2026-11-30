"""Протокол признаков, проверка спецификаций до очереди, очередь и финал. python -m pytest tests/test_protocol.py -q

Без LLM: роли — заглушки (как в test_multi_agent.py)."""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_features import apply_ops, apply_target_ops  # noqa: E402
from agent_multi import MultiAgentSearch, ProposalError, build_spec, split_change  # noqa: E402
from agent_runner import Agent  # noqa: E402
from test_multi_agent import FakeLLM, StubRole, make_task, proposal  # noqa: E402

OPS = [{"op": "group_stats", "by": ["g"], "cols": ["x"], "stats": ["mean", "std", "rank_pct", "count"]},
       {"op": "freq_encode", "cols": ["c"]}, {"op": "bin", "cols": ["x"], "q": 5}, {"op": "missing_flags"}]


def frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"g": rng.choice(list("abcd"), n), "x": rng.normal(size=n), "c": rng.choice(list("pqr"), n)})


def make_time_task(folder: Path, shops=20, days=100, test_days=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(s, d) for d in range(days + test_days) for s in range(shops)]
    df = pd.DataFrame(rows, columns=["shop", "day"])
    level = rng.normal(0, 3, shops)
    df["promo"] = rng.integers(0, 2, len(df))
    df["ticket"] = rng.permutation(len(df))  # уникальный номер строки — не ключ сущности
    df["y"] = level[df.shop] + 0.02 * df.day + df.promo + rng.normal(0, 0.5, len(df))
    df["shop"] = "S" + df.shop.astype(str)
    df.insert(0, "row_id", np.arange(len(df)))
    tr, te = df[df.day < days], df[df.day >= days]
    tr.to_csv(folder / "train.csv", index=False)
    te.drop(columns="y").to_csv(folder / "test.csv", index=False)
    te[["row_id"]].assign(y=0.0).to_csv(folder / "sample_submission.csv", index=False)
    (folder / "task.md").write_text("Регрессия: предсказать `y` по магазинам и дням. Метрика — MAE. "
                                    "Идентификатор — row_id.", encoding="utf-8")
    return folder / "task.md"


class FeatureProtocolTest(unittest.TestCase):
    def test_all_rows_reference_reproduces_old_behavior(self):
        df = frame()
        old, _ = apply_ops(df, ["g", "c"], OPS)
        new, _ = apply_ops(df, ["g", "c"], OPS, ref_rows=np.arange(len(df)))
        for col in old.columns:
            if col not in ("g", "c"):
                np.testing.assert_allclose(old[col].astype(float), new[col].astype(float), equal_nan=True)

    def test_future_rows_do_not_change_fit_features(self):
        df = frame()
        future = df.copy()
        future.loc[200:, "x"] = 1000.0
        future.loc[200:, "c"] = "новая"
        a, _ = apply_ops(df, ["g", "c"], OPS, ref_rows=np.arange(150))
        b, _ = apply_ops(future, ["g", "c"], OPS, ref_rows=np.arange(150))
        for col in a.columns:
            if col not in ("g", "c"):
                np.testing.assert_allclose(a[col].iloc[:150].astype(float), b[col].iloc[:150].astype(float), equal_nan=True)

    def test_unknown_category_and_group_fallback(self):
        df = frame()
        df.loc[250:, "c"] = "новая"
        df.loc[250:, "g"] = "новая_группа"
        out, _ = apply_ops(df, ["g", "c"], OPS, ref_rows=np.arange(200))
        self.assertTrue((out["c__freq"].iloc[250:] == 0).all())  # не встречалась — частота 0
        self.assertTrue(out["x__mean_by_g"].iloc[250:].isna().all())  # новая группа — честный пропуск

    def test_valid_labels_do_not_change_features(self):
        df = pd.DataFrame({"k": np.random.default_rng(1).choice(list("abc"), 300)})
        y = np.random.default_rng(2).normal(size=300)
        fit = np.arange(200)
        a = apply_target_ops(df, [{"op": "target_encode", "cols": ["k"]}], y, 300, fit, None)
        y2 = y.copy()
        y2[200:] += 100  # метки valid/test
        b = apply_target_ops(df, [{"op": "target_encode", "cols": ["k"]}], y2, 300, fit, None)
        np.testing.assert_allclose(a["te_k"], b["te_k"], equal_nan=True)

    def test_temporal_target_encode_uses_only_past(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"k": rng.choice(list("abc"), 300)})
        t = np.repeat(np.arange(10), 30).astype(float)
        y = rng.normal(size=300)
        rows = np.arange(240)
        a = apply_target_ops(df, [{"op": "target_encode", "cols": ["k"]}], y, 300, rows, None, time_values=t)
        y2 = y.copy()
        y2[210:240] += 100  # поздний период fit-части
        b = apply_target_ops(df, [{"op": "target_encode", "cols": ["k"]}], y2, 300, rows, None, time_values=t)
        early = t[:240] < 7
        np.testing.assert_allclose(a["te_k"].to_numpy()[:240][early], b["te_k"].to_numpy()[:240][early], equal_nan=True)
        self.assertTrue(np.isnan(a["te_k"].to_numpy()[:30]).all())  # у первого периода прошлого нет


class HostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "plain").mkdir()
        (root / "time").mkdir()
        cls.plain_md = make_task(root / "plain")
        cls.time_md = make_time_task(root / "time")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def agent(self, md):
        run_dir = Path(tempfile.mkdtemp(dir=self.tmp.name))
        agent = Agent(md, time_budget=600, offline=True, run_dir=str(run_dir), multi_agent=True)
        agent.setup()
        agent.llm = FakeLLM()
        base = agent.run_experiment("бейзлайн", {"family": "lightgbm"}, "host")
        self.assertEqual(base["status"], "ok")
        return agent, base

    # ---------- проверка спецификаций ----------
    def test_chain_combine_then_lag_passes_and_missing_id_rejected(self):
        agent, base = self.agent(self.time_md)
        self.assertEqual(agent.split["kind"], "time")
        spec = build_spec(agent, "data", {"features": [{"op": "combine", "cols": ["shop", "promo"]},
                                                       {"op": "target_lag", "cols": ["shop__promo"]}]}, base["spec"])
        self.assertEqual([op["op"] for op in spec["features"]], ["combine", "target_lag"])
        with self.assertRaises(ProposalError) as err:
            build_spec(agent, "data", {"features": [{"op": "target_lag", "cols": ["id"]}]}, base["spec"])
        self.assertIn("нет столбцов", str(err.exception))
        with self.assertRaises(ProposalError) as err:  # ключ уникален для каждой строки — истории нет
            build_spec(agent, "data", {"features": [{"op": "target_lag", "cols": ["ticket"]}]}, base["spec"])
        self.assertIn("уникален", str(err.exception))

    def test_family_with_transform_is_one_part_and_dependent_ops_stay_together(self):
        agent, base = self.agent(self.time_md)
        parts = split_change("model", {"family": "xgboost", "target_transform": "log1p", "class_weight": "none",
                                       "early_stopping_rounds": 50}, base["spec"])
        self.assertEqual(parts[0], {"family": "xgboost", "target_transform": "log1p"})
        self.assertIn({"early_stopping_rounds": 50}, parts)
        data_parts = split_change("data", {"features": [{"op": "combine", "cols": ["shop", "promo"]},
                                                        {"op": "target_lag", "cols": ["shop__promo"]},
                                                        {"op": "log1p", "cols": ["day"]}]},
                                  base["spec"], agent.all_X.head(200), agent.task.cat_cols)
        self.assertEqual(len(data_parts), 2)
        self.assertEqual([op["op"] for op in data_parts[0]["features"]], ["combine", "target_lag"])

    def test_loss_and_transform_conflict_rejected(self):
        agent, base = self.agent(self.plain_md)
        with self.assertRaises(ProposalError):  # y бывает отрицательным: sqrt/gamma недопустимы
            build_spec(agent, "model", {"target_transform": "gamma"}, base["spec"])

    def test_tie_is_not_improvement(self):
        agent, base = self.agent(self.plain_md)
        self.assertGreater(agent._min_gain(1.5), 0)
        rec = agent.run_experiment("тот же лес, другой ранний стоп", {"extends_best": True, "early_stopping_rounds": 101},
                                   "offline")
        if rec.get("status") == "ok":
            gain = (base["score_raw"] - rec["score_raw"])  # rmse: меньше — лучше
            if 0 < gain <= agent._min_gain(base["score_raw"]):
                self.assertEqual(rec["outcome"], "tie")
            elif gain <= 0:
                self.assertNotEqual(rec["outcome"], "improved")
        self.assertIn("score_raw", base)

    # ---------- очередь ----------
    def test_split_parts_limited_by_reserved_slots(self):
        agent, base = self.agent(self.plain_md)
        many = {"features": [{"op": "log1p", "cols": ["num_b"]}, {"op": "missing_flags", "cols": ["num_b"]},
                             {"op": "freq_encode", "cols": ["seg"]}]}
        answer = {"analysis": "", "stop": False, "proposals": [proposal(base["id"], many, hyp=f"идея {i}") for i in range(4)]}
        search = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: answer)})
        search.queue_size = 5
        search._dispatch()
        req = next(iter(search.inflight.values()))
        self.assertEqual(req.reserved, 4)
        deadline = time.time() + 10
        while search.inflight and time.time() < deadline:
            search._collect()
            time.sleep(0.05)
        self.assertLessEqual(len(search.queue), 4)  # 4 идеи × 3 части = 12, но мест было 4
        self.assertGreater(search.counts.get("dropped", 0), 0)

    def test_roles_alternate_and_cooldown_expires_by_time(self):
        agent, base = self.agent(self.plain_md)
        empty = {"analysis": "", "stop": False, "proposals": []}
        search = MultiAgentSearch(agent, roles={"data": StubRole(lambda p: empty), "model": StubRole(lambda p: empty)})
        self.assertEqual(search._role_order(), ["data", "model"])
        search.dispatch_turn = 1
        self.assertEqual(search._role_order(), ["model", "data"])
        search.cooldown[("data", base["id"])] = (10**6, time.time() - 1)  # время вышло, хотя запросов не было
        self.assertFalse(search._cooling("data", base["id"]))
        search.cooldown[("data", base["id"])] = (10**6, time.time() + 60)
        self.assertTrue(search._cooling("data", base["id"]))

    def test_final_writes_after_first_refit_even_if_next_fails(self):
        agent, base = self.agent(self.plain_md)
        other = agent.run_experiment("hgb", {"extends_best": True, "family": "histgb"}, "offline")
        self.assertEqual(other["status"], "ok")
        agent.select_ensemble = lambda: [base["id"], other["id"]]
        real = agent._refit
        calls = []

        def flaky(record, seconds, seed):
            calls.append(record["id"])
            if len(calls) > 1:
                raise RuntimeError("сбой второго refit")
            return real(record, seconds, seed)

        agent._refit = flaky
        agent.finalize()
        statuses = [r["status"] for r in agent.final_refits]
        self.assertIn("ok", statuses)
        self.assertIn("error", statuses)
        sub = pd.read_csv(agent.submission_path)
        self.assertEqual(len(sub), len(agent.test))
        log = (Path(agent.run_dir) / "agent.log").read_text(encoding="utf-8")
        self.assertIn("final-first", log)


if __name__ == "__main__":
    unittest.main()
