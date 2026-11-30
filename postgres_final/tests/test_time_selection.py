"""Временная валидация с отложенными окнами и выбор финала по ним. python -m unittest tests.test_time_selection

Проверяется на общих свойствах данных (дни, годы, без времени), а не на конкретном датасете."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_runner import Agent  # noqa: E402
from agent_validation import choose_split  # noqa: E402
from test_protocol import make_time_task  # noqa: E402


def task(cols, target="y"):
    return SimpleNamespace(target=target, feature_cols=cols, task_type="regression", cat_cols=[], id_col="row_id")


def frames(time_values, test_values, seed=0):
    rng = np.random.default_rng(seed)
    tr = pd.DataFrame({"t": time_values, "x": rng.normal(size=len(time_values))})
    tr["y"] = tr.x + rng.normal(size=len(tr))
    te = pd.DataFrame({"t": test_values, "x": rng.normal(size=len(test_values))})
    return tr, te


class TimeWindowsTest(unittest.TestCase):
    def test_fine_periods_hold_out_two_latest_windows(self):
        tr, te = frames(np.repeat(np.arange(200), 30), np.repeat(np.arange(200, 230), 30))
        split = choose_split(task(["t", "x"]), tr, te)
        self.assertEqual(split["kind"], "time")
        self.assertEqual(len(split["select_folds"]), 2)
        self.assertGreaterEqual(len(split["folds"]), 2)
        t = tr["t"].to_numpy()
        latest_search = max(t[v].max() for _, v in split["folds"])
        for fit, valid in split["select_folds"]:
            self.assertGreater(t[valid].min(), latest_search)  # поиск не видел ни одной строки отложенных окон
            self.assertLess(t[fit].max(), t[valid].min())      # обучение — только на прошлом
        for fit, valid in split["folds"]:
            self.assertLess(t[fit].max(), t[valid].min())
            self.assertGreaterEqual(len(fit), 0.3 * len(tr))

    def test_any_granularity_gets_held_out_windows(self):
        # недели, часы, нерегулярные отметки, даты строкой и 6 равных лет — не только дни
        rng = np.random.default_rng(0)
        irregular = np.sort(rng.exponential(1, 6000).cumsum())
        weeks = pd.date_range("2023-01-02", periods=104, freq="W-MON").strftime("%Y-%m-%d")
        cases = {"weeks": (np.repeat(np.arange(104), 50), np.repeat(np.arange(104, 112), 50)),
                 "hours": (np.repeat(np.arange(2000), 3), np.repeat(np.arange(2000, 2100), 3)),
                 "irregular": (irregular, np.linspace(irregular.max() + 1, irregular.max() + 50, 1000)),
                 "date_strings": (np.repeat(np.asarray(weeks), 50), np.repeat(["2025-01-06", "2025-01-13"], 200)),
                 "six_years": (np.repeat(np.arange(6), 3000), np.full(3000, 6))}
        for name, (t, te) in cases.items():
            with self.subTest(name):
                tr, tst = frames(t, te)
                split = choose_split(task(["t", "x"]), tr, tst)
                self.assertEqual(split["kind"], "time")
                self.assertEqual(len(split["select_folds"]), 2)
                self.assertEqual(len(split["folds"]), 2)

    def test_coarse_periods_keep_previous_scheme(self):
        # 4 периода разного размера (как годы): на 3+ окна не хватает -> отложенных окон нет, прежние 2 фолда
        sizes = [2000, 9000, 11000, 13000]
        tr, te = frames(np.repeat([1, 2, 3, 4], sizes), np.full(5000, 5))
        split = choose_split(task(["t", "x"]), tr, te)
        self.assertEqual(split["kind"], "time")
        self.assertEqual(split["select_folds"], [])
        self.assertEqual([len(v) for _, v in split["folds"]], [13000, 11000])

    def test_switch_off(self):
        tr, te = frames(np.repeat(np.arange(200), 30), np.repeat(np.arange(200, 230), 30))
        os.environ["AGENT_TIME_SELECT"] = "0"
        try:
            split = choose_split(task(["t", "x"]), tr, te)
        finally:
            del os.environ["AGENT_TIME_SELECT"]
        self.assertEqual(split["select_folds"], [])
        self.assertEqual(len(split["folds"]), 2)

    def test_no_time_shift_unchanged(self):
        rng = np.random.default_rng(1)
        tr, te = frames(rng.integers(0, 200, 6000), rng.integers(0, 200, 1000))
        split = choose_split(task(["t", "x"]), tr, te)
        self.assertNotEqual(split["kind"], "time")
        self.assertFalse(split.get("select_folds"))


class HoldoutSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "task").mkdir()
        self.md = make_time_task(root / "task", shops=20, days=200, test_days=20)
        self.run_dir = root / "run"

    def agent(self):
        agent = Agent(self.md, time_budget=600, offline=True, run_dir=str(self.run_dir))
        agent.setup()
        return agent

    def test_final_chosen_on_unseen_windows(self):
        agent = self.agent()
        self.assertEqual(len(agent.split["select_folds"]), 2)
        a = agent.run_experiment("база", {"family": "lightgbm"}, "offline")
        b = agent.run_experiment("линейная", {"family": "linear"}, "offline")
        c = agent.run_experiment("hgb", {"family": "histgb"}, "offline")
        self.assertTrue(all(r["status"] == "ok" for r in (a, b, c)))
        self.assertGreater(agent._select_estimate(), 0)
        agent.finalize()
        sel = [json.loads(x) for x in (self.run_dir / "experiments.jsonl").read_text().splitlines()
               if '"final_selection"' in x]
        self.assertEqual(len(sel), 1)
        info = sel[0]
        self.assertEqual(set(info["candidates"]), {a["id"], b["id"], c["id"]})
        for cand in info["candidates"].values():
            self.assertEqual(len(cand["select"]), 2)
        self.assertTrue(agent.final_members)
        self.assertTrue(set(agent.final_members) <= {a["id"], b["id"], c["id"]})
        sub = pd.read_csv(agent.submission_path)
        self.assertEqual(len(sub), len(agent.test))
        self.assertTrue(np.isfinite(sub["y"]).all())

    def test_single_only_if_better_on_every_window(self):
        agent = self.agent()
        a = agent.run_experiment("база", {"family": "lightgbm"}, "offline")
        b = agent.run_experiment("линейная", {"family": "linear"}, "offline")
        members = agent.select_on_holdout()
        info = agent.ensemble_scores["select_folds"]
        if info["choice"].startswith("ensemble"):
            self.assertGreaterEqual(len(set(members)), 2)
        else:  # одиночная победила ансамбль на каждом окне
            ens = max(info["ensembles"].values(), key=np.mean) if agent.task.maximize else min(info["ensembles"].values(), key=np.mean)
            single = info["candidates"][members[0]]["select"]
            sign = 1 if agent.task.maximize else -1
            self.assertTrue(all(sign * (s - e) > 0 for s, e in zip(single, ens)))
        self.assertTrue({a["id"], b["id"]} >= set(members))


if __name__ == "__main__":
    unittest.main()
