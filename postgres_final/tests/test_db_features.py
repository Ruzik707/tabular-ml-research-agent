"""Связанные таблицы и шум: агрегаты не видят будущее, внешний ключ с другим именем, фильтр испорченных меток."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_db import FeatureBuilder  # noqa: E402


def _quiet(message):
    pass


def test_pit_aggregate_ignores_future_rows():
    full = pd.DataFrame({"cid": ["1", "1", "2"], "snap": pd.to_datetime(["2025-01-10", "2025-03-01", "2025-02-01"])})
    tx = pd.DataFrame({"cid": ["1"] * 4 + ["2"] * 3,
                       "ts": pd.to_datetime(["2025-01-01", "2025-01-05", "2025-02-20", "2025-06-01",
                                             "2025-01-03", "2025-01-25", "2025-03-01"]),
                       "amount": [10, 20, 30, 1000, 5, 5, 999.0], "cat": list("ababaab")})
    b = FeatureBuilder(full.copy(), protected=set(), log=_quiet)
    b.event_time = "snap"
    b._pit_aggregate("tx", tx, {"dim_col": "cid", "base_col": "cid"}, "ts")
    assert b.full["tx__pit_count"].tolist() == [2.0, 3.0, 2.0]
    assert b.full["tx__pit_sum_amount"].tolist() == [30.0, 60.0, 10.0]  # 1000 и 999 — после среза
    assert b.full["tx__pit_max_amount"].max() == 30.0
    assert b.full["tx__pit_count_30d"].tolist() == [2.0, 1.0, 2.0]


def test_declared_foreign_key_with_different_names():
    full = pd.DataFrame({"client_ref": [str(i) for i in range(5000, 5100)] * 2, "x": np.arange(200)})
    clients = pd.DataFrame({"client_no": np.arange(5000, 5100), "region": ["a", "b"] * 50})
    plain = FeatureBuilder(full.copy(), protected=set(), log=_quiet)
    assert not plain.try_join("clients", clients)  # по именам колонок связь не найти
    fk = FeatureBuilder(full.copy(), protected=set(), log=_quiet, declared={"clients": [("client_ref", "client_no")]})
    assert fk.try_join("clients", clients)
    assert "region" in fk.full.columns and fk.full["region"].notna().all()


def test_noise_filter_finds_corrupted_labels():
    # В отдельном процессе: в некоторых окружениях плагины pytest грузят torch, и его OpenMP конфликтует
    # с OpenMP LightGBM (segfault). В решении torch не импортируется.
    import subprocess
    code = """
import sys, numpy as np, pandas as pd
from types import SimpleNamespace
sys.path.insert(0, %r)
from agent_models import _noise_keep
rng = np.random.default_rng(0)
X = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
y = 10 * X.a.to_numpy() + X.b.to_numpy() + rng.normal(0, 0.5, 3000)
bad = rng.choice(3000, 60, replace=False)
y[bad] += 200
keep = _noise_keep(X, y, [], SimpleNamespace(task_type="regression"), 0.02, 0, 2)
print(len(set(bad) - set(keep)))
""" % str(Path(__file__).resolve().parent.parent)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert int(out.strip().splitlines()[-1]) >= 54  # >= 90% испорченных меток убрано
