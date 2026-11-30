"""Очистка значений: python -m unittest tests.test_clean"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_clean import clean_values  # noqa: E402


def dirty_frames(n=200, seed=0):
    rng = np.random.default_rng(seed)
    tr = pd.DataFrame({"id": np.arange(n), "sex": rng.choice(["Male", "Female"], n).astype(object),
                       "money": [f"${v:,}" for v in rng.integers(0, 50000, n)],
                       "hours": rng.integers(10, 60, n).astype(float),
                       "y": rng.choice(["0", "1"], n).astype(object)})
    tr.loc[:9, "sex"] = ["MALE", " female", "male ", "N/A", "?", "null", "FEMALE", "-", "Male", "Female"]
    tr.loc[10:14, "hours"] = -999
    tr.loc[15:17, "y"] = ["", "?", None]
    te = tr.drop(columns="y").head(50).copy()
    te["id"] += 1000
    return tr, te


class CleanTest(unittest.TestCase):
    def test_column_empty_in_test(self):
        # Ames: в train «NA» текстом, в test столбец целиком пустой (float NaN) — .str падал
        tr = pd.DataFrame({"id": range(6), "pool": ["NA", "Gd", "NA", "Ex", "NA", "NA"], "y": range(6)})
        te = pd.DataFrame({"id": range(6, 9), "pool": [np.nan] * 3})
        clean_values(tr, te, "id", "y")
        self.assertTrue(tr["pool"].isna().sum() == 4 and te["pool"].isna().all())

    def test_dirty_values_fixed(self):
        tr, te = dirty_frames()
        n_test, ids = len(te), te["id"].tolist()
        report = clean_values(tr, te, "id", "y")
        self.assertEqual(set(tr["sex"].dropna()), {"Male", "Female"})
        self.assertEqual(int(tr["sex"].isna().sum()), 4)
        self.assertTrue(pd.api.types.is_numeric_dtype(tr["money"]) and pd.api.types.is_numeric_dtype(te["money"]))
        self.assertEqual(report["sentinels_to_nan"]["hours"]["values"], [-999.0])
        self.assertFalse((tr["hours"] == -999).any() or (te["hours"] == -999).any())
        self.assertEqual(len(tr), 197)  # три строки без таргета удалены
        self.assertEqual(list(tr.index), list(range(197)))
        self.assertEqual(tr["y"].dtype, np.int64)
        self.assertEqual((len(te), te["id"].tolist()), (n_test, ids))  # test не теряет строк и не меняет id

    def test_clean_data_untouched(self):
        rng = np.random.default_rng(1)
        tr = pd.DataFrame({"id": range(300), "a": rng.normal(size=300), "k": rng.integers(0, 5, 300),
                           "c": rng.choice(["x", "y", "z"], 300), "ticket": rng.choice(["A/5 211", "347082", "PC 17599"], 300),
                           "y": rng.integers(0, 2, 300)})
        te = tr.drop(columns="y").copy()
        a, b = tr.copy(), te.copy()
        self.assertEqual(clean_values(tr, te, "id", "y"), {})
        pd.testing.assert_frame_equal(tr, a)
        pd.testing.assert_frame_equal(te, b)

    def test_switch_off(self):
        tr, te = dirty_frames()
        a = tr.copy()
        with mock.patch.dict("os.environ", {"AGENT_CLEAN": "0"}):
            self.assertEqual(clean_values(tr, te, "id", "y"), {})
        pd.testing.assert_frame_equal(tr, a)


if __name__ == "__main__":
    unittest.main()


class SentinelTest(unittest.TestCase):
    def test_several_sentinels_with_negative_values(self):
        rng = np.random.default_rng(0)
        s = pd.Series(rng.normal(size=2000))  # нормальные значения есть и отрицательные
        junk = rng.random(2000) < 0.06
        s[junk] = rng.choice([-999.0, 9999.0, 1e6], junk.sum())
        from agent_clean import _sentinel
        self.assertEqual(sorted(_sentinel(s, s)), [-999.0, 9999.0, 1e6])

    def test_clean_data_untouched(self):
        rng = np.random.default_rng(1)
        from agent_clean import _sentinel
        self.assertEqual(_sentinel(pd.Series(rng.lognormal(3, 1, 5000).round()), None), [])  # хвост, но не заглушки
        self.assertEqual(_sentinel(pd.Series(rng.integers(-1, 5, 3000).astype(float)), None), [])  # -1 — обычное значение
