"""Финальный аудит: роли таблиц и метрика по умолчанию (без БД)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_db import Table, identify_roles  # noqa: E402
from agent_task import _default_metric, _metric_from_text  # noqa: E402


def T(name, cols):
    return Table("public", name, [(c, "text") for c in cols])


def test_labels_table():
    r = identify_roles([T("train", ["id", "a", "b"]), T("train_labels", ["id", "y"]), T("test", ["id", "a", "b"])])
    assert r["train"].name == "train" and r["labels"].name == "train_labels" and r["target"] == "y"
    assert r["sample"] is None


def test_train_test_parts():
    r = identify_roles([T("train_2024", ["id", "a", "y"]), T("train_2025", ["id", "a", "y"]),
                        T("test_public", ["id", "a"]), T("test_private", ["id", "a"])])
    assert r["target"] == "y" and [t.name for t in r["train_parts"]] == ["train_2025"]
    assert len(r["test_parts"]) == 1


def test_id_only_in_test():
    r = identify_roles([T("train", ["shop", "a", "sales"]), T("test", ["id", "shop", "a"])])
    assert r["train"].name == "train" and r["target"] == "sales"


def test_metric_defaults():
    assert _metric_from_text("Предскажите y.", "classification", 2) is None
    assert _default_metric("", "classification", 2, sample_proba=False) == "macro_f1"
    assert _default_metric("", "classification", 2, sample_proba=True) == "roc_auc"
    assert _metric_from_text("Метрика: F-мера", "classification", 2) == "f1"
    assert _metric_from_text("Метрика: средняя абсолютная ошибка", "regression", 0) == "mae"
