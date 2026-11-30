"""Схема валидации и проверка сдвига train/test.

Главная идея: валидация должна быть похожа на то, как test отличается от train.
Если test лежит «в будущем» по какому-то столбцу (год, дата), валидируемся
на последних периодах train, а не на случайных строках.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold, train_test_split


def _time_like_columns(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> list[tuple[str, pd.Series]]:
    """Все столбцы, где test целиком «позже» train; сначала — с наименьшей долей уникальных (периоды),
    но подсказка AGENT_TIME_COLUMN (время события, найденное адаптером БД) — первой."""
    found = []
    for col in cols:
        tr, te = train[col], test[col]
        values_tr = pd.to_numeric(tr, errors="coerce")
        values_te = pd.to_numeric(te, errors="coerce")
        if values_tr.notna().mean() < 0.95 or values_te.notna().mean() < 0.95:
            # Дата строкой распознаётся по содержимому, а не по имени столбца (event_ts, created, период — тоже время)
            if tr.dtype == object or str(tr.dtype).startswith(("string", "str")):
                # Текст без цифр («Morning» в time_of_day) — не дата; иначе dateutil разбирает каждую строку минутами.
                probe = tr.dropna().astype(str).head(500)
                named = any(k in col.lower() for k in ("date", "time", "дата"))
                # Имя без «date/time» — только полная дата (2025-07-20, 20.07.2025, 2025/07/20 [и время]) у ≥ 90% строк:
                # коды «12-5», версии «1.2», телефоны и счёт «3:1» датой не считаются.
                pattern = (r"\d{1,4}[-/.:]\d{1,2}" if named else
                           r"\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?\s*")
                hit = probe.str.contains(pattern) if named else probe.str.fullmatch(pattern)
                if probe.empty or hit.mean() < 0.9:
                    continue
                values_tr = pd.to_datetime(tr, errors="coerce", format="mixed")
                values_te = pd.to_datetime(te, errors="coerce", format="mixed")
                if values_tr.notna().mean() < 0.95 or values_te.notna().mean() < 0.95:
                    continue
                epoch = pd.Timestamp(0)
                values_tr = (values_tr - epoch).dt.total_seconds()
                values_te = (values_te - epoch).dt.total_seconds()
            else:
                continue
        # test «позже» train: строго позже или с общей только граничной точкой (тот же день на стыке)
        later = values_te.min() > values_tr.max() or (values_te.min() >= values_tr.max() and values_te.quantile(0.05) > values_tr.quantile(0.95))
        if later and values_tr.nunique() > 1:
            found.append((col, values_tr, values_tr.nunique() / len(values_tr)))
    hint = os.getenv("AGENT_TIME_COLUMN")
    found.sort(key=lambda t: (t[0] != hint, t[2]))
    return [(col, values) for col, values, _ in found]


def _time_like_column(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[str, pd.Series] | None:
    """Ищем столбец, где все значения test строго больше всех значений train."""
    found = _time_like_columns(train, test, cols)
    return found[0] if found else None


def _take_periods(values: pd.Series, upper, share: float, n: int):
    """Самые поздние периоды строго меньше upper, пока не наберём share*n строк.
    Через накопленные частоты: раньше цикл по уникальным значениям с маской на каждом шаге был O(n²)
    и на 1.5 млн строк с непрерывным временем зависал на десятки минут."""
    window = values[values < upper] if upper is not None else values
    counts = window.dropna().value_counts().sort_index(ascending=False)
    if counts.empty:
        return None
    cum = counts.cumsum().to_numpy()
    idx = min(int(np.searchsorted(cum, share * n, side="left")), len(counts) - 1)
    return counts.index[idx]


def _new_entity_column(task, train: pd.DataFrame, test: pd.DataFrame):
    """Столбец-сущность, которая повторяется в train (≥ 3 строки на значение в среднем), а в test почти вся новая
    (< 5% строк test со значением из train). Возвращает (имя, группы train) или None."""
    if os.getenv("AGENT_GROUP_CV", "1") == "0":
        return None
    n = len(train)
    best = None
    for col in task.feature_cols:
        if col == task.id_col or col.endswith(("__ts_days", "__year", "__month", "__day", "__dow", "__hour")):
            continue
        s = train[col]
        if pd.api.types.is_float_dtype(s) and not np.allclose(s.dropna().head(5000), np.round(s.dropna().head(5000))):
            continue
        nunique = s.nunique(dropna=True)
        if not (20 <= nunique <= n / 3) or s.isna().mean() > 0.05:
            continue
        seen = set(s.dropna().astype(str))
        t = test[col].dropna().astype(str)
        if len(t) < 0.5 * len(test) or t.isin(seen).mean() >= 0.05 or t.nunique() < 5:
            continue
        reps = n / nunique
        if best is None or reps > best[0]:
            best = (reps, col)
    if best is None:
        return None
    col = best[1]
    return col, train[col].astype(str).fillna("__nan__").to_numpy()


def _time_windows(values: pd.Series, n: int, idx: np.ndarray, share: float, count: int) -> list:
    """Расширяющиеся окна «прошлое -> следующий период», от самого позднего к раннему: окно i проверяется на
    периодах сразу перед окном i-1 и обучается на всём, что раньше. Границы — по периодам (значения не режутся)."""
    folds, upper = [], None
    for _ in range(max(1, count)):
        threshold = _take_periods(values, upper, share, n)
        if threshold is None:
            break
        valid_mask = ((values >= threshold) & ((values < upper) if upper is not None else True)).to_numpy()
        fit_mask = (values < threshold).to_numpy()
        if fit_mask.sum() < 0.3 * n or valid_mask.sum() < 0.03 * n:
            break
        folds.append((idx[fit_mask], idx[valid_mask]))
        upper = threshold
    return folds


def _time_split(col: str, values: pd.Series, n: int, idx: np.ndarray, valid_frac: float, n_folds: int) -> dict | None:
    """Временная валидация с отложенными периодами для выбора финала.

    Сотни опытов, отобранных по одним и тем же фолдам, дают оптимистичного лидера («проклятие победителя»):
    на временных данных лучший по CV часто хуже на следующем периоде. Поэтому, если периодов хватает
    (≥ 3 окна), самые поздние 1–2 окна откладываются: поиск их не видит, а финал (одна модель или ансамбль)
    выбирается по ним среди короткого списка. Если окон меньше трёх — прежняя схема, отложенных окон нет.
    AGENT_TIME_WINDOWS — желаемое число окон (по умолчанию 4), AGENT_TIME_SELECT=0 — выключить отложенные окна."""
    windows = max(2, int(os.getenv("AGENT_TIME_WINDOWS", 4)))
    folds, select = [], []
    if os.getenv("AGENT_TIME_SELECT", "1") != "0" and windows >= 3:
        # окна поменьше, чтобы самое раннее обучение всё ещё было ≥ 40% строк. Окно округляется вверх до целых
        # периодов: при крупных периодах (8 лет по 12%) доля 15% даёт окна по 2 года и окон не хватает —
        # тогда пробуем окна мельче, вплоть до одного периода.
        folds = []
        for share in (0.6 / windows, 0.1, 0.07, 0.05):
            share = min(valid_frac, share)
            found = _time_windows(values, n, idx, share, windows)
            if len(found) > len(folds):
                folds = found
            if len(folds) >= windows:
                break
        if len(folds) >= 3:
            k = 2 if len(folds) >= 4 else 1
            select, folds = folds[:k], folds[k:]
        else:
            folds = []
    if not folds:
        folds = _time_windows(values, n, idx, valid_frac, n_folds)
    if not folds or not 0.05 <= len(folds[0][1]) / n <= 0.5:
        return None
    periods = ", ".join(f"{col}∈valid#{i + 1}: {len(v)} строк" for i, (_, v) in enumerate(folds))
    note = (f"test целиком позже train по '{col}' (test.min > train.max) — валидация «обучение на прошлом, "
            f"проверка на следующем периоде», {len(folds)} фолд(а) поиска ({periods}); случайный holdout был бы слишком оптимистичен")
    if select:
        note += (f"; {len(select)} самых поздних окна ({', '.join(str(len(v)) for _, v in select)} строк) отложены: "
                 "поиск их не видит, по ним выбирается финал")
    return {"kind": "time", "column": col, "folds": folds, "select_folds": select,
            "fit_idx": folds[0][0], "valid_idx": folds[0][1], "note": note}


def choose_split(task, train: pd.DataFrame, test: pd.DataFrame, seed: int = 42, valid_frac: float = 0.2,
                 n_folds: int = 2) -> dict:
    """Несколько фолдов: оценка по одному сплиту слишком шумная, чтобы различать гипотезы.

    folds[0] — самый похожий на test (последний период при временном сдвиге); на нём считается диагностика.
    """
    y = train[task.target]
    n = len(train)
    idx = np.arange(n)
    # Перебираем кандидатов: если на первом (например, редкая дата из справочника) фолды не собрались,
    # пробуем следующий, а не уходим сразу в случайный k-fold.
    for col, values in _time_like_columns(train, test, task.feature_cols):
        split = _time_split(col, values, n, idx, valid_frac, n_folds)
        if split is not None:
            return split
    group = _new_entity_column(task, train, test)
    if group is not None:
        # Сущности test (пациенты, магазины, устройства) в train не встречаются: случайный holdout кладёт строки
        # одной сущности и в fit, и в valid — оценка оптимистична и награждает запоминание сущности.
        from sklearn.model_selection import GroupShuffleSplit

        col, groups = group
        k = 5 if n < 10000 else max(1, n_folds)
        splitter = GroupShuffleSplit(n_splits=k, test_size=0.2, random_state=seed)
        folds = [(np.sort(a), np.sort(b)) for a, b in splitter.split(idx, groups=groups)]
        return {"kind": f"group_holdout_x{k}", "column": None, "group_column": col, "folds": folds,
                "fit_idx": folds[0][0], "valid_idx": folds[0][1],
                "note": f"group_holdout_x{k}: значения '{col}' повторяются в train, но в test почти все новые — "
                        "валидация по группам (сущности valid не встречаются в fit), как и в test"}
    small = os.getenv("AGENT_SMALL_DATA_CV", "1") != "0" and n < 10000
    if small:
        # Маленькие данные: holdout 20% — это ~100 строк, разница моделей тонет в шуме (на 455 строках
        # валидация обещала ROC-AUC 0.9997, test дал 0.9983). Повторный k-fold проверяет каждую строку.
        k, repeats = 5, (2 if n < 2000 else 1)
        strat_ok = task.task_type == "classification" and y.value_counts().min() >= k
        cls = RepeatedStratifiedKFold if strat_ok else RepeatedKFold
        splitter = cls(n_splits=k, n_repeats=repeats, random_state=seed)
        folds = [(np.sort(a), np.sort(b)) for a, b in splitter.split(idx, y if strat_ok else None)]
        kind = ("stratified_" if strat_ok else "") + f"{k}fold" + (f"_x{repeats}" if repeats > 1 else "")
        return {"kind": kind, "column": None, "folds": folds, "fit_idx": folds[0][0], "valid_idx": folds[0][1],
                "note": f"{kind}: мало данных ({n} строк) — повторный k-fold вместо holdout; "
                        "явного временного сдвига test относительно train не найдено"}
    stratify = None
    if task.task_type == "classification" and y.value_counts().min() >= max(2, n_folds):
        stratify = y
    # Повторный holdout 80/20 с разными seed: обучающая часть остаётся большой, а шум оценки усредняется.
    folds = []
    for i in range(max(1, n_folds)):
        fit_idx, valid_idx = train_test_split(idx, test_size=valid_frac, random_state=seed + i, stratify=stratify)
        folds.append((np.sort(fit_idx), np.sort(valid_idx)))
    kind = ("stratified_" if stratify is not None else "random_") + "holdout" + (f"_x{n_folds}" if n_folds > 1 else "")
    return {"kind": kind, "column": None, "folds": folds, "fit_idx": folds[0][0], "valid_idx": folds[0][1],
            "note": f"{kind}: явного временного сдвига test относительно train не найдено"}


def adversarial_check(task, train: pd.DataFrame, test: pd.DataFrame, seed: int = 42, n_jobs: int = 8,
                      exclude: list[str] | None = None) -> dict:
    """Насколько test отличим от train: AUC классификатора train-vs-test и самые «сдвинутые» признаки."""
    import lightgbm as lgb

    cols = [c for c in task.feature_cols if c not in (exclude or [])]
    if not cols:
        return {}
    rng = np.random.default_rng(seed)
    n = min(len(train), len(test), 20000)
    a = train[cols].iloc[rng.choice(len(train), n, replace=False)]
    b = test[cols].iloc[rng.choice(len(test), n, replace=False)]
    X = pd.concat([a, b], ignore_index=True)
    for c in cols:
        if c in task.cat_cols:
            X[c] = X[c].astype(str).astype("category")
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    y = np.r_[np.zeros(n), np.ones(n)]
    oof = np.zeros(len(y))
    importance = np.zeros(len(cols))
    for fit, val in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y):
        model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, num_leaves=31, verbose=-1,
                                   n_jobs=n_jobs, random_state=seed)
        model.fit(X.iloc[fit], y[fit])
        oof[val] = model.predict_proba(X.iloc[val])[:, 1]
        importance += model.booster_.feature_importance("gain")
    from sklearn.metrics import roc_auc_score

    auc = float(roc_auc_score(y, oof))
    share = importance / max(importance.sum(), 1e-9)
    top = sorted(zip(cols, share), key=lambda t: -t[1])[:8]
    verdict = ("сильный сдвиг: test заметно отличается от train" if auc > 0.8 else
               "умеренный сдвиг" if auc > 0.6 else "train и test похожи")
    return {"auc": round(auc, 4), "verdict": verdict, "excluded": exclude or [],
            "top_shifted_features": [{"feature": c, "importance_share": round(float(s), 3)} for c, s in top]}
