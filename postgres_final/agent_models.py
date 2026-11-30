"""Модели: единый интерфейс fit с весами, early stopping и преобразованием таргета.

Спецификация эксперимента (её пишет LLM):
{
  "family": "lightgbm" | "catboost" | "xgboost" | "histgb" | "extratrees" | "linear",
  "params": {...},                 # гиперпараметры семейства (поверх разумных дефолтов)
  "target_transform": "none" | "log1p" | "sqrt" | "gamma",   # только регрессия
  "offset": "none" | "lag",   # регрессия: учить поправку к прошлому значению сущности (lag_*/te_*)
  "class_weight": "none" | "balanced" | "sqrt_balanced",  # только классификация
  "features": [ ...операции из features.OPS_DOC... ]
}
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FAMILIES = ("lightgbm", "catboost", "xgboost", "histgb", "extratrees", "linear")

DEFAULTS = {
    "lightgbm": {"n_estimators": 3000, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 20,
                 "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "catboost": {"iterations": 3000, "learning_rate": 0.08, "depth": 6},
    "xgboost": {"n_estimators": 3000, "learning_rate": 0.05, "max_depth": 7, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 1.0},
    # sklearn HistGradientBoosting с дефолтами sklearn (lr 0.1, 31 лист) + early stopping: на Bike Sharing
    # (отчёт Егора, 3-ч тест) именно ненастроенный HGB обогнал агента — 66.35 против 68.36 RMSE.
    "histgb": {"max_iter": 2000, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20,
               "l2_regularization": 0.0},
    "extratrees": {"n_estimators": 400, "min_samples_leaf": 2, "max_features": 0.7},
    "linear": {"alpha": 1.0, "C": 1.0},
}
EARLY_STOPPING = 100


class TimeBudget:
    """Колбэки останавливают обучение, если эксперимент выходит за свой лимит времени."""

    def __init__(self, seconds: float):
        self.deadline = time.time() + max(5.0, seconds)

    @property
    def expired(self) -> bool:
        return time.time() > self.deadline


def _sample_weight(y: np.ndarray, mode: str) -> np.ndarray | None:
    if mode in (None, "none"):
        return None
    values, inverse, counts = np.unique(y.astype(str), return_inverse=True, return_counts=True)
    w = len(y) / (len(values) * counts)
    if mode == "sqrt_balanced":
        w = np.sqrt(w)
    return w[inverse].astype(float)


def _prepare(X: pd.DataFrame, cats: list[str], family: str) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if c in cats:
            if family == "catboost":
                X[c] = X[c].astype(str).fillna("__nan__")
            else:
                X[c] = X[c].astype(str).astype("category")
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def _align_categories(frames: list[pd.DataFrame], cats: list[str]) -> list[pd.DataFrame]:
    """Одинаковые коды категорий во всех частях (fit/valid/test)."""
    for c in cats:
        if c in frames[0].columns and str(frames[0][c].dtype) == "category":
            union = pd.api.types.union_categoricals([f[c] for f in frames]).categories
            for f in frames:
                f[c] = f[c].cat.set_categories(union)
    return frames


class Model:
    """Обёртка: одна спецификация -> обучение/предсказание; помнит лучшую итерацию."""

    def __init__(self, spec: dict, task, seed: int = 42, n_jobs: int = 8):
        self.spec = spec
        self.task = task
        self.family = spec.get("family", "lightgbm")
        if self.family not in FAMILIES:
            raise ValueError(f"неизвестное семейство {self.family}; доступны {FAMILIES}")
        self.params = {**DEFAULTS[self.family], **(spec.get("params") or {})}
        # Медленный learning_rate требует больше деревьев; остановит early stopping.
        lr = float(self.params.get("learning_rate", 0.05))
        for key in ("n_estimators", "iterations"):
            if key in self.params and self.family in {"lightgbm", "catboost", "xgboost"}:
                self.params[key] = int(min(20000, max(self.params[key], 150 / max(lr, 1e-3))))
        self.seed = seed
        self.n_jobs = n_jobs
        self.best_iteration: int | None = None
        self.model = None
        self.importance: dict[str, float] = {}
        self.patience = int(spec.get("early_stopping_rounds") or EARLY_STOPPING)
        regression = task.task_type == "regression"
        self.transform = spec.get("target_transform", "none") if regression else "none"
        self.offset = spec.get("offset", "none") if regression else "none"
        if self.transform == "gamma" and self.family != "lightgbm":
            raise ValueError("target_transform=gamma поддерживается только для family=lightgbm")
        # Метрика MAE: по умолчанию учим медиану (L1), а не среднее (L2) — оптимум MAE это медиана.
        # Явно заданный в params objective/loss (LLM, тюнинг) не перетирается.
        # MAPE/SMAPE: тоже L1 — их оптимум ближе к медиане, чем к среднему; для MAPE ещё веса 1/|y| в fit
        # (взвешенная медиана — точный оптимум MAPE). Раньше MAPE учился на L2 (среднее) и завышал прогноз.
        self.l1 = (regression and getattr(task, "metric", None) in {"mae", "medae", "wape", "mape", "smape"}
                   and self.transform != "gamma")
        self.mape_weights = regression and getattr(task, "metric", None) == "mape"
        self._init = None

    # --- таргет ---
    def _base(self, X: pd.DataFrame):
        """offset=lag: прошлое значение сущности (lag_*), если его нет — среднее сущности (te_*), иначе медиана train."""
        if self.offset != "lag":
            return None
        lag = [c for c in X.columns if c.startswith("lag_") and not c.endswith("__gap")]
        te = [c for c in X.columns if c.startswith("te_") and not c.endswith("__count")]
        if not lag and not te:
            raise ValueError("offset=lag: нет столбцов lag_*/te_* — добавьте target_lag/target_encode по ключу сущности")
        base = pd.Series(np.nan, index=X.index, dtype=float)
        for c in lag[:1] + te[:1]:
            base = base.fillna(pd.to_numeric(X[c], errors="coerce"))
        base = base.fillna(self._fallback).to_numpy(float)
        if self.transform in {"log1p", "sqrt", "gamma"}:
            base = np.clip(base, self._floor, None)
        return base

    def _fwd(self, v):
        if self.transform == "log1p":
            return np.log1p(v)
        if self.transform == "sqrt":
            return np.sqrt(v)
        return v

    def _y_forward(self, y, base=None):
        if self.task.task_type == "classification":
            index = {str(c): i for i, c in enumerate(self.task.classes)}
            return np.array([index[str(v)] for v in np.asarray(y)], dtype=int)
        y = np.asarray(y, float)
        mode = self.transform
        if mode == "log1p" and (y <= -1).any():
            raise ValueError("log1p: таргет содержит значения <= -1")
        if mode == "sqrt" and (y < 0).any():
            raise ValueError("sqrt: таргет содержит отрицательные значения")
        if mode == "gamma":
            if (y <= 0).any():
                raise ValueError("gamma: таргет должен быть строго > 0")
            # gamma учится на исходной шкале; offset передаётся как init_score = log(base)
            self._init = np.log(base) if base is not None else None
            return y
        z = self._fwd(y)
        return z - self._fwd(base) if base is not None else z

    def _y_inverse(self, p, base=None):
        mode = self.transform
        if base is not None:
            p = p + self._fwd(base)
        if mode == "log1p":
            return np.expm1(p)
        if mode == "sqrt":
            return np.square(np.clip(p, 0, None))
        return p

    @property
    def n_classes(self):
        return len(self.task.classes)

    # --- обучение ---
    def fit(self, X: pd.DataFrame, y, cats: list[str], X_extra: list[pd.DataFrame] = (), seconds: float = 600,
            n_estimators: int | None = None) -> "Model":
        """Если n_estimators не задан — early stopping на внутреннем куске (10%) обучающей части.

        Валидационная выборка хоста в обучении НЕ участвует — иначе её скор оптимистичен.
        """
        budget = TimeBudget(seconds)
        self.cats = [c for c in cats if c in X.columns]
        self.columns = list(X.columns)
        # Защита от шума — только для ОБУЧАЮЩЕЙ части: валидацию хост считает по нетронутым меткам, поэтому
        # на чистых данных вариант просто не пройдёт проверку, а на шумных — выиграет.
        frac = {"drop2": 0.02, "drop5": 0.05}.get(self.spec.get("noise_filter", "none"), 0.0)
        if frac and len(X) >= 500:
            keep = _noise_keep(X, np.asarray(y), self.cats, self.task, frac, self.seed, self.n_jobs)
            X, y = X.iloc[keep], np.asarray(y)[keep]
        clip = {"q995": 0.005, "q99": 0.01}.get(self.spec.get("target_clip", "none"), 0.0)
        if clip and self.task.task_type == "regression":
            y_num = np.asarray(y, float)
            lo, hi = np.quantile(y_num, [clip, 1 - clip])
            y = np.clip(y_num, lo, hi)
        base = None
        if self.task.task_type == "regression":
            y_num = np.asarray(y, float)
            self._fallback = float(np.median(y_num))
            positive = y_num[y_num > 0]
            self._floor = float(np.quantile(positive, 0.001)) if len(positive) else 1e-6
            base = self._base(X)
        y_enc = self._y_forward(y, base)
        Xp = _prepare(X, self.cats, self.family)
        self._extra_template = [_prepare(e, self.cats, self.family) for e in X_extra]
        if self.family != "catboost":
            _align_categories([Xp, *self._extra_template], self.cats)
            self._categories = {c: Xp[c].cat.categories for c in self.cats if str(Xp[c].dtype) == "category"}
        weights = _sample_weight(np.asarray(y), self.spec.get("class_weight", "none")) \
            if self.task.task_type == "classification" else None
        if self.mape_weights:
            a = np.abs(np.asarray(y, float))
            nz = a[a > 0]
            w_mape = 1.0 / np.maximum(a, float(np.quantile(nz, 0.01)) if len(nz) else 1.0)
            weights = w_mape / w_mape.mean()

        use_es = n_estimators is None and self.family in {"lightgbm", "catboost", "xgboost"}
        if use_es:
            strat = y_enc if self.task.task_type == "classification" and np.bincount(y_enc).min() >= 2 else None
            tr, es = train_test_split(np.arange(len(Xp)), test_size=0.1, random_state=self.seed, stratify=strat)
        else:
            tr, es = np.arange(len(Xp)), None
        w_tr = weights[tr] if weights is not None else None
        getattr(self, f"_fit_{self.family}")(Xp, y_enc, tr, es, w_tr, weights, budget, n_estimators)
        return self

    def _fit_lightgbm(self, X, y, tr, es, w_tr, w, budget, n_estimators):
        import lightgbm as lgb

        params = dict(self.params, random_state=self.seed, n_jobs=self.n_jobs, verbose=-1)
        if n_estimators:
            params["n_estimators"] = n_estimators
        if self.task.task_type == "classification":
            params.setdefault("objective", "multiclass" if self.n_classes > 2 else "binary")
            est = lgb.LGBMClassifier(**params)
        else:
            if self.transform == "gamma":
                params["objective"] = "gamma"
                params["metric"] = "l2"  # early stopping по квадратичной ошибке — как у метрики задачи
            elif self.l1:
                params.setdefault("objective", "l1")
                params.setdefault("metric", "l1")
            est = lgb.LGBMRegressor(**params)

        def stop_on_time(env):
            if budget.expired:
                raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)

        callbacks = [stop_on_time]
        fit_kw = {"sample_weight": w_tr, "categorical_feature": [c for c in self.cats if c in X.columns] or "auto"}
        if self._init is not None:
            fit_kw["init_score"] = self._init[tr]
        if es is not None:
            fit_kw["eval_set"] = [(X.iloc[es], y[es])]
            fit_kw["eval_sample_weight"] = [w[es]] if w is not None else None
            if self._init is not None:
                fit_kw["eval_init_score"] = [self._init[es]]
            callbacks.append(lgb.early_stopping(self.patience, verbose=False))
        est.fit(X.iloc[tr], y[tr], callbacks=callbacks, **fit_kw)
        self.model = est
        self.best_iteration = int(est.best_iteration_ or est.n_estimators) if es is not None else est.n_estimators
        self.importance = dict(zip(X.columns, est.booster_.feature_importance("gain").astype(float)))

    def _fit_catboost(self, X, y, tr, es, w_tr, w, budget, n_estimators):
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool

        params = dict(self.params, random_seed=self.seed, thread_count=self.n_jobs, verbose=False,
                      allow_writing_files=False)
        if n_estimators:
            params["iterations"] = n_estimators
        if self.task.task_type == "classification":
            params.setdefault("loss_function", "MultiClass" if self.n_classes > 2 else "Logloss")
            est = CatBoostClassifier(**params)
        else:
            params.setdefault("loss_function", "MAE" if self.l1 else "RMSE")
            est = CatBoostRegressor(**params)

        class _Stop:
            def after_iteration(self, info):
                return not budget.expired

        cats = [c for c in self.cats if c in X.columns]
        train_pool = Pool(X.iloc[tr], y[tr], cat_features=cats, weight=w_tr)
        kw = {"callbacks": [_Stop()]}
        if es is not None:
            kw["eval_set"] = Pool(X.iloc[es], y[es], cat_features=cats, weight=w[es] if w is not None else None)
            kw["early_stopping_rounds"] = self.patience
            kw["use_best_model"] = True
        est.fit(train_pool, **kw)
        self.model = est
        self.best_iteration = int(est.get_best_iteration() + 1) if es is not None else int(est.tree_count_)
        self.importance = dict(zip(X.columns, est.get_feature_importance().astype(float)))

    def _fit_xgboost(self, X, y, tr, es, w_tr, w, budget, n_estimators):
        import xgboost as xgb

        class _Stop(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                return budget.expired

        # Категории -> числовые коды: нативные категории XGBoost ломаются на значениях,
        # которых не было в обучении (на временном сплите давало RMSE x6).
        X = self._codes(X)
        params = dict(self.params, random_state=self.seed, n_jobs=self.n_jobs, tree_method="hist",
                      callbacks=[_Stop()])
        if n_estimators:
            params["n_estimators"] = n_estimators
        if es is not None:
            params["early_stopping_rounds"] = self.patience
        if self.l1:
            params.setdefault("objective", "reg:absoluteerror")
            params.setdefault("eval_metric", "mae")
        est = xgb.XGBClassifier(**params) if self.task.task_type == "classification" else xgb.XGBRegressor(**params)
        kw = {"sample_weight": w_tr, "verbose": False}
        if es is not None:
            kw["eval_set"] = [(X.iloc[es], y[es])]
            kw["sample_weight_eval_set"] = [w[es]] if w is not None else None
        est.fit(X.iloc[tr], y[tr], **kw)
        self.model = est
        self.best_iteration = int(est.best_iteration + 1) if es is not None else int(params["n_estimators"])
        self.importance = {k: float(v) for k, v in zip(X.columns, est.feature_importances_)}

    def _fit_histgb(self, X, y, tr, es, w_tr, w, budget, n_estimators):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        Xn = self._codes(X)
        # нативные категории HGB — только при кардинальности <= max_bins (иначе sklearn падает), остальное — коды
        self._hgb_mask = [c in self.cats and str(X[c].dtype) == "category" and len(X[c].cat.categories) <= 250
                          for c in X.columns]
        params = dict(self.params, random_state=self.seed)
        if n_estimators:
            params.update(max_iter=int(n_estimators), early_stopping=False)
        else:
            params.update(early_stopping=True, validation_fraction=0.1, n_iter_no_change=max(10, self.patience // 5))
        params["categorical_features"] = self._hgb_mask if any(self._hgb_mask) else None
        if self.l1:
            params.setdefault("loss", "absolute_error")
        # У HGB нет колбэка времени: учим порциями (warm_start) и останавливаемся по бюджету опыта — иначе на
        # больших данных с L1-loss один опыт шёл 856 с (ревью) и мог вывести весь прогон за 2 часа.
        total = int(params.pop("max_iter", 100))
        params["warm_start"] = True
        est = (HistGradientBoostingClassifier if self.task.task_type == "classification" else HistGradientBoostingRegressor)(**params)
        Xtr = Xn.iloc[tr].to_numpy(float)
        done = 0
        while done < total:
            done = min(total, done + max(25, total // 8))
            est.set_params(max_iter=done)
            est.fit(Xtr, y[tr], sample_weight=w_tr)
            if est.n_iter_ < done or budget.expired:  # ранняя остановка сработала или кончилось время опыта
                break
        self.model = est
        self.best_iteration = int(est.n_iter_)
        self.importance = {}  # у HGB нет встроенной важности; permutation importance — дорого

    def _fit_extratrees(self, X, y, tr, es, w_tr, w, budget, n_estimators):
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

        Xn = self._numeric_matrix(X)
        params = dict(self.params, random_state=self.seed, n_jobs=self.n_jobs)
        if n_estimators:
            params["n_estimators"] = n_estimators
        est = ExtraTreesClassifier(**params) if self.task.task_type == "classification" else ExtraTreesRegressor(**params)
        est.fit(Xn[tr], y[tr], sample_weight=w_tr)
        self.model = est
        self.best_iteration = params["n_estimators"]
        self.importance = dict(zip(X.columns, est.feature_importances_.astype(float)))

    def _fit_linear(self, X, y, tr, es, w_tr, w, budget, n_estimators):
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        Xn = self._linear_matrix(X, fit=True)
        # power=True: Йео-Джонсон делает скошенные признаки ближе к нормальным — линейной модели это важно
        # (деревьям — нет, они смотрят только на порядок значений).
        if self.params.get("power"):
            from sklearn.preprocessing import PowerTransformer

            scaler = PowerTransformer(method="yeo-johnson", standardize=True)
            Xn = np.clip(np.nan_to_num(Xn, nan=0.0), -1e6, 1e6)
        else:
            scaler = StandardScaler()
        if self.task.task_type == "classification":
            # sklearn не прервать посреди fit: многоклассовая логрегрессия на 70 тыс. строк шла 910 с при бюджете
            # опыта 600 и съедала время всего запуска. Линейной модели хватает подвыборки.
            if len(tr) > 20000:
                tr = np.sort(np.random.default_rng(self.seed).choice(tr, 20000, replace=False))
                w_tr = w[tr] if w is not None else None
            est = make_pipeline(scaler, LogisticRegression(C=self.params.get("C", 1.0), max_iter=200, tol=1e-3))
            est.fit(Xn[tr], y[tr], logisticregression__sample_weight=w_tr)
        else:
            if self.params.get("penalty") == "l1":
                # L1 отбирает признаки среди сотен коллинеарных (mean3/mean24/lag/dev); alpha задаётся в долях
                # std таргета, чтобы масштаб не зависел от задачи (по ревью: −3% MAE против Ridge в задаче 2)
                from sklearn.linear_model import Lasso

                r = float(self.params.get("l1_alpha", 0.003))
                est = make_pipeline(scaler, Lasso(alpha=r * float(np.std(y[tr])) or 1e-3, max_iter=3000, tol=1e-3,
                                                  selection="random", random_state=self.seed))
            else:
                est = make_pipeline(scaler, Ridge(alpha=self.params.get("alpha", 1.0)))
            est.fit(Xn[tr], y[tr])
        self.model = est
        self.best_iteration = None
        coef = np.abs(est[-1].coef_).reshape(-1, Xn.shape[1]).mean(axis=0)
        # Важность — по исходным столбцам (сумма по их индикаторам): по lin_0…lin_20 LLM не понимала, о чём речь.
        self.importance = {}
        for c, v in zip(self._lin_names, coef):
            self.importance[c] = self.importance.get(c, 0.0) + float(v)

    def _codes(self, X):
        out = X.copy()
        for c in self.cats:
            if str(out[c].dtype) == "category":
                out[c] = out[c].cat.codes.replace(-1, np.nan).astype(float)
        return out

    def _numeric_matrix(self, X):
        out = X.copy()
        for c in self.cats:
            out[c] = out[c].cat.codes if str(out[c].dtype) == "category" else out[c]
        return out.astype(float).fillna(-999.0).to_numpy()

    def _linear_matrix(self, X, fit=False):
        num = [c for c in X.columns if c not in self.cats]
        A = X[num].astype(float)
        if fit:
            self._lin_median = A.median()
            self._lin_dummies = {c: X[c].astype(str).value_counts().index[:30].tolist() for c in self.cats}
        A = A.fillna(self._lin_median).fillna(0.0)
        parts = [A.to_numpy(), X[num].isna().to_numpy().astype(float)]
        self._lin_names = num + num + [c for c in self.cats for _ in self._lin_dummies[c]]
        for c in self.cats:
            vals = X[c].astype(str)
            parts.append(np.stack([(vals == v).to_numpy() for v in self._lin_dummies[c]], axis=1).astype(float)
                         if self._lin_dummies[c] else np.zeros((len(X), 0)))
        return np.hstack(parts)

    # --- предсказание ---
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Регрессия: значения в исходной шкале. Классификация: proba [n, k] в порядке task.classes."""
        base = self._base(X[self.columns]) if self.task.task_type == "regression" else None
        Xp = _prepare(X[self.columns], self.cats, self.family)
        if self.family != "catboost":
            for c, cats in getattr(self, "_categories", {}).items():
                Xp[c] = Xp[c].cat.set_categories(cats)
        if self.family == "xgboost":
            Xp = self._codes(Xp)
        elif self.family == "histgb":
            Xp = self._codes(Xp).to_numpy(float)
        elif self.family == "extratrees":
            Xp = self._numeric_matrix(Xp)
        elif self.family == "linear":
            Xp = self._linear_matrix(Xp)
        if self.task.task_type == "classification":
            proba = self.model.predict_proba(Xp)
            full = np.zeros((len(X), self.n_classes))
            seen = getattr(self.model, "classes_", np.arange(proba.shape[1]))
            full[:, np.asarray(seen, int)] = proba
            return full
        if self.transform == "gamma":
            raw = np.asarray(self.model.predict(Xp, raw_score=True), float)
            return np.exp(raw + (np.log(base) if base is not None else 0.0))
        return self._y_inverse(np.asarray(self.model.predict(Xp), float), base)


_VALID_PARAMS: dict[str, set[str]] = {}


def valid_params(family: str) -> set[str]:
    """Допустимые имена гиперпараметров семейства — чтобы опечатку LLM поймать ДО обучения.

    LightGBM и XGBoost принимают **kwargs и молча игнорируют неизвестное (хуже падения),
    CatBoost падает с TypeError. Берём сигнатуры конструкторов + алиасы LightGBM.
    """
    if family in _VALID_PARAMS:
        return _VALID_PARAMS[family]
    import inspect

    names: set[str] = set()
    if family == "lightgbm":
        import lightgbm as lgb

        names |= set(inspect.signature(lgb.LGBMModel.__init__).parameters)
        try:
            aliases = lgb.basic._ConfigAliases._get_all_param_aliases()
            names |= set(aliases)
            for values in aliases.values():
                names |= set(values)
        except Exception:  # приватный API: если поменяется — просто без алиасов
            pass
    elif family == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        names |= set(inspect.signature(CatBoostRegressor.__init__).parameters)
        names |= set(inspect.signature(CatBoostClassifier.__init__).parameters)
    elif family == "xgboost":
        import xgboost as xgb

        names |= set(xgb.XGBRegressor().get_params()) | {"eta", "lambda", "alpha", "max_leaves", "max_bin", "gamma"}
    elif family == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        names |= set(inspect.signature(HistGradientBoostingRegressor.__init__).parameters)
        names |= set(inspect.signature(HistGradientBoostingClassifier.__init__).parameters)
    elif family == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor

        names |= set(inspect.signature(ExtraTreesRegressor.__init__).parameters)
    elif family == "linear":
        names |= {"alpha", "C", "power", "penalty", "l1_alpha"}
    names -= {"self", "kwargs"}
    _VALID_PARAMS[family] = names
    return names



def _noise_keep(X: pd.DataFrame, y: np.ndarray, cats: list[str], task, frac: float, seed: int, n_jobs: int) -> np.ndarray:
    """Индексы строк, которые оставить: убираем долю frac самых «подозрительных» по out-of-fold быстрой модели.

    Регрессия — самые большие |остатки| (испорченные метки: лишний ноль, не та единица измерения).
    Классификация — самая низкая предсказанная вероятность собственного класса (перепутанные метки)."""
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    Xp = _prepare(X, cats, "lightgbm")
    regression = task.task_type == "regression"
    if regression:
        target = np.asarray(y, float)
        score = np.zeros(len(Xp))
    else:
        classes = {str(c): i for i, c in enumerate(task.classes)}
        target = np.array([classes[str(v)] for v in y])
        score = np.zeros(len(Xp))
    for tr, va in KFold(3, shuffle=True, random_state=seed).split(Xp):
        params = dict(n_estimators=150, learning_rate=0.1, num_leaves=31, verbose=-1, n_jobs=n_jobs, random_state=seed)
        if regression:
            m = lgb.LGBMRegressor(objective="l1", **params).fit(Xp.iloc[tr], target[tr])
            score[va] = np.abs(target[va] - m.predict(Xp.iloc[va]))
        else:
            m = lgb.LGBMClassifier(**params).fit(Xp.iloc[tr], target[tr])
            proba = np.zeros((len(va), len(task.classes)))
            proba[:, m.classes_] = m.predict_proba(Xp.iloc[va])
            score[va] = -proba[np.arange(len(va)), target[va]]
    cut = np.quantile(score, 1 - frac)
    return np.flatnonzero(score <= cut)
