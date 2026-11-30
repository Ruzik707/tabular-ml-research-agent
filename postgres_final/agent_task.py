"""Понимание задачи: поиск файлов, target, тип задачи, метрика, профиль данных."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from agent_clean import MISSING_TOKENS, clean_values
from agent_metrics import METRICS, normalize_metric


@dataclass
class Task:
    task_dir: Path
    description: str
    train_path: Path
    test_path: Path
    sample_path: Path | None
    dictionary_path: Path | None
    id_col: str | None
    target: str
    task_type: str  # "regression" | "classification"
    metric: str
    output_mode: str = "label"  # "label" | "proba" (бинарная вероятность)
    classes: list = field(default_factory=list)
    cat_cols: list = field(default_factory=list)
    feature_cols: list = field(default_factory=list)
    dictionary: dict = field(default_factory=dict)

    @property
    def maximize(self) -> bool:
        return METRICS[self.metric].maximize

    def summary(self) -> dict:
        return {"target": self.target, "task_type": self.task_type, "metric": self.metric,
                "maximize": self.maximize, "id_col": self.id_col, "output_mode": self.output_mode,
                "classes": [str(c) for c in self.classes][:50], "n_features": len(self.feature_cols),
                "positive_class": str(self.classes[1]) if len(self.classes) == 2 else None,
                "categorical": self.cat_cols}


def _find_csv(task_dir: Path, text: str, stem: str) -> Path | None:
    """Ищем файл сначала по путям из task.md, затем рекурсивно рядом с task.md."""
    for match in re.findall(r"[`'\"]?([\w./\\-]*%s[\w-]*\.csv)" % stem, text):
        candidate = (task_dir / match).resolve()
        if candidate.is_file():
            return candidate
    found = sorted(task_dir.rglob(f"{stem}*.csv"), key=lambda p: (len(p.parts), str(p)))
    found = [p for p in found if "agent_runs" not in p.parts]
    return found[0] if found else None


def _metric_from_text(text: str, task_type: str, n_classes: int) -> str:
    lower = text.lower()
    patterns = [
        ("rmsle", r"rmsle|root mean squared log"),
        ("rmse", r"\brmse\b|root mean squared error|корень из средн|среднеквадрат\w*\s+(отклонен|ошибк)|средн\w*\s+квадрат\w*\s+ошибк"),
        ("smape", r"\bsmape\b|symmetric[\s_-]*mean[\s_-]*absolute[\s_-]*percentage"),
        ("wape", r"\bwape\b|weighted[\s_-]*absolute[\s_-]*percentage"),
        ("medae", r"\bmedae\b|median[\s_-]*absolute[\s_-]*error"),
        ("mape", r"\bmape\b|mean[\s_-]*absolute[\s_-]*percentage|средн\w*\s+абсолютн\w*\s+процентн"),
        ("mse", r"\bmse\b|(?<!root )mean[\s_-]*squared[\s_-]*error"),
        ("mae", r"\bmae\b|mean absolute error|средн\w*\s+абсолютн\w*\s+(ошибк|отклонен)"),
        ("r2", r"\br2\b|r²|r\^2|детерминац"),
        ("macro_f1", r"macro[\s_-]*f1|f1[\s_-]*macro|average=[\"']macro|макро[\s_-]*f1|f1[\s_-]*макро"),
        ("weighted_f1", r"weighted[\s_-]*f1|f1[\s_-]*weighted"),
        # До roc_auc: в «Average Precision (PR-AUC)» есть «AUC», и раньше выбиралась ROC-AUC.
        ("average_precision", r"average[\s_-]*precision|pr[\s_-]*auc|precision[\s_-]*recall[\s_-]*auc|\bap\b"),
        ("roc_auc", r"roc[\s_-]*auc|(?<!pr-)(?<!pr_)(?<!pr )(?<!pr)\bauc\b|gini|джини|\broc\b"),
        ("log_loss", r"log[\s_-]*loss|logloss|cross[\s_-]*entropy|логлосс|логарифмическ\w*\s+(функци\w*\s+)?потер|кросс[\s-]*энтроп"),
        ("balanced_accuracy", r"balanced[\s_-]*accuracy|сбалансированн\w*\s+(точност|accuracy)"),
        ("mcc", r"\bmcc\b|matthews"),
        ("qwk", r"quadratic[\s_-]*weighted[\s_-]*kappa|\bqwk\b|weights\s*=\s*[\"']?quadratic|квадратичн\w*\s+(взвешенн\w*\s+)?капп"),
        ("cohen_kappa", r"kappa|каппа"),
        ("recall", r"\brecall\b|полнот"),
        ("precision", r"(?<!average )(?<!average_)\bprecision\b(?![\s_-]*recall)"),
        ("accuracy", r"\baccuracy\b|точност|доля правильн"),
        ("f1", r"\bf1\b|f[\s_-]*мер|f1[\s_-]*score"),
    ]
    # Приоритет — строки про «основную метрику» / «метрику оценки».
    lines = [l for l in lower.splitlines() if "основн" in l or "метрик" in l or "metric" in l]
    for scope in ("\n".join(l for l in lines if "основн" in l), "\n".join(lines), lower):
        hits = []
        for name, pattern in patterns:
            m = re.search(pattern, scope)
            if m:
                hits.append((m.start(), name))
        hits = [(pos, name) for pos, name in hits
                if METRICS[name].task_type == task_type]
        if hits:
            name = min(hits)[1]
            if name == "f1" and (n_classes > 2 or re.search(r"average\s*=\s*[\"']?macro|macro|макро", scope)):
                name = "macro_f1"  # «f1_score(..., average='macro')» — macro даже при двух классах
            return name
    return None  # метрика не названа: выбор по умолчанию — в discover (там видно sample_submission)


def _default_metric(text: str, task_type: str, n_classes: int, sample_proba: bool) -> str:
    """Метрика не названа нигде (нет task.md, только БД). Бинарная задача: вероятность — только если о ней
    сказано или в sample дробные значения; иначе метки. Вероятности при метрике по меткам (accuracy/F1) дают
    ошибку проверки или 0, а метки при ROC-AUC — лишь меньший AUC."""
    if task_type == "regression":
        return "rmse"
    if n_classes > 2:
        return "macro_f1"
    if sample_proba or re.search(r"вероятн|probab", text.lower()):
        return "roc_auc"
    return "macro_f1"


def _positive_class(text: str, classes: list, y: pd.Series):
    """Бинарная задача: какой класс положительный (для F1/precision/recall и колонки вероятности).

    Сортировка строк даёт ['alert', 'normal'] — положительным стал бы 'normal'. Поэтому: явное упоминание
    в task.md, затем 1/True, иначе — редкий класс (F1 обычно считают по редкому событию).
    """
    lower = text.lower()
    marker = r"(positive|положительн\w*|целев\w*\s+класс\w*|pos_label)"
    named = []
    for c in classes:
        name = re.escape(str(c).lower())
        if re.search(marker + r"[^\n]{0,60}?[`'\"«(\s=:]" + name + r"\b", lower) or \
                re.search(r"\b" + name + r"[`'\"»)]?[^\n]{0,30}?" + marker, lower):
            named.append(c)
    if len(named) == 1:
        return named[0]
    as_str = {str(c).lower(): c for c in classes}
    for pos in ("1", "1.0", "true", "yes", "да"):
        if pos in as_str:
            return as_str[pos]
    counts = y.astype(str).value_counts()
    return min(classes, key=lambda c: (counts.get(str(c), 0), str(c)))


def _sample_is_probability(sample_path, target) -> bool:
    if sample_path is None:
        return False
    try:
        values = pd.read_csv(sample_path, usecols=[target], nrows=1000)[target]
    except (ValueError, KeyError):
        return False
    values = pd.to_numeric(values, errors="coerce").dropna()
    return bool(len(values)) and values.between(0, 1).all() and not np.allclose(values, values.round())


def _read_dictionary(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        frame = pd.read_csv(path)
    except Exception:
        return {}
    cols = {c.lower(): c for c in frame.columns}
    name_col = cols.get("feature") or cols.get("column") or frame.columns[0]
    out = {}
    for _, row in frame.iterrows():
        out[str(row[name_col])] = {k: (None if pd.isna(v) else str(v)) for k, v in row.items() if k != name_col}
    return out


_BAD_NAME_CHARS = re.compile(r'[",:\[\]{}]')


def _clean_columns(train: pd.DataFrame, test: pd.DataFrame, skip: set, dictionary: dict) -> dict:
    """Пустые колонки — прочь, имена признаков — без символов, запрещённых LightGBM.

    Kaggle-выгрузки часто содержат служебную пустую колонку вроде `Unnamed: 32`: LightGBM падает
    на двоеточии в имени («special JSON characters»), а пользы от колонки без значений нет.
    id и target не трогаем — их имена нужны в submission. Возвращает {старое имя: новое}.
    """
    # Пустая в test колонка тоже бесполезна и вредна: модель опирается на неё в train, а в test у всех строк
    # пропуск — прогноз уходит в ветку «нет значения», которой на обучении почти не было.
    empty = [c for c in train.columns if c not in skip and c in test.columns and test[c].isna().all()]
    train.drop(columns=empty, inplace=True)
    test.drop(columns=empty, inplace=True)
    renames, used = {}, set(train.columns) | set(test.columns)
    for c in list(train.columns):
        if c in skip or c not in test.columns or not _BAD_NAME_CHARS.search(str(c)):
            continue
        new = _BAD_NAME_CHARS.sub("_", str(c)).strip("_") or "col"
        while new in used:
            new += "_"
        used.add(new)
        renames[c] = new
    if renames:
        train.rename(columns=renames, inplace=True)
        test.rename(columns=renames, inplace=True)
        for old, new in renames.items():
            if old in dictionary:
                dictionary[new] = dictionary.pop(old)
    return {"dropped_empty": empty, "renamed": renames}


def _expand_dates(train: pd.DataFrame, test: pd.DataFrame, skip: set) -> list[str]:
    """Строковые даты -> числовые части. Возвращает имена исходных столбцов-дат."""
    found = []
    for c in train.columns:
        if c in skip or c not in test.columns or train[c].dtype != object:
            continue
        sample = train[c].dropna().astype(str).head(500)
        if sample.empty or not sample.str.contains(r"\d{1,4}[-/.:]\d{1,2}").mean() > 0.9:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() < 0.9:
            continue
        found.append(c)
        for frame in (train, test):
            d = pd.to_datetime(frame[c], errors="coerce", format="mixed")
            frame[f"{c}__ts_days"] = (d - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400
            frame[f"{c}__year"] = d.dt.year
            frame[f"{c}__month"] = d.dt.month
            frame[f"{c}__day"] = d.dt.day
            frame[f"{c}__dow"] = d.dt.dayofweek
            if (d.dt.hour.fillna(0) != 0).any():
                frame[f"{c}__hour"] = d.dt.hour
            frame.drop(columns=[c], inplace=True)
    return found


def _expand_text(train: pd.DataFrame, test: pd.DataFrame, skip: set, top_words: int = 50) -> list[str]:
    """Свободный текст -> длина, число слов и частоты самых частых слов.

    Без этого текст попадает в модель категорией, где почти каждое значение уникально (accuracy ~ монетка).
    Признак текста: строки, в среднем ≥3 слов, и большинство значений уникальны.
    """
    found = []
    for c in list(train.columns):
        if c in skip or c not in test.columns or train[c].dtype != object:
            continue
        sample = train[c].dropna().astype(str).head(2000)
        if sample.empty or sample.str.split().str.len().mean() < 3 or sample.nunique() < 0.5 * len(sample):
            continue
        found.append(c)
        both = pd.concat([train[c], test[c]], ignore_index=True).fillna("").astype(str).str.lower()
        tokens = both.str.findall(r"\w+")
        counts = pd.Series([t for row in tokens for t in set(row)]).value_counts()
        # При равной частоте — по алфавиту: порядок из set зависит от запуска, и CatBoost давал разный скор.
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        # Самые частые слова — обычно служебные (цвета, «для», размеры): 50 самых частых при пороге 0.5% строк
        # отбрасывали слова, которые и различают классы (синтетика «категория товара»: Macro F1 0.504 -> 0.886,
        # TF-IDF + логрегрессия 0.864). Словарь шире на небольших данных, слова почти из всех строк — не признак.
        n_docs = len(both)
        limit = int(np.clip(4e6 / max(n_docs, 1), top_words, 200))
        vocab = [w for w, k in ranked if max(5, 0.001 * n_docs) <= k <= 0.5 * n_docs][:limit]
        feats = {f"{c}__len": both.str.len(), f"{c}__words": tokens.str.len()}
        sets = tokens.apply(set)
        for i, w in enumerate(vocab):
            safe = re.sub(r"\W", "_", w)[:20] or f"t{i}"
            name = f"{c}__w_{safe}"
            while name in feats:
                name += "_"
            feats[name] = (tokens.apply(lambda row, w=w: row.count(w)) if n_docs <= 200_000
                           else sets.apply(lambda row, w=w: int(w in row)))
        # Плотное представление всего словаря (без таргета): TF-IDF -> SVD. Ловит слова за пределами top-N.
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer

            if n_docs <= 2_000_000:
                tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=2, max_features=50000,
                                        sublinear_tf=True, dtype=np.float32).fit_transform(both)
                k = min(16, tfidf.shape[1] - 1)
                if k >= 2:
                    comps = TruncatedSVD(n_components=k, random_state=0).fit_transform(tfidf)
                    for j in range(k):
                        feats[f"{c}__svd{j}"] = comps[:, j]
        except Exception:  # noqa: BLE001 — это добавка, без неё признаки слов всё равно есть
            pass
        block = pd.DataFrame(feats)
        n = len(train)
        for frame, part in ((train, block.iloc[:n]), (test, block.iloc[n:])):
            for name in block.columns:
                frame[name] = part[name].to_numpy()
            frame.drop(columns=[c], inplace=True)
    return found


def discover(task_path: Path) -> tuple[Task, pd.DataFrame, pd.DataFrame]:
    task_path = Path(task_path).resolve()
    task_dir = task_path.parent
    text = task_path.read_text(encoding="utf-8")
    train_path = _find_csv(task_dir, text, "train")
    test_path = _find_csv(task_dir, text, "test")
    if train_path is None or test_path is None:
        raise FileNotFoundError(f"Не найдены train/test CSV рядом с {task_path}")
    sample_path = _find_csv(task_dir, text, "sample_submission")
    dictionary_path = _find_csv(task_dir, text, "data_dictionary")
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    dictionary = _read_dictionary(dictionary_path)

    sample_cols = list(pd.read_csv(sample_path, nrows=5).columns) if sample_path else []
    id_col = None
    in_test = [c for c in sample_cols if c in test.columns]
    if in_test:  # первая колонка sample, которая есть в test: sample бывает [target, id, ...]
        id_col = in_test[0]
    elif "id" in test.columns:
        id_col = "id"
    for name, info in dictionary.items():
        if str(info.get("role", "")).lower() in {"id", "identifier"} and name in test.columns:
            id_col = name
    if id_col:
        # id — строкой, как в sample_submission: read_csv превращает «00042» в 42, и сабмит с такими id не
        # совпадает с ответами (и с ранней заглушкой из БД, где id записан текстом).
        for frame, path in ((train, train_path), (test, test_path)):
            if id_col in frame.columns:
                try:
                    raw = pd.read_csv(path, usecols=[id_col], dtype=str)[id_col]
                    if len(raw) == len(frame):
                        frame[id_col] = raw.to_numpy()
                except Exception:  # noqa: BLE001 — id остаётся как прочитан
                    pass

    candidates = [c for c in train.columns if c not in test.columns and c != id_col]
    target = next((c for c in sample_cols if c in candidates), None)
    if target is None:
        target = next((n for n, i in dictionary.items() if str(i.get("role", "")).lower() == "target" and n in train.columns), None)
    if target is None:
        if len(candidates) != 1:
            raise ValueError(f"Не удалось однозначно определить target: {candidates}")
        target = candidates[0]

    # Очистка значений — до определения типа задачи: таргет мог прийти текстом («$1,234») или с пустыми строками.
    # На копиях: если очистка упадёт на неожиданных данных (на Ames падала), агент работает с сырыми данными.
    try:
        clean_train, clean_test = train.copy(), test.copy()
        values_report = clean_values(clean_train, clean_test, id_col, target)
        train, test = clean_train, clean_test
    except Exception as exc:  # noqa: BLE001 — очистка необязательна, решение важнее
        values_report = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        # Минимум, без которого обучение падает: строки без таргета («Input contains NaN»).
        tv = train[target]
        keep = tv.notna() & ~tv.astype(str).str.strip().str.lower().isin(MISSING_TOKENS | {""})
        train = train[keep].reset_index(drop=True)
    y = train[target]
    lower = text.lower()
    says_cls = bool(re.search(r"классификац|classification|класс[аы]?\b", lower))
    says_reg = bool(re.search(r"регресс|regression", lower))
    if not says_cls and not says_reg:
        # Нет слов «регрессия/классификация» — решает названная метрика: иначе целые минуты с <=30
        # значениями (response_time_minutes) ушли бы в классификацию.
        says_reg = bool(re.search(r"\bmae\b|\brmse\b|\bmse\b|rmsle|\bs?mape\b|\bwape\b|\bmedae\b|mean[\s_]absolute|mean[\s_]squared|median[\s_]absolute|\br2\b", lower))
        says_cls = bool(re.search(r"\bf1\b|accuracy|\bauc\b|log[\s_-]*loss|average[\s_-]*precision|precision|\brecall\b|\bmcc\b|matthews|kappa", lower))
    y_num = pd.to_numeric(y, errors="coerce").dropna() if y.dtype != object else pd.Series(dtype=float)
    # Названная метрика — самый надёжный признак типа задачи: «класс» в описании признака («класс отеля»,
    # «класс энергоэффективности») раньше превращал регрессию по RMSE в классификацию с сотнями классов.
    # Метрика одного типа есть, другого нет — тип задачи по ней; названы обе («точность» + MAE) — как раньше.
    by_metric = {kind for kind in ("regression", "classification") if _metric_from_text(text, kind, 2) is not None}
    if y.dtype == object or y.dtype == bool or str(y.dtype) == "category":
        task_type = "classification"
    elif len(y_num) and not np.allclose(y_num, np.round(y_num)):
        task_type = "regression"  # дробный таргет — не метки классов
    elif len(by_metric) == 1:
        task_type = by_metric.pop()
    elif says_reg and not says_cls:
        task_type = "regression"
    elif says_cls and not says_reg:
        task_type = "classification"
    else:
        is_int = np.allclose(y.dropna(), np.round(y.dropna()))
        task_type = "classification" if is_int and y.nunique() <= 30 else "regression"

    classes = sorted(y.dropna().unique().tolist(), key=str) if task_type == "classification" else []
    if len(classes) == 2:
        positive = _positive_class(text, classes, y)
        classes = [c for c in classes if c != positive] + [positive]  # положительный — classes[1]
    named = _metric_from_text(text, task_type, len(classes))
    metric = normalize_metric(named or _default_metric(text, task_type, len(classes),
                                                       _sample_is_probability(sample_path, target)))

    output_mode = "label"
    if task_type == "classification":
        other = [c for c in sample_cols if c != id_col]
        if len(classes) > 2 and len(other) == len(classes) and {str(c) for c in other} == {str(c) for c in classes}:
            output_mode = "proba_multi"  # по колонке вероятности на каждый класс
        elif len(classes) == 2 and (metric in {"roc_auc", "log_loss", "average_precision"}
                                    or _sample_is_probability(sample_path, target)):
            output_mode = "proba"

    cleaning = _clean_columns(train, test, skip={id_col, target}, dictionary=dictionary)
    _expand_dates(train, test, skip={id_col, target})
    _expand_text(train, test, skip={id_col, target})
    feature_cols = [c for c in test.columns if c != id_col and c in train.columns]
    cat_cols = []
    for c in feature_cols:
        dtype = str(dictionary.get(c, {}).get("dtype", "")).lower()
        if train[c].dtype == object or train[c].dtype == bool or "categ" in dtype or "string" in dtype:
            cat_cols.append(c)

    task = Task(task_dir=task_dir, description=text, train_path=train_path, test_path=test_path,
                sample_path=sample_path, dictionary_path=dictionary_path, id_col=id_col, target=target,
                task_type=task_type, metric=metric, output_mode=output_mode, classes=classes,
                cat_cols=cat_cols, feature_cols=feature_cols, dictionary=dictionary)
    cleaning["values"] = values_report
    task.cleaning = cleaning
    return task, train, test


def profile(task: Task, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Компактный профиль данных для LLM: только факты, без интерпретаций."""
    feats = {}
    for c in task.feature_cols:
        s, t = train[c], test[c]
        info = {"dtype": "category" if c in task.cat_cols else str(s.dtype),
                "missing_train": round(float(s.isna().mean()), 4),
                "missing_test": round(float(t.isna().mean()), 4),
                "nunique": int(s.nunique())}
        if c in task.cat_cols:
            seen = set(s.dropna().astype(str))
            info["unseen_in_test_share"] = round(float((~t.dropna().astype(str).isin(seen)).mean()) if t.notna().any() else 0.0, 4)
            info["top"] = s.astype(str).value_counts().head(5).to_dict()
        else:
            num = pd.to_numeric(s, errors="coerce")
            info.update({"min": float(np.nanmin(num)) if num.notna().any() else None,
                         "max": float(np.nanmax(num)) if num.notna().any() else None,
                         "zeros_share": round(float((num == 0).mean()), 4)})
        desc = task.dictionary.get(c, {}).get("description_ru")
        if desc:
            info["description"] = desc[:120]
        feats[c] = info
    y = train[task.target]
    if task.task_type == "regression":
        target = {"mean": float(y.mean()), "std": float(y.std()), "skew": round(float(y.skew()), 3),
                  "min": float(y.min()), "max": float(y.max()),
                  "quantiles": {str(q): float(y.quantile(q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)}}
    else:
        counts = y.value_counts()
        target = {"class_counts": {str(k): int(v) for k, v in counts.items()},
                  "imbalance_ratio": round(float(counts.max() / max(counts.min(), 1)), 2)}
    dup = train[task.feature_cols].duplicated()
    conflict = 0.0
    if task.task_type == "classification" and dup.any():
        grouped = train.groupby(task.feature_cols, dropna=False)[task.target].nunique()
        conflict = float((grouped > 1).sum() / max(len(grouped), 1))
    out = {"train_rows": len(train), "test_rows": len(test), "n_features": len(task.feature_cols),
            "n_categorical": len(task.cat_cols), "target": target,
            "duplicate_feature_rows_share": round(float(dup.mean()), 4),
            "conflicting_label_groups_share": round(conflict, 4), "features": feats}
    cleaned = getattr(task, "cleaning", {}).get("values")
    if cleaned and not cleaned.get("error"):  # упавшая очистка — данные сырые, раздел «уже очищено» был бы ложью
        out["automatic_cleaning"] = cleaned  # что агент уже исправил сам — LLM не должна предлагать это снова
    return out
