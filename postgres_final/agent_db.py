"""Режим финала: данные в PostgreSQL -> одна широкая таблица -> обычный агент.

Что делает:
1. Находит реквизиты подключения (переменные окружения в любых привычных именах, DSN, .env/json рядом,
   CLI) и базу (если имя не задано — по описанию задачи или единственной базе с таблицами).
2. Исследует схему: таблицы, колонки, типы, комментарии.
3. Определяет роли таблиц: train / test / sample_submission — по именам, а если имена другие — по структуре
   (test = train без одной колонки-таргета, sample = id + таргет).
4. Безопасно присоединяет остальные таблицы:
   - справочник (ключ уникален) — left join; дубли ключей схлопываются, число строк проверяется;
   - временной ряд (ключ сущности + время) — merge_asof строго назад во времени (будущее не видно) +
     скользящие средние и «давность» измерения;
   - многие-к-одному без времени — агрегаты по ключу;
   - цепочки (ads -> campaigns) — повторными проходами.
5. Добавляет признаки истории сущностей без таргета: сколько событий было раньше и сколько часов прошло.
6. Пишет train.csv / test.csv / sample_submission.csv / data_dictionary.csv / task.md — их читает
   неизменённый агент (agent_task.discover).

Таргет в джойнах и истории не участвует; всё, что зависит от таргета, агент считает out-of-fold сам.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

_SYSTEM_SCHEMAS = ("pg_catalog", "information_schema", "pg_toast")
_DATETIME_TYPES = ("timestamp", "date")
_NUMERIC_TYPES = ("smallint", "integer", "bigint", "numeric", "real", "double precision", "decimal", "money")
_TIME_NAME = re.compile(r"(time|date|ts$|^ts|hour|datetime|moment|created|registered|_at$|^dt$|period)", re.I)


_WILDCARDS = {"all", "any", "both", "everyone", "everybody", "*", "все", "любой", "любые", "unisex"}


def _log(message: str, log=None) -> None:
    (log or (lambda m: print(m, flush=True)))(f"[db] {message}")


# ======================================================================================
# Подключение
# ======================================================================================

def _env_files(extra_dirs) -> dict:
    """KEY=VALUE из .env и простых json/yaml-подобных файлов рядом с решением/задачей."""
    found = {}
    names = (".env", "db.env", "database.env", ".pgenv", "db.json", "database.json", "connection.json", "config.json")
    for directory in extra_dirs:
        if not directory:
            continue
        for name in names:
            path = Path(directory) / name
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                if path.suffix == ".json":
                    data = json.loads(text)
                    stack = [data]
                    while stack:  # плоско собираем все строковые/числовые поля, включая вложенные
                        item = stack.pop()
                        if isinstance(item, dict):
                            for k, v in item.items():
                                if isinstance(v, (dict, list)):
                                    stack.append(v)
                                elif v is not None:
                                    found.setdefault(str(k), str(v))
                        elif isinstance(item, list):
                            stack.extend(item)
                else:
                    for line in text.splitlines():
                        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*(.*)\s*$", line)
                        if m and not line.lstrip().startswith("#"):
                            found.setdefault(m.group(1), m.group(2).strip().strip("'\""))
            except Exception:
                continue
    return found


def _pick(sources: dict, kind: str):
    """Ищем значение по типу поля среди переменных с «базовыми» префиксами: PGHOST, POSTGRES_HOST, DB_HOST..."""
    suffixes = {
        "url": ("URL", "DSN", "URI", "DATABASE_URL", "CONNECTION_STRING", "CONN"),
        "host": ("HOST", "HOSTNAME", "SERVER", "ADDR", "ADDRESS"),
        "port": ("PORT",),
        "user": ("USER", "USERNAME", "LOGIN"),
        "password": ("PASSWORD", "PASS", "PWD"),
        "dbname": ("DATABASE", "DB", "DBNAME", "NAME", "DB_NAME", "DATABASE_NAME"),
        "sslmode": ("SSLMODE", "SSL_MODE"),
    }[kind]
    prefixes = ("PG", "POSTGRES", "POSTGRESQL", "PSQL", "DB", "DATABASE", "SQL")
    upper = {str(k).upper(): v for k, v in sources.items() if v not in (None, "")}
    exact = {
        "url": ("DATABASE_URL", "DB_URL", "POSTGRES_URL", "POSTGRES_DSN", "PG_DSN", "PGURL", "DSN", "DB_DSN",
                "SQLALCHEMY_DATABASE_URI", "POSTGRESQL_URL"),
        "host": ("PGHOST", "POSTGRES_HOST", "DB_HOST", "DATABASE_HOST", "HOST"),
        "port": ("PGPORT", "POSTGRES_PORT", "DB_PORT", "DATABASE_PORT", "PORT"),
        "user": ("PGUSER", "POSTGRES_USER", "DB_USER", "DB_USERNAME", "DATABASE_USER", "USER_DB", "USERNAME"),
        "password": ("PGPASSWORD", "POSTGRES_PASSWORD", "DB_PASSWORD", "DB_PASS", "DATABASE_PASSWORD"),
        "dbname": ("PGDATABASE", "POSTGRES_DB", "POSTGRES_DATABASE", "DB_NAME", "DATABASE_NAME", "DBNAME", "DATABASE"),
        "sslmode": ("PGSSLMODE", "SSLMODE"),
    }[kind]
    for key in exact:
        if key in upper and not (kind == "dbname" and "://" in str(upper[key])):
            return upper[key]
    for key, value in upper.items():
        if any(key.startswith(p) for p in prefixes) and any(key.endswith(s) for s in suffixes):
            if kind == "user" and key.endswith(("PASSWORD", "PASS")):
                continue
            return value
    return None


def resolve_connection(cli: dict | None = None, description: str = "", search_dirs=()) -> dict:
    """Реквизиты: CLI > переменные окружения > файлы рядом. Пустые поля — стандартные значения libpq."""
    from urllib.parse import parse_qs, unquote, urlparse

    cli = {k: v for k, v in (cli or {}).items() if v not in (None, "")}
    sources = {**_env_files(search_dirs), **os.environ}
    cfg = {"host": None, "port": None, "user": None, "password": None, "dbname": None, "sslmode": None}
    url = cli.get("url") or _pick(sources, "url")
    if url and "://" in str(url):
        parsed = urlparse(str(url).replace("postgresql+psycopg2://", "postgresql://").replace("postgresql+psycopg://", "postgresql://"))
        cfg.update(host=parsed.hostname, port=parsed.port, user=unquote(parsed.username or "") or None,
                   password=unquote(parsed.password or "") or None, dbname=(parsed.path or "/")[1:] or None)
        query = parse_qs(parsed.query)
        if "sslmode" in query:
            cfg["sslmode"] = query["sslmode"][0]
    for kind in ("host", "port", "user", "password", "dbname", "sslmode"):
        value = cli.get(kind) or cfg.get(kind) or _pick(sources, kind)
        cfg[kind] = value
    if not cfg["dbname"] and description:  # «База данных: hack_final_task1»
        m = re.search(r"(?:база данных|database|БД)\s*[:\-—]?\s*[`'\"«]?([A-Za-z_][A-Za-z0-9_]*)", description, re.I)
        if m:
            cfg["dbname"] = m.group(1)
    cfg["host"] = cfg["host"] or "localhost"
    cfg["port"] = int(cfg["port"] or 5432)
    cfg["user"] = cfg["user"] or os.getenv("USER") or "postgres"
    cfg["password"] = cfg["password"] or ""
    cfg["sslmode"] = cfg["sslmode"] or "prefer"
    return cfg


class _Conn:
    """Единый интерфейс поверх установленного драйвера или встроенного клиента agent_pg."""

    def __init__(self, cfg: dict, dbname: str | None):
        self.cfg = dict(cfg, dbname=dbname)
        self.kind = None
        self.raw = None
        errors = []
        try:
            import psycopg  # type: ignore

            self.raw = psycopg.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"],
                                       password=cfg["password"], dbname=dbname or cfg["user"],
                                       sslmode=cfg["sslmode"], connect_timeout=30, autocommit=True)
            self.kind = "psycopg"
        except ImportError:
            pass
        except Exception as exc:
            errors.append(f"psycopg: {exc}")
        if self.raw is None:
            try:
                import psycopg2  # type: ignore

                self.raw = psycopg2.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"],
                                            password=cfg["password"], dbname=dbname or cfg["user"],
                                            sslmode=cfg["sslmode"], connect_timeout=30)
                self.raw.autocommit = True
                self.kind = "psycopg2"
            except ImportError:
                pass
            except Exception as exc:
                errors.append(f"psycopg2: {exc}")
        if self.raw is None:
            from agent_pg import PGConnection

            try:
                self.raw = PGConnection(cfg["host"], cfg["port"], cfg["user"], cfg["password"], dbname,
                                        sslmode=cfg["sslmode"], timeout=120)
                self.kind = "stdlib"
            except Exception as exc:
                errors.append(f"stdlib: {exc}")
                raise ConnectionError("; ".join(errors)) from exc

    def query(self, sql: str) -> list[tuple]:
        if self.kind == "stdlib":
            return self.raw.query(sql)[1]
        with self.raw.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall() if cur.description else []
        return [tuple(None if v is None else str(v) for v in row) for row in rows]

    def copy_csv(self, sql: str, path: str) -> None:
        copy_sql = f"COPY ({sql}) TO STDOUT WITH (FORMAT csv, HEADER true)"
        if self.kind == "stdlib":
            self.raw.copy_to_file(copy_sql, path)
        elif self.kind == "psycopg":
            with self.raw.cursor() as cur, open(path, "wb") as out:
                with cur.copy(copy_sql) as copy:
                    for chunk in copy:
                        out.write(bytes(chunk))
        else:
            with self.raw.cursor() as cur, open(path, "w", encoding="utf-8") as out:
                cur.copy_expert(copy_sql, out)

    def close(self):
        try:
            self.raw.close()
        except Exception:
            pass


def _quote(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _lit(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


# ======================================================================================
# Схема и загрузка
# ======================================================================================

@dataclass(eq=False)  # хэшируется по объекту: таблицы — ключи словарей
class Table:
    schema: str
    name: str
    columns: list = field(default_factory=list)  # [(name, data_type)]
    comment: str | None = None
    rows_estimate: float | None = None

    @property
    def qualified(self) -> str:
        return f"{_quote(self.schema)}.{_quote(self.name)}"

    @property
    def types(self) -> dict:
        return dict(self.columns)


def list_tables(conn: _Conn) -> list[Table]:
    excluded = ", ".join(_lit(s) for s in _SYSTEM_SCHEMAS)
    rows = conn.query(
        "SELECT table_schema, table_name, column_name, data_type FROM information_schema.columns "
        f"WHERE table_schema NOT IN ({excluded}) AND table_schema NOT LIKE 'pg_temp%' "
        "ORDER BY table_schema, table_name, ordinal_position")
    tables: dict[tuple, Table] = {}
    for schema, name, column, dtype in rows:
        tables.setdefault((schema, name), Table(schema, name)).columns.append((column, (dtype or "").lower()))
    try:
        for schema, name, comment, reltuples in conn.query(
                "SELECT n.nspname, c.relname, obj_description(c.oid, 'pg_class'), c.reltuples::text FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relkind IN ('r','v','m','p','f')"):
            if (schema, name) in tables:
                tables[(schema, name)].comment = comment
                try:
                    tables[(schema, name)].rows_estimate = float(reltuples)
                except (TypeError, ValueError):
                    pass
    except Exception:
        pass
    return list(tables.values())


def foreign_keys(conn: _Conn) -> list[tuple[str, str, str, str]]:
    """Объявленные внешние ключи: (таблица, колонка) -> (таблица, колонка), по одной паре колонок.

    Схема прямо говорит, как связаны таблицы, даже если колонки названы по-разному (client_ref ->
    clients.client_no). По совпадению имён такую связь не найти — справочник терялся целиком."""
    rows = conn.query(
        "SELECT src.relname, a.attname, dst.relname, b.attname FROM pg_catalog.pg_constraint c "
        "JOIN pg_catalog.pg_class src ON src.oid = c.conrelid JOIN pg_catalog.pg_class dst ON dst.oid = c.confrelid "
        "CROSS JOIN LATERAL unnest(c.conkey, c.confkey) AS k(s, d) "
        "JOIN pg_catalog.pg_attribute a ON a.attrelid = src.oid AND a.attnum = k.s "
        "JOIN pg_catalog.pg_attribute b ON b.attrelid = dst.oid AND b.attnum = k.d WHERE c.contype = 'f'")
    return [tuple(str(v) for v in r) for r in rows]


def column_comments(conn: _Conn) -> dict:
    try:
        rows = conn.query(
            "SELECT c.relname, a.attname, col_description(c.oid, a.attnum) FROM pg_class c "
            "JOIN pg_attribute a ON a.attrelid = c.oid WHERE a.attnum > 0 AND NOT a.attisdropped "
            "AND col_description(c.oid, a.attnum) IS NOT NULL")
        return {(t, c): d for t, c, d in rows}
    except Exception:
        return {}


def _convert(frame: pd.DataFrame, types: dict) -> pd.DataFrame:
    for col in frame.columns:
        dtype = types.get(col, "")
        s = frame[col]
        if dtype.startswith(_DATETIME_TYPES):
            if "with time zone" in dtype:
                # Время «как на часах» в зоне сессии: смещение отбрасываем, а не переводим в UTC —
                # иначе timestamptz-таблица (погода) сдвинется на часы относительно обычных timestamp событий.
                wall = s.str.replace(r"\s*[+-]\d{2}(?::?\d{2}){0,2}$", "", regex=True)
                frame[col] = pd.to_datetime(wall, errors="coerce", format="mixed")
            else:
                frame[col] = pd.to_datetime(s, errors="coerce", format="mixed")
        elif dtype == "boolean":
            frame[col] = s.map({"t": 1.0, "f": 0.0, "true": 1.0, "false": 0.0})
        elif dtype.startswith(_NUMERIC_TYPES):
            frame[col] = pd.to_numeric(s, errors="coerce")
    return frame


def _coerce_text_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Время, сохранённое текстом (колонка с «временным» именем), тоже превращаем в datetime."""
    for col in frame.columns:
        s = frame[col]
        if s.dtype != object or not _TIME_NAME.search(str(col)):
            continue
        probe = s.dropna().astype(str).head(2000)
        if probe.empty or not probe.str.contains(r"\d{2,4}[-/.]\d{1,2}").mean() > 0.9:
            continue
        parsed = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
        if parsed.notna().sum() >= 0.95 * s.notna().sum():
            frame[col] = parsed.dt.tz_localize(None)
    return frame


def load_table(conn: _Conn, table: Table, workdir: Path) -> pd.DataFrame:
    path = workdir / f"raw__{re.sub(r'[^A-Za-z0-9_]+', '_', table.schema)}__{re.sub(r'[^A-Za-z0-9_]+', '_', table.name)}.csv"
    conn.copy_csv(f"SELECT * FROM {table.qualified}", str(path))
    # Всё читаем строками: ведущие нули в ID не теряются, типы восстанавливаем по схеме БД.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""], low_memory=False)
    try:
        path.unlink()
    except OSError:
        pass
    return _coerce_text_dates(_convert(frame, table.types))


# ======================================================================================
# Роли таблиц
# ======================================================================================

def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def identify_roles(tables: list[Table]) -> dict:
    """Возвращает {'train': Table, 'test': Table, 'sample': Table|None, 'target': str|None}."""
    by = {t: [c for c, _ in t.columns] for t in tables}

    def named(pred):
        return [t for t in tables if pred(_norm_name(t.name))]

    sample = named(lambda n: "sample" in n or "submission" in n)
    train = named(lambda n: "train" in n and "sample" not in n)
    test = named(lambda n: "test" in n and "train" not in n and "sample" not in n and "submission" not in n)
    hint = re.compile(r"label|target|answer|truth", re.I)  # train_labels — таблица ответов, а не признаков
    pick = lambda items, exact: (sorted(items, key=lambda t: (_norm_name(t.name) != exact, bool(hint.search(t.name)),  # noqa: E731
                                                              len(t.name))) or [None])[0]
    train_t, test_t, sample_t = pick(train, "train"), pick(test, "test"), pick(sample, "samplesubmission")

    def compatible(a, b):
        """test = train без таргета; в test может быть лишь своя колонка-ID (id есть только в test)."""
        if a is None or b is None:
            return False
        only_test = set(by[b]) - set(by[a])
        return (bool(set(by[a]) - set(by[b])) and len(set(by[a]) & set(by[b])) >= 1 and len(only_test) <= 1
                and all(_looks_like_key(c) for c in only_test))

    labels_t = None
    if train_t is not None and test_t is not None and set(by[train_t]) == set(by[test_t]):
        # Таргет отдельной таблицей: train(id, признаки) + train_labels(id, target) + test(id, признаки).
        # Раньше это падало («не нашёл пару») — и ответа не было вовсе.
        found = []
        for t in tables:
            if t in (train_t, test_t, sample_t):
                continue
            shared, own = set(by[t]) & set(by[train_t]), set(by[t]) - set(by[train_t])
            if shared and len(own) == 1 and len(by[t]) <= 4:
                hinted = re.search(r"label|target|answer|truth|train|метк|таргет|ответ", t.name, re.I) is not None
                found.append((not hinted, len(by[t]), t))
        if found:
            labels_t = sorted(found, key=lambda f: f[:2])[0][2]
    if labels_t is None and not compatible(train_t, test_t):
        # Имена не помогли — ищем по структуре: test = train без одной-двух колонок.
        best = None
        for a in tables:
            for b in tables:
                if a is b or len(by[b]) < 2:
                    continue
                extra = set(by[a]) - set(by[b])
                if compatible(a, b) and 1 <= len(extra) <= 2 and len(set(by[a]) & set(by[b])) >= 2:
                    key = (len(extra), -len(by[b]))
                    if best is None or key < best[0]:
                        best = (key, a, b)
        if best is None:
            raise ValueError("не нашёл пару таблиц train/test (test = train без таргета)")
        train_t, test_t = best[1], best[2]
    if labels_t is not None:
        by[train_t] = by[train_t] + [c for c in by[labels_t] if c not in by[train_t]]
    extra = [c for c in by[train_t] if c not in by[test_t]]
    # Несколько частей train (train_2024 + train_2025) / test с теми же колонками: раньше бралась одна часть,
    # а остальные шли «справочником» (или вторая часть train становилась sample — ответ по чужим id).
    same = lambda t, ref: set(c for c, _ in t.columns) == set(c for c, _ in ref.columns)  # noqa: E731
    base = {train_t, test_t, labels_t}
    train_parts = [t for t in tables if t not in base and "train" in _norm_name(t.name) and same(t, train_t)]
    test_parts = [t for t in tables if t not in base and t not in train_parts and "test" in _norm_name(t.name)
                  and same(t, test_t)]
    if sample_t is None or not (set(by[sample_t]) & set(by[test_t])):
        sample_t = None
        for t in tables:
            if t in base or t in train_parts or t in test_parts:
                continue
            cols = set(by[t])
            shared, own = cols & set(by[test_t]), cols - set(by[test_t])
            if len(cols) >= 2 and shared and own and own <= set(extra):
                sample_t = t
                break
    target = None
    if sample_t is not None:
        in_sample = [c for c in by[sample_t] if c in extra]
        if len(in_sample) == 1:
            target = in_sample[0]
    if target is None and len(extra) == 1:
        target = extra[0]
    train_parts = [t for t in train_parts if t is not sample_t]
    test_parts = [t for t in test_parts if t is not sample_t]
    return {"train": train_t, "test": test_t, "sample": sample_t, "target": target, "labels": labels_t,
            "train_parts": train_parts, "test_parts": test_parts}


# ======================================================================================
# Признаки из связанных таблиц
# ======================================================================================

def _is_dt(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def _norm_key(s: pd.Series) -> pd.Series:
    """Единый строковый вид ключа: 7, 7.0 и '7' совпадают; пропуск остаётся пропуском."""
    if _is_dt(s):
        return s.dt.strftime("%Y-%m-%d %H:%M:%S").where(s.notna(), None)
    if pd.api.types.is_numeric_dtype(s):
        v = pd.to_numeric(s, errors="coerce")
        finite = v.dropna()
        if len(finite) and np.allclose(finite, np.round(finite)):
            out = v.round().astype("Int64").astype(str)
        else:
            out = v.astype(str)
        return out.where(v.notna(), None)
    out = s.astype(str).str.strip()
    return out.where(s.notna(), None)


def _looks_like_key(name: str) -> bool:
    n = name.lower()
    return n == "id" or n.endswith(("_id", "id", "_key", "_code", "_uid", "_no", "_num")) or n.startswith("id_")


def _singular(name: str) -> str:
    n = name.lower()
    for suffix, repl in (("ies", "y"), ("ses", "s"), ("s", "")):
        if n.endswith(suffix) and len(n) > len(suffix) + 1:
            return n[: -len(suffix)] + repl
    return n


def _measurement_time(frame: pd.DataFrame) -> str | None:
    cols = [c for c in frame.columns if _is_dt(frame[c])]
    if not cols:
        return None
    named = [c for c in cols if re.search(r"(timestamp|^ts$|datetime|time|hour)", c, re.I)]
    pool = named or cols
    return max(pool, key=lambda c: frame[c].nunique())


def _event_time(full: pd.DataFrame, exclude: set) -> str | None:
    cols = [c for c in full.columns if c not in exclude and _is_dt(full[c]) and full[c].notna().mean() > 0.5]
    if not cols:
        return None
    named = [c for c in cols if _TIME_NAME.search(c)]
    pool = named or cols
    return max(pool, key=lambda c: (full[c].notna().mean(), full[c].nunique()))


def _safe_name(existing: set, table: str, col: str) -> str:
    name = col if col not in existing else f"{table}__{col}"
    while name in existing:
        name += "_"
    return name


def _numeric_cols(frame: pd.DataFrame, exclude) -> list[str]:
    return [c for c in frame.columns if c not in exclude and pd.api.types.is_numeric_dtype(frame[c])
            and frame[c].notna().any() and frame[c].nunique(dropna=True) > 1]


def _cat_cols(frame: pd.DataFrame, exclude, max_unique: int = 200) -> list[str]:
    return [c for c in frame.columns if c not in exclude and not _is_dt(frame[c])
            and not pd.api.types.is_numeric_dtype(frame[c]) and 1 < frame[c].nunique(dropna=True) <= max_unique]


class FeatureBuilder:
    def __init__(self, full: pd.DataFrame, protected: set, log=None, max_ts_features: int = 60,
                 declared: dict | None = None):
        self.full = full
        # {таблица-справочник: [(колонка событий, колонка справочника)]} из объявленных внешних ключей
        self.declared = declared or {}
        self.protected = protected  # id, служебные колонки — не трогаем и не используем как ключи
        self.log = log
        self.max_ts_features = max_ts_features
        self.report: list[dict] = []
        self.descriptions: dict[str, str] = {}
        self.event_time = _event_time(full, protected)
        self.source = {c: "__base__" for c in full.columns}  # колонка -> таблица, из которой она пришла

    # --- выбор ключей ---
    def _candidates(self, dim: pd.DataFrame, dim_name: str, d_time: str | None):
        cands = []
        alias = {}
        if "id" in dim.columns and "id" not in self.full.columns:
            for guess in (f"{_singular(dim_name)}_id", f"{dim_name.lower()}_id"):
                if guess in self.full.columns:
                    alias["id"] = guess
                    break
        for col in dim.columns:
            base_col = alias.get(col, col)
            if col == d_time or base_col not in self.full.columns:
                continue
            if _is_dt(dim[col]) or _is_dt(self.full[base_col]):
                continue
            left = _norm_key(self.full[base_col]).dropna()
            if left.empty:
                continue
            right = set(_norm_key(dim[col]).dropna().unique())
            overlap = float(left.isin(right).mean())
            # Вещественная колонка (grid_capacity_mwh) — значение, а не ключ, даже если значения совпадают.
            s_dim = pd.to_numeric(dim[col], errors="coerce") if pd.api.types.is_numeric_dtype(dim[col]) else None
            is_float = s_dim is not None and s_dim.notna().any() and not np.allclose(s_dim.dropna(), np.round(s_dim.dropna()))
            if is_float and not _looks_like_key(base_col):
                continue
            if overlap >= 0.3 and (_looks_like_key(base_col) or dim[col].is_unique or overlap >= 0.9):
                cands.append({"dim_col": col, "base_col": base_col, "overlap": round(overlap, 3)})
        # Внешние ключи из схемы: связь объявлена, даже если имена колонок разные — берём первыми.
        for base_col, dim_col in self.declared.get(dim_name, []):
            if base_col not in self.full.columns or dim_col not in dim.columns:
                continue
            if any(c["dim_col"] == dim_col and c["base_col"] == base_col for c in cands):
                for c in cands:
                    if c["dim_col"] == dim_col and c["base_col"] == base_col:
                        c["declared"] = True
                continue
            left = _norm_key(self.full[base_col]).dropna()
            overlap = float(left.isin(set(_norm_key(dim[dim_col]).dropna())).mean()) if len(left) else 0.0
            if overlap >= 0.05:
                cands.append({"dim_col": dim_col, "base_col": base_col, "overlap": round(overlap, 3), "declared": True})
        return sorted(cands, key=lambda d: (not d.get("declared"), -d["overlap"])), alias

    # --- один справочник ---
    def try_join(self, name: str, dim: pd.DataFrame) -> bool:
        dim = dim.drop_duplicates().reset_index(drop=True)
        d_time = _measurement_time(dim)
        cands, alias = self._candidates(dim, name, d_time)
        keys_dim = [c["dim_col"] for c in cands]
        # 1) справочник: один ключ уникален
        for c in cands:
            k = _norm_key(dim[c["dim_col"]])
            if k.notna().all() and k.is_unique:
                return self._static(name, dim, [c], mode="lookup")
        # 1b) справочник с редкими дублями ключа (ловушка из условия): <5% ключей повторяются —
        # это грязь, а не временной ряд; оставляем последнюю запись ключа, число строк событий не меняется.
        for c in cands:
            k = _norm_key(dim[c["dim_col"]]).dropna()
            if len(k) and k.nunique() >= 0.95 * len(k):
                _log(f"{name}: ключ {c['dim_col']} не уникален ({len(k) - k.nunique()} дублей) — "
                     f"схлопываю, оставляю последнюю запись", self.log)
                return self._static(name, dim.dropna(subset=[c["dim_col"]]), [c], mode="lookup_dedup")
        # 2) составной ключ без времени уникален
        if len(cands) > 1:
            k = pd.Series(list(zip(*[_norm_key(dim[c]) for c in keys_dim])))
            if k.is_unique:
                return self._static(name, dim, cands, mode="lookup_composite")
        # 3) временной ряд: ключи сущности + время измерения
        if d_time is not None and self.event_time is not None:
            if cands:
                done = self._asof(name, dim, cands, d_time)
                hit = self.report[-1].get("matched_rows", 1.0) if done and self.report else 1.0
                if done and hit >= 0.2:
                    try:
                        self._pit_aggregate(name, dim, cands[0], d_time)
                    except Exception as exc:  # агрегаты — дополнение; без них остаётся asof
                        _log(f"{name}: агрегаты до момента события не построены ({type(exc).__name__}: {exc})", self.log)
                if hit < 0.2:
                    # Время строки train/test — не момент прогноза относительно этой таблицы (дата регистрации
                    # клиента раньше всех его операций): «последняя запись до события» почти всегда пуста.
                    # Добавляем агрегаты по всей истории ключа, иначе сигнал таблицы теряется целиком.
                    _log(f"{name}: asof совпал лишь для {hit:.0%} строк — добавляю агрегаты по всей истории ключа",
                         self.log)
                    self._static(name, dim, [cands[0]], mode="aggregate")
                return done
            # Без общего ключа присоединяем только «чистый» ряд по времени. Если у таблицы есть свой ключ
            # (campaign_id), ждём следующего прохода — он может появиться после другого джойна (ads -> campaigns).
            own_keys = [c for c in dim.columns if c != d_time and _looks_like_key(c)]
            if not own_keys:
                return self._asof(name, dim, [], d_time)
            return False
        # 4) много строк на ключ без времени — агрегаты
        if cands:
            return self._static(name, dim, [cands[0]], mode="aggregate")
        return False

    @staticmethod
    def _aggregate(name: str, work: pd.DataFrame, keys: list[str], tmp: list[str]) -> tuple[pd.DataFrame, list[str]]:
        """Один-ко-многим (транзакции клиента, визиты, позиции заказа) -> одна строка на ключ.

        Раньше — только число строк и mean/max числовых: доля трат по категории, давность последней операции,
        разброс сумм и число разных значений терялись (синтетика «клиент + транзакции»: ROC-AUC 0.821 -> 0.876,
        ручные агрегаты + LightGBM 0.866). Теперь: sum/std/min, счётчики и доли значений категорий, число разных
        значений, давность/длительность истории по времени таблицы. Таргет не участвует."""
        skip = set(keys) | set(tmp)
        agg = work.groupby(tmp, dropna=True)
        rows = agg.size().rename(f"{name}__rows")
        parts, counts_cols = [rows], [rows.name]
        # ID-подобные целые (txn_id, merchant_id) — не величина: их среднее бессмысленно, полезно число разных
        idlike = [c for c in work.columns if c not in skip and _looks_like_key(c) and not _is_dt(work[c])]
        num = [c for c in _numeric_cols(work, skip) if c not in idlike][:30]
        if num:
            parts.append(agg[num].mean().add_prefix(f"{name}__mean_"))
            parts.append(agg[num].max().add_prefix(f"{name}__max_"))
            top = num[:10]
            parts.append(agg[top].sum().add_prefix(f"{name}__sum_"))
            parts.append(agg[top].std().add_prefix(f"{name}__std_"))
            parts.append(agg[top].min().add_prefix(f"{name}__min_"))
        cats = [c for c in work.columns if c not in skip and not _is_dt(work[c]) and c not in num
                and not pd.api.types.is_numeric_dtype(work[c]) and work[c].nunique(dropna=True) > 1]
        for c in (cats + [c for c in idlike if c not in cats])[:6]:
            nunique = agg[c].nunique().rename(f"{name}__{c}__nunique")  # имя не на «_id»: иначе это «ключ» для истории
            parts.append(nunique)
        made = 0
        for c in cats[:4]:
            values = work[c].astype(str).where(work[c].notna(), None)
            vc = values.value_counts()
            if not 2 <= len(vc) <= 50:
                continue
            for v in vc.index[:12]:  # счётчик и доля строк с этим значением (доля трат «travel» и т. п.)
                if made >= 48:
                    break
                safe = re.sub(r"\W+", "_", str(v))[:24] or "v"
                flag = (values == v).astype(float)
                cnt = flag.groupby([work[t] for t in tmp]).sum()
                cnt.index.names = tmp
                share = (cnt / rows).rename(f"{name}__share_{c}_{safe}")
                parts += [cnt.rename(f"{name}__cnt_{c}_{safe}"), share]
                counts_cols.append(f"{name}__cnt_{c}_{safe}")
                made += 1
                if num:  # сумма главной величины по значению категории (траты по категории)
                    s = work[num[0]].where(values == v, 0.0).groupby([work[t] for t in tmp]).sum()
                    s.index.names = tmp
                    parts.append(s.rename(f"{name}__sum_{num[0]}_{c}_{safe}"))
                    counts_cols.append(f"{name}__sum_{num[0]}_{c}_{safe}")
        dts = [c for c in work.columns if c not in skip and _is_dt(work[c]) and work[c].notna().any()]
        if dts:
            d = max(dts, key=lambda c: work[c].nunique())
            ref = work[d].max()  # «сейчас» — конец данных таблицы; одинаково для train и test
            last, first = agg[d].max(), agg[d].min()
            parts.append(((ref - last).dt.total_seconds() / 86400).rename(f"{name}__days_since_last_{d}"))
            parts.append(((last - first).dt.total_seconds() / 86400).rename(f"{name}__span_days_{d}"))
            parts.append(((ref - first).dt.total_seconds() / 86400).rename(f"{name}__days_since_first_{d}"))
            days = work[d].dt.normalize().groupby([work[t] for t in tmp]).nunique()
            days.index.names = tmp
            parts.append(days.rename(f"{name}__active_days_{d}"))
        out = pd.concat(parts, axis=1).reset_index()
        if dts:
            span = out[f"{name}__span_days_{d}"].clip(lower=1.0)
            out[f"{name}__rows_per_day"] = out[f"{name}__rows"] / span
        return out, counts_cols

    def _static(self, name, dim, cands, mode) -> bool:
        keys = [c["dim_col"] for c in cands]
        base_keys = [c["base_col"] for c in cands]
        work = dim.copy()
        tmp = [f"__k{i}" for i in range(len(keys))]
        for t, k in zip(tmp, keys):
            work[t] = _norm_key(work[k])
        value_cols = [c for c in work.columns if c not in keys and c not in tmp]
        counts_cols: list[str] = []
        if mode == "aggregate":
            work, counts_cols = self._aggregate(name, work, keys, tmp)
            value_cols = [c for c in work.columns if c not in tmp]
        else:
            work = work.drop_duplicates(subset=tmp, keep="last")
        before = len(self.full)
        left = pd.DataFrame({t: _norm_key(self.full[b]) for t, b in zip(tmp, base_keys)})
        merged = left.merge(work[tmp + value_cols], on=tmp, how="left", validate="many_to_one")
        if len(merged) != before:
            _log(f"{name}: джойн изменил число строк ({before} -> {len(merged)}), пропущен", self.log)
            return False
        added = []
        existing = set(self.full.columns)
        for col in value_cols:
            new = col if mode == "aggregate" else _safe_name(existing, name, col)
            if new in existing:
                new = _safe_name(existing, name, new)
            # у сущности без записей в таблице счётчик — 0, а не пропуск
            self.full[new] = merged[col].fillna(0).to_numpy() if col in counts_cols else merged[col].to_numpy()
            existing.add(new)
            added.append(new)
            self.source[new] = name
            self.descriptions[new] = f"из таблицы {name} по ключу {base_keys}" + (" (агрегат)" if mode == "aggregate" else "")
            if self.event_time and _is_dt(self.full[new]):  # дата из справочника -> сколько дней до события
                delta = f"{new}__days_to_event"
                self.full[delta] = (self.full[self.event_time] - self.full[new]).dt.total_seconds() / 86400
                added.append(delta)
                self.descriptions[delta] = f"дней от {new} до события"
        self.full = self.full.copy()  # без фрагментации: сотни вставок колонок иначе тормозят pandas
        hit = float(merged[value_cols[0]].notna().mean()) if value_cols else 0.0
        self.report.append({"table": name, "mode": mode, "keys": base_keys, "added": len(added),
                            "matched_rows": round(hit, 3)})
        _log(f"{name}: {mode} по {base_keys}, +{len(added)} признаков, совпало {hit:.0%} строк", self.log)
        return True

    def _asof(self, name, dim, cands, d_time) -> bool:
        keys = [c["dim_col"] for c in cands]
        base_keys = [c["base_col"] for c in cands]
        work = dim.dropna(subset=[d_time]).copy()
        tmp = [f"__k{i}" for i in range(len(keys))]
        for t, k in zip(tmp, keys):
            work[t] = _norm_key(work[k])
        work = work.dropna(subset=tmp)
        num = _numeric_cols(work, set(keys) | set(tmp) | {d_time})
        cat = _cat_cols(work, set(keys) | set(tmp) | {d_time}, max_unique=50)
        if not num and not cat:
            return False
        budget = max(5, self.max_ts_features)
        num = num[: max(1, budget // 3)]
        agg = {c: "mean" for c in num}
        agg.update({c: "last" for c in cat[:5]})
        # Вторая дата в строке ряда (end_timestamp у события): «идёт ли событие сейчас» = часы до конца > 0
        other_dt = [c for c in work.columns if c != d_time and _is_dt(work[c])
                    and (work[c] >= work[d_time]).mean() >= 0.95][:1]  # дата окончания интервала, а не created_at
        agg.update({c: "last" for c in other_dt})
        work = work.groupby(tmp + [d_time], dropna=False).agg(agg).reset_index().sort_values(tmp + [d_time])
        # Датчик молчал (Communication-Loss) — протягиваем последнее известное значение не дальше 24 шагов:
        # только прошлое, будущее не используется (по ревью: −1.9% MAE в задаче 2)
        fc = num + cat[:5]
        work[fc] = work.groupby(tmp, sort=False)[fc].ffill(limit=24) if tmp else work[fc].ffill(limit=24)
        interval = bool(other_dt)  # у строки есть дата окончания (городское событие): это интервал, а не ряд
        # Шаг ряда: медиана разностей времени внутри сущности (обычно час). Окна — 3 и 24 шага.
        step = work.groupby(tmp)[d_time].diff().dropna() if tmp else work[d_time].diff().dropna()
        step = step.median() if len(step) else pd.Timedelta(hours=1)
        if pd.isna(step) or step <= pd.Timedelta(0):
            step = pd.Timedelta(hours=1)
        roll_cols = []
        for mult in (() if interval else (3, 24)):
            window = step * mult
            if tmp:
                rolled = (work.set_index(d_time).groupby(tmp, sort=False)[num]
                          .rolling(window, min_periods=1).mean().reset_index(level=tmp, drop=True))
                rolled = rolled.reset_index(drop=True)
                # порядок строк сохранён: work отсортирован по ключам и времени, groupby(sort=False) идёт так же
            else:
                rolled = work.set_index(d_time)[num].rolling(window, min_periods=1).mean().reset_index(drop=True)
            for c in num:
                name_r = f"__roll{mult}_{c}"
                work[name_r] = rolled[c].to_numpy()
                roll_cols.append((name_r, f"{c}__mean{mult}"))
        # Лаги на 1 и 3 шага (час назад, три часа назад) для главных показателей ряда
        lag_src = [] if interval else num[:8]
        if lag_src:
            grouped = work.groupby(tmp, sort=False)[lag_src] if tmp else work[lag_src]
            for k in (1, 3):
                shifted = grouped.shift(k)
                for c in lag_src:
                    work[f"__lag{k}_{c}"] = shifted[c].to_numpy()
                    roll_cols.append((f"__lag{k}_{c}", f"{c}__lag{k}"))
        gaps = work.groupby(tmp, sort=False)[d_time].diff().dropna() if tmp else work[d_time].diff().dropna()
        regular = bool(len(gaps)) and float((gaps == step).mean()) > 0.5  # почасовой ряд: счётчик = прокси времени
        if tmp and not interval and not regular:  # сколько записей сущности было к моменту события (тикеты, визиты)
            work["__count_to_date"] = work.groupby(tmp, sort=False).cumcount().astype(float) + 1
            roll_cols.append(("__count_to_date", "count_to_date"))
        work["__meas_time"] = work[d_time]
        left = pd.DataFrame({"__row": np.arange(len(self.full)), "__t": self.full[self.event_time]})
        for t, b in zip(tmp, base_keys):
            left[t] = _norm_key(self.full[b])
        left = left.dropna(subset=["__t"] + tmp).sort_values("__t")
        right = work.sort_values(d_time)
        merged = pd.merge_asof(left, right.drop(columns=[d_time]).assign(__t=right[d_time]).sort_values("__t"),
                               on="__t", by=tmp or None, direction="backward", allow_exact_matches=True)
        merged = merged.sort_values("__row")
        rows = merged["__row"].to_numpy()
        existing = set(self.full.columns)
        added = []

        # Интервал закончился до события — его признаки не относятся к событию (иначе «последнее начавшееся
        # событие» работает как метка периода; по ревью: реально идущих событий 61 из 12.9 тыс. строк)
        ended = (merged[other_dt[0]] < merged["__t"]).to_numpy() if interval else np.zeros(len(merged), bool)

        def put(src, label, desc):
            new = _safe_name(existing, name, label)
            values = np.full(len(self.full), np.nan, dtype=object if src in cat else float)
            src_values = merged[src].to_numpy().copy()
            if interval:
                src_values = np.where(ended, None if src in cat else np.nan, src_values)
            values[rows] = src_values
            self.full[new] = values if src in cat else values.astype(float)
            existing.add(new)
            added.append(new)
            self.source[new] = name
            self.descriptions[new] = desc

        for c in num + cat[:5]:
            put(c, f"{name}__{c}", f"{name}.{c}: последнее измерение не позже события (ключ {base_keys or 'время'})")
        for src, label in roll_cols:
            put(src, f"{name}__{label}", f"{name}: {'значение k шагов назад' if '__lag' in label else 'скользящее среднее'} до события")
        # Отклонение текущего значения от среднего за сутки: линейной модели самой его не построить
        for c in lag_src:
            cur, base = f"{name}__{c}", f"{name}__{c}__mean24"
            if cur in self.full.columns and base in self.full.columns:
                dev = _safe_name(existing, name, f"{name}__{c}__dev24")
                self.full[dev] = self.full[cur] - self.full[base]
                existing.add(dev); added.append(dev); self.source[dev] = name
                self.descriptions[dev] = f"{name}.{c}: отклонение от среднего за сутки"
        for c in other_dt:
            hrs = _safe_name(existing, name, f"{name}__hours_to_{c}")
            values = np.full(len(self.full), np.nan)
            values[rows] = ((merged[c] - merged["__t"]).dt.total_seconds() / 3600).to_numpy()
            self.full[hrs] = values
            existing.add(hrs); added.append(hrs); self.source[hrs] = name
            self.descriptions[hrs] = f"часов от события до {name}.{c} (>0 — ещё не наступило, например событие ещё идёт)"
        age = (merged["__t"] - merged["__meas_time"]).dt.total_seconds() / 3600
        new = _safe_name(existing, name, f"{name}__hours_since_measure")
        values = np.full(len(self.full), np.nan)
        values[rows] = age.to_numpy()
        self.full[new] = values
        added.append(new)
        self.descriptions[new] = f"сколько часов назад было последнее измерение {name}"
        self.full = self.full.copy()
        hit = float(merged[num[0]].notna().mean()) if num else float(merged[cat[0]].notna().mean())
        self.report.append({"table": name, "mode": "asof_backward", "keys": base_keys, "time": d_time,
                            "event_time": self.event_time, "step": str(step), "added": len(added),
                            "matched_rows": round(hit, 3)})
        _log(f"{name}: asof назад по {base_keys or 'времени'} + время ({d_time} <= {self.event_time}), "
             f"+{len(added)} признаков, совпало {hit:.0%}", self.log)
        return True

    def _pit_aggregate(self, name, dim, cand, d_time, windows=(7, 30, 90)) -> None:
        """Агрегаты истории сущности строго ДО момента события (point-in-time) + окна 7/30/90 дней.

        Нерегулярные таблицы (транзакции, визиты, тикеты): одной «последней записи» мало, а агрегат по всей
        истории ключа видит будущее — например, у ушедшего клиента после оттока операций нет. В train такая
        «тишина после события» длинная, в test (ближе к концу данных) — короткая: модель учится на утечке и
        ломается на test. Здесь всё считается накопленными суммами и merge_asof назад: O(n log n)."""
        work = dim.dropna(subset=[d_time]).copy()
        work["__k"] = _norm_key(work[cand["dim_col"]])
        work = work.dropna(subset=["__k"]).sort_values(["__k", d_time])
        gaps = work.groupby("__k", sort=False)[d_time].diff().dropna()
        if len(gaps) and float((gaps == gaps.median()).mean()) > 0.5:
            return  # регулярный ряд (почасовые измерения): для него уже есть скользящие средние в _asof
        if work.groupby("__k").size().median() < 2:
            return  # по записи на сущность — копить нечего
        skip = {cand["dim_col"], "__k", d_time}
        num = [c for c in _numeric_cols(work, skip) if not _looks_like_key(c)][:5]
        cats = [c for c in _cat_cols(work, skip, max_unique=30) if not _looks_like_key(c)][:3]
        cum = pd.DataFrame({"__k": work["__k"].to_numpy(), "__t": work[d_time].to_numpy()})
        g = work.groupby("__k", sort=False)
        cum["n"] = g.cumcount().to_numpy() + 1.0
        for c in num:
            v = pd.to_numeric(work[c], errors="coerce").fillna(0.0)
            cum[f"s_{c}"] = v.groupby(work["__k"], sort=False).cumsum().to_numpy()
            cum[f"q_{c}"] = (v * v).groupby(work["__k"], sort=False).cumsum().to_numpy()
            cum[f"mx_{c}"] = v.groupby(work["__k"], sort=False).cummax().to_numpy()
        made = []
        for c in cats:
            for v in work[c].astype(str).value_counts().index[:6]:
                safe = re.sub(r"\W+", "_", v)[:20] or "v"
                col = f"c_{c}_{safe}"
                cum[col] = (work[c].astype(str) == v).astype(float).groupby(work["__k"], sort=False).cumsum().to_numpy()
                made.append(col)
        left = pd.DataFrame({"__row": np.arange(len(self.full)), "__t": self.full[self.event_time],
                             "__k": _norm_key(self.full[cand["base_col"]])}).dropna(subset=["__t", "__k"])

        def asof(shift_days=0):
            q = left.assign(__t=left["__t"] - pd.Timedelta(days=shift_days)).sort_values("__t")
            # строго раньше события: запись в ту же секунду ещё не известна в момент прогноза
            m = pd.merge_asof(q, cum.sort_values("__t"), on="__t", by="__k", direction="backward",
                              allow_exact_matches=False)
            return m.sort_values("__row")

        now = asof(0)
        rows = now["__row"].to_numpy()
        existing = set(self.full.columns)
        added = []

        def put(label, values, desc):
            new = _safe_name(existing, name, f"{name}__pit_{label}")
            out = np.full(len(self.full), np.nan)
            out[rows] = values
            self.full[new] = out
            existing.add(new); added.append(new); self.source[new] = name
            self.descriptions[new] = desc

        n_now = now["n"].fillna(0.0).to_numpy()
        put("count", n_now, f"сколько записей {name} у сущности было до события")
        for c in num:
            s_now, q_now = now[f"s_{c}"].fillna(0.0).to_numpy(), now[f"q_{c}"].fillna(0.0).to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(n_now > 0, s_now / np.maximum(n_now, 1), np.nan)
                var = np.where(n_now > 1, (q_now - n_now * mean ** 2) / np.maximum(n_now - 1, 1), np.nan)
            put(f"sum_{c}", s_now, f"сумма {name}.{c} до события")
            put(f"mean_{c}", mean, f"среднее {name}.{c} до события")
            put(f"std_{c}", np.sqrt(np.clip(var, 0, None)), f"разброс {name}.{c} до события")
            put(f"max_{c}", now[f"mx_{c}"].to_numpy(), f"максимум {name}.{c} до события")
        for col in made:
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(n_now > 0, now[col].fillna(0.0).to_numpy() / np.maximum(n_now, 1), np.nan)
            put(f"share_{col[2:]}", share, f"доля записей {name} со значением {col[2:]} до события")
        for days in windows:  # окно = накопленное к событию минус накопленное к (событие − окно)
            back = asof(days)
            n_back = back["n"].fillna(0.0).to_numpy()
            put(f"count_{days}d", n_now - n_back, f"записей {name} за {days} дней до события")
            for c in num[:3]:
                put(f"sum_{c}_{days}d", now[f"s_{c}"].fillna(0.0).to_numpy() - back[f"s_{c}"].fillna(0.0).to_numpy(),
                    f"сумма {name}.{c} за {days} дней до события")
        if len(windows) >= 2:  # тренд активности: последние 30 дней против предыдущих
            a, b = f"{name}__pit_count_{windows[1]}d", f"{name}__pit_count_{windows[2]}d"
            if a in self.full.columns and b in self.full.columns:
                with np.errstate(invalid="ignore", divide="ignore"):
                    rate_recent = self.full[a] / windows[1]
                    rate_before = (self.full[b] - self.full[a]) / (windows[2] - windows[1])
                put("activity_trend", (rate_recent - rate_before).to_numpy()[rows],
                    f"изменение частоты записей {name}: последние {windows[1]} дней против предыдущих")
        self.full = self.full.copy()
        self.report.append({"table": name, "mode": "pit_aggregate", "keys": [cand["base_col"]], "added": len(added)})
        _log(f"{name}: агрегаты строго до события и окна {list(windows)} дней по {cand['base_col']}, "
             f"+{len(added)} признаков", self.log)

    def time_only(self, name: str, dim: pd.DataFrame) -> bool:
        """Ряд со своим ключом, которого нет в событиях (station_id): берём среднее по городу на каждый час."""
        d_time = _measurement_time(dim)
        if d_time is None or self.event_time is None:
            return False
        num = _numeric_cols(dim, {d_time} | {c for c in dim.columns if _looks_like_key(c)})
        if not num:
            return False
        city = dim.groupby(d_time)[num].mean().reset_index()
        return self._asof(f"{name}_all", city, [], d_time)

    # --- совпадения между таблицами ---
    def cross_matches(self, exclude: set, max_features: int = 30) -> None:
        """Пары категориальных колонок из РАЗНЫХ таблиц с общим словарём значений: target_gender объявления и
        user_gender пользователя, target_age_group и age_group, target_interests и interests (списки).
        Таргетинг «совпал / не совпал» модель сама из двух колонок не соберёт — даём флаг и пересечение."""
        def norm(series):
            return series.astype(str).str.strip().str.lower().where(series.notna(), None)

        def tokens(values):
            return values.str.split(r"\s*[,;|/]\s*")

        cols = [c for c in self.full.columns if c not in exclude and c not in self.protected and not c.startswith("__")
                and self.full[c].dtype == object and 1 < self.full[c].nunique(dropna=True) <= 5000]
        cols = cols[:80]
        normed = {c: norm(self.full[c]) for c in cols}
        listy = {c: bool(normed[c].dropna().head(3000).str.contains(r"[,;|]").mean() > 0.3) for c in cols}
        vocab = {}
        for c in cols:
            v = normed[c].dropna()
            vocab[c] = set(tokens(v.head(20000)).explode().dropna().unique()) if listy[c] else set(v.unique())
        made = 0
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                if made >= max_features:
                    break
                if self.source.get(a) == self.source.get(b):
                    continue
                if a.split("__")[-1] == b.split("__")[-1]:
                    continue  # одна и та же колонка разных таблиц (sensor_status) — не таргетинг, а дубль
                va, vb = vocab[a], vocab[b]
                if not va or not vb:
                    continue
                share = len(va & vb) / min(len(va), len(vb))
                if share < 0.5:
                    continue
                if listy[a] or listy[b]:
                    ta = tokens(normed[a].fillna(""))
                    tb = tokens(normed[b].fillna(""))
                    common = [len(set(x) & set(y) - {""}) for x, y in zip(ta, tb)]
                    sizes = [len(set(x) | set(y) - {""}) for x, y in zip(ta, tb)]
                    name = f"match__{a}__{b}__common"
                    self.full[name] = np.asarray(common, float)
                    self.full[f"match__{a}__{b}__jaccard"] = np.asarray(common, float) / np.maximum(np.asarray(sizes, float), 1)
                    self.descriptions[name] = f"сколько общих значений в списках {a} и {b}"
                    self.descriptions[f"match__{a}__{b}__jaccard"] = f"доля общих значений в списках {a} и {b}"
                    made += 2
                else:
                    name = f"match__{a}__{b}"
                    # «All»/«Any» в таргетинге означает «подходит всем»
                    wildcard = normed[a].isin(_WILDCARDS) | normed[b].isin(_WILDCARDS)
                    eq = ((normed[a] == normed[b]) | wildcard).astype(float)
                    eq[normed[a].isna() | normed[b].isna()] = np.nan
                    self.full[name] = eq.to_numpy()
                    self.descriptions[name] = f"совпадает ли {a} с {b} (1/0)"
                    made += 1
                self.report.append({"table": "(совпадения)", "mode": "cross_match", "keys": [a, b],
                                    "overlap_of_values": round(share, 2)})
                _log(f"совпадение {a} ~ {b}: общих значений {share:.0%} — добавлен признак", self.log)
        # Числа и диапазоны: user_age попадает в target_age_group «25-34»?
        nums = [c for c in self.full.columns if c not in exclude and c not in self.protected and not c.startswith("__")
                and pd.api.types.is_numeric_dtype(self.full[c]) and not c.startswith(("hist__", "match__"))]
        for a in cols:
            if made >= max_features:
                break
            parsed = normed[a].str.extract(r"^\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*$")
            plus = normed[a].str.extract(r"^\s*(\d+(?:\.\d+)?)\s*\+\s*$")[0]
            lo = pd.to_numeric(parsed[0], errors="coerce").fillna(pd.to_numeric(plus, errors="coerce"))
            hi = pd.to_numeric(parsed[1], errors="coerce").fillna(
                pd.Series(np.where(plus.notna(), np.inf, np.nan), index=plus.index))
            if lo.notna().mean() < 0.3:
                continue
            generic = {"target", "user", "ad", "id", "group", "of", "the", "range", "bucket", "band"}
            a_words = set(re.split(r"[^a-z0-9]+", a.lower())) - generic
            for b in nums:
                if self.source.get(a) == self.source.get(b):
                    continue
                if not (a_words & (set(re.split(r"[^a-z0-9]+", b.lower())) - generic)):
                    continue  # только «одноимённые» по смыслу: target_age_group ~ user_age
                x = pd.to_numeric(self.full[b], errors="coerce")
                top = np.inf if np.isinf(hi).any() else hi.max() + 1
                inside = (x >= lo.min() - 1) & (x <= top)
                if x.notna().mean() < 0.5 or inside[x.notna()].mean() < 0.9:
                    continue
                name = f"match__{b}__in__{a}"
                flag = ((x >= lo) & (x <= hi)).astype(float)
                flag[lo.isna() | x.isna()] = np.nan
                self.full[name] = flag.to_numpy()
                self.descriptions[name] = f"попадает ли {b} в диапазон {a} (1/0)"
                self.report.append({"table": "(совпадения)", "mode": "in_range", "keys": [b, a]})
                _log(f"диапазон: {b} в {a} — добавлен признак", self.log)
                made += 1
                break
        self.full = self.full.copy()

    # --- история сущностей без таргета ---
    def entity_history(self, exclude: set, max_entities: int = 6) -> None:
        n = len(self.full)
        pool = []
        for col in self.full.columns:
            if col in exclude or col in self.protected or col.startswith("__") or _is_dt(self.full[col]):
                continue
            s = self.full[col]
            if pd.api.types.is_float_dtype(s) and not np.allclose(s.dropna(), np.round(s.dropna())):
                continue
            nunique = s.nunique(dropna=True)
            if not (10 < nunique < 0.5 * n):
                continue
            if _looks_like_key(col):
                pool.append((0, -nunique, col))
        for _, _, col in sorted(pool)[:max_entities]:
            key = _norm_key(self.full[col])
            self.full[f"hist__{col}__total"] = key.map(key.value_counts()).astype(float)
            self.descriptions[f"hist__{col}__total"] = f"сколько всего событий у {col} (train+test, без таргета)"
            if self.event_time is None:
                continue
            # Счётчики в скользящих окнах (сутки, неделя), а не накопленные с начала данных: накопленный счётчик
            # растёт со временем, и в test (позже train) уходит за диапазон обучения — это прокси времени.
            t = self.full[self.event_time]
            ok = key.notna() & t.notna()
            codes = pd.factorize(key[ok])[0].astype(np.int64)
            secs = (t[ok].astype("int64") // 10**9).to_numpy(np.int64)
            span = int(secs.max() - secs.min()) + 8 * 86400 + 1 if len(secs) else 1
            value = codes * span + (secs - secs.min())
            order = np.argsort(value, kind="stable")
            v_sorted = value[order]
            rows = np.flatnonzero(ok.to_numpy())[order]
            names = []
            for label, window in (("1d", 86400), ("7d", 7 * 86400)):
                start = np.searchsorted(v_sorted, v_sorted - window, side="left")
                same_time = np.searchsorted(v_sorted, v_sorted, side="left")  # события в ту же секунду — не «раньше»
                counts = np.full(len(self.full), np.nan)
                counts[rows] = (same_time - start).astype(float)
                name = f"hist__{col}__events_{label}"
                self.full[name] = counts
                self.descriptions[name] = f"сколько событий у {col} было за предыдущие {label}"
                names.append(name)
            first_in_group = np.r_[True, codes[order][1:] != codes[order][:-1]]
            gap = np.r_[np.nan, np.diff(v_sorted).astype(float)] / 3600
            gap[first_in_group] = np.nan
            hours = np.full(len(self.full), np.nan)
            hours[rows] = gap
            name = f"hist__{col}__hours_since_prev"
            self.full[name] = hours
            self.descriptions[name] = f"часов с предыдущего события {col}"
            names.append(name)
            self.report.append({"table": "(история)", "mode": "entity_history", "keys": [col], "added": len(names) + 1})
            _log(f"история сущности {col}: +{len(names) + 1} признака", self.log)


# ======================================================================================
# Главная функция
# ======================================================================================

@dataclass
class Prepared:
    task_md: Path
    workdir: Path
    report: dict


def _description(task_path: Path | None, conn: _Conn, tables: list[Table]) -> str:
    parts = []
    if task_path and task_path.is_file():
        parts.append(task_path.read_text(encoding="utf-8", errors="replace"))
    try:
        rows = conn.query("SELECT shobj_description(oid, 'pg_database') FROM pg_database WHERE datname = current_database()")
        if rows and rows[0][0]:
            parts.append(rows[0][0])
    except Exception:
        pass
    for t in tables:
        if t.comment:
            parts.append(f"{t.name}: {t.comment}")
    return "\n\n".join(p for p in parts if p)


def _choose_database(cfg: dict, description: str, log=None) -> str | None:
    """Если имя базы не задано — подключаемся к любой доступной и смотрим список баз."""
    if cfg.get("dbname"):
        return cfg["dbname"]
    for probe in (cfg.get("user"), "postgres", "template1"):
        try:
            conn = _Conn(cfg, probe)
        except Exception:
            continue
        try:
            names = [r[0] for r in conn.query("SELECT datname FROM pg_database WHERE NOT datistemplate "
                                              "AND has_database_privilege(datname, 'CONNECT')")]
        finally:
            conn.close()
        user_dbs = [n for n in names if n not in ("postgres",)]
        for n in user_dbs:
            if n.lower() in description.lower():
                return n
        if len(user_dbs) == 1:
            return user_dbs[0]
        # Несколько баз: берём ту, где видны таблицы с ролями train/test (права на чтение есть только к своей).
        for n in user_dbs[:30] + (["postgres"] if "postgres" in names else []):
            try:
                probe_conn = _Conn(cfg, n)
            except Exception:
                continue
            try:
                identify_roles(list_tables(probe_conn))
                _log(f"база не задана — выбрана {n}: в ней есть train/test", log)
                return n
            except Exception:
                continue
            finally:
                probe_conn.close()
        return None
    return None


def prepare(task_path: Path | None, workdir: Path, cli: dict | None = None, log=None,
            search_dirs=(), fallback_paths=()) -> Prepared:
    t0 = time.time()
    workdir.mkdir(parents=True, exist_ok=True)
    text = task_path.read_text(encoding="utf-8", errors="replace") if task_path and task_path.is_file() else ""
    cfg = resolve_connection(cli, text, search_dirs)
    dbname = _choose_database(cfg, text, log)
    safe_cfg = {k: v for k, v in cfg.items() if k != "password"}
    _log(f"подключение: {dict(safe_cfg, dbname=dbname)}", log)
    conn = _Conn(cfg, dbname)
    _log(f"драйвер: {conn.kind}", log)
    try:
        tables = list_tables(conn)
        if not tables:
            raise ValueError(f"в базе {dbname} нет доступных таблиц")
        _log("таблицы: " + ", ".join(f"{t.name}({len(t.columns)} кол.)" for t in tables), log)
        roles = identify_roles(tables)
        _log(f"роли: train={roles['train'].name}, test={roles['test'].name}, "
             f"sample={roles['sample'].name if roles['sample'] else None}, target={roles['target']}"
             + (f", ответы={roles['labels'].name}" if roles.get("labels") else "")
             + (f", ещё train={[t.name for t in roles['train_parts']]}" if roles.get("train_parts") else "")
             + (f", ещё test={[t.name for t in roles['test_parts']]}" if roles.get("test_parts") else ""), log)
        description = _description(task_path, conn, tables)
        comments = column_comments(conn)
        try:
            fks = foreign_keys(conn)
            if fks:
                _log("внешние ключи: " + ", ".join(f"{a}.{b}->{c}.{d}" for a, b, c, d in fks[:12]), log)
        except Exception as exc:  # нет прав на каталог — работаем по именам колонок, как раньше
            fks = []
            _log(f"внешние ключи не прочитаны: {exc}", log)
        frames = {}
        for t in tables:
            t1 = time.time()
            frames[t.name] = load_table(conn, t, workdir)
            _log(f"загружена {t.name}: {frames[t.name].shape} за {time.time() - t1:.1f}s", log)
    finally:
        conn.close()

    train = frames[roles["train"].name]
    test = frames[roles["test"].name]
    sample = frames[roles["sample"].name] if roles["sample"] else None
    target = roles["target"]
    if target is None:
        raise ValueError("не удалось определить таргет: train содержит несколько лишних колонок")
    if roles.get("train_parts"):
        train = pd.concat([train] + [frames[t.name][train.columns] for t in roles["train_parts"]], ignore_index=True)
        _log(f"train собран из частей: {[roles['train'].name] + [t.name for t in roles['train_parts']]} -> {len(train)} строк", log)
    if roles.get("labels") is not None:
        labels = frames[roles["labels"].name]
        keys = [c for c in labels.columns if c in train.columns]
        lab = labels.assign(**{f"__k{i}": _norm_key(labels[k]) for i, k in enumerate(keys)})
        lab = lab.dropna(subset=[target]).drop_duplicates(subset=[f"__k{i}" for i in range(len(keys))], keep="last")
        left = train.assign(**{f"__k{i}": _norm_key(train[k]) for i, k in enumerate(keys)})
        merged = left.merge(lab[[f"__k{i}" for i in range(len(keys))] + [target]], how="inner",
                            on=[f"__k{i}" for i in range(len(keys))])
        if len(merged) < 10:
            raise ValueError(f"таблица ответов {roles['labels'].name} не совпала с train по {keys}")
        train = merged.drop(columns=[f"__k{i}" for i in range(len(keys))]).reset_index(drop=True)
        _log(f"таргет {target} взят из {roles['labels'].name} по {keys}: {len(train)} строк train с ответом", log)
    id_col = None
    if sample is not None:  # id — первая колонка sample, которая есть в test (sample может быть [target, id, ...])
        id_col = next((c for c in sample.columns if c in test.columns and c != target), None)
    if id_col is None:
        id_col = next((c for c in test.columns if _looks_like_key(c) and test[c].is_unique), None)
    if id_col is None:  # в test нет ID: нумеруем строки по порядку test (иначе KeyError и 0 баллов)
        id_col = "row_id"
        while id_col in test.columns or id_col in train.columns:
            id_col += "_"
        test = test.copy()
        test.insert(0, id_col, np.arange(len(test)))
        _log(f"в test нет колонки-идентификатора — ответ нумеруется по порядку строк ({id_col})", log)
    if id_col not in train.columns:  # ID есть только в test: в train — служебный, чтобы колонка дошла до test.csv
        train = train.copy()
        train[id_col] = -np.arange(1, len(train) + 1)
        _log(f"{id_col} есть только в test — в train служебные значения (не признак)", log)
    if sample is not None and id_col in sample.columns and id_col in test.columns:
        # Строки ответа — ровно строки sample: test может лежать частями (test_public + test_private)
        # или содержать лишние строки. Иначе число строк сабмита не совпало бы с sample.
        want = set(_norm_key(sample[id_col]).dropna())
        pool = test
        if roles.get("test_parts") and not want <= set(_norm_key(test[id_col]).dropna()):
            pool = pd.concat([test] + [frames[t.name][test.columns] for t in roles["test_parts"]], ignore_index=True)
        key = _norm_key(pool[id_col])
        if want and want <= set(key.dropna()) and (len(pool) != len(test) or len(want) < len(test)):
            pool = pool[key.isin(want).to_numpy()]
            pool = pool[~_norm_key(pool[id_col]).duplicated().to_numpy()].reset_index(drop=True)
            _log(f"test приведён к строкам sample: {len(test)} -> {len(pool)} строк", log)
            test = pool
    if sample is None:
        sample = pd.DataFrame({id_col: test[id_col], target: 0})
    holdout = os.getenv("AGENT_DEV_HOLDOUT")
    if holdout:  # режим разработки: последний период train -> «скрытый» test с ответами в holdout_answers.csv
        train, test, sample = _make_holdout(train, test, target, id_col, holdout, workdir, log)
    sample_out = workdir / "sample_submission.csv"
    sample.to_csv(sample_out, index=False)

    # Ранний ответ-заглушка прямо из БД: если дальше что-то упадёт, файл уже есть.
    _write_constant(sample, train, target, fallback_paths, log, description)

    # Порядок test — как в sample_submission (по нему проверяется сабмит).
    if id_col and id_col in test.columns and id_col in sample.columns and len(sample) == len(test):
        pos = pd.Series(np.arange(len(sample)), index=_norm_key(sample[id_col]).to_numpy())
        if pos.index.is_unique:
            order = _norm_key(test[id_col]).map(pos)
            if order.notna().all():
                test = test.iloc[np.argsort(order.to_numpy(), kind="stable")].reset_index(drop=True)

    dictionary_text: dict[str, str] = {}
    features = [c for c in test.columns if c in train.columns and c != target]
    full = pd.concat([train[features], test[features]], ignore_index=True)
    base_names = {t.name for t in [roles["train"], roles["test"], roles.get("labels")] + list(roles.get("train_parts") or [])
                  + list(roles.get("test_parts") or []) if t is not None}
    declared: dict[str, list] = {}
    for src_t, src_c, dst_t, dst_c in fks:
        if src_t in base_names and dst_t not in base_names:  # события -> справочник
            declared.setdefault(dst_t, []).append((src_c, dst_c))
        elif dst_t in base_names and src_t not in base_names:  # дочерняя таблица ссылается на события/сущность
            declared.setdefault(src_t, []).append((dst_c, src_c))
        elif src_t not in base_names and dst_t not in base_names:  # цепочка справочников (ads -> campaigns)
            declared.setdefault(dst_t, []).append((src_c, dst_c))
    builder = FeatureBuilder(full, protected={id_col} if id_col else set(), log=log, declared=declared)
    _log(f"время события: {builder.event_time}", log)
    role_tables = [roles["train"], roles["test"], roles["sample"], roles.get("labels")] + \
        list(roles.get("train_parts") or []) + list(roles.get("test_parts") or [])
    dims = {name: frame for name, frame in frames.items() if name not in {t.name for t in role_tables if t is not None}}
    for name, frame in list(dims.items()):  # таблица-словарь (column, description, ...) — описания, а не данные
        low = {str(c).lower(): c for c in frame.columns}
        col_key = next((low[k] for k in ("column", "column_name", "feature", "field", "attribute") if k in low), None)
        desc_key = next((low[k] for k in ("description", "description_ru", "desc", "comment") if k in low), None)
        if col_key and desc_key and len(frame) < 5000:
            for _, row in frame.iterrows():
                if pd.notna(row[desc_key]):
                    text = str(row[desc_key])
                    unit = row.get(low.get("unit")) if low.get("unit") else None
                    if unit is not None and pd.notna(unit) and str(unit).strip():
                        text += f" [{unit}]"
                    dictionary_text.setdefault(str(row[col_key]), text)
            dims.pop(name)
            _log(f"{name}: словарь данных ({len(frame)} описаний колонок) — описания переданы агенту", log)
    # Таблица с колонкой, которая есть только в train (обычно — сам таргет): присоединять её — риск утечки
    # таргета через справочник (фикс из ветки Рузеля).
    train_only = set(train.columns) - set(test.columns)
    for name, frame in list(dims.items()):
        if train_only.intersection(frame.columns):
            dims.pop(name)
            _log(f"{name}: пропущена таблица с колонками, доступными только в train", log)
    joined = set()
    for _ in range(3):  # цепочки: ads -> campaigns
        progress = False
        for name, dim in dims.items():
            if name in joined:
                continue
            try:
                if builder.try_join(name, dim):
                    joined.add(name)
                    progress = True
            except Exception as exc:
                _log(f"{name}: джойн не удался ({type(exc).__name__}: {exc}); пропускаю", log)
                joined.add(name)
        if not progress:
            break
    for name, dim in dims.items():
        if name not in joined:
            try:
                if builder.time_only(name, dim):
                    joined.add(name)
                else:
                    _log(f"{name}: не нашёл, как связать с событиями — не используется", log)
            except Exception as exc:
                _log(f"{name}: не присоединена ({type(exc).__name__}: {exc})", log)
    try:
        builder.cross_matches(exclude={target})
    except Exception as exc:
        _log(f"признаки совпадения не построены: {exc}", log)
    try:
        builder.entity_history(exclude={target})
    except Exception as exc:
        _log(f"история сущностей не построена: {exc}", log)
    full = builder.full
    full = full.loc[:, ~full.columns.str.startswith("__")]
    # Константы и полностью пустые колонки бесполезны и замедляют обучение.
    keep = [c for c in full.columns if c == id_col or full[c].nunique(dropna=True) > 1]
    full = full[keep]

    n = len(train)
    out_train = full.iloc[:n].copy()
    out_train[target] = train[target].to_numpy()
    out_test = full.iloc[n:].reset_index(drop=True)
    for frame in (out_train, out_test):
        for c in frame.columns:
            if _is_dt(frame[c]):
                frame[c] = frame[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    out_train.to_csv(workdir / "train.csv", index=False)
    out_test.to_csv(workdir / "test.csv", index=False)

    rows = []
    for c in out_test.columns:
        role = "id" if c == id_col else "feature"
        raw = c.split("__")[1] if "__" in c else c
        desc = (comments.get((roles["train"].name, c)) or dictionary_text.get(c) or builder.descriptions.get(c)
                or "")
        if not desc and raw in dictionary_text:
            desc = dictionary_text[raw]
        elif raw in dictionary_text and dictionary_text[raw] not in desc:
            desc = f"{desc}; {dictionary_text[raw]}"
        rows.append({"feature": c, "role": role, "description_ru": desc[:200]})
    rows.append({"feature": target, "role": "target", "description_ru": comments.get((roles["train"].name, target), "")})
    pd.DataFrame(rows).to_csv(workdir / "data_dictionary.csv", index=False)

    metric_line = ""
    if os.getenv("AGENT_METRIC"):
        metric_line = f"\n\nОсновная метрика: {os.getenv('AGENT_METRIC')}\n"
    task_md = workdir / "task.md"
    task_md.write_text((description or f"Предскажите {target}.") + metric_line +
                       "\n\nДанные выгружены агентом из PostgreSQL: train.csv, test.csv, sample_submission.csv, "
                       "data_dictionary.csv.\n", encoding="utf-8")
    report = {"database": dbname, "driver": conn.kind,
              "roles": {k: (v.name if isinstance(v, Table) else [x.name for x in v] if isinstance(v, list) else v)
                        for k, v in roles.items()},
              "id_col": id_col, "event_time": builder.event_time, "joins": builder.report,
              "train_shape": list(out_train.shape), "test_shape": list(out_test.shape),
              "seconds": round(time.time() - t0, 1)}
    (workdir / "db_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"готово за {report['seconds']}s: train {out_train.shape}, test {out_test.shape}", log)
    return Prepared(task_md=task_md, workdir=workdir, report=report)


def _make_holdout(train, test, target, id_col, spec, workdir, log=None):
    """Локальная проверка без отправок: отрезаем от train последний по времени кусок такого же размера,
    как настоящий test (или долю spec, например 0.2), и прячем его ответы. Настоящий test не используется."""
    time_col = _event_time(train, {id_col, target})
    window = str(spec).split(":", 1)[1] if str(spec).startswith("window:") else None
    try:
        share = float(spec)
    except ValueError:
        share = len(test) / max(len(train) + len(test), 1)
    share = min(max(share, 0.05), 0.5)
    if window and time_col is not None:
        # Второй скрытый кусок под сезон test: window:2024-07-01:2025-01-01 — train строго раньше начала окна,
        # скрытый test — внутри окна, всё после окна выбрасывается (как будто будущего ещё нет).
        parts = window.split(":", 1) if window.count(":") == 1 else [window[:10], window[11:]]
        start = pd.Timestamp(parts[0])
        end = pd.Timestamp(parts[1]) if len(parts) > 1 and parts[1] else pd.Timestamp.max
        t = pd.to_datetime(train[time_col], errors="coerce")
        is_test = ((t >= start) & (t < end)).to_numpy()
        keep = (t < start).to_numpy() | is_test
        train = train.loc[keep].reset_index(drop=True)
        is_test = is_test[keep]
        how = f"окно {time_col} ∈ [{start}, {end})"
    elif time_col is not None:
        order = train[time_col].sort_values(kind="stable").index
        cut_at = train.loc[order[int(len(order) * (1 - share))], time_col]
        is_test = (train[time_col] >= cut_at).to_numpy()
        how = f"по времени {time_col} >= {cut_at}"
    else:  # без времени — случайная доля, как сделала бы и валидация
        is_test = np.random.default_rng(0).uniform(size=len(train)) < share
        how = "случайно (колонки времени нет)"
    new_test = train.loc[is_test].reset_index(drop=True)
    new_train = train.loc[~is_test].reset_index(drop=True)
    if id_col is None or id_col not in new_test.columns:
        id_col = id_col or "row_id"
        new_test[id_col] = np.arange(len(new_test))
    answers = new_test[[id_col, target]]
    answers.to_csv(workdir / "holdout_answers.csv", index=False)
    sample = answers.assign(**{target: 0}).sample(frac=1, random_state=1).reset_index(drop=True)
    _log(f"РЕЖИМ ОТЛОЖЕННОЙ ВЫБОРКИ: train {len(new_train)}, скрытый test {len(new_test)} ({how}); "
         f"ответы в {workdir / 'holdout_answers.csv'}", log)
    return new_train, new_test.drop(columns=[target]), sample


def _write_constant(sample: pd.DataFrame, train: pd.DataFrame, target: str, paths, log=None,
                    description: str = "") -> None:
    if not paths or target not in train.columns or len(sample.columns) < 2:
        return
    y = train[target]
    out = sample.copy()
    col = target if target in out.columns else out.columns[1]  # sample может быть [target, id, ...]
    numeric = pd.to_numeric(y, errors="coerce")
    wants_proba = bool(re.search(r"вероятн|probab|auc|average[\s_-]*precision|log[\s_-]*loss", description, re.I))
    if numeric.notna().mean() > 0.99:
        values = numeric.dropna()
        integer = bool(len(values)) and np.allclose(values, np.round(values))
        if set(values.unique().tolist()) <= {0, 1} and wants_proba:
            out[col] = float(values.mean())            # вероятность класса 1
        elif integer and values.nunique() <= 30:
            out[col] = int(values.mode().iloc[0])      # метка класса — целым числом, не «2.0»
        else:
            out[col] = float(values.median())          # регрессия: медиана (оптимум MAE, разумно для RMSE)
    else:
        out[col] = y.mode().iloc[0]
    for path in paths:
        try:
            tmp = Path(path).with_suffix(".tmp")
            out.to_csv(tmp, index=False)
            os.replace(tmp, path)
        except OSError as exc:
            _log(f"заглушка в {path} не записана: {exc}", log)
    _log(f"записан ранний ответ-заглушка ({col}={out[col].iloc[0]})", log)
