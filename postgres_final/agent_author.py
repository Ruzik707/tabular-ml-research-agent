"""Автор кода новой операции признаков (этап 3, флаг --author / AGENT_AUTHOR=1).

Когда подключается: роль data описала в new_operations операцию, которой нет в каталоге. Сначала хост проверяет
каталог (OPS_DOC/TARGET_OPS_DOC): если идея покрывается существующей операцией — автор не нужен. Запрос автору —
ОДНА операция с конкретным контрактом и примером. Обучение моделей, SQL, сеть и правка репозитория — дело хоста
или разработчика, а не сгенерированного кода.

Контракт реализации: input_cols, output_cols (только новые столбцы, числовые), обработка пропусков, доступные
периоды (строка видит только прошлое и своё время), fit(df) учится только на train-строках без таргета,
transform(df, state) возвращает DataFrame с output_cols той же длины и в том же порядке строк. Автор присылает test().

Исполнение — ТОЛЬКО в реально ограниченной среде: macOS sandbox-exec или Linux bubblewrap (bwrap) — без сети,
без ключей (окружение очищено), без чтения/записи репозитория и данных задачи, с лимитами CPU/памяти/времени.
Ввод — только нужная фикстура (срез разрешённых столбцов без таргета), обмен — через parquet/npz без pickle.
Изоляция подтверждается пробой при старте (сеть и запись в репозиторий действительно запрещены). Нет изоляции —
идея записывается для ручного рассмотрения (status=manual_review), поиск идёт дальше.

Хост сам проверяет инварианты, которые тест автора может пропустить: число и порядок строк (перестановка входа),
контракт выходных столбцов и типов, отсутствие доступа к будущим строкам (усечение по времени не меняет прошлые
значения), отсутствие таргета во входе. Прошедшая проверку реализация попадает в очередь по хешу версии; качество
она получает только после обычного опыта на фолдах. В общую библиотеку операций и в Git код не добавляется.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agent_budget import TruncatedResponse, fit_payload, output_limit
from agent_features import GENERATED, OPS_DOC, TARGET_OPS_DOC
from agent_llm import extract_json
from agent_schemas import AuthorAnswer, author_json_schema

HERE = Path(__file__).resolve().parent

AUTHOR_PROMPT = """[role=author] Ты пишешь ОДНУ операцию признаков на pandas/numpy для табличного AutoML. Хост сам обучает
модели, читает данные и проверяет код — у тебя нет сети, файлов, SQL и таргета.
Требования к code (Python, только import numpy as np / import pandas as pd / math / re):
  def fit(df: pd.DataFrame) -> dict        # учится только на переданных train-строках (может вернуть {})
  def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame
      # вернуть DataFrame ТОЛЬКО с новыми столбцами output_cols, числовыми, той же длины и в том же порядке строк, что df;
      # если есть time_col: значение строки зависит только от строк с временем <= её времени (никакого будущего);
      # пропуски обрабатывать явно.
test — код с функцией test(), которая на маленьком примере вызывает fit/transform и проверяет ожидаемый результат assert-ами.
Ответ — ТОЛЬКО JSON: {"name","input_cols","output_cols","output_dtypes","missing","periods","fit_transform","code","test"}."""

# Ключевые слова идеи -> существующая операция каталога (идея уже реализуема без автора).
CATALOG_HINTS = {
    "target_lag": ("лаг", "lag", "предыдущ", "прошл"), "target_encode": ("target encod", "средний таргет", "target mean"),
    "freq_encode": ("частот", "frequency", "freq"), "ratio": ("отношени", "ratio"), "diff": ("разност", "difference"),
    "product": ("произведен", "product"), "group_stats": ("групп", "group"), "log1p": ("логариф", "log1p"),
    "bin": ("квантил", "дискретиз", "binning"), "missing_flags": ("пропуск", "missing"), "row_stats": ("по строке", "row stat"),
    "combine": ("сочетани", "конкатен", "combine"),
}
NOT_IN_CATALOG = ("rolling", "скользящ", "окн", "window", "cumul", "накоплен", "since", "с момента", "давност", "ewm",
                  "экспоненц", "trend", "тренд", "count of events", "число событий")


def catalog_match(idea: dict) -> str | None:
    """Покрывается ли идея существующей операцией. Ключевые слова скользящих окон/накоплений/давности
    означают, что операции в каталоге нет (лаг есть только для таргета и только на один период)."""
    text = " ".join(str(idea.get(k) or "") for k in ("name", "description", "output")).lower()
    if any(w in text for w in NOT_IN_CATALOG):
        return None
    for op, words in CATALOG_HINTS.items():
        if any(w in text for w in words) and (op in OPS_DOC or op in TARGET_OPS_DOC):
            return op
    return None


# ---------------------------------------------------------------- изоляция

_SANDBOX: dict = {}


def _sandbox_cmd(work: Path, deny_dirs: list[Path]) -> list[str] | None:
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        deny_read = " ".join(f'(subpath "{d}")' for d in deny_dirs)
        profile = (f'(version 1)(allow default)(deny network*)(deny file-write*)'
                   f'(allow file-write* (subpath "{work}") (literal "/dev/null"))'
                   + (f'(deny file-read* {deny_read})' if deny_read else "")
                   + f'(allow file-read* (subpath "{work}"))')
        return ["/usr/bin/sandbox-exec", "-p", profile]
    bwrap = shutil.which("bwrap")
    if sys.platform.startswith("linux") and bwrap:
        cmd = [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
        for d in deny_dirs:  # репозиторий и данные задачи скрыты пустой tmpfs: ни читать, ни писать в них нельзя
            if d.exists() and not str(work).startswith(str(d)):
                cmd += ["--tmpfs", str(d)]
        cmd += ["--bind", str(work), str(work), "--chdir", str(work)]
        return cmd
    return None


def _limits(cpu: int, mem_mb: int):
    def apply():
        import resource

        for res, val in ((resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, 200 * 2 ** 20),
                         (resource.RLIMIT_AS, mem_mb * 2 ** 20), (resource.RLIMIT_NOFILE, 256)):
            try:
                resource.setrlimit(res, (val, val))
            except (ValueError, OSError):
                pass  # RLIMIT_AS на macOS не поддерживается — остаются CPU, размер файлов и таймаут
        os.setsid()
    return apply


def run_isolated(script: str, files: dict[str, bytes], deny_dirs: list[Path], timeout: float = 60,
                 cpu: int = 60, mem_mb: int = 3072) -> tuple[int, str, Path]:
    """Запуск python-скрипта в изоляции. Возвращает (код, stderr, рабочая папка). Код -9 — таймаут."""
    work = Path(tempfile.mkdtemp(prefix="agent_author_")).resolve()
    for name, data in files.items():
        (work / name).write_bytes(data)
    (work / "main.py").write_text(script, encoding="utf-8")
    prefix = _sandbox_cmd(work, deny_dirs)
    if prefix is None:
        raise RuntimeError("изоляция недоступна")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(work), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    cmd = prefix + [sys.executable, "-I", str(work / "main.py")]
    try:
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, timeout=timeout,
                              preexec_fn=_limits(cpu, mem_mb))
        return proc.returncode, proc.stderr.decode("utf-8", "replace")[-3000:], work
    except subprocess.TimeoutExpired:
        return -9, f"таймаут {timeout:.0f}s", work


PROBE = r"""
import os, socket, sys
res = {}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3); res["net"] = "open"
except Exception as e:
    res["net"] = "blocked:" + type(e).__name__
try:
    open(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PROBE_PATH", "/nonexistent"), "w").write("x"); res["write"] = "open"
except Exception as e:
    res["write"] = "blocked:" + type(e).__name__
res["keys"] = sorted(k for k in os.environ if "KEY" in k or "TOKEN" in k or "PASSWORD" in k)
open("probe.json", "w").write(__import__("json").dumps(res))
"""


def isolation_status(deny_dirs: list[Path]) -> dict:
    """Проба изоляции один раз за процесс: сеть, запись в репозиторий, ключи в окружении — всё должно быть закрыто."""
    key = tuple(map(str, deny_dirs))
    if key in _SANDBOX:
        return _SANDBOX[key]
    status = {"available": False, "backend": None, "detail": ""}
    target = (deny_dirs[0] / ".sandbox_probe") if deny_dirs else Path("/nonexistent")
    script = PROBE.replace('sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PROBE_PATH", "/nonexistent")', repr(str(target)))
    try:
        code, err, work = run_isolated(script, {}, deny_dirs, timeout=20, cpu=20)
        res = json.loads((work / "probe.json").read_text()) if (work / "probe.json").exists() else {}
        shutil.rmtree(work, ignore_errors=True)
        ok = (code == 0 and str(res.get("net", "")).startswith("blocked") and str(res.get("write", "")).startswith("blocked")
              and not res.get("keys") and not target.exists())
        status = {"available": ok, "backend": "sandbox-exec" if sys.platform == "darwin" else "bwrap",
                  "detail": json.dumps(res, ensure_ascii=False) if res else err[-300:]}
    except Exception as exc:  # noqa: BLE001
        status["detail"] = f"{type(exc).__name__}: {exc}"[:300]
    if target.exists():  # проба смогла записать — изоляции нет
        target.unlink(missing_ok=True)
        status["available"] = False
    _SANDBOX[key] = status
    return status


# ---------------------------------------------------------------- проверка реализации

HARNESS = r"""
import json, sys, traceback
import numpy as np, pandas as pd
mode = %(mode)r
out = {"ok": False}
try:
    scope = {}
    exec(compile(open("op.py").read(), "op.py", "exec"), scope)
    if mode == "test":
        exec(compile(open("op_test.py").read(), "op_test.py", "exec"), scope)
        scope["test"]()
        out["ok"] = True
    else:
        df = pd.read_parquet("input.parquet")
        fit_rows = np.load("fit_rows.npy")
        state = scope["fit"](df.iloc[fit_rows].reset_index(drop=True).copy())
        res = scope["transform"](df.copy(), state)
        if not isinstance(res, pd.DataFrame):
            raise TypeError("transform вернула не DataFrame")
        out["columns"] = [str(c) for c in res.columns]
        out["dtypes"] = {str(c): str(res[c].dtype) for c in res.columns}
        out["rows"] = int(len(res))
        arrays = {}
        for i, c in enumerate(res.columns):
            arrays["c%%d" %% i] = pd.to_numeric(res[c], errors="coerce").to_numpy(dtype="float64")
        np.savez("output.npz", **arrays)
        out["ok"] = True
except Exception as e:
    out["error"] = (type(e).__name__ + ": " + str(e))[:500]
    out["traceback"] = traceback.format_exc()[-1500:]
open("result.json", "w").write(json.dumps(out))
"""


def _parquet(df: pd.DataFrame) -> bytes:
    import io

    buf = io.BytesIO()
    df.reset_index(drop=True).to_parquet(buf, index=False)
    return buf.getvalue()


def _npy(arr) -> bytes:
    import io

    buf = io.BytesIO()
    np.save(buf, np.asarray(arr, dtype=np.int64), allow_pickle=False)
    return buf.getvalue()


class AuthorError(ValueError):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


class CodeAuthor:
    def __init__(self, agent):
        self.agent = agent
        self.max_requests = int(os.getenv("AGENT_AUTHOR_MAX", 3))
        self.timeout = float(os.getenv("AGENT_AUTHOR_SANDBOX_TIMEOUT", 60))
        self.llm_timeout = float(os.getenv("AGENT_AUTHOR_TIMEOUT", 240))
        self.requests = 0
        self.stats = {"ideas": 0, "covered_by_catalog": 0, "manual_review": 0, "requests": 0, "accepted": 0,
                      "rejected": 0, "seconds": 0.0}
        a = agent
        self.deny = sorted({HERE, a.task_path.parent.resolve(), Path(a.run_dir).resolve()}, key=str)

    def isolation(self) -> dict:
        return isolation_status(list(self.deny))

    # ---------- запрос автору ----------
    def request(self, idea: dict) -> dict:
        a = self.agent
        cols = [c for c in idea.get("input_cols") or [] if c in a.all_X.columns]
        time_col = a.split.get("column")
        example_cols = list(dict.fromkeys(cols + ([time_col] if time_col else [])))[:12] or list(a.all_X.columns[:6])
        example = a.all_X[example_cols].head(8)
        payload = {"operation": {"name": idea.get("name"), "description": idea.get("description"),
                                 "observation": idea.get("observation"), "input_cols": cols,
                                 "expected_output": idea.get("output"), "example_from_role": idea.get("example")},
                   "time_col": time_col, "available_columns": {c: str(a.all_X[c].dtype) for c in list(a.all_X.columns)[:200]},
                   "example_rows": json.loads(example.to_json(orient="records", force_ascii=False)),
                   "rules": "без таргета; без будущего относительно time_col; только новые числовые столбцы"}
        messages, info = fit_payload(AUTHOR_PROMPT, payload,
                                     [("columns", lambda p: p.update(available_columns={c: p["available_columns"][c]
                                                                                       for c in list(p["available_columns"])[:40]}))])
        if not info["fits"]:
            raise AuthorError("invalid_request", "запрос автору не влезает в окно входа")
        started = time.time()
        text = a.llm.chat(messages, max_tokens=output_limit(), schema=author_json_schema())
        finish = a.llm.last_finish
        with open(Path(a.run_dir) / "llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"call": f"author:{idea.get('name')}", "role": "author", "seconds": round(time.time() - started, 1),
                                "input": info, "usage": a.llm.last_usage, "finish_reason": finish,
                                "request": messages[-1]["content"], "response": text}, ensure_ascii=False) + "\n")
        if finish == "length":
            raise TruncatedResponse("ответ автора оборван по лимиту выхода")
        return AuthorAnswer.model_validate(extract_json(text)).model_dump()

    # ---------- проверки хоста ----------
    def _run(self, mode: str, impl: dict, df: pd.DataFrame | None = None, fit_rows=None) -> dict:
        files = {"op.py": impl["code"].encode("utf-8"), "op_test.py": (impl.get("test") or "").encode("utf-8")}
        if df is not None:
            files["input.parquet"] = _parquet(df)
            files["fit_rows.npy"] = _npy(fit_rows if fit_rows is not None else np.arange(len(df)))
        code, err, work = run_isolated(HARNESS % {"mode": mode}, files, list(self.deny), timeout=self.timeout,
                                       cpu=int(self.timeout))
        try:
            if code == -9:
                raise AuthorError("timeout", f"{mode}: {err}")
            path = work / "result.json"
            res = json.loads(path.read_text()) if path.exists() else {"ok": False, "error": f"нет результата (код {code}): {err[-300:]}"}
            if not res.get("ok"):
                raise AuthorError("test_failed" if mode == "test" else "runtime_error", f"{mode}: {res.get('error')}")
            if mode != "test":
                with np.load(work / "output.npz", allow_pickle=False) as z:
                    res["values"] = np.column_stack([z[f"c{i}"] for i in range(len(res["columns"]))]) \
                        if res["columns"] else np.zeros((res["rows"], 0))
            return res
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def verify(self, impl: dict) -> tuple[str, dict]:
        """Тест автора + инварианты хоста на фикстуре. Возвращает (версия, отчёт); ошибка -> AuthorError."""
        a = self.agent
        checks = {}
        if not impl.get("code") or "def transform" not in impl["code"] or "def fit" not in impl["code"]:
            raise AuthorError("contract", "в коде нет fit/transform")
        target = a.task.target
        inputs = [c for c in impl.get("input_cols") or [] if c in a.all_X.columns]
        if target in (impl.get("input_cols") or []):
            raise AuthorError("contract", "входные столбцы содержат таргет")
        if not inputs:
            raise AuthorError("contract", "input_cols пуст или не совпадает со столбцами данных")
        outs = [str(c) for c in impl.get("output_cols") or []]
        if not outs or len(set(outs)) != len(outs) or set(outs) & set(map(str, a.all_X.columns)):
            raise AuthorError("contract", f"output_cols должны быть новыми уникальными именами: {outs}")
        time_col = a.split.get("column")
        cols = list(dict.fromkeys(inputs + ([time_col] if time_col and time_col in a.all_X.columns else [])))
        self._run("test", impl)
        checks["author_test"] = "passed"
        # фикстура: разрешённый срез train (без таргета), упорядоченный как в данных
        n_fix = min(a.n_train, int(os.getenv("AGENT_AUTHOR_FIXTURE_ROWS", 3000)))
        fix = a.all_X.iloc[:n_fix][cols].reset_index(drop=True)
        fit_rows = np.arange(len(fix))
        base = self._run("transform", impl, fix, fit_rows)
        if base["rows"] != len(fix):
            raise AuthorError("contract", f"число строк {base['rows']} != {len(fix)}")
        if base["columns"] != outs:
            raise AuthorError("contract", f"столбцы {base['columns']} не совпадают с контрактом {outs}")
        bad = [c for c, t in base["dtypes"].items() if not any(k in t for k in ("int", "float", "bool"))]
        if bad:
            raise AuthorError("contract", f"нечисловые выходные столбцы {bad}")
        vals = base["values"]
        if vals.size and np.isnan(vals).all(axis=0).any():
            raise AuthorError("contract", "выходной столбец целиком пустой")
        checks["contract"] = {"rows": base["rows"], "columns": outs}
        # порядок строк: перестановка входа -> та же перестановка выхода
        perm = np.random.default_rng(0).permutation(len(fix))
        shuffled = self._run("transform", impl, fix.iloc[perm], np.arange(len(fix)))
        if not np.allclose(shuffled["values"], vals[perm], equal_nan=True, rtol=1e-6, atol=1e-9):
            raise AuthorError("row_order", "результат зависит от порядка строк входа (или выход не выровнен по входу)")
        checks["row_order"] = "passed"
        # будущее: строки до момента T не должны меняться, если убрать всё после T
        if time_col and time_col in fix.columns:
            t = pd.to_numeric(fix[time_col], errors="coerce")
            cut = float(np.nanquantile(t, 0.6)) if t.notna().any() else None
            if cut is not None:
                keep = np.flatnonzero((t <= cut).to_numpy())
                past = self._run("transform", impl, fix.iloc[keep], np.arange(len(keep)))
                if not np.allclose(past["values"], vals[keep], equal_nan=True, rtol=1e-6, atol=1e-9):
                    raise AuthorError("future_leak", f"значения строк до {time_col}={cut:g} меняются от будущих строк")
                checks["future"] = f"passed (cut {time_col}<={cut:g})"
        else:
            checks["future"] = "нет временного столбца"
        version = hashlib.sha256((impl["code"] + json.dumps(outs)).encode()).hexdigest()[:12]
        return version, {"checks": checks, "input_cols": cols, "output_cols": outs}

    def materialize(self, version: str, impl: dict, cols: list[str]) -> None:
        """Столбцы для train+test считаются в той же изоляции по протоколу признаков хоста: fit — по тем же строкам,
        что и у остальных операций (fit-часть каждого фолда; в финале — весь train), transform — по всем строкам."""
        from agent_features import ref_key

        a = self.agent
        full = a.all_X[cols].reset_index(drop=True)
        refs = [a._ref_rows(fit, valid) for fit, valid in a.split["folds"]] + [a._ref_rows()]
        by_ref = {}
        for ref in refs:
            k = ref_key(ref)
            if k in by_ref:
                continue
            res = self._run("transform", impl, full, np.arange(len(full)) if ref is None else ref)
            if res["rows"] != len(full) or res["columns"] != impl["output_cols"]:
                raise AuthorError("contract", "на полных данных нарушен контракт строк/столбцов")
            by_ref[k] = pd.DataFrame(res["values"], columns=[f"gen_{version[:6]}__{c}" for c in res["columns"]])
        GENERATED[version] = {"by_ref": by_ref, "name": impl.get("name"), "input_cols": cols}

    def handle(self, idea: dict) -> dict:
        """Идея -> запись журнала {kind: generated_op, status, ...}; при успехе — версия в GENERATED."""
        a = self.agent
        self.stats["ideas"] += 1
        rec = {"kind": "generated_op", "idea": {k: idea.get(k) for k in ("name", "description", "input_cols", "output")},
               "role": idea.get("role"), "request_id": idea.get("request_id")}
        op = catalog_match(idea)
        if op:
            self.stats["covered_by_catalog"] += 1
            return {**rec, "status": "covered_by_catalog", "reason": f"идея покрывается операцией каталога {op}"}
        iso = self.isolation()
        if not iso["available"]:
            self.stats["manual_review"] += 1
            return {**rec, "status": "manual_review", "reason": f"нет подходящей изоляции ({iso['detail'][:200]})"}
        if self.requests >= self.max_requests or a.llm is None or not a.llm.available:
            self.stats["manual_review"] += 1
            return {**rec, "status": "manual_review", "reason": "лимит запросов автору или API недоступен"}
        self.requests += 1
        self.stats["requests"] += 1
        started = time.time()
        try:
            impl = self.request(idea)
            rec["implementation"] = {k: impl.get(k) for k in ("name", "input_cols", "output_cols", "output_dtypes",
                                                               "missing", "periods", "fit_transform")}
            version, report = self.verify(impl)
            self.materialize(version, impl, report["input_cols"])
            self.stats["accepted"] += 1
            code_dir = Path(a.run_dir) / "generated_ops"
            code_dir.mkdir(exist_ok=True)
            (code_dir / f"{version}.py").write_text(impl["code"] + "\n\n# --- test ---\n" + (impl.get("test") or ""), encoding="utf-8")
            return {**rec, "status": "accepted", "version": version, **report,
                    "op": {"op": "generated", "version": version, "name": impl.get("name") or idea.get("name")},
                    "seconds": round(time.time() - started, 1)}
        except AuthorError as exc:
            self.stats["rejected"] += 1
            return {**rec, "status": "rejected", "check": exc.status, "reason": str(exc)[:500],
                    "seconds": round(time.time() - started, 1)}
        except Exception as exc:  # noqa: BLE001 — сбой автора не останавливает поиск
            self.stats["rejected"] += 1
            return {**rec, "status": "rejected", "check": "author_error", "reason": f"{type(exc).__name__}: {exc}"[:500],
                    "seconds": round(time.time() - started, 1)}
        finally:
            self.stats["seconds"] = round(self.stats["seconds"] + time.time() - started, 1)
