"""Стенд для режима финала: синтетические БД в локальном PostgreSQL + ответы test для оценки.

python tests/make_synthetic_db.py OUT_DIR [--port 55432] [--only NAME,...]

Каждая БД проверяет конкретный риск агента на приватных задачах:
- syn_ads        — как задача 1: события показов, справочники users/ads/campaigns (цепочка ads -> campaigns),
                   AP, test позже train;
- syn_emergency  — как задача 2: вызовы, районы, почасовые погода/трафик (составной ключ district_id+timestamp),
                   MAE, редкие грубые выбросы в таргете;
- syn_churn      — приватный сценарий: справочник связан ВНЕШНИМ КЛЮЧОМ С ДРУГИМ ИМЕНЕМ (client_ref ->
                   clients.client_no), транзакции продолжаются ПОСЛЕ даты среза (агрегат по всей истории = утечка);
- syn_noisy      — регрессия с шумом в признаках и метках: 8% меток испорчены, часть значений признаков — мусор;
- syn_clean      — та же задача без шума (контроль: защита от шума не должна вредить чистым данным).

Для каждой БД в OUT_DIR/<name>/ пишутся task.md (описание, как у организаторов) и answers.csv (ответы test).
"""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PSQL = str(Path.home() / "Alfa/.pgenv/bin/psql")


def _psql(port, db, sql, data: str | None = None):
    cmd = [PSQL, "-h", "localhost", "-p", str(port), "-U", "postgres", "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-c", sql]
    subprocess.run(cmd, input=data, text=True, check=True, capture_output=True)


def _pg_type(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "bigint"
    if pd.api.types.is_float_dtype(s):
        return "double precision"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "timestamp"
    return "text"


def load_db(port: int, name: str, tables: dict[str, pd.DataFrame], constraints=()):
    _psql(port, "postgres", f'DROP DATABASE IF EXISTS "{name}"')
    _psql(port, "postgres", f'CREATE DATABASE "{name}"')
    for tname, df in tables.items():
        cols = ", ".join(f'"{c}" {_pg_type(df[c])}' for c in df.columns)
        _psql(port, name, f'CREATE TABLE "{tname}" ({cols})')
        buf = io.StringIO()
        out = df.copy()
        for c in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        out.to_csv(buf, index=False)
        _psql(port, name, f'\\copy "{tname}" FROM STDIN WITH (FORMAT csv, HEADER true)', buf.getvalue())
    for sql in constraints:
        _psql(port, name, sql)


def syn_ads(rng, n_users=3000, n_ads=300, n_events=60000):
    users = pd.DataFrame({"user_id": np.arange(1, n_users + 1),
                          "age": rng.integers(18, 70, n_users),
                          "gender": rng.choice(["M", "F"], n_users),
                          "activity": rng.gamma(2.0, 1.0, n_users).round(3)})
    campaigns = pd.DataFrame({"campaign_id": np.arange(1, 41),
                              "target_gender": rng.choice(["M", "F", "All"], 40),
                              "daily_budget": rng.integers(100, 5000, 40)})
    ads = pd.DataFrame({"ad_id": np.arange(1, n_ads + 1), "campaign_id": rng.integers(1, 41, n_ads),
                        "ad_format": rng.choice(["video", "banner", "story"], n_ads, p=[0.3, 0.5, 0.2])})
    t0 = pd.Timestamp("2025-06-01")
    ts = t0 + pd.to_timedelta(np.sort(rng.uniform(0, 66 * 24 * 3600, n_events)), unit="s")
    ev = pd.DataFrame({"event_id": np.arange(100000, 100000 + n_events), "user_id": rng.integers(1, n_users + 1, n_events),
                       "ad_id": rng.integers(1, n_ads + 1, n_events), "timestamp": ts.floor("s"),
                       "device": rng.choice(["ios", "android", "web"], n_events)})
    m = ev.merge(users, on="user_id").merge(ads, on="ad_id").merge(campaigns, on="campaign_id").sort_values("event_id")
    match = ((m.target_gender == "All") | (m.target_gender == m.gender)).to_numpy()
    logit = (-3.2 + 0.6 * np.log1p(m.activity) + 0.9 * match + 0.5 * (m.ad_format == "video")
             + 0.4 * (m.device == "ios") + 0.3 * np.sin(m.timestamp.dt.hour / 24 * 2 * np.pi))
    ev["engaged"] = (rng.random(n_events) < 1 / (1 + np.exp(-logit.to_numpy()))).astype(int)
    cut = t0 + pd.Timedelta(days=49)
    train, test = ev[ev.timestamp < cut], ev[ev.timestamp >= cut]
    tables = {"users": users, "ads": ads, "campaigns": campaigns, "train": train, "test": test.drop(columns="engaged"),
              "sample_submission": pd.DataFrame({"event_id": test.event_id, "engaged": 0.0})}
    task = ("# Активное взаимодействие с рекламой\nПредскажите вероятность engaged = 1 для каждого события тестовой "
            "выборки.\nМетрика: Average Precision по вероятности класса 1 (average_precision_score). "
            "Валидацию проводите с учётом времени. При соединении таблиц проверяйте уникальность ключей.\n")
    return tables, task, test[["event_id", "engaged"]], ()


def syn_emergency(rng, n_calls=40000, outliers=0.01):
    d = pd.DataFrame({"district_id": np.arange(1, 13), "area_km2": rng.uniform(5, 60, 12).round(1),
                      "stations": rng.integers(1, 5, 12)})
    hours = pd.date_range("2025-03-01", "2025-08-01", freq="h")
    grid = pd.MultiIndex.from_product([d.district_id, hours], names=["district_id", "timestamp"]).to_frame(index=False)
    base_rain = rng.random(len(hours)) < 0.12
    grid["rain_mm"] = np.where(np.tile(base_rain, 12) & (rng.random(len(grid)) < 0.8), rng.gamma(2, 2, len(grid)), 0).round(2)
    hr = grid.timestamp.dt.hour
    grid["congestion"] = (0.3 + 0.4 * ((hr >= 7) & (hr <= 9) | (hr >= 17) & (hr <= 19)) + 0.1 * rng.random(len(grid))).round(3)
    weather = grid[["district_id", "timestamp", "rain_mm"]].sample(frac=0.97, random_state=1)  # датчик иногда молчит
    traffic = grid[["district_id", "timestamp", "congestion"]]
    ts = pd.Timestamp("2025-03-01 06:00") + pd.to_timedelta(np.sort(rng.uniform(0, 150 * 86400, n_calls)), unit="s")
    calls = pd.DataFrame({"event_id": np.arange(1, n_calls + 1), "district_id": rng.integers(1, 13, n_calls),
                          "created_at": ts.floor("min"), "priority": rng.choice([1, 2, 3], n_calls, p=[0.2, 0.5, 0.3]),
                          "call_type": rng.choice(["fire", "medical", "police"], n_calls)})
    key = calls.assign(timestamp=calls.created_at.dt.floor("h")).merge(grid, on=["district_id", "timestamp"], how="left")
    dd = calls.merge(d, on="district_id")
    y = (6 + 1.8 * key.rain_mm.to_numpy() / 4 + 14 * key.congestion.to_numpy() + 0.15 * dd.area_km2.to_numpy()
         - 1.5 * dd.stations.to_numpy() + 2.0 * (calls.priority.to_numpy() - 1) + 3 * (calls.call_type == "fire").to_numpy())
    y = y + rng.gamma(2, 1.2, n_calls)
    bad = rng.random(n_calls) < outliers  # грубые выбросы: ошибка регистрации, вызов «висел»
    y[bad] = y[bad] * rng.uniform(3, 8, bad.sum())
    calls["response_time_minutes"] = y.round(2)
    cut = pd.Timestamp("2025-07-01")
    train, test = calls[calls.created_at < cut], calls[calls.created_at >= cut]
    tables = {"districts": d, "weather": weather, "traffic": traffic, "train": train,
              "test": test.drop(columns="response_time_minutes"),
              "sample_submission": pd.DataFrame({"event_id": test.event_id, "response_time_minutes": 0.0})}
    task = ("# Время прибытия экстренной службы\nПредскажите response_time_minutes — число минут от регистрации вызова "
            "до прибытия.\nМетрика: MAE (mean_absolute_error). Внутреннюю валидацию проводите по времени.\n")
    return tables, task, test[["event_id", "response_time_minutes"]], ()


def syn_churn(rng, n_clients=6000):
    clients = pd.DataFrame({"client_no": np.arange(5000, 5000 + n_clients),
                            "region": rng.choice(["north", "south", "east", "west", "center"], n_clients),
                            "tenure_months": rng.integers(1, 120, n_clients)})
    # срез: train — январь–апрель, test — июнь; транзакции — до 15 июля для всех (DB «как есть»)
    snap = np.where(np.arange(n_clients) < int(n_clients * 0.75),
                    pd.Timestamp("2025-01-15").value + rng.integers(0, 105, n_clients) * 86400 * 10**9,
                    pd.Timestamp("2025-06-01").value + rng.integers(0, 20, n_clients) * 86400 * 10**9)
    snap = pd.to_datetime(snap)
    risk = rng.normal(0, 1, n_clients) + 0.4 * (clients.tenure_months.to_numpy() < 12)
    churn = (risk > 1.0).astype(int)
    rows = []
    start, end = pd.Timestamp("2024-07-01"), pd.Timestamp("2025-07-15")
    for i in range(n_clients):
        rate = 0.25 * (1 - 0.5 * (risk[i] > 0.6))  # будущие отточники заранее тратят реже — честный сигнал
        days = (end - start).days
        n = rng.poisson(rate * days)
        t = start + pd.to_timedelta(np.sort(rng.uniform(0, days, n)), unit="D")
        if churn[i]:
            t = t[t < snap[i]]  # после оттока операций нет — это и есть утечка при агрегате «по всей истории»
        rows.append(pd.DataFrame({"client_ref": clients.client_no[i], "ts": t.floor("min"),
                                  "amount": rng.lognormal(3, 0.8, len(t)).round(2),
                                  "category": rng.choice(["food", "travel", "fuel", "other"], len(t))}))
    tx = pd.concat(rows, ignore_index=True)
    tx.insert(0, "txn_id", np.arange(1, len(tx) + 1))
    base = pd.DataFrame({"client_ref": clients.client_no, "snapshot_date": snap,
                         "segment": rng.choice(["mass", "premium"], n_clients, p=[0.85, 0.15]), "churn": churn})
    train, test = base[base.snapshot_date < "2025-05-01"], base[base.snapshot_date >= "2025-05-01"]
    test = test.assign(application_id=np.arange(900000, 900000 + len(test)))
    train = train.assign(application_id=np.arange(800000, 800000 + len(train)))
    cols = ["application_id", "client_ref", "snapshot_date", "segment"]
    tables = {"clients": clients, "transactions": tx, "train": train[cols + ["churn"]], "test": test[cols],
              "sample_submission": pd.DataFrame({"application_id": test.application_id, "churn": 0.0})}
    cons = ('ALTER TABLE clients ADD PRIMARY KEY (client_no)',
            'ALTER TABLE train ADD CONSTRAINT fk_train_client FOREIGN KEY (client_ref) REFERENCES clients(client_no)',
            'ALTER TABLE test ADD CONSTRAINT fk_test_client FOREIGN KEY (client_ref) REFERENCES clients(client_no)')
    task = ("# Отток клиентов\nПредскажите вероятность churn = 1 (клиент уйдёт) на дату среза snapshot_date.\n"
            "Метрика: ROC-AUC.\n")
    return tables, task, test[["application_id", "churn"]], cons


def syn_noisy(rng, n=30000, label_noise=0.08, feature_garbage=0.05):
    X = rng.normal(size=(n, 6))
    y_clean = 50 + 8 * X[:, 0] + 5 * X[:, 1] ** 2 - 4 * X[:, 2] * X[:, 3] + 3 * np.abs(X[:, 4]) + rng.normal(0, 2, n)
    y = y_clean.copy()
    bad = rng.random(n) < label_noise  # испорченные метки: ошибочный ввод, сдвиг единиц
    y[bad] = np.where(rng.random(bad.sum()) < 0.5, y[bad] * 10, rng.uniform(0, 400, bad.sum()))
    df = pd.DataFrame(X.round(4), columns=[f"x{i}" for i in range(6)])
    junk = rng.random(df.shape) < feature_garbage  # мусор в признаках: выбросы датчика
    df = df.mask(junk, rng.choice([-999.0, 9999.0, 1e6], df.shape))
    df.insert(0, "row_id", np.arange(n))
    df["region"] = rng.choice(["a", "b", "c", "d"], n)
    df["created"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n) * 15, unit="min")
    df["target_value"] = y.round(3)
    cut = int(n * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    ans = test[["row_id"]].assign(target_value=y_clean[cut:].round(3), noisy=test.target_value.to_numpy())
    tables = {"train": train, "test": test.drop(columns="target_value"),
              "sample_submission": pd.DataFrame({"row_id": test.row_id, "target_value": 0.0})}
    task = "# Показатель\nПредскажите target_value. Метрика: MAE.\n"
    return tables, task, ans, ()


def syn_clean(rng):
    """Тот же генератор, что syn_noisy, но без шума: защита от шума не должна здесь вредить."""
    return syn_noisy(rng, label_noise=0.0, feature_garbage=0.0)


BUILDERS = {"syn_ads": syn_ads, "syn_emergency": syn_emergency, "syn_churn": syn_churn, "syn_noisy": syn_noisy,
            "syn_clean": syn_clean}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=55432)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.out)
    names = [n for n in BUILDERS if not args.only or n in args.only.split(",")]
    for i, name in enumerate(names):
        rng = np.random.default_rng(100 + i)
        tables, task, answers, cons = BUILDERS[name](rng)
        load_db(args.port, name, tables, cons)
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "task.md").write_text(task, encoding="utf-8")
        answers.to_csv(out / name / "answers.csv", index=False)
        print(name, {k: v.shape for k, v in tables.items()})


if __name__ == "__main__":
    main()
