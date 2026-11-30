"""Схемы ответа LLM (pydantic v2).

ExperimentSpec — один эксперимент: модель, параметры, таргет/веса, признаки.
Proposal — ответ исследователя целиком. Его JSON Schema уходит в structured output
(Ollama `format`, OpenAI-совместимый `response_format`), чтобы модель не возвращала битый JSON.

Эксперименты внутри Proposal проверяются по одному (в runner), чтобы одна плохая
спецификация не выбрасывала весь ответ.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agent_features import OPS_DOC, TARGET_OPS_DOC

Family = Literal["lightgbm", "catboost", "xgboost", "histgb", "extratrees", "linear"]
# "generated" — операция от автора кода (этап 3): её создаёт только хост после проверки в изоляции, роли её не видят
OpName = Literal[tuple({**OPS_DOC, **TARGET_OPS_DOC, "generated": ""})]  # type: ignore[valid-type]

# Это задаёт хост: потоки, seed, логирование, число деревьев (его выбирает early stopping).
BANNED_PARAMS = {"n_jobs", "thread_count", "nthread", "num_threads", "device", "device_type", "task_type",
                 "gpu_id", "random_state", "random_seed", "seed", "verbose", "verbosity", "callbacks",
                 "train_dir", "allow_writing_files", "early_stopping_rounds", "eval_metric", "cat_features",
                 "n_estimators", "iterations", "num_boost_round", "num_iterations",
                 "max_iter", "early_stopping", "n_iter_no_change", "validation_fraction", "categorical_features"}


class FeatureOp(BaseModel):
    """Операция признаков; остальные поля зависят от op (cols, pairs, by, code, ...)."""
    model_config = ConfigDict(extra="allow")
    op: OpName


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    family: Family = "lightgbm"
    params: dict[str, int | float | str | bool] = Field(default_factory=dict)
    target_transform: Literal["none", "log1p", "sqrt", "gamma"] = "none"
    offset: Literal["none", "lag"] = "none"
    class_weight: Literal["none", "balanced", "sqrt_balanced"] = "none"
    target_clip: Literal["none", "q995", "q99"] = "none"
    noise_filter: Literal["none", "drop2", "drop5"] = "none"
    early_stopping_rounds: int | None = Field(None, ge=20, le=1000,
                                              description="терпение early stopping; по умолчанию 100")
    features: list[FeatureOp] = Field(default_factory=list)

    @field_validator("params", mode="before")
    @classmethod
    def _clean_params(cls, value):
        if not isinstance(value, dict):
            return {}
        out = {k: v for k, v in value.items() if k not in BANNED_PARAMS and isinstance(v, (int, float, str, bool))}
        if "learning_rate" in out:
            out["learning_rate"] = float(min(max(float(out["learning_rate"]), 0.01), 0.3))
        return out

    @field_validator("features")
    @classmethod
    def _dedupe(cls, ops):
        seen, out = set(), []
        for op in ops:
            key = json.dumps(op.model_dump(), sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                out.append(op)
        return out


class ExperimentDraft(BaseModel):
    """Элемент списка экспериментов в ответе LLM (spec проверяется отдельно)."""
    model_config = ConfigDict(extra="ignore")
    hypothesis: str = ""
    expected: str = ""
    spec: dict = Field(default_factory=dict)


class Proposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    analysis: str = ""
    experiments: list[ExperimentDraft] = Field(default_factory=list)
    stop: bool = False


def proposal_json_schema() -> dict:
    """Схема для structured output: spec описан полностью (+ extends_best/remove_features)."""
    schema = Proposal.model_json_schema()
    spec_schema = ExperimentSpec.model_json_schema()
    spec_schema.setdefault("properties", {}).update({
        "extends_best": {"type": "boolean"},
        "remove_features": {"type": "array", "items": {"type": "object"}},
    })
    defs = {**schema.pop("$defs", {}), **spec_schema.pop("$defs", {})}
    defs["ExperimentSpec"] = spec_schema
    defs["ExperimentDraft"]["properties"]["spec"] = {"$ref": "#/$defs/ExperimentSpec"}
    schema["$defs"] = defs
    return schema


def format_validation_error(exc: ValidationError) -> str:
    """Короткое понятное сообщение для LLM: где ошибка и что ожидалось."""
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(x) for x in err["loc"])
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


# ---------------- режим --multi-agent: ответы ролевых исследователей ----------------

# Поля спецификации, которые может менять каждая роль: данные — только операции признаков, модели — всё остальное.
ROLE_FIELDS = {
    "data": ("features", "remove_features"),
    "model": ("family", "params", "target_transform", "offset", "class_weight", "early_stopping_rounds"),
}


class RoleProposalItem(BaseModel):
    """Одно предложение роли: изменение относительно КОНКРЕТНОЙ базы (сохранённого опыта)."""
    model_config = ConfigDict(extra="ignore")
    base_experiment_id: str = ""
    hypothesis: str = ""
    observation: str = Field("", description="факт из контекста, на который опирается гипотеза")
    expected_effect: str = ""
    change: dict = Field(default_factory=dict, description="изменение спецификации базы (только поля своей роли)")
    interaction: str = Field("", description="обязательно, если меняются два аспекта: почему вместе")

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, value):
        # Модели путают имена полей: spec вместо change, expected вместо expected_effect, base_id вместо base_experiment_id.
        if isinstance(value, dict):
            value = dict(value)
            for alias, name in (("spec", "change"), ("expected", "expected_effect"), ("base_id", "base_experiment_id"),
                                ("base", "base_experiment_id")):
                if alias in value and name not in value:
                    value[name] = value.pop(alias)
            if isinstance(value.get("change"), dict):
                value["change"] = {k: v for k, v in value["change"].items() if k != "extends_best"}
        return value


class NewOperationIdea(BaseModel):
    """Идея операции, которой нет в языке признаков. Без автора кода хост её только журналирует;
    с автором (--author) — одна операция с конкретным контрактом и примером уходит автору."""
    model_config = ConfigDict(extra="ignore")
    name: str = ""
    description: str = ""
    observation: str = ""
    input_cols: list[str] = Field(default_factory=list, description="какие существующие столбцы читает операция")
    output: str = Field("", description="что получается: имя и смысл новых столбцов")
    example: str = Field("", description="маленький пример вход -> выход")


class RoleProposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    analysis: str = ""
    proposals: list[RoleProposalItem] = Field(default_factory=list)
    new_operations: list[NewOperationIdea] = Field(default_factory=list)
    stop: bool = Field(False, description="направление роли на этой базе исчерпано (поиск целиком решает хост)")

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, value):
        if isinstance(value, dict) and "proposals" not in value and isinstance(value.get("experiments"), list):
            value = {**value, "proposals": value["experiments"]}
        return value


def role_proposal_json_schema(role: str) -> dict:
    """Схема structured output для роли: change содержит только поля этой роли."""
    schema = RoleProposal.model_json_schema()
    spec = ExperimentSpec.model_json_schema()
    spec_defs = spec.pop("$defs", {})
    props = dict(spec.get("properties", {}))
    props["remove_features"] = {"type": "array", "items": {"type": "object"}}
    change = {"type": "object", "properties": {k: props[k] for k in ROLE_FIELDS[role] if k in props}}
    defs = {**schema.pop("$defs", {}), **spec_defs}
    defs["RoleProposalItem"]["properties"]["change"] = change
    schema["$defs"] = defs
    return schema


# ---------------- выборочный ревьюер гипотез (этап 2) ----------------

class ReviewAnswer(BaseModel):
    """Ответ ревьюера на одну гипотезу. decision: keep — проверить как есть; refine — уточнённое изменение
    (тот же смысл, точнее сравнение); cheaper — более дешёвая проверка той же гипотезы. Новое изменение хост
    проверяет заново; эффект подтверждают только метрики по фолдам."""
    model_config = ConfigDict(extra="ignore")
    decision: Literal["keep", "refine", "cheaper"] = "keep"
    reason: str = ""
    change: dict = Field(default_factory=dict, description="новое изменение базы (только при refine/cheaper)")
    comparison: str = Field("", description="с чем сравнивать результат, чтобы вывод был честным")


def review_json_schema() -> dict:
    return ReviewAnswer.model_json_schema()


# ---------------- автор кода новой операции (этап 3) ----------------

class AuthorAnswer(BaseModel):
    """Реализация одной операции признаков: fit(df) -> state и transform(df, state) -> DataFrame только с новыми
    столбцами output_cols; test() — проверка автора с ожидаемым результатом (assert)."""
    model_config = ConfigDict(extra="ignore")
    name: str = ""
    input_cols: list[str] = Field(default_factory=list)
    output_cols: list[str] = Field(default_factory=list)
    output_dtypes: dict[str, str] = Field(default_factory=dict)
    missing: str = Field("", description="как обрабатываются пропуски")
    periods: str = Field("", description="какие периоды доступны строке: только прошлые и текущий")
    fit_transform: str = Field("", description="что учится в fit и что применяет transform")
    code: str = ""
    test: str = ""


def author_json_schema() -> dict:
    return AuthorAnswer.model_json_schema()
