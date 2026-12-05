"""Интеграция трекинга экспериментов MLflow и подбора гиперпараметров Optuna."""

import json
import math
import numbers
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import mlflow
import numpy as np
import optuna
import yaml

type MetricValue = int | float | np.integer[Any] | np.floating[Any]


def configure_mlflow(experiment_name: str) -> str:
    if not experiment_name.strip():
        raise ValueError("experiment_name не должен быть пустым")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        Path(".mlflow").mkdir(parents=True, exist_ok=True)
        tracking_uri = "sqlite:///.mlflow/mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def _read_sessions_dvc_md5(dvc_lock_path: Path = Path("dvc.lock")) -> str | None:
    if not dvc_lock_path.is_file():
        return None
    try:
        with dvc_lock_path.open(encoding="utf-8") as file:
            document = yaml.safe_load(file)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(document, dict):
        return None
    stages = document.get("stages")
    if not isinstance(stages, dict):
        return None
    for stage in stages.values():
        if not isinstance(stage, dict):
            continue
        for section in ("outs", "deps"):
            entries = stage.get(section)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                entry_path = entry.get("path")
                md5_value = entry.get("md5")
                if (
                    isinstance(entry_path, str)
                    and Path(entry_path).name == "sessions.parquet"
                    and isinstance(md5_value, str)
                    and md5_value
                ):
                    return md5_value
    return None


def _flatten_params(
    params: Mapping[str, Any], prefix: str = ""
) -> dict[str, str | int | float | bool]:
    flattened: dict[str, str | int | float | bool] = {}
    for raw_key, value in params.items():
        key = f"{prefix}.{raw_key}" if prefix else str(raw_key)
        if isinstance(value, Mapping):
            flattened.update(_flatten_params(value, prefix=key))
        elif isinstance(value, bool):
            flattened[key] = value
        elif isinstance(value, numbers.Integral):
            flattened[key] = int(value)
        elif isinstance(value, numbers.Real):
            numeric = float(value)
            flattened[key] = numeric if math.isfinite(numeric) else str(numeric)
        elif isinstance(value, (datetime, date)):
            flattened[key] = value.isoformat()
        elif isinstance(value, Path):
            flattened[key] = value.as_posix()
        else:
            flattened[key] = str(value)
    return flattened


@contextmanager
def start_task_run(
    experiment_name: str,
    run_name: str,
    params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    *,
    dvc_lock_path: Path = Path("dvc.lock"),
) -> Iterator[mlflow.ActiveRun]:
    configure_mlflow(experiment_name)
    resolved_tags: dict[str, str] = {}
    sessions_md5 = _read_sessions_dvc_md5(dvc_lock_path)
    if sessions_md5 is not None:
        resolved_tags["dvc.sessions_md5"] = sessions_md5
    if tags is not None:
        for key, value in tags.items():
            resolved_tags[str(key)] = str(value)

    with mlflow.start_run(run_name=run_name, tags=resolved_tags or None) as active_run:
        if params:
            flattened = _flatten_params(params)
            if flattened:
                mlflow.log_params(flattened)
        yield active_run


def _normalize_metrics(
    metrics: Mapping[str, MetricValue],
) -> dict[str, int | float]:
    normalized: dict[str, int | float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Некорректное имя метрики: {key!r}")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"Метрика {key!r} должна быть числом, получен bool: {value!r}"
            )
        if isinstance(value, numbers.Integral):
            normalized[key] = int(value)
        elif isinstance(value, numbers.Real):
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"Метрика {key!r} содержит недопустимое значение {value!r} "
                    "(NaN/Inf запрещены)"
                )
            normalized[key] = numeric
        else:
            raise ValueError(
                f"Метрика {key!r} должна быть int или float, "
                f"получен {type(value).__name__}"
            )
    return normalized


def save_and_log_metrics(
    metrics: Mapping[str, MetricValue],
    output_path: Path,
    artifact_path: str = "reports",
) -> None:
    normalized = _normalize_metrics(metrics)
    payload = (
        json.dumps(normalized, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".metrics-", dir=output_path.parent
    ) as tmp_dir:
        tmp_file = Path(tmp_dir) / output_path.name
        tmp_file.write_text(payload, encoding="utf-8")
        tmp_file.replace(output_path)

    if mlflow.active_run() is not None:
        if normalized:
            mlflow.log_metrics({name: float(val) for name, val in normalized.items()})
        mlflow.log_artifact(str(output_path), artifact_path=artifact_path)


def create_optuna_study(
    study_name: str,
    direction: Literal["minimize", "maximize"] = "minimize",
    seed: int = 42,
    storage_path: Path | None = None,
) -> optuna.Study:
    if direction not in ("minimize", "maximize"):
        raise ValueError(
            f"direction должен быть 'minimize' или 'maximize', получено {direction!r}"
        )
    storage: str | None = None
    if storage_path is not None:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{storage_path}"
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner()
    return optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=storage is not None,
    )


def make_mlflow_optuna_callback(
    metric_name: str = "objective",
) -> Callable[[optuna.Study, optuna.trial.FrozenTrial], None]:
    def _callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state not in (
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.PRUNED,
        ):
            return
        tags = {
            "trial_state": trial.state.name,
            "optuna.study_name": study.study_name,
            "optuna.trial_number": str(trial.number),
        }
        with mlflow.start_run(
            run_name=f"trial-{trial.number:04d}",
            nested=True,
            tags=tags,
        ):
            if trial.params:
                mlflow.log_params(_flatten_params(trial.params))
            objective_value = trial.value
            if objective_value is None and trial.intermediate_values:
                last_step = max(trial.intermediate_values)
                objective_value = trial.intermediate_values[last_step]
            if objective_value is not None and math.isfinite(objective_value):
                mlflow.log_metric(metric_name, float(objective_value))

    return _callback
