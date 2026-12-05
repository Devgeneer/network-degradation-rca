import json
import math
import random
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import optuna
import polars as pl
import pytest

from telecom_ml.config import (
    CommonConfig,
    SplitsConfig,
    filter_split,
    load_common_config,
    make_not_blackout_mask,
    set_global_seed,
    split_label_expr,
)
from telecom_ml.tracking import (
    configure_mlflow,
    create_optuna_study,
    make_mlflow_optuna_callback,
    save_and_log_metrics,
    start_task_run,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_common_config_reads_repo_params() -> None:
    cfg = load_common_config(REPO_ROOT / "configs" / "params.yaml")
    assert isinstance(cfg, CommonConfig)
    assert cfg.seed == 42
    assert cfg.artifacts_dir == Path("data/artifacts")
    assert cfg.reports_dir == Path("reports")
    assert cfg.splits == SplitsConfig(
        train_start=datetime(2014, 6, 1, 0, 0, 0),
        train_end=datetime(2014, 10, 1, 0, 0, 0),
        val_end=datetime(2014, 11, 1, 0, 0, 0),
        test_end=datetime(2014, 12, 1, 0, 0, 0),
        blackout_start=datetime(2014, 10, 11, 23, 0, 0),
        blackout_end=datetime(2014, 10, 12, 23, 0, 0),
    )


@pytest.mark.parametrize(
    "yaml_text",
    [
        "etl: {}\n",
        (
            "common:\n"
            "  seed: true\n"
            "  artifacts_dir: data/artifacts\n"
            "  reports_dir: reports\n"
            "  splits:\n"
            "    train_start: '2014-06-01T00:00:00'\n"
            "    train_end: '2014-10-01T00:00:00'\n"
            "    val_end: '2014-11-01T00:00:00'\n"
            "    test_end: '2014-12-01T00:00:00'\n"
            "    blackout_start: '2014-10-11T23:00:00'\n"
            "    blackout_end: '2014-10-12T23:00:00'\n"
        ),
        (
            "common:\n"
            "  seed: 42\n"
            "  artifacts_dir: data/artifacts\n"
            "  reports_dir: reports\n"
            "  splits:\n"
            "    train_start: '2014-10-01T00:00:00'\n"
            "    train_end: '2014-10-01T00:00:00'\n"
            "    val_end: '2014-11-01T00:00:00'\n"
            "    test_end: '2014-12-01T00:00:00'\n"
            "    blackout_start: '2014-10-11T23:00:00'\n"
            "    blackout_end: '2014-10-12T23:00:00'\n"
        ),
        (
            "common:\n"
            "  seed: 42\n"
            "  artifacts_dir: data/artifacts\n"
            "  reports_dir: reports\n"
            "  splits:\n"
            "    train_start: '2014-06-01T00:00:00+08:00'\n"
            "    train_end: '2014-10-01T00:00:00'\n"
            "    val_end: '2014-11-01T00:00:00'\n"
            "    test_end: '2014-12-01T00:00:00'\n"
            "    blackout_start: '2014-10-11T23:00:00'\n"
            "    blackout_end: '2014-10-12T23:00:00'\n"
        ),
    ],
)
def test_load_common_config_rejects_invalid_values(
    tmp_path: Path, yaml_text: str
) -> None:
    cfg_path = tmp_path / "bad_params.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match="common"):
        load_common_config(cfg_path)


def test_temporal_splits_and_blackout_mask_are_half_open_and_leak_free() -> None:
    splits = load_common_config(REPO_ROOT / "configs" / "params.yaml").splits
    frame = pl.DataFrame(
        {
            "row_id": [
                "before_train",
                "train_first",
                "train_last",
                "val_first",
                "before_blackout",
                "blackout_first",
                "blackout_mid",
                "blackout_last",
                "after_blackout",
                "val_last",
                "test_first",
                "test_last",
                "after_test",
            ],
            "start_time": [
                datetime(2014, 5, 31, 23, 59, 59),
                datetime(2014, 6, 1, 0, 0, 0),
                datetime(2014, 9, 30, 23, 59, 59),
                datetime(2014, 10, 1, 0, 0, 0),
                datetime(2014, 10, 11, 22, 59, 59),
                datetime(2014, 10, 11, 23, 0, 0),
                datetime(2014, 10, 12, 15, 0, 0),
                datetime(2014, 10, 12, 22, 59, 59),
                datetime(2014, 10, 12, 23, 0, 0),
                datetime(2014, 10, 31, 23, 59, 59),
                datetime(2014, 11, 1, 0, 0, 0),
                datetime(2014, 11, 30, 23, 59, 59),
                datetime(2014, 12, 1, 0, 0, 0),
            ],
        }
    )

    train_ids = filter_split(frame, splits, "train")["row_id"].to_list()
    val_clean_ids = filter_split(frame, splits, "val", exclude_blackout=True)[
        "row_id"
    ].to_list()
    val_all_ids = filter_split(frame, splits, "val", exclude_blackout=False)[
        "row_id"
    ].to_list()
    test_ids = splits.filter_split(frame.lazy(), "test").collect()["row_id"].to_list()

    assert train_ids == ["train_first", "train_last"]
    assert val_clean_ids == [
        "val_first",
        "before_blackout",
        "after_blackout",
        "val_last",
    ]
    assert val_all_ids == [
        "val_first",
        "before_blackout",
        "blackout_first",
        "blackout_mid",
        "blackout_last",
        "after_blackout",
        "val_last",
    ]
    assert test_ids == ["test_first", "test_last"]
    assert set(train_ids).isdisjoint(val_all_ids)
    assert set(val_all_ids).isdisjoint(test_ids)
    assert set(train_ids).isdisjoint(test_ids)

    non_blackout_ids = frame.filter(make_not_blackout_mask(splits))["row_id"].to_list()
    assert "blackout_first" not in non_blackout_ids
    assert "blackout_last" not in non_blackout_ids
    assert "after_blackout" in non_blackout_ids

    labeled = frame.select("row_id", split_label_expr(splits).alias("split"))
    assert labeled.filter(pl.col("row_id") == "before_train")["split"].item() is None
    assert labeled.filter(pl.col("row_id") == "after_test")["split"].item() is None


def test_set_global_seed_is_deterministic() -> None:
    set_global_seed(42)
    py_first = [random.random() for _ in range(5)]
    np_first = np.random.rand(5).tolist()

    set_global_seed(42)
    py_second = [random.random() for _ in range(5)]
    np_second = np.random.rand(5).tolist()

    assert py_first == py_second
    assert np_first == np_second

    with pytest.raises(ValueError, match="неотрицательным"):
        set_global_seed(-1)
    with pytest.raises(ValueError, match="неотрицательным"):
        set_global_seed(True)


def test_configure_mlflow_defaults_to_local_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    uri = configure_mlflow("telecom-foundation-default")

    assert uri == "sqlite:///.mlflow/mlflow.db"
    assert (tmp_path / ".mlflow").is_dir()


def test_start_task_run_and_save_metrics_log_dvc_tag_and_reject_non_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "mlflow.db"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}")

    dvc_lock = tmp_path / "dvc.lock"
    dvc_lock.write_text(
        "schema: '2.0'\n"
        "stages:\n"
        "  etl:\n"
        "    outs:\n"
        "    - path: data/processed/sessions.parquet\n"
        "      md5: abcdef0123456789abcdef0123456789\n",
        encoding="utf-8",
    )
    metrics_path = tmp_path / "reports" / "demo_metrics.json"

    with start_task_run(
        experiment_name="telecom-foundation-test",
        run_name="baseline",
        params={
            "seed": 42,
            "model": {"lr": 0.05, "window_start": datetime(2014, 6, 1)},
            "output": Path("data/artifacts/demo"),
        },
        tags={"task": "demo"},
        dvc_lock_path=dvc_lock,
    ) as active_run:
        save_and_log_metrics(
            {
                "val_mae": np.float32(1.25),
                "n_samples": np.int64(250),
            },
            output_path=metrics_path,
        )

        for bad_value in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="NaN/Inf"):
                save_and_log_metrics(
                    {"val_mae": bad_value},
                    output_path=metrics_path,
                )
        with pytest.raises(ValueError, match="bool"):
            save_and_log_metrics(
                {"flag": True},
                output_path=metrics_path,
            )

    raw_text = metrics_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    parsed = json.loads(raw_text)
    assert parsed == {"val_mae": 1.25, "n_samples": 250}

    client = mlflow.MlflowClient()
    stored_run = client.get_run(active_run.info.run_id)
    assert stored_run.info.status == "FINISHED"
    assert stored_run.data.tags["dvc.sessions_md5"] == (
        "abcdef0123456789abcdef0123456789"
    )
    assert stored_run.data.tags["task"] == "demo"
    assert stored_run.data.params["seed"] == "42"
    assert stored_run.data.params["model.lr"] == "0.05"
    assert stored_run.data.params["model.window_start"] == "2014-06-01T00:00:00"
    assert stored_run.data.params["output"] == "data/artifacts/demo"
    assert stored_run.data.metrics["val_mae"] == pytest.approx(1.25)
    assert stored_run.data.metrics["n_samples"] == pytest.approx(250.0)
    artifacts = [
        item.path for item in client.list_artifacts(active_run.info.run_id, "reports")
    ]
    assert artifacts == ["reports/demo_metrics.json"]


def test_optuna_study_and_nested_mlflow_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "mlflow.db"
    optuna_db = tmp_path / "artifacts" / "optuna.db"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db_path}")

    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2.0, 2.0)
        if trial.number == 1:
            trial.report(9.5, step=0)
            raise optuna.TrialPruned()
        return (x - 0.5) ** 2

    with start_task_run(
        experiment_name="telecom-optuna-test",
        run_name="parent-hpo",
        params={"n_trials": 4},
        dvc_lock_path=tmp_path / "missing-dvc.lock",
    ) as parent_run:
        study = create_optuna_study(
            study_name="quadratic_hpo",
            direction="minimize",
            seed=42,
            storage_path=optuna_db,
        )
        study.optimize(
            objective,
            n_trials=4,
            callbacks=[make_mlflow_optuna_callback(metric_name="val_loss")],
        )

    reloaded = create_optuna_study(
        study_name="quadratic_hpo",
        direction="minimize",
        seed=42,
        storage_path=optuna_db,
    )
    assert len(reloaded.trials) == 4

    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name("telecom-optuna-test")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 5

    child_runs = [
        run
        for run in runs
        if run.data.tags.get("mlflow.parentRunId") == parent_run.info.run_id
    ]
    assert len(child_runs) == 4
    states = {run.data.tags["trial_state"] for run in child_runs}
    assert states == {"COMPLETE", "PRUNED"}
    for child in child_runs:
        assert "x" in child.data.params
        assert "val_loss" in child.data.metrics
        assert client.list_artifacts(child.info.run_id) == []
