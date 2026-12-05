import json
import math
import random
from datetime import datetime
from pathlib import Path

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
from telecom_ml.tracking import create_optuna_study, save_metrics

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
        right_censor_start=datetime(2014, 11, 30, 21, 0, 0),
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
            "    right_censor_start: '2014-11-30T21:00:00'\n"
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
            "    right_censor_start: '2014-11-30T21:00:00'\n"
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
            "    right_censor_start: '2014-11-30T21:00:00'\n"
        ),
        (
            "common:\n"
            "  seed: 42\n"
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
                "test_uncensored_last",
                "test_censored_first",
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
                datetime(2014, 11, 30, 20, 59, 59),
                datetime(2014, 11, 30, 21, 0, 0),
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
    test_uncensored_ids = (
        splits.filter_split(frame.lazy(), "test", exclude_right_censored=True)
        .collect()["row_id"]
        .to_list()
    )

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
    assert test_ids == [
        "test_first",
        "test_uncensored_last",
        "test_censored_first",
        "test_last",
    ]
    assert test_uncensored_ids == ["test_first", "test_uncensored_last"]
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


def test_save_metrics_writes_utf8_json_and_rejects_non_finite(
    tmp_path: Path,
) -> None:
    metrics_path = tmp_path / "reports" / "demo_metrics.json"
    normalized = save_metrics(
        {
            "val_mae": np.float32(1.25),
            "n_samples": np.int64(250),
        },
        output_path=metrics_path,
    )
    assert normalized == {"val_mae": 1.25, "n_samples": 250}

    for bad_value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="NaN/Inf"):
            save_metrics({"val_mae": bad_value}, output_path=metrics_path)
    with pytest.raises(ValueError, match="bool"):
        save_metrics({"flag": True}, output_path=metrics_path)

    raw_text = metrics_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    assert json.loads(raw_text) == {"val_mae": 1.25, "n_samples": 250}


def test_optuna_study_is_seeded_and_persists_to_sqlite(tmp_path: Path) -> None:
    optuna_db = tmp_path / "artifacts" / "optuna.db"

    def objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", -2.0, 2.0)
        if trial.number == 1:
            trial.report(9.5, step=0)
            raise optuna.TrialPruned()
        return (x - 0.5) ** 2

    study = create_optuna_study(
        study_name="quadratic_hpo",
        direction="minimize",
        seed=42,
        storage_path=optuna_db,
    )
    study.optimize(objective, n_trials=4)

    reloaded = create_optuna_study(
        study_name="quadratic_hpo",
        direction="minimize",
        seed=42,
        storage_path=optuna_db,
    )
    assert len(reloaded.trials) == 4
