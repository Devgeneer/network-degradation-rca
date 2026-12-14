"""Boundary and preservation contracts for the November inference runner."""

import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from telecom_ml.tasks.downtime import ActivityMatrices
from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS
from telecom_ml.tasks.downtime_model import (
    FORECAST_COLUMNS,
    KEY_COLUMNS,
    assemble_predictions,
    prepare_features,
)

spec = importlib.util.spec_from_file_location(
    "downtime_test_runner",
    Path(__file__).resolve().parents[1] / "scripts/run_downtime_test.py",
)
assert spec is not None
assert spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

ORIGIN = datetime(2014, 6, 1)
WARM = datetime(2014, 7, 1)
LOWER = datetime(2014, 11, 1)
UPPER = datetime(2014, 11, 30, 21)
BLACKOUT = (datetime(2014, 10, 11, 23), datetime(2014, 10, 12, 23))


def index(t: datetime) -> int:
    return int((t - ORIGIN).total_seconds() // 900)


def samples() -> pl.DataFrame:
    activity = np.ones((1, index(UPPER)), dtype=bool)
    # One pause crosses the split, one remains open at the reliable end.
    activity[:, index(datetime(2014, 10, 31, 23)) : index(datetime(2014, 11, 1, 2))] = (
        False
    )
    activity[:, index(datetime(2014, 11, 30, 19, 15)) :] = False
    matrices = ActivityMatrices(
        np.array([7], dtype=np.int64),
        activity.astype(np.int32),
        activity.copy(),
        activity,
    )
    return runner.build_test_samples(matrices, ORIGIN, WARM, LOWER, UPPER, *BLACKOUT)


def assembled(s: pl.DataFrame) -> pl.DataFrame:
    forecasts = s.select(KEY_COLUMNS).with_columns(
        [
            pl.lit("global").alias(c)
            if c.startswith("source_") or c == "B2_source"
            else pl.lit(False).alias(c)
            if c.startswith("anomaly_")
            else pl.lit(10.0).alias(c)
            for c in FORECAST_COLUMNS
            if c != "predicted_remaining_min"
        ]
    )
    predicted = s.select(KEY_COLUMNS).with_columns(
        pl.lit(20.0).alias("predicted_remaining_min")
    )
    return assemble_predictions(s, forecasts, predicted, *BLACKOUT)


def test_cross_split_keeps_episode_age_and_id() -> None:
    s = samples().filter(pl.col("silence_start") < LOWER)
    assert s["prediction_time"].min() == LOWER
    assert s["elapsed_min"][0] == 60
    assert s["episode_id"].n_unique() == 1
    assert s["silence_start"][0] == datetime(2014, 10, 31, 23)
    assert samples().equals(samples())


def test_right_edge_unknown_targets_and_binary_horizons() -> None:
    s = samples().filter(pl.col("silence_start") >= LOWER)
    assert s["remaining_duration_min"].null_count() == s.height
    assert s["target_available_time"].null_count() == s.height
    assert not s["regression_target_known"].any()
    assert s["observed_end"].unique().to_list() == [UPPER]
    assert s.filter(pl.col("prediction_time") >= UPPER).is_empty()
    assert s["continues_60_min"].to_list() == [True, True, None]
    assert s["continues_120_min"].null_count() == s.height


def test_interface_unknowns_preserved_and_no_target_features() -> None:
    s = samples()
    out = assembled(s)
    runner.validate_test(s, out, out.schema, LOWER, UPPER)
    assert out.width == 28
    assert out.height == s.height
    assert out.unique(subset=KEY_COLUMNS).height == out.height
    assert list(prepare_features(s.select(FEATURE_COLUMNS)).columns) == list(
        FEATURE_COLUMNS
    )
    with pytest.raises(ValueError, match="FEATURE_COLUMNS"):
        prepare_features(s.select(*FEATURE_COLUMNS, "remaining_duration_min"))
    with pytest.raises(ValueError, match="schema"):
        runner.validate_test(s, out, pl.Schema({"wrong": pl.Int64}), LOWER, UPPER)
    with pytest.raises(ValueError, match="boundary"):
        runner.validate_test(s, out, out.schema, datetime(2014, 11, 2), UPPER)


def test_repeated_output_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "test.parquet"
    frame = assembled(samples())
    runner.save_or_check(frame, path)
    before = path.read_bytes()
    runner.save_or_check(frame, path)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="differs"):
        runner.save_or_check(frame.head(1), path)
    assert path.read_bytes() == before
