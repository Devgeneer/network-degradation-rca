"""Frozen v1 inference; no fitting, threshold selection or Test quality metrics."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pyarrow.dataset as ds
from catboost import CatBoostRegressor

from telecom_ml.config import load_common_config
from telecom_ml.tasks.downtime import ActivityMatrices, build_activity
from telecom_ml.tasks.downtime_baseline import detect, predict_baselines
from telecom_ml.tasks.downtime_features import (
    FEATURE_COLUMNS,
    make_prediction_samples,
    make_warmup_profile,
)
from telecom_ml.tasks.downtime_model import (
    KEY_COLUMNS,
    assemble_predictions,
    predict_remaining,
)


def build_test_samples(
    matrices: ActivityMatrices,
    origin: datetime,
    warmup_end: datetime,
    test_start: datetime,
    reliable_end: datetime,
    blackout_start: datetime,
    blackout_end: datetime,
) -> pl.DataFrame:
    """Continuous history; June profile; targets confirmed by reliable_end only."""
    profile = make_warmup_profile(matrices, origin, warmup_end)
    return make_prediction_samples(
        matrices,
        profile,
        origin,
        warmup_end,
        test_start,
        reliable_end,
        "test",
        blackout_start,
        blackout_end,
    )


def save_or_check(frame: pl.DataFrame, path: Path) -> None:
    """Never overwrite an existing table, including an incompatible one."""
    if path.exists():
        if not pl.read_parquet(path).equals(frame):
            raise ValueError(f"Existing table differs: {path.name}")
    else:
        frame.write_parquet(path, compression="zstd")


def validate_test(
    samples: pl.DataFrame,
    output: pl.DataFrame,
    schema: pl.Schema,
    lower: datetime,
    upper: datetime,
) -> None:
    if output.schema != schema or output.columns != schema.names():
        raise ValueError("Validation/Test schema mismatch")
    if output.height != samples.height or not output.height:
        raise ValueError("Empty output or lost objects")
    if output.unique(subset=KEY_COLUMNS).height != output.height:
        raise ValueError("Duplicate prediction keys")
    if samples.filter(
        (pl.col("prediction_time") < lower)
        | (pl.col("prediction_time") >= upper)
        | (pl.col("observed_end") > upper)
        | (pl.col("target_available_time") > upper)
    ).height:
        raise ValueError("Targets or predictions cross reliable observation boundary")
    for column, flag in [
        ("remaining_duration_min", "regression_target_known"),
        ("continues_60_min", "continues_60_known"),
        ("continues_120_min", "continues_120_known"),
    ]:
        if not output[column].equals(samples[column]):
            raise ValueError("Targets changed during assembly")
        if not output[column].is_not_null().equals(output[flag]):
            raise ValueError("Unknown targets must remain null")
    for column in ["predicted_remaining_min", "B0", "B1", "B2"]:
        values = output[column].drop_nulls().to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid predictions")


def run(root: Path) -> dict[str, Any]:
    common = load_common_config(root / "configs/params.yaml")
    splits = common.splits
    origin = splits.train_start
    warmup_end = origin.replace(month=7, day=1)
    end = min(splits.test_end, splits.right_censor_start)
    directory = root / common.artifacts_dir / "downtime"
    model_path = directory / "catboost_remaining_duration.cbm"
    metadata = json.loads((directory / "catboost_metadata.json").read_text("utf-8"))
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    if model.tree_count_ != 27 or model.feature_names_ != list(FEATURE_COLUMNS):
        raise ValueError("Expected accepted v1: 27 trees, original feature order")
    stations = pl.read_parquet(root / "data/processed/stations.parquet")
    ids = np.sort(
        stations.filter(pl.col("station_id") >= 0)["station_id"]
        .unique()
        .to_numpy()
        .astype(np.int64)
    )
    matrices = build_activity(
        ds.dataset(root / "data/processed/sessions.parquet", format="parquet")
        .scanner(
            columns=["station_id", "start_time", "end_time"],
            filter=(ds.field("start_time") < end) & (ds.field("end_time") >= origin),
            batch_size=200_000,
        )
        .to_batches(),
        ids,
        origin,
        end,
    )
    samples = build_test_samples(
        matrices,
        origin,
        warmup_end,
        splits.val_end,
        end,
        splits.blackout_start,
        splits.blackout_end,
    )
    del matrices
    features = samples.select(FEATURE_COLUMNS)
    baselines = (
        samples.select(KEY_COLUMNS)
        .hstack(
            predict_baselines(
                features, pl.read_parquet(directory / "baseline_statistics.parquet")
            )
        )
        .hstack(
            detect(features, pl.read_parquet(directory / "detector_thresholds.parquet"))
        )
    )
    predictions = samples.select(KEY_COLUMNS).with_columns(
        pl.Series("predicted_remaining_min", predict_remaining(model, features))
    )
    output = assemble_predictions(
        samples, baselines, predictions, splits.blackout_start, splits.blackout_end
    )
    schema = pl.Schema(
        pl.read_parquet_schema(directory / "val_model_predictions.parquet")
    )
    validate_test(samples, output, schema, splits.val_end, end)
    save_or_check(samples, directory / "test_prediction_samples.parquet")
    path = directory / "test_model_predictions.parquet"
    save_or_check(output, path)
    diagnostic: dict[str, Any] = {
        "split": "test",
        "nominal_end_exclusive": splits.test_end.isoformat(),
        "prediction_start_inclusive": splits.val_end.isoformat(),
        "reliable_end_exclusive": end.isoformat(),
        "prediction_min": cast(datetime, output["prediction_time"].min()).isoformat(),
        "prediction_max": cast(datetime, output["prediction_time"].max()).isoformat(),
        "rows": output.height,
        "bytes": path.stat().st_size,
        "stations": output["station_id"].n_unique(),
        "episodes": output["episode_id"].n_unique(),
        "schema": {k: str(v) for k, v in output.schema.items()},
        "unknown_targets": {
            c: output[c].null_count()
            for c in ["remaining_duration_min", "continues_60_min", "continues_120_min"]
        },
        "forecast_coverage_all_rows": {
            c: float(cast(float, output[c].is_not_null().mean()))
            for c in [
                "predicted_remaining_min",
                "B0",
                "B1",
                "B2",
                "threshold_p90",
                "threshold_p95",
            ]
        },
        "cross_october_episodes": output.filter(
            pl.col("silence_start") < splits.val_end
        )["episode_id"].n_unique(),
        "evaluation_affected_rows": int(output["evaluation_affected"].sum()),
        "prediction_in_blackout_rows": int(output["prediction_in_blackout"].sum()),
        "limitations": [
            "Truncated at right_censor_start; later November data not used.",
            "Unknown targets stay null; observed duration is a lower bound.",
            (
                "evaluation_affected / prediction_in_blackout retain October "
                "collection-blackout semantics, not November right-edge semantics."
            ),
            (
                "June profile; continuous completed-window history; discrete "
                "original age schedule, not every 15 minutes."
            ),
            (
                "Frozen v1, Train baselines, June thresholds; "
                "no Test quality metrics or parameter selection."
            ),
        ],
    }
    metadata_path = directory / "test_metadata.json"
    text = json.dumps(diagnostic, indent=2, ensure_ascii=False) + "\n"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text("utf-8")) != diagnostic:
            raise ValueError("Existing Test metadata differs")
    else:
        metadata_path.write_text(text, encoding="utf-8")
    return diagnostic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(Path(__file__).resolve().parents[1]), indent=2))


if __name__ == "__main__":
    main()
