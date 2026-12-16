from datetime import datetime
from pathlib import Path
from shutil import copyfile

import polars as pl
import pytest

from telecom_ml.demo import (
    ARTIFACT_BY_KEY,
    inspect_artifacts,
    load_tower_load_window,
    next_station_hit_rates,
    validate_watch_example,
)


def test_top_k_comes_from_current_candidates_and_checks_example_flags(tmp_path: Path):
    path = tmp_path / ARTIFACT_BY_KEY["next_station_test"].rel_path
    path.parent.mkdir(parents=True)
    pairs = pl.DataFrame(
        {
            "current_station_id": [1, 2, 3],
            "next_station_id": [1, 5, 8],
            "is_moved": [False, True, True],
            "top_k_predictions": [[1], [2, 5], [3, 4, 6, 8]],
            "hit_at_1": [True, False, False],
            "hit_at_3": [True, True, False],
            "hit_at_5": [True, True, True],
        }
    )
    pairs.write_parquet(path)
    report = {"test_valid_pairs": 3, "test_n_moved_station": 2}
    all_rates, moved_rates = next_station_hit_rates(tmp_path, report)
    assert all_rates == pytest.approx([1 / 3, 2 / 3, 1])
    assert moved_rates == pytest.approx([0, 0.5, 1])

    pairs.with_columns(hit_at_1=pl.lit(True)).write_parquet(path)
    with pytest.raises(ValueError, match="005_next_station"):
        next_station_hit_rates(tmp_path, report)


def test_incomplete_incidents_are_not_shown_as_the_whole_test(tmp_path: Path):
    report = ARTIFACT_BY_KEY["anomalies_metrics"].rel_path
    (tmp_path / report).parent.mkdir(parents=True)
    copyfile(Path(__file__).resolve().parents[1] / report, tmp_path / report)
    spec = ARTIFACT_BY_KEY["anomalies_user_test"]
    path = tmp_path / spec.rel_path
    path.parent.mkdir(parents=True)
    pl.DataFrame({key: [1] for key in spec.required_fields}).write_parquet(path)

    status = inspect_artifacts(tmp_path)[spec.key]
    assert status.state == "invalid_values"
    assert spec.producer_hint in status.message


def test_tower_load_window_rejects_missing_station_and_empty_window(tmp_path):
    path = tmp_path / "data" / "artifacts" / "tower_load" / "test_predictions.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "station_id": [520],
            "hour_start": [datetime(2014, 11, 17)],
            "target": [2.0],
            "pred": [1.5],
            "baseline_pred": [1.0],
            "is_observed": [True],
        }
    ).write_parquet(path)

    with pytest.raises(ValueError, match="БС 2743 отсутствует"):
        load_tower_load_window(
            tmp_path, 2743, datetime(2014, 11, 17), datetime(2014, 11, 18)
        )
    with pytest.raises(ValueError, match="Нет прогнозов БС 520"):
        load_tower_load_window(
            tmp_path, 520, datetime(2014, 11, 18), datetime(2014, 11, 19)
        )

    window, stats = load_tower_load_window(
        tmp_path, 520, datetime(2014, 11, 17), datetime(2014, 11, 18)
    )
    assert window.height == 1
    assert stats["station_mae_model"] == 0.5


def test_watch_example_matches_only_the_forecast_available_at_signal():
    start = datetime(2014, 11, 12, 4)
    watch = datetime(2014, 11, 12, 5)
    episode = {
        "station_id": 5,
        "episode_id": "5:10",
        "silence_start": start,
        "first_signal_time": watch,
        "first_signal_elapsed_min": 60,
        "threshold_p90": 90,
        "threshold_p95": 150,
        "predicted_remaining_at_signal": 110,
    }
    trajectory = pl.DataFrame(
        {
            "station_id": [5, 5],
            "episode_id": ["5:10", "5:10"],
            "prediction_time": [watch, datetime(2014, 11, 12, 6)],
            "elapsed_min": [60, 120],
            "threshold_p90": [90, 90],
            "threshold_p95": [150, 150],
            "predicted_remaining_min": [110, 180],
            "expected_total_catboost_min": [170, 300],
        }
    )
    assert validate_watch_example(episode, trajectory) == 170
    for mismatch in ({"station_id": 6}, {"predicted_remaining_at_signal": 180}):
        with pytest.raises(ValueError, match="не совпадает с траекторией"):
            validate_watch_example(episode | mismatch, trajectory)
    with pytest.raises(ValueError, match="не совпадает с траекторией"):
        validate_watch_example(episode, trajectory.tail(1))
    with pytest.raises(ValueError, match="Нарушено условие watch"):
        validate_watch_example(
            episode | {"threshold_p95": 170},
            trajectory.with_columns(threshold_p95=pl.lit(170)),
        )
