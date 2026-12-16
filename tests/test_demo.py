from datetime import datetime

import polars as pl
import pytest

from telecom_ml.demo import load_tower_load_window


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
