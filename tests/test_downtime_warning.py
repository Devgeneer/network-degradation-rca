"""Тесты каузальности, дедупликации, цензурирования и контекста соседей (#10)."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from telecom_ml.tasks.downtime import ActivityMatrices
from telecom_ml.tasks.downtime_warning import (
    ONLINE_SIGNAL_COLUMNS,
    attach_neighbor_context,
    build_episode_ground_truth,
    build_valid_neighbor_map,
    deduplicate_episode_signals,
    evaluate_continues_120,
    evaluate_episode_warnings,
    score_online_warnings,
)


def _sample_predictions() -> pl.DataFrame:
    t0 = datetime(2014, 10, 10, 10, 0)
    return pl.DataFrame(
        {
            "episode_id": ["0:1", "0:1", "0:1", "1:2", "2:3"],
            "station_id": pl.Series([0, 0, 0, 1, 2], dtype=pl.Int64),
            "station_group": ["Активные", "Активные", "Активные", "Средние", "Редкие"],
            "silence_start": [
                t0,
                t0,
                t0,
                t0 + timedelta(hours=1),
                t0 + timedelta(hours=2),
            ],
            "prediction_time": [
                t0 + timedelta(minutes=15),
                t0 + timedelta(minutes=30),
                t0 + timedelta(minutes=240),
                t0 + timedelta(hours=1, minutes=30),
                t0 + timedelta(hours=2, minutes=30),
            ],
            "elapsed_min": pl.Series([15, 30, 240, 30, 30], dtype=pl.Int64),
            "predicted_remaining_min": [250.0, 250.0, 60.0, 30.0, 50.0],
            "B0": [100.0, 100.0, 100.0, 100.0, 100.0],
            "B1": [100.0, 100.0, 100.0, 100.0, 100.0],
            "B2": [90.0, 90.0, 60.0, 40.0, 50.0],
            "threshold_p90": [180.0, 180.0, 180.0, 300.0, 1000.0],
            "threshold_p95": [240.0, 240.0, 240.0, 420.0, 1400.0],
            "anomaly_p90": [False, False, True, False, False],
            "anomaly_p95": [False, False, False, False, False],
            "remaining_duration_min": pl.Series(
                [285, 270, 60, 45, None], dtype=pl.Int64
            ),
            "regression_target_known": [True, True, True, True, False],
            "observed_end": [
                t0 + timedelta(minutes=300),
                t0 + timedelta(minutes=300),
                t0 + timedelta(minutes=300),
                t0 + timedelta(hours=1, minutes=75),
                t0 + timedelta(hours=3, minutes=0),
            ],
            "continues_120_min": [True, True, False, False, None],
            "continues_120_known": [True, True, True, True, False],
            "evaluation_affected": [False, False, False, False, False],
        }
    )


def test_online_contract_rejects_evaluation_columns() -> None:
    df = _sample_predictions()
    with pytest.raises(ValueError, match="запрещены"):
        score_online_warnings(df, rule="catboost_two_tier")
    with pytest.raises(ValueError, match="Неизвестное правило"):
        score_online_warnings(df.select(list(ONLINE_SIGNAL_COLUMNS)), rule="bad_rule")


def test_two_tier_deduplication_early_lead_and_right_censoring() -> None:
    df = _sample_predictions()
    online = df.select(list(ONLINE_SIGNAL_COLUMNS))
    sig_rows = score_online_warnings(online, rule="catboost_two_tier")
    ep_sig = deduplicate_episode_signals(online, sig_rows)

    # Эпизод 0:1 получает watch в 30 мин (30 + 250 = 280 > 240), ДО порога P90=180,
    # а в 240 мин эскалирует до alert; 1:2 и 2:3 не срабатывают.
    ep0 = ep_sig.filter(pl.col("episode_id") == "0:1").row(0, named=True)
    assert ep0["alerted"] is True
    assert ep0["first_signal_level"] == "watch"
    assert ep0["first_signal_elapsed_min"] == 30
    assert ep0["reached_confirmed_alert"] is True
    assert ep0["signaled_before_p90"] is True

    # Правое цензурирование: эпизод 2:3 (60 мин < 1000) остаётся null, НЕ False!
    gt = build_episode_ground_truth(df)
    gt_map = dict(gt.select("episode_id", "is_anomalous_prolonged").iter_rows())
    assert gt_map == {"0:1": True, "1:2": False, "2:3": None}

    m = evaluate_episode_warnings(ep_sig, gt, period_days=1.0)
    assert m["n_episodes"] == 3
    assert m["n_known_episodes"] == 2
    assert m["n_unknown_episodes"] == 1
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["early_before_p90_share"] == pytest.approx(1.0)
    assert m["median_advance_before_p90_min"] == pytest.approx(150.0)
    assert m["median_lead_to_end_min"] == pytest.approx(270.0)

    c120 = evaluate_continues_120(df, "predicted_remaining_min", threshold_min=120.0)
    assert c120["n"] == 4
    assert c120["precision"] == pytest.approx(1.0)
    assert c120["recall"] == pytest.approx(1.0)


def test_neighbor_context_is_strictly_causal_and_marks_invalid_coords() -> None:
    stations = pl.DataFrame(
        {
            "station_id": pl.Series([-1, 0, 1, 2, 3], dtype=pl.Int64),
            "latitude": [None, 31.200, 31.205, 31.210, 26.000],
            "longitude": [None, 121.400, 121.405, 121.410, 103.000],
            "is_valid_shanghai_coord": [False, True, True, True, False],
        }
    )
    nb_map = build_valid_neighbor_map(stations, k_neighbors=2)
    assert -1 not in nb_map
    assert 3 not in nb_map
    assert set(nb_map[0][0]) == {1, 2}

    # 20 окон по 15 мин: [0..8) warm-up (все активны), [8..12) БС 0 молчит, соседи 1,2
    # активны! Затем в окнах [12..20) (ПОСЛЕ first_signal_time!) соседи 1,2 умолкают.
    # Каузальный контекст в момент 12 НЕ должен видеть будущее молчание [12..20)!
    origin = datetime(2014, 6, 1, 0, 0)
    warm_end = origin + timedelta(minutes=8 * 15)
    act = np.ones((4, 20), dtype=bool)
    act[0, 8:14] = False  # БС 0 молчит
    act[1, 12:20] = False  # будущее молчание соседа 1 (после сигнала!)
    act[2, 12:20] = False  # будущее молчание соседа 2 (после сигнала!)
    act[3, 8:14] = False  # БС 3 с невалидными координатами
    matrices = ActivityMatrices(
        station_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        occupancy=act.astype(np.int32),
        has_start=act.copy(),
        activity=act,
    )
    signals = pl.DataFrame(
        {
            "episode_id": ["0:8", "3:8"],
            "station_id": pl.Series([0, 3], dtype=pl.Int64),
            "silence_start": [
                origin + timedelta(minutes=8 * 15),
                origin + timedelta(minutes=8 * 15),
            ],
            "alerted": [True, True],
            "first_signal_time": [
                origin + timedelta(minutes=12 * 15),
                origin + timedelta(minutes=12 * 15),
            ],
        }
    )
    enriched = attach_neighbor_context(signals, matrices, origin, warm_end, nb_map)
    r0 = enriched.filter(pl.col("station_id") == 0).row(0, named=True)
    r3 = enriched.filter(pl.col("station_id") == 3).row(0, named=True)
    assert r0["neighbor_context_status"] == "ok"
    assert r0["neighbor_active_share"] == pytest.approx(1.0)
    assert r0["neighbors_silent_count"] == 0
    assert r0["city_active_ratio_vs_hour"] == pytest.approx(0.5)
    assert r0["context_hypothesis"] == "local_silence_neighbors_active_hypothesis"
    assert r3["neighbor_context_status"] == "invalid_station_coord"
    assert r3["context_hypothesis"] == "no_spatial_context_invalid_coord"
