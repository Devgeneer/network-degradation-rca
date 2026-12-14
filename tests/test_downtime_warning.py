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
    compare_paired_lead_time,
    deduplicate_episode_signals,
    evaluate_continues_120,
    evaluate_episode_warnings,
    score_online_warnings,
    summarize_regression_and_warnings,
)


def _sample_predictions() -> pl.DataFrame:
    t0 = datetime(2014, 10, 10, 10, 0)
    return pl.DataFrame(
        {
            # 0:1 — завершённый аномальный эпизод (watch в 30м, alert в 240м)
            # 1:2 — завершённый короткий (negative)
            # 2:3 — правоцензурированный НЕ достигший P90 (unknown -> null)
            # 3:4 — правоцензурированный > P90 (confirmed TP, конец не известен)
            "episode_id": ["0:1", "0:1", "0:1", "1:2", "2:3", "3:4"],
            "station_id": pl.Series([0, 0, 0, 1, 2, 0], dtype=pl.Int64),
            "station_group": [
                "Активные",
                "Активные",
                "Активные",
                "Средние",
                "Редкие",
                "Активные",
            ],
            "silence_start": [
                t0,
                t0,
                t0,
                t0 + timedelta(hours=1),
                t0 + timedelta(hours=2),
                t0 + timedelta(hours=5),
            ],
            "prediction_time": [
                t0 + timedelta(minutes=15),
                t0 + timedelta(minutes=30),
                t0 + timedelta(minutes=240),
                t0 + timedelta(hours=1, minutes=30),
                t0 + timedelta(hours=2, minutes=30),
                t0 + timedelta(hours=5, minutes=240),
            ],
            "elapsed_min": pl.Series([15, 30, 240, 30, 30, 240], dtype=pl.Int64),
            "predicted_remaining_min": [250.0, 250.0, 60.0, 30.0, 50.0, 100.0],
            "B0": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "B1": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "B2": [90.0, 220.0, 60.0, 40.0, 50.0, 100.0],
            "threshold_p90": [180.0, 180.0, 180.0, 300.0, 1000.0, 180.0],
            "threshold_p95": [240.0, 240.0, 240.0, 420.0, 1400.0, 240.0],
            "source_p90": [
                "station_context",
                "station_context",
                "station_context",
                "station",
                "group_context",
                "station_context",
            ],
            "anomaly_p90": [False, False, True, False, False, True],
            "anomaly_p95": [False, False, False, False, False, False],
            "remaining_duration_min": pl.Series(
                [285, 270, 60, 45, None, None], dtype=pl.Int64
            ),
            "regression_target_known": [True, True, True, True, False, False],
            "observed_end": [
                t0 + timedelta(minutes=300),
                t0 + timedelta(minutes=300),
                t0 + timedelta(minutes=300),
                t0 + timedelta(hours=1, minutes=75),
                t0 + timedelta(hours=3, minutes=0),
                t0 + timedelta(hours=5, minutes=5000),
            ],
            "continues_120_min": [True, True, False, False, None, True],
            "continues_120_known": [True, True, True, True, False, True],
            "evaluation_affected": [False, False, False, False, False, False],
        }
    )


def test_online_contract_and_pre_confirmation_watch_guard() -> None:
    df = _sample_predictions()
    with pytest.raises(ValueError, match="запрещены"):
        score_online_warnings(df, rule="catboost_two_tier")
    with pytest.raises(ValueError, match="Неизвестное правило"):
        score_online_warnings(df.select(list(ONLINE_SIGNAL_COLUMNS)), rule="bad_rule")

    # Эпизод 3:4 уже в состоянии anomaly_p90=True & elapsed=240 >= 120:
    # превентивное правило catboost_early НЕ должно засчитывать его как watch!
    online = df.select(list(ONLINE_SIGNAL_COLUMNS))
    early_rows = score_online_warnings(online, rule="catboost_early")
    r34 = early_rows.filter(pl.col("episode_id") == "3:4").row(0, named=True)
    assert r34["watch_trigger"] is False
    assert r34["is_signal"] is False


def test_dedup_cross_split_suppression_censor_safe_lead_and_paired_cmp() -> None:
    df = _sample_predictions()
    online = df.select(list(ONLINE_SIGNAL_COLUMNS))
    sig_cb = deduplicate_episode_signals(
        online,
        score_online_warnings(online, rule="catboost_two_tier"),
        split_start=datetime(2014, 10, 10, 10, 30),
    )
    sig_b2 = deduplicate_episode_signals(
        online,
        score_online_warnings(online, rule="b2_two_tier"),
    )

    ep0 = sig_cb.filter(pl.col("episode_id") == "0:1").row(0, named=True)
    assert ep0["alerted"] is True
    assert ep0["first_signal_level"] == "watch"
    assert ep0["first_signal_elapsed_min"] == 30
    assert ep0["is_carried_over"] is True
    assert ep0["threshold_p90_source"] == "station_context"

    # Повторный «первый» сигнал в следующем сплите подавляется через prior_alerted
    # и НЕ считается False Negative при оценке recall!
    sig_next = deduplicate_episode_signals(
        online,
        score_online_warnings(online, rule="catboost_two_tier"),
        prior_alerted_episodes={"0:1", "1:2"},
    )
    ep0_sup = sig_next.filter(pl.col("episode_id") == "0:1").row(0, named=True)
    ep1_sup = sig_next.filter(pl.col("episode_id") == "1:2").row(0, named=True)
    assert ep0_sup["already_alerted_prior_split"] is True
    assert ep0_sup["suppressed_prior_split"] is True
    assert ep0_sup["alerted"] is False
    assert ep0_sup["reached_confirmed_alert"] is False
    # 1:2 не имел триггера в этом сплите -> already_alerted=True, suppressed=False
    assert ep1_sup["already_alerted_prior_split"] is True
    assert ep1_sup["suppressed_prior_split"] is False

    # Правоцензурированный TP (3:4) НЕ загрязняет median_lead_to_end_complete_min!
    gt = build_episode_ground_truth(df)
    gt_map = dict(gt.select("episode_id", "is_anomalous_prolonged").iter_rows())
    assert gt_map == {"0:1": True, "1:2": False, "2:3": None, "3:4": True}

    m_next = evaluate_episode_warnings(sig_next, gt, period_days=1.0)
    assert m_next["n_prior_alerted_excluded"] == 2
    assert m_next["n_positive"] == 1
    assert m_next["recall"] == pytest.approx(1.0)

    m = evaluate_episode_warnings(sig_cb, gt, period_days=1.0)
    assert m["n_tp_complete"] == 1
    assert m["n_tp_right_censored"] == 1
    assert m["median_lead_to_end_complete_min"] == pytest.approx(270.0)
    assert m["median_lead_lower_bound_censored_min"] == pytest.approx(4760.0)
    assert m["watch_precision"] == pytest.approx(1.0)
    assert m["watch_early_recall"] == pytest.approx(0.5)

    paired = compare_paired_lead_time(sig_cb, sig_b2, gt)
    assert paired["shared_tp_n"] == 2
    assert paired["shared_watch_tp_n"] == 1
    assert paired["shared_watch_tp_median_gain_a_min"] == pytest.approx(0.0)

    c120 = evaluate_continues_120(df, "predicted_remaining_min", threshold_min=120.0)
    assert c120["n"] == 5

    # Пустой DataFrame в summarize_regression_and_warnings не падает
    empty_res = summarize_regression_and_warnings(df.head(0))
    assert empty_res["episode_metrics"]["n_episodes"] == 0
    assert empty_res["episode_metrics"]["precision"] is None


def test_neighbor_context_causality_non_hour_origin_colocated_and_sparse_duty() -> None:
    # Совпадающие координаты у БС 1 и 2 -> ни одна не должна быть соседом самой себе
    stations = pl.DataFrame(
        {
            "station_id": pl.Series([-1, 0, 1, 2, 3], dtype=pl.Int64),
            "latitude": [None, 31.200, 31.205, 31.205, 26.000],
            "longitude": [None, 121.400, 121.405, 121.405, 103.000],
            "is_valid_shanghai_coord": [False, True, True, True, False],
        }
    )
    nb_map = build_valid_neighbor_map(stations, k_neighbors=2)
    assert -1 not in nb_map
    assert 3 not in nb_map
    for sid, (nbs, _) in nb_map.items():
        assert sid not in nbs

    # Нечасовой origin = 00:30; Warm-up = 1 сутки (96 бинов, [0..96))
    # Проверяем точный час при origin.minute == 30: в час 01:00..02:00 все БС активны,
    # в час 02:00..03:00 активны 25% (1 из 4 бинов) -> у бина 102 (02:00) норма 02:00!
    origin = datetime(2014, 6, 1, 0, 30)
    warm_end = origin + timedelta(hours=24)
    n_bins = 120
    act = np.zeros((4, n_bins), dtype=bool)
    act[0, :96] = True
    act[1, ::4] = True
    act[2, 2::4] = True
    act[3, :96] = True
    act_future_mutated = act.copy()
    act_future_mutated[:, 103:] = False

    mat_a = ActivityMatrices(
        np.array([0, 1, 2, 3], dtype=np.int64),
        act.astype(np.int32),
        act.copy(),
        act,
    )
    mat_b = ActivityMatrices(
        np.array([0, 1, 2, 3], dtype=np.int64),
        act_future_mutated.astype(np.int32),
        act_future_mutated.copy(),
        act_future_mutated,
    )
    # Бин 102 = 02:00 (час 2): активна БС 2 (city=0.25 vs warm=0.625 -> ratio=0.40)
    sig_time = origin + timedelta(minutes=103 * 15)
    signals = pl.DataFrame(
        {
            "episode_id": ["0:101", "3:101"],
            "station_id": pl.Series([0, 3], dtype=pl.Int64),
            "silence_start": [sig_time - timedelta(minutes=30)] * 2,
            "alerted": [True, True],
            "first_signal_time": [sig_time, sig_time],
        }
    )
    res_a = attach_neighbor_context(signals, mat_a, origin, warm_end, nb_map)
    res_b = attach_neighbor_context(signals, mat_b, origin, warm_end, nb_map)
    # Строгая каузальность: изменение всех бинов >= first_signal_time не меняет выход
    assert res_a.equals(res_b)

    r0 = res_a.filter(pl.col("station_id") == 0).row(0, named=True)
    assert r0["neighbor_activity_ratio"] == pytest.approx(1.0)
    assert r0["city_active_ratio_vs_hour"] == pytest.approx(0.4)
    assert r0["context_hypothesis"] == "local_silence_neighbors_active_hypothesis"

    # Защита от утечки будущего Warm-up: сигнал ДО warmup_end -> ValueError!
    early_sig = signals.with_columns(
        pl.lit(origin + timedelta(hours=2)).alias("first_signal_time"),
        pl.lit(origin + timedelta(hours=1)).alias("silence_start"),
    )
    with pytest.raises(ValueError, match="раньше конца Warm-up"):
        attach_neighbor_context(early_sig, mat_a, origin, warm_end, nb_map)
