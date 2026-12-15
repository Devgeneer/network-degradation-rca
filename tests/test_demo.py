"""Юнит-тесты модуля `telecom_ml.demo`.

Все проверки работают исключительно на изолированных `tmp_path`-фикстурах и не
зависят от локальных файлов в `data/processed/` или `data/artifacts/`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from telecom_ml.demo import (
    ARTIFACT_BY_KEY,
    ARTIFACT_SPECS,
    ORIGIN_LABELS,
    DataOrigin,
    artifact_status_table,
    compute_blind_zone_counters,
    format_downtime_ground_truth_label,
    format_duration_human,
    inspect_artifacts,
    load_anomaly_user_incidents,
    load_demo_config,
    load_downtime_episode_trajectory,
    load_station_contrast_window,
    load_tower_load_window,
    missing_task_instructions,
    prepare_station_map_frame,
    select_duration_examples,
    select_hero_downtime_episode,
    select_next_station_examples,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _build_full_fixture_repo(root: Path) -> None:
    """Создаёт минимальный, но полностью валидный набор всех 25 входов в `tmp_path`."""
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "params.yaml").write_text(
        "demo:\n"
        "  figures_dir: reports/figures/demo\n"
        "  seed: 42\n"
        "  tower_load_hero_station_id: 10\n"
        "  tower_load_window_start: '2014-11-22T00:00:00'\n"
        "  tower_load_window_end: '2014-11-23T00:00:00'\n"
        "  downtime_contrast_station_id: 10\n"
        "  downtime_contrast_window_start: '2014-11-22T00:00:00'\n"
        "  downtime_contrast_window_end: '2014-11-23T00:00:00'\n"
        "  downtime_preferred_stations: [10]\n"
        "  downtime_preferred_episode_id: '10:1'\n",
        encoding="utf-8",
    )

    # stations: 10 (valid), 20 (invalid outside Shanghai with imputed), -1 (unknown!)
    st_path = root / ARTIFACT_BY_KEY["stations"].rel_path
    st_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "station_id": [10, 20, -1],
            "latitude": [31.23, 22.50, None],
            "longitude": [121.47, 114.20, None],
            "is_valid_shanghai_coord": [True, False, False],
            "imputed_lat": [None, 31.25, None],
            "imputed_lon": [None, 121.49, None],
            "imputation_neighbors": [0, 42, 0],
        },
        schema={
            "station_id": pl.Int32,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "is_valid_shanghai_coord": pl.Boolean,
            "imputed_lat": pl.Float64,
            "imputed_lon": pl.Float64,
            "imputation_neighbors": pl.UInt32,
        },
    ).write_parquet(st_path)

    # sessions_index
    pl.DataFrame(
        {
            "start_time": [datetime(2014, 11, 2, 10, 0), datetime(2014, 11, 2, 11, 0)],
            "end_time": [datetime(2014, 11, 2, 10, 10), datetime(2014, 11, 2, 11, 5)],
            "station_id": [10, -1],
            "user_id": ["u1", "u2"],
        }
    ).write_parquet(root / ARTIFACT_BY_KEY["sessions_index"].rel_path)

    _write_json(
        root / ARTIFACT_BY_KEY["etl_report"].rel_path,
        {
            "output_rows": 100,
            "unknown_station_rows": 10,
            "known_stations": 2,
            "invalid_shanghai_stations": 1,
            "blackout_rows": 5,
            "right_censored_window_rows": 3,
        },
    )

    # Clustering — намеренно подменяем latitude/longitude в tower_dominant_clusters,
    # чтобы проверить, что prepare_station_map_frame их игнорирует!
    c_dir = root / "data/artifacts/clustering"
    c_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "cluster_id": [0],
            "segment_name": ["Комьютеры"],
            "user_months": [100],
            "share": [1.0],
            "radius_of_gyration_km": [5.0],
            "top1_station_share": [0.4],
            "work_offwork_km": [3.0],
            "night_online_share": [0.1],
            "med_online_min_day": [200.0],
        }
    ).write_parquet(c_dir / "cluster_profiles.parquet")
    pl.DataFrame(
        {
            "user_id": ["u1"],
            "cluster_id": [0],
            "confidence_tier": ["high_confidence"],
            "segment_name": ["Комьютеры"],
        }
    ).write_parquet(c_dir / "user_clusters.parquet")
    pl.DataFrame(
        {
            "station_id": [10, 20],
            "latitude": [99.99, 88.88],
            "longitude": [99.99, 88.88],
            "dominant_cluster_id": [0, 0],
            "dominant_segment_name": ["Комьютеры", "Комьютеры"],
            "dominant_share": [0.8, 0.7],
            "total_clustered_sessions": [100, 50],
        }
    ).write_parquet(c_dir / "tower_dominant_clusters.parquet")
    _write_json(
        root / ARTIFACT_BY_KEY["clustering_metrics"].rel_path,
        {
            "n_train_users": 10,
            "n_high_confidence_users": 7,
            "n_provisional_users": 2,
            "n_unlocated_users": 1,
            "n_train_user_months_core": 20,
            "selected_k": 5,
            "silhouette": 0.22,
            "bootstrap_ari": 0.95,
            "val_sep_oct_ari": 0.36,
            "val_sep_oct_common_users": 5,
            "test_oct_nov_ari": 0.35,
            "test_oct_nov_common_users": 5,
            "test_train_nov_ari": 0.28,
            "test_train_nov_common_users": 6,
        },
    )

    # Session duration (6 rows covering all buckets)
    sd_dir = root / "data/artifacts/session_duration"
    sd_dir.mkdir(parents=True, exist_ok=True)
    sd_df = pl.DataFrame(
        {
            "start_time": [datetime(2014, 11, 2, h, 0) for h in range(6)],
            "user_id": [f"u{i}" for i in range(6)],
            "station_id": [10, 10, 10, 10, 10, -1],
            "duration_sec": [30, 900, 5000, 10800, 0, 120],
            "baseline_pred": [700.0] * 6,
            "pred_p50": [50.0, 800.0, 4000.0, 9500.0, 20.0, 150.0],
            "pred_p90": [200.0, 3000.0, 8000.0, 10800.0, 100.0, 500.0],
            "is_cut_0659": [False, False, False, False, True, False],
            "is_cut_2259": [False] * 6,
            "is_max_duration": [False, False, False, True, False, False],
            "unit": ["seconds"] * 6,
        }
    )
    sd_df.write_parquet(sd_dir / "test_predictions.parquet")
    sd_df.write_csv(sd_dir / "demo_examples.csv")
    _write_json(
        root / ARTIFACT_BY_KEY["duration_metrics"].rel_path,
        {
            "baseline": {"test": {"mae": 2187.0}, "global_median": 719.0},
            "catboost_p50_p90": {
                "test": {
                    "mae": 1871.0,
                    "medae": 720.0,
                    "coverage": 0.378,
                    "improvement_pct": 14.5,
                }
            },
            "test_size": 6,
        },
    )

    # Next station
    ns_dir = root / "data/artifacts/next_station"
    ns_dir.mkdir(parents=True, exist_ok=True)
    ns_df = pl.DataFrame(
        {
            "user_id": ["u1", "u2", "u3"],
            "start_time": [datetime(2014, 11, 2, h, 0) for h in range(3)],
            "next_start_time": [datetime(2014, 11, 2, h, 10) for h in range(3)],
            "current_station_id": [10, 10, 10],
            "next_station_id": [20, 20, 10],
            "is_moved": [True, True, False],
            "history_status": ["warm_user", "unseen_user", "warm_user"],
            "top_k_predictions": [[20, 10], [10, 99], [10, 20]],
            "top_k_scores": [[0.6, 0.4], [0.7, 0.3], [0.8, 0.2]],
            "baseline_markov_top_k": [[10, 20], [10, 20], [10, 20]],
            "hit_at_1": [True, False, True],
            "hit_at_3": [True, False, True],
            "hit_at_5": [True, False, True],
        }
    )
    ns_df.write_parquet(ns_dir / "test_predictions.parquet")
    ns_df.write_parquet(ns_dir / "predictions_sample.parquet")
    nm_payload = dict.fromkeys(
        ARTIFACT_BY_KEY["next_station_metrics"].required_fields, 0.5
    )
    nm_payload["test_valid_pairs"] = 3
    nm_payload["test_in_window_batches"] = 4
    nm_payload["test_n_moved_station"] = 2
    _write_json(root / ARTIFACT_BY_KEY["next_station_metrics"].rel_path, nm_payload)

    # Tower load
    tl_dir = root / "data/artifacts/tower_load"
    tl_dir.mkdir(parents=True, exist_ok=True)
    tl_df = pl.DataFrame(
        {
            "hour_start": [
                datetime(2014, 11, 22, 0, 0) + timedelta(hours=h) for h in range(4)
            ],
            "station_id": [10, 10, 10, 10],
            "target": [0.0, 2.0, 3.0, 0.0],
            "pred": [0.2, 1.8, 2.7, 0.1],
            "baseline_pred": [0.0, 1.0, 2.0, 1.0],
            "is_observed": [False, True, True, False],
            "unit": ["users"] * 4,
            "is_high_activity": [False, True, True, False],
        }
    )
    tl_df.write_parquet(tl_dir / "test_predictions.parquet")
    tl_df.drop("is_high_activity").write_csv(tl_dir / "demo_examples.csv")
    _write_json(
        root / ARTIFACT_BY_KEY["tower_load_metrics"].rel_path,
        {
            "baseline_metrics": {"test": {"mae": 0.457}},
            "model_metrics": {"test": {"mae": 0.310}},
            "improvement_pct": {"test": 32.1},
            "mase": {"test": 0.679},
            "high_activity_metrics": {
                "test": {"mae": 0.901, "n": 2, "improvement_pct": 34.7}
            },
            "p90_threshold_train": 2.0,
            "test_size": 4,
            "stations_count": 1,
            "global_median_train": 0.0,
        },
    )

    # Anomalies (без segment_name для проверки опциональности + 2 строки провала на
    # БС 10 для проверки 1-к-1!)
    a_dir = root / "data/artifacts/anomalies"
    a_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "station_id": [10, 20],
            "latitude": [77.7, 66.6],
            "longitude": [77.7, 66.6],
            "is_valid_shanghai_coord": [True, False],
            "r_local_km": [0.4, None],
            "audit_class": ["normal", "invalid_coord_outside_shanghai"],
        }
    ).write_parquet(a_dir / "station_audit.parquet")
    pl.DataFrame(
        {
            "user_id": ["u1"],
            "channel": ["kinematic"],
            "incident_bin": ["2014-11-22"],
            "start_time": [datetime(2014, 11, 22, 8, 0)],
            "prev_st": [10],
            "station_id": [10],
            "event_kind": ["transition"],
            "score": [900.0],
            "threshold": [771.0],
            "history_status": ["scored"],
            "station_pair_class": ["normal"],
            "is_rollover_window": [0],
            "observed_signals": ["Скачок 900 км/ч"],
            "competing_hypotheses": ["Гипотеза: сдвиг биллинга"],
        }
    ).write_parquet(a_dir / "test_user_incidents.parquet")
    pl.DataFrame(
        {
            "hr_bin": [datetime(2014, 10, 12, 1, 0)],
            "city_starts": [10],
            "city_med": [1000.0],
            "active_silence_share": [0.95],
            "network_regime": ["collector_blackout"],
            "is_collector_blackout": [True],
            "is_blackout_suspect": [False],
        }
    ).write_parquet(a_dir / "val_collective_hourly.parquet")
    pl.DataFrame(
        {
            "hr_bin": [datetime(2014, 11, 22, 1, 0)],
            "city_starts": [950],
            "city_med": [1000.0],
            "active_silence_share": [0.1],
            "network_regime": ["ordinary"],
            "is_collector_blackout": [False],
        }
    ).write_parquet(a_dir / "test_collective_hourly.parquet")
    pl.DataFrame(
        {
            "station_id": [10, 10],
            "hr_bin": [datetime(2014, 11, 22, 18, 0), datetime(2014, 11, 22, 19, 0)],
            "obs_2h": [0, 0],
            "lam_2h": [10.0, 9.0],
            "p_poisson": [1e-5, 2e-5],
            "q_fdr": [0.001, 0.002],
            "neighbor_spillover_z": [3.5, 2.8],
            "has_neighbor_spillover": [True, True],
        }
    ).write_parquet(a_dir / "test_local_outages.parquet")
    am_payload = dict.fromkeys(
        ARTIFACT_BY_KEY["anomalies_metrics"].required_fields, 1.0
    )
    am_payload["val/collective_blackout_true_hours"] = 24
    am_payload["val/collective_blackout_confirmed_hours"] = 22
    am_payload["val/collective_blackout_suspect_hours"] = 1
    am_payload["val/collective_blackout_false_positive_hours"] = 0
    am_payload["test/user_incidents_total_5ch"] = 1
    am_payload["test/collective_local_outages_total"] = 2
    am_payload["test/collective_local_outages_with_spillover"] = 2
    _write_json(root / ARTIFACT_BY_KEY["anomalies_metrics"].rel_path, am_payload)

    # Downtime (2 episodes on station 10: 1 strict hero + 1 right-censored None)
    dt_dir = root / "data/artifacts/downtime"
    dt_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "episode_id": ["10:1", "10:2"],
            "station_id": [10, 10],
            "station_group": ["Активные", "Активные"],
            "silence_start": [
                datetime(2014, 11, 22, 0, 15),
                datetime(2014, 11, 30, 20, 0),
            ],
            "threshold_p90": [120.0, 120.0],
            "threshold_p95": [165.0, 165.0],
            "alerted": [True, False],
            "reached_confirmed_alert": [True, False],
            "first_signal_time": [datetime(2014, 11, 22, 1, 15), None],
            "first_signal_elapsed_min": [60, None],
            "first_signal_level": ["watch", "none"],
            "predicted_remaining_at_signal": [120.0, None],
            "b2_at_signal": [30.0, None],
            "is_carried_over": [False, False],
            "signaled_before_p90": [True, False],
            "signaled_strictly_before_p90": [True, False],
            "neighbor_context_status": ["ok", "no_signal"],
            "neighbor_active_share": [0.6, None],
            "neighbor_expected_hour_share": [0.4, None],
            "neighbors_silent_count": [2, None],
            "city_active_ratio_vs_hour": [0.95, None],
            "context_hypothesis": [
                "local_silence_neighbors_active_hypothesis",
                "no_signal",
            ],
            "ep_observed_end": [
                datetime(2014, 11, 22, 7, 0),
                datetime(2014, 11, 30, 21, 0),
            ],
            "ep_observed_duration_min": [405.0, 60.0],
            "ep_complete": [True, False],
            "is_anomalous_prolonged": [True, None],
        }
    ).write_parquet(dt_dir / "test_early_warning_signals.parquet")
    pl.DataFrame(
        {
            "episode_id": ["10:1", "10:1", "10:1"],
            "station_id": [10, 10, 10],
            "prediction_time": [
                datetime(2014, 11, 22, 0, 30),
                datetime(2014, 11, 22, 1, 15),
                datetime(2014, 11, 22, 4, 15),
            ],
            "elapsed_min": [15, 60, 240],
            "predicted_remaining_min": [60.0, 120.0, 90.0],
            "B2": [15.0, 30.0, 210.0],
            "threshold_p90": [120.0, 120.0, 120.0],
            "threshold_p95": [165.0, 165.0, 165.0],
            "anomaly_p90": [False, False, True],
            "remaining_duration_min": [390, 345, 165],
            "regression_target_known": [True, True, True],
        }
    ).write_parquet(dt_dir / "test_model_predictions.parquet")
    dm_payload = dict.fromkeys(ARTIFACT_BY_KEY["downtime_metrics"].required_fields, 0.5)
    dm_payload["test/all/catboost_v1/mae_min"] = 476.0
    dm_payload["test/all/B2/mae_min"] = 516.0
    dm_payload["test/station_group/active/catboost_v1/mae_min"] = 124.0
    dm_payload["test/station_group/active/B2/mae_min"] = 129.0
    dm_payload["test/in_split/early_warning/catboost_two_tier/alerts_per_day"] = 1178.0
    dm_payload[
        "test/in_split/early_warning/catboost_two_tier/median_advance_before_p90_min"
    ] = 105.0
    _write_json(root / ARTIFACT_BY_KEY["downtime_metrics"].rel_path, dm_payload)


def test_registry_has_25_specs_and_all_ok_on_full_fixture(tmp_path: Path) -> None:
    assert len(ARTIFACT_SPECS) == 25
    _build_full_fixture_repo(tmp_path)
    statuses = inspect_artifacts(tmp_path)
    assert all(s.is_ok for s in statuses.values())


def test_missing_schema_mismatch_empty_unreadable_and_row_count_mismatch(
    tmp_path: Path,
) -> None:
    # 1. Missing everything -> explicit producer hints, no crashes
    empty_statuses = inspect_artifacts(tmp_path)
    assert all(s.state == "missing" for s in empty_statuses.values())
    hints = missing_task_instructions(empty_statuses, ("stations", "tower_load_test"))
    assert len(hints) == 2
    assert "telecom_ml.etl" in hints[0]
    assert "006_tower_load.ipynb" in hints[1]

    # 2. Full fixture + deliberate corruptions
    _build_full_fixture_repo(tmp_path)

    # Legacy duration schema (forecast_time / model_pred_sec) -> schema_mismatch
    pl.DataFrame(
        {"forecast_time": [datetime(2014, 11, 1)], "model_pred_sec": [100.0]}
    ).write_parquet(tmp_path / ARTIFACT_BY_KEY["duration_test"].rel_path)
    # Empty CSV -> empty
    (tmp_path / ARTIFACT_BY_KEY["tower_load_demo"].rel_path).write_text(
        "station_id,hour_start,target,pred,baseline_pred,is_observed,unit\n",
        encoding="utf-8",
    )
    # Corrupt JSON -> unreadable
    (tmp_path / ARTIFACT_BY_KEY["etl_report"].rel_path).write_text(
        "{not valid json", encoding="utf-8"
    )
    # Row count mismatch for tower_load (metrics=999 vs parquet=4) -> invalid_values
    tm_path = tmp_path / ARTIFACT_BY_KEY["tower_load_metrics"].rel_path
    tm = json.loads(tm_path.read_text(encoding="utf-8"))
    tm["test_size"] = 999
    _write_json(tm_path, tm)

    st2 = inspect_artifacts(tmp_path)
    assert st2["duration_test"].state == "schema_mismatch"
    assert st2["tower_load_demo"].state == "empty"
    assert st2["etl_report"].state == "unreadable"
    assert st2["tower_load_test"].state == "invalid_values"


def test_station_map_excludes_neg1_ignores_spoofed_coords_and_keeps_1_to_1(
    tmp_path: Path,
) -> None:
    _build_full_fixture_repo(tmp_path)
    statuses = inspect_artifacts(tmp_path)
    frame = prepare_station_map_frame(tmp_path, statuses)

    # 1-к-1 кардинальность сохранена несмотря на 2 строки в outages и 2 в ew_signals!
    assert frame.height == 3

    r_neg1 = frame.filter(pl.col("station_id") == -1).row(0, named=True)
    assert r_neg1["coord_class"] == "unknown_station"
    assert r_neg1["is_plottable"] is False
    assert r_neg1["map_lat"] is None

    # Подменённые (99.99, 88.88) из tower_dominant_clusters и (77.7, 66.6) из
    # station_audit отброшены!
    r10 = frame.filter(pl.col("station_id") == 10).row(0, named=True)
    assert r10["coord_class"] == "valid_shanghai"
    assert r10["map_lat"] == pytest.approx(31.23)
    assert r10["coord_origin"] == DataOrigin.FACT.value
    assert r10["nov_outage_hours"] == 2
    assert r10["nov_ew_signals"] == 1

    r20 = frame.filter(pl.col("station_id") == 20).row(0, named=True)
    assert r20["coord_class"] == "imputed_estimate"
    assert r20["map_lat"] == pytest.approx(31.25)
    assert r20["raw_lat"] == pytest.approx(22.50)
    assert r20["coord_origin"] == DataOrigin.HYPOTHESIS.value


def test_selectors_optional_segment_and_right_censor_label(tmp_path: Path) -> None:
    _build_full_fixture_repo(tmp_path)
    statuses = inspect_artifacts(tmp_path)
    cfg = load_demo_config(tmp_path)

    bz = compute_blind_zone_counters(tmp_path, statuses)
    assert bz["nov_test_717h_neg1"] == 1
    assert bz["nov_test_717h_neg1_share"] == pytest.approx(0.5)

    dur = select_duration_examples(tmp_path, seed=cfg.seed)
    assert dur.height == 6
    assert "baseline_pred" in dur.columns

    ns = select_next_station_examples(tmp_path, seed=cfg.seed)
    assert ns.height >= 2

    # Пустые стратифицированные корзины возвращают fallback-строку с полной схемой
    sparse_dir = tmp_path / "sparse"
    _build_full_fixture_repo(sparse_dir)
    pl.DataFrame(
        {
            "start_time": [datetime(2014, 11, 2, 12, 0)],
            "user_id": ["u_edge"],
            "station_id": [10],
            "duration_sec": [200],
            "baseline_pred": [500.0],
            "pred_p50": [210.0],
            "pred_p90": [600.0],
            "is_cut_0659": [False],
            "is_cut_2259": [False],
            "is_max_duration": [False],
            "unit": ["seconds"],
        }
    ).write_parquet(sparse_dir / ARTIFACT_BY_KEY["duration_test"].rel_path)
    pl.DataFrame(
        {
            "user_id": ["u_edge"],
            "start_time": [datetime(2014, 11, 2, 12, 0)],
            "next_start_time": [datetime(2014, 11, 2, 12, 5)],
            "current_station_id": [10],
            "next_station_id": [10],
            "is_moved": [False],
            "history_status": ["warm_user"],
            "top_k_predictions": [[20, 10]],
            "top_k_scores": [[0.6, 0.4]],
            "baseline_markov_top_k": [[10, 20]],
            "hit_at_1": [False],
            "hit_at_3": [True],
            "hit_at_5": [True],
        }
    ).write_parquet(sparse_dir / ARTIFACT_BY_KEY["next_station_test"].rel_path)
    dur_fb = select_duration_examples(sparse_dir, seed=cfg.seed)
    ns_fb = select_next_station_examples(sparse_dir, seed=cfg.seed)
    assert dur_fb.height == 1
    assert "case_label" in dur_fb.columns
    assert ns_fb.height == 1
    assert "case_label" in ns_fb.columns

    empty_win, empty_stat = load_tower_load_window(
        tmp_path, 999999, datetime(2014, 11, 22, 0, 0), datetime(2014, 11, 23, 0, 0)
    )
    assert empty_win.is_empty()
    assert empty_stat["station_hours"] == 0.0

    tl_win, tl_stat = load_tower_load_window(
        tmp_path, 10, datetime(2014, 11, 22, 0, 0), datetime(2014, 11, 23, 0, 0)
    )
    assert tl_win.height == 4
    assert tl_stat["station_zero_share"] == pytest.approx(0.5)

    # Опциональная segment_name безопасно добавлена при её отсутствии в parquet
    inc = load_anomaly_user_incidents(tmp_path)
    assert "segment_name" in inc.columns
    assert "003" in inc["segment_name"].item()

    hero = select_hero_downtime_episode(tmp_path, cfg, valid_station_ids={10})
    assert hero is not None
    assert hero["episode_id"] == "10:1"
    traj = load_downtime_episode_trajectory(tmp_path, "10:1")
    assert traj["expected_total_catboost_min"].to_list() == pytest.approx(
        [75.0, 180.0, 330.0]
    )
    assert traj["is_reactive_alert_tick"].to_list() == [False, False, True]

    assert "цензурировано" in format_downtime_ground_truth_label(None).lower()
    assert format_duration_human(45) == "45 с"
    assert format_duration_human(750) == "12 мин 30 с"
    assert format_duration_human(6000) == "1 ч 40 мин"
    assert ORIGIN_LABELS[DataOrigin.FACT] == "Факт (измерено в журнале)"

    st_tbl = artifact_status_table(statuses)
    assert "stage" in st_tbl.columns
    assert st_tbl.height == 25

    contrast = load_station_contrast_window(
        tmp_path,
        statuses,
        10,
        datetime(2014, 11, 22, 0, 0),
        datetime(2014, 11, 23, 0, 0),
    )
    assert contrast["tower_load"].height == 4
    assert contrast["local_outages"].height == 2
    assert contrast["downtime_episodes"].height == 1


def test_no_issue_hashtags_or_robot_jargon_in_demo_and_notebook() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    demo_src = (repo_root / "src" / "telecom_ml" / "demo.py").read_text(
        encoding="utf-8"
    )
    issue_ref_re = re.compile(r"(?<![0-9A-Fa-f\"'])#\d{1,2}\b")
    forbidden_phrases = (
        "[Факт журнала]",
        "[Гипотеза",
        "Готовность входов",
        "мост популяций",
        "Issue ",
    )

    assert issue_ref_re.search(demo_src) is None
    for phrase in forbidden_phrases:
        assert phrase not in demo_src

    nb_path = repo_root / "notebooks" / "009_demo_showcase.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb.get("cells", [])) >= 10

    for cell in nb["cells"]:
        src_text = "".join(cell.get("source", []))
        for phrase in forbidden_phrases:
            assert phrase not in src_text
        if cell.get("cell_type") == "markdown":
            assert issue_ref_re.search(src_text) is None
        for out in cell.get("outputs", []):
            chunks: list[str] = []
            if "text" in out:
                txt = out["text"]
                chunks.append("".join(txt) if isinstance(txt, list) else str(txt))
            data = out.get("data", {})
            if isinstance(data, dict):
                for mime in ("text/plain", "text/html"):
                    if mime in data:
                        val = data[mime]
                        chunks.append(
                            "".join(val) if isinstance(val, list) else str(val)
                        )
            joined = "\n".join(chunks)
            assert issue_ref_re.search(joined) is None
            for phrase in forbidden_phrases:
                assert phrase not in joined
