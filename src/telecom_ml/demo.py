"""Единое ядро витрины сценариев (Issue #11) для ноутбука 009 и Streamlit.

Модуль не читает файлы с диска при импорте и не переобучает модели:
он проверяет наличие и схемы готовых таблиц/отчётов #4–#10, явно различает
источники данных (факт, прогноз ML, бейзлайн, сигнал детектора, гипотеза,
синтетика) и строит согласованные выборки без подмены отсутствующих данных.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import polars as pl
import yaml

type ArtifactState = Literal[
    "ok",
    "missing",
    "schema_mismatch",
    "empty",
    "unreadable",
    "invalid_values",
]


class DataOrigin(StrEnum):
    """Строгое разделение происхождения данных в таблицах, графиках и UI."""

    FACT = "fact"
    MODEL_FORECAST = "model_forecast"
    BASELINE_FORECAST = "baseline_forecast"
    DETECTOR_SIGNAL = "detector_signal"
    HYPOTHESIS = "hypothesis"
    SYNTHETIC = "synthetic"

    @property
    def badge(self) -> str:
        return ORIGIN_BADGES[self]


ORIGIN_BADGES: dict[DataOrigin, str] = {
    DataOrigin.FACT: "[Факт журнала]",
    DataOrigin.MODEL_FORECAST: "[Прогноз ML]",
    DataOrigin.BASELINE_FORECAST: "[Бейзлайн]",
    DataOrigin.DETECTOR_SIGNAL: "[Сигнал детектора]",
    DataOrigin.HYPOTHESIS: "[Гипотеза — не подтверждённая авария]",
    DataOrigin.SYNTHETIC: "[Синтетический стресс-тест]",
}


@dataclass(frozen=True)
class ArtifactSpec:
    """Декларативное описание одного входного артефакта или отчёта витрины."""

    key: str
    task_id: str
    task_title: str
    rel_path: str
    fmt: Literal["parquet", "csv", "json"]
    required_fields: tuple[str, ...]
    period_label: str
    unit_label: str
    producer_hint: str
    optional: bool = False
    nested_json_keys: bool = False


@dataclass(frozen=True)
class ArtifactStatus:
    """Результат проверки одного входного файла витрины."""

    spec: ArtifactSpec
    state: ArtifactState
    row_count: int | None
    message: str
    missing_fields: tuple[str, ...] = ()

    @property
    def is_ok(self) -> bool:
        return self.state == "ok"


@dataclass(frozen=True)
class DemoConfig:
    """Параметры витрины из секции `demo:` в `configs/params.yaml`."""

    figures_dir: Path
    seed: int
    tower_load_hero_station_id: int
    tower_load_window_start: datetime
    tower_load_window_end: datetime
    coherent_agreement_station_id: int
    coherent_agreement_date: str
    coherent_counterexample_station_id: int
    coherent_counterexample_date: str
    downtime_preferred_stations: tuple[int, ...]
    downtime_preferred_episode_id: str


ARTIFACT_SPECS: tuple[ArtifactSpec, ...] = (
    # --- Общие входы (3) ---
    ArtifactSpec(
        key="stations",
        task_id="common",
        task_title="Справочник базовых станций",
        rel_path="data/processed/stations.parquet",
        fmt="parquet",
        required_fields=(
            "station_id",
            "latitude",
            "longitude",
            "is_valid_shanghai_coord",
            "imputed_lat",
            "imputed_lon",
            "imputation_neighbors",
        ),
        period_label="2014-06-01 .. 2014-12-01 (6 мес.)",
        unit_label="градусы WGS84 / число соседей",
        producer_hint="python -m telecom_ml.etl",
    ),
    ArtifactSpec(
        key="sessions_index",
        task_id="common",
        task_title="Очищенный журнал сессий (для точного счётчика -1 в Test)",
        rel_path="data/processed/sessions.parquet",
        fmt="parquet",
        required_fields=("start_time", "end_time", "station_id", "user_id"),
        period_label="2014-06-01 .. 2014-12-01 (6 мес.)",
        unit_label="сессии",
        producer_hint="python -m telecom_ml.etl",
        optional=True,
    ),
    ArtifactSpec(
        key="etl_report",
        task_id="#4",
        task_title="Отчёт ETL и качества данных",
        rel_path="reports/etl_report.json",
        fmt="json",
        required_fields=(
            "output_rows",
            "unknown_station_rows",
            "known_stations",
            "invalid_shanghai_stations",
            "blackout_rows",
            "right_censored_window_rows",
        ),
        period_label="2014-06-01 .. 2014-12-01 (6 мес.)",
        unit_label="сессии / станции",
        producer_hint="python -m telecom_ml.etl",
    ),
    # --- #8 Кластеризация абонентов (4) ---
    ArtifactSpec(
        key="clustering_profiles",
        task_id="#8",
        task_title="Профили сегментов абонентов",
        rel_path="data/artifacts/clustering/cluster_profiles.parquet",
        fmt="parquet",
        required_fields=(
            "cluster_id",
            "segment_name",
            "user_months",
            "share",
            "radius_of_gyration_km",
            "top1_station_share",
            "work_offwork_km",
            "night_online_share",
            "med_online_min_day",
        ),
        period_label="Train: 2014-06-01 .. 2014-10-01 (user-months)",
        unit_label="доля / км / мин/день",
        producer_hint="notebooks/003_user_clustering.ipynb",
    ),
    ArtifactSpec(
        key="clustering_users",
        task_id="#8",
        task_title="Разметка абонентов по сегментам",
        rel_path="data/artifacts/clustering/user_clusters.parquet",
        fmt="parquet",
        required_fields=("user_id", "cluster_id", "confidence_tier", "segment_name"),
        period_label="Train: 2014-06-01 .. 2014-10-01",
        unit_label="абоненты",
        producer_hint="notebooks/003_user_clustering.ipynb",
    ),
    ArtifactSpec(
        key="clustering_towers",
        task_id="#8",
        task_title="Доминирующий сегмент на базовых станциях",
        rel_path="data/artifacts/clustering/tower_dominant_clusters.parquet",
        fmt="parquet",
        required_fields=(
            "station_id",
            "dominant_cluster_id",
            "dominant_segment_name",
            "dominant_share",
            "total_clustered_sessions",
        ),
        period_label="Train: 2014-06-01 .. 2014-10-01 (high-confidence)",
        unit_label="доля сессий",
        producer_hint="notebooks/003_user_clustering.ipynb",
    ),
    ArtifactSpec(
        key="clustering_metrics",
        task_id="#8",
        task_title="Метрики кластеризации",
        rel_path="reports/clustering_metrics.json",
        fmt="json",
        required_fields=(
            "n_train_users",
            "n_high_confidence_users",
            "n_provisional_users",
            "n_unlocated_users",
            "n_train_user_months_core",
            "selected_k",
            "silhouette",
            "bootstrap_ari",
            "val_sep_oct_ari",
            "val_sep_oct_common_users",
            "test_oct_nov_ari",
            "test_oct_nov_common_users",
            "test_train_nov_ari",
            "test_train_nov_common_users",
        ),
        period_label="Train / Val (Oct) / Test (Nov)",
        unit_label="ARI / Silhouette",
        producer_hint="notebooks/003_user_clustering.ipynb",
    ),
    # --- #5 Длительность сессии (3) ---
    ArtifactSpec(
        key="duration_demo",
        task_id="#5",
        task_title="Примеры прогноза длительности сессии",
        rel_path="data/artifacts/session_duration/demo_examples.csv",
        fmt="csv",
        required_fields=(
            "user_id",
            "start_time",
            "station_id",
            "duration_sec",
            "baseline_pred",
            "pred_p50",
            "pred_p90",
            "is_cut_0659",
            "is_cut_2259",
            "is_max_duration",
            "unit",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00",
        unit_label="секунды",
        producer_hint="notebooks/004_duration_sec.ipynb (запуск из корня репы)",
    ),
    ArtifactSpec(
        key="duration_test",
        task_id="#5",
        task_title="Прогнозы длительности сессии (Test)",
        rel_path="data/artifacts/session_duration/test_predictions.parquet",
        fmt="parquet",
        required_fields=(
            "start_time",
            "user_id",
            "station_id",
            "duration_sec",
            "baseline_pred",
            "pred_p50",
            "pred_p90",
            "is_cut_0659",
            "is_cut_2259",
            "is_max_duration",
            "unit",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00",
        unit_label="секунды",
        producer_hint="notebooks/004_duration_sec.ipynb (запуск из корня репы)",
    ),
    ArtifactSpec(
        key="duration_metrics",
        task_id="#5",
        task_title="Метрики прогноза длительности",
        rel_path="reports/session_duration_metrics.json",
        fmt="json",
        required_fields=(
            "baseline.test.mae",
            "baseline.global_median",
            "catboost_p50_p90.test.mae",
            "catboost_p50_p90.test.medae",
            "catboost_p50_p90.test.coverage",
            "catboost_p50_p90.test.improvement_pct",
            "test_size",
        ),
        period_label="Val (Oct) / Test (Nov до 21:00)",
        unit_label="секунды / %",
        producer_hint="notebooks/004_duration_sec.ipynb",
        nested_json_keys=True,
    ),
    # --- #6 Следующая базовая станция (3) ---
    ArtifactSpec(
        key="next_station_sample",
        task_id="#6",
        task_title="Выборка прогнозов следующей БС",
        rel_path="data/artifacts/next_station/predictions_sample.parquet",
        fmt="parquet",
        required_fields=(
            "user_id",
            "start_time",
            "next_start_time",
            "current_station_id",
            "next_station_id",
            "is_moved",
            "history_status",
            "top_k_predictions",
            "top_k_scores",
            "baseline_markov_top_k",
            "hit_at_1",
            "hit_at_3",
            "hit_at_5",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00 (стратиф. выборка)",
        unit_label="ID станции / Hit@K",
        producer_hint="notebooks/005_next_station.ipynb",
    ),
    ArtifactSpec(
        key="next_station_test",
        task_id="#6",
        task_title="Полные прогнозы следующей БС (Test)",
        rel_path="data/artifacts/next_station/test_predictions.parquet",
        fmt="parquet",
        required_fields=(
            "user_id",
            "start_time",
            "next_start_time",
            "current_station_id",
            "next_station_id",
            "is_moved",
            "history_status",
            "top_k_predictions",
            "top_k_scores",
            "baseline_markov_top_k",
            "hit_at_1",
            "hit_at_3",
            "hit_at_5",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00",
        unit_label="ID станции / Hit@K",
        producer_hint="notebooks/005_next_station.ipynb",
    ),
    ArtifactSpec(
        key="next_station_metrics",
        task_id="#6",
        task_title="Метрики прогноза следующей БС",
        rel_path="reports/next_station_metrics.json",
        fmt="json",
        required_fields=(
            "test_valid_pairs",
            "test_in_window_batches",
            "test_excluded_batch_share",
            "test_n_moved_station",
            "test_stay_same_all_hit_rate_at_1",
            "test_stay_same_all_hit_rate_at_3",
            "test_stay_same_all_hit_rate_at_5",
            "test_stay_same_moved_station_hit_rate_at_1",
            "test_stay_same_moved_station_hit_rate_at_3",
            "test_stay_same_moved_station_hit_rate_at_5",
            "test_global_markov_all_hit_rate_at_1",
            "test_global_markov_all_hit_rate_at_3",
            "test_global_markov_all_hit_rate_at_5",
            "test_global_markov_moved_station_hit_rate_at_1",
            "test_global_markov_moved_station_hit_rate_at_3",
            "test_global_markov_moved_station_hit_rate_at_5",
            "test_pers_eb_markov_all_hit_rate_at_1",
            "test_pers_eb_markov_all_hit_rate_at_3",
            "test_pers_eb_markov_all_hit_rate_at_5",
            "test_pers_eb_markov_moved_station_hit_rate_at_1",
            "test_pers_eb_markov_moved_station_hit_rate_at_3",
            "test_pers_eb_markov_moved_station_hit_rate_at_5",
            "test_catboost_reranker_all_hit_rate_at_1",
            "test_catboost_reranker_all_hit_rate_at_3",
            "test_catboost_reranker_all_hit_rate_at_5",
            "test_catboost_reranker_moved_station_hit_rate_at_1",
            "test_catboost_reranker_moved_station_hit_rate_at_3",
            "test_catboost_reranker_moved_station_hit_rate_at_5",
            "test_catboost_reranker_unseen_user_hit_rate_at_1",
            "test_catboost_reranker_unseen_transition_hit_rate_at_1",
        ),
        period_label="Val (Oct) / Test (Nov до 21:00)",
        unit_label="Hit Rate @1/@3/@5",
        producer_hint="notebooks/005_next_station.ipynb",
    ),
    # --- #7 Загруженность базовых станций (3) ---
    ArtifactSpec(
        key="tower_load_test",
        task_id="#7",
        task_title="Почасовой прогноз загруженности БС (Test)",
        rel_path="data/artifacts/tower_load/test_predictions.parquet",
        fmt="parquet",
        required_fields=(
            "hour_start",
            "station_id",
            "target",
            "pred",
            "baseline_pred",
            "is_observed",
            "unit",
            "is_high_activity",
        ),
        period_label="Test: 2014-11-01 00:00 .. 2014-11-30 20:00 (717 ч)",
        unit_label="уник. абонентов/час",
        producer_hint="notebooks/006_tower_load.ipynb",
    ),
    ArtifactSpec(
        key="tower_load_demo",
        task_id="#7",
        task_title="Примеры прогноза загруженности БС",
        rel_path="data/artifacts/tower_load/demo_examples.csv",
        fmt="csv",
        required_fields=(
            "station_id",
            "hour_start",
            "target",
            "pred",
            "baseline_pred",
            "is_observed",
            "unit",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 20:00",
        unit_label="уник. абонентов/час",
        producer_hint="notebooks/006_tower_load.ipynb",
    ),
    ArtifactSpec(
        key="tower_load_metrics",
        task_id="#7",
        task_title="Метрики загруженности БС",
        rel_path="reports/tower_load_metrics.json",
        fmt="json",
        required_fields=(
            "baseline_metrics.test.mae",
            "model_metrics.test.mae",
            "improvement_pct.test",
            "mase.test",
            "high_activity_metrics.test.mae",
            "high_activity_metrics.test.n",
            "high_activity_metrics.test.improvement_pct",
            "p90_threshold_train",
            "test_size",
            "stations_count",
            "global_median_train",
        ),
        period_label="Val (Oct) / Test (Nov 717 ч)",
        unit_label="уник. абонентов/час",
        producer_hint="notebooks/006_tower_load.ipynb",
        nested_json_keys=True,
    ),
    # --- #9 Аномалии и коллективный слой (6) ---
    ArtifactSpec(
        key="anomalies_audit",
        task_id="#9",
        task_title="Аудит справочника БС (охват и быстрые пары)",
        rel_path="data/artifacts/anomalies/station_audit.parquet",
        fmt="parquet",
        required_fields=(
            "station_id",
            "is_valid_shanghai_coord",
            "r_local_km",
            "audit_class",
        ),
        period_label="Обучающее окно до 2014-11-01",
        unit_label="км / класс аудита",
        producer_hint="notebooks/007_anomalies.ipynb",
    ),
    ArtifactSpec(
        key="anomalies_user_test",
        task_id="#9",
        task_title="Сигналы аномалий передвижений (Test)",
        rel_path="data/artifacts/anomalies/test_user_incidents.parquet",
        fmt="parquet",
        required_fields=(
            "user_id",
            "channel",
            "incident_bin",
            "start_time",
            "prev_st",
            "station_id",
            "event_kind",
            "score",
            "threshold",
            "history_status",
            "station_pair_class",
            "is_rollover_window",
            "observed_signals",
            "competing_hypotheses",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00",
        unit_label="инциденты (абонент × канал × день)",
        producer_hint=(
            "notebooks/007_anomalies.ipynb "
            "(для обогащения segment_name сначала выполните 003_user_clustering.ipynb)"
        ),
    ),
    ArtifactSpec(
        key="anomalies_collective_val",
        task_id="#9",
        task_title="Коллективный часовой слой (Validation, включая blackout)",
        rel_path="data/artifacts/anomalies/val_collective_hourly.parquet",
        fmt="parquet",
        required_fields=(
            "hr_bin",
            "city_starts",
            "city_med",
            "active_silence_share",
            "network_regime",
            "is_collector_blackout",
            "is_blackout_suspect",
        ),
        period_label="Validation: 2014-10-01 .. 2014-11-01 (744 ч)",
        unit_label="старты/час / доля молчащих БС",
        producer_hint="notebooks/007_anomalies.ipynb",
    ),
    ArtifactSpec(
        key="anomalies_collective_test",
        task_id="#9",
        task_title="Коллективный часовой слой (Test)",
        rel_path="data/artifacts/anomalies/test_collective_hourly.parquet",
        fmt="parquet",
        required_fields=(
            "hr_bin",
            "city_starts",
            "city_med",
            "active_silence_share",
            "network_regime",
            "is_collector_blackout",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00 (717 ч)",
        unit_label="старты/час / доля молчащих БС",
        producer_hint="notebooks/007_anomalies.ipynb",
    ),
    ArtifactSpec(
        key="anomalies_outages_test",
        task_id="#9",
        task_title="Локальные провалы трафика БС (Test)",
        rel_path="data/artifacts/anomalies/test_local_outages.parquet",
        fmt="parquet",
        required_fields=(
            "station_id",
            "hr_bin",
            "obs_2h",
            "lam_2h",
            "p_poisson",
            "q_fdr",
            "neighbor_spillover_z",
            "has_neighbor_spillover",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00 (окно [H-1h, H+1h))",
        unit_label="старты за 2 ч / z-score соседей",
        producer_hint="notebooks/007_anomalies.ipynb",
    ),
    ArtifactSpec(
        key="anomalies_metrics",
        task_id="#9",
        task_title="Метрики поиска аномалий и стресс-тестов",
        rel_path="reports/anomalies_metrics.json",
        fmt="json",
        required_fields=(
            "val/collective_blackout_true_hours",
            "val/collective_blackout_confirmed_hours",
            "val/collective_blackout_suspect_hours",
            "val/collective_blackout_false_positive_hours",
            "val/collective_local_outages_in_blackout",
            "test/user_incidents_total_5ch",
            "test/collective_local_outages_total",
            "test/collective_local_outages_with_spillover",
            "test/collective_blackout_alert_hours",
            "synthetic/s1_low_2_6_nn_spill100_drop100_recall",
            "synthetic/s1_med_8_12_nn_spill100_drop100_recall",
            "synthetic/s1_high_12p_nn_spill100_drop100_recall",
            "synthetic/s2_foreign_route_2h_spatial_route_recall",
            "synthetic/s3_night_shift_uncond_temporal_context_recall",
            "synthetic/s4_pingpong_ab_oscillation_recall",
            "synthetic/s5_weekend_k3_max_5ch_fpr",
            "synthetic/s6a_kinematic_jump_kinematic_recall",
            "synthetic/s6b_active_overlap_overlap_recall",
        ),
        period_label="Val (Oct) / Test (Nov) / Синтетика S1–S6b",
        unit_label="инциденты / recall / FPR",
        producer_hint="notebooks/007_anomalies.ipynb",
    ),
    # --- #10 Тишина БС и Early Warning (3) ---
    ArtifactSpec(
        key="downtime_ew_test",
        task_id="#10",
        task_title="Сигналы раннего оповещения о тишине БС (Test)",
        rel_path="data/artifacts/downtime/test_early_warning_signals.parquet",
        fmt="parquet",
        required_fields=(
            "episode_id",
            "station_id",
            "station_group",
            "silence_start",
            "threshold_p90",
            "threshold_p95",
            "alerted",
            "reached_confirmed_alert",
            "first_signal_time",
            "first_signal_elapsed_min",
            "first_signal_level",
            "predicted_remaining_at_signal",
            "b2_at_signal",
            "is_carried_over",
            "signaled_before_p90",
            "signaled_strictly_before_p90",
            "neighbor_context_status",
            "neighbor_active_share",
            "neighbor_expected_hour_share",
            "neighbors_silent_count",
            "city_active_ratio_vs_hour",
            "context_hypothesis",
            "ep_observed_end",
            "ep_observed_duration_min",
            "ep_complete",
            "is_anomalous_prolonged",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00",
        unit_label="минуты / эпизоды",
        producer_hint=(
            "notebooks/008_downtime_prediction.ipynb → "
            "python scripts/run_downtime_test.py → "
            "notebooks/008b_downtime_early_warning.ipynb"
        ),
    ),
    ArtifactSpec(
        key="downtime_pred_test",
        task_id="#10",
        task_title="Дискретные прогнозы остатка тишины БС (Test)",
        rel_path="data/artifacts/downtime/test_model_predictions.parquet",
        fmt="parquet",
        required_fields=(
            "episode_id",
            "station_id",
            "prediction_time",
            "elapsed_min",
            "predicted_remaining_min",
            "B2",
            "threshold_p90",
            "threshold_p95",
            "anomaly_p90",
            "remaining_duration_min",
            "regression_target_known",
        ),
        period_label="Test: 2014-11-01 .. 2014-11-30 21:00 (тики 15..1440+ мин)",
        unit_label="минуты",
        producer_hint=(
            "notebooks/008_downtime_prediction.ipynb → "
            "python scripts/run_downtime_test.py "
            "(если на диске старый несовместимый файл, предварительно "
            "перенесите/удалите "
            "его, так как скрипт не перезаписывает отличающиеся таблицы)"
        ),
    ),
    ArtifactSpec(
        key="downtime_metrics",
        task_id="#10",
        task_title="Метрики прогноза тишины и Early Warning",
        rel_path="reports/downtime_metrics.json",
        fmt="json",
        required_fields=(
            "test/all/B2/mae_min",
            "test/all/catboost_v1/mae_min",
            "test/station_group/active/B2/mae_min",
            "test/station_group/active/catboost_v1/mae_min",
            "test/in_split/early_warning/km_reactive/f1",
            "test/in_split/early_warning/km_reactive/precision",
            "test/in_split/early_warning/km_reactive/recall",
            "test/in_split/early_warning/km_reactive/watch_early_recall",
            "test/in_split/early_warning/km_reactive/watch_strictly_before_p90_recall",
            "test/in_split/early_warning/b2_two_tier/f1",
            "test/in_split/early_warning/b2_two_tier/watch_precision",
            "test/in_split/early_warning/b2_two_tier/watch_early_recall",
            "test/in_split/early_warning/b2_two_tier/watch_strictly_before_p90_recall",
            "test/in_split/early_warning/catboost_two_tier/n_episodes",
            "test/in_split/early_warning/catboost_two_tier/n_known_episodes",
            "test/in_split/early_warning/catboost_two_tier/f1",
            "test/in_split/early_warning/catboost_two_tier/precision",
            "test/in_split/early_warning/catboost_two_tier/recall",
            "test/in_split/early_warning/catboost_two_tier/watch_precision",
            "test/in_split/early_warning/catboost_two_tier/watch_early_recall",
            "test/in_split/early_warning/catboost_two_tier/watch_strictly_before_p90_recall",
            "test/in_split/early_warning/catboost_two_tier/watch_f1",
            "test/in_split/early_warning/catboost_two_tier/alerts_per_day",
            "test/in_split/early_warning/catboost_two_tier/median_advance_before_p90_min",
            "test/in_split/early_warning/catboost_two_tier/median_lead_to_end_complete_min",
        ),
        period_label="Val (Oct) / Test (Nov до 21:00)",
        unit_label="минуты / F1 / Precision / Recall",
        producer_hint=(
            "notebooks/008_downtime_prediction.ipynb + "
            "008b_downtime_early_warning.ipynb"
        ),
    ),
)

ARTIFACT_BY_KEY: dict[str, ArtifactSpec] = {s.key: s for s in ARTIFACT_SPECS}


def find_repo_root(start: Path | None = None) -> Path:
    """Определяет корень репозитория по `configs/params.yaml`."""
    base = (start or Path.cwd()).resolve()
    for candidate in (base, *base.parents):
        if (candidate / "configs" / "params.yaml").is_file():
            return candidate
    return base


def load_demo_config(root: Path) -> DemoConfig:
    """Читает секцию `demo:` из `configs/params.yaml` с дефолтами."""
    cfg_path = root / "configs" / "params.yaml"
    doc: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            doc = loaded
    raw = doc.get("demo", {}) if isinstance(doc.get("demo"), dict) else {}
    pref_raw = raw.get("downtime_preferred_stations", [2743, 2473, 2543, 803])
    pref = (
        tuple(int(x) for x in pref_raw) if isinstance(pref_raw, list) else (2743, 2473)
    )
    return DemoConfig(
        figures_dir=Path(str(raw.get("figures_dir", "reports/figures/demo"))),
        seed=int(raw.get("seed", 42)),
        tower_load_hero_station_id=int(raw.get("tower_load_hero_station_id", 909)),
        tower_load_window_start=datetime.fromisoformat(
            str(raw.get("tower_load_window_start", "2014-11-22T00:00:00"))
        ),
        tower_load_window_end=datetime.fromisoformat(
            str(raw.get("tower_load_window_end", "2014-11-29T00:00:00"))
        ),
        coherent_agreement_station_id=int(
            raw.get("coherent_agreement_station_id", 909)
        ),
        coherent_agreement_date=str(raw.get("coherent_agreement_date", "2014-11-25")),
        coherent_counterexample_station_id=int(
            raw.get("coherent_counterexample_station_id", 2743)
        ),
        coherent_counterexample_date=str(
            raw.get("coherent_counterexample_date", "2014-11-25")
        ),
        downtime_preferred_stations=pref,
        downtime_preferred_episode_id=str(
            raw.get("downtime_preferred_episode_id", "2743:17089")
        ),
    )


def get_json_value(
    payload: dict[str, Any], key_path: str, *, nested: bool = False
) -> tuple[bool, Any]:
    """Читает плоский или вложенный (через точку) ключ из JSON-словаря."""
    if not nested or "." not in key_path:
        if key_path in payload:
            return True, payload[key_path]
        return False, None
    cur: Any = payload
    for part in key_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def load_json_report(root: Path, key: str) -> dict[str, Any]:
    """Читает JSON-отчёт из реестра; при отсутствии выбрасывает FileNotFoundError."""
    spec = ARTIFACT_BY_KEY[key]
    path = root / spec.rel_path
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Отчёт {spec.rel_path} должен быть JSON-объектом (dict)")
    return data


def _check_single_artifact(root: Path, spec: ArtifactSpec) -> ArtifactStatus:
    path = root / spec.rel_path
    if not path.is_file():
        return ArtifactStatus(
            spec=spec,
            state="missing",
            row_count=None,
            message=(
                f"Таблица/отчёт не найдены ({spec.rel_path}). "
                f"Для расчёта выполните: {spec.producer_hint}"
            ),
        )

    try:
        if spec.fmt == "json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return ArtifactStatus(
                    spec=spec,
                    state="invalid_values",
                    row_count=None,
                    message=(
                        f"Некорректный формат JSON в {spec.rel_path} (ожидался dict). "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )
            if not raw:
                return ArtifactStatus(
                    spec=spec,
                    state="empty",
                    row_count=0,
                    message=(
                        f"Пустой JSON-отчёт {spec.rel_path}. "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )
            missing_k = tuple(
                k
                for k in spec.required_fields
                if not get_json_value(raw, k, nested=spec.nested_json_keys)[0]
            )
            if missing_k:
                return ArtifactStatus(
                    spec=spec,
                    state="schema_mismatch",
                    row_count=len(raw),
                    missing_fields=missing_k,
                    message=(
                        f"Несовместимые ключи в {spec.rel_path}: "
                        f"отсутствуют {list(missing_k)[:5]}. "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )
            return ArtifactStatus(
                spec=spec,
                state="ok",
                row_count=len(raw),
                message=f"OK ({len(raw)} ключей)",
            )

        if spec.fmt == "parquet":
            lf = pl.scan_parquet(path)
            schema = lf.collect_schema()
            cols = set(schema.names())
            missing_c = tuple(c for c in spec.required_fields if c not in cols)
            if missing_c:
                return ArtifactStatus(
                    spec=spec,
                    state="schema_mismatch",
                    row_count=None,
                    missing_fields=missing_c,
                    message=(
                        f"Устаревшая или несовместимая схема {spec.rel_path}: "
                        f"не хватает колонок {list(missing_c)[:6]}. "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )
            n_rows = int(lf.select(pl.len()).collect().item())
            if n_rows == 0:
                return ArtifactStatus(
                    spec=spec,
                    state="empty",
                    row_count=0,
                    message=(
                        f"Таблица {spec.rel_path} пуста (0 строк). "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )
            return ArtifactStatus(
                spec=spec,
                state="ok",
                row_count=n_rows,
                message=f"OK ({n_rows:,} строк)",
            )

        # CSV
        df_csv = pl.read_csv(path, try_parse_dates=False)
        cols = set(df_csv.columns)
        missing_c = tuple(c for c in spec.required_fields if c not in cols)
        if missing_c:
            return ArtifactStatus(
                spec=spec,
                state="schema_mismatch",
                row_count=df_csv.height,
                missing_fields=missing_c,
                message=(
                    f"Несовместимая схема {spec.rel_path}: "
                    f"не хватает колонок {list(missing_c)[:6]}. "
                    f"Пересчитайте: {spec.producer_hint}"
                ),
            )
        if df_csv.height == 0:
            return ArtifactStatus(
                spec=spec,
                state="empty",
                row_count=0,
                message=(
                    f"Файл {spec.rel_path} пуст (0 строк). "
                    f"Пересчитайте: {spec.producer_hint}"
                ),
            )
        return ArtifactStatus(
            spec=spec,
            state="ok",
            row_count=df_csv.height,
            message=f"OK ({df_csv.height:,} строк)",
        )
    except Exception as exc:
        return ArtifactStatus(
            spec=spec,
            state="unreadable",
            row_count=None,
            message=(
                f"Не удалось прочитать {spec.rel_path}: {type(exc).__name__}: {exc}. "
                f"Пересчитайте: {spec.producer_hint}"
            ),
        )


def inspect_artifacts(
    root: Path, *, check_report_row_counts: bool = True
) -> dict[str, ArtifactStatus]:
    """Проверяет все 25 входов и сверяет размеры таблиц #5/#7 с JSON-отчётами."""
    statuses: dict[str, ArtifactStatus] = {
        spec.key: _check_single_artifact(root, spec) for spec in ARTIFACT_SPECS
    }

    if check_report_row_counts:
        # Сверка #5 duration_test с duration_metrics["test_size"]
        if statuses["duration_test"].is_ok and statuses["duration_metrics"].is_ok:
            dm = load_json_report(root, "duration_metrics")
            expected = int(dm["test_size"])
            actual = statuses["duration_test"].row_count
            if actual != expected:
                spec = statuses["duration_test"].spec
                statuses["duration_test"] = ArtifactStatus(
                    spec=spec,
                    state="invalid_values",
                    row_count=actual,
                    message=(
                        f"Расхождение числа строк {spec.rel_path}: "
                        f"в файле {actual:,}, в отчёте {expected:,}. "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )

        # Сверка #7 tower_load_test с tower_load_metrics["test_size"]
        if statuses["tower_load_test"].is_ok and statuses["tower_load_metrics"].is_ok:
            tm = load_json_report(root, "tower_load_metrics")
            expected = int(tm["test_size"])
            actual = statuses["tower_load_test"].row_count
            if actual != expected:
                spec = statuses["tower_load_test"].spec
                statuses["tower_load_test"] = ArtifactStatus(
                    spec=spec,
                    state="invalid_values",
                    row_count=actual,
                    message=(
                        f"Расхождение числа строк {spec.rel_path}: "
                        f"в файле {actual:,}, в отчёте {expected:,}. "
                        f"Пересчитайте: {spec.producer_hint}"
                    ),
                )

    return statuses


def artifact_status_table(statuses: dict[str, ArtifactStatus]) -> pl.DataFrame:
    """Преобразует словарь статусов в компактную таблицу для ноутбука и Streamlit."""
    rows: list[dict[str, Any]] = []
    for st in statuses.values():
        rows.append(
            {
                "key": st.spec.key,
                "task": st.spec.task_id,
                "title": st.spec.task_title,
                "path": st.spec.rel_path,
                "optional": st.spec.optional,
                "state": st.state,
                "rows_or_keys": st.row_count if st.row_count is not None else -1,
                "message": st.message,
                "producer_hint": st.spec.producer_hint,
            }
        )
    return pl.DataFrame(rows)


def missing_task_instructions(
    statuses: dict[str, ArtifactStatus], required_keys: tuple[str, ...]
) -> list[str]:
    """Возвращает список человекочитаемых инструкций для всех не-OK входов сцены."""
    return [statuses[k].message for k in required_keys if not statuses[k].is_ok]


def _parse_timestamp_col(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Безопасно парсит строковую колонку дат (' ' или 'T') в Datetime."""
    if df.schema[col] != pl.String:
        return df
    return df.with_columns(
        pl.col(col)
        .str.replace("T", " ", literal=True)
        .str.to_datetime(strict=False)
        .alias(col)
    )


def read_demo_csv(path: Path, timestamp_col: str) -> pl.DataFrame:
    """Читает CSV с безопасным парсингом дат и приведением `station_id` к Int32."""
    df = pl.read_csv(path, try_parse_dates=False)
    df = _parse_timestamp_col(df, timestamp_col)
    if "station_id" in df.columns:
        df = df.with_columns(pl.col("station_id").cast(pl.Int32))
    return df


def compute_blind_zone_counters(
    root: Path, statuses: dict[str, ArtifactStatus]
) -> dict[str, Any]:
    """Считает честные раздельные счётчики слепой зоны `station_id == -1`."""
    out: dict[str, Any] = {
        "six_months_total": None,
        "six_months_neg1": None,
        "six_months_neg1_share": None,
        "nov_test_717h_total": None,
        "nov_test_717h_neg1": None,
        "nov_test_717h_neg1_share": None,
        "duration_test_total": None,
        "duration_test_neg1": None,
        "duration_test_neg1_share": None,
        "invalid_shanghai_stations": None,
        "known_stations": None,
        "blackout_rows": None,
        "right_censored_rows": None,
    }
    if statuses["etl_report"].is_ok:
        etl = load_json_report(root, "etl_report")
        total = int(etl["output_rows"])
        neg1 = int(etl["unknown_station_rows"])
        out["six_months_total"] = total
        out["six_months_neg1"] = neg1
        out["six_months_neg1_share"] = neg1 / total if total > 0 else 0.0
        out["invalid_shanghai_stations"] = int(etl["invalid_shanghai_stations"])
        out["known_stations"] = int(etl["known_stations"])
        out["blackout_rows"] = int(etl["blackout_rows"])
        out["right_censored_rows"] = int(etl["right_censored_window_rows"])

    if statuses["sessions_index"].is_ok:
        val_end = datetime(2014, 11, 1, 0, 0, 0)
        rc_start = datetime(2014, 11, 30, 21, 0, 0)
        agg = (
            pl.scan_parquet(root / ARTIFACT_BY_KEY["sessions_index"].rel_path)
            .filter(
                (pl.col("start_time") >= val_end) & (pl.col("start_time") < rc_start)
            )
            .select(
                pl.len().alias("total"),
                (pl.col("station_id") == -1).sum().alias("neg1"),
            )
            .collect()
        )
        t_nov = int(agg["total"].item())
        n_nov = int(agg["neg1"].item())
        out["nov_test_717h_total"] = t_nov
        out["nov_test_717h_neg1"] = n_nov
        out["nov_test_717h_neg1_share"] = n_nov / t_nov if t_nov > 0 else 0.0

    if statuses["duration_test"].is_ok:
        agg_d = (
            pl.scan_parquet(root / ARTIFACT_BY_KEY["duration_test"].rel_path)
            .select(
                pl.len().alias("total"),
                (pl.col("station_id") == -1).sum().alias("neg1"),
            )
            .collect()
        )
        t_d = int(agg_d["total"].item())
        n_d = int(agg_d["neg1"].item())
        out["duration_test_total"] = t_d
        out["duration_test_neg1"] = n_d
        out["duration_test_neg1_share"] = n_d / t_d if t_d > 0 else 0.0

    return out


def prepare_station_map_frame(
    root: Path, statuses: dict[str, ArtifactStatus]
) -> pl.DataFrame:
    """Готовит 1-к-1 таблицу БС для карты строго с геометрией из `stations.parquet`.

    - `station_id < 0` (в т.ч. `-1`) получает `is_plottable = False` и никогда не
      попадает на карту.
    - Координаты `latitude`/`longitude` из `tower_dominant_clusters` и `station_audit`
      явно отбрасываются, чтобы исключить подмену измеренных координат оценочными.
    - Оверлеи `#7`, `#9`, `#10` предварительно агрегируются до 1 строки на `station_id`.
    """
    if not statuses["stations"].is_ok:
        raise FileNotFoundError(statuses["stations"].message)

    st = pl.read_parquet(root / ARTIFACT_BY_KEY["stations"].rel_path).with_columns(
        pl.col("station_id").cast(pl.Int32)
    )
    has_valid_coord = (
        (pl.col("station_id") >= 0)
        & pl.col("is_valid_coord")
        & pl.col("raw_lat").is_finite()
        & pl.col("raw_lon").is_finite()
    )
    has_imputed = (
        (pl.col("station_id") >= 0)
        & (~pl.col("is_valid_coord"))
        & pl.col("imputed_lat").is_finite()
        & pl.col("imputed_lon").is_finite()
    )

    base = st.select(
        "station_id",
        pl.col("latitude").alias("raw_lat"),
        pl.col("longitude").alias("raw_lon"),
        pl.col("is_valid_shanghai_coord").fill_null(False).alias("is_valid_coord"),
        "imputed_lat",
        "imputed_lon",
        "imputation_neighbors",
    ).with_columns(
        pl.when(has_valid_coord)
        .then(pl.lit("valid_shanghai"))
        .when(has_imputed)
        .then(pl.lit("imputed_estimate"))
        .otherwise(pl.lit("unknown_station"))
        .alias("coord_class"),
        pl.when(has_valid_coord)
        .then(pl.lit("Исходные координаты в bbox Шанхая"))
        .when(has_imputed)
        .then(pl.lit("Восстановленная оценка (imputed_lat/lon, не измерение)"))
        .otherwise(pl.lit("Неизвестная станция (не наносится на карту)"))
        .alias("coord_label"),
        pl.when(has_valid_coord)
        .then(pl.col("raw_lat"))
        .when(has_imputed)
        .then(pl.col("imputed_lat"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("map_lat"),
        pl.when(has_valid_coord)
        .then(pl.col("raw_lon"))
        .when(has_imputed)
        .then(pl.col("imputed_lon"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("map_lon"),
        (has_valid_coord | has_imputed).alias("is_plottable"),
        pl.when(has_valid_coord)
        .then(pl.lit(DataOrigin.FACT.value))
        .otherwise(pl.lit(DataOrigin.HYPOTHESIS.value))
        .alias("coord_origin"),
    )

    n_expected = base.height

    # #8 Доминирующий сегмент Train (отбрасываем latitude/longitude!)
    if statuses["clustering_towers"].is_ok:
        ct = pl.read_parquet(
            root / ARTIFACT_BY_KEY["clustering_towers"].rel_path,
            columns=[
                "station_id",
                "dominant_cluster_id",
                "dominant_segment_name",
                "dominant_share",
                "total_clustered_sessions",
            ],
        ).with_columns(pl.col("station_id").cast(pl.Int32))
        base = base.join(ct, on="station_id", how="left")
    else:
        base = base.with_columns(
            pl.lit(None, dtype=pl.Int32).alias("dominant_cluster_id"),
            pl.lit("Нет витрины #8").alias("dominant_segment_name"),
            pl.lit(None, dtype=pl.Float64).alias("dominant_share"),
            pl.lit(0, dtype=pl.UInt32).alias("total_clustered_sessions"),
        )

    # #9 Аудит справочника (отбрасываем latitude/longitude!)
    if statuses["anomalies_audit"].is_ok:
        aud = pl.read_parquet(
            root / ARTIFACT_BY_KEY["anomalies_audit"].rel_path,
            columns=["station_id", "r_local_km", "audit_class"],
        ).with_columns(pl.col("station_id").cast(pl.Int32))
        base = base.join(aud, on="station_id", how="left")
    else:
        base = base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("r_local_km"),
            pl.lit("not_audited").alias("audit_class"),
        )

    # #9 Локальные провалы Test (1-к-1 агрегация!)
    if statuses["anomalies_outages_test"].is_ok:
        out_agg = (
            pl.read_parquet(root / ARTIFACT_BY_KEY["anomalies_outages_test"].rel_path)
            .with_columns(pl.col("station_id").cast(pl.Int32))
            .group_by("station_id")
            .agg(
                pl.len().cast(pl.Int32).alias("nov_outage_hours"),
                pl.col("has_neighbor_spillover")
                .fill_null(False)
                .any()
                .alias("has_nov_spillover"),
            )
        )
        base = base.join(out_agg, on="station_id", how="left").with_columns(
            pl.col("nov_outage_hours").fill_null(0),
            pl.col("has_nov_spillover").fill_null(False),
        )
    else:
        base = base.with_columns(
            pl.lit(0, dtype=pl.Int32).alias("nov_outage_hours"),
            pl.lit(False).alias("has_nov_spillover"),
        )

    # #10 Сигналы Early Warning Test (1-к-1 агрегация по новым ноябрьским эпизодам!)
    if statuses["downtime_ew_test"].is_ok:
        ew_agg = (
            pl.scan_parquet(root / ARTIFACT_BY_KEY["downtime_ew_test"].rel_path)
            .filter(~pl.col("is_carried_over").fill_null(False))
            .with_columns(pl.col("station_id").cast(pl.Int32))
            .group_by("station_id")
            .agg(
                pl.col("station_group").first().alias("downtime_group"),
                pl.col("alerted")
                .fill_null(False)
                .sum()
                .cast(pl.Int32)
                .alias("nov_ew_signals"),
                (
                    (pl.col("first_signal_level") == "watch")
                    & pl.col("signaled_strictly_before_p90").fill_null(False)
                )
                .sum()
                .cast(pl.Int32)
                .alias("nov_strict_watches"),
            )
            .collect()
        )
        base = base.join(ew_agg, on="station_id", how="left").with_columns(
            pl.col("downtime_group").fill_null("неизвестно"),
            pl.col("nov_ew_signals").fill_null(0),
            pl.col("nov_strict_watches").fill_null(0),
        )
    else:
        base = base.with_columns(
            pl.lit("неизвестно").alias("downtime_group"),
            pl.lit(0, dtype=pl.Int32).alias("nov_ew_signals"),
            pl.lit(0, dtype=pl.Int32).alias("nov_strict_watches"),
        )

    # #7 Покрытие прогнозом нагрузки (1-к-1!)
    if statuses["tower_load_test"].is_ok:
        tl_st = (
            pl.scan_parquet(root / ARTIFACT_BY_KEY["tower_load_test"].rel_path)
            .select(pl.col("station_id").cast(pl.Int32))
            .unique()
            .with_columns(pl.lit(True).alias("in_tower_load_forecast"))
            .collect()
        )
        base = base.join(tl_st, on="station_id", how="left").with_columns(
            pl.col("in_tower_load_forecast").fill_null(False)
        )
    else:
        base = base.with_columns(pl.lit(False).alias("in_tower_load_forecast"))

    if base.height != n_expected:
        raise AssertionError(
            f"Нарушена 1-к-1 кардинальность карты: {base.height} != {n_expected}"
        )
    return base.sort("station_id")


def select_duration_examples(root: Path, *, seed: int = 42) -> pl.DataFrame:
    """Отбирает 6 честных показательных примеров #5 из Test (с реальным baseline_pred).

    Категории: короткая (>0 с, не срез), обычная, длинная (без 3ч пика),
    технический пик ~3 ч (is_max_duration), нулевая/срез биллинга и `station_id == -1`.
    """
    path = root / ARTIFACT_BY_KEY["duration_test"].rel_path
    lf = pl.scan_parquet(path)
    no_flags = (
        (~pl.col("is_cut_0659"))
        & (~pl.col("is_cut_2259"))
        & (~pl.col("is_max_duration"))
    )

    buckets: list[tuple[str, pl.Expr]] = [
        (
            "Короткая (>0 с, чистая)",
            no_flags
            & (pl.col("station_id") >= 0)
            & (pl.col("duration_sec") >= 15)
            & (pl.col("duration_sec") <= 60),
        ),
        (
            "Типичная (~10–25 мин)",
            no_flags
            & (pl.col("station_id") >= 0)
            & (pl.col("duration_sec") >= 600)
            & (pl.col("duration_sec") <= 1500),
        ),
        (
            "Длинная (1–2.5 ч, без пика)",
            no_flags
            & (pl.col("station_id") >= 0)
            & (pl.col("duration_sec") >= 3600)
            & (pl.col("duration_sec") <= 9000),
        ),
        (
            "Тех. пик ~3 ч (артефакт)",
            pl.col("is_max_duration") & (pl.col("station_id") >= 0),
        ),
        (
            "Срез биллинга 07/23 или 0 с",
            (pl.col("duration_sec") == 0)
            | pl.col("is_cut_0659")
            | pl.col("is_cut_2259"),
        ),
        (
            "Неизвестная БС (id = -1)",
            (pl.col("station_id") == -1) & (pl.col("duration_sec") > 0),
        ),
    ]

    picked: list[pl.DataFrame] = []
    for label, cond in buckets:
        cand = lf.filter(cond).head(250).collect()
        if cand.height == 0:
            continue
        row = cand.sample(n=1, seed=seed) if cand.height > 1 else cand
        picked.append(row.with_columns(pl.lit(label).alias("case_label")))

    if not picked:
        return pl.DataFrame()
    return pl.concat(picked, how="vertical")


def select_next_station_examples(root: Path, *, seed: int = 42) -> pl.DataFrame:
    """Отбирает честную стратифицированную подборку #6 (включая реальный Top-5 miss)."""
    path = root / ARTIFACT_BY_KEY["next_station_test"].rel_path
    lf = pl.scan_parquet(path)

    buckets: list[tuple[str, pl.Expr]] = [
        (
            "Смена БС: CatBoost @1 > Markov",
            pl.col("is_moved")
            & (pl.col("history_status") == "warm_user")
            & pl.col("hit_at_1")
            & (
                pl.col("baseline_markov_top_k").list.first()
                != pl.col("next_station_id")
            ),
        ),
        (
            "Смена БС: попадание в Top-3",
            pl.col("is_moved")
            & (pl.col("history_status") == "warm_user")
            & (~pl.col("hit_at_1"))
            & pl.col("hit_at_3"),
        ),
        (
            "Холодный в #6 (нет пары Train)",
            pl.col("is_moved") & (pl.col("history_status") == "unseen_user"),
        ),
        (
            "Честный промах (Top-5 miss)",
            pl.col("is_moved")
            & (pl.col("history_status") == "warm_user")
            & (~pl.col("hit_at_5")),
        ),
        (
            "Повтор текущей БС (Stay)",
            (~pl.col("is_moved")) & pl.col("hit_at_1"),
        ),
    ]

    picked: list[pl.DataFrame] = []
    for idx, (label, cond) in enumerate(buckets):
        cand = lf.filter(cond).head(300).collect()
        if cand.height == 0:
            continue
        row = cand.sample(n=1, seed=seed + idx) if cand.height > 1 else cand
        picked.append(row.with_columns(pl.lit(label).alias("case_label")))
    return pl.concat(picked, how="vertical") if picked else pl.DataFrame()


def load_tower_load_window(
    root: Path,
    station_id: int,
    start: datetime,
    end: datetime,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Загружает часовой ряд БС (включая 0-часы `is_observed==False`) и её MAE."""
    path = root / ARTIFACT_BY_KEY["tower_load_test"].rel_path
    full_st = (
        pl.scan_parquet(path)
        .filter(pl.col("station_id") == station_id)
        .sort("hour_start")
        .collect()
    )
    if full_st.is_empty():
        return full_st, {
            "station_mae_model": math.nan,
            "station_mae_baseline": math.nan,
        }

    st_mae_model = float(
        full_st.select((pl.col("target") - pl.col("pred")).abs().mean()).item() or 0.0
    )
    st_mae_base = float(
        full_st.select((pl.col("target") - pl.col("baseline_pred")).abs().mean()).item()
        or 0.0
    )
    zero_share = float(full_st.select((~pl.col("is_observed")).mean()).item() or 0.0)
    window = full_st.filter(
        (pl.col("hour_start") >= start) & (pl.col("hour_start") < end)
    )
    return window, {
        "station_mae_model": st_mae_model,
        "station_mae_baseline": st_mae_base,
        "station_zero_share": zero_share,
        "station_hours": float(full_st.height),
    }


def load_anomaly_user_incidents(root: Path) -> pl.DataFrame:
    """Читает сигналы #9, безопасно добавляя опциональный `segment_name`."""
    df = pl.read_parquet(root / ARTIFACT_BY_KEY["anomalies_user_test"].rel_path)
    if "segment_name" not in df.columns:
        df = df.with_columns(
            pl.lit("Сегмент не обогащён (запустите 003)").alias("segment_name")
        )
    else:
        df = df.with_columns(pl.col("segment_name").fill_null("Сегмент не определён"))
    return df


def select_hero_downtime_episode(
    root: Path,
    cfg: DemoConfig,
    valid_station_ids: set[int] | None = None,
) -> dict[str, Any] | None:
    """Выбирает эпизод #10, проходящий все строгие предикаты Spec v3."""
    lf = pl.scan_parquet(root / ARTIFACT_BY_KEY["downtime_ew_test"].rel_path)
    strict = lf.filter(
        (~pl.col("is_carried_over").fill_null(True))
        & pl.col("ep_complete").fill_null(False)
        & (pl.col("first_signal_level") == "watch")
        & pl.col("signaled_strictly_before_p90").fill_null(False)
        & pl.col("reached_confirmed_alert").fill_null(False)
        & (pl.col("is_anomalous_prolonged") == True)  # noqa: E712
        & (pl.col("neighbor_context_status") == "ok")
    )
    if valid_station_ids is not None:
        strict = strict.filter(pl.col("station_id").is_in(list(valid_station_ids)))

    # 1. Явный предпочтительный эпизод из params.yaml (если проходит строгий фильтр)
    pref_ep = strict.filter(
        pl.col("episode_id") == cfg.downtime_preferred_episode_id
    ).collect()
    if pref_ep.height > 0:
        return pref_ep.row(0, named=True)

    # 2. Предпочтительные станции с гипотезой локальной тишины при активных соседях
    pref_st = (
        strict.filter(
            pl.col("station_id").is_in(list(cfg.downtime_preferred_stations))
            & (
                pl.col("context_hypothesis")
                == "local_silence_neighbors_active_hypothesis"
            )
        )
        .sort(["threshold_p90", "ep_observed_duration_min"], descending=[False, True])
        .head(1)
        .collect()
    )
    if pref_st.height > 0:
        return pref_st.row(0, named=True)

    # 3. Любой валидный строго превентивный эпизод
    fallback = (
        strict.filter(
            pl.col("context_hypothesis") == "local_silence_neighbors_active_hypothesis"
        )
        .sort("ep_observed_duration_min", descending=True)
        .head(1)
        .collect()
    )
    if fallback.height > 0:
        return fallback.row(0, named=True)
    any_row = strict.head(1).collect()
    return any_row.row(0, named=True) if any_row.height > 0 else None


def load_downtime_episode_trajectory(root: Path, episode_id: str) -> pl.DataFrame:
    """Возвращает дискретные тики эпизода с `expected_total` и `reactive_alert`."""
    df = (
        pl.scan_parquet(root / ARTIFACT_BY_KEY["downtime_pred_test"].rel_path)
        .filter(pl.col("episode_id") == episode_id)
        .sort("prediction_time")
        .collect()
    )
    if df.is_empty():
        return df
    return df.with_columns(
        (pl.col("elapsed_min") + pl.col("predicted_remaining_min")).alias(
            "expected_total_catboost_min"
        ),
        (pl.col("elapsed_min") + pl.col("B2")).alias("expected_total_b2_min"),
        (pl.col("anomaly_p90").fill_null(False) & (pl.col("elapsed_min") >= 120)).alias(
            "is_reactive_alert_tick"
        ),
    )


def format_downtime_ground_truth_label(is_anomalous_prolonged: bool | None) -> str:
    """Никогда не помечает правоцензурированный `None` как 'Норма'."""
    if is_anomalous_prolonged is True:
        return "Затянувшаяся тишина (> KM P90 и ≥ 120 мин)"
    if is_anomalous_prolonged is False:
        return "Обычная пауза (в пределах KM P90)"
    return "Цензурирован справа (итог неизвестен, нижняя граница)"


def load_coherent_station_summary(
    root: Path,
    statuses: dict[str, ArtifactStatus],
    station_id: int,
    day_iso: str,
) -> dict[str, pl.DataFrame]:
    """Собирает дневной срез станции по #7, #9 и #10 для проверки когерентности."""
    day_start = datetime.fromisoformat(f"{day_iso}T00:00:00")
    day_end = datetime.fromisoformat(f"{day_iso}T23:59:59")
    result: dict[str, pl.DataFrame] = {}

    if statuses["tower_load_test"].is_ok:
        result["tower_load"] = (
            pl.scan_parquet(root / ARTIFACT_BY_KEY["tower_load_test"].rel_path)
            .filter(
                (pl.col("station_id") == station_id)
                & (pl.col("hour_start") >= day_start)
                & (pl.col("hour_start") <= day_end)
            )
            .sort("hour_start")
            .collect()
        )
    if statuses["anomalies_outages_test"].is_ok:
        result["local_outages"] = (
            pl.read_parquet(root / ARTIFACT_BY_KEY["anomalies_outages_test"].rel_path)
            .filter(
                (pl.col("station_id") == station_id)
                & (pl.col("hr_bin") >= day_start)
                & (pl.col("hr_bin") <= day_end)
            )
            .sort("hr_bin")
        )
    if statuses["downtime_ew_test"].is_ok:
        result["downtime_episodes"] = (
            pl.scan_parquet(root / ARTIFACT_BY_KEY["downtime_ew_test"].rel_path)
            .filter(
                (pl.col("station_id") == station_id)
                & (pl.col("silence_start") <= day_end)
                & (pl.col("ep_observed_end") >= day_start)
            )
            .sort("silence_start")
            .collect()
        )
    return result


def build_population_bridge() -> pl.DataFrame:
    """Таблица согласования популяций и определений #4–#10 (демо и защита)."""
    return pl.DataFrame(
        [
            {
                "Измерение": "Абоненты",
                "Значения и причина различий": (
                    "9 739 (6 мес.) → 9 481 (Train, #8: 7 337 high_confidence / "
                    "1 949 low_sample_provisional / 195 unlocated; кластеры на 21 "
                    "699 user-months) "
                    "→ 8 742 (#6 Train с валидной парой) → 7 133 (нояб. Test 717 ч) "
                    "→ 7 129 (#5 без 4 агрегаторов) → 5 722 (#6 Test)"
                ),
            },
            {
                "Измерение": "Базовые станции",
                "Значения и причина различий": (
                    "3 042 известных БС = 3 009 в bbox Шанхая (из них 114 со "
                    "смещением охвата "
                    "и 33 коридор/overshoot в аудите #9) + 33 вне Шанхая с оценками "
                    "imputed_lat/lon "
                    "(используются в #8, исключены из расстояний в #6/#9/#10). "
                    "#7 покрывает 2 707 БС (≥24 ч Train: 2 678 валидных + 29 вне "
                    "bbox); "
                    "#10 группа «Активные» = 763 БС (верхний квартиль июня)."
                ),
            },
            {
                "Измерение": "Ноябрь Test (717 ч до 21:00)",
                "Значения и причина различий": (
                    "1 102 259 сессий (-1: 146 246 = 13.27%; полный ноябрь 720 ч: "
                    "13.26%) "
                    "→ #5: 1 098 279 (-1: 13.18%) → #6: 895 265 пар из 1 088 715 "
                    "батчей (-17.77%, "
                    "310 070 Moved) → #7: 1 940 919 ст.-ч (68.38% нулей) → #9: 717 ч "
                    "/ 821 юзер-сигн. / "
                    "128 ст.-ч провалов (32 БС) → #10: 794 019 тиков / 217 611 новых "
                    "эпизодов (216 254 с меткой)."
                ),
            },
            {
                "Измерение": "Активность, ночь и соседи",
                "Значения и причина различий": (
                    "#7: уник. абоненты с пересекающей час сессией (duration > 0); "
                    "#9: старты за 2-ч окно [H-1h, H+1h) (доступно в H+1h) и "
                    "избыточные старты у эмпир. соседей; "
                    "#10: 15-мин полная тишина (≥120 мин) и доля активных среди 5 "
                    "ближайших валидных БС к июньской норме. "
                    "Ночь: #8 [00–06), #9 [00–05), #10 [22–06)."
                ),
            },
        ]
    )


def build_feature_availability_table() -> pl.DataFrame:
    """Компактная таблица «момент t → цель → ограничения» для защиты (#13)."""
    return pl.DataFrame(
        [
            {
                "Задача": "#8 Сегменты (003)",
                "Момент прогноза t": "Конец Train (01.10.2014)",
                "Цель": "5 поведенческих кластеров (PCA+K-Means)",
                "Ключевое ограничение": (
                    "Использует imputed_lat/lon для 33 БС; доли профилей — по 21 699 "
                    "user-months."
                ),
            },
            {
                "Задача": "#5 Длительность (004)",
                "Момент прогноза t": "Старт сессии start_time",
                "Цель": "duration_sec (p50 и p90, с)",
                "Ключевое ограничение": (
                    "merge_asof по end_time <= start_time допускает самосовпадение "
                    "для нулевых сессий; "
                    "1 063 сессии Test завершаются после 21:00; тех. пик ~3 ч (10 "
                    "795–10 805 с)."
                ),
            },
            {
                "Задача": "#6 След. БС (005)",
                "Момент прогноза t": "Старт текущей сессии start_time",
                "Цель": "Top-1/3/5 следующей БС (next_start_time < 21:00)",
                "Ключевое ограничение": (
                    "Исключено 17.77% батчей (-1 / конец цепи); без kNN-графа новые "
                    "переходы ограничены личным профилем."
                ),
            },
            {
                "Задача": "#7 Загрузка БС (006)",
                "Момент прогноза t": "Конец часа H-1 (лаги lag_1/24/168)",
                "Цель": "unique_users в часе H (2 707 БС)",
                "Ключевое ограничение": (
                    "Косвенный прокси активности (не ёмкость соты); 68.38% Test — "
                    "реконструированные нули."
                ),
            },
            {
                "Задача": "#9 Аномалии (007)",
                "Момент прогноза t": "Онлайн-реплей событий / закрытие часа H+1",
                "Цель": "Сигналы 5 каналов и 3 коллективных режима",
                "Ключевое ограничение": (
                    "Нет журнала подтверждённых аварий — только сигналы детектора и "
                    "конкурирующие гипотезы; "
                    "S1 низконагруженные БС (λ<8) за границей наблюдаемости."
                ),
            },
            {
                "Задача": "#10 Тишина БС (008/008b)",
                "Момент прогноза t": "Дискретные тики возраста 15,30,60,120,240... мин",
                "Цель": "Остаток тишины (мин) и watch/alert до KM P90",
                "Ключевое ограничение": (
                    "Эталон — локальный KM P90 (≥120 мин), не журнал отказов; "
                    "~1 178 эпизодов с первым сигналом/день; 1 357 эпизодов Test "
                    "цензурированы справа."
                ),
            },
        ]
    )
