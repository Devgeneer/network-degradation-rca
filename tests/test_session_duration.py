from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from telecom_ml.config import SplitsConfig
from telecom_ml.tasks.session_duration import (
    STANDALONE_FEATURE_COLUMNS,
    build_causal_lagged_user_clusters,
    build_causal_session_features,
    cluster_feature_columns,
    compute_regression_metrics,
    evaluate_duration_slices,
    join_causal_clusters,
)


def _make_stations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": pl.Series([0, 1, 2], dtype=pl.Int32),
            "latitude": [31.20, 31.25, 31.30],
            "longitude": [121.40, 121.48, 121.55],
            "is_valid_shanghai_coord": [True, True, True],
            "imputed_lat": [None, None, None],
            "imputed_lon": [None, None, None],
            "imputation_neighbors": pl.Series([0, 0, 0], dtype=pl.UInt32),
        }
    )


def _make_splits() -> SplitsConfig:
    return SplitsConfig(
        train_start=datetime(2014, 6, 1),
        train_end=datetime(2014, 10, 1),
        val_end=datetime(2014, 11, 1),
        test_end=datetime(2014, 12, 1),
        blackout_start=datetime(2014, 10, 11, 23, 0, 0),
        blackout_end=datetime(2014, 10, 12, 23, 0, 0),
        right_censor_start=datetime(2014, 11, 30, 21, 0, 0),
    )


def test_open_sessions_do_not_leak_future_duration_into_user_or_station_history() -> (
    None
):
    """Изменение будущего end_time ещё открытой сессии не меняет признаки в момент t."""
    stations = _make_stations()

    def make_sessions(open_end_u: datetime, open_end_s: datetime) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "user_id": ["u1", "u1", "u1", "u2", "u3"],
                "start_time": [
                    # Завершилась до target (09:00..09:10 = 600с) -> видна
                    datetime(2014, 6, 2, 9, 0, 0),
                    # Открыта в target (09:30..open_end_u > 10:00) -> НЕ видна
                    datetime(2014, 6, 2, 9, 30, 0),
                    # Target u1 в 10:00 на БС 0
                    datetime(2014, 6, 2, 10, 0, 0),
                    # Другой абонент на БС 0: открыт в 10:00 (09:40..open_end_s)
                    datetime(2014, 6, 2, 9, 40, 0),
                    # Будущая сессия в 11:00 -> НЕ должна влиять на 10:00
                    datetime(2014, 6, 2, 11, 0, 0),
                ],
                "end_time": [
                    datetime(2014, 6, 2, 9, 10, 0),
                    open_end_u,
                    datetime(2014, 6, 2, 10, 20, 0),
                    open_end_s,
                    datetime(2014, 6, 2, 12, 0, 0),
                ],
                "station_id": pl.Series([0, 0, 0, 0, 0], dtype=pl.Int32),
            }
        )

    f1 = build_causal_session_features(
        make_sessions(datetime(2014, 6, 2, 10, 5, 0), datetime(2014, 6, 2, 10, 15, 0)),
        stations,
    )
    f2 = build_causal_session_features(
        make_sessions(datetime(2014, 6, 2, 12, 30, 0), datetime(2014, 6, 2, 13, 0, 0)),
        stations,
    )

    # Признаки строки target (индекс 2, t=10:00) обязаны быть идентичны до бита
    r1 = f1.row(2, named=True)
    r2 = f2.row(2, named=True)
    for col in STANDALONE_FEATURE_COLUMNS:
        if r1[col] is None:
            assert r2[col] is None, f"Mismatch on {col}"
        else:
            assert r1[col] == pytest.approx(r2[col]), f"Leak detected in {col}"

    # У u1 и БС 0 одна завершённая сессия (600с), но 1 открытая у u1 и 2 на БС 0
    assert r1["u_n_30d"] == 1
    assert r1["u_mean_dur_30d"] == pytest.approx(600.0)
    assert r1["s_n_30d"] == 1
    assert r1["s_mean_dur_30d"] == pytest.approx(600.0)
    assert r1["us_n_30d"] == 1
    assert r1["us_mean_dur_30d"] == pytest.approx(600.0)
    assert r1["u_active_open"] == 1
    assert r1["s_active_open"] == 2


def test_simultaneous_starts_are_symmetric_and_order_independent() -> None:
    """Одновременные старты (и 0с-пинг) не протекают и не зависят от порядка."""
    stations = _make_stations()
    t0 = datetime(2014, 6, 3, 14, 0, 0)
    sessions = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2"],
            "start_time": [
                datetime(2014, 6, 3, 13, 0, 0),
                t0,
                t0,
                t0,
            ],
            "end_time": [
                datetime(2014, 6, 3, 13, 5, 0),
                t0,  # нулевой пинг одновременно со стартом 14:00
                t0 + timedelta(minutes=30),
                t0 + timedelta(minutes=10),
            ],
            "station_id": pl.Series([1, 1, 1, 1], dtype=pl.Int32),
        }
    )

    f_fwd = build_causal_session_features(sessions, stations)
    f_rev = build_causal_session_features(sessions.reverse(), stations).reverse()

    # Порядок входных строк не меняет ни один признак
    for col in STANDALONE_FEATURE_COLUMNS:
        assert f_fwd[col].equals(f_rev[col]), f"Order dependence in {col}"

    # Обе синхронные сессии u1 в t0 видят одинаковую историю (только 300с в 13:00)
    row_zero = f_fwd.row(1, named=True)
    row_long = f_fwd.row(2, named=True)
    for col in STANDALONE_FEATURE_COLUMNS:
        if row_zero[col] is None:
            assert row_long[col] is None
        else:
            assert row_zero[col] == pytest.approx(row_long[col])
    assert row_zero["u_n_30d"] == 1
    assert row_zero["u_mean_dur_30d"] == pytest.approx(300.0)
    assert row_zero["s_n_30d"] == 1
    assert row_zero["u_active_open"] == 0
    assert row_zero["s_active_open"] == 0


def test_unknown_station_is_never_pooled_and_blackout_is_excluded_from_history() -> (
    None
):
    """station_id == -1 не попадает в s_*/st_*/us_*, а blackout исключён из истории."""
    stations = _make_stations()
    sessions = pl.DataFrame(
        {
            "user_id": ["u1", "u2", "u1", "u1"],
            "start_time": [
                datetime(2014, 10, 10, 10, 0, 0),
                datetime(2014, 10, 10, 11, 0, 0),
                datetime(2014, 10, 12, 10, 0, 0),  # blackout-артефакт 10800с
                datetime(2014, 10, 13, 10, 0, 0),  # после blackout на БС 0
            ],
            "end_time": [
                datetime(2014, 10, 10, 10, 5, 0),
                datetime(2014, 10, 10, 11, 20, 0),
                datetime(2014, 10, 12, 13, 0, 0),
                datetime(2014, 10, 13, 10, 10, 0),
            ],
            "station_id": pl.Series([-1, -1, 0, 0], dtype=pl.Int32),
            "is_collection_blackout": [False, False, True, False],
        }
    )

    feat = build_causal_session_features(sessions, stations)
    unk_row = feat.row(1, named=True)
    assert unk_row["is_unknown_station"] == 1
    assert unk_row["eff_lat"] is None
    assert unk_row["s_n_30d"] is None
    assert unk_row["s_mean_dur_30d"] is None
    assert unk_row["s_active_open"] is None
    assert unk_row["st_mean_log_30d"] is None
    assert unk_row["us_mean_dur_30d"] is None

    # После blackout строка 3 не должна видеть 10800с из blackout-строки 2
    post_blk = feat.row(3, named=True)
    assert post_blk["u_n_30d"] == 1
    assert post_blk["u_mean_dur_30d"] == pytest.approx(300.0)
    assert post_blk["s_n_30d"] == 0
    assert post_blk["s_mean_dur_30d"] is None


def test_lagged_user_clusters_are_causal_and_slices_match_contract() -> None:
    """Лаговые кластеры месяца m не зависят от >= m; срезы учитывают cold-start."""
    stations = _make_stations()
    splits = _make_splits()
    rows: list[tuple[str, datetime, datetime, int]] = []
    # 6 пользователей с историей в июне (месяц 6) и июле (месяц 7)
    for u_idx in range(6):
        uid = f"u_{u_idx}"
        for d in range(6):
            st_id = u_idx % 3
            t_jun = datetime(2014, 6, 2 + d, 10 + (u_idx % 2) * 10, 0, 0)
            dur = 300 if u_idx % 2 == 0 else 1800
            rows.append((uid, t_jun, t_jun + timedelta(seconds=dur), st_id))
            t_jul = datetime(2014, 7, 2 + d, 12, 0, 0)
            rows.append((uid, t_jul, t_jul + timedelta(seconds=600), (st_id + 1) % 3))

    base_df = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    # Меняем октябрь/ноябрь -> лаговый кластер октября (по Jun..Sep) неизменен
    oct_a = pl.DataFrame(
        {
            "user_id": ["u_0", "u_cold", "u_cold"],
            "start_time": [
                datetime(2014, 10, 5, 10, 0, 0),
                datetime(2014, 10, 5, 12, 0, 0),
                datetime(2014, 10, 6, 12, 0, 0),
            ],
            "end_time": [
                datetime(2014, 10, 5, 13, 0, 0),  # 10800s (is_capped_3h)
                datetime(2014, 10, 5, 16, 0, 0),  # 14400s (is_over_3h)
                datetime(2014, 10, 6, 12, 0, 0),  # 0s
            ],
            "station_id": pl.Series([0, 1, -1], dtype=pl.Int32),
        }
    )
    oct_b = oct_a.with_columns(
        pl.Series("station_id", [2, 2, 2], dtype=pl.Int32),
    )

    lag_a, _ = build_causal_lagged_user_clusters(
        pl.concat([base_df, oct_a]), stations, splits, n_clusters=2, min_geo_events=3
    )
    lag_b, _ = build_causal_lagged_user_clusters(
        pl.concat([base_df, oct_b]), stations, splits, n_clusters=2, min_geo_events=3
    )
    assert lag_a.filter(pl.col("target_month") == 10).equals(
        lag_b.filter(pl.col("target_month") == 10)
    )

    feats = join_causal_clusters(
        build_causal_session_features(pl.concat([base_df, oct_a]), stations),
        lag_a,
        n_clusters=2,
    )
    expected_cols = STANDALONE_FEATURE_COLUMNS + cluster_feature_columns(2)
    assert set(expected_cols).issubset(set(feats.columns))

    val_sub = feats.filter(pl.col("target_month") == 10)
    # У u_cold (2 сессии в октябре, отсутствует в Train) обе строки — cold-start
    train_users = set(base_df["user_id"].to_list())
    y_b = np.full(len(val_sub), 700.0)
    y_m = np.array([9000.0, 10000.0, 50.0])
    slice_tbl = evaluate_duration_slices(
        val_sub, y_b, y_m, train_users=train_users, long_threshold_sec=8800.0
    )
    slice_map = {r["Срез"]: r for r in slice_tbl.to_dicts()}
    assert slice_map["Холодные пользователи (не было в Train)"]["n"] == 2
    assert slice_map["Потолок ~3 ч (is_capped_3h)"]["n"] == 1
    assert slice_map["Свыше 3 ч (is_over_3h)"]["n"] == 1
    assert slice_map["Нулевые сессии (duration_sec == 0)"]["n"] == 1
    assert slice_map["Неизвестная БС (station_id == -1)"]["n"] == 1

    m_chk = compute_regression_metrics(np.array([0.0, 100.0]), np.array([-10.0, 100.0]))
    assert m_chk["mae"] == pytest.approx(0.0)
    assert m_chk["rmsle"] == pytest.approx(0.0)
