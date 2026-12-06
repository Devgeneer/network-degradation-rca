from datetime import datetime, timedelta

import polars as pl
import pytest

from telecom_ml.tasks.user_features import extract_user_features


def _make_stations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": pl.Series([0, 1, 2, 3], dtype=pl.Int32),
            "latitude": [31.2000, 31.2500, 31.3200, 45.0000],
            "longitude": [121.4000, 121.4800, 121.5500, 130.0000],
            "is_valid_shanghai_coord": [True, True, True, False],
            "imputed_lat": [None, None, None, 31.2100],
            "imputed_lon": [None, None, None, 121.4100],
            "imputation_neighbors": pl.Series([0, 0, 0, 5], dtype=pl.UInt32),
        }
    )


def test_extract_features_edge_cases_and_imputed_coords() -> None:
    stations = _make_stations()
    t0 = datetime(2014, 6, 2, 8, 0, 0)
    sessions = pl.DataFrame(
        {
            "user_id": [
                # Стационарный пользователь на одной БС + синхронный дубль старта
                "stationary",
                "stationary",
                "stationary",
                # Разрыв цепочки через station_id = -1 и импутированная БС 3
                "broken_chain",
                "broken_chain",
                "broken_chain",
                "broken_chain",
                # Пользователь только с неизвестными станциями (-1)
                "only_unknown",
            ],
            "start_time": [
                t0,
                t0,
                t0 + timedelta(hours=2),
                t0,
                t0 + timedelta(minutes=10),
                t0 + timedelta(minutes=20),
                t0 + timedelta(minutes=30),
                t0,
            ],
            "end_time": [
                t0 + timedelta(seconds=15),
                t0 + timedelta(minutes=20),
                t0 + timedelta(hours=2, minutes=10),
                t0 + timedelta(minutes=5),
                t0 + timedelta(minutes=12),
                t0 + timedelta(minutes=25),
                t0 + timedelta(minutes=35),
                t0 + timedelta(minutes=1),
            ],
            "duration_sec": [15, 1200, 600, 300, 120, 300, 300, 60],
            "station_id": pl.Series([0, 0, 0, 0, -1, 2, 3, -1], dtype=pl.Int32),
        }
    )

    feat = extract_user_features(sessions, stations)

    stat_row = feat.filter(pl.col("user_id") == "stationary").row(0, named=True)
    assert stat_row["unique_stations"] == 1
    assert stat_row["top1_station_share"] == pytest.approx(1.0)
    assert stat_row["norm_station_entropy"] == pytest.approx(0.0)
    assert stat_row["radius_of_gyration_km"] == pytest.approx(0.0)
    assert stat_row["handover_rate"] == pytest.approx(0.0)

    # Цепочка 0 -> (-1) -> 2 разорвана; остаётся только переход 2 -> 3 (~18 км)
    broken_row = feat.filter(pl.col("user_id") == "broken_chain").row(0, named=True)
    assert broken_row["unique_stations"] == 3
    assert broken_row["handover_rate"] == pytest.approx(1.0)
    assert 10.0 < broken_row["median_handover_km"] < 30.0

    unk_row = feat.filter(pl.col("user_id") == "only_unknown").row(0, named=True)
    assert unk_row["unique_stations"] == 0
    assert unk_row["primary_station_id"] == -1
    assert unk_row["unknown_station_share"] == pytest.approx(1.0)
    assert unk_row["stations_per_active_day"] == 0.0
    assert broken_row["stations_per_active_day"] == 3.0


def test_behavioral_features_are_volume_deconfounded() -> None:
    stations = _make_stations()
    base_day = datetime(2014, 7, 7, 0, 0, 0)  # Понедельник

    def make_pattern(user_id: str, n_weeks: int) -> list[tuple]:
        rows = []
        for w in range(n_weeks):
            for d in range(7):
                day = base_day + timedelta(days=7 * w + d)
                t1 = day + timedelta(hours=9)
                t2 = day + timedelta(hours=19)
                rows.append((user_id, t1, t1 + timedelta(minutes=10), 600, 0))
                rows.append((user_id, t2, t2 + timedelta(minutes=20), 1200, 1))
        return rows

    all_rows = make_pattern("short_obs", 1) + make_pattern("long_obs", 4)
    sessions = pl.DataFrame(
        all_rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "duration_sec": pl.Int64,
            "station_id": pl.Int32,
        },
        orient="row",
    )

    feat = extract_user_features(sessions, stations)
    short = feat.filter(pl.col("user_id") == "short_obs").row(0, named=True)
    long = feat.filter(pl.col("user_id") == "long_obs").row(0, named=True)

    assert long["n_sessions"] == 4 * short["n_sessions"]
    for invariant_col in (
        "top1_station_share",
        "top2_station_share",
        "norm_station_entropy",
        "radius_of_gyration_km",
        "morning_share",
        "evening_share",
        "weekend_share",
        "sessions_per_active_day",
        "stations_per_active_day",
        "median_duration_sec",
    ):
        assert short[invariant_col] == pytest.approx(long[invariant_col], rel=1e-6)
    assert short["stations_per_active_day"] == 2.0


def test_empty_features_schema_and_causal_cutoff_invariance() -> None:
    stations = _make_stations()
    cutoff = datetime(2014, 10, 1, 0, 0, 0)
    t_sync = datetime(2014, 9, 30, 23, 50, 0)

    def build_sessions(end_a_sec: int, end_b_sec: int, future_dur: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "user_id": ["u1", "u1", "u1", "u1"],
                "start_time": [
                    datetime(2014, 9, 30, 23, 0, 0),
                    t_sync,
                    t_sync,
                    datetime(2014, 9, 30, 23, 55, 0),
                ],
                "end_time": [
                    datetime(2014, 9, 30, 23, 5, 0),
                    t_sync + timedelta(seconds=end_a_sec),
                    t_sync + timedelta(seconds=end_b_sec),
                    datetime(2014, 9, 30, 23, 55, 0) + timedelta(seconds=future_dur),
                ],
                "duration_sec": [300, end_a_sec, end_b_sec, future_dur],
                "station_id": pl.Series([0, -1, 1, 2], dtype=pl.Int32),
            }
        )

    f1 = extract_user_features(
        build_sessions(10, 120, 7200), stations, cutoff_time=cutoff
    )
    with_future = pl.concat(
        [
            build_sessions(120, 10, 10800),
            pl.DataFrame(
                {
                    "user_id": ["u1", "u_future"],
                    "start_time": [cutoff, cutoff + timedelta(hours=1)],
                    "end_time": [
                        cutoff + timedelta(minutes=10),
                        cutoff + timedelta(hours=2),
                    ],
                    "duration_sec": [600, 3600],
                    "station_id": pl.Series([2, 1], dtype=pl.Int32),
                }
            ),
        ],
        how="vertical",
    )
    f2 = extract_user_features(with_future, stations, cutoff_time=cutoff)
    empty = extract_user_features(build_sessions(10, 120, 7200).head(0), stations)

    assert f1.schema == empty.schema
    assert len(pl.concat([f1, empty], how="vertical")) == 1
    assert f1.equals(f2)
    assert f1["median_duration_sec"][0] < 600.0
