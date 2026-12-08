from datetime import datetime, timedelta

import polars as pl
import pytest

from telecom_ml.tasks.user_features import (
    apply_empirical_bayes_smoothing,
    extract_user_features,
    fit_empirical_bayes_priors,
)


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
    assert stat_row["active_handover_rate"] == pytest.approx(0.0)

    # Цепочка 0 -> (-1) -> 2 разорвана; остаётся переход 2 -> 3 (пауза 300с <= 300с)
    broken_row = feat.filter(pl.col("user_id") == "broken_chain").row(0, named=True)
    assert broken_row["unique_stations"] == 3
    assert broken_row["active_handover_rate"] == pytest.approx(1.0)
    assert 10.0 < broken_row["active_handover_km"] < 30.0

    unk_row = feat.filter(pl.col("user_id") == "only_unknown").row(0, named=True)
    assert unk_row["unique_stations"] == 0
    assert unk_row["geo_events"] == 0
    assert unk_row["primary_station_id"] == -1
    assert unk_row["unknown_station_share"] == pytest.approx(1.0)
    assert broken_row["stations_per_geo_day"] == 3.0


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
        "returner_index",
        "workday_online_share",
        "evening_online_share",
        "weekend_online_share",
        "episodes_per_active_day",
        "stations_per_geo_day",
        "median_episode_sec",
    ):
        assert short[invariant_col] == pytest.approx(long[invariant_col], rel=1e-6)
    assert short["stations_per_geo_day"] == 2.0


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
    assert f1["median_episode_sec"][0] <= 300.0


def test_product_features_merge_overlaps_and_slice_online_time_causally() -> None:
    stations = _make_stations()
    # Будний понедельник: два перекрывающихся bearer-соединения через границу 18:00
    # [17:00..19:00] и параллельный [17:00..18:00] + ночной хвост с клиппингом по cutoff
    sessions = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u_future"],
            "start_time": [
                datetime(2014, 6, 2, 17, 0, 0),
                datetime(2014, 6, 2, 17, 0, 0),
                datetime(2014, 6, 2, 23, 30, 0),
                datetime(2014, 6, 3, 2, 0, 0),
            ],
            "end_time": [
                datetime(2014, 6, 2, 19, 0, 0),
                datetime(2014, 6, 2, 18, 0, 0),
                datetime(2014, 6, 3, 5, 0, 0),
                datetime(2014, 6, 3, 3, 0, 0),
            ],
            "station_id": pl.Series([0, 0, 1, 1], dtype=pl.Int32),
        }
    )
    cutoff = datetime(2014, 6, 3, 1, 0, 0)
    f_fwd = extract_user_features(sessions, stations, cutoff_time=cutoff)
    f_rev = extract_user_features(sessions.reverse(), stations, cutoff_time=cutoff)
    empty = extract_user_features(sessions.head(0), stations)

    assert f_fwd.schema == empty.schema
    assert f_fwd.equals(f_rev)
    assert f_fwd["user_id"].to_list() == ["u1"]

    row = f_fwd.row(0, named=True)
    assert row["n_sessions"] == 3
    assert row["n_episodes"] == 2
    assert row["overlap_session_share"] == pytest.approx(1.0 / 3.0)
    assert row["total_online_sec"] == pytest.approx(12600.0)
    assert row["workday_online_share"] == pytest.approx(3600.0 / 12600.0)
    assert row["evening_online_share"] == pytest.approx(5400.0 / 12600.0)
    assert row["night_online_share"] == pytest.approx(3600.0 / 12600.0)
    assert row["work_offwork_km"] > 5.0


def test_product_features_ignore_unknown_day_drift_and_separate_active_handovers() -> (
    None
):
    stations = _make_stations()
    base = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "start_time": [
                datetime(2014, 6, 2, 10, 0, 0),
                # Хэндовер на ходу через 30 секунд (0 -> 1)
                datetime(2014, 6, 2, 10, 10, 30),
                # Смена БС на следующий день (> 300с — не хэндовер в движении)
                datetime(2014, 6, 3, 10, 0, 0),
            ],
            "end_time": [
                datetime(2014, 6, 2, 10, 10, 0),
                datetime(2014, 6, 2, 10, 20, 0),
                datetime(2014, 6, 3, 10, 15, 0),
            ],
            "station_id": pl.Series([0, 1, 0], dtype=pl.Int32),
        }
    )
    # Добавляем два дня только с неизвестной БС (-1) после известных сессий
    with_unknown_days = pl.concat(
        [
            base,
            pl.DataFrame(
                {
                    "user_id": ["u1", "u1"],
                    "start_time": [
                        datetime(2014, 6, 4, 12, 0, 0),
                        datetime(2014, 6, 5, 12, 0, 0),
                    ],
                    "end_time": [
                        datetime(2014, 6, 4, 12, 5, 0),
                        datetime(2014, 6, 5, 12, 5, 0),
                    ],
                    "station_id": pl.Series([-1, -1], dtype=pl.Int32),
                }
            ),
        ],
        how="vertical",
    )

    f_clean = extract_user_features(base, stations).row(0, named=True)
    f_drift = extract_user_features(with_unknown_days, stations).row(0, named=True)

    # Из 2 переходов только первый имеет паузу <= 300с -> active_handover_rate = 0.5
    assert f_clean["active_handover_rate"] == pytest.approx(0.5)
    # При добавлении дней с -1 географические метрики не деградируют
    assert f_clean["stations_per_geo_day"] == pytest.approx(
        f_drift["stations_per_geo_day"]
    )
    assert f_clean["anchor_day_return_rate"] == pytest.approx(
        f_drift["anchor_day_return_rate"]
    )
    assert f_clean["top1_station_share"] == pytest.approx(f_drift["top1_station_share"])
    assert f_clean["handovers_per_online_hour"] == pytest.approx(
        f_drift["handovers_per_online_hour"]
    )


def test_empirical_bayes_smoothing_shrinks_small_samples_toward_train_prior() -> None:
    stations = _make_stations()
    rows = []
    # Надёжная популяция Train со средней долей ночи ~0.0
    for idx in range(6):
        for step in range(6):
            ts = datetime(2014, 6, 2 + step, 12, 0, 0)
            rows.append((f"reg_{idx}", ts, ts + timedelta(minutes=10), step % 2))
    # Малоактивный пользователь с 1 ночной сессией (сырая доля 1.0)
    ts_night = datetime(2014, 6, 2, 2, 0, 0)
    rows.append(("tiny_night", ts_night, ts_night + timedelta(minutes=10), 0))

    sessions = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    feat = extract_user_features(sessions, stations)
    priors = fit_empirical_bayes_priors(feat, min_geo_events=5)
    smoothed = apply_empirical_bayes_smoothing(feat, priors)

    raw_tiny = feat.filter(pl.col("user_id") == "tiny_night")["night_online_share"][0]
    eb_tiny = smoothed.filter(pl.col("user_id") == "tiny_night")["night_online_share"][
        0
    ]
    assert raw_tiny == pytest.approx(1.0)
    assert eb_tiny < 0.25


def test_nested_parallel_bearer_and_ambiguous_multi_bs_starts() -> None:
    stations = _make_stations()
    sessions = pl.DataFrame(
        {
            "user_id": [
                # Сессия [10:00..12:00] на БС 0, внутри пинг [10:01..10:02],
                # и переход на БС 1 в 10:20 (на фоне открытой сессии БС 0)
                "nested_ho",
                "nested_ho",
                "nested_ho",
                # Только коллизии одновременных стартов на разных БС (geo_events = 0)
                "ambig",
                "ambig",
                "ambig",
                "ambig",
                "ambig",
                "ambig",
            ],
            "start_time": [
                datetime(2014, 6, 2, 10, 0, 0),
                datetime(2014, 6, 2, 10, 1, 0),
                datetime(2014, 6, 2, 10, 20, 0),
                datetime(2014, 6, 2, 11, 0, 0),
                datetime(2014, 6, 2, 11, 0, 0),
                datetime(2014, 6, 2, 12, 0, 0),
                datetime(2014, 6, 2, 12, 0, 0),
                datetime(2014, 6, 2, 13, 0, 0),
                datetime(2014, 6, 2, 13, 0, 0),
            ],
            "end_time": [
                datetime(2014, 6, 2, 12, 0, 0),
                datetime(2014, 6, 2, 10, 2, 0),
                datetime(2014, 6, 2, 10, 30, 0),
                datetime(2014, 6, 2, 11, 5, 0),
                datetime(2014, 6, 2, 11, 5, 0),
                datetime(2014, 6, 2, 12, 5, 0),
                datetime(2014, 6, 2, 12, 5, 0),
                datetime(2014, 6, 2, 13, 5, 0),
                datetime(2014, 6, 2, 13, 5, 0),
            ],
            "station_id": pl.Series([0, 0, 1, 0, 1, 1, 2, 0, 2], dtype=pl.Int32),
        }
    )

    feat = extract_user_features(sessions, stations)
    nested = feat.filter(pl.col("user_id") == "nested_ho").row(0, named=True)
    assert nested["active_handover_rate"] == pytest.approx(0.5)
    assert nested["active_handover_km"] > 5.0
    assert nested["returner_index"] == pytest.approx(1.0)

    # Explorer: две близкие БС (0 и 3) + редкий выезд на БС 2 -> s_2 < 0.4
    exp_sess = pl.DataFrame(
        {
            "user_id": ["exp"] * 7,
            "start_time": [datetime(2014, 6, 2, 9 + i, 0, 0) for i in range(7)],
            "end_time": [datetime(2014, 6, 2, 9 + i, 10, 0) for i in range(7)],
            "station_id": pl.Series([0, 0, 0, 3, 3, 3, 2], dtype=pl.Int32),
        }
    )
    exp_row = extract_user_features(exp_sess, stations).row(0, named=True)
    assert 0.05 < exp_row["returner_index"] < 0.40

    ambig = feat.filter(pl.col("user_id") == "ambig").row(0, named=True)
    assert ambig["known_sessions"] == 6
    assert ambig["geo_events"] == 0
    assert ambig["unique_stations"] == 0
    # Неоднозначный профиль с geo_events == 0 не искажает априорную долю top1
    priors = fit_empirical_bayes_priors(feat, min_geo_events=5)
    assert priors["top1_station_share"] == pytest.approx(nested["top1_station_share"])


def test_window_start_clipping_touching_sessions_3h_cap_and_missing_anchors() -> None:
    stations = _make_stations()
    w_start = datetime(2014, 7, 1, 0, 0, 0)
    w_end = datetime(2014, 8, 1, 0, 0, 0)

    sessions = pl.DataFrame(
        {
            "user_id": [
                # До окна и ровно до левой границы -> не попадают в окно июля
                "u_drop",
                "u_drop_edge",
                # Пересекает левую границу [23:30..01:00] + хэндовер в 01:02
                "u_cross",
                "u_cross",
                # Смежные сессии [10:00..11:00] и [11:00..12:00] без перекрытия
                "u_touch",
                "u_touch",
                # 3ч лимит (10800с) против >3ч (14400с); нет будничного якоря
                "u_cap_eve",
                "u_cap_eve",
            ],
            "start_time": [
                datetime(2014, 6, 30, 22, 0, 0),
                datetime(2014, 6, 30, 23, 50, 0),
                datetime(2014, 6, 30, 23, 30, 0),
                datetime(2014, 7, 1, 1, 2, 0),
                datetime(2014, 7, 2, 10, 0, 0),
                datetime(2014, 7, 2, 11, 0, 0),
                datetime(2014, 7, 2, 19, 0, 0),
                datetime(2014, 7, 3, 19, 0, 0),
            ],
            "end_time": [
                datetime(2014, 6, 30, 23, 0, 0),
                datetime(2014, 7, 1, 0, 0, 0),
                datetime(2014, 7, 1, 1, 0, 0),
                datetime(2014, 7, 1, 1, 32, 0),
                datetime(2014, 7, 2, 11, 0, 0),
                datetime(2014, 7, 2, 12, 0, 0),
                datetime(2014, 7, 2, 22, 0, 0),  # ровно 10800 с (capped_3h)
                datetime(2014, 7, 3, 23, 0, 0),  # 14400 с (> 10805 с, не capped_3h)
            ],
            "station_id": pl.Series([0, 0, 0, 1, 0, 0, 0, 1], dtype=pl.Int32),
        }
    )

    feat = extract_user_features(
        sessions, stations, window_start=w_start, cutoff_time=w_end
    )
    assert set(feat["user_id"].to_list()) == {"u_cross", "u_touch", "u_cap_eve"}

    cross = feat.filter(pl.col("user_id") == "u_cross").row(0, named=True)
    # Внутри июля учитывается ровно [00:00..01:00] (3600с) + 1800с второй сессии
    assert cross["total_online_sec"] == pytest.approx(5400.0)
    assert cross["active_days"] == 1
    assert cross["night_online_share"] == pytest.approx(1.0)
    assert cross["n_active_handovers"] == 1
    assert cross["geo_online_hours"] == pytest.approx(1.5)
    assert cross["work_offwork_km"] is None

    touch = feat.filter(pl.col("user_id") == "u_touch").row(0, named=True)
    # Смежные интервалы склеиваются в эпизод 7200с без параллельного наложения
    assert touch["n_episodes"] == 1
    assert touch["total_online_sec"] == pytest.approx(7200.0)
    assert touch["overlap_session_share"] == pytest.approx(0.0)
    assert touch["work_offwork_km"] is None

    cap_eve = feat.filter(pl.col("user_id") == "u_cap_eve").row(0, named=True)
    # Из двух сессий (10800с и 14400с) к 3-часовому лимиту относится только первая
    assert cap_eve["capped_3h_share"] == pytest.approx(0.5)
    assert cap_eve["work_offwork_km"] is None

    # Незавершённая к cutoff_time 5-часовая сессия не считается 3-часовым лимитом
    right_clip_df = pl.DataFrame(
        {
            "user_id": ["u_open"],
            "start_time": [datetime(2014, 7, 31, 21, 0, 0)],
            "end_time": [datetime(2014, 8, 1, 2, 0, 0)],
            "station_id": pl.Series([0], dtype=pl.Int32),
        }
    )
    open_row = extract_user_features(
        right_clip_df, stations, window_start=w_start, cutoff_time=w_end
    ).row(0, named=True)
    assert open_row["capped_3h_share"] == pytest.approx(0.0)

    # Вырезание окна блэкаута [10:00..12:00) клиппирует края и не связывает переход
    blackout_df = pl.DataFrame(
        {
            "user_id": ["u_blk", "u_blk", "u_blk"],
            "start_time": [
                datetime(2014, 7, 5, 9, 30, 0),
                datetime(2014, 7, 5, 10, 30, 0),
                datetime(2014, 7, 5, 11, 30, 0),
            ],
            "end_time": [
                datetime(2014, 7, 5, 10, 30, 0),
                datetime(2014, 7, 5, 11, 0, 0),
                datetime(2014, 7, 5, 12, 30, 0),
            ],
            "station_id": pl.Series([0, 2, 1], dtype=pl.Int32),
        }
    )
    blk_row = extract_user_features(
        blackout_df,
        stations,
        window_start=w_start,
        cutoff_time=w_end,
        exclude_window=(datetime(2014, 7, 5, 10, 0, 0), datetime(2014, 7, 5, 12, 0, 0)),
    ).row(0, named=True)
    assert blk_row["total_online_sec"] == pytest.approx(3600.0)
    assert blk_row["n_transitions"] == 0


def test_exclude_window_causal_cutoff_session_counts_and_active_days() -> None:
    stations = _make_stations()
    excl = (datetime(2014, 7, 5, 10, 0, 0), datetime(2014, 7, 5, 12, 0, 0))

    # 1. cutoff внутри exclude_window не создаёт фантомный фрагмент после cutoff
    cutoff_mid = datetime(2014, 7, 5, 10, 30, 0)
    s_long = pl.DataFrame(
        {
            "user_id": ["u1"],
            "start_time": [datetime(2014, 7, 5, 10, 10, 0)],
            "end_time": [datetime(2014, 7, 5, 13, 0, 0)],
            "station_id": pl.Series([0], dtype=pl.Int32),
        }
    )
    s_short = s_long.with_columns(
        pl.lit(datetime(2014, 7, 5, 11, 0, 0)).alias("end_time")
    )
    f_long = extract_user_features(
        s_long, stations, cutoff_time=cutoff_mid, exclude_window=excl
    )
    f_short = extract_user_features(
        s_short, stations, cutoff_time=cutoff_mid, exclude_window=excl
    )
    assert f_long.is_empty()
    assert f_long.equals(f_short)

    # Префрагмент целиком до window_start удаляется, а нулевой пинг внутри окна остаётся
    pre_and_zero = pl.DataFrame(
        {
            "user_id": ["u_pre", "u_zero"],
            "start_time": [
                datetime(2014, 7, 5, 9, 30, 0),
                datetime(2014, 7, 5, 12, 30, 0),
            ],
            "end_time": [
                datetime(2014, 7, 5, 11, 30, 0),
                datetime(2014, 7, 5, 12, 30, 0),
            ],
            "station_id": pl.Series([0, 0], dtype=pl.Int32),
        }
    )
    f_pz = extract_user_features(
        pre_and_zero,
        stations,
        window_start=datetime(2014, 7, 5, 11, 0, 0),
        cutoff_time=datetime(2014, 7, 5, 15, 0, 0),
        exclude_window=excl,
    )
    assert f_pz["user_id"].to_list() == ["u_zero"]
    assert f_pz["active_days"][0] == 1

    # 2. Разрезанная exclude_window сессия + нулевой пинг: n_sessions=2, zero_ping=0.5,
    # geo_events не удваивается и не создаёт ложный дневной якорь в b_end
    split_sess = pl.DataFrame(
        {
            "user_id": ["u_sp", "u_sp"],
            "start_time": [
                datetime(2014, 7, 7, 7, 30, 0),
                datetime(2014, 7, 7, 20, 0, 0),
            ],
            "end_time": [
                datetime(2014, 7, 7, 12, 30, 0),
                datetime(2014, 7, 7, 20, 0, 0),
            ],
            "station_id": pl.Series([0, 0], dtype=pl.Int32),
        }
    )
    excl_mon = (datetime(2014, 7, 7, 10, 0, 0), datetime(2014, 7, 7, 12, 0, 0))
    sp_row = extract_user_features(split_sess, stations, exclude_window=excl_mon).row(
        0, named=True
    )
    assert sp_row["n_sessions"] == 2
    assert sp_row["known_sessions"] == 2
    assert sp_row["geo_events"] == 2
    assert sp_row["n_episodes"] == 3
    assert sp_row["zero_ping_share"] == pytest.approx(0.5)
    assert sp_row["total_online_sec"] == pytest.approx(10800.0)
    assert sp_row["work_offwork_km"] is None

    # Окончание внутри exclude_window цензурируется и не влияет на capped_3h_share
    cens_a = pl.DataFrame(
        {
            "user_id": ["u_cens"],
            "start_time": [datetime(2014, 7, 5, 7, 20, 0)],
            "end_time": [datetime(2014, 7, 5, 10, 20, 0)],
            "station_id": pl.Series([0], dtype=pl.Int32),
        }
    )
    cens_b = cens_a.with_columns(
        pl.lit(datetime(2014, 7, 5, 10, 40, 0)).alias("end_time")
    )
    assert extract_user_features(cens_a, stations, exclude_window=excl).equals(
        extract_user_features(cens_b, stations, exclude_window=excl)
    )

    # 3. active_days и geo_active_days (в т.ч. для Datetime("ms")): сессия 23:00–01:00
    # эквивалентна двум смежным в полночь; правая граница 00:00 не захватывает сутки
    midnight_df = pl.DataFrame(
        {
            "user_id": ["u_one", "u_two", "u_two", "u_end_mid"],
            "start_time": pl.Series(
                [
                    datetime(2014, 7, 1, 23, 0, 0),
                    datetime(2014, 7, 1, 23, 0, 0),
                    datetime(2014, 7, 2, 0, 0, 0),
                    datetime(2014, 7, 1, 23, 0, 0),
                ],
                dtype=pl.Datetime("ms"),
            ),
            "end_time": pl.Series(
                [
                    datetime(2014, 7, 2, 1, 0, 0),
                    datetime(2014, 7, 2, 0, 0, 0),
                    datetime(2014, 7, 2, 1, 0, 0),
                    datetime(2014, 7, 2, 0, 0, 0),
                ],
                dtype=pl.Datetime("ms"),
            ),
            "station_id": pl.Series([0, 0, 0, 0], dtype=pl.Int32),
        }
    )
    m_feat = extract_user_features(midnight_df, stations)
    r_one = m_feat.filter(pl.col("user_id") == "u_one").row(0, named=True)
    r_two = m_feat.filter(pl.col("user_id") == "u_two").row(0, named=True)
    r_mid = m_feat.filter(pl.col("user_id") == "u_end_mid").row(0, named=True)
    assert r_one["active_days"] == 2
    assert r_one["geo_active_days"] == 2
    assert r_two["active_days"] == 2
    assert r_two["geo_active_days"] == 2
    assert r_one["online_min_per_active_day"] == pytest.approx(60.0)
    assert r_two["online_min_per_active_day"] == pytest.approx(60.0)
    assert r_mid["active_days"] == 1
    assert r_mid["geo_active_days"] == 1
    assert r_mid["online_min_per_active_day"] == pytest.approx(60.0)
