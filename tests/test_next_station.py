"""Тесты построения пар, разрывов, синхронных стартов и моделей (#6)."""

from datetime import datetime, timedelta

import polars as pl
import pytest

from telecom_ml.tasks.next_station import (
    build_prediction_showcase,
    build_valid_coord_map,
    evaluate_error_slices,
    fit_catboost_reranker,
    fit_transition_tables,
    make_pairs,
    score_baselines_and_models,
)


def _make_sessions(rows: list[tuple[str, datetime, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": [r[0] for r in rows],
            "start_time": [r[1] for r in rows],
            "station_id": pl.Series([r[2] for r in rows], dtype=pl.Int32),
        },
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
    )


def _make_stations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": pl.Series([10, 20, 30, 40, 99], dtype=pl.Int32),
            "latitude": [31.20, 31.21, 31.25, 31.30, 26.00],
            "longitude": [121.40, 121.41, 121.45, 121.50, 103.00],
            "is_valid_shanghai_coord": [True, True, True, True, False],
        }
    )


def test_breaks_on_unknown_and_blackout_even_with_zero_rows_inside_blackout() -> None:
    t0 = datetime(2014, 10, 10, 10, 0)
    blk_s = datetime(2014, 10, 11, 23, 0)
    blk_e = datetime(2014, 10, 12, 23, 0)
    df = _make_sessions(
        [
            # Разрыв через -1
            ("u_unk", t0, 10),
            ("u_unk", t0 + timedelta(minutes=5), -1),
            ("u_unk", t0 + timedelta(minutes=10), 20),
            ("u_unk", t0 + timedelta(minutes=15), 30),
            # Разрыв через blackout при 0 записей внутри сбоя!
            ("u_blk", datetime(2014, 10, 11, 22, 30), 10),
            ("u_blk", datetime(2014, 10, 12, 23, 10), 30),
            ("u_blk", datetime(2014, 10, 12, 23, 20), 40),
        ]
    )
    pairs, stats = make_pairs(df, blackout_start=blk_s, blackout_end=blk_e)

    unk_p = pairs.filter(pl.col("user_id") == "u_unk")
    assert unk_p["current_station_id"].to_list() == [20]
    assert unk_p["next_station_id"].to_list() == [30]
    assert unk_p["prev_station_id"].to_list() == [-1]

    blk_p = pairs.filter(pl.col("user_id") == "u_blk")
    assert blk_p["current_station_id"].to_list() == [30]
    assert blk_p["next_station_id"].to_list() == [40]
    assert blk_p["prev_station_id"].to_list() == [-1]
    assert stats["broken_by_unknown"] == 1
    assert stats["broken_by_blackout"] == 1


def test_simultaneous_starts_same_vs_ambiguous_and_order_invariance() -> None:
    t0 = datetime(2014, 10, 1, 12, 0)
    df = _make_sessions(
        [
            # Одновременный старт на ОДНОЙ БС 10 -> 1 точка, без 0-с петли
            ("u_same", t0, 10),
            ("u_same", t0, 10),
            ("u_same", t0 + timedelta(minutes=5), 20),
            # Одновременный старт на 2 РАЗНЫХ БС (10 и 20) -> рвёт цепь!
            ("u_amb", t0 - timedelta(minutes=5), 30),
            ("u_amb", t0, 10),
            ("u_amb", t0, 20),
            ("u_amb", t0 + timedelta(minutes=5), 40),
        ]
    )
    p_fwd, st_fwd = make_pairs(df)
    p_rev, _ = make_pairs(df.reverse())
    assert p_fwd.equals(p_rev)

    same_p = p_fwd.filter(pl.col("user_id") == "u_same")
    assert same_p.height == 1
    assert same_p["current_station_id"].to_list() == [10]
    assert same_p["next_station_id"].to_list() == [20]

    # Для u_amb: ни 30 -> (10|20), ни (10|20) -> 40 не строятся!
    assert p_fwd.filter(pl.col("user_id") == "u_amb").is_empty()
    assert st_fwd["ambiguous_sim_batches"] == 1
    assert st_fwd["broken_by_ambiguous_sim"] == 1


def test_split_boundaries_and_same_station_run_length() -> None:
    boundary = datetime(2014, 11, 1, 0, 0)
    df = _make_sessions(
        [
            ("u1", boundary - timedelta(minutes=30), 10),
            ("u1", boundary - timedelta(minutes=20), 10),
            ("u1", boundary - timedelta(minutes=10), 10),
            ("u1", boundary, 20),  # пересекает границу!
            ("u2", boundary - timedelta(minutes=20), 30),
            ("u2", boundary - timedelta(minutes=5), 40),
        ]
    )
    pairs, stats = make_pairs(
        df,
        min_start_time=boundary - timedelta(minutes=25),
        max_next_time=boundary,
    )
    # u1: пара (t-20 -> t-10) валидна, same_st_run_len == 2 за счёт прогрева t-30!
    # Пара (t-10 -> boundary) отброшена по max_next_time.
    u1_p = pairs.filter(pl.col("user_id") == "u1")
    assert u1_p.height == 1
    assert u1_p["same_st_run_len"].to_list() == [2]
    assert u1_p["prev_station_id"].to_list() == [10]
    assert stats["exceeds_max_time"] == 1
    assert pairs.height == 2


def test_personalized_markov_reranker_slices_and_showcase() -> None:
    coord_map = build_valid_coord_map(_make_stations())
    assert 99 not in coord_map

    # Две разные привычки на одной и той же БС 10:
    # u_a чередует 10 <-> 20, u_b чередует 10 <-> 30!
    rows: list[tuple[str, datetime, int]] = []
    t_base = datetime(2014, 7, 1, 9, 0)
    for d in range(25):
        ts = t_base + timedelta(days=d)
        rows.extend(
            [
                ("u_a", ts, 10),
                ("u_a", ts + timedelta(minutes=10), 20),
                ("u_b", ts, 10),
                ("u_b", ts + timedelta(minutes=10), 30),
            ]
        )
    # OOF сентябрь + валидация октябрь (плюс холодный пользователь u_new)
    for m_off, month_start in [
        (0, datetime(2014, 9, 1, 9, 0)),
        (1, datetime(2014, 10, 1, 9, 0)),
    ]:
        for d in range(5):
            ts = month_start + timedelta(days=d)
            rows.extend(
                [
                    ("u_a", ts, 10),
                    ("u_a", ts + timedelta(minutes=10), 20),
                    ("u_b", ts, 10),
                    ("u_b", ts + timedelta(minutes=10), 30),
                ]
            )
        if m_off == 1:
            rows.extend(
                [
                    ("u_new", month_start, 10),
                    ("u_new", month_start + timedelta(minutes=10), 20),
                    ("u_new", month_start + timedelta(minutes=20), 40),
                ]
            )

    all_sess = _make_sessions(rows)
    tr_ja, _ = make_pairs(all_sess, max_next_time=datetime(2014, 9, 1))
    tr_sep, _ = make_pairs(
        all_sess,
        min_start_time=datetime(2014, 9, 1),
        max_next_time=datetime(2014, 10, 1),
    )
    tr_full, _ = make_pairs(all_sess, max_next_time=datetime(2014, 10, 1))
    val_p, _ = make_pairs(
        all_sess,
        min_start_time=datetime(2014, 10, 1),
        max_next_time=datetime(2014, 11, 1),
    )

    tbl_ja = fit_transition_tables(tr_ja, max_candidates=5)
    tbl_full = fit_transition_tables(tr_full, max_candidates=5)
    cb = fit_catboost_reranker(tr_sep, tbl_ja, coord_map, iterations=40, seed=42)

    ranked = score_baselines_and_models(val_p, tbl_full, coord_map, reranker=cb)
    ev = evaluate_error_slices(val_p, ranked, tbl_full, top_k=(1, 3, 5))

    # На moved_station персональные модели должны уверенно обходить stay_same (0.0)
    assert ev["slices"]["moved_station"]["stay_same"]["hit_rate@1"] == pytest.approx(
        0.0
    )
    assert ev["slices"]["moved_station"]["pers_eb_markov"]["hit_rate@1"] > 0.7
    assert ev["slices"]["moved_station"]["catboost_reranker"]["hit_rate@1"] > 0.7
    assert ev["counts"]["unseen_user"] == 2
    assert ev["counts"]["unseen_transition"] >= 1

    showcase = build_prediction_showcase(val_p, ranked, tbl_full, top_k=3)
    assert showcase.height == val_p.height
    assert {
        "user_id",
        "start_time",
        "current_station_id",
        "next_station_id",
        "top_k_predictions",
        "history_status",
    }.issubset(set(showcase.columns))

    # Пустые слоты (-1) в reranker должны стоять в конце и иметь скор -1.0
    cb_ids, cb_sc = ranked["catboost_reranker"]
    pad_mask = cb_ids < 0
    assert pad_mask.any()
    assert (cb_sc[pad_mask] == -1.0).all()
    assert (cb_sc[~pad_mask] >= 0.0).all()

    # Пустой DataFrame безопасен
    empty_ranked = score_baselines_and_models(
        val_p.head(0), tbl_full, coord_map, reranker=cb
    )
    empty_ev = evaluate_error_slices(val_p.head(0), empty_ranked, tbl_full)
    assert empty_ev["counts"]["all"] == 0


def test_make_pairs_null_and_negative_station_ids_break_chain() -> None:
    t0 = datetime(2014, 10, 1, 10, 0)
    df = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u2"],
            "start_time": [
                t0,
                t0 + timedelta(minutes=5),
                t0 + timedelta(minutes=10),
                t0,
                t0 + timedelta(minutes=5),
                t0 + timedelta(minutes=10),
            ],
            "station_id": [10, None, 20, 10, -5, 20],
        },
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
    )
    pairs, stats = make_pairs(df)
    assert pairs.is_empty()
    assert stats["unknown_station_batches"] == 2
    assert stats["broken_by_unknown"] == 2


def test_make_pairs_max_next_time_isolates_future_blackout_and_unknown_stats() -> None:
    train_end = datetime(2014, 10, 1, 0, 0)
    blk_s = datetime(2014, 10, 11, 0, 0)
    blk_e = datetime(2014, 10, 13, 0, 0)
    df = _make_sessions(
        [
            # u1 заканчивается в Train, а следующая сессия — после октябрьского сбоя!
            ("u1", datetime(2014, 9, 30, 23, 0), 10),
            ("u1", datetime(2014, 10, 15, 10, 0), 20),
            # u2 заканчивается в Train, а следующая сессия за границей — -1
            ("u2", datetime(2014, 9, 30, 23, 0), 30),
            ("u2", datetime(2014, 10, 2, 10, 0), -1),
        ]
    )
    pairs, stats = make_pairs(
        df,
        max_next_time=train_end,
        blackout_start=blk_s,
        blackout_end=blk_e,
    )
    assert pairs.is_empty()
    assert stats["exceeds_max_time"] == 2
    assert stats["broken_by_blackout"] == 0
    assert stats["broken_by_unknown"] == 0
