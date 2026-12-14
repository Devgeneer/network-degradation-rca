from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from telecom_ml.tasks.anomalies import (
    build_incident_explanations,
    build_station_audit_table,
    build_station_topology,
    calibrate_incident_threshold,
    deduplicate_user_incidents,
    detect_collective_network_events,
    fit_anomaly_reference,
    haversine_scalar,
    inject_raw_cell_outage,
    replay_causal_transitions,
    score_transitions,
)


def _make_stations() -> pl.DataFrame:
    # 5 валидных станций Шанхая + 1 невалидная вне Шанхая (station_id = 5)
    return pl.DataFrame(
        {
            "station_id": pl.Series([0, 1, 2, 3, 4, 5], dtype=pl.Int32),
            "latitude": [31.200, 31.205, 31.210, 31.380, 31.420, 26.100],
            "longitude": [121.400, 121.405, 121.410, 121.600, 121.650, 103.000],
            "is_valid_shanghai_coord": [True, True, True, True, True, False],
            "imputed_lat": [None, None, None, None, None, 31.202],
            "imputed_lon": [None, None, None, None, None, 121.402],
            "imputation_neighbors": pl.Series([0, 0, 0, 0, 0, 20], dtype=pl.UInt32),
        }
    )


def test_topology_and_renormalized_spatial_prior_sum_to_one() -> None:
    topo = build_station_topology(_make_stations(), k_nn=3, spatial_decay_km=6.0)
    assert len(topo.valid_st_ids) == 5
    assert 5 not in topo.coord_map
    assert topo.r_local_map[0] < topo.r_local_map[3]

    # Проверяем, что P_spatial(B | A) (по haversine) суммируется строго к 1.0
    for sid_a in topo.valid_st_ids.tolist():
        z_a = topo.spatial_norm_const[int(sid_a)]
        probs = []
        for sid_b in topo.valid_st_ids.tolist():
            if sid_b == sid_a:
                continue
            d_ab = haversine_scalar(
                *topo.coord_map[int(sid_a)], *topo.coord_map[int(sid_b)]
            )
            probs.append(float(np.exp(-d_ab / 6.0) / z_a))
        assert sum(probs) == pytest.approx(1.0, rel=1e-12)


def test_replay_breaks_on_unknown_blackout_sim_batch_and_nested_overlaps() -> None:
    topo = build_station_topology(_make_stations(), k_nn=3)
    blk = (datetime(2014, 10, 11, 23, 0, 0), datetime(2014, 10, 12, 23, 0, 0))

    sessions = pl.DataFrame(
        {
            "user_id": [
                # 1. Разрыв через station_id == -1: переход 0 -> 4 не строится
                "u_gap",
                "u_gap",
                "u_gap",
                # 2. Одновременный старт на БС 0 и БС 3 -> батч без end_time sort
                "u_sim",
                "u_sim",
                "u_sim",
                # 3. Вложенная сессия: 0 открыта [10:00..11:00], 3 [10:05..10:10],
                #    повтор 3 [10:15..10:20] всё ещё перекрывается с 0!
                "u_nest",
                "u_nest",
                "u_nest",
                # 4. Закрытие ровно в момент нового старта (10:10 == 10:10)
                "u_edge",
                "u_edge",
                # 5. Сброс цепочки через blackout
                "u_blk",
                "u_blk",
            ],
            "start_time": [
                datetime(2014, 10, 1, 10, 0, 0),
                datetime(2014, 10, 1, 10, 0, 30),
                datetime(2014, 10, 1, 10, 1, 0),
                datetime(2014, 10, 2, 10, 0, 0),
                datetime(2014, 10, 2, 10, 0, 0),
                datetime(2014, 10, 2, 10, 10, 0),
                datetime(2014, 10, 3, 10, 0, 0),
                datetime(2014, 10, 3, 10, 5, 0),
                datetime(2014, 10, 3, 10, 15, 0),
                datetime(2014, 10, 4, 10, 0, 0),
                datetime(2014, 10, 4, 10, 10, 0),
                datetime(2014, 10, 11, 22, 50, 0),
                datetime(2014, 10, 12, 23, 10, 0),
            ],
            "end_time": [
                datetime(2014, 10, 1, 10, 0, 20),
                datetime(2014, 10, 1, 10, 0, 40),
                datetime(2014, 10, 1, 10, 5, 0),
                datetime(2014, 10, 2, 10, 2, 0),
                datetime(2014, 10, 2, 10, 5, 0),
                datetime(2014, 10, 2, 10, 15, 0),
                datetime(2014, 10, 3, 11, 0, 0),
                datetime(2014, 10, 3, 10, 10, 0),
                datetime(2014, 10, 3, 10, 20, 0),
                datetime(2014, 10, 4, 10, 10, 0),
                datetime(2014, 10, 4, 10, 15, 0),
                datetime(2014, 10, 11, 22, 55, 0),
                datetime(2014, 10, 12, 23, 20, 0),
            ],
            "station_id": pl.Series(
                [0, -1, 4, 0, 3, 1, 0, 3, 3, 0, 3, 0, 4], dtype=pl.Int32
            ),
        }
    )

    tr_fwd = replay_causal_transitions(sessions, topo, blackout_window=blk)
    tr_rev = replay_causal_transitions(sessions.reverse(), topo, blackout_window=blk)
    assert tr_fwd.equals(tr_rev)

    # 1. Разрыв через -1 -> 0 переходов для u_gap (остаются только наблюдения)
    assert tr_fwd.filter(
        (pl.col("user_id") == "u_gap") & (pl.col("event_kind") == "transition")
    ).is_empty()

    # 2. Одновременный старт -> simultaneous_multi_bs, разрыв цепочки до БС 1,
    #    но перекрытие БС 1 с всё ещё открытой БС 3 не теряется (если открыта)
    sim_rows = tr_fwd.filter(pl.col("user_id") == "u_sim").sort("t_s")
    assert sim_rows["event_kind"].to_list() == ["simultaneous_multi_bs", "observation"]
    assert sim_rows["is_sim_multi_bs"][0] == 1
    assert sim_rows["active_diff_km"][0] > 20.0

    # 3. Вложенная открытая сессия 0 поймана даже на повторе 3 -> 3!
    nest_rows = tr_fwd.filter(
        (pl.col("user_id") == "u_nest") & (pl.col("event_kind") != "observation")
    ).sort("t_s")
    assert len(nest_rows) == 2
    assert nest_rows["event_kind"].to_list() == ["transition", "active_overlap_only"]
    assert nest_rows["active_diff_km"][1] > 20.0

    # 4. Закрытие ровно в момент нового старта (end == start) -> active_diff_km == 0
    edge_rows = tr_fwd.filter(
        (pl.col("user_id") == "u_edge") & (pl.col("event_kind") == "transition")
    )
    assert len(edge_rows) == 1
    assert edge_rows["active_diff_km"][0] == pytest.approx(0.0)

    # 5. Через blackout цепочка разорвана (0 переходов)
    assert tr_fwd.filter(
        (pl.col("user_id") == "u_blk") & (pl.col("event_kind") == "transition")
    ).is_empty()


def test_same_station_rollover_no_switch_and_compressed_aba_return_at_a() -> None:
    topo = build_station_topology(_make_stations(), k_nn=3)
    # 06:59->07:00 повтор на БС 0 (не смена), затем 0 -> 3 -> 3 -> 0 (возврат A->B+->A)
    sessions = pl.DataFrame(
        {
            "user_id": ["u1"] * 5,
            "start_time": [
                datetime(2014, 9, 2, 6, 55, 0),
                datetime(2014, 9, 2, 7, 0, 0),
                datetime(2014, 9, 2, 7, 5, 0),
                datetime(2014, 9, 2, 7, 8, 0),
                datetime(2014, 9, 2, 7, 12, 0),
            ],
            "end_time": [
                datetime(2014, 9, 2, 6, 59, 59),
                datetime(2014, 9, 2, 7, 4, 0),
                datetime(2014, 9, 2, 7, 7, 0),
                datetime(2014, 9, 2, 7, 11, 0),
                datetime(2014, 9, 2, 7, 20, 0),
            ],
            "station_id": pl.Series([0, 0, 3, 3, 0], dtype=pl.Int32),
        }
    )
    tr = (
        replay_causal_transitions(sessions, topo)
        .filter(pl.col("event_kind") == "transition")
        .sort("t_s")
    )
    # Должно быть ровно 2 фактические смены: 0->3 в 07:05 и 3->0 в 07:12
    assert len(tr) == 2
    assert tr["n_switches_1h"].to_list() == [1, 2]
    assert tr["n_reversals_1h"].to_list() == [0, 1]
    assert tr["is_rollover_window"].to_list() == [1, 0]
    # Возврат A->B+->A срабатывает СТРОГО на возврате в A (07:12), не на B (07:05)!
    assert tr["is_aba_return"].to_list() == [0, 1]


def test_cold_user_abstains_and_incident_dedup_and_collective_three_way() -> None:
    st_df = _make_stations()
    topo = build_station_topology(st_df, k_nn=3)
    rows: list[tuple[str, datetime, datetime, int, float, float]] = []

    # 24 дня июня: 12 пользователей на БС 0..1 в часы 10:00 и 11:00 (база 2h Poisson)
    for d in range(1, 25):
        for hr in (10, 11):
            for u_i in range(12):
                ts = datetime(2014, 6, d, hr, u_i, 0)
                st_id = 0 if u_i < 8 else 1
                la, lo = topo.coord_map[st_id]
                rows.append(
                    (f"warm_{u_i}", ts, ts + timedelta(minutes=5), st_id, la, lo)
                )

    # Июль: 1 июля штатно; 2 июля 10:00–12:00 все 8 абонентов БС 0 ушли на БС 1
    for hr in (10, 11):
        for u_i in range(12):
            ts = datetime(2014, 7, 1, hr, u_i, 0)
            st_id = 0 if u_i < 8 else 1
            la, lo = topo.coord_map[st_id]
            rows.append((f"warm_{u_i}", ts, ts + timedelta(minutes=5), st_id, la, lo))
        for u_i in range(12):
            ts = datetime(2014, 7, 2, hr, u_i, 0)
            la, lo = topo.coord_map[1]
            rows.append((f"warm_{u_i}", ts, ts + timedelta(minutes=5), 1, la, lo))

    # Холодный пользователь в июле
    rows.append(
        (
            "cold_u",
            datetime(2014, 7, 1, 11, 0, 0),
            datetime(2014, 7, 1, 11, 1, 0),
            0,
            31.200,
            121.400,
        )
    )
    rows.append(
        (
            "cold_u",
            datetime(2014, 7, 1, 11, 2, 0),
            datetime(2014, 7, 1, 11, 5, 0),
            3,
            31.380,
            121.600,
        )
    )

    sess = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
        },
        orient="row",
    )
    tr = replay_causal_transitions(sess, topo)
    ref = fit_anomaly_reference(
        sess, tr, topo, datetime(2014, 6, 1), datetime(2014, 7, 1), min_warm_sessions=20
    )
    scored = score_transitions(
        tr.filter(pl.col("start_time") >= datetime(2014, 7, 1)), ref, topo
    )
    cold_row = scored.filter(
        (pl.col("user_id") == "cold_u") & (pl.col("event_kind") == "transition")
    ).row(0, named=True)
    assert cold_row["history_status"] == "abstain"
    assert cold_row["spatial_route_score"] is None or np.isnan(
        cold_row["spatial_route_score"]
    )
    assert cold_row["temporal_context_score"] is None or np.isnan(
        cold_row["temporal_context_score"]
    )
    assert cold_row["kinematic_score"] > 100.0

    # Нулевой floor-бюджет (10 * 2 / 1000 = 0.02 -> 0) даёт бесконечный порог,
    # а бюджет 500 user-days * 2 / 1000 = 1 -> ровно 1 инцидент.
    assert calibrate_incident_threshold(
        scored, "kinematic_score", active_users_days=10.0, dedup_unit="day"
    ) == float("inf")
    thr = calibrate_incident_threshold(
        scored, "kinematic_score", active_users_days=500.0, dedup_unit="day"
    )
    incs = deduplicate_user_incidents(
        scored, "kinematic_score", thr, channel_name="kinematic", dedup_unit="day"
    )
    assert len(incs) == 1

    # Одночасовой онлайн-вызов (11:00..12:00) прогревает 10:00 и всё равно ловит отказ!
    h_1h, out_1h = detect_collective_network_events(
        sess,
        topo,
        datetime(2014, 6, 1),
        datetime(2014, 7, 1),
        datetime(2014, 7, 2, 11, 0),
        datetime(2014, 7, 2, 12, 0),
        local_min_lam_2h=8.0,
        local_fdr_alpha=0.05,
        local_poisson_p_max=5e-4,
    )
    assert len(h_1h) == 1
    assert out_1h["station_id"].to_list() == [0]

    # Коллективный слой: 2 июля 10–12ч ловится отказ БС 0 + переток на БС 1!
    hourly, outages = detect_collective_network_events(
        sess,
        topo,
        datetime(2014, 6, 1),
        datetime(2014, 7, 1),
        datetime(2014, 7, 1, 10, 0),
        datetime(2014, 7, 2, 12, 0),
        local_min_lam_2h=8.0,
        local_fdr_alpha=0.05,
        local_poisson_p_max=5e-4,
    )
    assert len(hourly) == 26
    out_hit = outages.filter(
        (pl.col("hr_bin") == datetime(2014, 7, 2, 11, 0)) & (pl.col("station_id") == 0)
    )
    assert len(out_hit) == 1
    assert out_hit["has_neighbor_spillover"][0] is True
    assert out_hit["q_fdr"][0] <= 0.05

    # Сквозной инжектор отказа БС меняет сырые строки и не оставляет хвост на БС 0
    inj = inject_raw_cell_outage(
        sess.filter(pl.col("start_time") >= datetime(2014, 7, 1)),
        topo,
        ref.emp_nbr_pairs,
        target_station=0,
        outage_start=datetime(2014, 7, 1, 10, 0),
        duration_hours=1,
        drop_fraction=1.0,
        spill_fraction=0.25,
        policy="nearest_neighbor",
    )
    assert inj.filter(
        (pl.col("station_id") == 0)
        & (pl.col("start_time") < datetime(2014, 7, 1, 11, 0))
    ).is_empty()


def test_review_regressions_queues_overlaps_temporal_ties_and_causality() -> None:
    topo = build_station_topology(_make_stations(), k_nn=3)

    # 1. Очистка sw_q/st_q на -1 (A->B->-1->B->A не создаёт ложный разворот)
    # 2. Открытая сессия из одновременного батча ловит последующее перекрытие
    # 3. Батч (0, 1) при открытой далёкой 3 выбирает максимальное превышение (3, 0/1)
    # 4. Смешанный батч (3 + -1) сохраняет открытую сессию 3 для будущего перекрытия
    # 5. Разрыв через blackout по дефолту без записей внутри окна
    sess = pl.DataFrame(
        {
            "user_id": [
                # u_q: 0 -> 1 -> -1 -> 1 -> 0 (ожидаем n_reversals_1h == 0)
                "u_q",
                "u_q",
                "u_q",
                "u_q",
                "u_q",
                # u_sim_open: 3 открыта [10:00..11:00], батч (0, 1) [10:05..10:40],
                # затем 4 в 10:15 (перекрытие с 0/1/3 даже при last_st == -1!)
                "u_sim_open",
                "u_sim_open",
                "u_sim_open",
                "u_sim_open",
                # u_mix: (3, -1) в 10:00 [10:00..11:00], затем 0 в 10:10 -> перекрытие!
                "u_mix",
                "u_mix",
                "u_mix",
                # u_blk_def: 11 окт 22:00 -> 13 окт 00:00 (0 записей внутри сбоя)
                "u_blk_def",
                "u_blk_def",
            ],
            "start_time": [
                datetime(2014, 9, 5, 10, 0),
                datetime(2014, 9, 5, 10, 5),
                datetime(2014, 9, 5, 10, 10),
                datetime(2014, 9, 5, 10, 15),
                datetime(2014, 9, 5, 10, 20),
                datetime(2014, 9, 5, 10, 0),
                datetime(2014, 9, 5, 10, 5),
                datetime(2014, 9, 5, 10, 5),
                datetime(2014, 9, 5, 10, 15),
                datetime(2014, 9, 5, 10, 0),
                datetime(2014, 9, 5, 10, 0),
                datetime(2014, 9, 5, 10, 10),
                datetime(2014, 10, 11, 22, 0),
                datetime(2014, 10, 13, 0, 0),
            ],
            "end_time": [
                datetime(2014, 9, 5, 10, 2),
                datetime(2014, 9, 5, 10, 7),
                datetime(2014, 9, 5, 10, 12),
                datetime(2014, 9, 5, 10, 17),
                datetime(2014, 9, 5, 10, 22),
                datetime(2014, 9, 5, 11, 0),
                datetime(2014, 9, 5, 10, 40),
                datetime(2014, 9, 5, 10, 40),
                datetime(2014, 9, 5, 10, 20),
                datetime(2014, 9, 5, 11, 0),
                datetime(2014, 9, 5, 10, 5),
                datetime(2014, 9, 5, 10, 15),
                datetime(2014, 10, 11, 22, 10),
                datetime(2014, 10, 13, 0, 10),
            ],
            "station_id": pl.Series(
                [0, 1, -1, 1, 0, 3, 0, 1, 4, 3, -1, 0, 0, 4], dtype=pl.Int32
            ),
        }
    )
    tr = replay_causal_transitions(sess, topo)

    # 1. Нет ложного разворота после -1
    uq_tr = tr.filter(
        (pl.col("user_id") == "u_q") & (pl.col("event_kind") == "transition")
    ).sort("t_s")
    assert uq_tr["n_switches_1h"].to_list() == [1, 1]
    assert uq_tr["n_reversals_1h"].to_list() == [0, 0]

    # 2 & 3. Батч (0,1) при открытой 3 фиксирует дальнее перекрытие с 3 (excess > 5 км,
    #        в то время как между 0 и 1 excess == 0), а старт на 4 в 10:15 ловит
    #        active_overlap_only с открытой 0 даже при last_st == -1!
    us = tr.filter(pl.col("user_id") == "u_sim_open").sort("t_s")
    sim_row = us.filter(pl.col("event_kind") == "simultaneous_multi_bs").row(
        0, named=True
    )
    assert sim_row["prev_st"] == 3
    assert sim_row["overlap_excess_km"] > 5.0
    ov_after = us.filter(pl.col("event_kind") == "active_overlap_only")
    assert len(ov_after) == 1
    assert ov_after["overlap_excess_km"][0] > 5.0

    # 4. Смешанный батч (3, -1) сохраняет 3 открытой -> перекрытие в 10:10 поймано
    um = tr.filter(
        (pl.col("user_id") == "u_mix") & (pl.col("event_kind") == "active_overlap_only")
    )
    assert len(um) == 1
    assert um["overlap_excess_km"][0] > 5.0

    # 5. Дефолтный blackout разрывает цепочку даже при 0 записях внутри сбоя
    assert tr.filter(
        (pl.col("user_id") == "u_blk_def") & (pl.col("event_kind") == "transition")
    ).is_empty()

    # 6. Пустой score_transitions сохраняет схему и не ломает калибровку/дедупликацию
    ref_empty = fit_anomaly_reference(
        sess, tr, topo, datetime(2014, 9, 1), datetime(2014, 9, 5)
    )
    sc_empty = score_transitions(tr.head(0), ref_empty, topo)
    assert "spatial_route_score" in sc_empty.columns
    assert "temporal_context_score" in sc_empty.columns
    assert "day_bin" in sc_empty.columns
    assert calibrate_incident_threshold(
        sc_empty, "kinematic_score", active_users_days=10.0
    ) == float("inf")
    assert deduplicate_user_incidents(
        sc_empty, "kinematic_score", 1.0, channel_name="kinematic"
    ).is_empty()

    # 7. Граничные совпадения при калибровке НЕ превышают бюджет
    tied = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(6)],
            "start_time": [datetime(2014, 9, 1, 10, i) for i in range(6)],
            "t_s": list(range(6)),
            "hr_bin": [datetime(2014, 9, 1, 10, 0)] * 6,
            "day_bin": [datetime(2014, 9, 1).date()] * 6,
            "oscillation_score": [10.0, 10.0, 5.0, 5.0, 5.0, 1.0],
        }
    )
    # Бюджет = 3, граница попадает в тройку 5.0 -> порог 10.0 (итого 2 <= 3)
    thr_tie = calibrate_incident_threshold(
        tied,
        "oscillation_score",
        active_users_days=1500.0,
        target_incidents_per_1k_user_days=2.0,
    )
    assert thr_tie == 10.0
    assert (
        len(
            deduplicate_user_incidents(
                tied, "oscillation_score", thr_tie, channel_name="osc"
            )
        )
        <= 3
    )

    # 8. Проверка валидации нечасовых границ, неизвестной политики и отсутствия целей
    with pytest.raises(ValueError, match="whole hour"):
        detect_collective_network_events(
            sess,
            topo,
            datetime(2014, 9, 1, 0, 30),
            datetime(2014, 9, 2, 0, 0),
            datetime(2014, 9, 2, 0, 0),
            datetime(2014, 9, 3, 0, 0),
        )
    with pytest.raises(ValueError, match="Unknown outage policy"):
        inject_raw_cell_outage(
            sess.with_columns(
                pl.lit(31.2).alias("latitude"), pl.lit(121.4).alias("longitude")
            ),
            topo,
            frozenset(),
            target_station=0,
            outage_start=datetime(2014, 9, 5, 10, 0),
            policy="typo_policy",
        )


def test_same_station_night_observation_and_causal_blackout_stability() -> None:
    topo = build_station_topology(_make_stations(), k_nn=3)
    rows: list[tuple[str, datetime, datetime, int]] = []
    # Тёплый дневной абонент: 25 сессий только на БС 0 в 12:00 (плюс фон на БС 0 ночью)
    for d in range(1, 26):
        ts = datetime(2014, 6, d, 12, 0, 0)
        rows.append(("diurnal_u", ts, ts + timedelta(minutes=10), 0))
        ts_bg = datetime(2014, 6, d, 2, 0, 0)
        rows.append(("night_bg", ts_bg, ts_bg + timedelta(minutes=10), 1))
        for k in range(5):
            ts_c = datetime(2014, 6, d, 10, k, 0)
            rows.append((f"city_{k}", ts_c, ts_c + timedelta(minutes=5), 0))
            ts_c2 = datetime(2014, 6, d, 11, k, 0)
            rows.append((f"city_{k}", ts_c2, ts_c2 + timedelta(minutes=5), 0))
    # 1 июля в 02:30 дневной абонент появляется ТОЛЬКО на той же БС 0 (0 смен БС!)
    rows.append(
        ("diurnal_u", datetime(2014, 7, 1, 2, 30), datetime(2014, 7, 1, 2, 40), 0)
    )
    sess = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    tr = replay_causal_transitions(sess, topo, blackout_window=None)
    # Исключаем праздник 20 июня -> переход через границу праздника не попадёт в ref
    ref = fit_anomaly_reference(
        sess,
        tr,
        topo,
        datetime(2014, 6, 1),
        datetime(2014, 7, 1),
        exclude_windows=[(datetime(2014, 6, 20), datetime(2014, 6, 21))],
        min_warm_sessions=20,
    )
    scored = score_transitions(
        tr.filter(
            (pl.col("user_id") == "diurnal_u")
            & (pl.col("start_time") >= datetime(2014, 7, 1))
        ),
        ref,
        topo,
    )
    assert len(scored) == 1
    assert scored["event_kind"][0] == "observation"
    assert scored["temporal_context_score"][0] > 1.0

    # Каузальность blackout: статус закрытого часа 10:00 НЕ меняется при приходе 11:00!
    h_1hr, _ = detect_collective_network_events(
        sess,
        topo,
        datetime(2014, 6, 1),
        datetime(2014, 7, 1),
        datetime(2014, 7, 1, 10, 0),
        datetime(2014, 7, 1, 11, 0),
    )
    h_2hr, _ = detect_collective_network_events(
        sess,
        topo,
        datetime(2014, 6, 1),
        datetime(2014, 7, 1),
        datetime(2014, 7, 1, 10, 0),
        datetime(2014, 7, 1, 12, 0),
    )
    assert h_1hr["network_regime"][0] == "collector_blackout_suspect"
    assert h_2hr["network_regime"].to_list() == [
        "collector_blackout_suspect",
        "collector_blackout",
    ]
    assert h_2hr["is_collector_blackout_retro"].to_list() == [True, True]


def test_round2_review_fixes_del_fallback_blackouts_overlap_src_route_and_warmup() -> (
    None
):
    # 1. Вырожденные (коллинеарные) станции -> резервный k-NN граф не пуст
    collinear = pl.DataFrame(
        {
            "station_id": pl.Series([0, 1, 2, 3], dtype=pl.Int32),
            "latitude": [31.20, 31.20, 31.20, 31.20],
            "longitude": [121.40, 121.41, 121.42, 121.43],
            "is_valid_shanghai_coord": [True, True, True, True],
        }
    )
    topo_col = build_station_topology(collinear, k_nn=2)
    assert len(topo_col.voronoi_edges) > 0

    topo = build_station_topology(_make_stations(), k_nn=3)

    # 2. Раздельные blackout через is_collection_blackout не сливаются в min/max
    # 3. Открытая сессия после батча сбрасывается через blackout (last_st == -1)
    # 4. Одновременный батч после паузы > 1ч получает n_switches_1h == 0
    # 5. A->B->C при открытой A сохраняет prev_st=B, station_id=C, overlap_source_st=A
    sess = pl.DataFrame(
        {
            "user_id": [
                # Два раздельных сбоя 1 и 5 сентября + нормальный переход 3 сентября
                "u_sep_blk",
                "u_sep_blk",
                "u_sep_blk",
                "u_sep_blk",
                # Одновременный батч до сбоя (открыт до 6 сент) -> старт после сбоя
                "u_sim_blk",
                "u_sim_blk",
                "u_sim_blk",
                # Переход 0->1 в 10:00, пауза 2ч, затем батч (0, 3) в 12:30
                "u_stale_q",
                "u_stale_q",
                "u_stale_q",
                "u_stale_q",
                # A=0 открыта [10:00..11:00], B=1 [10:05..10:06], C=3 [10:10..10:15]
                "u_abc",
                "u_abc",
                "u_abc",
            ],
            "start_time": [
                datetime(2014, 9, 1, 10, 0),
                datetime(2014, 9, 3, 10, 0),
                datetime(2014, 9, 3, 10, 5),
                datetime(2014, 9, 5, 10, 0),
                datetime(2014, 9, 1, 9, 0),
                datetime(2014, 9, 1, 9, 0),
                datetime(2014, 9, 2, 9, 0),
                datetime(2014, 9, 3, 10, 0),
                datetime(2014, 9, 3, 10, 5),
                datetime(2014, 9, 3, 12, 30),
                datetime(2014, 9, 3, 12, 30),
                datetime(2014, 9, 4, 10, 0),
                datetime(2014, 9, 4, 10, 5),
                datetime(2014, 9, 4, 10, 10),
            ],
            "end_time": [
                datetime(2014, 9, 1, 10, 5),
                datetime(2014, 9, 3, 10, 2),
                datetime(2014, 9, 3, 10, 10),
                datetime(2014, 9, 5, 10, 5),
                datetime(2014, 9, 6, 9, 0),
                datetime(2014, 9, 6, 9, 0),
                datetime(2014, 9, 2, 9, 10),
                datetime(2014, 9, 3, 10, 2),
                datetime(2014, 9, 3, 10, 7),
                datetime(2014, 9, 3, 12, 35),
                datetime(2014, 9, 3, 12, 35),
                datetime(2014, 9, 4, 11, 0),
                datetime(2014, 9, 4, 10, 6),
                datetime(2014, 9, 4, 10, 15),
            ],
            "station_id": pl.Series(
                [0, 0, 1, 0, 0, 3, 4, 0, 1, 0, 3, 0, 1, 3], dtype=pl.Int32
            ),
            "is_collection_blackout": [
                True,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
            ],
        }
    )
    tr = replay_causal_transitions(sess, topo, blackout_window=None)

    # 2. Переход 3 сентября между двумя сбоями СОХРАНЁН
    assert (
        tr.filter(
            (pl.col("user_id") == "u_sep_blk") & (pl.col("event_kind") == "transition")
        ).height
        == 1
    )

    # 3. После сбоя 1 сент открытая сессия от батча сброшена -> 0 перекрытий 2 сент
    assert (
        tr.filter(
            (pl.col("user_id") == "u_sim_blk")
            & (pl.col("start_time") >= datetime(2014, 9, 2))
            & (pl.col("overlap_excess_km") > 0.0)
        ).height
        == 0
    )

    # 4. Батч в 12:30 (спустя >2ч) имеет n_switches_1h == 0
    stale_sim = tr.filter(
        (pl.col("user_id") == "u_stale_q")
        & (pl.col("event_kind") == "simultaneous_multi_bs")
    ).row(0, named=True)
    assert stale_sim["n_switches_1h"] == 0

    # 5. A=0 -> B=1 -> C=3 при открытой A=0: overlap_source_st == 0, prev_st == 1
    abc_tr = tr.filter(
        (pl.col("user_id") == "u_abc") & (pl.col("station_id") == 3)
    ).row(0, named=True)
    assert abc_tr["prev_st"] == 1
    assert abc_tr["overlap_source_st"] == 0
    assert abc_tr["overlap_excess_km"] > 5.0

    # 6. Незавершённый предшественник вне ref + все 6 корзин h4 нормированы к 1.0
    # 7. Новый переход между знакомыми БС (d_nearest == 0) -> spatial_route_score > 0
    hist_rows: list[tuple[str, datetime, datetime, int]] = []
    for d in range(1, 15):
        # Знакомы 0 и 3 по отдельности (0 -> 1 и 3 -> 4), но НИКОГДА 0 -> 3!
        t0 = datetime(2014, 6, d, 10, 0)
        hist_rows.append(("u_route", t0, t0 + timedelta(minutes=2), 0))
        hist_rows.append(
            ("u_route", t0 + timedelta(minutes=5), t0 + timedelta(minutes=7), 1)
        )
        t3 = datetime(2014, 6, d, 16, 0)
        hist_rows.append(("u_route", t3, t3 + timedelta(minutes=2), 3))
        hist_rows.append(
            ("u_route", t3 + timedelta(minutes=5), t3 + timedelta(minutes=7), 4)
        )
    # Незавершённый предшественник A=0 [23:50..00:30] -> B=3 [23:55..23:58]
    hist_rows.append(
        ("u_open_prev", datetime(2014, 6, 30, 23, 50), datetime(2014, 7, 1, 0, 30), 0)
    )
    hist_rows.append(
        ("u_open_prev", datetime(2014, 6, 30, 23, 55), datetime(2014, 6, 30, 23, 58), 3)
    )
    # В июле: переход 0 -> 3 между ДВУМЯ ЗНАКОМЫМИ станциями!
    hist_rows.append(
        ("u_route", datetime(2014, 7, 1, 12, 0), datetime(2014, 7, 1, 12, 2), 0)
    )
    hist_rows.append(
        ("u_route", datetime(2014, 7, 1, 12, 5), datetime(2014, 7, 1, 12, 10), 3)
    )
    sess_h = pl.DataFrame(
        hist_rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    tr_h = replay_causal_transitions(sess_h, topo, blackout_window=None)
    ref_h = fit_anomaly_reference(
        sess_h, tr_h, topo, datetime(2014, 6, 1), datetime(2014, 7, 1)
    )
    # u_open_prev не попал в g_pair (0 -> 3)
    assert ref_h.g_pair.filter(
        (pl.col("prev_st") == 0) & (pl.col("station_id") == 3)
    ).is_empty()
    # Все 6 h4 корзин для БС 0 суммируются ровно к 1.0
    st0_h4 = ref_h.st_h4_prob.filter(pl.col("station_id") == 0)
    assert len(st0_h4) == 6
    assert float(st0_h4["p_h4_st"].sum()) == pytest.approx(1.0, rel=1e-12)

    # Знакомый переход 4 -> 0 получает 0, а новый переход 0 -> 3 между знакомыми БС
    # (d_nearest == 0) получает spatial_route_score > 1.0!
    sc_h = score_transitions(
        tr_h.filter(
            (pl.col("user_id") == "u_route")
            & (pl.col("start_time") >= datetime(2014, 7, 1))
            & (pl.col("event_kind") == "transition")
        ),
        ref_h,
        topo,
    )
    row_4_0 = sc_h.filter((pl.col("prev_st") == 4) & (pl.col("station_id") == 0)).row(
        0, named=True
    )
    row_0_3 = sc_h.filter((pl.col("prev_st") == 0) & (pl.col("station_id") == 3)).row(
        0, named=True
    )
    assert row_4_0["spatial_route_score"] == pytest.approx(0.0)
    assert row_0_3["d_nearest_known_km"] == pytest.approx(0.0)
    assert row_0_3["spatial_route_score"] > 1.0

    # 8. dedup_unit="hour" без hr_bin создаёт hr_bin; невалидный -> ValueError
    no_bins = sc_h.drop("hr_bin", "day_bin")
    assert (
        len(
            deduplicate_user_incidents(
                no_bins,
                "spatial_route_score",
                0.5,
                channel_name="spatial",
                dedup_unit="hour",
            )
        )
        == 1
    )
    with pytest.raises(ValueError, match="Unsupported dedup_unit"):
        deduplicate_user_incidents(
            no_bins, "spatial_route_score", 0.5, channel_name="x", dedup_unit="week"
        )

    # 9. Перекрытие eval_start < ref_end отклоняется
    with pytest.raises(ValueError, match="must be >= ref_end"):
        detect_collective_network_events(
            sess_h,
            topo,
            datetime(2014, 6, 1),
            datetime(2014, 7, 1),
            datetime(2014, 6, 25),
            datetime(2014, 7, 2),
        )

    # 10. spill_fraction == 0.0 возвращает рано без поиска дальних целей
    inj0 = inject_raw_cell_outage(
        sess_h.with_columns(
            pl.lit(31.2).alias("latitude"), pl.lit(121.4).alias("longitude")
        ),
        topo_col,
        frozenset(),
        target_station=0,
        outage_start=datetime(2014, 7, 1, 12, 0),
        duration_hours=1,
        drop_fraction=1.0,
        spill_fraction=0.0,
        policy="distant_overshoot",
    )
    assert inj0.filter(
        (pl.col("station_id") == 0)
        & (pl.col("start_time") >= datetime(2014, 7, 1, 12, 0))
    ).is_empty()


def test_build_incident_explanations_preserves_physical_abstain_and_wording() -> None:
    st_df = _make_stations()
    topo = build_station_topology(st_df, k_nn=3)
    rows: list[tuple[str, datetime, datetime, int]] = []

    # Тёплый абонент (25 дневных сессий на БС 0 -> 1 в июне)
    for d in range(1, 14):
        t0 = datetime(2014, 6, d, 12, 0)
        rows.append(("warm_u", t0, t0 + timedelta(minutes=2), 0))
        rows.append(("warm_u", t0 + timedelta(minutes=5), t0 + timedelta(minutes=7), 1))
        t_bg = datetime(2014, 6, d, 3, 0)
        rows.append(("bg_u", t_bg, t_bg + timedelta(minutes=5), 1))

    # Июль: тёплый абонент — ночной выезд на новую БС 3 (spatial_route + temporal)
    rows.append(("warm_u", datetime(2014, 7, 1, 3, 0), datetime(2014, 7, 1, 3, 2), 0))
    rows.append(("warm_u", datetime(2014, 7, 1, 3, 20), datetime(2014, 7, 1, 3, 25), 3))

    # Холодный абонент (abstain) — три физических события:
    # 1) длинная сессия на БС 0 [10:00..11:00], быстрый скачок+перекрытие на БС 3,
    # 2) серия переключений 0 <-> 3 (oscillation + ABA return)
    rows.append(
        ("cold_phys", datetime(2014, 7, 1, 10, 0), datetime(2014, 7, 1, 11, 0), 0)
    )
    rows.append(
        ("cold_phys", datetime(2014, 7, 1, 10, 1), datetime(2014, 7, 1, 10, 2), 3)
    )
    rows.append(
        ("cold_phys", datetime(2014, 7, 1, 10, 4), datetime(2014, 7, 1, 10, 5), 0)
    )
    rows.append(
        ("cold_phys", datetime(2014, 7, 1, 10, 7), datetime(2014, 7, 1, 10, 8), 3)
    )
    rows.append(
        ("cold_phys", datetime(2014, 7, 1, 10, 10), datetime(2014, 7, 1, 10, 11), 0)
    )

    sess = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    tr = replay_causal_transitions(sess, topo, blackout_window=None)
    ref = fit_anomaly_reference(
        sess, tr, topo, datetime(2014, 6, 1), datetime(2014, 7, 1), min_warm_sessions=20
    )
    scored = score_transitions(
        tr.filter(pl.col("start_time") >= datetime(2014, 7, 1)), ref, topo
    )

    # Защита в глубину: даже при непустом числе в личном канале при abstain
    # build_incident_explanations блокирует личный канал, не подавляя физические.
    scored_tampered = scored.with_columns(
        pl.when(pl.col("history_status") == "abstain")
        .then(pl.lit(999.0))
        .otherwise(pl.col("spatial_route_score"))
        .alias("spatial_route_score")
    )

    thrs = {
        "kinematic": 100.0,
        "overlap": 1.0,
        "oscillation": 4.0,
        "spatial_route": 0.5,
        "temporal_context": 0.5,
    }
    clusters = pl.DataFrame(
        {
            "user_id": ["warm_u", "warm_u"],
            "cluster_id": pl.Series([2, 2], dtype=pl.Int32),
            "segment_name": ["Дневные будничные", "Дневные будничные"],
            "confidence_tier": ["high_confidence", "high_confidence"],
        }
    )

    out_base = build_incident_explanations(
        scored_tampered, thrs, split_name="val", user_clusters=clusters
    )
    # 1. Холодный абонент срабатывает во всех 3 физических каналах и 0 раз в личных
    cold_channels = set(
        out_base.filter(pl.col("user_id") == "cold_phys")["channel"].to_list()
    )
    assert cold_channels == {"kinematic", "overlap", "oscillation"}
    assert set(
        out_base.filter(pl.col("user_id") == "cold_phys")["history_status"].to_list()
    ) == {"abstain"}

    # 2. Тёплый абонент срабатывает в личных каналах и получает контекст без дублей
    warm_rows = out_base.filter(pl.col("user_id") == "warm_u")
    assert {"spatial_route", "temporal_context"}.issubset(
        set(warm_rows["channel"].to_list())
    )
    assert warm_rows["cluster_id"].null_count() == 0

    # 3. Ретроспективный флаг is_simultaneous_start полностью игнорируется
    out_with_flag_true = build_incident_explanations(
        scored_tampered.with_columns(pl.lit(True).alias("is_simultaneous_start")),
        thrs,
        split_name="val",
        user_clusters=clusters,
    )
    out_with_flag_false = build_incident_explanations(
        scored_tampered.with_columns(pl.lit(False).alias("is_simultaneous_start")),
        thrs,
        split_name="val",
        user_clusters=clusters,
    )
    assert out_base.equals(out_with_flag_true)
    assert out_base.equals(out_with_flag_false)

    # 4. Формулировки строго фактические + конкурирующие гипотезы (без диагнозов)
    forbidden = (
        "клонирование sim",
        "sim-клон",
        "поломка оборудования",
        "подтверждена авария",
        "подтверждён отказ",
    )
    for row in out_base.to_dicts():
        exp = str(row["explanation"])
        assert "Наблюдаемый сигнал:" in exp
        assert "Конкурирующие гипотезы:" in exp
        assert "Нельзя подтвердить" in exp
        low = exp.lower()
        for phrase in forbidden:
            assert phrase not in low

    # 5. Пустой вход сохраняет схему; неизвестный канал и NaN порог отвергаются
    empty_out = build_incident_explanations(scored.head(0), thrs, split_name="test")
    assert empty_out.is_empty()
    assert "explanation" in empty_out.columns
    assert "signal_availability_mode" in empty_out.columns
    with pytest.raises(ValueError, match="Unknown anomaly channels"):
        build_incident_explanations(scored, {"bogus": 1.0})
    with pytest.raises(ValueError, match="NaN"):
        build_incident_explanations(scored, {"kinematic": float("nan")})

    # 6. Таблица аудита станций включает и валидные, и невалидные станции
    audit = build_station_audit_table(st_df, topo, ref)
    assert len(audit) == len(st_df)
    inv_row = audit.filter(pl.col("station_id") == 5).row(0, named=True)
    assert inv_row["audit_class"] == "invalid_coord_outside_shanghai"
    assert inv_row["r_local_km"] is None
    val_row = audit.filter(pl.col("station_id") == 0).row(0, named=True)
    assert val_row["audit_class"] == "normal"
    assert val_row["r_local_km"] > 0.0


def test_params_yaml_anomalies_section_matches_defaults() -> None:
    params_path = Path(__file__).resolve().parents[1] / "configs" / "params.yaml"
    doc = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    cfg = doc["anomalies"]
    assert cfg["topology"]["k_nn"] == 5
    assert cfg["topology"]["spatial_decay_km"] == pytest.approx(6.0)
    assert cfg["replay"]["coverage_factor"] == pytest.approx(1.2)
    assert cfg["replay"]["dt_jitter_sec"] == pytest.approx(30.0)
    assert cfg["replay"]["return_horizon_sec"] == 1800
    assert cfg["reference"]["min_warm_sessions"] == 20
    assert cfg["scoring"]["min_kinematic_adj_dist_km"] == pytest.approx(2.0)
    assert cfg["scoring"]["min_kinematic_dt_sec"] == 5
    assert cfg["calibration"]["dedup_unit"] == "day"
    assert cfg["calibration"]["target_incidents_per_1k_user_days"] == pytest.approx(2.0)
    assert cfg["collective"]["local_min_lam_2h"] == pytest.approx(8.0)
    assert cfg["collective"]["local_fdr_alpha"] == pytest.approx(0.01)
    assert cfg["collective"]["local_poisson_p_max"] == pytest.approx(5e-4)
    assert cfg["collective"]["local_spillover_z_min"] == pytest.approx(2.0)


def test_spatial_route_does_not_accumulate_across_trajectory_breaks() -> None:
    st_df = _make_stations()
    topo = build_station_topology(st_df, k_nn=3)
    rows: list[tuple[str, datetime, datetime, int]] = []

    # Два идентичных тёплых абонента: в июне знают только 0 <-> 1 (заканчивают на 0)
    for uid in ("u_broken", "u_cont"):
        for d in range(1, 14):
            t0 = datetime(2014, 6, d, 10, 0)
            rows.append((uid, t0, t0 + timedelta(minutes=2), 1))
            rows.append((uid, t0 + timedelta(minutes=5), t0 + timedelta(minutes=7), 0))

    # В июле оба делают 2 незнакомых перехода за 20 минут: 0 -> 3 и 3 -> 4,
    # но у u_broken между ними разрыв через station_id == -1.
    rows.extend(
        [
            ("u_broken", datetime(2014, 7, 1, 10, 0), datetime(2014, 7, 1, 10, 1), 0),
            ("u_broken", datetime(2014, 7, 1, 10, 5), datetime(2014, 7, 1, 10, 6), 3),
            (
                "u_broken",
                datetime(2014, 7, 1, 10, 10),
                datetime(2014, 7, 1, 10, 11),
                -1,
            ),
            ("u_broken", datetime(2014, 7, 1, 10, 14), datetime(2014, 7, 1, 10, 15), 3),
            ("u_broken", datetime(2014, 7, 1, 10, 20), datetime(2014, 7, 1, 10, 21), 4),
            ("u_cont", datetime(2014, 7, 1, 10, 0), datetime(2014, 7, 1, 10, 1), 0),
            ("u_cont", datetime(2014, 7, 1, 10, 5), datetime(2014, 7, 1, 10, 6), 3),
            ("u_cont", datetime(2014, 7, 1, 10, 14), datetime(2014, 7, 1, 10, 15), 3),
            ("u_cont", datetime(2014, 7, 1, 10, 20), datetime(2014, 7, 1, 10, 21), 4),
        ]
    )

    sess = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    tr = replay_causal_transitions(sess, topo, blackout_window=None)
    ref = fit_anomaly_reference(
        sess, tr, topo, datetime(2014, 6, 1), datetime(2014, 7, 1), min_warm_sessions=20
    )
    sc = score_transitions(
        tr.filter(pl.col("start_time") >= datetime(2014, 7, 1)), ref, topo
    )

    br_trs = sc.filter(
        (pl.col("user_id") == "u_broken") & (pl.col("event_kind") == "transition")
    ).sort("t_s")
    co_trs = sc.filter(
        (pl.col("user_id") == "u_cont") & (pl.col("event_kind") == "transition")
    ).sort("t_s")
    assert len(br_trs) == 2
    assert len(co_trs) == 2

    # Разрыв -1 увеличивает segment_id, а непрерывная цепь сохраняет один segment_id
    assert br_trs["segment_id"][0] < br_trs["segment_id"][1]
    assert co_trs["segment_id"][0] == co_trs["segment_id"][1]

    # После разрыва -1 второй переход НЕ накапливает первый!
    hop1 = float(br_trs["hop_spatial_surprise"][0])
    hop2 = float(br_trs["hop_spatial_surprise"][1])
    assert hop1 > 0.0
    assert hop2 > 0.0
    assert float(br_trs["spatial_route_score"][1]) == pytest.approx(hop2, rel=1e-9)
    assert float(co_trs["spatial_route_score"][1]) == pytest.approx(
        hop1 + hop2, rel=1e-9
    )


def test_neighbor_spillover_rejects_balanced_noise_and_detects_real_lift() -> None:
    st_df = _make_stations()
    topo = build_station_topology(st_df, k_nn=3)
    rows: list[tuple[str, datetime, datetime, int]] = []

    # Все 30 дней июня: БС 0 (8 стартов/ч -> lam_2h=16), соседи БС 1 и БС 2 (по 6/ч)
    for d in range(1, 31):
        for hr in (10, 11):
            for k in range(8):
                ts = datetime(2014, 6, d, hr, k, 0)
                rows.append((f"u0_{k}", ts, ts + timedelta(minutes=2), 0))
            for k in range(6):
                ts1 = datetime(2014, 6, d, hr, 20 + k, 0)
                rows.append((f"u1_{k}", ts1, ts1 + timedelta(minutes=2), 1))
                ts2 = datetime(2014, 6, d, hr, 40 + k, 0)
                rows.append((f"u2_{k}", ts2, ts2 + timedelta(minutes=2), 2))

    # 1 июля 10–12ч: БС 0 упала в 0, у соседей баланс шума: БС 1 (+6), БС 2 (-6)
    for hr in (10, 11):
        for k in range(9):  # 9/ч * 2ч = 18 (+6 относительно lam_2h=12)
            ts1 = datetime(2014, 7, 1, hr, k, 0)
            rows.append((f"n1_{k}", ts1, ts1 + timedelta(minutes=2), 1))
        for k in range(3):  # 3/ч * 2ч = 6 (-6 относительно lam_2h=12)
            ts2 = datetime(2014, 7, 1, hr, 30 + k, 0)
            rows.append((f"n2_{k}", ts2, ts2 + timedelta(minutes=2), 2))

    # 2 июля 10–12ч: БС 0 упала в 0, реальный переток +16 стартов на БС 1, БС 2 на базе
    for hr in (10, 11):
        for k in range(14):  # 14/ч * 2ч = 28 (+16)
            ts1 = datetime(2014, 7, 2, hr, k, 0)
            rows.append((f"s1_{k}", ts1, ts1 + timedelta(minutes=2), 1))
        for k in range(6):  # 6/ч * 2ч = 12 (0)
            ts2 = datetime(2014, 7, 2, hr, 30 + k, 0)
            rows.append((f"s2_{k}", ts2, ts2 + timedelta(minutes=2), 2))

    sess = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "station_id": pl.Int32,
        },
        orient="row",
    )
    emp_nbrs = frozenset({(0, 1), (1, 0), (0, 2), (2, 0)})
    _, outages = detect_collective_network_events(
        sess,
        topo,
        datetime(2014, 6, 1),
        datetime(2014, 7, 1),
        datetime(2014, 7, 1, 10, 0),
        datetime(2014, 7, 2, 12, 0),
        emp_nbr_pairs=emp_nbrs,
        local_min_lam_2h=8.0,
        local_fdr_alpha=0.05,
        local_poisson_p_max=5e-4,
        local_spillover_z_min=2.0,
    )

    day1 = outages.filter(
        (pl.col("station_id") == 0) & (pl.col("hr_bin") == datetime(2014, 7, 1, 11, 0))
    ).row(0, named=True)
    assert day1["neighbor_excess_2h"] == pytest.approx(0.0)
    assert day1["neighbor_spillover_z"] == pytest.approx(0.0)
    assert day1["has_neighbor_spillover"] is False

    day2 = outages.filter(
        (pl.col("station_id") == 0) & (pl.col("hr_bin") == datetime(2014, 7, 2, 11, 0))
    ).row(0, named=True)
    assert day2["neighbor_excess_2h"] == pytest.approx(16.0)
    assert day2["neighbor_spillover_z"] > 3.0
    assert day2["has_neighbor_spillover"] is True
