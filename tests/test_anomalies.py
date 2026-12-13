from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from telecom_ml.tasks.anomalies import (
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

    # Дедупликация до 1 инцидента на (user_id, day_bin) + калибровка порога
    thr = calibrate_incident_threshold(
        scored, "kinematic_score", active_users_days=10.0, dedup_unit="day"
    )
    incs = deduplicate_user_incidents(
        scored, "kinematic_score", thr, channel_name="kinematic", dedup_unit="day"
    )
    assert len(incs) == 1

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
