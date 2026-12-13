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

    # Проверяем, что P_spatial(B | A) суммируется строго к 1.0 для каждой БС A
    for a_idx, sid_a in enumerate(topo.valid_st_ids.tolist()):
        z_a = topo.spatial_norm_const[int(sid_a)]
        probs = []
        for b_idx, sid_b in enumerate(topo.valid_st_ids.tolist()):
            if sid_b == sid_a:
                continue
            d_ab = float(np.linalg.norm(topo.xy_km[a_idx] - topo.xy_km[b_idx]))
            probs.append(float(np.exp(-d_ab / 6.0) / z_a))
        assert sum(probs) == pytest.approx(1.0, rel=1e-5)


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

    # 1. Разрыв через -1 -> 0 переходов для u_gap
    assert tr_fwd.filter(pl.col("user_id") == "u_gap").is_empty()

    # 2. Одновременный старт -> simultaneous_multi_bs и разрыв цепочки до БС 1
    sim_rows = tr_fwd.filter(pl.col("user_id") == "u_sim")
    assert len(sim_rows) == 1
    assert sim_rows["event_kind"][0] == "simultaneous_multi_bs"
    assert sim_rows["is_sim_multi_bs"][0] == 1
    assert sim_rows["active_diff_km"][0] > 20.0

    # 3. Вложенная открытая сессия 0 поймана даже на повторе 3 -> 3!
    nest_rows = tr_fwd.filter(pl.col("user_id") == "u_nest").sort("t_s")
    assert len(nest_rows) == 2
    assert nest_rows["event_kind"].to_list() == ["transition", "active_overlap_only"]
    assert nest_rows["active_diff_km"][1] > 20.0

    # 4. Закрытие ровно в момент нового старта (end == start) -> active_diff_km == 0
    edge_rows = tr_fwd.filter(pl.col("user_id") == "u_edge")
    assert len(edge_rows) == 1
    assert edge_rows["active_diff_km"][0] == pytest.approx(0.0)

    # 5. Через blackout цепочка разорвана
    assert tr_fwd.filter(pl.col("user_id") == "u_blk").is_empty()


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
    tr = replay_causal_transitions(sessions, topo).sort("t_s")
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
    cold_row = scored.filter(pl.col("user_id") == "cold_u").row(0, named=True)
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
        local_poisson_p_max=5e-4,
    )
    assert len(hourly) == 26
    out_hit = outages.filter(
        (pl.col("hr_bin") == datetime(2014, 7, 2, 11, 0)) & (pl.col("station_id") == 0)
    )
    assert len(out_hit) == 1
    assert out_hit["has_neighbor_spillover"][0] is True

    # Сквозной инжектор отказа БС меняет сырые строки
    inj = inject_raw_cell_outage(
        sess.filter(pl.col("start_time") >= datetime(2014, 7, 1)),
        topo,
        ref.emp_nbr_pairs,
        target_station=0,
        outage_start=datetime(2014, 7, 1, 10, 0),
        duration_hours=1,
        spill_fraction=1.0,
        policy="nearest_neighbor",
    )
    assert inj.filter(
        (pl.col("station_id") == 0)
        & (pl.col("start_time") < datetime(2014, 7, 1, 11, 0))
    ).is_empty()
