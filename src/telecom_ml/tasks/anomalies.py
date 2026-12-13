"""Каузальный многоканальный поиск аномалий в передвижениях абонентов (#9)."""

from __future__ import annotations

import heapq
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from scipy.spatial import Delaunay
from scipy.stats import poisson
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0
TIME_ORIGIN = datetime(2014, 6, 1, 0, 0, 0)

ML_COMPARISON_FEATURES: tuple[str, ...] = (
    "log_adj_dist",
    "log_v_adj",
    "log_dt",
    "is_emp_nbr",
    "log_active_diff",
    "log_switches_1h",
    "log_reversals_1h",
    "cw_markov_nll",
    "time_surp_vs_st",
    "log_d_nearest",
)


def haversine_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Расстояние по дуге большого круга (км) между двумя точками."""
    r1, o1 = np.radians(lat1), np.radians(lon1)
    r2, o2 = np.radians(lat2), np.radians(lon2)
    h = (
        np.sin((r2 - r1) / 2.0) ** 2
        + np.cos(r1) * np.cos(r2) * np.sin((o2 - o1) / 2.0) ** 2
    )
    return float(
        2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(min(max(float(h), 0.0), 1.0)))
    )


def haversine_array(
    lat1: np.ndarray[Any, Any],
    lon1: np.ndarray[Any, Any],
    lat2: np.ndarray[Any, Any],
    lon2: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Векторизованное расстояние по дуге большого круга (км)."""
    r1, o1 = np.radians(lat1), np.radians(lon1)
    r2, o2 = np.radians(lat2), np.radians(lon2)
    h = (
        np.sin((r2 - r1) / 2.0) ** 2
        + np.cos(r1) * np.cos(r2) * np.sin((o2 - o1) / 2.0) ** 2
    )
    return np.asarray(
        2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))),
        dtype=np.float64,
    )


@dataclass(frozen=True)
class StationTopology:
    """Геометрическая топология валидных базовых станций Шанхая."""

    valid_st_ids: np.ndarray[Any, Any]
    valid_lats: np.ndarray[Any, Any]
    valid_lons: np.ndarray[Any, Any]
    xy_km: np.ndarray[Any, Any]
    r_local_map: dict[int, float]
    coord_map: dict[int, tuple[float, float]]
    idx_map: dict[int, int]
    voronoi_edges: frozenset[tuple[int, int]]
    spatial_norm_const: dict[int, float]
    spatial_decay_km: float


def build_station_topology(
    stations: pl.DataFrame,
    *,
    k_nn: int = 5,
    spatial_decay_km: float = 6.0,
) -> StationTopology:
    """Вычисляет локальные прокси-радиусы, граф Вороного и нормировку P_spatial."""
    valid = stations.filter(pl.col("is_valid_shanghai_coord")).sort("station_id")
    st_ids = valid["station_id"].to_numpy().astype(np.int32)
    lats = valid["latitude"].to_numpy().astype(np.float64)
    lons = valid["longitude"].to_numpy().astype(np.float64)
    n_st = len(st_ids)

    coord_map = {
        int(sid): (float(la), float(lo))
        for sid, la, lo in zip(st_ids, lats, lons, strict=True)
    }
    idx_map = {int(sid): idx for idx, sid in enumerate(st_ids.tolist())}

    if n_st == 0:
        return StationTopology(
            valid_st_ids=st_ids,
            valid_lats=lats,
            valid_lons=lons,
            xy_km=np.zeros((0, 2), dtype=np.float32),
            r_local_map={},
            coord_map={},
            idx_map={},
            voronoi_edges=frozenset(),
            spatial_norm_const={},
            spatial_decay_km=spatial_decay_km,
        )

    lat0_rad = float(np.radians(np.mean(lats)))
    xy_km = np.column_stack(
        [
            (lons - float(np.mean(lons))) * 111.32 * np.cos(lat0_rad),
            (lats - float(np.mean(lats))) * 110.57,
        ]
    ).astype(np.float32)

    if n_st == 1:
        r_local_map = {int(st_ids[0]): 1.0}
        vor_edges: set[tuple[int, int]] = set()
        norm_const = {int(st_ids[0]): 1.0}
    else:
        k_query = min(k_nn + 1, n_st)
        coords_rad = np.radians(np.column_stack([lats, lons]))
        tree = BallTree(coords_rad, metric="haversine")
        d_knn, _ = tree.query(coords_rad, k=k_query)
        r_arr = 0.5 * np.mean(d_knn[:, 1:], axis=1) * EARTH_RADIUS_KM
        r_local_map = {int(sid): float(r) for sid, r in zip(st_ids, r_arr, strict=True)}

        vor_edges = set()
        if n_st >= 4:
            try:
                tri = Delaunay(xy_km)
                for simp in tri.simplices:
                    a, b, c = (
                        int(st_ids[simp[0]]),
                        int(st_ids[simp[1]]),
                        int(st_ids[simp[2]]),
                    )
                    for u, v in ((a, b), (b, c), (a, c)):
                        vor_edges.add((u, v))
                        vor_edges.add((v, u))
            except Exception:
                vor_edges = set()
        else:
            for a_i in range(n_st):
                for b_i in range(a_i + 1, n_st):
                    u, v = int(st_ids[a_i]), int(st_ids[b_i])
                    vor_edges.add((u, v))
                    vor_edges.add((v, u))

        # Точная нормировка P_spatial(B | A) = exp(-d/decay) / Z_A по всем B != A
        # Батчи по строкам матрицы xy_km гарантируют sum(P_spatial) == 1.0.
        norm_const = {}
        batch = 512
        inv_decay = -1.0 / max(spatial_decay_km, 0.5)
        for start_i in range(0, n_st, batch):
            end_i = min(start_i + batch, n_st)
            diff = xy_km[start_i:end_i, None, :] - xy_km[None, :, :]
            dist_mat = np.sqrt(np.sum(diff * diff, axis=2))
            weights = np.exp(inv_decay * dist_mat)
            # Обнуляем диагональ (B != A)
            rows_local = np.arange(end_i - start_i)
            weights[rows_local, start_i + rows_local] = 0.0
            z_vals = np.maximum(weights.sum(axis=1), 1e-12)
            for off, z_v in enumerate(z_vals):
                norm_const[int(st_ids[start_i + off])] = float(z_v)

    return StationTopology(
        valid_st_ids=st_ids,
        valid_lats=lats,
        valid_lons=lons,
        xy_km=xy_km,
        r_local_map=r_local_map,
        coord_map=coord_map,
        idx_map=idx_map,
        voronoi_edges=frozenset(vor_edges),
        spatial_norm_const=norm_const,
        spatial_decay_km=spatial_decay_km,
    )


def _is_rollover_minute(sec_of_day: int) -> int:
    # 06:55:00..07:05:00 (24900..25500) или 22:55:00..23:05:00 (82500..83100)
    if 24900 <= sec_of_day <= 25500 or 82500 <= sec_of_day <= 83100:
        return 1
    return 0


def replay_causal_transitions(
    sessions: pl.DataFrame | pl.LazyFrame,
    topology: StationTopology,
    *,
    blackout_window: tuple[datetime, datetime] | None = None,
    coverage_factor: float = 1.2,
    dt_jitter_sec: float = 30.0,
    return_horizon_sec: int = 1800,
) -> pl.DataFrame:
    """Строго каузальный event-time реплей переходов, перекрытий и осцилляций.

    Гарантии:
    - Равные `(user_id, start_time)` объединяются как неупорядоченный батч без
      сортировки по будущему `end_time` и без использования ETL-флага
      `is_simultaneous_start`. Разные валидные станции в одном батче фиксируются
      в канале перекрытий (`sim_conflict_km`), а цепочка переходов разрывается.
    - Все активные открытые сессии хранятся в min-heap и закрываются строго при
      `end_time <= start_time`, фиксируя перекрытия с любой активной станцией.
    - `station_id == -1`, 33 станции вне Шанхая и окно сбоя сбора `blackout_window`
      разрывают цепочку переходов и сбрасывают скользящие очереди.
    - Повторы на той же станции не считаются сменой локации.
    - Ретроспективный возврат `A -> B+ -> A` отмечается строго в момент возврата `A`.
    """
    schema_out: dict[str, Any] = {
        "user_id": pl.String,
        "t_s": pl.Int64,
        "t_e": pl.Int64,
        "prev_st": pl.Int32,
        "station_id": pl.Int32,
        "dt_start_sec": pl.Int64,
        "gap_sec": pl.Int64,
        "dist_km": pl.Float64,
        "adj_dist_km": pl.Float64,
        "r_sum_km": pl.Float64,
        "v_raw_kmh": pl.Float64,
        "v_adj_kmh": pl.Float64,
        "is_voronoi_nbr": pl.Int8,
        "active_diff_km": pl.Float64,
        "overlap_excess_km": pl.Float64,
        "is_sim_multi_bs": pl.Int8,
        "n_switches_1h": pl.Int32,
        "n_reversals_1h": pl.Int32,
        "n_uniq_st_1h": pl.Int32,
        "is_aba_return": pl.Int8,
        "aba_dist_km": pl.Float64,
        "is_rollover_window": pl.Int8,
        "event_kind": pl.String,
    }
    raw = sessions.collect() if isinstance(sessions, pl.LazyFrame) else sessions
    if raw.is_empty():
        return pl.DataFrame(schema=schema_out).with_columns(
            pl.lit(None, dtype=pl.Datetime("us")).alias("start_time"),
            pl.lit(None, dtype=pl.Int8).alias("hour"),
            pl.lit(None, dtype=pl.Int8).alias("h4"),
            pl.lit(None, dtype=pl.Int8).alias("is_wknd"),
            pl.lit(None, dtype=pl.Datetime("us")).alias("hr_bin"),
        )

    valid_ids_list = topology.valid_st_ids.tolist()
    has_blk_col = "is_collection_blackout" in raw.columns
    blk_s_int = (
        int((blackout_window[0] - TIME_ORIGIN).total_seconds())
        if blackout_window is not None
        else None
    )
    blk_e_int = (
        int((blackout_window[1] - TIME_ORIGIN).total_seconds())
        if blackout_window is not None
        else None
    )

    if blackout_window is not None:
        blk_expr = (pl.col("start_time") >= blackout_window[0]) & (
            pl.col("start_time") < blackout_window[1]
        )
    elif has_blk_col:
        blk_expr = pl.col("is_collection_blackout").fill_null(False)
    else:
        blk_expr = pl.lit(False)

    prep = (
        raw.select(
            "user_id",
            "start_time",
            "end_time",
            "station_id",
            *(["is_collection_blackout"] if has_blk_col else []),
        )
        .with_columns(
            (pl.col("start_time") - pl.lit(TIME_ORIGIN))
            .dt.total_seconds()
            .cast(pl.Int64)
            .alias("t_s"),
            (pl.col("end_time") - pl.lit(TIME_ORIGIN))
            .dt.total_seconds()
            .cast(pl.Int64)
            .alias("t_e"),
            blk_expr.alias("is_blk"),
            pl.when(pl.col("station_id").is_in(valid_ids_list) & (~blk_expr))
            .then(pl.col("station_id"))
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("eff_st"),
        )
        .group_by("user_id", "t_s")
        .agg(
            pl.col("t_e").max().alias("t_e_max"),
            pl.col("eff_st").alias("st_list"),
            pl.col("t_e").alias("te_list"),
            pl.col("is_blk").any().alias("is_blk"),
        )
        .sort(["user_id", "t_s"])
    )

    u_col = prep["user_id"].to_list()
    ts_col = prep["t_s"].to_numpy()
    te_max_col = prep["t_e_max"].to_numpy()
    st_lists = prep["st_list"].to_list()
    te_lists = prep["te_list"].to_list()
    blk_col = prep["is_blk"].to_numpy()

    coord_map = topology.coord_map
    r_map = topology.r_local_map
    vor_edges = topology.voronoi_edges

    out_rows: list[tuple[Any, ...]] = []
    n_tot = len(u_col)
    i = 0
    while i < n_tot:
        uid = u_col[i]
        j = i
        while j < n_tot and u_col[j] == uid:
            j += 1

        open_heap: list[tuple[int, int]] = []
        open_counts: dict[int, int] = defaultdict(int)
        last_st = -1
        last_ts = -1
        last_te = -1
        sw_q: deque[tuple[int, int, int]] = deque()
        st_q: deque[tuple[int, int]] = deque()
        run_hist: list[tuple[int, int, int]] = []

        for k in range(i, j):
            ts = int(ts_col[k])
            te_max = int(te_max_col[k])
            is_blk = bool(blk_col[k])
            sts_raw = st_lists[k]
            tes_raw = te_lists[k]

            # 1. Закрываем все сессии, завершившиеся к моменту ts (end_time <= ts)
            while open_heap and open_heap[0][0] <= ts:
                _, closed_st = heapq.heappop(open_heap)
                open_counts[closed_st] -= 1
                if open_counts[closed_st] <= 0:
                    del open_counts[closed_st]

            # Проверка пересечения окна блэкаута
            crossed_blk = (
                blk_s_int is not None
                and blk_e_int is not None
                and last_ts >= 0
                and last_ts < blk_s_int
                and ts >= blk_e_int
            )
            if is_blk or crossed_blk:
                open_heap.clear()
                open_counts.clear()
                sw_q.clear()
                st_q.clear()
                last_st = last_ts = last_te = -1
                run_hist.clear()
                if is_blk:
                    continue

            # Анализ неупорядоченного батча равных стартов
            valid_in_batch = sorted({int(x) for x in sts_raw if int(x) >= 0})
            has_invalid_in_batch = any(int(x) < 0 for x in sts_raw)

            # Одновременный старт на 2+ разных валидных станциях (неупорядоченный батч)
            if len(valid_in_batch) >= 2:
                max_sim_km = 0.0
                best_pair = (valid_in_batch[0], valid_in_batch[1])
                for a_i in range(len(valid_in_batch)):
                    for b_i in range(a_i + 1, len(valid_in_batch)):
                        sa, sb = valid_in_batch[a_i], valid_in_batch[b_i]
                        d_ab = haversine_scalar(*coord_map[sa], *coord_map[sb])
                        if d_ab > max_sim_km:
                            max_sim_km = d_ab
                            best_pair = (sa, sb)
                sa, sb = best_pair
                r_sum = r_map[sa] + r_map[sb]
                ov_exc = max(0.0, max_sim_km - coverage_factor * r_sum)
                sod = ts % 86400
                out_rows.append(
                    (
                        uid,
                        ts,
                        te_max,
                        sa,
                        sb,
                        0,
                        0,
                        max_sim_km,
                        ov_exc,
                        r_sum,
                        0.0,
                        0.0,
                        1 if (sa, sb) in vor_edges else 0,
                        max_sim_km,
                        ov_exc,
                        1,
                        len(sw_q),
                        0,
                        len({x[1] for x in st_q} | set(valid_in_batch)),
                        0,
                        0.0,
                        _is_rollover_minute(sod),
                        "simultaneous_multi_bs",
                    )
                )
                # Добавляем активные сессии батча в heap, но разрываем цепочку переходов
                for st_v, te_v in zip(sts_raw, tes_raw, strict=True):
                    if int(st_v) >= 0 and int(te_v) > ts:
                        heapq.heappush(open_heap, (int(te_v), int(st_v)))
                        open_counts[int(st_v)] += 1
                last_st = last_ts = last_te = -1
                run_hist.clear()
                continue

            if has_invalid_in_batch or not valid_in_batch:
                # Разрыв цепочки из-за неизвестной (-1) или невалидной БС
                last_st = last_ts = last_te = -1
                run_hist.clear()
                continue

            st_id = valid_in_batch[0]
            cutoff_1h = ts - 3600
            while sw_q and sw_q[0][0] < cutoff_1h:
                sw_q.popleft()
            while st_q and st_q[0][0] < cutoff_1h:
                st_q.popleft()
            st_q.append((ts, st_id))

            # Проверяем ВСЕ активные открытые сессии на других валидных станциях
            cur_lat, cur_lon = coord_map[st_id]
            active_diff_km = 0.0
            active_diff_st = -1
            active_ov_exc = 0.0
            if open_counts:
                for ost in open_counts:
                    if ost != st_id:
                        d_o = haversine_scalar(*coord_map[ost], cur_lat, cur_lon)
                        if d_o > active_diff_km:
                            active_diff_km = d_o
                            active_diff_st = ost
                if active_diff_st >= 0:
                    r_ov = r_map[active_diff_st] + r_map[st_id]
                    active_ov_exc = max(0.0, active_diff_km - coverage_factor * r_ov)

            if last_st == st_id:
                # Повтор на той же БС: не смена, но фиксируем перекрытие с другой БС!
                if active_diff_st >= 0 and active_ov_exc > 0.0:
                    sod = ts % 86400
                    r_ov = r_map[active_diff_st] + r_map[st_id]
                    out_rows.append(
                        (
                            uid,
                            ts,
                            te_max,
                            active_diff_st,
                            st_id,
                            max(1, ts - last_ts),
                            ts - last_te,
                            active_diff_km,
                            active_ov_exc,
                            r_ov,
                            0.0,
                            0.0,
                            1 if (active_diff_st, st_id) in vor_edges else 0,
                            active_diff_km,
                            active_ov_exc,
                            0,
                            len(sw_q),
                            0,
                            len({x[1] for x in st_q}),
                            0,
                            0.0,
                            _is_rollover_minute(sod),
                            "active_overlap_only",
                        )
                    )
                if run_hist:
                    f0, _, s0 = run_hist[-1]
                    run_hist[-1] = (f0, ts, s0)
                last_ts = ts
                last_te = max(last_te, te_max)
                if te_max > ts:
                    heapq.heappush(open_heap, (te_max, st_id))
                    open_counts[st_id] += 1
                continue

            if last_st >= 0:
                dt_s = ts - last_ts
                gap_s = ts - last_te
                pla, plo = coord_map[last_st]
                dist_km = haversine_scalar(pla, plo, cur_lat, cur_lon)
                r_sum = r_map[last_st] + r_map[st_id]
                adj_dist = max(0.0, dist_km - coverage_factor * r_sum)
                v_raw = dist_km / max(dt_s / 3600.0, 1.0 / 3600.0)
                v_adj = adj_dist / ((max(float(dt_s), 0.0) + dt_jitter_sec) / 3600.0)
                is_vor = 1 if (last_st, st_id) in vor_edges else 0

                sw_q.append((ts, last_st, st_id))
                n_sw_1h = len(sw_q)
                n_uniq_1h = len({x[1] for x in st_q})
                sw_list = list(sw_q)
                n_rev_1h = sum(
                    1
                    for m in range(1, n_sw_1h)
                    if sw_list[m][2] == sw_list[m - 1][1]
                    and sw_list[m][1] == sw_list[m - 1][2]
                )

                # Возврат A -> B+ -> A фиксируется строго в момент возврата на A
                is_aba = 0
                aba_km = 0.0
                if len(run_hist) >= 2 and run_hist[-2][2] == st_id:
                    leave_a_ts = run_hist[-2][1]
                    if 0 < (ts - leave_a_ts) <= return_horizon_sec:
                        is_aba = 1
                        aba_km = dist_km

                sod = ts % 86400
                out_rows.append(
                    (
                        uid,
                        ts,
                        te_max,
                        last_st,
                        st_id,
                        dt_s,
                        gap_s,
                        dist_km,
                        adj_dist,
                        r_sum,
                        v_raw,
                        v_adj,
                        is_vor,
                        active_diff_km,
                        active_ov_exc,
                        0,
                        n_sw_1h,
                        n_rev_1h,
                        n_uniq_1h,
                        is_aba,
                        aba_km,
                        _is_rollover_minute(sod),
                        "transition",
                    )
                )

            run_hist.append((ts, ts, st_id))
            if len(run_hist) > 5:
                run_hist.pop(0)
            last_st, last_ts, last_te = st_id, ts, te_max
            if te_max > ts:
                heapq.heappush(open_heap, (te_max, st_id))
                open_counts[st_id] += 1
        i = j

    if not out_rows:
        return pl.DataFrame(schema=schema_out).with_columns(
            pl.lit(None, dtype=pl.Datetime("us")).alias("start_time"),
            pl.lit(None, dtype=pl.Int8).alias("hour"),
            pl.lit(None, dtype=pl.Int8).alias("h4"),
            pl.lit(None, dtype=pl.Int8).alias("is_wknd"),
            pl.lit(None, dtype=pl.Datetime("us")).alias("hr_bin"),
        )

    return (
        pl.DataFrame(out_rows, schema=schema_out, orient="row")
        .with_columns(
            (pl.lit(TIME_ORIGIN) + pl.duration(seconds=pl.col("t_s"))).alias(
                "start_time"
            )
        )
        .with_columns(
            pl.col("start_time").dt.hour().cast(pl.Int8).alias("hour"),
            (pl.col("start_time").dt.hour() // 4).cast(pl.Int8).alias("h4"),
            (pl.col("start_time").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
            pl.col("start_time").dt.truncate("1h").alias("hr_bin"),
        )
    )


def _filter_exclude_windows(
    df: pl.DataFrame,
    time_col: str,
    exclude_windows: list[tuple[datetime, datetime]] | None,
) -> pl.DataFrame:
    if not exclude_windows:
        return df
    mask = pl.lit(True)
    for w0, w1 in exclude_windows:
        mask = mask & ~((pl.col(time_col) >= w0) & (pl.col(time_col) < w1))
    return df.filter(mask)


@dataclass
class AnomalyReference:
    """Строго обученные на референсном окне базы для скоринга переходов."""

    ref_start: datetime
    ref_end: datetime
    min_warm_sessions: int
    emp_nbr_pairs: frozenset[tuple[int, int]]
    recurring_fast_pairs: frozenset[tuple[int, int]]
    station_classes: dict[int, str]
    warm_users_df: pl.DataFrame
    user_xy_map: dict[str, np.ndarray[Any, Any]]
    u_st_cnt: pl.DataFrame
    u_tw_cnt: pl.DataFrame
    st_h4_prob: pl.DataFrame
    g_tw_prob: pl.DataFrame
    g_pair: pl.DataFrame
    g_prev: pl.DataFrame
    g_ent: pl.DataFrame
    u_pair: pl.DataFrame
    u_prev: pl.DataFrame


def fit_anomaly_reference(
    sessions: pl.DataFrame | pl.LazyFrame,
    transitions: pl.DataFrame,
    topology: StationTopology,
    ref_start: datetime,
    ref_end: datetime,
    *,
    exclude_windows: list[tuple[datetime, datetime]] | None = None,
    min_warm_sessions: int = 20,
    emp_ho_max_dt_sec: int = 600,
    emp_ho_min_users: int = 3,
) -> AnomalyReference:
    """Обучает базы (хэндоверы, профили БС, Markov, время) строго по прошлому окну."""
    raw = sessions.collect() if isinstance(sessions, pl.LazyFrame) else sessions
    valid_list = topology.valid_st_ids.tolist()

    ref_obs = raw.filter(
        (pl.col("start_time") >= ref_start)
        & (pl.col("start_time") < ref_end)
        & (pl.col("end_time") <= ref_end)
        & pl.col("station_id").is_in(valid_list)
    ).with_columns(
        (pl.col("start_time").dt.hour() // 4).cast(pl.Int8).alias("h4"),
        (pl.col("start_time").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
    )
    ref_obs = _filter_exclude_windows(ref_obs, "start_time", exclude_windows)

    ref_tr = transitions.filter(
        (pl.col("event_kind") == "transition")
        & (pl.col("start_time") >= ref_start)
        & (pl.col("start_time") < ref_end)
        & ((pl.lit(TIME_ORIGIN) + pl.duration(seconds=pl.col("t_e"))) <= ref_end)
    )
    ref_tr = _filter_exclude_windows(ref_tr, "start_time", exclude_windows)

    # 1. Эмпирический граф коротких хэндоверов + аудит БС и быстрых пар
    short_tr = ref_tr.filter(pl.col("dt_start_sec").is_between(1, emp_ho_max_dt_sec))
    emp_pairs_df = (
        short_tr.with_columns(
            pl.min_horizontal("prev_st", "station_id").alias("st_a"),
            pl.max_horizontal("prev_st", "station_id").alias("st_b"),
        )
        .group_by("st_a", "st_b")
        .agg(
            pl.col("user_id").n_unique().alias("pair_users"),
            pl.col("dist_km").first().alias("d_km"),
            pl.col("adj_dist_km").median().alias("med_adj_km"),
            pl.col("v_adj_kmh").median().alias("med_v"),
        )
    )
    emp_nbr_set: set[tuple[int, int]] = set()
    for r in emp_pairs_df.filter(
        (pl.col("pair_users") >= emp_ho_min_users) & (pl.col("med_v") <= 160.0)
    ).to_dicts():
        a, b = int(r["st_a"]), int(r["st_b"])
        emp_nbr_set.add((a, b))
        emp_nbr_set.add((b, a))

    # Повторяющиеся многопользовательские быстрые пары (радио-перекрытие / ошибка БД)
    fast_pairs_df = (
        short_tr.filter((pl.col("adj_dist_km") >= 8.0) & (pl.col("v_adj_kmh") >= 220.0))
        .with_columns(
            pl.min_horizontal("prev_st", "station_id").alias("st_a"),
            pl.max_horizontal("prev_st", "station_id").alias("st_b"),
        )
        .group_by("st_a", "st_b")
        .agg(pl.col("user_id").n_unique().alias("fast_users"))
        .filter(pl.col("fast_users") >= emp_ho_min_users)
    )
    recurring_fast_set: set[tuple[int, int]] = set()
    for r in fast_pairs_df.to_dicts():
        a, b = int(r["st_a"]), int(r["st_b"])
        recurring_fast_set.add((a, b))
        recurring_fast_set.add((b, a))

    # Станционный класс (узел с долей >= 15% быстрых >=15км скачков у >=5 абонентов)
    st_edges = pl.concat(
        [
            short_tr.select(
                pl.col("prev_st").alias("station_id"), "user_id", "dist_km", "v_adj_kmh"
            ),
            short_tr.select("station_id", "user_id", "dist_km", "v_adj_kmh"),
        ],
        how="vertical",
    )
    st_classes: dict[int, str] = {int(s): "normal" for s in valid_list}
    if not st_edges.is_empty():
        fast_cond = (pl.col("dist_km") >= 15.0) & (pl.col("v_adj_kmh") >= 250.0)
        st_audit = st_edges.group_by("station_id").agg(
            pl.len().alias("n_tot"),
            pl.col("user_id").n_unique().alias("u"),
            pl.col("dist_km").median().alias("med_km"),
            pl.col("v_adj_kmh").median().alias("med_v"),
            fast_cond.sum().alias("n_fast"),
            pl.col("user_id").filter(fast_cond).n_unique().alias("u_fast"),
        )
        for r in st_audit.to_dicts():
            sid = int(r["station_id"])
            n_tot = max(int(r["n_tot"]), 1)
            u_cnt = int(r["u"])
            m_km = float(r["med_km"])
            m_v = float(r["med_v"])
            u_fast = int(r["u_fast"])
            fast_share = float(r["n_fast"]) / float(n_tot)
            r_loc = topology.r_local_map.get(sid, 1.0)
            if (u_fast >= 5 and fast_share >= 0.15) or (
                u_cnt >= 5 and m_km > max(10.0, 8.0 * r_loc) and m_v > 300.0
            ):
                st_classes[sid] = "suspected_footprint_mismatch"
            elif u_cnt >= 5 and m_km > max(10.0, 8.0 * r_loc):
                st_classes[sid] = "corridor_or_overshoot"

    # 2. Профили пользователей (строго >= min_warm_sessions, иначе abstain!)
    u_counts_df = ref_obs.group_by("user_id").agg(pl.len().alias("u_ref_n"))
    warm_users_df = u_counts_df.filter(pl.col("u_ref_n") >= min_warm_sessions)
    u_known_st = (
        ref_obs.join(warm_users_df.select("user_id"), on="user_id")
        .group_by("user_id")
        .agg(pl.col("station_id").unique().alias("known_sts"))
    )
    user_xy_map: dict[str, np.ndarray[Any, Any]] = {}
    for uid, st_l in zip(
        u_known_st["user_id"].to_list(), u_known_st["known_sts"].to_list(), strict=True
    ):
        idxs = [topology.idx_map[int(x)] for x in st_l if int(x) in topology.idx_map]
        if idxs:
            user_xy_map[uid] = topology.xy_km[idxs]

    u_st_cnt = ref_obs.group_by("user_id", "station_id").len().rename({"len": "u_st_n"})
    u_tw_cnt = (
        ref_obs.group_by("user_id", "is_wknd", "h4").len().rename({"len": "u_tw_n"})
    )

    n_ref_obs = max(len(ref_obs), 1)
    g_tw_prob = (
        ref_obs.group_by("is_wknd", "h4")
        .len()
        .with_columns((pl.col("len") / float(n_ref_obs)).alias("g_tw_p"))
        .select("is_wknd", "h4", "g_tw_p")
    )
    # P(h4 | station_id): суточный профиль станции (не штрафуем ночные хабы)
    st_tot = ref_obs.group_by("station_id").len().rename({"len": "st_tot_n"})
    st_h4_prob = (
        ref_obs.group_by("station_id", "h4")
        .len()
        .join(st_tot, on="station_id")
        .with_columns(
            ((pl.col("len") + 1.0) / (pl.col("st_tot_n") + 6.0)).alias("p_h4_st")
        )
        .select("station_id", "h4", "p_h4_st")
    )

    # 3. Иерархическая марковская матрица переходов + энтропия узла для CW-NLL
    g_pair = ref_tr.group_by("prev_st", "station_id").len().rename({"len": "g_pair_n"})
    g_prev = ref_tr.group_by("prev_st").len().rename({"len": "g_prev_n"})
    g_ent = (
        g_pair.join(g_prev, on="prev_st")
        .with_columns((pl.col("g_pair_n") / pl.col("g_prev_n")).alias("p"))
        .group_by("prev_st")
        .agg((-pl.col("p") * pl.col("p").log()).sum().alias("h_src"))
    )
    u_pair = (
        ref_tr.group_by("user_id", "prev_st", "station_id")
        .len()
        .rename({"len": "u_pair_n"})
    )
    u_prev = ref_tr.group_by("user_id", "prev_st").len().rename({"len": "u_prev_n"})

    return AnomalyReference(
        ref_start=ref_start,
        ref_end=ref_end,
        min_warm_sessions=min_warm_sessions,
        emp_nbr_pairs=frozenset(emp_nbr_set),
        recurring_fast_pairs=frozenset(recurring_fast_set),
        station_classes=st_classes,
        warm_users_df=warm_users_df,
        user_xy_map=user_xy_map,
        u_st_cnt=u_st_cnt,
        u_tw_cnt=u_tw_cnt,
        st_h4_prob=st_h4_prob,
        g_tw_prob=g_tw_prob,
        g_pair=g_pair,
        g_prev=g_prev,
        g_ent=g_ent,
        u_pair=u_pair,
        u_prev=u_prev,
    )


def score_transitions(
    transitions: pl.DataFrame,
    ref: AnomalyReference,
    topology: StationTopology,
    *,
    min_kinematic_adj_dist_km: float = 2.0,
    min_kinematic_dt_sec: int = 5,
) -> pl.DataFrame:
    """Считает раздельные каузальные скоры по 4 каналам с явным статусом `abstain`."""
    if transitions.is_empty():
        return transitions

    prev_arr = transitions["prev_st"].to_numpy()
    cur_arr = transitions["station_id"].to_numpy()
    emp_nbr = np.array(
        [
            1 if (int(a), int(b)) in ref.emp_nbr_pairs else 0
            for a, b in zip(prev_arr, cur_arr, strict=True)
        ],
        dtype=np.int8,
    )
    st_cls_prev = [ref.station_classes.get(int(a), "normal") for a in prev_arr]
    st_cls_cur = [ref.station_classes.get(int(b), "normal") for b in cur_arr]
    pair_st_class = [
        "suspected_footprint_mismatch"
        if (
            "suspected_footprint_mismatch" in (ca, cb)
            or (int(a), int(b)) in ref.recurring_fast_pairs
        )
        else (
            "corridor_or_overshoot"
            if ("corridor_or_overshoot" in (ca, cb))
            else "normal"
        )
        for a, b, ca, cb in zip(prev_arr, cur_arr, st_cls_prev, st_cls_cur, strict=True)
    ]

    e = (
        transitions.with_columns(
            pl.Series("is_emp_nbr", emp_nbr, dtype=pl.Int8),
            pl.Series("station_pair_class", pair_st_class, dtype=pl.String),
        )
        .join(ref.warm_users_df, on="user_id", how="left")
        .join(ref.u_st_cnt, on=["user_id", "station_id"], how="left")
        .join(ref.u_tw_cnt, on=["user_id", "is_wknd", "h4"], how="left")
        .join(ref.st_h4_prob, on=["station_id", "h4"], how="left")
        .join(ref.g_tw_prob, on=["is_wknd", "h4"], how="left")
        .join(ref.g_pair, on=["prev_st", "station_id"], how="left")
        .join(ref.g_prev, on="prev_st", how="left")
        .join(ref.g_ent, on="prev_st", how="left")
        .join(ref.u_pair, on=["user_id", "prev_st", "station_id"], how="left")
        .join(ref.u_prev, on=["user_id", "prev_st"], how="left")
    )

    u_ref_n = np.nan_to_num(e["u_ref_n"].to_numpy(), nan=0.0)
    is_warm = u_ref_n >= float(ref.min_warm_sessions)
    history_status = np.where(is_warm, "scored", "abstain")

    # 1. Дистанция до ближайшей знакомой БС (0 для знакомых, NaN при abstain)
    u_st_n = np.nan_to_num(e["u_st_n"].to_numpy(), nan=0.0)
    d_nearest = np.where(is_warm, 0.0, np.nan)
    uids_e = e["user_id"].to_list()
    sids_e = e["station_id"].to_numpy()
    by_u: dict[str, list[int]] = defaultdict(list)
    for r_idx, (uid_r, warm_r, seen_r) in enumerate(
        zip(uids_e, is_warm, u_st_n, strict=True)
    ):
        if warm_r and seen_r == 0 and uid_r in ref.user_xy_map:
            by_u[uid_r].append(r_idx)
    for uid_r, idx_list in by_u.items():
        pts_u = ref.user_xy_map[uid_r]
        q_idxs = [topology.idx_map[int(sids_e[r])] for r in idx_list]
        q_pts = topology.xy_km[q_idxs]
        diff = q_pts[:, None, :] - pts_u[None, :, :]
        mins = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        for r_i, v_m in zip(idx_list, mins, strict=True):
            d_nearest[r_i] = float(v_m)

    # 2. Строго нормированный P_spatial(B | A) (суммируется в 1.0 для каждой БС A)
    dk = e["dist_km"].to_numpy()
    z_a = np.array(
        [topology.spatial_norm_const.get(int(a), 1.0) for a in prev_arr],
        dtype=np.float64,
    )
    p_spatial = np.clip(
        np.exp(-dk / max(topology.spatial_decay_km, 0.5)) / z_a, 1e-9, 1.0
    )
    gp_n = np.nan_to_num(e["g_pair_n"].to_numpy(), nan=0.0)
    g_n = np.nan_to_num(e["g_prev_n"].to_numpy(), nan=0.0)
    p_g = (gp_n + 5.0 * p_spatial) / (g_n + 5.0)
    up_n = np.nan_to_num(e["u_pair_n"].to_numpy(), nan=0.0)
    u_n = np.nan_to_num(e["u_prev_n"].to_numpy(), nan=0.0)
    p_u = (up_n + 4.0 * p_g) / (u_n + 4.0)

    h_src = np.nan_to_num(e["h_src"].to_numpy(), nan=2.5)
    cw_markov_nll = -np.log(np.clip(p_u, 1e-9, 1.0)) / (1.0 + 0.5 * h_src)

    # 3. Удивление времени суток с поправкой на суточный профиль станции P(h4 | st)
    g_tw = np.nan_to_num(e["g_tw_p"].to_numpy(), nan=1.0 / 12.0)
    p_u_tw = (np.nan_to_num(e["u_tw_n"].to_numpy(), nan=0.0) + 3.0 * g_tw) / (
        u_ref_n + 3.0
    )
    p_st_h4 = np.nan_to_num(e["p_h4_st"].to_numpy(), nan=1.0 / 6.0)
    # Снижаем штраф на станциях, для которых ночной трафик типичен (p_st_h4 высок)
    time_surp_vs_st = np.where(
        is_warm,
        np.maximum(
            0.0, -np.log(np.clip(p_u_tw, 1e-4, 1.0)) + np.log(np.clip(g_tw, 1e-4, 1.0))
        )
        * np.clip(1.0 - p_st_h4, 0.25, 1.0),
        np.nan,
    )

    # 4. Пять ортогональных каналов (без смешивания пространства, времени и физики):
    # Канал 1 (Кинематика): v_adj_kmh (с поправкой на радиус БС и dt_jitter=30с;
    # многопользовательские ошибочные пары/БС маршрутизируются в инженерный аудит)
    is_trans = (e["event_kind"] == "transition").to_numpy()
    is_infra = np.array(
        [c == "suspected_footprint_mismatch" for c in pair_st_class], dtype=bool
    )
    adj_d = e["adj_dist_km"].to_numpy()
    dt_s = e["dt_start_sec"].to_numpy()
    v_adj = e["v_adj_kmh"].to_numpy()
    kinematic_score = np.where(
        is_trans
        & (~is_infra)
        & (adj_d > min_kinematic_adj_dist_km)
        & (dt_s >= min_kinematic_dt_sec),
        v_adj,
        0.0,
    )

    # Канал 2 (Перекрытия активных/одновременных удалённых БС)
    overlap_score = e["overlap_excess_km"].to_numpy().astype(np.float64)

    # Канал 3 (Осцилляции и штормы смен A<->B за последний час)
    n_sw = e["n_switches_1h"].to_numpy().astype(np.float64)
    n_rev = e["n_reversals_1h"].to_numpy().astype(np.float64)
    oscillation_score = np.where(is_trans, n_sw + 1.5 * n_rev, 0.0)

    # Канал 4 (Пространственный маршрут): накопительная 2-часовая сумма удивления
    # в незнакомой зоне (> 3 км от истории) с чистой поправкой на плавность шага
    # (без специальных коэффициентов на выходные дни).
    is_smooth_hop = (emp_nbr == 1) | ((adj_d <= 6.0) & (v_adj <= 80.0))
    smooth_mult = np.where(is_smooth_hop, 0.35, 1.0)
    d_near_fill = np.nan_to_num(d_nearest, nan=0.0)
    hop_spatial_surprise = np.where(
        is_trans & is_warm & (d_near_fill > 3.0),
        (cw_markov_nll + 0.5 * np.log1p(d_near_fill)) * smooth_mult,
        0.0,
    )

    # Канал 5 (Временной контекст): удивление времени суток на БС (NaN при abstain)
    temporal_context_score = np.where(is_warm, time_surp_vs_st, np.nan)

    scored = e.with_columns(
        pl.Series("history_status", history_status, dtype=pl.String),
        pl.Series("d_nearest_known_km", d_nearest, dtype=pl.Float64),
        pl.Series("cw_markov_nll", cw_markov_nll, dtype=pl.Float64),
        pl.Series("time_surp_vs_st", time_surp_vs_st, dtype=pl.Float64),
        pl.Series("kinematic_score", kinematic_score, dtype=pl.Float64),
        pl.Series("overlap_score", overlap_score, dtype=pl.Float64),
        pl.Series("oscillation_score", oscillation_score, dtype=pl.Float64),
        pl.Series("hop_spatial_surprise", hop_spatial_surprise, dtype=pl.Float64),
        pl.Series("temporal_context_score", temporal_context_score, dtype=pl.Float64),
        pl.col("start_time").dt.date().alias("day_bin"),
        pl.col("adj_dist_km").log1p().alias("log_adj_dist"),
        pl.col("v_adj_kmh").log1p().alias("log_v_adj"),
        pl.col("dt_start_sec")
        .cast(pl.Float64)
        .clip(lower_bound=0)
        .log1p()
        .alias("log_dt"),
        pl.col("active_diff_km").log1p().alias("log_active_diff"),
        pl.col("n_switches_1h").cast(pl.Float64).log1p().alias("log_switches_1h"),
        pl.col("n_reversals_1h").cast(pl.Float64).log1p().alias("log_reversals_1h"),
        pl.Series("log_d_nearest", np.log1p(d_near_fill), dtype=pl.Float64),
    ).sort(["user_id", "start_time", "event_kind"])

    # Скользящая 2-часовая сумма по (user_id, start_time) — строго каузальная
    sp_roll = (
        scored.rolling(index_column="start_time", period="2h", group_by="user_id")
        .agg(pl.col("hop_spatial_surprise").sum().alias("_spatial_2h"))
        .select("user_id", "start_time", "_spatial_2h")
        .unique(subset=["user_id", "start_time"], keep="last")
    )
    return (
        scored.join(sp_roll, on=["user_id", "start_time"], how="left")
        .with_columns(
            pl.when(pl.col("history_status") == "scored")
            .then(pl.col("_spatial_2h"))
            .otherwise(pl.lit(float("nan"), dtype=pl.Float64))
            .alias("spatial_route_score")
        )
        .drop("_spatial_2h")
    )


def deduplicate_user_incidents(
    scored: pl.DataFrame,
    score_col: str,
    threshold: float,
    *,
    channel_name: str,
    dedup_unit: str = "day",
) -> pl.DataFrame:
    """Схлопывает срабатывания канала до 1 инцидента на `(user_id, day_bin|hr_bin)`."""
    unit_col = "day_bin" if dedup_unit == "day" else "hr_bin"
    frame = (
        scored
        if unit_col in scored.columns
        else scored.with_columns(pl.col("start_time").dt.date().alias("day_bin"))
    )
    hits = frame.filter(
        pl.col(score_col).is_not_null()
        & pl.col(score_col).is_not_nan()
        & (pl.col(score_col) >= threshold)
    )
    if hits.is_empty():
        return hits.with_columns(
            pl.lit(channel_name).alias("channel"),
            pl.lit(0, dtype=pl.UInt32).alias("events_in_incident"),
        )
    return (
        hits.sort(
            ["user_id", unit_col, score_col, "t_s"],
            descending=[False, False, True, False],
        )
        .group_by("user_id", unit_col, maintain_order=True)
        .agg(
            pl.all().first(),
            pl.len().cast(pl.UInt32).alias("events_in_incident"),
        )
        .with_columns(pl.lit(channel_name).alias("channel"))
    )


def calibrate_incident_threshold(
    cal_scored: pl.DataFrame,
    score_col: str,
    *,
    active_users_days: float,
    target_incidents_per_1k_user_days: float = 2.0,
    min_threshold: float = 1e-6,
    dedup_unit: str = "day",
) -> float:
    """Подбирает порог канала в инцидентах на 1000 user-days (`day` или `hour`)."""
    unit_col = "day_bin" if dedup_unit == "day" else "hr_bin"
    frame = (
        cal_scored
        if unit_col in cal_scored.columns
        else cal_scored.with_columns(pl.col("start_time").dt.date().alias("day_bin"))
    )
    per_inc = (
        frame.filter(
            pl.col(score_col).is_not_null()
            & pl.col(score_col).is_not_nan()
            & (pl.col(score_col) > min_threshold)
        )
        .group_by("user_id", unit_col)
        .agg(pl.col(score_col).max().alias("inc_score"))
    )
    if per_inc.is_empty():
        return float("inf")
    scores = np.sort(per_inc["inc_score"].to_numpy().astype(np.float64))[::-1]
    budget = max(
        1, round(target_incidents_per_1k_user_days * active_users_days / 1000.0)
    )
    if budget >= len(scores):
        return float(scores[-1])
    return float(scores[budget - 1])


def detect_collective_network_events(
    sessions: pl.DataFrame | pl.LazyFrame,
    topology: StationTopology,
    ref_start: datetime,
    ref_end: datetime,
    eval_start: datetime,
    eval_end: datetime,
    *,
    ref_exclude_windows: list[tuple[datetime, datetime]] | None = None,
    holiday_windows: list[tuple[datetime, datetime]] | None = None,
    emp_nbr_pairs: frozenset[tuple[int, int]] | None = None,
    blackout_silence_share_min: float = 0.50,
    blackout_drop_share_min: float = 0.80,
    blackout_min_persist_hours: int = 2,
    local_min_lam_2h: float = 8.0,
    local_poisson_p_max: float = 5e-4,
    local_max_obs_ratio: float = 0.25,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Трёхклассовый коллективный детектор уровня сети (`станция × час`):
    1. `collector_blackout` (контроль качества сбора — НЕ радиоотказ!);
    2. `holiday_redistribution` (календарные праздники — 0 ложных отказов);
    3. `local_cell_outage` (2-часовой пуассоновский тест выживаемости на загруженных
       БС `lam_2h >= 8` + диагностика перетока по всем соседним станциям).
    """
    raw = sessions.collect() if isinstance(sessions, pl.LazyFrame) else sessions
    valid_list = topology.valid_st_ids.tolist()

    def _hourly(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.filter(pl.col("station_id").is_in(valid_list)).with_columns(
            pl.col("start_time").dt.truncate("1h").alias("hr_bin"),
            pl.col("start_time").dt.hour().cast(pl.Int8).alias("hour"),
            (pl.col("start_time").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
        )

    ref_h = _hourly(
        raw.filter(
            (pl.col("start_time") >= ref_start)
            & (pl.col("start_time") < ref_end)
            & (pl.col("end_time") <= ref_end)
        )
    )
    ref_h = _filter_exclude_windows(ref_h, "start_time", ref_exclude_windows)

    # Полная сетка часов референсного окна для корректного учёта нулей
    ref_hours_all = ref_h.select("hr_bin", "is_wknd", "hour").unique()
    n_ref_by_slot = (
        ref_hours_all.group_by("is_wknd", "hour").len().rename({"len": "n_slot_hrs"})
    )

    # Общегородская медиана стартов по (is_wknd, hour)
    city_ref = (
        ref_h.group_by("hr_bin", "is_wknd", "hour")
        .len()
        .group_by("is_wknd", "hour")
        .agg(pl.col("len").median().alias("city_med"))
    )

    # Почасовая пуассоновская интенсивность lam_hr и доля присутствия БС в каждом слоте
    st_ref_counts = ref_h.group_by("station_id", "hr_bin", "is_wknd", "hour").len()
    st_slot_stats = (
        st_ref_counts.group_by("station_id", "is_wknd", "hour")
        .agg(
            pl.len().alias("n_present"),
            pl.col("len").sum().alias("tot_starts"),
        )
        .join(n_ref_by_slot, on=["is_wknd", "hour"])
        .with_columns(
            (pl.col("n_present") / pl.col("n_slot_hrs")).alias("presence_rate"),
            (pl.col("tot_starts") / pl.col("n_slot_hrs")).alias("lam_hr"),
        )
    )

    # Оцениваем каждый час в [eval_start, eval_end)
    eval_h = _hourly(
        raw.filter(
            (pl.col("start_time") >= eval_start) & (pl.col("start_time") < eval_end)
        )
    )
    all_eval_hours = pl.datetime_range(
        eval_start, eval_end, interval="1h", closed="left", eager=True
    ).alias("hr_bin")
    eval_grid = pl.DataFrame({"hr_bin": all_eval_hours}).with_columns(
        pl.col("hr_bin").dt.hour().cast(pl.Int8).alias("hour"),
        (pl.col("hr_bin").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
    )
    city_eval = (
        eval_grid.join(
            eval_h.group_by("hr_bin").len().rename({"len": "city_starts"}),
            on="hr_bin",
            how="left",
        )
        .with_columns(pl.col("city_starts").fill_null(0))
        .join(city_ref, on=["is_wknd", "hour"], how="left")
    )

    # Доля молчащих среди обычно активных в этом (is_wknd, hour) станций (>= 70%)
    usually_active = st_slot_stats.filter(pl.col("presence_rate") >= 0.70).select(
        "station_id", "is_wknd", "hour"
    )
    n_usually_active = (
        usually_active.group_by("is_wknd", "hour").len().rename({"len": "n_exp_active"})
    )
    eval_st_counts = (
        eval_h.group_by("station_id", "hr_bin").len().rename({"len": "obs_starts"})
    )

    obs_active_per_hr = (
        eval_grid.join(usually_active, on=["is_wknd", "hour"])
        .join(eval_st_counts, on=["station_id", "hr_bin"], how="left")
        .with_columns(pl.col("obs_starts").fill_null(0))
        .group_by("hr_bin")
        .agg((pl.col("obs_starts") == 0).mean().alias("active_silence_share"))
    )

    hol_mask = pl.lit(False)
    if holiday_windows:
        for h0, h1 in holiday_windows:
            hol_mask = hol_mask | ((pl.col("hr_bin") >= h0) & (pl.col("hr_bin") < h1))

    hourly_status = (
        city_eval.join(obs_active_per_hr, on="hr_bin", how="left")
        .join(n_usually_active, on=["is_wknd", "hour"], how="left")
        .with_columns(
            pl.col("active_silence_share").fill_null(0.0),
            (
                1.0 - pl.col("city_starts") / pl.col("city_med").clip(lower_bound=1.0)
            ).alias("city_drop_share"),
            hol_mask.alias("is_holiday"),
        )
        .sort("hr_bin")
    )

    # Устойчивость blackout >= blackout_min_persist_hours подряд
    raw_blk = (
        hourly_status["active_silence_share"].to_numpy() >= blackout_silence_share_min
    ) & (hourly_status["city_drop_share"].to_numpy() >= blackout_drop_share_min)
    is_blk_hr = np.zeros(len(raw_blk), dtype=bool)
    idx_b = 0
    while idx_b < len(raw_blk):
        if raw_blk[idx_b]:
            end_b = idx_b
            while end_b < len(raw_blk) and raw_blk[end_b]:
                end_b += 1
            if (end_b - idx_b) >= blackout_min_persist_hours:
                is_blk_hr[idx_b:end_b] = True
            idx_b = end_b
        else:
            idx_b += 1

    hourly_status = hourly_status.with_columns(
        pl.Series("is_collector_blackout", is_blk_hr),
    ).with_columns(
        pl.when(pl.col("is_collector_blackout"))
        .then(pl.lit("collector_blackout"))
        .when(pl.col("is_holiday"))
        .then(pl.lit("holiday_redistribution"))
        .otherwise(pl.lit("ordinary"))
        .alias("network_regime")
    )

    # 3. Локальный 2-часовой пуассоновский тест отказа БС (вне blackout и праздников)
    # Строим соседей для КАЖДОЙ валидной БС (эмпирические хэндоверы + Вороной fallback)
    nbr_map: dict[int, list[int]] = defaultdict(list)
    edge_src = emp_nbr_pairs if emp_nbr_pairs else topology.voronoi_edges
    for a, b in edge_src:
        if len(nbr_map[a]) < 8:
            nbr_map[a].append(b)
    for sid in valid_list:
        if not nbr_map[sid]:
            for a, b in topology.voronoi_edges:
                if a == sid and len(nbr_map[sid]) < 5:
                    nbr_map[sid].append(b)

    # Наблюдаемые БС: хотя бы в одном часе lam_hr >= local_min_lam_2h / 3
    busy_st_ids = (
        st_slot_stats.filter(pl.col("lam_hr") >= local_min_lam_2h / 3.0)["station_id"]
        .unique()
        .to_list()
    )
    if not busy_st_ids:
        empty_out = pl.DataFrame(
            schema={
                "station_id": pl.Int32,
                "hr_bin": pl.Datetime("us"),
                "obs_2h": pl.Int64,
                "lam_2h": pl.Float64,
                "p_poisson": pl.Float64,
                "neighbor_excess_2h": pl.Float64,
                "has_neighbor_spillover": pl.Boolean,
            }
        )
        return hourly_status, empty_out

    # Все станции-кандидаты + их соседи (чтобы переток считался по ВСЕМ соседям!)
    needed_sts: set[int] = {int(x) for x in busy_st_ids}
    for sid in busy_st_ids:
        needed_sts.update(nbr_map.get(int(sid), []))

    st_grid = (
        pl.DataFrame(
            {"station_id": sorted(needed_sts)}, schema={"station_id": pl.Int32}
        )
        .join(
            hourly_status.select("hr_bin", "is_wknd", "hour", "network_regime"),
            how="cross",
        )
        .join(eval_st_counts, on=["station_id", "hr_bin"], how="left")
        .join(
            st_slot_stats.select("station_id", "is_wknd", "hour", "lam_hr"),
            on=["station_id", "is_wknd", "hour"],
            how="left",
        )
        .with_columns(
            pl.col("obs_starts").fill_null(0).cast(pl.Int64),
            pl.col("lam_hr").fill_null(0.0).cast(pl.Float64),
        )
        .sort(["station_id", "hr_bin"])
        .with_columns(
            (
                pl.col("obs_starts") + pl.col("obs_starts").shift(1).over("station_id")
            ).alias("obs_2h"),
            (pl.col("lam_hr") + pl.col("lam_hr").shift(1).over("station_id")).alias(
                "lam_2h"
            ),
            pl.col("network_regime").shift(1).over("station_id").alias("prev_regime"),
        )
        .with_columns((pl.col("obs_2h") - pl.col("lam_2h")).alias("delta_2h"))
    )

    delta_2h_lookup: dict[tuple[int, datetime], float] = {}
    for sid, hb, dl in zip(
        st_grid["station_id"].to_list(),
        st_grid["hr_bin"].to_list(),
        st_grid["delta_2h"].to_list(),
        strict=True,
    ):
        if dl is not None:
            delta_2h_lookup[(int(sid), hb)] = float(dl)

    cands = st_grid.filter(
        pl.col("station_id").is_in(busy_st_ids)
        & (pl.col("network_regime") == "ordinary")
        & (pl.col("prev_regime") == "ordinary")
        & (pl.col("lam_2h") >= local_min_lam_2h)
        & (pl.col("obs_2h") <= local_max_obs_ratio * pl.col("lam_2h"))
    )
    if cands.is_empty():
        empty_out = pl.DataFrame(
            schema={
                "station_id": pl.Int32,
                "hr_bin": pl.Datetime("us"),
                "obs_2h": pl.Int64,
                "lam_2h": pl.Float64,
                "p_poisson": pl.Float64,
                "neighbor_excess_2h": pl.Float64,
                "has_neighbor_spillover": pl.Boolean,
            }
        )
        return hourly_status, empty_out

    p_vals = poisson.cdf(
        cands["obs_2h"].to_numpy().astype(np.float64),
        cands["lam_2h"].to_numpy().astype(np.float64),
    )
    cands = cands.with_columns(pl.Series("p_poisson", p_vals, dtype=pl.Float64)).filter(
        pl.col("p_poisson") <= local_poisson_p_max
    )

    nbr_excess = []
    for sid, hb in zip(
        cands["station_id"].to_list(), cands["hr_bin"].to_list(), strict=True
    ):
        nbrs = nbr_map.get(int(sid), [])
        nbr_excess.append(
            sum(max(0.0, delta_2h_lookup.get((nb, hb), 0.0)) for nb in nbrs)
        )

    local_outages = (
        cands.with_columns(
            pl.Series("neighbor_excess_2h", nbr_excess, dtype=pl.Float64)
        )
        .with_columns(
            (
                pl.col("neighbor_excess_2h")
                >= 0.25 * (pl.col("lam_2h") - pl.col("obs_2h"))
            ).alias("has_neighbor_spillover")
        )
        .select(
            "station_id",
            "hr_bin",
            "obs_2h",
            "lam_2h",
            "p_poisson",
            "neighbor_excess_2h",
            "has_neighbor_spillover",
        )
    )

    return hourly_status, local_outages


def inject_raw_cell_outage(
    eval_sessions: pl.DataFrame,
    topology: StationTopology,
    emp_nbr_pairs: frozenset[tuple[int, int]],
    target_station: int,
    outage_start: datetime,
    *,
    duration_hours: int = 2,
    spill_fraction: float = 0.5,
    policy: str = "nearest_neighbor",
    seed: int = 42,
) -> pl.DataFrame:
    """Сквозная инъекция локального отказа БС прямо в сырые сессии."""
    rng = np.random.default_rng(seed)
    outage_end = outage_start + timedelta(hours=duration_hours)
    in_outage = (
        (pl.col("station_id") == target_station)
        & (pl.col("start_time") >= outage_start)
        & (pl.col("start_time") < outage_end)
    )
    affected = eval_sessions.filter(in_outage)
    untouched = eval_sessions.filter(~in_outage)
    if affected.is_empty():
        return eval_sessions

    n_aff = len(affected)
    if policy == "disappear":
        keep_mask = rng.random(n_aff) >= spill_fraction
        kept = affected.filter(pl.Series(keep_mask))
        return pl.concat([untouched, kept], how="vertical")

    t_lat, t_lon = topology.coord_map[target_station]
    d_all = haversine_array(
        np.full(len(topology.valid_st_ids), t_lat),
        np.full(len(topology.valid_st_ids), t_lon),
        topology.valid_lats,
        topology.valid_lons,
    )
    if policy == "nearest_neighbor":
        nbrs = [
            b
            for a, b in emp_nbr_pairs
            if a == target_station and b in topology.coord_map
        ]
        if not nbrs:
            order = np.argsort(d_all)
            nbrs = [int(topology.valid_st_ids[i]) for i in order[1:4]]
        targets = nbrs[:3]
    else:
        far_idx = np.flatnonzero((d_all >= 12.0) & (d_all <= 22.0))
        targets = (
            [int(topology.valid_st_ids[far_idx[0]])]
            if len(far_idx) > 0
            else [target_station]
        )

    move_mask = rng.random(n_aff) < spill_fraction
    new_sts = affected["station_id"].to_numpy().copy()
    new_lats = affected["latitude"].to_numpy().copy()
    new_lons = affected["longitude"].to_numpy().copy()
    for idx_m in np.flatnonzero(move_mask):
        pick = int(targets[int(rng.integers(0, len(targets)))])
        la, lo = topology.coord_map[pick]
        new_sts[idx_m] = pick
        new_lats[idx_m] = la
        new_lons[idx_m] = lo

    reassigned = affected.with_columns(
        pl.Series("station_id", new_sts, dtype=pl.Int32),
        pl.Series("latitude", new_lats, dtype=pl.Float64),
        pl.Series("longitude", new_lons, dtype=pl.Float64),
    )
    return pl.concat([untouched, reassigned], how="vertical")
