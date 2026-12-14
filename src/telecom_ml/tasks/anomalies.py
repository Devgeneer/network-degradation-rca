"""Каузальный многоканальный поиск аномалий в передвижениях абонентов (#9)."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Mapping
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
DEFAULT_BLACKOUT_WINDOW: tuple[datetime, datetime] = (
    datetime(2014, 10, 11, 23, 0, 0),
    datetime(2014, 10, 12, 23, 0, 0),
)

CHANNEL_SCORE_COLUMNS: dict[str, str] = {
    "kinematic": "kinematic_score",
    "overlap": "overlap_score",
    "oscillation": "oscillation_score",
    "spatial_route": "spatial_route_score",
    "temporal_context": "temporal_context_score",
}
PHYSICAL_CHANNELS: frozenset[str] = frozenset({"kinematic", "overlap", "oscillation"})
PERSONAL_CHANNELS: frozenset[str] = frozenset({"spatial_route", "temporal_context"})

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
        d_knn, idx_knn = tree.query(coords_rad, k=k_query)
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
                # Резервный симметричный k-NN граф при вырожденной геометрии
                for row_i, nbr_idxs in enumerate(idx_knn[:, 1:]):
                    u = int(st_ids[row_i])
                    for nb_i in nbr_idxs:
                        v = int(st_ids[int(nb_i)])
                        if u != v:
                            vor_edges.add((u, v))
                            vor_edges.add((v, u))
        else:
            for a_i in range(n_st):
                for b_i in range(a_i + 1, n_st):
                    u, v = int(st_ids[a_i]), int(st_ids[b_i])
                    vor_edges.add((u, v))
                    vor_edges.add((v, u))

        # Точная нормировка P_spatial(B | A) = exp(-d_hav/decay) / Z_A по всем B != A
        # Используем ту же haversine-метрику, что и в числителе score_transitions.
        norm_const = {}
        batch = 512
        inv_decay = -1.0 / max(spatial_decay_km, 0.5)
        lats_rad = np.radians(lats)
        lons_rad = np.radians(lons)
        cos_all = np.cos(lats_rad)
        for start_i in range(0, n_st, batch):
            end_i = min(start_i + batch, n_st)
            sin_dlat = np.sin(0.5 * (lats_rad[None, :] - lats_rad[start_i:end_i, None]))
            sin_dlon = np.sin(0.5 * (lons_rad[None, :] - lons_rad[start_i:end_i, None]))
            h_mat = np.clip(
                sin_dlat * sin_dlat
                + cos_all[start_i:end_i, None] * cos_all[None, :] * sin_dlon * sin_dlon,
                0.0,
                1.0,
            )
            dist_mat = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h_mat))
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
    blackout_window: tuple[datetime, datetime] | None = DEFAULT_BLACKOUT_WINDOW,
    coverage_factor: float = 1.2,
    dt_jitter_sec: float = 30.0,
    return_horizon_sec: int = 1800,
) -> pl.DataFrame:
    """Строго каузальный event-time реплей переходов, перекрытий и наблюдений.

    Гарантии:
    - Равные `(user_id, start_time)` объединяются как неупорядоченный батч без
      сортировки по будущему `end_time` и без использования ETL-флага
      `is_simultaneous_start`. В батче проверяются все пары «новая–новая» и
      «открытая–новая» по максимальному превышению покрытия (`overlap_excess_km`),
      все валидные открытые сессии сохраняются в heap, а цепочка разрывается.
    - Все активные открытые сессии хранятся в min-heap и закрываются строго при
      `end_time <= start_time`, выбирая пару с максимальным `overlap_excess_km`.
    - `station_id == -1`, 33 станции вне Шанхая и окно сбоя сбора `blackout_window`
      (по умолчанию `2014-10-11 23:00`..`2014-10-12 23:00` или диапазоны из
      `is_collection_blackout`) разрывают цепочку и очищают очереди `sw_q`/`st_q`.
    - Повторы на той же станции сохраняются как `event_kind == "observation"`
      (не засчитываются как смена и не обучают Markov, но оцениваются временным
      каналом).
    - Ретроспективный возврат `A -> B+ -> A` отмечается строго в момент возврата `A`.
    """
    schema_out: dict[str, Any] = {
        "user_id": pl.String,
        "prev_t_s": pl.Int64,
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
        "overlap_source_st": pl.Int32,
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
        "segment_id": pl.Int32,
    }

    def _empty_replay() -> pl.DataFrame:
        return pl.DataFrame(schema=schema_out).with_columns(
            pl.lit(None, dtype=pl.Datetime("us")).alias("prev_start_time"),
            pl.lit(None, dtype=pl.Datetime("us")).alias("start_time"),
            pl.lit(None, dtype=pl.Int8).alias("hour"),
            pl.lit(None, dtype=pl.Int8).alias("h4"),
            pl.lit(None, dtype=pl.Int8).alias("is_wknd"),
            pl.lit(None, dtype=pl.Datetime("us")).alias("hr_bin"),
        )

    raw = sessions.collect() if isinstance(sessions, pl.LazyFrame) else sessions
    if raw.is_empty():
        return _empty_replay()

    valid_ids_list = topology.valid_st_ids.tolist()
    has_blk_col = "is_collection_blackout" in raw.columns

    blk_spans: list[tuple[int, int]] = []
    if blackout_window is not None:
        blk_spans.append(
            (
                int((blackout_window[0] - TIME_ORIGIN).total_seconds()),
                int((blackout_window[1] - TIME_ORIGIN).total_seconds()),
            )
        )
        blk_expr = (pl.col("start_time") >= blackout_window[0]) & (
            pl.col("start_time") < blackout_window[1]
        )
    elif has_blk_col:
        blk_expr = pl.col("is_collection_blackout").fill_null(False)
        # Выделяем отдельные интервалы сбоя (не сливаем раздельные сбои в min/max)
        ts_blk = (
            raw.select(
                (pl.col("start_time") - pl.lit(TIME_ORIGIN))
                .dt.total_seconds()
                .cast(pl.Int64)
                .alias("t_s"),
                blk_expr.alias("is_blk"),
            )
            .group_by("t_s")
            .agg(pl.col("is_blk").any().alias("is_blk"))
            .sort("t_s")
        )
        ts_vals = ts_blk["t_s"].to_numpy()
        blk_vals = ts_blk["is_blk"].to_numpy()
        idx_r = 0
        n_r = len(ts_vals)
        while idx_r < n_r:
            if blk_vals[idx_r]:
                run_s = int(ts_vals[idx_r])
                run_e = run_s
                idx_r += 1
                while idx_r < n_r and blk_vals[idx_r]:
                    run_e = int(ts_vals[idx_r])
                    idx_r += 1
                blk_spans.append((run_s, run_e + 1))
            else:
                idx_r += 1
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

    coord_map = topology.coord_map
    r_map = topology.r_local_map
    vor_edges = topology.voronoi_edges

    def _best_overlap_pair(
        new_sts: list[int],
        open_cnts: dict[int, int],
    ) -> tuple[int, int, float, float, float]:
        """Возвращает (sa, sb, dist_km, r_sum, ov_exc) с макс. (ov_exc, dist_km)."""
        best_sa = -1
        best_sb = -1
        best_d = 0.0
        best_r = 0.0
        best_exc = -1.0
        n_new = len(new_sts)
        for a_i in range(n_new):
            sa = new_sts[a_i]
            la_a, lo_a = coord_map[sa]
            ra = r_map[sa]
            for b_i in range(a_i + 1, n_new):
                sb = new_sts[b_i]
                d_ab = haversine_scalar(la_a, lo_a, *coord_map[sb])
                r_ab = ra + r_map[sb]
                exc_ab = max(0.0, d_ab - coverage_factor * r_ab)
                if (exc_ab, d_ab) > (best_exc, best_d):
                    best_sa, best_sb = sa, sb
                    best_d, best_r, best_exc = d_ab, r_ab, exc_ab
        for ost in open_cnts:
            la_o, lo_o = coord_map[ost]
            ro = r_map[ost]
            for sb in new_sts:
                if ost == sb:
                    continue
                d_ob = haversine_scalar(la_o, lo_o, *coord_map[sb])
                r_ob = ro + r_map[sb]
                exc_ob = max(0.0, d_ob - coverage_factor * r_ob)
                if (exc_ob, d_ob) > (best_exc, best_d):
                    best_sa, best_sb = ost, sb
                    best_d, best_r, best_exc = d_ob, r_ob, exc_ob
        if best_exc < 0.0:
            return -1, -1, 0.0, 0.0, 0.0
        return best_sa, best_sb, best_d, best_r, best_exc

    # Разбиваем prep на целые группы абонентов (~200k строк на чанк) для низкой памяти
    all_uids = prep["user_id"].to_list()
    n_tot = len(all_uids)
    chunk_bounds: list[tuple[int, int]] = []
    chunk_target = 200_000
    c_start = 0
    while c_start < n_tot:
        c_end = min(c_start + chunk_target, n_tot)
        while c_end < n_tot and all_uids[c_end] == all_uids[c_end - 1]:
            c_end += 1
        chunk_bounds.append((c_start, c_end))
        c_start = c_end
    del all_uids

    out_chunks: list[pl.DataFrame] = []
    for c_s, c_e in chunk_bounds:
        sub_prep = prep.slice(c_s, c_e - c_s)
        u_col = sub_prep["user_id"].to_list()
        ts_col = sub_prep["t_s"].to_numpy()
        te_max_col = sub_prep["t_e_max"].to_numpy()
        st_lists = sub_prep["st_list"].to_list()
        te_lists = sub_prep["te_list"].to_list()
        blk_col = sub_prep["is_blk"].to_numpy()
        out_rows: list[tuple[Any, ...]] = []
        n_sub = len(u_col)
        i = 0
        while i < n_sub:
            uid = u_col[i]
            j = i
            while j < n_sub and u_col[j] == uid:
                j += 1

            open_heap: list[tuple[int, int]] = []
            open_counts: dict[int, int] = defaultdict(int)
            last_st = -1
            last_ts = -1
            last_te = -1
            prev_batch_ts: int | None = None
            segment_id = 0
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

                # 2. Пересечение blackout проверяем по времени предыдущего батча
                #    независимо от состояния цепочки станций (даже при last_st == -1).
                crossed_blk = prev_batch_ts is not None and any(
                    prev_batch_ts < b_e and ts >= b_s for b_s, b_e in blk_spans
                )
                if is_blk or crossed_blk:
                    open_heap.clear()
                    open_counts.clear()
                    sw_q.clear()
                    st_q.clear()
                    last_st = last_ts = last_te = -1
                    run_hist.clear()
                    segment_id += 1
                    if is_blk:
                        prev_batch_ts = ts
                        continue

                # 3. Очищаем часовые очереди ДО выбора ветки (A/B/C)
                cutoff_1h = ts - 3600
                while sw_q and sw_q[0][0] < cutoff_1h:
                    sw_q.popleft()
                while st_q and st_q[0][0] < cutoff_1h:
                    st_q.popleft()

                valid_in_batch = sorted({int(x) for x in sts_raw if int(x) >= 0})
                has_invalid_in_batch = any(int(x) < 0 for x in sts_raw)
                sod = ts % 86400
                prev_batch_ts = ts

                # Ветка A: одновременный старт на 2+ разных валидных БС
                if len(valid_in_batch) >= 2:
                    segment_id += 1
                    sa, sb, best_d, best_r, best_exc = _best_overlap_pair(
                        valid_in_batch, open_counts
                    )
                    out_rows.append(
                        (
                            uid,
                            ts,
                            ts,
                            te_max,
                            sa,
                            sb,
                            0,
                            0,
                            best_d,
                            best_exc,
                            best_r,
                            0.0,
                            0.0,
                            1 if (sa, sb) in vor_edges else 0,
                            sa,
                            best_d,
                            best_exc,
                            1,
                            len(sw_q),
                            0,
                            len({x[1] for x in st_q} | set(valid_in_batch)),
                            0,
                            0.0,
                            _is_rollover_minute(sod),
                            "simultaneous_multi_bs",
                            segment_id,
                        )
                    )
                    for st_v, te_v in zip(sts_raw, tes_raw, strict=True):
                        st_i, te_i = int(st_v), int(te_v)
                        if st_i >= 0 and te_i > ts:
                            heapq.heappush(open_heap, (te_i, st_i))
                            open_counts[st_i] += 1
                    last_st = last_ts = last_te = -1
                    sw_q.clear()
                    st_q.clear()
                    run_hist.clear()
                    segment_id += 1
                    continue

                # Ветка B: батч содержит неизвестную (-1) / невалидную БС
                if has_invalid_in_batch or not valid_in_batch:
                    segment_id += 1
                    if len(valid_in_batch) == 1:
                        st_v1 = valid_in_batch[0]
                        sa, sb, best_d, best_r, best_exc = _best_overlap_pair(
                            [st_v1], open_counts
                        )
                        if sa >= 0 and best_exc > 0.0:
                            out_rows.append(
                                (
                                    uid,
                                    ts,
                                    ts,
                                    te_max,
                                    sa,
                                    sb,
                                    0,
                                    0,
                                    best_d,
                                    best_exc,
                                    best_r,
                                    0.0,
                                    0.0,
                                    1 if (sa, sb) in vor_edges else 0,
                                    sa,
                                    best_d,
                                    best_exc,
                                    0,
                                    0,
                                    0,
                                    1,
                                    0,
                                    0.0,
                                    _is_rollover_minute(sod),
                                    "active_overlap_only",
                                    segment_id,
                                )
                            )
                        else:
                            out_rows.append(
                                (
                                    uid,
                                    ts,
                                    ts,
                                    te_max,
                                    st_v1,
                                    st_v1,
                                    0,
                                    0,
                                    0.0,
                                    0.0,
                                    2.0 * r_map[st_v1],
                                    0.0,
                                    0.0,
                                    0,
                                    sa,
                                    best_d,
                                    best_exc,
                                    0,
                                    0,
                                    0,
                                    1,
                                    0,
                                    0.0,
                                    _is_rollover_minute(sod),
                                    "observation",
                                    segment_id,
                                )
                            )
                        for st_v, te_v in zip(sts_raw, tes_raw, strict=True):
                            st_i, te_i = int(st_v), int(te_v)
                            if st_i >= 0 and te_i > ts:
                                heapq.heappush(open_heap, (te_i, st_i))
                                open_counts[st_i] += 1
                    last_st = last_ts = last_te = -1
                    sw_q.clear()
                    st_q.clear()
                    run_hist.clear()
                    segment_id += 1
                    continue

                # Ветка C: одиночная валидная станция st_id
                st_id = valid_in_batch[0]
                st_q.append((ts, st_id))

                ov_sa, _, active_diff_km, active_r_ov, active_ov_exc = (
                    _best_overlap_pair([st_id], open_counts)
                )
                active_diff_st = ov_sa

                if last_st == st_id or last_st < 0:
                    if active_diff_st >= 0 and active_ov_exc > 0.0:
                        out_rows.append(
                            (
                                uid,
                                ts,
                                ts,
                                te_max,
                                active_diff_st,
                                st_id,
                                max(0, ts - last_ts) if last_st >= 0 else 0,
                                (ts - last_te) if last_st >= 0 else 0,
                                active_diff_km,
                                active_ov_exc,
                                active_r_ov,
                                0.0,
                                0.0,
                                1 if (active_diff_st, st_id) in vor_edges else 0,
                                active_diff_st,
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
                                segment_id,
                            )
                        )
                    else:
                        out_rows.append(
                            (
                                uid,
                                ts,
                                ts,
                                te_max,
                                st_id,
                                st_id,
                                max(0, ts - last_ts) if last_st >= 0 else 0,
                                (ts - last_te) if last_st >= 0 else 0,
                                0.0,
                                0.0,
                                2.0 * r_map[st_id],
                                0.0,
                                0.0,
                                0,
                                active_diff_st,
                                active_diff_km,
                                active_ov_exc,
                                0,
                                len(sw_q),
                                0,
                                len({x[1] for x in st_q}),
                                0,
                                0.0,
                                _is_rollover_minute(sod),
                                "observation",
                                segment_id,
                            )
                        )
                    if last_st == st_id and run_hist:
                        f0, _, s0 = run_hist[-1]
                        run_hist[-1] = (f0, ts, s0)
                        last_ts = ts
                        last_te = max(last_te, te_max)
                    else:
                        run_hist.append((ts, ts, st_id))
                        if len(run_hist) > 5:
                            run_hist.pop(0)
                        last_st, last_ts, last_te = st_id, ts, te_max
                    for st_v, te_v in zip(sts_raw, tes_raw, strict=True):
                        st_i, te_i = int(st_v), int(te_v)
                        if st_i >= 0 and te_i > ts:
                            heapq.heappush(open_heap, (te_i, st_i))
                            open_counts[st_i] += 1
                    continue

                # Переход last_st -> st_id (сохраняем overlap_source_st отдельно!)
                cur_lat, cur_lon = coord_map[st_id]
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

                is_aba = 0
                aba_km = 0.0
                if len(run_hist) >= 2 and run_hist[-2][2] == st_id:
                    leave_a_ts = run_hist[-2][1]
                    if 0 < (ts - leave_a_ts) <= return_horizon_sec:
                        is_aba = 1
                        aba_km = dist_km

                out_rows.append(
                    (
                        uid,
                        last_ts,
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
                        active_diff_st,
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
                        segment_id,
                    )
                )

                run_hist.append((ts, ts, st_id))
                if len(run_hist) > 5:
                    run_hist.pop(0)
                last_st, last_ts, last_te = st_id, ts, te_max
                for st_v, te_v in zip(sts_raw, tes_raw, strict=True):
                    st_i, te_i = int(st_v), int(te_v)
                    if st_i >= 0 and te_i > ts:
                        heapq.heappush(open_heap, (te_i, st_i))
                        open_counts[st_i] += 1
            i = j

        if out_rows:
            out_chunks.append(pl.DataFrame(out_rows, schema=schema_out, orient="row"))
        del out_rows, u_col, ts_col, te_max_col, st_lists, te_lists, blk_col, sub_prep

    if not out_chunks:
        return _empty_replay()

    return (
        pl.concat(out_chunks, how="vertical")
        .with_columns(
            (pl.lit(TIME_ORIGIN) + pl.duration(seconds=pl.col("prev_t_s"))).alias(
                "prev_start_time"
            ),
            (pl.lit(TIME_ORIGIN) + pl.duration(seconds=pl.col("t_s"))).alias(
                "start_time"
            ),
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


def _filter_exclude_transition_spans(
    df: pl.DataFrame,
    start_col: str,
    end_col: str,
    exclude_windows: list[tuple[datetime, datetime]] | None,
) -> pl.DataFrame:
    """Исключает переходы, начало, конец или отрезок которых пересекают exclude."""
    if not exclude_windows:
        return df
    mask = pl.lit(True)
    for w0, w1 in exclude_windows:
        mask = mask & ~((pl.col(start_col) < w1) & (pl.col(end_col) >= w0))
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

    # Исключаем переходы, если любая из двух сессий вышла за [ref_start, ref_end),
    # не завершилась к ref_end или отрезок перехода пересекает исключённое окно.
    prev_ts_expr = (
        pl.col("prev_start_time")
        if "prev_start_time" in transitions.columns
        else (pl.col("start_time") - pl.duration(seconds=pl.col("dt_start_sec")))
    )
    prev_te_expr = pl.col("start_time") - pl.duration(seconds=pl.col("gap_sec"))
    ref_tr = transitions.with_columns(
        prev_ts_expr.alias("_prev_st_dt"),
        prev_te_expr.alias("_prev_end_dt"),
    ).filter(
        (pl.col("event_kind") == "transition")
        & (pl.col("_prev_st_dt") >= ref_start)
        & (pl.col("_prev_end_dt") <= ref_end)
        & (pl.col("start_time") >= ref_start)
        & (pl.col("start_time") < ref_end)
        & ((pl.lit(TIME_ORIGIN) + pl.duration(seconds=pl.col("t_e"))) <= ref_end)
    )
    ref_tr = _filter_exclude_transition_spans(
        ref_tr, "_prev_st_dt", "start_time", exclude_windows
    ).drop("_prev_st_dt", "_prev_end_dt")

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
    # P(h4 | station_id): все 6 интервалов (0..5) заполняем нулями до сглаживания,
    # чтобы профиль каждой обученной БС строго нормировался к 1.0!
    st_tot = ref_obs.group_by("station_id").len().rename({"len": "st_tot_n"})
    all_h4 = pl.DataFrame({"h4": pl.Series([0, 1, 2, 3, 4, 5], dtype=pl.Int8)})
    st_h4_obs = ref_obs.group_by("station_id", "h4").len()
    st_h4_prob = (
        st_tot.join(all_h4, how="cross")
        .join(st_h4_obs, on=["station_id", "h4"], how="left")
        .with_columns(pl.col("len").fill_null(0))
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
    """Считает раздельные каузальные скоры по 5 каналам с явным статусом `abstain`."""
    if transitions.is_empty():
        return transitions.with_columns(
            pl.lit(None, dtype=pl.Int8).alias("is_emp_nbr"),
            pl.lit(None, dtype=pl.String).alias("station_pair_class"),
            pl.lit(None, dtype=pl.UInt32).alias("u_ref_n"),
            pl.lit(None, dtype=pl.UInt32).alias("u_st_n"),
            pl.lit(None, dtype=pl.UInt32).alias("u_tw_n"),
            pl.lit(None, dtype=pl.Float64).alias("p_h4_st"),
            pl.lit(None, dtype=pl.Float64).alias("g_tw_p"),
            pl.lit(None, dtype=pl.UInt32).alias("g_pair_n"),
            pl.lit(None, dtype=pl.UInt32).alias("g_prev_n"),
            pl.lit(None, dtype=pl.Float64).alias("h_src"),
            pl.lit(None, dtype=pl.UInt32).alias("u_pair_n"),
            pl.lit(None, dtype=pl.UInt32).alias("u_prev_n"),
            pl.lit(None, dtype=pl.String).alias("history_status"),
            pl.lit(None, dtype=pl.Float64).alias("d_nearest_known_km"),
            pl.lit(None, dtype=pl.Float64).alias("cw_markov_nll"),
            pl.lit(None, dtype=pl.Float64).alias("time_surp_vs_st"),
            pl.lit(None, dtype=pl.Float64).alias("kinematic_score"),
            pl.lit(None, dtype=pl.Float64).alias("overlap_score"),
            pl.lit(None, dtype=pl.Float64).alias("oscillation_score"),
            pl.lit(None, dtype=pl.Float64).alias("hop_spatial_surprise"),
            pl.lit(None, dtype=pl.Float64).alias("temporal_context_score"),
            pl.lit(None, dtype=pl.Date).alias("day_bin"),
            pl.lit(None, dtype=pl.Float64).alias("log_adj_dist"),
            pl.lit(None, dtype=pl.Float64).alias("log_v_adj"),
            pl.lit(None, dtype=pl.Float64).alias("log_dt"),
            pl.lit(None, dtype=pl.Float64).alias("log_active_diff"),
            pl.lit(None, dtype=pl.Float64).alias("log_switches_1h"),
            pl.lit(None, dtype=pl.Float64).alias("log_reversals_1h"),
            pl.lit(None, dtype=pl.Float64).alias("log_d_nearest"),
            pl.lit(None, dtype=pl.Float64).alias("spatial_route_score"),
        )

    prev_in = transitions["prev_st"].to_numpy()
    cur_in = transitions["station_id"].to_numpy()
    emp_nbr_in = np.array(
        [
            1 if (int(a), int(b)) in ref.emp_nbr_pairs else 0
            for a, b in zip(prev_in, cur_in, strict=True)
        ],
        dtype=np.int8,
    )
    pair_st_class_in = [
        "suspected_footprint_mismatch"
        if (
            "suspected_footprint_mismatch"
            in (
                ref.station_classes.get(int(a), "normal"),
                ref.station_classes.get(int(b), "normal"),
            )
            or (int(a), int(b)) in ref.recurring_fast_pairs
        )
        else (
            "corridor_or_overshoot"
            if (
                "corridor_or_overshoot"
                in (
                    ref.station_classes.get(int(a), "normal"),
                    ref.station_classes.get(int(b), "normal"),
                )
            )
            else "normal"
        )
        for a, b in zip(prev_in, cur_in, strict=True)
    ]

    # Сохраняем порядок строк через maintain_order="left" и после join читаем
    # ВСЕ массивы исключительно из `e` (исключая позиционное смешение).
    e = (
        transitions.with_columns(
            pl.Series("is_emp_nbr", emp_nbr_in, dtype=pl.Int8),
            pl.Series("station_pair_class", pair_st_class_in, dtype=pl.String),
        )
        .join(ref.warm_users_df, on="user_id", how="left", maintain_order="left")
        .join(
            ref.u_st_cnt,
            on=["user_id", "station_id"],
            how="left",
            maintain_order="left",
        )
        .join(
            ref.u_tw_cnt,
            on=["user_id", "is_wknd", "h4"],
            how="left",
            maintain_order="left",
        )
        .join(
            ref.st_h4_prob,
            on=["station_id", "h4"],
            how="left",
            maintain_order="left",
        )
        .join(
            ref.g_tw_prob,
            on=["is_wknd", "h4"],
            how="left",
            maintain_order="left",
        )
        .join(
            ref.g_pair,
            on=["prev_st", "station_id"],
            how="left",
            maintain_order="left",
        )
        .join(ref.g_prev, on="prev_st", how="left", maintain_order="left")
        .join(ref.g_ent, on="prev_st", how="left", maintain_order="left")
        .join(
            ref.u_pair,
            on=["user_id", "prev_st", "station_id"],
            how="left",
            maintain_order="left",
        )
        .join(
            ref.u_prev,
            on=["user_id", "prev_st"],
            how="left",
            maintain_order="left",
        )
    )

    prev_arr = e["prev_st"].to_numpy()
    emp_nbr = e["is_emp_nbr"].to_numpy()
    is_infra = (e["station_pair_class"] == "suspected_footprint_mismatch").to_numpy()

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

    # 2. Строго нормированный P_spatial(B | A) (haversine в числителе и знаменателе)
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
    time_surp_vs_st = np.where(
        is_warm,
        np.maximum(
            0.0, -np.log(np.clip(p_u_tw, 1e-4, 1.0)) + np.log(np.clip(g_tw, 1e-4, 1.0))
        )
        * np.clip(1.0 - p_st_h4, 0.25, 1.0),
        np.nan,
    )

    # 4. Пять ортогональных каналов (без смешивания пространства, времени и физики):
    is_trans = (e["event_kind"] == "transition").to_numpy()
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

    overlap_score = e["overlap_excess_km"].to_numpy().astype(np.float64)

    n_sw = e["n_switches_1h"].to_numpy().astype(np.float64)
    n_rev = e["n_reversals_1h"].to_numpy().astype(np.float64)
    oscillation_score = np.where(is_trans, n_sw + 1.5 * n_rev, 0.0)

    is_smooth_hop = (emp_nbr == 1) | ((adj_d <= 6.0) & (v_adj <= 80.0))
    smooth_mult = np.where(is_smooth_hop, 0.35, 1.0)
    d_near_fill = np.nan_to_num(d_nearest, nan=0.0)
    # Новизна перехода (cw_markov_nll для ранее не встречавшегося перехода абонента)
    # учитывается независимо от новизны конечной БС (d_near_fill).
    transition_novelty = np.where(up_n == 0.0, cw_markov_nll, 0.0)
    destination_novelty = np.where(d_near_fill > 0.0, 0.5 * np.log1p(d_near_fill), 0.0)
    hop_spatial_surprise = np.where(
        is_trans & is_warm,
        (transition_novelty + destination_novelty) * smooth_mult,
        0.0,
    )

    # Канал 5 (Временной контекст): оценивается на ВСЕХ валидных наблюдениях
    # (включая `observation` на той же БС, чтобы ночные подключения не терялись).
    temporal_context_score = np.where(is_warm, time_surp_vs_st, np.nan)

    has_seg = "segment_id" in e.columns
    roll_group: list[str] = ["user_id", "segment_id"] if has_seg else ["user_id"]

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
    ).sort([*roll_group, "start_time", "event_kind"])

    # Скользящая 2-часовая сумма по непрерывному сегменту траектории (без накопления
    # через разрывы `-1`, невалидные БС, blackout и simultaneous_multi_bs)
    sp_roll = (
        scored.rolling(index_column="start_time", period="2h", group_by=roll_group)
        .agg(pl.col("hop_spatial_surprise").sum().alias("_spatial_2h"))
        .select(*roll_group, "start_time", "_spatial_2h")
        .unique(subset=[*roll_group, "start_time"], keep="last")
    )
    return (
        scored.join(
            sp_roll,
            on=[*roll_group, "start_time"],
            how="left",
            maintain_order="left",
        )
        .with_columns(
            pl.when(pl.col("history_status") == "scored")
            .then(pl.col("_spatial_2h"))
            .otherwise(pl.lit(float("nan"), dtype=pl.Float64))
            .alias("spatial_route_score")
        )
        .drop("_spatial_2h")
    )


def _resolve_dedup_unit(
    frame: pl.DataFrame, dedup_unit: str
) -> tuple[pl.DataFrame, str]:
    """Проверяет `dedup_unit` и гарантирует наличие нужной колонки бина."""
    if dedup_unit == "day":
        unit_col = "day_bin"
        if unit_col not in frame.columns:
            frame = frame.with_columns(pl.col("start_time").dt.date().alias("day_bin"))
        return frame, unit_col
    if dedup_unit == "hour":
        unit_col = "hr_bin"
        if unit_col not in frame.columns:
            frame = frame.with_columns(
                pl.col("start_time").dt.truncate("1h").alias("hr_bin")
            )
        return frame, unit_col
    raise ValueError(f"Unsupported dedup_unit {dedup_unit!r}; expected 'day' or 'hour'")


def deduplicate_user_incidents(
    scored: pl.DataFrame,
    score_col: str,
    threshold: float,
    *,
    channel_name: str,
    dedup_unit: str = "day",
) -> pl.DataFrame:
    """Схлопывает срабатывания канала до 1 инцидента на `(user_id, day_bin|hr_bin)`."""
    frame, unit_col = _resolve_dedup_unit(scored, dedup_unit)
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
    if active_users_days < 0.0:
        raise ValueError(f"active_users_days must be >= 0, got {active_users_days}")
    if target_incidents_per_1k_user_days < 0.0:
        raise ValueError(
            "target_incidents_per_1k_user_days must be >= 0, "
            f"got {target_incidents_per_1k_user_days}"
        )
    frame, unit_col = _resolve_dedup_unit(cal_scored, dedup_unit)
    budget = math.floor(
        target_incidents_per_1k_user_days * active_users_days / 1000.0 + 1e-12
    )
    if budget <= 0:
        return float("inf")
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
    if budget >= len(scores):
        return float(scores[-1])
    cand = float(scores[budget - 1])
    # Если граница рассекает группу одинаковых скоров, исключаем её целиком,
    # чтобы условие `score >= threshold` гарантированно не превышало бюджет.
    if scores[budget] == cand:
        strict_above = scores[scores > cand]
        if len(strict_above) == 0:
            return float("inf")
        return float(strict_above[-1])
    return cand


def _bh_adjust_pvalues(pvals: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Поправка Бенджамини–Хохберга (FDR) по всем M проверкам в окне."""
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(pvals)
    p_sorted = pvals[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p_sorted * float(m) / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_sorted
    return q


def _validate_hour_aligned(name: str, dt: datetime) -> None:
    if dt.minute != 0 or dt.second != 0 or dt.microsecond != 0:
        raise ValueError(f"{name} must be aligned to a whole hour, got {dt!r}")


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
    local_fdr_alpha: float = 0.01,
    local_poisson_p_max: float = 5e-4,
    local_max_obs_ratio: float = 0.25,
    local_spillover_z_min: float = 2.0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Трёхклассовый каузальный детектор уровня сети (`станция × час`):
    1. `collector_blackout` / `collector_blackout_suspect` (строго каузальный
       статус по закрытии часа без заглядывания в будущее; полный ретроспективный
       интервал выносится в отдельную колонку `is_collector_blackout_retro`);
    2. `holiday_redistribution` (календарные праздники — 0 ложных отказов);
    3. `local_cell_outage` (2-часовой пуассоновский тест с почасовой поправкой
       Бенджамини–Хохберга `q_fdr <= local_fdr_alpha` по ВСЕМ M наблюдаемым БС
       данного часа + проверка перетока по всем соседям без произвольного лимита).
    """
    _validate_hour_aligned("ref_start", ref_start)
    _validate_hour_aligned("ref_end", ref_end)
    _validate_hour_aligned("eval_start", eval_start)
    _validate_hour_aligned("eval_end", eval_end)
    if ref_start >= ref_end:
        raise ValueError("ref_start must be strictly before ref_end")
    if eval_start >= eval_end:
        raise ValueError("eval_start must be strictly before eval_end")
    if eval_start < ref_end:
        raise ValueError(
            f"eval_start ({eval_start!r}) must be >= ref_end ({ref_end!r}) "
            "to prevent leakage from the evaluation period into reference stats"
        )

    raw = sessions.collect() if isinstance(sessions, pl.LazyFrame) else sessions
    valid_list = topology.valid_st_ids.tolist()

    def _hourly(frame: pl.DataFrame) -> pl.DataFrame:
        return frame.filter(pl.col("station_id").is_in(valid_list)).with_columns(
            pl.col("start_time").dt.truncate("1h").alias("hr_bin"),
            pl.col("start_time").dt.hour().cast(pl.Int8).alias("hour"),
            (pl.col("start_time").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
        )

    # Полная календарная сетка часов референсного окна (учитывает часы с 0 стартов!)
    ref_grid = pl.DataFrame(
        {
            "hr_bin": pl.datetime_range(
                ref_start, ref_end, interval="1h", closed="left", eager=True
            )
        }
    ).with_columns(
        pl.col("hr_bin").dt.hour().cast(pl.Int8).alias("hour"),
        (pl.col("hr_bin").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
    )
    ref_grid = _filter_exclude_windows(ref_grid, "hr_bin", ref_exclude_windows)
    n_ref_by_slot = (
        ref_grid.group_by("is_wknd", "hour").len().rename({"len": "n_slot_hrs"})
    )

    ref_h = _hourly(
        raw.filter(
            (pl.col("start_time") >= ref_start)
            & (pl.col("start_time") < ref_end)
            & (pl.col("end_time") <= ref_end)
        )
    ).join(ref_grid.select("hr_bin"), on="hr_bin", how="semi")

    # Общегородская медиана стартов по (is_wknd, hour) с учётом нулевых часов
    city_ref = (
        ref_grid.join(
            ref_h.group_by("hr_bin").len().rename({"len": "city_starts"}),
            on="hr_bin",
            how="left",
        )
        .with_columns(pl.col("city_starts").fill_null(0))
        .group_by("is_wknd", "hour")
        .agg(pl.col("city_starts").median().alias("city_med"))
    )

    # Почасовая пуассоновская интенсивность lam_hr и доля присутствия БС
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

    # Прогреваем каузальное состояние (2-часовое окно и серию blackout) на прошлых
    # часах [eval_fetch_start, eval_start), а перед возвратом обрезаем к eval_start!
    warmup_hours = max(1, blackout_min_persist_hours - 1)
    eval_fetch_start = eval_start - timedelta(hours=warmup_hours)
    eval_h = _hourly(
        raw.filter(
            (pl.col("start_time") >= eval_fetch_start)
            & (pl.col("start_time") < eval_end)
        )
    )
    all_eval_hours = pl.datetime_range(
        eval_fetch_start, eval_end, interval="1h", closed="left", eager=True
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

    # Строго каузальное подтверждение blackout: час t помечается подтверждённым
    # ТОЛЬКО когда подряд набралось >= blackout_min_persist_hours часов <= t.
    # Первые (k-1) часов получают каузальный статус `collector_blackout_suspect`,
    # а полный ретроспективный интервал сохраняется в `is_collector_blackout_retro`.
    raw_blk = (
        hourly_status["active_silence_share"].to_numpy() >= blackout_silence_share_min
    ) & (hourly_status["city_drop_share"].to_numpy() >= blackout_drop_share_min)
    n_hrs = len(raw_blk)
    is_blk_causal = np.zeros(n_hrs, dtype=bool)
    is_blk_suspect = np.zeros(n_hrs, dtype=bool)
    is_blk_retro = np.zeros(n_hrs, dtype=bool)
    run_len = 0
    for idx_t in range(n_hrs):
        if raw_blk[idx_t]:
            run_len += 1
            if run_len >= blackout_min_persist_hours:
                is_blk_causal[idx_t] = True
            else:
                is_blk_suspect[idx_t] = True
        else:
            run_len = 0

    idx_b = 0
    while idx_b < n_hrs:
        if raw_blk[idx_b]:
            end_b = idx_b
            while end_b < n_hrs and raw_blk[end_b]:
                end_b += 1
            if (end_b - idx_b) >= blackout_min_persist_hours:
                is_blk_retro[idx_b:end_b] = True
            idx_b = end_b
        else:
            idx_b += 1

    hourly_status = hourly_status.with_columns(
        pl.Series("is_collector_blackout", is_blk_causal),
        pl.Series("is_blackout_suspect", is_blk_suspect),
        pl.Series("is_collector_blackout_retro", is_blk_retro),
    ).with_columns(
        pl.when(pl.col("is_collector_blackout"))
        .then(pl.lit("collector_blackout"))
        .when(pl.col("is_blackout_suspect"))
        .then(pl.lit("collector_blackout_suspect"))
        .when(pl.col("is_holiday"))
        .then(pl.lit("holiday_redistribution"))
        .otherwise(pl.lit("ordinary"))
        .alias("network_regime")
    )

    # 3. Полный граф соседей (без произвольного лимита числа соседей!)
    emp_adj: dict[int, set[int]] = defaultdict(set)
    if emp_nbr_pairs:
        for a, b in emp_nbr_pairs:
            if a in topology.coord_map and b in topology.coord_map and a != b:
                emp_adj[a].add(b)
    vor_adj: dict[int, set[int]] = defaultdict(set)
    for a, b in topology.voronoi_edges:
        if a in topology.coord_map and b in topology.coord_map and a != b:
            vor_adj[a].add(b)

    nbr_map: dict[int, list[int]] = {}
    for sid in valid_list:
        raw_nbrs = emp_adj[sid] if emp_adj[sid] else vor_adj[sid]
        la_s, lo_s = topology.coord_map[sid]
        nbr_map[sid] = sorted(
            raw_nbrs,
            key=lambda nb: haversine_scalar(la_s, lo_s, *topology.coord_map[nb]),
        )

    out_schema: dict[str, Any] = {
        "station_id": pl.Int32,
        "hr_bin": pl.Datetime("us"),
        "obs_2h": pl.Int64,
        "lam_2h": pl.Float64,
        "p_poisson": pl.Float64,
        "q_fdr": pl.Float64,
        "neighbor_excess_2h": pl.Float64,
        "neighbor_spillover_z": pl.Float64,
        "has_neighbor_spillover": pl.Boolean,
    }

    hourly_out = hourly_status.filter(pl.col("hr_bin") >= eval_start)

    busy_st_ids = (
        st_slot_stats.filter(pl.col("lam_hr") >= local_min_lam_2h / 3.0)["station_id"]
        .unique()
        .to_list()
    )
    if not busy_st_ids:
        return hourly_out, pl.DataFrame(schema=out_schema)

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

    st_2h_lookup: dict[tuple[int, datetime], tuple[float, float]] = {}
    for sid, hb, o2, l2 in zip(
        st_grid["station_id"].to_list(),
        st_grid["hr_bin"].to_list(),
        st_grid["obs_2h"].to_list(),
        st_grid["lam_2h"].to_list(),
        strict=True,
    ):
        if o2 is not None and l2 is not None:
            st_2h_lookup[(int(sid), hb)] = (float(o2), float(l2))

    # Все M тестируемых гипотез (station_id, hr_bin >= eval_start) БЕЗ предварительной
    # фильтрации по obs_2h — чтобы поправка BH-FDR учитывала полную множественность!
    tested = st_grid.filter(
        (pl.col("hr_bin") >= eval_start)
        & pl.col("station_id").is_in(busy_st_ids)
        & (pl.col("network_regime") == "ordinary")
        & (pl.col("prev_regime") == "ordinary")
        & (pl.col("lam_2h") >= local_min_lam_2h)
    )
    if tested.is_empty():
        return hourly_out, pl.DataFrame(schema=out_schema)

    p_all = poisson.cdf(
        tested["obs_2h"].to_numpy().astype(np.float64),
        tested["lam_2h"].to_numpy().astype(np.float64),
    )
    # Почасовая каузальная поправка Бенджамини–Хохберга по всем M_hr станциям часа
    q_all = np.ones(len(p_all), dtype=np.float64)
    hr_bins_arr = tested["hr_bin"].to_list()
    hr_groups: dict[datetime, list[int]] = defaultdict(list)
    for row_i, hb_v in enumerate(hr_bins_arr):
        hr_groups[hb_v].append(row_i)
    for idxs in hr_groups.values():
        idx_arr = np.array(idxs, dtype=np.int64)
        q_all[idx_arr] = _bh_adjust_pvalues(p_all[idx_arr])

    cands = tested.with_columns(
        pl.Series("p_poisson", p_all, dtype=pl.Float64),
        pl.Series("q_fdr", q_all, dtype=pl.Float64),
    ).filter(
        (pl.col("q_fdr") <= local_fdr_alpha)
        & (pl.col("p_poisson") <= local_poisson_p_max)
        & (pl.col("obs_2h") <= local_max_obs_ratio * pl.col("lam_2h"))
    )
    if cands.is_empty():
        return hourly_out, pl.DataFrame(schema=out_schema)

    # Знаковый чистый переток по всем соседям + пуассоновский z-скор (исключает
    # смещение вверх от суммирования положительных частей шума max(0, delta))
    nbr_excess: list[float] = []
    nbr_z: list[float] = []
    for sid, hb in zip(
        cands["station_id"].to_list(), cands["hr_bin"].to_list(), strict=True
    ):
        nbrs = nbr_map.get(int(sid), [])
        obs_sum = 0.0
        lam_sum = 0.0
        for nb in nbrs:
            pair = st_2h_lookup.get((nb, hb))
            if pair is not None:
                obs_sum += pair[0]
                lam_sum += pair[1]
        net_exc = obs_sum - lam_sum
        nbr_excess.append(net_exc)
        nbr_z.append(net_exc / math.sqrt(max(lam_sum, 1.0)))

    local_outages = (
        cands.with_columns(
            pl.Series("neighbor_excess_2h", nbr_excess, dtype=pl.Float64),
            pl.Series("neighbor_spillover_z", nbr_z, dtype=pl.Float64),
        )
        .with_columns(
            (
                (
                    pl.col("neighbor_excess_2h")
                    >= 0.25 * (pl.col("lam_2h") - pl.col("obs_2h"))
                )
                & (pl.col("neighbor_spillover_z") >= local_spillover_z_min)
            ).alias("has_neighbor_spillover")
        )
        .select(
            "station_id",
            "hr_bin",
            "obs_2h",
            "lam_2h",
            "p_poisson",
            "q_fdr",
            "neighbor_excess_2h",
            "neighbor_spillover_z",
            "has_neighbor_spillover",
        )
    )

    return hourly_out, local_outages


def inject_raw_cell_outage(
    eval_sessions: pl.DataFrame,
    topology: StationTopology,
    emp_nbr_pairs: frozenset[tuple[int, int]],
    target_station: int,
    outage_start: datetime,
    *,
    duration_hours: int = 2,
    drop_fraction: float = 1.0,
    spill_fraction: float = 1.0,
    policy: str = "nearest_neighbor",
    seed: int = 42,
) -> pl.DataFrame:
    """Сквозная инъекция локального отказа БС прямо в сырые сессии.

    Параметры:
    - `drop_fraction`: доля стартов на `target_station`, потерянных во время сбоя
      (`1.0` — полный отказ, `< 1.0` — частичная деградация).
    - `spill_fraction`: доля среди потерянных стартов, которые перетекли на
      целевые станции выбранной политики (остаток `1 - spill_fraction` исчезает,
      не оставаясь на отказавшей БС!).
    - `policy`: строго одна из `{"nearest_neighbor", "disappear", "distant_overshoot"}`.
    """
    valid_policies = {"nearest_neighbor", "disappear", "distant_overshoot"}
    if policy not in valid_policies:
        allowed = sorted(valid_policies)
        raise ValueError(f"Unknown outage policy {policy!r}; expected one of {allowed}")
    if not (0.0 <= drop_fraction <= 1.0):
        raise ValueError(f"drop_fraction must be in [0, 1], got {drop_fraction}")
    if not (0.0 <= spill_fraction <= 1.0):
        raise ValueError(f"spill_fraction must be in [0, 1], got {spill_fraction}")
    if target_station not in topology.coord_map:
        raise ValueError(f"target_station {target_station} is not in valid topology")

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
    drop_mask = rng.random(n_aff) < drop_fraction
    surviving = affected.filter(pl.Series(~drop_mask))
    dropped = affected.filter(pl.Series(drop_mask))

    if policy == "disappear" or dropped.is_empty() or spill_fraction == 0.0:
        return pl.concat([untouched, surviving], how="vertical")

    t_lat, t_lon = topology.coord_map[target_station]
    d_all = haversine_array(
        np.full(len(topology.valid_st_ids), t_lat),
        np.full(len(topology.valid_st_ids), t_lon),
        topology.valid_lats,
        topology.valid_lons,
    )
    if policy == "nearest_neighbor":
        emp_cands = [
            b
            for a, b in emp_nbr_pairs
            if a == target_station and b in topology.idx_map and b != target_station
        ]
        if emp_cands:
            emp_cands.sort(key=lambda b: float(d_all[topology.idx_map[b]]))
            targets = emp_cands[:3]
        else:
            order = np.argsort(d_all)
            targets = [
                int(topology.valid_st_ids[idx])
                for idx in order
                if int(topology.valid_st_ids[idx]) != target_station
            ][:3]
        if not targets:
            raise ValueError(
                f"No valid neighbor targets found for target_station={target_station}"
            )
    else:
        # policy == "distant_overshoot"
        far_idx = np.flatnonzero((d_all >= 12.0) & (d_all <= 22.0))
        if len(far_idx) == 0:
            raise ValueError(
                f"No distant_overshoot targets (12–22 km) for station {target_station}"
            )
        far_sorted = far_idx[np.argsort(d_all[far_idx])]
        targets = [int(topology.valid_st_ids[int(far_sorted[0])])]

    n_drop = len(dropped)
    spill_mask = rng.random(n_drop) < spill_fraction
    spilled = dropped.filter(pl.Series(spill_mask))
    if spilled.is_empty():
        return pl.concat([untouched, surviving], how="vertical")

    picks = [
        int(targets[int(rng.integers(0, len(targets)))]) for _ in range(len(spilled))
    ]
    new_lats = [topology.coord_map[p][0] for p in picks]
    new_lons = [topology.coord_map[p][1] for p in picks]
    reassigned = spilled.with_columns(
        pl.Series("station_id", picks, dtype=pl.Int32),
        pl.Series("latitude", new_lats, dtype=pl.Float64),
        pl.Series("longitude", new_lons, dtype=pl.Float64),
    )
    return pl.concat([untouched, surviving, reassigned], how="vertical")


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    f = float(value)
    return default if math.isnan(f) else f


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    return int(value)


def _format_incident_explanation(
    channel: str,
    row: dict[str, Any],
    score: float,
    threshold: float,
) -> tuple[str, str, str, str]:
    """Формирует фактический сигнал и конкурирующие гипотезы на русском языке."""
    prev_st = _safe_int(row.get("prev_st"), -1)
    cur_st = _safe_int(row.get("station_id"), -1)
    ov_src = _safe_int(row.get("overlap_source_st"), -1)
    hist_status = str(row.get("history_status") or "abstain")
    is_rollover = _safe_int(row.get("is_rollover_window"), 0) == 1
    pair_cls = str(row.get("station_pair_class") or "normal")
    event_kind = str(row.get("event_kind") or "transition")

    abstain_note = (
        " Личная история недостаточна (abstain); физический канал оценён без"
        " личной базы."
        if hist_status == "abstain" and channel in PHYSICAL_CHANNELS
        else ""
    )
    rollover_note = (
        " Попадает в окно границы биллинга 07:00/23:00." if is_rollover else ""
    )

    if channel == "kinematic":
        mode = "online_event_replay"
        dist_km = _safe_float(row.get("dist_km"))
        adj_dist = _safe_float(row.get("adj_dist_km"))
        dt_s = _safe_int(row.get("dt_start_sec"))
        corridor_note = (
            " Пара относится к коридорному/дальнему профилю станций."
            if pair_cls == "corridor_or_overshoot"
            else ""
        )
        observed = (
            f"Переход БС {prev_st} -> {cur_st}: расстояние {dist_km:.1f} км "
            f"(после поправки на покрытие {adj_dist:.1f} км) за {dt_s} с, "
            f"скорректированная скорость {score:.1f} км/ч (порог {threshold:.1f})."
            f"{rollover_note}{corridor_note}{abstain_note}"
        )
        hypotheses = (
            "Нельзя подтвердить по одному журналу; конкурирующие гипотезы: "
            "артефакт буферизации или сдвига отметок времени биллинга; "
            "дальний радиоприём (overshoot) или неточность координат БС; "
            "скоростной транспорт; параллельная активность устройств под одним ID."
        )
    elif channel == "overlap":
        mode = "online_event_replay"
        src_st = ov_src if ov_src >= 0 else prev_st
        active_km = _safe_float(row.get("active_diff_km"))
        is_sim = _safe_int(row.get("is_sim_multi_bs"), 0) == 1
        if is_sim or event_kind == "simultaneous_multi_bs":
            observed = (
                f"Одновременный старт сессий на БС {src_st} и БС {cur_st}: "
                f"расстояние {active_km:.1f} км, превышение зоны покрытия "
                f"{score:.2f} км (порог {threshold:.2f})."
                f"{rollover_note}{abstain_note}"
            )
        else:
            observed = (
                f"Активное перекрытие: при открытой сессии на БС {src_st} начата "
                f"сессия на БС {cur_st} (расстояние {active_km:.1f} км, "
                f"превышение покрытия {score:.2f} км, порог {threshold:.2f})."
                f"{rollover_note}{abstain_note}"
            )
        hypotheses = (
            "Нельзя подтвердить по одному журналу; конкурирующие гипотезы: "
            "задержка закрытия предыдущей сессии при хэндовере; перекрытие "
            "секторов или дальний приём на границе сот; рассинхронизация часов "
            "в биллинге; параллельная активность устройств под одним ID."
        )
    elif channel == "oscillation":
        n_sw = _safe_int(row.get("n_switches_1h"))
        n_rev = _safe_int(row.get("n_reversals_1h"))
        n_uniq = _safe_int(row.get("n_uniq_st_1h"))
        is_aba = _safe_int(row.get("is_aba_return"), 0) == 1
        aba_km = _safe_float(row.get("aba_dist_km"))
        mode = "online_1h_window_with_aba_return" if is_aba else "online_1h_window"
        aba_note = (
            f" Зафиксирован возврат A->B+->A на дистанции {aba_km:.1f} км "
            "(отмечен в момент возврата на A)."
            if is_aba
            else ""
        )
        observed = (
            f"Серия переключений за 1 ч: {n_sw} смен БС, {n_rev} возвратов A<->B, "
            f"{n_uniq} уник. БС (скор {score:.1f}, порог {threshold:.1f}; "
            f"текущий переход БС {prev_st} -> {cur_st})."
            f"{aba_note}{rollover_note}{abstain_note}"
        )
        hypotheses = (
            "Нельзя подтвердить по одному журналу; конкурирующие гипотезы: "
            "пинг-понг хэндовер на границе покрытия сот или внутри здания; "
            "локальная нестабильность или перегрузка радиоканала; движение "
            "вдоль границы плотных микросот."
        )
    elif channel == "spatial_route":
        mode = "online_2h_window"
        d_near = _safe_float(row.get("d_nearest_known_km"))
        cw_nll = _safe_float(row.get("cw_markov_nll"))
        u_ref_n = _safe_int(row.get("u_ref_n"))
        emp_note = (
            " Последний шаг совпадает с эмпирической парой соседей."
            if _safe_int(row.get("is_emp_nbr"), 0) == 1
            else ""
        )
        observed = (
            f"Накопленная новизна маршрута за 2 ч {score:.2f} (порог {threshold:.2f}): "
            f"переход БС {prev_st} -> {cur_st}, дистанция до ближайшей знакомой "
            f"БС {d_near:.1f} км, CW-Markov NLL {cw_nll:.2f} "
            f"(история абонента: {u_ref_n} сессий).{emp_note}"
        )
        hypotheses = (
            "Нельзя подтвердить по одному журналу; конкурирующие гипотезы: "
            "редкая или сезонно-праздничная поездка; смена регулярного маршрута "
            "(дом/работа); переток трафика при изменении локального покрытия; "
            "нетипичное перемещение устройства."
        )
    else:
        mode = "online_event_replay"
        hour = _safe_int(row.get("hour"))
        is_wknd = _safe_int(row.get("is_wknd")) == 1
        p_h4_st = _safe_float(row.get("p_h4_st"), 1.0 / 6.0)
        u_ref_n = _safe_int(row.get("u_ref_n"))
        day_kind = "выходной" if is_wknd else "будни"
        obs_note = (
            " Зафиксировано как наблюдение без смены БС."
            if event_kind == "observation"
            else ""
        )
        observed = (
            f"Нетипичное время суток ({hour:02d}:00, {day_kind}) на БС {cur_st}: "
            f"скор {score:.2f} (порог {threshold:.2f}) с поправкой на суточный "
            f"профиль БС (P(слот|БС)={p_h4_st:.2f}, история: {u_ref_n} сессий)."
            f"{obs_note}"
        )
        hypotheses = (
            "Нельзя подтвердить по одному журналу; конкурирующие гипотезы: "
            "разовое изменение расписания (ночная поездка, работа в смену, "
            "бессонница); фоновая синхронизация приложений; праздничный или "
            "выходной сдвиг активности."
        )

    explanation = f"Наблюдаемый сигнал: {observed} Конкурирующие гипотезы: {hypotheses}"
    return mode, observed, hypotheses, explanation


def build_incident_explanations(
    scored: pl.DataFrame,
    thresholds: Mapping[str, float],
    *,
    dedup_unit: str = "day",
    split_name: str = "unspecified",
    user_clusters: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Строит витринную таблицу инцидентов с фактическими русскими объяснениями.

    Гарантии:
    - Физические каналы (`kinematic`, `overlap`, `oscillation`) НЕ подавляются
      при `history_status == "abstain"`.
    - Личные каналы (`spatial_route`, `temporal_context`) срабатывают строго при
      `history_status == "scored"`.
    - Ретроспективный флаг ETL `is_simultaneous_start` никогда не читается.
    - Формулировки содержат строго наблюдаемые сигналы и конкурирующие гипотезы
      без неподтверждённых утверждений о клонировании SIM или поломке железа.
    """
    unknown = set(thresholds) - set(CHANNEL_SCORE_COLUMNS)
    if unknown:
        raise ValueError(
            f"Unknown anomaly channels in thresholds: {sorted(unknown)}; "
            f"expected subset of {sorted(CHANNEL_SCORE_COLUMNS)}"
        )
    for ch_name, thr_val in thresholds.items():
        if math.isnan(float(thr_val)):
            raise ValueError(f"Threshold for channel {ch_name!r} must not be NaN")

    # Игнорируем ретроспективный столбец ETL `is_simultaneous_start`, даже если он
    # присутствовал на входе, гарантируя отсутствие утечки.
    work = (
        scored.drop("is_simultaneous_start")
        if "is_simultaneous_start" in scored.columns
        else scored
    )
    work, unit_col = _resolve_dedup_unit(work, dedup_unit)

    out_schema: dict[str, Any] = {
        "split": pl.String,
        "user_id": pl.String,
        "channel": pl.String,
        "incident_bin": pl.String,
        "prev_start_time": pl.Datetime("us"),
        "start_time": pl.Datetime("us"),
        "end_time": pl.Datetime("us"),
        "prev_st": pl.Int32,
        "station_id": pl.Int32,
        "overlap_source_st": pl.Int32,
        "event_kind": pl.String,
        "score": pl.Float64,
        "threshold": pl.Float64,
        "events_in_incident": pl.UInt32,
        "history_status": pl.String,
        "signal_availability_mode": pl.String,
        "station_pair_class": pl.String,
        "is_rollover_window": pl.Int8,
        "observed_signals": pl.String,
        "competing_hypotheses": pl.String,
        "explanation": pl.String,
    }

    rows_out: list[tuple[Any, ...]] = []
    for ch, score_col in CHANNEL_SCORE_COLUMNS.items():
        if ch not in thresholds:
            continue
        thr = float(thresholds[ch])
        if ch in PERSONAL_CHANNELS:
            ch_frame = work.filter(pl.col("history_status") == "scored")
        else:
            # Физические каналы оцениваются для всех абонентов, включая `abstain`.
            ch_frame = work

        incs = deduplicate_user_incidents(
            ch_frame, score_col, thr, channel_name=ch, dedup_unit=dedup_unit
        )
        if incs.is_empty():
            continue

        for row in incs.to_dicts():
            score_val = float(row[score_col])
            mode, observed, hypotheses, explanation = _format_incident_explanation(
                ch, row, score_val, thr
            )
            start_dt: datetime = row["start_time"]
            prev_dt: datetime = row.get("prev_start_time") or start_dt
            t_e_val = row.get("t_e")
            end_dt = (
                TIME_ORIGIN + timedelta(seconds=int(t_e_val))
                if t_e_val is not None
                else start_dt
            )
            inc_bin_raw = row[unit_col]
            inc_bin_str = (
                inc_bin_raw.isoformat()
                if hasattr(inc_bin_raw, "isoformat")
                else str(inc_bin_raw)
            )
            rows_out.append(
                (
                    split_name,
                    str(row["user_id"]),
                    ch,
                    inc_bin_str,
                    prev_dt,
                    start_dt,
                    end_dt,
                    _safe_int(row.get("prev_st"), -1),
                    _safe_int(row.get("station_id"), -1),
                    _safe_int(row.get("overlap_source_st"), -1),
                    str(row.get("event_kind") or "transition"),
                    score_val,
                    thr,
                    _safe_int(row.get("events_in_incident"), 1),
                    str(row.get("history_status") or "abstain"),
                    mode,
                    str(row.get("station_pair_class") or "normal"),
                    _safe_int(row.get("is_rollover_window"), 0),
                    observed,
                    hypotheses,
                    explanation,
                )
            )

    result = (
        pl.DataFrame(rows_out, schema=out_schema, orient="row")
        if rows_out
        else pl.DataFrame(schema=out_schema)
    )

    if user_clusters is not None:
        ctx_cols = [
            c
            for c in ("cluster_id", "segment_name", "confidence_tier")
            if c in user_clusters.columns
        ]
        if ctx_cols and "user_id" in user_clusters.columns:
            ctx = user_clusters.select("user_id", *ctx_cols).unique(
                subset=["user_id"], keep="first"
            )
            result = result.join(ctx, on="user_id", how="left", maintain_order="left")

    if not result.is_empty():
        result = result.sort(
            ["channel", "score", "start_time", "user_id"],
            descending=[False, True, False, False],
        )
    return result


def build_station_audit_table(
    stations: pl.DataFrame,
    topology: StationTopology,
    ref: AnomalyReference,
) -> pl.DataFrame:
    """Формирует сводную таблицу аудита базовых станций для витрины артефактов."""
    emp_deg: dict[int, int] = defaultdict(int)
    for a, b in ref.emp_nbr_pairs:
        if a != b:
            emp_deg[int(a)] += 1
    fast_deg: dict[int, int] = defaultdict(int)
    for a, b in ref.recurring_fast_pairs:
        if a != b:
            fast_deg[int(a)] += 1

    rows: list[tuple[Any, ...]] = []
    for r in stations.sort("station_id").to_dicts():
        sid = int(r["station_id"])
        is_valid = bool(r["is_valid_shanghai_coord"])
        r_loc = topology.r_local_map.get(sid) if is_valid else None
        audit_cls = (
            ref.station_classes.get(sid, "normal")
            if is_valid
            else "invalid_coord_outside_shanghai"
        )
        rows.append(
            (
                sid,
                float(r["latitude"]) if r["latitude"] is not None else None,
                float(r["longitude"]) if r["longitude"] is not None else None,
                is_valid,
                r_loc,
                audit_cls,
                emp_deg.get(sid, 0),
                fast_deg.get(sid, 0),
                ref.ref_start,
                ref.ref_end,
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "station_id": pl.Int32,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "is_valid_shanghai_coord": pl.Boolean,
            "r_local_km": pl.Float64,
            "audit_class": pl.String,
            "n_emp_neighbors": pl.UInt32,
            "n_recurring_fast_partners": pl.UInt32,
            "ref_start": pl.Datetime("us"),
            "ref_end": pl.Datetime("us"),
        },
        orient="row",
    )
