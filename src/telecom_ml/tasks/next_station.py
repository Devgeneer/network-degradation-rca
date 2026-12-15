"""Каузальный прогноз следующей базовой станции абонента (Issue #6).

В момент старта текущей сессии `(user_id, start_time, current_station_id)`
предсказывается ранжированный список Top-K следующих наблюдаемых базовых
станций абонента. Все признаки строго доступны к `start_time`:
- одновременные старты в одну секунду сворачиваются в неупорядоченный батч
  без сортировки по будущему `end_time`;
- `station_id == -1`, неоднозначный одновременный старт на 2+ разных БС и окно
  сбоя сбора `blackout` (включая отсутствие записей внутри сбоя) разрывают цепочку;
- обучающие пары допустимы только при `next_start_time < max_next_time`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from catboost import CatBoostClassifier

EARTH_RADIUS_KM = 6371.0

RERANKER_FEATURES: tuple[str, ...] = (
    "is_same_station",
    "is_return_to_prev",
    "p_global_cur",
    "p_global_cur_h4",
    "p_user_top",
    "p_user_cur",
    "p_user_cur_h4",
    "p_user_prev_cur",
    "p_eb_hier",
    "dist_km",
    "log_dt_prev_sec",
    "log_same_st_run_len",
    "log_user_cur_n",
    "log_user_tot_n",
    "hour_wknd_slot",
)


def load_next_station_config(
    config_path: Path = Path("configs/params.yaml"),
) -> dict[str, Any]:
    """Загружает секцию `next_station` из `configs/params.yaml`."""
    with config_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict) or not isinstance(data.get("next_station"), dict):
        raise ValueError(
            f"В {config_path} отсутствует или повреждена секция next_station"
        )
    return dict(data["next_station"])


def build_valid_coord_map(stations: pl.DataFrame) -> dict[int, tuple[float, float]]:
    """Карта валидных координат Шанхая (без `-1` и без 33 БС с невалидными коорд.)."""
    valid = stations.filter(
        (pl.col("station_id") >= 0) & pl.col("is_valid_shanghai_coord")
    )
    return {
        int(sid): (float(la), float(lo))
        for sid, la, lo in zip(
            valid["station_id"].to_list(),
            valid["latitude"].to_list(),
            valid["longitude"].to_list(),
            strict=True,
        )
    }


def _haversine_km(coord_map: dict[int, tuple[float, float]], s1: int, s2: int) -> float:
    if s1 == s2:
        return 0.0
    c1 = coord_map.get(s1)
    c2 = coord_map.get(s2)
    if c1 is None or c2 is None:
        return float("nan")
    r1, o1 = np.radians(c1[0]), np.radians(c1[1])
    r2, o2 = np.radians(c2[0]), np.radians(c2[1])
    h = (
        np.sin((r2 - r1) * 0.5) ** 2
        + np.cos(r1) * np.cos(r2) * np.sin((o2 - o1) * 0.5) ** 2
    )
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(min(max(h, 0.0), 1.0))))


def make_pairs(
    df: pl.DataFrame,
    *,
    min_start_time: datetime | None = None,
    max_next_time: datetime | None = None,
    blackout_start: datetime | None = None,
    blackout_end: datetime | None = None,
) -> tuple[pl.DataFrame, dict[str, int | float]]:
    """Формирует строго каузальные пары `(current_station_id -> next_station_id)`.

    Правила:
    - Равные `(user_id, start_time)` объединяются в неупорядоченный батч (без
      сортировки по будущему `end_time`). Повторы одной и той же БС в одну
      секунду схлопываются в 1 валидную точку; батч с 2+ разными БС (`ambiguous_sim`),
      с `-1` (`unknown`) или внутри окна blackout разрывает цепочку.
    - Переход, отрезок которого пересекает `[blackout_start, blackout_end)`,
      разрывается даже при отсутствии записей пользователя внутри самого сбоя.
    - В выход попадают пары с `start_time >= min_start_time` (если задано) и
      `next_start_time < max_next_time` (если задано).
    - Дополнительно считаются строго прошлые признаки (`prev_station_id`,
      `dt_prev_sec`, `same_st_run_len`, `hour`, `h4`, `is_wknd`).
    """
    empty_schema: dict[str, Any] = {
        "user_id": df.schema.get("user_id", pl.String),
        "start_time": df.schema.get("start_time", pl.Datetime("us")),
        "next_start_time": df.schema.get("start_time", pl.Datetime("us")),
        "current_station_id": pl.Int32,
        "next_station_id": pl.Int32,
        "prev_station_id": pl.Int32,
        "dt_prev_sec": pl.Float64,
        "same_st_run_len": pl.Int32,
        "hour": pl.Int8,
        "h4": pl.Int8,
        "is_wknd": pl.Int8,
    }
    if df.is_empty():
        return pl.DataFrame(schema=empty_schema), {
            "input_rows": 0,
            "input_batches": 0,
            "in_window_batches": 0,
            "unknown_station_batches": 0,
            "blackout_batches": 0,
            "ambiguous_sim_batches": 0,
            "no_next_session": 0,
            "broken_by_unknown": 0,
            "broken_by_ambiguous_sim": 0,
            "broken_by_blackout": 0,
            "exceeds_max_time": 0,
            "valid_pairs": 0,
            "excluded_batch_share": 0.0,
        }

    has_blk = blackout_start is not None and blackout_end is not None
    blk_expr = (
        (pl.col("start_time") >= blackout_start) & (pl.col("start_time") < blackout_end)
        if has_blk
        else pl.lit(False)
    )

    batches = (
        df.select("user_id", "start_time", pl.col("station_id").cast(pl.Int32))
        .with_columns(blk_expr.alias("_blk"))
        .group_by("user_id", "start_time")
        .agg(
            pl.col("_blk").any().alias("_blk"),
            (pl.col("station_id").is_null() | (pl.col("station_id") < 0))
            .any()
            .alias("_has_unk"),
            pl.col("station_id")
            .filter(pl.col("station_id") >= 0)
            .n_unique()
            .alias("_n_uniq_valid"),
            pl.col("station_id")
            .filter(pl.col("station_id") >= 0)
            .min()
            .alias("_min_valid_st"),
        )
        .with_columns(
            pl.when(pl.col("_blk"))
            .then(pl.lit("blackout"))
            .when(pl.col("_has_unk") | (pl.col("_n_uniq_valid") == 0))
            .then(pl.lit("unknown"))
            .when(pl.col("_n_uniq_valid") > 1)
            .then(pl.lit("ambiguous_sim"))
            .otherwise(pl.lit("valid"))
            .alias("_kind"),
            pl.when(
                (~pl.col("_blk"))
                & (~pl.col("_has_unk"))
                & (pl.col("_n_uniq_valid") == 1)
            )
            .then(pl.col("_min_valid_st"))
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("st"),
        )
        .sort(["user_id", "start_time"])
    )

    batches = batches.with_columns(
        pl.col("start_time").shift(-1).over("user_id").alias("next_start_time"),
        pl.col("st").shift(-1).over("user_id").alias("next_station_id"),
        pl.col("_kind").shift(-1).over("user_id").alias("_next_kind"),
        pl.col("st").shift(1).over("user_id").alias("prev_station_id"),
        pl.col("start_time").shift(1).over("user_id").alias("prev_start_time"),
        pl.col("_kind").shift(1).over("user_id").alias("_prev_kind"),
    )

    cross_blk_next = (
        (pl.col("start_time") < blackout_end)
        & (pl.col("next_start_time") >= blackout_start)
        if has_blk
        else pl.lit(False)
    )
    cross_blk_prev = (
        (pl.col("prev_start_time") < blackout_end)
        & (pl.col("start_time") >= blackout_start)
        if has_blk
        else pl.lit(False)
    )

    batches = batches.with_columns(
        cross_blk_next.fill_null(False).alias("_cross_blk"),
        cross_blk_prev.fill_null(False).alias("_prev_cross_blk"),
    )

    # Каузальная длина серии повторов на одной БС (сбрасывается при разрыве)
    batches = batches.with_columns(
        (
            (pl.col("_kind") != "valid")
            | (pl.col("st") != pl.col("prev_station_id")).fill_null(True)
            | pl.col("_prev_cross_blk")
        )
        .cum_sum()
        .over("user_id")
        .alias("_run_id")
    ).with_columns(
        pl.cum_count("st")
        .over(["user_id", "_run_id"])
        .cast(pl.Int32)
        .alias("same_st_run_len")
    )

    in_win_mask = pl.lit(True)
    if min_start_time is not None:
        in_win_mask = in_win_mask & (pl.col("start_time") >= min_start_time)
    if max_next_time is not None:
        in_win_mask = in_win_mask & (pl.col("start_time") < max_next_time)
    in_win = batches.filter(in_win_mask)

    valid_cur = in_win.filter(pl.col("_kind") == "valid")
    no_next = int(valid_cur.filter(pl.col("_next_kind").is_null()).height)
    has_next = valid_cur.filter(pl.col("_next_kind").is_not_null())

    # Сначала отсекаем переходы за правую границу сплита, чтобы события
    # после max_next_time не протекали в счётчики broken_by_* текущего сплита
    if max_next_time is not None:
        exceeds_max = int(
            has_next.filter(pl.col("next_start_time") >= max_next_time).height
        )
        within_max = has_next.filter(pl.col("next_start_time") < max_next_time)
    else:
        exceeds_max = 0
        within_max = has_next

    broken_blk = int(
        within_max.filter(
            (pl.col("_next_kind") == "blackout") | pl.col("_cross_blk")
        ).height
    )
    non_blk_next = within_max.filter(
        (pl.col("_next_kind") != "blackout") & (~pl.col("_cross_blk"))
    )
    broken_unk = int(non_blk_next.filter(pl.col("_next_kind") == "unknown").height)
    broken_sim = int(
        non_blk_next.filter(pl.col("_next_kind") == "ambiguous_sim").height
    )
    good = non_blk_next.filter(pl.col("_next_kind") == "valid")

    valid_prev = (pl.col("_prev_kind") == "valid") & (~pl.col("_prev_cross_blk"))
    pairs = good.with_columns(
        pl.when(valid_prev)
        .then(pl.col("prev_station_id"))
        .otherwise(pl.lit(-1, dtype=pl.Int32))
        .alias("prev_station_id"),
        pl.when(valid_prev)
        .then(
            (pl.col("start_time") - pl.col("prev_start_time"))
            .dt.total_seconds()
            .cast(pl.Float64)
        )
        .otherwise(pl.lit(-1.0))
        .alias("dt_prev_sec"),
        pl.col("start_time").dt.hour().cast(pl.Int8).alias("hour"),
        (pl.col("start_time").dt.hour() // 4).cast(pl.Int8).alias("h4"),
        (pl.col("start_time").dt.weekday() >= 6).cast(pl.Int8).alias("is_wknd"),
    ).select(
        "user_id",
        "start_time",
        "next_start_time",
        pl.col("st").alias("current_station_id"),
        "next_station_id",
        "prev_station_id",
        "dt_prev_sec",
        "same_st_run_len",
        "hour",
        "h4",
        "is_wknd",
    )

    n_in_win = in_win.height
    stats: dict[str, int | float] = {
        "input_rows": df.height,
        "input_batches": batches.height,
        "in_window_batches": n_in_win,
        "unknown_station_batches": int(
            in_win.filter(pl.col("_kind") == "unknown").height
        ),
        "blackout_batches": int(in_win.filter(pl.col("_kind") == "blackout").height),
        "ambiguous_sim_batches": int(
            in_win.filter(pl.col("_kind") == "ambiguous_sim").height
        ),
        "no_next_session": no_next,
        "broken_by_unknown": broken_unk,
        "broken_by_ambiguous_sim": broken_sim,
        "broken_by_blackout": broken_blk,
        "exceeds_max_time": exceeds_max,
        "valid_pairs": pairs.height,
        "excluded_batch_share": float(1.0 - pairs.height / n_in_win)
        if n_in_win > 0
        else 0.0,
    }
    return pairs, stats


@dataclass(frozen=True)
class TransitionTables:
    """Обученные строго на Train таблицы переходов и точные знаменатели."""

    max_candidates: int
    global_top: list[int]
    g_cur: dict[int, list[tuple[int, int]]]
    g_cur_tot: dict[int, int]
    g_cur_h4: dict[tuple[int, int], list[tuple[int, int]]]
    g_cur_h4_tot: dict[tuple[int, int], int]
    u_cur: dict[tuple[Any, int], list[tuple[int, int]]]
    u_cur_tot: dict[tuple[Any, int], int]
    u_cur_h4: dict[tuple[Any, int, int], list[tuple[int, int]]]
    u_cur_h4_tot: dict[tuple[Any, int, int], int]
    u_prev_cur: dict[tuple[Any, int, int], list[tuple[int, int]]]
    u_prev_cur_tot: dict[tuple[Any, int, int], int]
    u_top: dict[Any, list[tuple[int, int]]]
    u_top_tot: dict[Any, int]
    train_users: frozenset[Any]
    train_stations: frozenset[int]
    train_edges: frozenset[tuple[int, int]]


def _build_top_with_totals(
    df: pl.DataFrame, key_cols: list[str], max_cands: int
) -> tuple[dict[Any, list[tuple[int, int]]], dict[Any, int]]:
    if df.is_empty():
        return {}, {}
    tot_df = df.group_by(*key_cols).len()
    tots: dict[Any, int] = {
        (r[0] if len(key_cols) == 1 else r[:-1]): int(r[-1]) for r in tot_df.iter_rows()
    }
    top_df = (
        df.group_by(*key_cols, "next_station_id")
        .len()
        .sort(
            [*key_cols, "len", "next_station_id"],
            descending=[*([False] * len(key_cols)), True, False],
        )
    )
    lists: dict[Any, list[tuple[int, int]]] = defaultdict(list)
    for r in top_df.iter_rows():
        key = r[0] if len(key_cols) == 1 else r[:-2]
        if len(lists[key]) < max_cands:
            lists[key].append((int(r[-2]), int(r[-1])))
    return dict(lists), tots


def fit_transition_tables(
    train_pairs: pl.DataFrame, *, max_candidates: int = 10
) -> TransitionTables:
    """Строит таблицы переходов (глобальные + персональные) строго на `Train`."""
    if train_pairs.is_empty():
        return TransitionTables(
            max_candidates=max_candidates,
            global_top=[],
            g_cur={},
            g_cur_tot={},
            g_cur_h4={},
            g_cur_h4_tot={},
            u_cur={},
            u_cur_tot={},
            u_cur_h4={},
            u_cur_h4_tot={},
            u_prev_cur={},
            u_prev_cur_tot={},
            u_top={},
            u_top_tot={},
            train_users=frozenset(),
            train_stations=frozenset(),
            train_edges=frozenset(),
        )

    global_top = [
        int(x)
        for x in train_pairs.group_by("next_station_id")
        .len()
        .sort(["len", "next_station_id"], descending=[True, False])["next_station_id"]
        .to_list()[:max_candidates]
    ]
    g_cur, g_cur_tot = _build_top_with_totals(
        train_pairs, ["current_station_id"], max_candidates
    )
    g_cur_h4, g_cur_h4_tot = _build_top_with_totals(
        train_pairs, ["current_station_id", "h4"], max_candidates
    )
    u_cur, u_cur_tot = _build_top_with_totals(
        train_pairs, ["user_id", "current_station_id"], max_candidates
    )
    u_cur_h4, u_cur_h4_tot = _build_top_with_totals(
        train_pairs, ["user_id", "current_station_id", "h4"], max_candidates
    )
    u_pc, u_pc_tot = _build_top_with_totals(
        train_pairs.filter(pl.col("prev_station_id") >= 0),
        ["user_id", "prev_station_id", "current_station_id"],
        max_candidates,
    )
    u_top, u_top_tot = _build_top_with_totals(train_pairs, ["user_id"], max_candidates)
    edges = {
        (int(a), int(b))
        for a, b in train_pairs.select("current_station_id", "next_station_id")
        .unique()
        .iter_rows()
    }
    return TransitionTables(
        max_candidates=max_candidates,
        global_top=global_top,
        g_cur=g_cur,
        g_cur_tot=g_cur_tot,
        g_cur_h4=g_cur_h4,
        g_cur_h4_tot=g_cur_h4_tot,
        u_cur=u_cur,
        u_cur_tot=u_cur_tot,
        u_cur_h4=u_cur_h4,
        u_cur_h4_tot=u_cur_h4_tot,
        u_prev_cur=u_pc,
        u_prev_cur_tot=u_pc_tot,
        u_top=u_top,
        u_top_tot=u_top_tot,
        train_users=frozenset(train_pairs["user_id"].unique().to_list()),
        train_stations=frozenset(
            int(x) for x in train_pairs["current_station_id"].unique().to_list()
        ),
        train_edges=frozenset(edges),
    )


def extract_candidate_features(
    pairs_df: pl.DataFrame,
    tables: TransitionTables,
    coord_map: dict[int, tuple[float, float]],
    *,
    max_candidates: int | None = None,
) -> tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    """Генерирует top-K кандидатов и 15 строго каузальных признаков на пару."""
    m = max_candidates if max_candidates is not None else tables.max_candidates
    n = pairs_df.height
    n_f = len(RERANKER_FEATURES)
    cand_ids = np.full((n, m), -1, dtype=np.int32)
    feats = np.zeros((n, m, n_f), dtype=np.float32)
    labels = np.zeros((n, m), dtype=np.int8)
    eb_scores = np.full((n, m), -1.0, dtype=np.float32)
    if n == 0:
        return cand_ids, feats, labels, eb_scores

    g_top = tables.global_top
    g_cur, g_cur_t = tables.g_cur, tables.g_cur_tot
    g_ch, g_ch_t = tables.g_cur_h4, tables.g_cur_h4_tot
    u_cur, u_cur_t = tables.u_cur, tables.u_cur_tot
    u_ch, u_ch_t = tables.u_cur_h4, tables.u_cur_h4_tot
    u_pc, u_pc_t = tables.u_prev_cur, tables.u_prev_cur_tot
    u_top, u_top_t = tables.u_top, tables.u_top_tot

    uids = pairs_df["user_id"].to_list()
    curs = pairs_df["current_station_id"].to_numpy()
    prevs = pairs_df["prev_station_id"].to_numpy()
    h4s = pairs_df["h4"].to_numpy()
    hours = pairs_df["hour"].to_numpy()
    wknds = pairs_df["is_wknd"].to_numpy()
    dts = pairs_df["dt_prev_sec"].to_numpy()
    runs = pairs_df["same_st_run_len"].to_numpy()
    nxts = pairs_df["next_station_id"].to_numpy()

    for i in range(n):
        u = uids[i]
        ci, pi, h4i, yi = int(curs[i]), int(prevs[i]), int(h4s[i]), int(nxts[i])

        d_uc = dict(u_cur.get((u, ci), ()))
        t_uc = u_cur_t.get((u, ci), 0)
        d_uch = dict(u_ch.get((u, ci, h4i), ()))
        t_uch = u_ch_t.get((u, ci, h4i), 0)
        d_upc = dict(u_pc.get((u, pi, ci), ())) if pi >= 0 else {}
        t_upc = u_pc_t.get((u, pi, ci), 0) if pi >= 0 else 0
        d_ut = dict(u_top.get(u, ()))
        t_ut = u_top_t.get(u, 0)
        d_gc = dict(g_cur.get(ci, ()))
        t_gc = g_cur_t.get(ci, 0)
        d_gch = dict(g_ch.get((ci, h4i), ()))
        t_gch = g_ch_t.get((ci, h4i), 0)

        c_list: list[int] = [ci]
        seen: set[int] = {ci}
        if pi >= 0 and pi not in seen and len(c_list) < m:
            c_list.append(pi)
            seen.add(pi)
        sources = (
            u_pc.get((u, pi, ci), ()) if pi >= 0 else (),
            u_ch.get((u, ci, h4i), ()),
            u_cur.get((u, ci), ()),
            u_top.get(u, ()),
            g_cur.get(ci, ()),
        )
        for src in sources:
            if len(c_list) >= m:
                break
            for s, _ in src:
                if s not in seen:
                    c_list.append(s)
                    seen.add(s)
                    if len(c_list) >= m:
                        break
        if len(c_list) < m:
            for s in g_top:
                if s not in seen:
                    c_list.append(s)
                    seen.add(s)
                    if len(c_list) >= m:
                        break

        log_dt = float(np.log1p(max(float(dts[i]), 0.0))) if dts[i] >= 0 else -1.0
        log_run = float(np.log1p(int(runs[i])))
        log_tuc = float(np.log1p(t_uc))
        log_tut = float(np.log1p(t_ut))
        slot = float(int(hours[i]) + 24 * int(wknds[i]))

        for j, s in enumerate(c_list):
            cand_ids[i, j] = s
            if s == yi:
                labels[i, j] = 1
            p_gc = d_gc.get(s, 0) / (t_gc + 5.0)
            p_gch = (d_gch.get(s, 0) + 3.0 * p_gc) / (t_gch + 3.0)
            p_ut = d_ut.get(s, 0) / (t_ut + 3.0)
            p_prior = 0.55 * p_gch + 0.45 * p_ut
            p_uc = (d_uc.get(s, 0) + 4.0 * p_prior) / (t_uc + 4.0)
            p_uch = (d_uch.get(s, 0) + 3.0 * p_uc) / (t_uch + 3.0)
            p_upc = (d_upc.get(s, 0) + 3.0 * p_uc) / (t_upc + 3.0)
            eb = 0.50 * p_uch + 0.50 * p_upc
            eb_scores[i, j] = eb
            feats[i, j] = (
                1.0 if s == ci else 0.0,
                1.0 if (pi >= 0 and s == pi and s != ci) else 0.0,
                p_gc,
                p_gch,
                p_ut,
                p_uc,
                p_uch,
                p_upc,
                eb,
                _haversine_km(coord_map, ci, s),
                log_dt,
                log_run,
                log_tuc,
                log_tut,
                slot,
            )

    return cand_ids, feats, labels, eb_scores


def fit_catboost_reranker(
    oof_pairs: pl.DataFrame,
    prior_tables: TransitionTables,
    coord_map: dict[int, tuple[float, float]],
    *,
    sample_size: int = 250_000,
    iterations: int = 300,
    depth: int = 6,
    learning_rate: float = 0.08,
    seed: int = 42,
    thread_count: int = 4,
) -> CatBoostClassifier:
    """Обучает каузальный ML-ранжировщик строго на хронологическом OOF-срезе Train."""
    if oof_pairs.is_empty():
        raise ValueError("Пустой OOF-срез для обучения CatBoost-ранжировщика")
    sub = (
        oof_pairs.sample(n=sample_size, seed=seed)
        if oof_pairs.height > sample_size
        else oof_pairs
    )
    cand_ids, feats, labels, _ = extract_candidate_features(
        sub, prior_tables, coord_map
    )
    valid_mask = (cand_ids >= 0).reshape(-1)
    x_mat = feats.reshape(-1, len(RERANKER_FEATURES))[valid_mask]
    y_vec = labels.reshape(-1)[valid_mask]
    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=thread_count,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_mat, y_vec)
    return model


def _deterministic_rank(
    cand_ids: np.ndarray[Any, Any], scores: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Детерминированная сортировка кандидатов: по убыванию скора, при ничьей по ID."""
    n, m = cand_ids.shape
    ranked_ids = np.full((n, m), -1, dtype=np.int32)
    ranked_scores = np.full((n, m), -1.0, dtype=np.float32)
    # Маскируем пустые слоты (-1) в конец списка с единым сентинелом -1.0
    eff_scores = np.where(cand_ids >= 0, scores, -1e9)
    for i in range(n):
        order = np.lexsort((cand_ids[i], -eff_scores[i]))
        r_ids = cand_ids[i, order]
        ranked_ids[i] = r_ids
        ranked_scores[i] = np.where(r_ids >= 0, scores[i, order], -1.0)
    return ranked_ids, ranked_scores


def score_baselines_and_models(
    pairs_df: pl.DataFrame,
    tables: TransitionTables,
    coord_map: dict[int, tuple[float, float]],
    reranker: CatBoostClassifier | None = None,
) -> dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    """Возвращает ранжированные списки кандидатов для всех бейзлайнов и моделей."""
    m = tables.max_candidates
    n = pairs_df.height
    if n == 0:
        empty_i = np.zeros((0, m), dtype=np.int32)
        empty_f = np.zeros((0, m), dtype=np.float32)
        out: dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {
            "global_top": (empty_i, empty_f),
            "stay_same": (empty_i, empty_f),
            "global_markov": (empty_i, empty_f),
            "pers_eb_markov": (empty_i, empty_f),
        }
        if reranker is not None:
            out["catboost_reranker"] = (empty_i, empty_f)
        return out

    g_top = tables.global_top
    g_cur = tables.g_cur
    curs = pairs_df["current_station_id"].to_numpy()

    # 1. Простые ориентиры
    gt_arr = np.full((n, m), -1, dtype=np.int32)
    if g_top:
        gt_row = np.array(g_top[:m], dtype=np.int32)
        gt_arr[:, : len(gt_row)] = gt_row

    ss_arr = np.full((n, m), -1, dtype=np.int32)
    gm_arr = np.full((n, m), -1, dtype=np.int32)
    for i in range(n):
        ci = int(curs[i])
        ss_l = [ci]
        for s in g_top:
            if s != ci:
                ss_l.append(s)
            if len(ss_l) >= m:
                break
        ss_arr[i, : len(ss_l)] = ss_l

        gm_l = [s for s, _ in g_cur.get(ci, ())[:m]]
        if len(gm_l) < m:
            gm_seen = set(gm_l)
            for s in g_top:
                if s not in gm_seen:
                    gm_l.append(s)
                    gm_seen.add(s)
                if len(gm_l) >= m:
                    break
        gm_arr[i, : len(gm_l)] = gm_l

    dummy_scores = np.zeros((n, m), dtype=np.float32)
    cand_ids, feats, _, eb_scores = extract_candidate_features(
        pairs_df, tables, coord_map, max_candidates=m
    )
    eb_ids, eb_sc = _deterministic_rank(cand_ids, eb_scores)

    result: dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {
        "global_top": (gt_arr, dummy_scores),
        "stay_same": (ss_arr, dummy_scores),
        "global_markov": (gm_arr, dummy_scores),
        "pers_eb_markov": (eb_ids, eb_sc),
    }
    if reranker is not None:
        flat_x = feats.reshape(-1, len(RERANKER_FEATURES))
        valid_flat = (cand_ids >= 0).reshape(-1)
        flat_probs = np.full(flat_x.shape[0], -1.0, dtype=np.float32)
        if valid_flat.any():
            flat_probs[valid_flat] = np.asarray(
                reranker.predict_proba(flat_x[valid_flat])[:, 1], dtype=np.float32
            )
        probs = flat_probs.reshape(n, m)
        cb_ids, cb_sc = _deterministic_rank(cand_ids, probs)
        result["catboost_reranker"] = (cb_ids, cb_sc)
    return result


def compute_hit_rates(
    ranked_ids: np.ndarray[Any, Any],
    targets: np.ndarray[Any, Any],
    top_k: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Считает `hit_rate@k` по ранжированным спискам кандидатов."""
    if len(targets) == 0:
        return {f"hit_rate@{k}": 0.0 for k in top_k}
    eq = (ranked_ids >= 0) & (ranked_ids == targets[:, None])
    return {f"hit_rate@{k}": float(eq[:, :k].any(axis=1).mean()) for k in top_k}


def evaluate_error_slices(
    pairs_df: pl.DataFrame,
    ranked_by_model: dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]],
    tables: TransitionTables,
    *,
    top_k: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Считает `hit_rate@{1,3,5}` на всех парах и ключевых диагностических срезах."""
    n = pairs_df.height
    if n == 0:
        return {"counts": {"all": 0}, "slices": {}}

    curs = pairs_df["current_station_id"].to_numpy()
    nxts = pairs_df["next_station_id"].to_numpy()
    uids = pairs_df["user_id"].to_list()

    is_same = curs == nxts
    is_moved = ~is_same
    is_unseen_user = np.array([u not in tables.train_users for u in uids], dtype=bool)
    is_unseen_st = np.array(
        [int(c) not in tables.train_stations for c in curs], dtype=bool
    )
    is_unseen_edge = np.array(
        [
            (int(c), int(y)) not in tables.train_edges
            for c, y in zip(curs, nxts, strict=True)
        ],
        dtype=bool,
    )

    slice_masks = {
        "all": np.ones(n, dtype=bool),
        "same_station": is_same,
        "moved_station": is_moved,
        "unseen_user": is_unseen_user,
        "unseen_station": is_unseen_st,
        "unseen_transition": is_unseen_edge,
    }
    counts = {name: int(mask.sum()) for name, mask in slice_masks.items()}
    metrics_by_slice: dict[str, dict[str, dict[str, float]]] = {}
    for s_name, mask in slice_masks.items():
        metrics_by_slice[s_name] = {}
        t_sub = nxts[mask]
        for m_name, (r_ids, _) in ranked_by_model.items():
            metrics_by_slice[s_name][m_name] = compute_hit_rates(
                r_ids[mask], t_sub, top_k=top_k
            )
    return {"counts": counts, "slices": metrics_by_slice}


def build_prediction_showcase(
    pairs_df: pl.DataFrame,
    ranked_by_model: dict[str, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]],
    tables: TransitionTables,
    *,
    primary_model: str = "catboost_reranker",
    top_k: int = 5,
) -> pl.DataFrame:
    """Формирует витрину прогнозов для демо (#11) в контракте Issue #6."""
    if primary_model not in ranked_by_model:
        raise ValueError(f"Модель {primary_model!r} отсутствует в ranked_by_model")
    p_ids, p_sc = ranked_by_model[primary_model]
    gm_ids, _ = ranked_by_model["global_markov"]
    nxts = pairs_df["next_station_id"].to_numpy()
    curs = pairs_df["current_station_id"].to_numpy()
    uids = pairs_df["user_id"].to_list()

    eq = p_ids == nxts[:, None]
    hist_status = [
        "unseen_station"
        if int(c) not in tables.train_stations
        else ("unseen_user" if u not in tables.train_users else "warm_user")
        for u, c in zip(uids, curs, strict=True)
    ]

    return pairs_df.select(
        "user_id",
        "start_time",
        "next_start_time",
        "current_station_id",
        "next_station_id",
    ).with_columns(
        (pl.col("current_station_id") != pl.col("next_station_id")).alias("is_moved"),
        pl.Series("history_status", hist_status, dtype=pl.String),
        pl.Series(
            "top_k_predictions",
            [row[:top_k].tolist() for row in p_ids],
            dtype=pl.List(pl.Int32),
        ),
        pl.Series(
            "top_k_scores",
            [np.round(row[:top_k], 5).tolist() for row in p_sc],
            dtype=pl.List(pl.Float64),
        ),
        pl.Series(
            "baseline_markov_top_k",
            [row[:top_k].tolist() for row in gm_ids],
            dtype=pl.List(pl.Int32),
        ),
        pl.Series("hit_at_1", eq[:, :1].any(axis=1), dtype=pl.Boolean),
        pl.Series("hit_at_3", eq[:, :3].any(axis=1), dtype=pl.Boolean),
        pl.Series("hit_at_5", eq[:, :5].any(axis=1), dtype=pl.Boolean),
    )
