"""Ретроспективная активность БС и дискретные эпизоды тишины."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt
import polars as pl
import pyarrow as pa

type IntArray = npt.NDArray[np.int64]
type BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class ActivityMatrices:
    """Строки соответствуют station_ids, столбцы — полуоткрытым окнам."""

    station_ids: IntArray
    occupancy: npt.NDArray[np.int32]
    has_start: BoolArray
    activity: BoolArray


def _n_bins(start: datetime, end: datetime, minutes: int) -> int:
    if start.tzinfo is not None or end.tzinfo is not None:
        raise ValueError("Ожидаются даты без часового пояса")
    seconds = (end - start).total_seconds()
    if minutes <= 0 or seconds <= 0 or seconds % (minutes * 60):
        raise ValueError("Период должен состоять из целого положительного числа окон")
    return int(seconds // (minutes * 60))


def build_activity(
    batches: Iterable[pa.RecordBatch],
    station_ids: IntArray,
    start: datetime,
    end: datetime,
    minutes: int = 15,
) -> ActivityMatrices:
    """Разностные массивы по методологии 002b, только внутри [start, end).

    Окончание на границе окна — событие следующего окна. Окончания на
    правой границе периода исключаются; переходящие сессии обрезаются.
    Неизвестные станции исключаются. Будущие окна не анализируются.
    """
    n = _n_bins(start, end, minutes)
    ids = np.asarray(station_ids, dtype=np.int64)
    if ids.ndim != 1 or (ids < 0).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Справочник должен содержать уникальные неотрицательные ID")
    ids = np.sort(ids)
    delta = np.zeros((len(ids), n + 1), dtype=np.int32)
    starts = np.zeros((len(ids), n), dtype=bool)
    events = np.zeros_like(starts)
    origin = np.datetime64(start, "us")
    step = np.timedelta64(minutes, "m")
    for batch in batches:
        selected = batch.select(["station_id", "start_time", "end_time"])
        if any(col.null_count for col in selected.columns):
            raise ValueError("Обязательные поля не могут содержать null")
        station, begins, ends = (col.to_numpy() for col in selected.columns)
        if np.any(ends < begins):
            raise ValueError("Отрицательная длительность сессии")
        keep = (station >= 0) & (begins < np.datetime64(end, "us")) & (ends >= origin)
        station, begins, ends = station[keep], begins[keep], ends[keep]
        rows = np.searchsorted(ids, station)
        if np.any(rows >= len(ids)) or not np.array_equal(ids[rows], station):
            raise ValueError("Станция отсутствует в справочнике")
        first = ((begins - origin) // step).astype(np.int64)
        last_event = ((ends - origin) // step).astype(np.int64)
        for positions in (first, last_event):
            inside = (positions >= 0) & (positions < n)
            events[rows[inside], positions[inside]] = True
        inside = (first >= 0) & (first < n)
        starts[rows[inside], first[inside]] = True
        left = first.clip(0, n)
        stop = ((ends - origin - np.timedelta64(1, "us")) // step + 1).clip(0, n)
        positive = (ends > begins) & (left < stop)
        np.add.at(delta, (rows[positive], left[positive]), 1)
        np.add.at(delta, (rows[positive], stop[positive]), -1)
    np.cumsum(delta, axis=1, dtype=np.int32, out=delta)
    if np.any(delta < 0) or np.any(delta[:, -1] != 0):
        raise ValueError("Нарушен баланс разностного массива")
    occupancy = delta[:, :-1]
    return ActivityMatrices(ids, occupancy, starts, (occupancy > 0) | events)


def extract_silence_episodes(
    activity: BoolArray,
    station_ids: IntArray,
    start: datetime,
    end: datetime,
    minutes: int = 15,
) -> pl.DataFrame:
    """Все серии пустых окон, включая короткие и оба вида цензурирования.

    observed_end — граница первого активного окна или периода, а не время
    восстановления оборудования. duration_min неизвестна при любом
    цензурировании. Полностью тихая станция имеет один дважды цензурированный
    эпизод: это отсутствие наблюдаемой истории, а не подтверждённая авария.
    """
    n = _n_bins(start, end, minutes)
    if activity.dtype != np.bool_ or activity.shape != (len(station_ids), n):
        raise ValueError("Ожидается булева матрица станций и окон периода")
    if len(np.unique(station_ids)) != len(station_ids) or np.any(station_ids < 0):
        raise ValueError("Неверные идентификаторы станций")
    pieces = []
    for station, row in zip(station_ids, activity, strict=True):
        edges = np.flatnonzero(np.diff(~row, prepend=False, append=False))
        begin, stop = edges[::2], edges[1::2]
        pieces.append(
            pl.DataFrame(
                {
                    "station_id": np.full(len(begin), station, dtype=np.int64),
                    "start_bin": begin.astype(np.int64),
                    "stop_bin": stop.astype(np.int64),
                }
            )
        )
    frame = (
        pl.concat(pieces)
        if pieces
        else pl.DataFrame(
            schema=dict.fromkeys(["station_id", "start_bin", "stop_bin"], pl.Int64)
        )
    )
    return (
        frame.with_row_index("episode_id")
        .with_columns(
            (pl.col("start_bin") == 0).alias("left_censored"),
            (pl.col("stop_bin") == n).alias("right_censored"),
            (pl.col("stop_bin") - pl.col("start_bin")).alias("n_quiet_bins"),
            (pl.lit(start) + pl.duration(minutes=pl.col("start_bin") * minutes)).alias(
                "silence_start"
            ),
            (pl.lit(start) + pl.duration(minutes=pl.col("stop_bin") * minutes)).alias(
                "observed_end"
            ),
        )
        .with_columns((pl.col("n_quiet_bins") * minutes).alias("observed_duration_min"))
        .with_columns(
            pl.when(~pl.col("left_censored") & ~pl.col("right_censored"))
            .then(pl.col("observed_duration_min"))
            .otherwise(None)
            .alias("duration_min"),
            pl.col("silence_start").dt.hour().alias("start_hour"),
            (pl.col("silence_start").dt.weekday() - 1).alias("start_dayofweek"),
        )
        .with_columns(
            ((pl.col("start_hour") >= 22) | (pl.col("start_hour") < 6)).alias(
                "is_night"
            )
        )
    )
