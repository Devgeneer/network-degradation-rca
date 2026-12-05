import argparse
import json
import logging
import math
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import polars as pl

from telecom_ml.config import ETLConfig, load_config

LOGGER = logging.getLogger(__name__)
INPUT_COLUMNS = (
    "month",
    "date",
    "start time",
    "end time",
    "latitude",
    "longitude",
    "user id",
)
SESSION_KEY_COLUMNS = (
    "user_id",
    "start_time",
    "end_time",
    "latitude",
    "longitude",
)
EXCEL_EPOCH_SECONDS = int(
    (datetime(1899, 12, 30) - datetime(1970, 1, 1)).total_seconds()
)
PARTITIONS = 32


def _datetime_expression(name: str, dtype: pl.DataType) -> pl.Expr:
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is not None:
            raise ValueError(f"{name}: ожидается дата без часового пояса")
        return pl.col(name).dt.round("1s").cast(pl.Datetime("us"))
    if dtype == pl.Date:
        return pl.col(name).cast(pl.Datetime("us"))
    if dtype.is_numeric():
        seconds = (pl.col(name) * 86400).round(0).cast(pl.Int64) + EXCEL_EPOCH_SECONDS
        return pl.from_epoch(seconds, time_unit="s").cast(pl.Datetime("us"))
    raise ValueError(f"{name}: неподдерживаемый тип даты {dtype}")


def read_sessions(path: Path) -> pl.DataFrame:
    try:
        frame = pl.read_excel(
            path,
            engine="calamine",
            infer_schema_length=None,
            drop_empty_cols=False,
            schema_overrides={
                "month": pl.Int32,
                "date": pl.Int32,
                "latitude": pl.Float64,
                "longitude": pl.Float64,
                "user id": pl.String,
            },
        )
    except KeyError as exc:
        raise ValueError(f"{path.name}: неожиданная схема: отсутствует {exc}") from exc
    if len(frame.columns) != len(INPUT_COLUMNS) or set(frame.columns) != set(
        INPUT_COLUMNS
    ):
        raise ValueError(f"{path.name}: неожиданная схема: {frame.columns}")
    frame = frame.select(INPUT_COLUMNS).rename(
        {"start time": "start_time", "end time": "end_time", "user id": "user_id"}
    )
    expressions = []
    for name in ("start_time", "end_time"):
        try:
            expressions.append(
                _datetime_expression(name, frame.schema[name]).alias(name)
            )
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    frame = frame.with_columns(
        *expressions,
        pl.col("latitude", "longitude").fill_nan(None),
        pl.lit(path.name).alias("source_file"),
    )

    required = ("month", "date", "start_time", "end_time", "user_id")
    nulls = frame.select(pl.col(*required).null_count()).row(0, named=True)
    if any(nulls.values()):
        raise ValueError(f"{path.name}: пропуски в обязательных полях: {nulls}")
    if frame.select((pl.col("user_id").str.strip_chars() == "").any()).item():
        raise ValueError(f"{path.name}: пустой user_id")
    for name in ("latitude", "longitude"):
        if frame.select(
            (pl.col(name).is_not_null() & ~pl.col(name).is_finite()).any()
        ).item():
            raise ValueError(f"{path.name}: бесконечные значения в {name}")
    return frame


def _spatial_median(
    points: list[tuple[float, float, int]],
) -> tuple[float, float]:
    total_count = sum(count for _, _, count in points)
    reference_latitude = sum(lat * count for lat, _, count in points) / total_count
    longitude_scale = math.cos(math.radians(reference_latitude))
    projected = [(lon * longitude_scale, lat, count) for lat, lon, count in points]
    x = sum(point_x * count for point_x, _, count in projected) / total_count
    y = sum(point_y * count for _, point_y, count in projected) / total_count

    for _ in range(5000):
        weighted_x = weighted_y = total_weight = residual_x = residual_y = 0.0
        coincident = 0
        for point_x, point_y, count in projected:
            dx, dy = point_x - x, point_y - y
            distance = math.hypot(dx, dy)
            if distance < 1e-12:
                coincident += count
                continue
            weight = count / distance
            total_weight += weight
            weighted_x += point_x * weight
            weighted_y += point_y * weight
            residual_x += dx * weight
            residual_y += dy * weight
        if total_weight == 0:
            break
        residual = math.hypot(residual_x, residual_y)
        if coincident and residual <= coincident:
            break
        ratio = coincident / residual if coincident else 0.0
        next_x = ratio * x + (1 - ratio) * weighted_x / total_weight
        next_y = ratio * y + (1 - ratio) * weighted_y / total_weight
        if math.hypot(next_x - x, next_y - y) < 1e-7:
            x, y = next_x, next_y
            break
        x, y = next_x, next_y
    return y, x / longitude_scale


def infer_station_coordinates(
    sessions: pl.LazyFrame, stations: pl.DataFrame, config: ETLConfig
) -> pl.DataFrame:
    train = sessions.filter(pl.col("start_time") < config.train_end).select(
        "user_id", "start_time", "end_time", "station_id", "is_valid_shanghai_coord"
    )
    pairs = (
        train.with_columns(
            pl.col("user_id").shift(1).alias("previous_user"),
            pl.col("end_time").shift(1).alias("previous_end"),
            pl.col("station_id").shift(1).alias("previous_station"),
            pl.col("is_valid_shanghai_coord").shift(1).alias("previous_valid"),
        )
        .filter(
            (pl.col("user_id") == pl.col("previous_user"))
            & (pl.col("station_id") >= 0)
            & (pl.col("previous_station") >= 0)
            & (pl.col("is_valid_shanghai_coord") != pl.col("previous_valid"))
            & (pl.col("start_time") >= pl.col("previous_end"))
            & ((pl.col("start_time") - pl.col("previous_end")).dt.total_seconds() < 60)
        )
        .select(
            pl.when(pl.col("is_valid_shanghai_coord"))
            .then(pl.col("previous_station"))
            .otherwise(pl.col("station_id"))
            .alias("station_id"),
            pl.when(pl.col("is_valid_shanghai_coord"))
            .then(pl.col("station_id"))
            .otherwise(pl.col("previous_station"))
            .alias("neighbor_station_id"),
        )
        .group_by("station_id", "neighbor_station_id")
        .agg(pl.len().alias("handovers"))
        .join(
            stations.lazy().select(
                pl.col("station_id").alias("neighbor_station_id"),
                "latitude",
                "longitude",
            ),
            on="neighbor_station_id",
            how="inner",
        )
        .sort("station_id", "neighbor_station_id")
        .collect(engine="streaming")
    )
    rows = []
    for group in pairs.group_by("station_id", maintain_order=True):
        station_id, neighbors = group
        points = list(
            zip(
                neighbors["latitude"].to_list(),
                neighbors["longitude"].to_list(),
                neighbors["handovers"].to_list(),
                strict=True,
            )
        )
        latitude, longitude = _spatial_median(points)
        rows.append((station_id[0], latitude, longitude, len(points)))
    imputations = pl.DataFrame(
        rows,
        schema={
            "station_id": pl.Int32,
            "imputed_lat": pl.Float64,
            "imputed_lon": pl.Float64,
            "imputation_neighbors": pl.UInt32,
        },
        orient="row",
    )
    return (
        stations.join(imputations, on="station_id", how="left")
        .with_columns(pl.col("imputation_neighbors").fill_null(0))
        .sort("station_id")
    )


def _write_outputs(
    sessions_path: Path, stations: pl.DataFrame, report: dict, config: ETLConfig
) -> None:
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    session_path = config.processed_dir / "sessions.parquet"
    station_path = config.processed_dir / "stations.parquet"
    if (
        len(
            {
                session_path.resolve(),
                station_path.resolve(),
                config.report_path.resolve(),
            }
        )
        != 3
    ):
        raise ValueError("Пути выходных файлов ETL должны отличаться")
    with (
        tempfile.TemporaryDirectory(
            prefix=".etl-", dir=config.processed_dir
        ) as data_tmp,
        tempfile.TemporaryDirectory(
            prefix=".etl-", dir=config.report_path.parent
        ) as report_tmp,
    ):
        data_tmp_path, report_tmp_path = Path(data_tmp), Path(report_tmp)
        shutil.copyfile(sessions_path, data_tmp_path / "sessions.parquet")
        stations.write_parquet(data_tmp_path / "stations.parquet", compression="zstd")
        (report_tmp_path / "etl_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (data_tmp_path / "sessions.parquet").replace(session_path)
        (data_tmp_path / "stations.parquet").replace(station_path)
        (report_tmp_path / "etl_report.json").replace(config.report_path)


def _user_partition_boundaries(sessions: pl.LazyFrame, total: int) -> list[str]:
    users = (
        sessions.group_by("user_id").len().sort("user_id").collect(engine="streaming")
    )
    target = max(1, (total + PARTITIONS - 1) // PARTITIONS)
    boundaries = []
    current_size = 0
    for user_id, count in users.iter_rows():
        if current_size and current_size + count > target:
            boundaries.append(user_id)
            current_size = 0
        current_size += count
    return boundaries


def run_etl(config: ETLConfig) -> dict:
    if not config.raw_dir.is_dir():
        raise FileNotFoundError(f"Каталог исходных данных не найден: {config.raw_dir}")
    files = sorted(
        path for path in config.raw_dir.glob("*.xlsx") if not path.name.startswith("~$")
    )
    if len(files) != config.expected_files:
        raise ValueError(
            f"Ожидалось {config.expected_files} файлов .xlsx в {config.raw_dir}, "
            f"найдено {len(files)}"
        )
    input_rows = {}
    with tempfile.TemporaryDirectory(prefix="telecom-etl-") as work_dir:
        work_path = Path(work_dir)
        input_paths: list[list[Path]] = [[] for _ in range(PARTITIONS)]
        for index, path in enumerate(files, start=1):
            LOGGER.info("Чтение файла %d/%d: %s", index, len(files), path.name)
            frame = read_sessions(path)
            input_rows[path.name] = len(frame)
            partitions = frame.with_columns(
                (pl.struct(SESSION_KEY_COLUMNS).hash(seed=42) % PARTITIONS)
                .cast(pl.UInt8)
                .alias("_partition")
            ).partition_by("_partition", as_dict=True)
            for (bucket,), partition in partitions.items():
                input_path = work_path / f"input-{bucket:02}-{index:02}.parquet"
                partition.drop("_partition").write_parquet(
                    input_path, compression="zstd"
                )
                input_paths[bucket].append(input_path)
            del partitions
            del frame

        raw_rows = sum(input_rows.values())
        LOGGER.info("Глобальная дедупликация %d строк", raw_rows)
        deduplicated_paths = []
        for bucket, paths in enumerate(input_paths):
            if paths:
                deduplicated_path = work_path / f"deduplicated-{bucket:02}.parquet"
                (
                    pl.scan_parquet(paths, parallel="none", low_memory=True)
                    .sort("source_file", "month", "date", maintain_order=True)
                    .unique(
                        subset=SESSION_KEY_COLUMNS,
                        keep="first",
                        maintain_order=True,
                    )
                    .sink_parquet(
                        deduplicated_path, compression="zstd", engine="streaming"
                    )
                )
                deduplicated_paths.append(deduplicated_path)
        if not deduplicated_paths:
            raise ValueError("После очистки не осталось сессий")
        deduplicated = pl.scan_parquet(
            deduplicated_paths, parallel="none", low_memory=True
        )
        counts = (
            deduplicated.select(
                pl.len().alias("rows"),
                (pl.col("start_time") < config.data_start).sum().alias("before_start"),
                (pl.col("start_time") >= config.data_end).sum().alias("after_end"),
                (
                    (pl.col("start_time") >= config.data_start)
                    & (pl.col("start_time") < config.data_end)
                    & (pl.col("end_time") < pl.col("start_time"))
                )
                .sum()
                .alias("negative"),
            )
            .collect(engine="streaming")
            .row(0, named=True)
        )
        output_rows = (
            counts["rows"]
            - counts["before_start"]
            - counts["after_end"]
            - counts["negative"]
        )
        if not output_rows:
            raise ValueError("После очистки не осталось сессий")
        cleaned = deduplicated.filter(
            (pl.col("start_time") >= config.data_start)
            & (pl.col("start_time") < config.data_end)
            & (pl.col("end_time") >= pl.col("start_time"))
        )

        latitude_min, latitude_max = config.latitude_bounds
        longitude_min, longitude_max = config.longitude_bounds
        stations = (
            cleaned.select("latitude", "longitude")
            .filter(
                pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null()
            )
            .unique()
            .sort("latitude", "longitude")
            .collect(engine="streaming")
            .with_row_index("station_id")
            .with_columns(
                pl.col("station_id").cast(pl.Int32),
                (
                    pl.col("latitude").is_between(latitude_min, latitude_max)
                    & pl.col("longitude").is_between(longitude_min, longitude_max)
                ).alias("is_valid_shanghai_coord"),
            )
        )
        seconds_in_day = (
            pl.col("start_time").dt.hour().cast(pl.Int32) * 3600
            + pl.col("start_time").dt.minute().cast(pl.Int32) * 60
            + pl.col("start_time").dt.second().cast(pl.Int32)
        )
        raw_to_07h = (7 * 3600 - seconds_in_day + 86400) % 86400
        raw_to_23h = (23 * 3600 - seconds_in_day + 86400) % 86400
        sec_to_07h_expr = (
            pl.when(raw_to_07h == 0)
            .then(pl.lit(86400, dtype=pl.Int32))
            .otherwise(raw_to_07h)
            .cast(pl.Int32)
        )
        sec_to_23h_expr = (
            pl.when(raw_to_23h == 0)
            .then(pl.lit(86400, dtype=pl.Int32))
            .otherwise(raw_to_23h)
            .cast(pl.Int32)
        )
        simultaneous_start_expr = (
            (
                (pl.col("user_id") == pl.col("user_id").shift(1))
                & (pl.col("start_time") == pl.col("start_time").shift(1))
            )
            | (
                (pl.col("user_id") == pl.col("user_id").shift(-1))
                & (pl.col("start_time") == pl.col("start_time").shift(-1))
            )
        ).fill_null(False)
        boundaries = _user_partition_boundaries(cleaned, output_rows)
        sorted_paths = []
        LOGGER.info("Сортировка и сохранение %d сессий", output_rows)
        # Boundaries never split a user, so concatenated ranges remain globally sorted.
        for index in range(len(boundaries) + 1):
            batch = cleaned
            if index:
                batch = batch.filter(pl.col("user_id") >= boundaries[index - 1])
            if index < len(boundaries):
                batch = batch.filter(pl.col("user_id") < boundaries[index])
            sessions = (
                batch.join(stations.lazy(), on=["latitude", "longitude"], how="left")
                .with_columns(
                    pl.col("station_id").fill_null(-1).cast(pl.Int32),
                    pl.col("is_valid_shanghai_coord").fill_null(False),
                    (pl.col("end_time") - pl.col("start_time"))
                    .dt.total_seconds()
                    .alias("duration_sec"),
                    sec_to_07h_expr.alias("sec_to_07h_rollover"),
                    sec_to_23h_expr.alias("sec_to_23h_rollover"),
                    (
                        (pl.col("start_time") >= config.blackout_start)
                        & (pl.col("start_time") < config.blackout_end)
                    ).alias("is_collection_blackout"),
                    (
                        (pl.col("start_time") >= config.right_censor_start)
                        & (pl.col("start_time") < config.data_end)
                    ).alias("is_right_censored_window"),
                )
                .with_columns(
                    pl.min_horizontal(
                        "sec_to_07h_rollover", "sec_to_23h_rollover"
                    ).alias("sec_to_tariff_rollover"),
                    pl.col("duration_sec")
                    .is_between(10795, 10805)
                    .alias("is_capped_3h"),
                    (pl.col("duration_sec") > 10805).alias("is_over_3h"),
                )
                .sort(
                    "user_id",
                    "start_time",
                    "end_time",
                    "station_id",
                    "source_file",
                    "month",
                    "date",
                    "latitude",
                    "longitude",
                )
                .with_columns(simultaneous_start_expr.alias("is_simultaneous_start"))
            )
            sorted_path = work_path / f"sorted-{index:04}.parquet"
            sessions.sink_parquet(sorted_path, compression="zstd", engine="streaming")
            sorted_paths.append(sorted_path)
        sessions_path = work_path / "sessions.parquet"
        (
            pl.scan_parquet(
                sorted_paths, parallel="none", low_memory=True
            ).sink_parquet(sessions_path, compression="zstd", engine="streaming")
        )
        sessions = pl.scan_parquet(sessions_path)
        LOGGER.info("Расчёт координат станций и показателей качества")
        stations = infer_station_coordinates(sessions, stations, config)
        quality = (
            sessions.select(
                (pl.col("station_id") == -1).sum().alias("unknown_station_rows"),
                ((pl.col("station_id") >= 0) & ~pl.col("is_valid_shanghai_coord"))
                .sum()
                .alias("invalid_shanghai_rows"),
                (pl.col("duration_sec") == 0).sum().alias("zero_duration_rows"),
                pl.col("is_capped_3h").sum().alias("capped_duration_rows"),
                pl.col("is_over_3h").sum().alias("over_3h_duration_rows"),
                pl.col("is_simultaneous_start").sum().alias("simultaneous_start_rows"),
                pl.col("is_collection_blackout").sum().alias("blackout_rows"),
                pl.col("is_right_censored_window")
                .sum()
                .alias("right_censored_window_rows"),
            )
            .collect(engine="streaming")
            .row(0, named=True)
        )
        report = {
            "input_files": input_rows,
            "raw_rows": raw_rows,
            "duplicates_removed": raw_rows - counts["rows"],
            "before_data_start_removed": counts["before_start"],
            "after_data_end_removed": counts["after_end"],
            "negative_duration_removed": counts["negative"],
            "output_rows": output_rows,
            **quality,
            "known_stations": len(stations),
            "invalid_shanghai_stations": stations.filter(
                ~pl.col("is_valid_shanghai_coord")
            ).height,
            "imputed_stations": stations.filter(
                pl.col("imputed_lat").is_not_null()
            ).height,
        }
        _write_outputs(sessions_path, stations, report, config)
    LOGGER.info("ETL завершён: %d сессий, %d станций", output_rows, len(stations))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка сессий мобильной сети")
    parser.add_argument("--config", type=Path, default=Path("configs/params.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_etl(load_config(args.config))


if __name__ == "__main__":
    main()
