from datetime import datetime, timedelta
from pathlib import Path

import mlflow
import polars as pl
import pytest
from openpyxl import Workbook

from telecom_ml.config import ETLConfig
from telecom_ml.etl import read_sessions, run_etl, run_tracked_etl

HEADERS = (
    "month",
    "date",
    "start time",
    "end time",
    "latitude",
    "longitude",
    "user id",
)


def write_excel(path: Path, rows: list[tuple], headers=HEADERS) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(headers)
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    workbook.close()


def config_for(tmp_path: Path, expected_files: int = 1) -> ETLConfig:
    return ETLConfig(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        report_path=tmp_path / "reports" / "etl_report.json",
        expected_files=expected_files,
        data_start=datetime(2014, 6, 1),
        train_end=datetime(2014, 10, 1),
        blackout_start=datetime(2014, 10, 11, 23),
        blackout_end=datetime(2014, 10, 12, 23),
        latitude_bounds=(30.0, 32.0),
        longitude_bounds=(120.0, 122.0),
    )


def row(start: datetime, end: datetime, latitude, longitude, user: str) -> tuple:
    return (
        start.year * 100 + start.month,
        start.day,
        start,
        end,
        latitude,
        longitude,
        user,
    )


def test_etl_cleaning_station_ids_and_flags(tmp_path):
    config = config_for(tmp_path, expected_files=2)
    config.raw_dir.mkdir()
    start = datetime(2014, 6, 1, 10)
    normal = row(start, start + timedelta(minutes=1), 31.0, 121.0, "0001")
    rows = [
        row(datetime(2014, 5, 31, 23), datetime(2014, 6, 1), 31.0, 121.0, "before"),
        row(start, start, None, None, "zero"),
        normal,
        row(start, start - timedelta(seconds=1), 31.0, 121.0, "negative"),
        row(start, start + timedelta(seconds=10795), 31.0, 121.0, "capped"),
        row(
            datetime(2014, 10, 11, 23),
            datetime(2014, 10, 11, 23, 0, 5),
            31.0,
            121.0,
            "b1",
        ),
        row(
            datetime(2014, 10, 12, 22, 59, 59),
            datetime(2014, 10, 12, 23, 0, 4),
            31.0,
            121.0,
            "b2",
        ),
        row(
            datetime(2014, 10, 12, 23),
            datetime(2014, 10, 12, 23, 0, 5),
            31.0,
            121.0,
            "b3",
        ),
        row(start, start + timedelta(seconds=5), 40.0, 130.0, "bad-coordinate"),
    ]
    write_excel(config.raw_dir / "a.xlsx", rows)
    write_excel(config.raw_dir / "b.xlsx", [normal])

    report = run_etl(config)
    sessions = pl.read_parquet(config.processed_dir / "sessions.parquet")
    stations = pl.read_parquet(config.processed_dir / "stations.parquet")

    assert (report["raw_rows"], report["duplicates_removed"]) == (10, 1)
    assert (
        report["before_data_start_removed"],
        report["negative_duration_removed"],
    ) == (1, 1)
    assert report["output_rows"] == 7
    assert report["unknown_station_rows"] == 1
    assert report["invalid_shanghai_stations"] == 1
    assert report["zero_duration_rows"] == 1
    assert report["blackout_rows"] == 2
    assert sessions.select("user_id", "start_time", "end_time").equals(
        sessions.select("user_id", "start_time", "end_time").sort(
            "user_id", "start_time", "end_time"
        )
    )
    assert sessions.filter(pl.col("user_id") == "zero")["station_id"].item() == -1
    assert (
        sessions.filter(pl.col("user_id") == "0001")["source_file"].item() == "a.xlsx"
    )
    assert sessions.filter(pl.col("user_id") == "capped")["is_capped_3h"].item()
    assert sessions.filter(pl.col("user_id") == "b2")["sec_to_23h_rollover"].item() == 1
    assert (
        sessions.filter(pl.col("user_id") == "b3")["sec_to_23h_rollover"].item()
        == 86400
    )
    assert not sessions.filter(pl.col("user_id") == "b3")[
        "is_collection_blackout"
    ].item()
    assert stations["station_id"].to_list() == [0, 1]


def test_excel_serial_rounding(tmp_path):
    path = tmp_path / "serial.xlsx"
    epoch = datetime(1899, 12, 30)
    instant = datetime(2014, 6, 1, 12, 0, 59, 999800)
    serial = (instant - epoch).total_seconds() / 86400
    write_excel(path, [(201406, 1, serial, serial, 31.0, 121.0, "0001")])

    frame = read_sessions(path)

    assert frame["start_time"].item() == datetime(2014, 6, 1, 12, 1)
    assert frame["user_id"].item() == "0001"


def test_leading_missing_coordinates_do_not_break_schema(tmp_path):
    path = tmp_path / "nulls.xlsx"
    start = datetime(2014, 8, 1, 8)
    rows = [row(start, start, None, None, f"user-{i}") for i in range(110)]
    rows.append(row(start, start, 31.0, 121.0, "known"))
    write_excel(path, rows)

    frame = read_sessions(path)

    assert frame["latitude"].dtype == pl.Float64
    assert frame["latitude"].null_count() == 110
    assert frame["latitude"][-1] == 31.0


def test_all_coordinates_missing_does_not_create_fictitious_station(tmp_path):
    config = config_for(tmp_path)
    config.raw_dir.mkdir()
    start = datetime(2014, 6, 1, 10)
    write_excel(config.raw_dir / "data.xlsx", [row(start, start, None, None, "user")])

    report = run_etl(config)

    assert report["unknown_station_rows"] == 1
    assert report["known_stations"] == 0
    assert pl.read_parquet(config.processed_dir / "stations.parquet").is_empty()
    assert (
        pl.read_parquet(config.processed_dir / "sessions.parquet")["station_id"].item()
        == -1
    )


def test_imputation_uses_only_train_and_does_not_skip_unknown_stations(tmp_path):
    config = config_for(tmp_path)
    config.raw_dir.mkdir()
    train = datetime(2014, 6, 1, 8)
    validation = datetime(2014, 10, 2, 8)
    rows = [
        row(train, train + timedelta(minutes=1), 40.0, 130.0, "a"),
        row(
            train + timedelta(seconds=90),
            train + timedelta(seconds=120),
            31.1,
            121.1,
            "a",
        ),
        row(train, train + timedelta(minutes=1), 40.0, 130.0, "b"),
        row(
            train + timedelta(seconds=70),
            train + timedelta(seconds=71),
            None,
            None,
            "b",
        ),
        row(
            train + timedelta(seconds=72),
            train + timedelta(seconds=80),
            31.8,
            121.8,
            "b",
        ),
        row(validation, validation + timedelta(minutes=1), 40.0, 130.0, "c"),
        row(
            validation + timedelta(seconds=70),
            validation + timedelta(seconds=80),
            31.8,
            121.8,
            "c",
        ),
        row(train, train + timedelta(minutes=1), 41.0, 130.0, "d"),
        row(
            train + timedelta(seconds=120),
            train + timedelta(seconds=130),
            31.8,
            121.8,
            "d",
        ),
    ]
    write_excel(config.raw_dir / "data.xlsx", rows)

    run_etl(config)
    stations = pl.read_parquet(config.processed_dir / "stations.parquet")
    imputed = stations.filter(pl.col("latitude") == 40.0).row(0, named=True)
    unsupported = stations.filter(pl.col("latitude") == 41.0).row(0, named=True)

    assert imputed["imputation_neighbors"] == 1
    assert imputed["imputed_lat"] == pytest.approx(31.1)
    assert imputed["imputed_lon"] == pytest.approx(121.1)
    assert unsupported["imputation_neighbors"] == 0
    assert unsupported["imputed_lat"] is None


def test_invalid_input_does_not_write_outputs(tmp_path):
    config = config_for(tmp_path)
    config.raw_dir.mkdir()
    start = datetime(2014, 6, 1, 10)
    write_excel(
        config.raw_dir / "bad.xlsx",
        [row(start, start, 31.0, 121.0, "user")],
        headers=(*HEADERS[:-1], "unexpected"),
    )
    with pytest.raises(ValueError, match="неожиданная схема"):
        run_etl(config)
    assert not config.processed_dir.exists()
    assert not config.report_path.exists()


def test_mlflow_records_quality_metrics_and_artifacts(tmp_path, monkeypatch):
    config = config_for(tmp_path)
    config.raw_dir.mkdir()
    start = datetime(2014, 6, 1, 10)
    write_excel(config.raw_dir / "data.xlsx", [row(start, start, 31.0, 121.0, "user")])
    config_path = tmp_path / "params.yaml"
    config_path.write_text("etl: {}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")

    run_tracked_etl(config, config_path)

    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name("telecom-etl")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FINISHED"
    assert runs[0].data.metrics["output_rows"] == 1
    assert [
        item.path for item in client.list_artifacts(runs[0].info.run_id, "reports")
    ] == ["reports/etl_report.json"]
