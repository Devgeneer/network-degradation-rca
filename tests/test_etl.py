import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from openpyxl import Workbook

from telecom_ml.config import ETLConfig
from telecom_ml.etl import _spatial_median, main, read_sessions, run_etl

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
        data_end=datetime(2014, 12, 1),
        train_end=datetime(2014, 10, 1),
        blackout_start=datetime(2014, 10, 11, 23),
        blackout_end=datetime(2014, 10, 12, 23),
        right_censor_start=datetime(2014, 11, 30, 21),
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
        row(start, start + timedelta(seconds=20000), 31.0, 121.0, "over3h"),
        row(
            datetime(2014, 6, 2, 6, 59, 59),
            datetime(2014, 6, 2, 7, 0, 5),
            31.0,
            121.0,
            "m1",
        ),
        row(
            datetime(2014, 6, 2, 7, 0, 0),
            datetime(2014, 6, 2, 7, 1, 0),
            31.0,
            121.0,
            "m2",
        ),
        row(start, start + timedelta(seconds=15), 31.0, 121.0, "simul"),
        row(start, start + timedelta(seconds=120), 31.0, 121.0, "simul"),
        row(
            datetime(2014, 11, 30, 21, 30),
            datetime(2014, 11, 30, 21, 45),
            31.0,
            121.0,
            "tail",
        ),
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
    reexported = (201406, 2, *normal[2:])
    write_excel(config.raw_dir / "b.xlsx", [normal, reexported])

    report = run_etl(config)
    sessions = pl.read_parquet(config.processed_dir / "sessions.parquet")
    stations = pl.read_parquet(config.processed_dir / "stations.parquet")

    assert (report["raw_rows"], report["duplicates_removed"]) == (17, 2)
    assert (
        report["before_data_start_removed"],
        report["negative_duration_removed"],
    ) == (1, 1)
    assert report["output_rows"] == 13
    assert report["unknown_station_rows"] == 1
    assert report["invalid_shanghai_stations"] == 1
    assert report["zero_duration_rows"] == 1
    assert report["capped_duration_rows"] == 1
    assert report["over_3h_duration_rows"] == 1
    assert report["simultaneous_start_rows"] == 2
    assert report["blackout_rows"] == 2
    assert report["right_censored_window_rows"] == 1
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
    assert not sessions.filter(pl.col("user_id") == "capped")["is_over_3h"].item()
    assert not sessions.filter(pl.col("user_id") == "over3h")["is_capped_3h"].item()
    assert sessions.filter(pl.col("user_id") == "over3h")["is_over_3h"].item()
    assert sessions.filter(pl.col("user_id") == "simul")[
        "is_simultaneous_start"
    ].to_list() == [True, True]
    assert not sessions.filter(pl.col("user_id") == "0001")[
        "is_simultaneous_start"
    ].item()
    assert sessions.filter(pl.col("user_id") == "m1")["sec_to_07h_rollover"].item() == 1
    assert (
        sessions.filter(pl.col("user_id") == "m1")["sec_to_tariff_rollover"].item() == 1
    )
    assert (
        sessions.filter(pl.col("user_id") == "m2")["sec_to_07h_rollover"].item()
        == 86400
    )
    assert (
        sessions.filter(pl.col("user_id") == "m2")["sec_to_tariff_rollover"].item()
        == 57600
    )
    assert sessions.filter(pl.col("user_id") == "b2")["sec_to_23h_rollover"].item() == 1
    assert (
        sessions.filter(pl.col("user_id") == "b3")["sec_to_23h_rollover"].item()
        == 86400
    )
    assert (
        sessions.filter(pl.col("user_id") == "b3")["sec_to_tariff_rollover"].item()
        == 28800
    )
    assert sessions.filter(pl.col("user_id") == "tail")[
        "is_right_censored_window"
    ].item()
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


def test_imputation_weights_by_handovers_and_handles_corridor_geometry(tmp_path):
    corridor = [
        (31.186900960404174, 121.50338087109947, 1),
        (31.215267483243490, 121.50152789717369, 1),
        (31.199612188887000, 121.49949056399511, 1),
        (31.178706287708620, 121.50316321147653, 1),
    ]
    lat, lon = _spatial_median(corridor)
    assert 31.186 < lat < 31.201
    assert 121.499 < lon < 121.504

    config = config_for(tmp_path)
    config.raw_dir.mkdir()
    base = datetime(2014, 6, 1, 8)
    rows = []
    for index in range(10):
        t0 = base + timedelta(minutes=index * 5)
        rows.append(row(t0, t0 + timedelta(seconds=30), 40.0, 130.0, f"u-{index}"))
        rows.append(
            row(
                t0 + timedelta(seconds=40),
                t0 + timedelta(seconds=60),
                31.1,
                121.1,
                f"u-{index}",
            )
        )
    rows.append(row(base, base + timedelta(seconds=30), 40.0, 130.0, "outlier"))
    rows.append(
        row(
            base + timedelta(seconds=40),
            base + timedelta(seconds=60),
            31.9,
            121.9,
            "outlier",
        )
    )
    write_excel(config.raw_dir / "data.xlsx", rows)

    run_etl(config)
    imputed = (
        pl.read_parquet(config.processed_dir / "stations.parquet")
        .filter(pl.col("latitude") == 40.0)
        .row(0, named=True)
    )
    assert imputed["imputation_neighbors"] == 2
    assert imputed["imputed_lat"] == pytest.approx(31.1)
    assert imputed["imputed_lon"] == pytest.approx(121.1)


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


def test_cli_main_writes_processed_parquets_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    start = datetime(2014, 6, 1, 10)
    write_excel(raw_dir / "data.xlsx", [row(start, start, 31.0, 121.0, "user")])
    config_path = tmp_path / "params.yaml"
    config_path.write_text(
        "etl:\n"
        f"  raw_dir: {raw_dir.as_posix()}\n"
        f"  processed_dir: {(tmp_path / 'processed').as_posix()}\n"
        f"  report_path: {(tmp_path / 'reports' / 'etl_report.json').as_posix()}\n"
        "  expected_files: 1\n"
        "  data_start: '2014-06-01T00:00:00'\n"
        "  data_end: '2014-12-01T00:00:00'\n"
        "  train_end: '2014-10-01T00:00:00'\n"
        "  blackout_start: '2014-10-11T23:00:00'\n"
        "  blackout_end: '2014-10-12T23:00:00'\n"
        "  right_censor_start: '2014-11-30T21:00:00'\n"
        "  shanghai_bounds:\n"
        "    latitude: [30.0, 32.0]\n"
        "    longitude: [120.0, 122.0]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["telecom-etl", "--config", str(config_path)])

    main()

    report = json.loads((tmp_path / "reports" / "etl_report.json").read_text("utf-8"))
    assert report["output_rows"] == 1
    assert (tmp_path / "processed" / "sessions.parquet").is_file()
    assert (tmp_path / "processed" / "stations.parquet").is_file()
