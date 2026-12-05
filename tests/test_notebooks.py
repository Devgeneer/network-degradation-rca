import json
from pathlib import Path

import nbformat
import pandas as pd
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(
    path
    for path in (ROOT / "notebooks").rglob("*.ipynb")
    if ".ipynb_checkpoints" not in path.parts
)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_schema(path):
    nbformat.validate(json.loads(path.read_text(encoding="utf-8")))


def execute_notebook(name, working_directory):
    notebook = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(working_directory)}},
    ).execute()


def test_ingestion_and_eda(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    expected_parts = []

    for month in range(6, 12):
        for day, last_day in (
            (1, 15),
            (16, pd.Timestamp(2014, month, 1).days_in_month),
        ):
            name = f"data_{month}.{day}~{month}.{last_day}.xlsx"
            starts = pd.date_range(
                pd.Timestamp(2014, month, day, 8), periods=6, freq="h"
            )
            ends = starts + pd.to_timedelta([0, 60, 300, 1800, 3600, 10800], unit="s")
            frame = pd.DataFrame(
                {
                    "month": 201400 + month,
                    "date": day,
                    "start time": starts,
                    "end time": ends,
                    "latitude": [None, 31.20, 31.22, 31.20, 31.22, 31.24],
                    "longitude": [None, 121.40, 121.42, 121.40, 121.42, 121.44],
                    "user id": [f"{value:032x}" for value in (1, 1, 2, 2, 3, 3)],
                }
            )
            frame.to_excel(raw_dir / name, index=False, engine="openpyxl")
            expected_parts.append(
                frame.rename(columns=lambda column: column.replace(" ", "_")).assign(
                    source_file=name
                )
            )

    execute_notebook("001_data_ingestion.ipynb", tmp_path)

    parquet_path = tmp_path / "data" / "interim" / "sessions.parquet"
    actual = pd.read_parquet(parquet_path)
    expected = pd.concat(expected_parts, ignore_index=True)
    keys = ["source_file", "start_time"]
    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    assert str(actual["start_time"].dtype) == "datetime64[ns]"
    assert actual["latitude"].isna().sum() == 12
    assert (actual["start_time"] == actual["end_time"]).sum() == 12
    assert not parquet_path.with_suffix(".tmp.parquet").exists()

    execute_notebook("002_eda.ipynb", tmp_path)
