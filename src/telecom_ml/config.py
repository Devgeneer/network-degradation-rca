from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ETLConfig:
    raw_dir: Path
    processed_dir: Path
    report_path: Path
    expected_files: int
    data_start: datetime
    train_end: datetime
    blackout_start: datetime
    blackout_end: datetime
    latitude_bounds: tuple[float, float]
    longitude_bounds: tuple[float, float]

    def __post_init__(self) -> None:
        if self.expected_files <= 0:
            raise ValueError("expected_files должен быть положительным")
        for value in (
            self.data_start,
            self.train_end,
            self.blackout_start,
            self.blackout_end,
        ):
            if value.tzinfo is not None:
                raise ValueError(
                    "Времена в конфигурации должны быть без часового пояса"
                )
        if self.data_start >= self.train_end:
            raise ValueError("data_start должен предшествовать train_end")
        if self.blackout_start >= self.blackout_end:
            raise ValueError("blackout_start должен предшествовать blackout_end")
        for name, bounds, limits in (
            ("latitude", self.latitude_bounds, (-90, 90)),
            ("longitude", self.longitude_bounds, (-180, 180)),
        ):
            if not (limits[0] <= bounds[0] < bounds[1] <= limits[1]):
                raise ValueError(f"Некорректные границы {name}: {bounds}")


def load_config(path: Path) -> ETLConfig:
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("etl"), dict):
        raise ValueError(f"В {path} отсутствует раздел etl")
    values: dict[str, Any] = document["etl"]
    try:
        bounds = values["shanghai_bounds"]
        return ETLConfig(
            raw_dir=Path(values["raw_dir"]),
            processed_dir=Path(values["processed_dir"]),
            report_path=Path(values["report_path"]),
            expected_files=int(values["expected_files"]),
            data_start=datetime.fromisoformat(values["data_start"]),
            train_end=datetime.fromisoformat(values["train_end"]),
            blackout_start=datetime.fromisoformat(values["blackout_start"]),
            blackout_end=datetime.fromisoformat(values["blackout_end"]),
            latitude_bounds=(
                float(bounds["latitude"][0]),
                float(bounds["latitude"][1]),
            ),
            longitude_bounds=(
                float(bounds["longitude"][0]),
                float(bounds["longitude"][1]),
            ),
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Некорректная конфигурация ETL в {path}: {exc}") from exc
