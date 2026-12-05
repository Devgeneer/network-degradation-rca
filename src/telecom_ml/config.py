import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import yaml

type SplitName = Literal["train", "val", "test"]


def _validate_naive_datetimes(values: tuple[datetime, ...]) -> None:
    for value in values:
        if value.tzinfo is not None:
            raise ValueError("Времена в конфигурации должны быть без часового пояса")


@dataclass(frozen=True)
class SplitsConfig:
    train_start: datetime
    train_end: datetime
    val_end: datetime
    test_end: datetime
    blackout_start: datetime
    blackout_end: datetime
    right_censor_start: datetime = datetime(2014, 11, 30, 21, 0, 0)

    def __post_init__(self) -> None:
        _validate_naive_datetimes(
            (
                self.train_start,
                self.train_end,
                self.val_end,
                self.test_end,
                self.blackout_start,
                self.blackout_end,
                self.right_censor_start,
            )
        )
        if not (self.train_start < self.train_end < self.val_end < self.test_end):
            raise ValueError(
                "Границы сплитов должны строго возрастать: "
                "train_start < train_end < val_end < test_end"
            )
        if self.blackout_start >= self.blackout_end:
            raise ValueError("blackout_start должен предшествовать blackout_end")
        if not (self.val_end <= self.right_censor_start < self.test_end):
            raise ValueError(
                "right_censor_start должен лежать внутри тестового сплита: "
                "val_end <= right_censor_start < test_end"
            )

    def train_expr(self, time_col: str = "start_time") -> pl.Expr:
        return make_train_mask(self, time_col)

    def val_expr(
        self, time_col: str = "start_time", *, exclude_blackout: bool = True
    ) -> pl.Expr:
        return make_val_mask(self, time_col, exclude_blackout=exclude_blackout)

    def test_expr(
        self, time_col: str = "start_time", *, exclude_right_censored: bool = False
    ) -> pl.Expr:
        return make_test_mask(
            self, time_col, exclude_right_censored=exclude_right_censored
        )

    def blackout_expr(self, time_col: str = "start_time") -> pl.Expr:
        return make_blackout_mask(self, time_col)

    def not_blackout_expr(self, time_col: str = "start_time") -> pl.Expr:
        return make_not_blackout_mask(self, time_col)

    def right_censored_expr(self, time_col: str = "start_time") -> pl.Expr:
        return make_right_censored_mask(self, time_col)

    def filter_split[FrameT: (pl.DataFrame, pl.LazyFrame)](
        self,
        frame: FrameT,
        split: SplitName,
        time_col: str = "start_time",
        *,
        exclude_blackout: bool = True,
        exclude_right_censored: bool = False,
    ) -> FrameT:
        return filter_split(
            frame,
            self,
            split,
            time_col=time_col,
            exclude_blackout=exclude_blackout,
            exclude_right_censored=exclude_right_censored,
        )


@dataclass(frozen=True)
class CommonConfig:
    seed: int
    splits: SplitsConfig
    artifacts_dir: Path
    reports_dir: Path

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed должен быть неотрицательным целым числом")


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
    right_censor_start: datetime = datetime(2014, 11, 30, 21, 0, 0)

    def __post_init__(self) -> None:
        if self.expected_files <= 0:
            raise ValueError("expected_files должен быть положительным")
        _validate_naive_datetimes(
            (
                self.data_start,
                self.train_end,
                self.blackout_start,
                self.blackout_end,
                self.right_censor_start,
            )
        )
        if self.data_start >= self.train_end:
            raise ValueError("data_start должен предшествовать train_end")
        if self.train_end >= self.right_censor_start:
            raise ValueError("train_end должен предшествовать right_censor_start")
        if self.blackout_start >= self.blackout_end:
            raise ValueError("blackout_start должен предшествовать blackout_end")
        for name, bounds, limits in (
            ("latitude", self.latitude_bounds, (-90, 90)),
            ("longitude", self.longitude_bounds, (-180, 180)),
        ):
            if not (limits[0] <= bounds[0] < bounds[1] <= limits[1]):
                raise ValueError(f"Некорректные границы {name}: {bounds}")


def make_blackout_mask(splits: SplitsConfig, time_col: str = "start_time") -> pl.Expr:
    col = pl.col(time_col)
    return (col >= splits.blackout_start) & (col < splits.blackout_end)


def make_not_blackout_mask(
    splits: SplitsConfig, time_col: str = "start_time"
) -> pl.Expr:
    return ~make_blackout_mask(splits, time_col)


def make_train_mask(splits: SplitsConfig, time_col: str = "start_time") -> pl.Expr:
    col = pl.col(time_col)
    return (col >= splits.train_start) & (col < splits.train_end)


def make_val_mask(
    splits: SplitsConfig,
    time_col: str = "start_time",
    *,
    exclude_blackout: bool = True,
) -> pl.Expr:
    col = pl.col(time_col)
    mask = (col >= splits.train_end) & (col < splits.val_end)
    if exclude_blackout:
        mask = mask & make_not_blackout_mask(splits, time_col)
    return mask


def make_right_censored_mask(
    splits: SplitsConfig, time_col: str = "start_time"
) -> pl.Expr:
    col = pl.col(time_col)
    return (col >= splits.right_censor_start) & (col < splits.test_end)


def make_test_mask(
    splits: SplitsConfig,
    time_col: str = "start_time",
    *,
    exclude_right_censored: bool = False,
) -> pl.Expr:
    col = pl.col(time_col)
    end_bound = splits.right_censor_start if exclude_right_censored else splits.test_end
    return (col >= splits.val_end) & (col < end_bound)


def split_label_expr(splits: SplitsConfig, time_col: str = "start_time") -> pl.Expr:
    return (
        pl.when(make_train_mask(splits, time_col))
        .then(pl.lit("train"))
        .when(make_val_mask(splits, time_col, exclude_blackout=False))
        .then(pl.lit("val"))
        .when(make_test_mask(splits, time_col))
        .then(pl.lit("test"))
        .otherwise(None)
    )


def filter_split[FrameT: (pl.DataFrame, pl.LazyFrame)](
    frame: FrameT,
    splits: SplitsConfig,
    split: SplitName,
    time_col: str = "start_time",
    *,
    exclude_blackout: bool = True,
    exclude_right_censored: bool = False,
) -> FrameT:
    if split == "train":
        return frame.filter(make_train_mask(splits, time_col))
    if split == "val":
        return frame.filter(
            make_val_mask(splits, time_col, exclude_blackout=exclude_blackout)
        )
    if split == "test":
        return frame.filter(
            make_test_mask(
                splits, time_col, exclude_right_censored=exclude_right_censored
            )
        )
    raise ValueError(
        f"Неизвестный сплит {split!r}: ожидается 'train', 'val' или 'test'"
    )


def set_global_seed(seed: int = 42) -> None:
    if isinstance(seed, bool) or seed < 0:
        raise ValueError("seed должен быть неотрицательным целым числом")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_common_config(path: Path = Path("configs/params.yaml")) -> CommonConfig:
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("common"), dict):
        raise ValueError(f"В {path} отсутствует раздел common")
    values: dict[str, Any] = document["common"]
    try:
        raw_splits = values["splits"]
        if not isinstance(raw_splits, dict):
            raise TypeError("splits должен быть словарём")
        raw_seed = values["seed"]
        if isinstance(raw_seed, bool):
            raise TypeError("seed не должен быть bool")
        raw_censor = raw_splits.get("right_censor_start", "2014-11-30T21:00:00")
        splits = SplitsConfig(
            train_start=datetime.fromisoformat(raw_splits["train_start"]),
            train_end=datetime.fromisoformat(raw_splits["train_end"]),
            val_end=datetime.fromisoformat(raw_splits["val_end"]),
            test_end=datetime.fromisoformat(raw_splits["test_end"]),
            blackout_start=datetime.fromisoformat(raw_splits["blackout_start"]),
            blackout_end=datetime.fromisoformat(raw_splits["blackout_end"]),
            right_censor_start=datetime.fromisoformat(raw_censor),
        )
        return CommonConfig(
            seed=int(raw_seed),
            splits=splits,
            artifacts_dir=Path(values["artifacts_dir"]),
            reports_dir=Path(values["reports_dir"]),
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Некорректная конфигурация common в {path}: {exc}") from exc


def load_config(path: Path) -> ETLConfig:
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(document.get("etl"), dict):
        raise ValueError(f"В {path} отсутствует раздел etl")
    values: dict[str, Any] = document["etl"]
    try:
        bounds = values["shanghai_bounds"]
        raw_censor = values.get("right_censor_start", "2014-11-30T21:00:00")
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
            right_censor_start=datetime.fromisoformat(raw_censor),
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Некорректная конфигурация ETL в {path}: {exc}") from exc
