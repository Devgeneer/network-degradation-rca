"""Единственный ограниченный эксперимент. Запуск из корня проекта через .venv."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import polars as pl
from catboost import CatBoostRegressor, Pool

from telecom_ml.config import load_common_config
from telecom_ml.tasks.downtime_baseline import (
    fit_baselines,
    predict_baselines,
    regression_metrics,
)
from telecom_ml.tasks.downtime_features import FEATURE_COLUMNS
from telecom_ml.tasks.downtime_model import (
    CAT_COLUMNS,
    KEY_COLUMNS,
    assemble_predictions,
    predict_remaining,
    prepare_features,
)
from telecom_ml.tasks.downtime_optimization import (
    configurations,
    confirmed_window,
    feature_frame,
    hybrid,
    keyed_predictions,
)


def checked_output(root: Path, output: Path) -> Path:
    """Только новая отдельная директория артефактов, без перезаписи v1/v2."""
    base = (root / "data/artifacts/downtime").resolve()
    destination = (
        (root / output).resolve() if not output.is_absolute() else output.resolve()
    )
    if destination.parent != base:
        raise ValueError(
            "Выход должен быть новой отдельной папкой внутри data/artifacts/downtime"
        )
    if destination.exists():
        raise FileExistsError("Выходная директория уже существует; выберите новое имя")
    return destination


def run(root: Path, output: Path) -> None:
    directory = checked_output(root, output)
    directory.mkdir(parents=True, exist_ok=False)
    state = directory / "protected_sha256.json"
    protected = (
        list((root / "src/telecom_ml/tasks").glob("downtime*.py"))
        + list((root / "tests").glob("test_downtime*.py"))
        + [root / "notebooks/008_downtime_prediction.ipynb"]
        + list((root / "data/artifacts/downtime").glob("*"))
    )
    protected = [
        p
        for p in protected
        if p.is_file()
        and p.name not in ["downtime_optimization.py", "test_downtime_optimization.py"]
    ]
    if state.exists():
        raise RuntimeError(
            "Эксперимент уже запускался: повторный запуск не перезаписывает результаты"
        )
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in protected
    }
    state.write_text(json.dumps(hashes, indent=2), encoding="utf-8")

    def save_json(name: str, obj: Any) -> None:
        path = directory / name
        if path.exists():
            raise RuntimeError(f"Конфликт артефакта: {name}")
        path.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    cfg = load_common_config(root / "configs/params.yaml")
    sep = cfg.splits.train_end.replace(month=9)
    july = cfg.splits.train_start.replace(month=7)
    train_path = root / "data/artifacts/downtime/train_prediction_samples.parquet"
    columns = [
        *list(FEATURE_COLUMNS),
        "episode_id",
        "prediction_time",
        "target_available_time",
        "remaining_duration_min",
        "regression_target_known",
        "split",
    ]
    raw = pl.scan_parquet(train_path)
    inner_train_lazy = confirmed_window(raw, july, sep)
    assert isinstance(inner_train_lazy, pl.LazyFrame)
    inner_train = inner_train_lazy.select(columns).collect()
    inner_val_lazy = confirmed_window(raw, sep, cfg.splits.train_end)
    assert isinstance(inner_val_lazy, pl.LazyFrame)
    inner_val = inner_val_lazy.select(columns).collect()
    if inner_train.is_empty() or inner_val.is_empty():
        raise ValueError("Нет известных целей внутреннего сплита")
    assert inner_train.filter(pl.col("target_available_time") > sep).is_empty()
    assert inner_val.filter(
        pl.col("target_available_time") > cfg.splits.train_end
    ).is_empty()
    date_only = (
        raw.filter(
            (pl.col("prediction_time") >= july) & (pl.col("prediction_time") < sep)
        )
        .select(pl.len())
        .collect()
        .item()
    )
    save_json(
        "inner_split.json",
        {
            "inner_train": inner_train.height,
            "inner_validation": inner_val.height,
            "prediction_date_only_rows": date_only,
            "rejected_unknown_or_late": date_only - inner_train.height,
            "inner_train_end_inclusive": sep.isoformat(),
            "inner_validation_end_inclusive": cfg.splits.train_end.isoformat(),
        },
    )
    print(
        "INNER SPLIT:",
        inner_train.height,
        inner_val.height,
        "rejected unknown/late:",
        date_only - inner_train.height,
        flush=True,
    )
    inner_statistics = fit_baselines(inner_train)
    inner_statistics.write_parquet(directory / "inner_baseline_statistics.parquet")
    inner_b2 = predict_baselines(feature_frame(inner_val), inner_statistics)[
        "B2"
    ].to_numpy()
    assert np.isfinite(inner_b2).all()
    train_pool = Pool(
        prepare_features(feature_frame(inner_train)),
        label=inner_train["remaining_duration_min"].to_numpy(),
        cat_features=list(CAT_COLUMNS),
    )
    val_pool = Pool(
        prepare_features(feature_frame(inner_val)),
        label=inner_val["remaining_duration_min"].to_numpy(),
        cat_features=list(CAT_COLUMNS),
    )
    summaries: list[dict[str, Any]] = []
    predictions: dict[str, Any] = {}
    fitted_info: dict[str, Any] = {}
    for name, params in configurations(cfg.seed).items():
        print("CONFIGURATION:", name, params, flush=True)
        model = CatBoostRegressor(**params)
        started = perf_counter()
        model.fit(train_pool, eval_set=val_pool, use_best_model=True, verbose=100)
        seconds = perf_counter() - started
        values = np.maximum(np.asarray(model.predict(val_pool), dtype=float), 0)
        predictions[name] = values
        scored = inner_val.select(
            "episode_id", "remaining_duration_min", "elapsed_min", "station_group"
        ).with_columns(pl.Series("p", values))
        metrics: dict[str, Any] = regression_metrics(scored, "p")
        row = {
            "name": name,
            "alpha": 1.0,
            "trees": model.tree_count_,
            "best_iteration": model.get_best_iteration(),
            "seconds": seconds,
            **metrics,
            "mae_30": regression_metrics(
                scored.filter(pl.col("elapsed_min") == 30), "p"
            )["mae"],
        }
        summaries.append(row)
        fitted_info[name] = {
            "params": params,
            "trees": model.tree_count_,
            "history": model.get_evals_result(),
        }
        model.save_model(str(directory / f"inner_{name}.cbm"))
        save_json(f"inner_{name}.json", row)
        print("RESULT:", row, flush=True)
        del model
        gc.collect()
    best = min(summaries, key=lambda r: r["mae"])
    best_name = best["name"]
    for alpha in [0.25, 0.5, 0.75]:
        values = hybrid(predictions[best_name], inner_b2, alpha)
        scored = inner_val.select(
            "episode_id", "remaining_duration_min", "elapsed_min", "station_group"
        ).with_columns(pl.Series("p", values))
        row = {
            "name": best_name,
            "alpha": alpha,
            "trees": best["trees"],
            "best_iteration": best["best_iteration"],
            "seconds": 0.0,
            **regression_metrics(scored, "p"),
            "mae_30": regression_metrics(
                scored.filter(pl.col("elapsed_min") == 30), "p"
            )["mae"],
        }
        summaries.append(row)
        print("HYBRID:", row, flush=True)
    save_json("inner_results.json", summaries)
    selected = min(
        [r for r in summaries if r["name"] == best_name],
        key=lambda r: (r["mae"], -r["alpha"]),
    )
    selected_params = fitted_info[best_name]["params"].copy()
    selected_params.pop("early_stopping_rounds")
    selected_params["iterations"] = int(selected["trees"])
    # Решение фиксируется ДО чтения октябрьских прогнозов/целей.
    selection = {
        "inner_selection": selected,
        "refit_params": selected_params,
        "alpha": selected["alpha"],
        "integration_prediction": "predicted_remaining_min",
        "raw_catboost_prediction": "candidate_catboost_remaining_min",
        "selection_criterion": "September object MAE; alpha tie prefers pure CatBoost",
        "outer_validation_used_for_fit_or_selection": False,
    }
    save_json("selected_candidate.json", selection)
    slice_rows: list[dict[str, Any]] = []
    for r in summaries:
        values = (
            predictions[r["name"]]
            if r["alpha"] == 1
            else hybrid(predictions[r["name"]], inner_b2, r["alpha"])
        )
        scored = inner_val.select(
            "episode_id", "remaining_duration_min", "station_group"
        ).with_columns(pl.Series("p", values))
        for key, f in scored.partition_by("station_group", as_dict=True).items():
            slice_rows.append(
                {
                    "name": r["name"],
                    "alpha": r["alpha"],
                    "group": key[0],
                    **regression_metrics(f, "p"),
                }
            )
    save_json("inner_group_metrics.json", slice_rows)
    del train_pool, val_pool, inner_train, inner_val, inner_statistics, predictions
    gc.collect()
    full = (
        raw.filter(
            pl.col("regression_target_known")
            & pl.col("remaining_duration_min").is_not_null()
        )
        .select(*FEATURE_COLUMNS, "remaining_duration_min")
        .collect()
    )
    full_pool = Pool(
        prepare_features(feature_frame(full)),
        label=full["remaining_duration_min"].to_numpy(),
        cat_features=list(CAT_COLUMNS),
    )
    candidate = CatBoostRegressor(**selected_params)
    started = perf_counter()
    candidate.fit(full_pool, use_best_model=False, verbose=100)
    refit_seconds = perf_counter() - started
    candidate.save_model(str(directory / "candidate_remaining_duration.cbm"))
    save_json(
        "refit_metadata.json",
        {
            "rows": full.height,
            "trees": candidate.tree_count_,
            "seconds": refit_seconds,
            "params": selected_params,
        },
    )
    del full_pool, full
    gc.collect()
    # Единственное итоговое обращение к внешней Validation после фиксации кандидата.
    validation = pl.read_parquet(
        root / "data/artifacts/downtime/val_prediction_samples.parquet"
    )
    baselines = pl.read_parquet(
        root / "data/artifacts/downtime/val_baseline_predictions.parquet"
    )
    v1 = pl.read_parquet(root / "data/artifacts/downtime/val_model_predictions.parquet")
    raw_values = predict_remaining(candidate, feature_frame(validation))
    b2_keyed = validation.select(KEY_COLUMNS).join(
        baselines.select(*KEY_COLUMNS, "B2"),
        on=list(KEY_COLUMNS),
        validate="1:1",
        maintain_order="left",
    )
    values = hybrid(raw_values, b2_keyed["B2"].to_numpy(), selected["alpha"])
    out = assemble_predictions(
        validation,
        baselines,
        keyed_predictions(validation, values),
        cfg.splits.blackout_start,
        cfg.splits.blackout_end,
    )
    raw_predictions = keyed_predictions(validation, raw_values).rename(
        {"predicted_remaining_min": "candidate_catboost_remaining_min"}
    )
    out = out.join(
        raw_predictions, on=list(KEY_COLUMNS), validate="1:1", maintain_order="left"
    ).with_columns(pl.lit(selected["alpha"]).alias("candidate_alpha"))
    out.write_parquet(directory / "val_model_predictions_v2.parquet")
    compare = out.join(
        v1.select(*KEY_COLUMNS, pl.col("predicted_remaining_min").alias("v1")),
        on=list(KEY_COLUMNS),
        validate="1:1",
        maintain_order="left",
    )
    assert compare.height == v1.height
    assert compare["v1"].null_count() == 0
    comparison: list[dict[str, Any]] = []
    for subset, f in [
        ("all", compare),
        ("clean", compare.filter(~pl.col("evaluation_affected"))),
        ("affected", compare.filter(pl.col("evaluation_affected"))),
    ]:
        for method in ["v1", "predicted_remaining_min"]:
            comparison.append(
                {"subset": subset, "method": method, **regression_metrics(f, method)}
            )
    save_json("outer_comparison.json", comparison)
    slice_rows = []
    for dimension in ["station_group", "elapsed_min"]:
        for key, f in compare.partition_by(dimension, as_dict=True).items():
            for method in ["v1", "predicted_remaining_min"]:
                slice_rows.append(
                    {
                        "dimension": dimension,
                        "value": str(key[0]),
                        "method": method,
                        **regression_metrics(f, method),
                    }
                )
    save_json("outer_slice_metrics.json", slice_rows)
    for path, h in hashes.items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == h, path
    save_json(
        "completion.json",
        {
            "v1_unchanged": True,
            "output_rows": out.height,
            "output_columns": out.columns,
            "unknown_targets": out["remaining_duration_min"].null_count(),
            "new_configurations_after_outer_evaluation": 0,
        },
    )
    print("FROZEN SELECTION:", selection, flush=True)
    print("OUTER COMPARISON:", comparison, flush=True)
    print("DONE; v1 protected hashes unchanged", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Ограниченная оптимизация CatBoost: пять конфигураций и три гибрида, "
            "без замены v1"
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Новая папка непосредственно внутри data/artifacts/downtime/",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run(root, args.output_dir)


if __name__ == "__main__":
    main()
