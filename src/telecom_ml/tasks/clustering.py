"""Поведенческая кластеризация пользователей мобильной сети."""

import argparse
import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml
from hdbscan import HDBSCAN, approximate_predict
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from telecom_ml.config import (
    SplitsConfig,
    filter_split,
    load_common_config,
    set_global_seed,
)
from telecom_ml.tracking import save_metrics

LOGGER = logging.getLogger(__name__)
EARTH_RADIUS_KM = 6371.0088

FEATURE_COLUMNS: tuple[str, ...] = (
    "top1_station_share",
    "top2_station_share",
    "norm_station_entropy",
    "stations_per_active_day",
    "radius_of_gyration_km",
    "handover_rate",
    "median_handover_km",
    "night_share",
    "morning_share",
    "evening_share",
    "weekend_share",
    "sessions_per_active_day",
    "median_duration_sec",
)
LOG_TRANSFORM_COLUMNS: frozenset[str] = frozenset(
    {
        "stations_per_active_day",
        "radius_of_gyration_km",
        "median_handover_km",
        "sessions_per_active_day",
        "median_duration_sec",
    }
)
EPISODIC_CLUSTER_ID = -1
EPISODIC_SEGMENT_NAME = "Эпизодические и малоактивные"
DENSITY_NOISE_CLUSTER_ID = -2
DENSITY_NOISE_SEGMENT_NAME = "Нетипичные активные профили (выбросы плотности)"

USER_FEATURE_SCHEMA: dict[str, pl.DataType] = {
    "user_id": pl.String(),
    "n_sessions": pl.UInt32(),
    "known_sessions": pl.UInt32(),
    "active_days": pl.UInt32(),
    "unique_stations": pl.UInt32(),
    "primary_station_id": pl.Int32(),
    "primary_lat": pl.Float64(),
    "primary_lon": pl.Float64(),
    "unknown_station_share": pl.Float64(),
    "day_share": pl.Float64(),
    **dict.fromkeys(FEATURE_COLUMNS, pl.Float64()),
}


@dataclass(frozen=True)
class ClusteringConfig:
    sessions_path: Path
    stations_path: Path
    output_dir: Path
    metrics_path: Path
    figures_dir: Path
    min_train_sessions: int
    min_known_sessions: int
    min_eval_sessions: int
    winsor_lower_quantile: float
    winsor_upper_quantile: float
    pca_variance: float
    candidate_k: tuple[int, ...]
    hdbscan_min_cluster_sizes: tuple[int, ...]
    min_cluster_share: float
    max_cluster_share: float

    def __post_init__(self) -> None:
        if self.min_train_sessions < 1 or self.min_known_sessions < 1:
            raise ValueError("Пороги числа сессий должны быть положительными")
        if self.min_eval_sessions < 1:
            raise ValueError("min_eval_sessions должен быть положительным")
        if not (0.0 <= self.winsor_lower_quantile < self.winsor_upper_quantile <= 1.0):
            raise ValueError("Некорректные квантили винзоризации")
        if not (0.5 <= self.pca_variance <= 1.0):
            raise ValueError("pca_variance должен лежать в [0.5, 1.0]")
        if not self.candidate_k or any(k < 2 for k in self.candidate_k):
            raise ValueError("candidate_k должен содержать целые числа >= 2")
        if not self.hdbscan_min_cluster_sizes or any(
            m < 2 for m in self.hdbscan_min_cluster_sizes
        ):
            raise ValueError(
                "hdbscan_min_cluster_sizes должен содержать целые числа >= 2"
            )
        if not (0.0 < self.min_cluster_share < self.max_cluster_share <= 1.0):
            raise ValueError("Некорректные границы долей кластеров")


@dataclass(frozen=True)
class FittedPreprocessor:
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    scaler: StandardScaler
    pca: PCA

    def transform(self, features: pl.DataFrame) -> np.ndarray:
        raw = _raw_feature_matrix(features)
        clipped = np.clip(raw, self.lower_bounds, self.upper_bounds)
        scaled = self.scaler.transform(clipped)
        return np.asarray(self.pca.transform(scaled), dtype=np.float64)


def load_clustering_config(
    path: Path = Path("configs/params.yaml"),
    *,
    root: Path | None = None,
) -> ClusteringConfig:
    with path.open(encoding="utf-8") as file:
        document = yaml.safe_load(file)
    if not isinstance(document, dict) or not isinstance(
        document.get("clustering"), dict
    ):
        raise ValueError(f"В {path} отсутствует раздел clustering")
    values: dict[str, Any] = document["clustering"]

    def _resolve(raw: str) -> Path:
        p = Path(raw)
        return (root / p) if root is not None and not p.is_absolute() else p

    try:
        return ClusteringConfig(
            sessions_path=_resolve(values["sessions_path"]),
            stations_path=_resolve(values["stations_path"]),
            output_dir=_resolve(values["output_dir"]),
            metrics_path=_resolve(values["metrics_path"]),
            figures_dir=_resolve(values["figures_dir"]),
            min_train_sessions=int(values["min_train_sessions"]),
            min_known_sessions=int(values["min_known_sessions"]),
            min_eval_sessions=int(values["min_eval_sessions"]),
            winsor_lower_quantile=float(values["winsor_lower_quantile"]),
            winsor_upper_quantile=float(values["winsor_upper_quantile"]),
            pca_variance=float(values["pca_variance"]),
            candidate_k=tuple(int(k) for k in values["candidate_k"]),
            hdbscan_min_cluster_sizes=tuple(
                int(m) for m in values["hdbscan_min_cluster_sizes"]
            ),
            min_cluster_share=float(values["min_cluster_share"]),
            max_cluster_share=float(values["max_cluster_share"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Некорректная конфигурация clustering в {path}: {exc}"
        ) from exc


def _haversine_expr(
    lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr
) -> pl.Expr:
    lat1_rad = lat1.radians()
    lat2_rad = lat2.radians()
    dlat = (lat2 - lat1).radians()
    dlon = (lon2 - lon1).radians()
    a = (dlat / 2.0).sin().pow(2) + lat1_rad.cos() * lat2_rad.cos() * (
        dlon / 2.0
    ).sin().pow(2)
    return 2.0 * EARTH_RADIUS_KM * a.clip(0.0, 1.0).sqrt().arcsin()


def _effective_stations(stations: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    lf = stations.lazy()
    schema_names = set(lf.collect_schema().names())
    has_imputed = "imputed_lat" in schema_names and "imputed_lon" in schema_names
    eff_lat = (
        pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("latitude"))
        .otherwise(pl.col("imputed_lat"))
        if has_imputed
        else pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("latitude"))
        .otherwise(None)
    )
    eff_lon = (
        pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("longitude"))
        .otherwise(pl.col("imputed_lon"))
        if has_imputed
        else pl.when(pl.col("is_valid_shanghai_coord"))
        .then(pl.col("longitude"))
        .otherwise(None)
    )
    return lf.select(
        pl.col("station_id").cast(pl.Int32),
        eff_lat.alias("eff_lat"),
        eff_lon.alias("eff_lon"),
    )


def extract_user_features(
    sessions: pl.DataFrame | pl.LazyFrame,
    stations: pl.DataFrame | pl.LazyFrame,
    *,
    cutoff_time: datetime | None = None,
) -> pl.DataFrame:
    """Извлекает деконфаундированные по объёму поведенческие признаки абонентов."""
    st_coords = _effective_stations(stations)
    lf = sessions.lazy().select(
        "user_id", "start_time", "end_time", "duration_sec", "station_id"
    )
    if cutoff_time is not None:
        lf = lf.filter(pl.col("start_time") < cutoff_time)
    enriched = (
        lf.join(st_coords, on="station_id", how="left")
        .with_columns(
            pl.col("start_time").dt.date().alias("day"),
            pl.col("start_time").dt.hour().alias("hour"),
            (pl.col("start_time").dt.weekday() >= 6).alias("is_weekend"),
        )
        .collect()
    )
    if enriched.is_empty():
        return pl.DataFrame(schema=USER_FEATURE_SCHEMA)

    if cutoff_time is not None:
        clipped_dur = (
            (pl.lit(cutoff_time) - pl.col("start_time"))
            .dt.total_seconds()
            .clip(lower_bound=0)
            .cast(pl.Float64)
        )
        completed_med = (
            pl.col("duration_sec")
            .filter(pl.col("end_time") <= cutoff_time)
            .median()
            .cast(pl.Float64)
        )
        median_dur_expr = pl.coalesce([completed_med, clipped_dur.median()]).alias(
            "median_duration_sec"
        )
    else:
        median_dur_expr = (
            pl.col("duration_sec")
            .median()
            .cast(pl.Float64)
            .alias("median_duration_sec")
        )

    base = (
        enriched.group_by("user_id")
        .agg(
            pl.len().cast(pl.UInt32).alias("n_sessions"),
            (pl.col("station_id") >= 0).sum().cast(pl.UInt32).alias("known_sessions"),
            pl.col("day").n_unique().cast(pl.UInt32).alias("active_days"),
            (pl.col("station_id") == -1).mean().alias("unknown_station_share"),
            pl.col("hour").is_between(0, 5).mean().alias("night_share"),
            pl.col("hour").is_between(6, 11).mean().alias("morning_share"),
            pl.col("hour").is_between(12, 17).mean().alias("day_share"),
            pl.col("hour").is_between(18, 23).mean().alias("evening_share"),
            pl.col("is_weekend").mean().alias("weekend_share"),
            median_dur_expr,
        )
        .with_columns(
            (
                pl.col("n_sessions").cast(pl.Float64)
                / pl.col("active_days").cast(pl.Float64)
            ).alias("sessions_per_active_day")
        )
    )

    known = enriched.filter(
        (pl.col("station_id") >= 0)
        & pl.col("eff_lat").is_not_null()
        & pl.col("eff_lon").is_not_null()
    )
    daily_stations = (
        enriched.group_by("user_id", "day")
        .agg(
            pl.col("station_id")
            .filter(
                (pl.col("station_id") >= 0)
                & pl.col("eff_lat").is_not_null()
                & pl.col("eff_lon").is_not_null()
            )
            .n_unique()
            .alias("stations_per_active_day")
        )
        .group_by("user_id")
        .agg(pl.col("stations_per_active_day").mean())
    )
    st_counts = known.group_by("user_id", "station_id", "eff_lat", "eff_lon").len()
    st_totals = st_counts.group_by("user_id").agg(
        pl.col("len").sum().alias("valid_geo_sessions"),
        pl.col("station_id").n_unique().cast(pl.UInt32).alias("unique_stations"),
    )
    st_probs = (
        st_counts.join(st_totals, on="user_id")
        .with_columns(
            (
                pl.col("len").cast(pl.Float64)
                / pl.col("valid_geo_sessions").cast(pl.Float64)
            ).alias("prob")
        )
        .sort(
            ["user_id", "prob", "station_id"],
            descending=[False, True, False],
        )
    )
    spatial = (
        st_probs.group_by("user_id", maintain_order=True)
        .agg(
            pl.col("station_id").first().cast(pl.Int32).alias("primary_station_id"),
            pl.col("eff_lat").first().alias("primary_lat"),
            pl.col("eff_lon").first().alias("primary_lon"),
            pl.col("prob").first().alias("top1_station_share"),
            pl.col("prob").head(2).sum().alias("top2_station_share"),
            (-pl.col("prob") * pl.col("prob").log()).sum().alias("raw_entropy"),
            pl.col("unique_stations").first().alias("unique_stations"),
        )
        .with_columns(
            pl.when(pl.col("unique_stations") > 1)
            .then(
                (
                    pl.col("raw_entropy")
                    / pl.col("unique_stations").cast(pl.Float64).log()
                ).clip(0.0, 1.0)
            )
            .otherwise(0.0)
            .alias("norm_station_entropy")
        )
        .drop("raw_entropy")
    )

    centers = known.group_by("user_id").agg(
        pl.col("eff_lat").mean().alias("center_lat"),
        pl.col("eff_lon").mean().alias("center_lon"),
    )
    rog = (
        known.join(centers, on="user_id")
        .with_columns(
            _haversine_expr(
                pl.col("eff_lat"),
                pl.col("eff_lon"),
                pl.col("center_lat"),
                pl.col("center_lon"),
            )
            .pow(2)
            .alias("dist_sq")
        )
        .group_by("user_id")
        .agg(pl.col("dist_sq").mean().sqrt().alias("radius_of_gyration_km"))
    )

    # Схлопываем синхронные старты без end_time; неоднозначные мульти-БС = -1.
    collapsed = (
        enriched.group_by("user_id", "start_time")
        .agg(
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("station_id").first())
            .otherwise(pl.lit(-1, dtype=pl.Int32))
            .alias("station_id"),
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("eff_lat").first())
            .otherwise(None)
            .alias("eff_lat"),
            pl.when(pl.col("station_id").n_unique() == 1)
            .then(pl.col("eff_lon").first())
            .otherwise(None)
            .alias("eff_lon"),
        )
        .sort("user_id", "start_time")
    )
    transitions = (
        collapsed.with_columns(
            pl.col("station_id").shift(1).over("user_id").alias("prev_st"),
            pl.col("eff_lat").shift(1).over("user_id").alias("prev_lat"),
            pl.col("eff_lon").shift(1).over("user_id").alias("prev_lon"),
        )
        .filter(
            (pl.col("station_id") >= 0)
            & (pl.col("prev_st") >= 0)
            & pl.col("eff_lat").is_not_null()
            & pl.col("prev_lat").is_not_null()
        )
        .with_columns(
            (pl.col("station_id") != pl.col("prev_st")).alias("is_switch"),
            _haversine_expr(
                pl.col("prev_lat"),
                pl.col("prev_lon"),
                pl.col("eff_lat"),
                pl.col("eff_lon"),
            ).alias("step_km"),
        )
        .group_by("user_id")
        .agg(
            pl.col("is_switch").mean().alias("handover_rate"),
            pl.col("step_km")
            .filter(pl.col("is_switch"))
            .median()
            .fill_null(0.0)
            .alias("median_handover_km"),
        )
    )

    return (
        base.join(spatial, on="user_id", how="left")
        .join(rog, on="user_id", how="left")
        .join(transitions, on="user_id", how="left")
        .join(daily_stations, on="user_id", how="left")
        .with_columns(
            pl.col("unique_stations").fill_null(0).cast(pl.UInt32),
            pl.col("primary_station_id").fill_null(-1).cast(pl.Int32),
            pl.col("top1_station_share").fill_null(1.0),
            pl.col("top2_station_share").fill_null(1.0),
            pl.col("norm_station_entropy").fill_null(0.0),
            pl.when(pl.col("unique_stations").fill_null(0) > 1)
            .then(pl.col("radius_of_gyration_km").fill_null(0.0))
            .otherwise(0.0)
            .alias("radius_of_gyration_km"),
            pl.col("handover_rate").fill_null(0.0),
            pl.col("median_handover_km").fill_null(0.0),
        )
        .select(list(USER_FEATURE_SCHEMA.keys()))
        .sort("user_id")
    )


def _raw_feature_matrix(features: pl.DataFrame) -> np.ndarray:
    columns = []
    for name in FEATURE_COLUMNS:
        values = features[name].to_numpy().astype(np.float64)
        if name in LOG_TRANSFORM_COLUMNS:
            values = np.log1p(np.maximum(values, 0.0))
        columns.append(values)
    return np.column_stack(columns)


def fit_preprocessor(
    active_train: pl.DataFrame, config: ClusteringConfig, seed: int
) -> FittedPreprocessor:
    raw = _raw_feature_matrix(active_train)
    lower = np.quantile(raw, config.winsor_lower_quantile, axis=0)
    upper = np.quantile(raw, config.winsor_upper_quantile, axis=0)
    clipped = np.clip(raw, lower, upper)
    scaler = StandardScaler().fit(clipped)
    scaled = scaler.transform(clipped)
    n_comp: float | int = (
        min(len(active_train), raw.shape[1])
        if len(active_train) <= raw.shape[1]
        else config.pca_variance
    )
    pca = PCA(n_components=n_comp, random_state=seed).fit(scaled)
    return FittedPreprocessor(
        lower_bounds=lower, upper_bounds=upper, scaler=scaler, pca=pca
    )


def _nearest_centroid_predict(matrix: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    diffs = matrix[:, None, :] - centroids[None, :, :]
    dists = np.einsum("nkd,nkd->nk", diffs, diffs)
    return np.asarray(np.argmin(dists, axis=1), dtype=np.int32)


def _make_centroid_predictor(
    centroids: np.ndarray,
    label_ids: np.ndarray | None = None,
) -> Callable[[np.ndarray], np.ndarray]:
    def _predict(matrix: np.ndarray) -> np.ndarray:
        idx = _nearest_centroid_predict(matrix, centroids)
        if label_ids is not None:
            return np.asarray(label_ids[idx], dtype=np.int32)
        return idx

    return _predict


def _make_density_predictor(model: HDBSCAN) -> Callable[[np.ndarray], np.ndarray]:
    def predict(matrix: np.ndarray) -> np.ndarray:
        if not len(matrix) or not np.any(model.labels_ >= 0):
            return np.full(len(matrix), -1, dtype=np.int32)
        labels, _ = approximate_predict(model, matrix)
        return np.asarray(labels, dtype=np.int32)

    return predict


@dataclass(frozen=True)
class Stability:
    ari: float
    paired_users: int
    clustered_users: int

    @property
    def coverage(self) -> float:
        return self.clustered_users / self.paired_users if self.paired_users else 0.0


def _paired_stability(labels_a: np.ndarray, labels_b: np.ndarray) -> Stability:
    if len(labels_a) != len(labels_b):
        raise ValueError("Для ARI нужны метки одних и тех же пользователей")
    clustered = (labels_a >= 0) & (labels_b >= 0)
    a, b = labels_a[clustered], labels_b[clustered]
    if len(a) < 2 or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        LOGGER.warning(
            "ARI неинформативен: %d пар без шума, менее двух групп; записан 0",
            len(a),
        )
        ari = 0.0
    else:
        ari = float(adjusted_rand_score(a, b))
    return Stability(ari, len(labels_a), len(a))


def _volume_quartile_nmi(n_sessions: np.ndarray, labels: np.ndarray) -> float:
    mask = labels >= 0
    if int(mask.sum()) < 4 or len(set(labels[mask])) < 2:
        return 0.0
    quantiles = np.quantile(n_sessions[mask], [0.25, 0.5, 0.75])
    quartiles = np.digitize(n_sessions[mask], quantiles, right=True)
    return float(normalized_mutual_info_score(quartiles, labels[mask]))


def _canonicalize_labels(labels: np.ndarray, features: pl.DataFrame) -> np.ndarray:
    """Перенумеровывает кластеры 0..K-1 детерминированно по убыванию размера и ролям."""
    unique_ids = sorted(cid for cid in set(labels.tolist()) if cid >= 0)
    ranking = []
    for cid in unique_ids:
        mask = labels == cid
        count = int(mask.sum())
        med_rog = float(np.median(features["radius_of_gyration_km"].to_numpy()[mask]))
        med_top1 = float(np.median(features["top1_station_share"].to_numpy()[mask]))
        ranking.append((-count, -med_rog, med_top1, cid))
    ranking.sort()
    mapping = {old_id: new_id for new_id, (_, _, _, old_id) in enumerate(ranking)}
    out = np.full_like(labels, fill_value=DENSITY_NOISE_CLUSTER_ID, dtype=np.int32)
    for old_id, new_id in mapping.items():
        out[labels == old_id] = new_id
    return out


def assign_segment_names(
    profiles: pl.DataFrame,
) -> dict[int, tuple[str, str]]:
    """Присваивает кластерам уникальные бизнес-названия по их медианным центроидам."""
    active = profiles.filter(pl.col("cluster_id") >= 0)
    if active.is_empty():
        return {}

    rows = {int(r["cluster_id"]): r for r in active.to_dicts()}
    remaining = set(rows)
    result: dict[int, tuple[str, str]] = {}

    # 1. Ночные абоненты / стационарные модемы (если выражена доля ночи >= 25%)
    night_cid = max(remaining, key=lambda c: float(rows[c]["night_share"]))
    if float(rows[night_cid]["night_share"]) >= 0.25 and len(remaining) >= 3:
        result[night_cid] = (
            "Ночные стационарные абоненты",
            (
                "Пик трафика ночью (00:00–05:59) и жёсткая привязка "
                "к одной базовой станции"
            ),
        )
        remaining.remove(night_cid)

    # 2. Городские высокомобильные (максимальный радиус гирации и доля хэндоверов)
    if remaining:
        mob_cid = max(
            remaining,
            key=lambda c: (
                float(rows[c]["radius_of_gyration_km"]),
                float(rows[c]["handover_rate"]),
            ),
        )
        result[mob_cid] = (
            "Городские высокомобильные",
            (
                "Широкая география поездок по городу, частая смена БС "
                "и низкая концентрация на одной соте"
            ),
        )
        remaining.remove(mob_cid)

    # 3. Оседлые резиденты района (высокая доля главной БС и малый радиус)
    if remaining:
        home_cid = max(
            remaining,
            key=lambda c: (
                float(rows[c]["top1_station_share"]),
                -float(rows[c]["radius_of_gyration_km"]),
            ),
        )
        result[home_cid] = (
            "Оседлые резиденты района",
            (
                "Почти весь трафик сосредоточен на 1–2 домашних сотах "
                "при минимальном радиусе передвижений"
            ),
        )
        remaining.remove(home_cid)

    # 4. Оставшиеся маятниковые кластеры различаем по интенсивности и ритму дня
    if len(remaining) == 1:
        cid = next(iter(remaining))
        result[cid] = (
            "Маятниковые комьютеры (дом — работа)",
            (
                "Регулярные перемещения между 2–3 опорными локациями "
                "со средним радиусом поездок"
            ),
        )
    elif len(remaining) >= 2:
        ordered_rem = sorted(
            remaining,
            key=lambda c: float(rows[c]["sessions_per_active_day"]),
            reverse=True,
        )
        result[ordered_rem[0]] = (
            "Интенсивные комьютеры (дом — работа)",
            (
                "Двухполюсная география (дом/работа), длительные сессии "
                "и равномерная онлайн-активность весь день"
            ),
        )
        used_names = {name for name, _ in result.values()}
        for idx, extra_cid in enumerate(ordered_rem[1:], start=1):
            r = rows[extra_cid]
            morning_lbl = "Утренние деловые комьютеры"
            evening_lbl = "Вечерние и выходные горожане"
            if (
                morning_lbl not in used_names
                and float(r["morning_share"]) >= float(r["evening_share"]) + 0.08
            ):
                result[extra_cid] = (
                    morning_lbl,
                    (
                        "Деловой будничный ритм с утренним пиком, умеренным "
                        "числом сессий и выраженным спадом в выходные"
                    ),
                )
                used_names.add(morning_lbl)
            elif (
                evening_lbl not in used_names
                and float(r["evening_share"]) >= float(r["morning_share"]) + 0.05
            ):
                result[extra_cid] = (
                    evening_lbl,
                    (
                        "Пик активности вечером (18:00–23:59) и в выходные дни "
                        "при локальных поездках по району и городу"
                    ),
                )
                used_names.add(evening_lbl)
            else:
                fallback = f"Городские маятниковые абоненты ({idx})"
                result[extra_cid] = (
                    fallback,
                    (
                        "Регулярные городские перемещения между опорными сотами "
                        "с умеренной дневной активностью"
                    ),
                )
                used_names.add(fallback)
    return result


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    labels: np.ndarray
    predict: Callable[[np.ndarray], np.ndarray]
    bic: float | None = None


def evaluate_candidates(
    x_train: np.ndarray,
    n_sessions_train: np.ndarray,
    x_h1: np.ndarray,
    x_h2: np.ndarray,
    config: ClusteringConfig,
    seed: int,
) -> tuple[pl.DataFrame, Candidate]:
    records: list[dict[str, Any]] = []
    candidates: dict[str, Candidate] = {}
    n_samples = len(x_train)

    def record(candidate: Candidate) -> None:
        records.append(
            _score_candidate(candidate, x_train, n_sessions_train, x_h1, x_h2, config)
        )
        candidates[candidate.name] = candidate

    for k in config.candidate_k:
        if k >= n_samples:
            continue
        for prefix, model in (
            ("kmeans", KMeans(n_clusters=k, n_init=30, random_state=seed)),
            (
                "gmm",
                GaussianMixture(
                    n_components=k, covariance_type="full", n_init=5, random_state=seed
                ),
            ),
        ):
            labels = np.asarray(model.fit_predict(x_train), dtype=np.int32)
            record(
                Candidate(
                    f"{prefix}_k{k}",
                    type(model).__name__,
                    labels,
                    model.predict,
                    float(model.bic(x_train))
                    if isinstance(model, GaussianMixture)
                    else None,
                )
            )

        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(x_train)
        ward_labels = np.asarray(ward.labels_, dtype=np.int32)
        valid_ids = np.unique(ward_labels)
        centroids = np.vstack(
            [x_train[ward_labels == cid].mean(axis=0) for cid in valid_ids]
        )
        record(
            Candidate(
                f"ward_k{k}",
                "AgglomerativeWard",
                ward_labels,
                _make_centroid_predictor(centroids, valid_ids),
            )
        )

    for mcs in config.hdbscan_min_cluster_sizes:
        if mcs >= n_samples:
            continue
        # hdbscan не включает саму точку в min_samples, в отличие от sklearn.
        hdb = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=min(15, max(2, mcs // 4)) - 1,
            prediction_data=True,
        ).fit(x_train)
        record(
            Candidate(
                f"hdbscan_mcs{mcs}",
                "HDBSCAN",
                np.asarray(hdb.labels_, dtype=np.int32),
                _make_density_predictor(hdb),
            )
        )

    if not records:
        raise ValueError("Не удалось обучить ни одного кандидата кластеризации")

    comparison = pl.DataFrame(records).sort(
        ["is_eligible", "selection_score"], descending=[True, True], nulls_last=True
    )
    eligible = comparison.filter(pl.col("is_eligible"))
    if eligible.is_empty():
        raise ValueError(
            "Нет допустимых кандидатов кластеризации:\n"
            + str(
                comparison.select(
                    "candidate",
                    "n_clusters",
                    "noise_share",
                    "min_cluster_share",
                    "max_cluster_share",
                )
            )
        )
    return comparison, candidates[str(eligible["candidate"][0])]


def _score_candidate(
    candidate: Candidate,
    x_train: np.ndarray,
    n_sessions_train: np.ndarray,
    x_h1: np.ndarray,
    x_h2: np.ndarray,
    config: ClusteringConfig,
) -> dict[str, Any]:
    labels = candidate.labels
    non_noise = labels >= 0
    _, counts = np.unique(labels[non_noise], return_counts=True)
    n_clusters = len(counts)
    noise_share = float((~non_noise).mean())
    shares = counts / len(labels)
    min_share = float(shares.min()) if n_clusters else 0.0
    max_share = float(shares.max()) if n_clusters else 0.0
    valid_partition = (
        2 <= n_clusters < int(non_noise.sum())
        and len(np.unique(x_train[non_noise], axis=0)) >= n_clusters
    )
    sil: float | None = None
    dbi: float | None = None
    chi: float | None = None
    if valid_partition:
        sil = float(silhouette_score(x_train[non_noise], labels[non_noise]))
        dbi = float(davies_bouldin_score(x_train[non_noise], labels[non_noise]))
        chi = float(calinski_harabasz_score(x_train[non_noise], labels[non_noise]))

    stability = _paired_stability(
        candidate.predict(x_h1) if len(x_h1) else np.array([], dtype=np.int32),
        candidate.predict(x_h2) if len(x_h2) else np.array([], dtype=np.int32),
    )
    vol_nmi = _volume_quartile_nmi(n_sessions_train, labels)
    min_k_target = min(4, max(config.candidate_k))
    eligible = (
        valid_partition
        and n_clusters >= min_k_target
        and noise_share <= 0.15
        and min_share >= config.min_cluster_share
        and max_share <= config.max_cluster_share
    )
    # Шум исключён из ARI; покрытие не позволяет выиграть на малом подмножестве.
    score = (
        (
            (1.0 - noise_share) * sil
            + 0.55 * stability.ari * stability.coverage
            - 0.08 * min(dbi, 10.0)
            - 0.15 * vol_nmi
            - 0.50 * noise_share
            - 0.50 * (1.0 - stability.coverage)
        )
        if sil is not None and dbi is not None
        else None
    )
    return {
        "candidate": candidate.name,
        "family": candidate.family,
        "n_clusters": n_clusters,
        "is_eligible": eligible,
        "selection_score": round(score, 6) if score is not None else None,
        "silhouette": round(sil, 6) if sil is not None else None,
        "davies_bouldin": round(dbi, 6) if dbi is not None else None,
        "calinski_harabasz": round(chi, 2) if chi is not None else None,
        "train_split_ari": round(stability.ari, 6),
        "train_split_coverage": round(stability.coverage, 6),
        "train_split_paired_users": stability.paired_users,
        "train_split_clustered_users": stability.clustered_users,
        "volume_quartile_nmi": round(vol_nmi, 6),
        "min_cluster_share": round(min_share, 6),
        "max_cluster_share": round(max_share, 6),
        "noise_share": round(noise_share, 6),
        "bic": round(candidate.bic, 2) if candidate.bic is not None else None,
    }


def build_cluster_profiles(labeled_users: pl.DataFrame) -> pl.DataFrame:
    total_users = max(1, len(labeled_users))
    profiles = (
        labeled_users.group_by("cluster_id")
        .agg(
            pl.len().cast(pl.UInt32).alias("users"),
            (pl.len() / total_users).alias("user_share"),
            pl.col("n_sessions").median().alias("median_sessions"),
            pl.col("active_days").median().alias("median_active_days"),
            pl.col(*FEATURE_COLUMNS, "day_share").median(),
        )
        .sort("cluster_id")
    )
    names_map = assign_segment_names(profiles)
    names_map[EPISODIC_CLUSTER_ID] = (
        EPISODIC_SEGMENT_NAME,
        (
            "Мало сессий или отсутствие привязки к известным базовым станциям "
            "на обучающем периоде"
        ),
    )
    names_map[DENSITY_NOISE_CLUSTER_ID] = (
        DENSITY_NOISE_SEGMENT_NAME,
        "Активные абоненты вне плотных ядер кластеров",
    )
    return profiles.with_columns(
        pl.col("cluster_id")
        .map_elements(lambda cid: names_map[int(cid)][0], return_dtype=pl.String)
        .alias("segment_name"),
        pl.col("cluster_id")
        .map_elements(lambda cid: names_map[int(cid)][1], return_dtype=pl.String)
        .alias("segment_description"),
    ).select(
        "cluster_id",
        "segment_name",
        "segment_description",
        pl.exclude("cluster_id", "segment_name", "segment_description"),
    )


def build_tower_dominant_clusters(
    train_sessions: pl.DataFrame | pl.LazyFrame,
    stations: pl.DataFrame | pl.LazyFrame,
    user_clusters: pl.DataFrame,
) -> pl.DataFrame:
    active_map = user_clusters.filter(pl.col("cluster_id") >= 0).select(
        "user_id", "cluster_id", "segment_name"
    )
    st_coords = (
        _effective_stations(stations)
        .filter(pl.col("eff_lat").is_not_null() & pl.col("eff_lon").is_not_null())
        .rename({"eff_lat": "latitude", "eff_lon": "longitude"})
    )
    counts = (
        train_sessions.lazy()
        .filter(pl.col("station_id") >= 0)
        .select("user_id", "station_id")
        .join(active_map.lazy(), on="user_id", how="inner")
        .group_by("station_id", "cluster_id", "segment_name")
        .len()
        .collect()
    )
    if counts.is_empty():
        return pl.DataFrame(
            schema={
                "station_id": pl.Int32,
                "latitude": pl.Float64,
                "longitude": pl.Float64,
                "dominant_cluster_id": pl.Int32,
                "dominant_segment_name": pl.String,
                "dominant_share": pl.Float64,
                "total_clustered_sessions": pl.UInt32,
            }
        )
    totals = counts.group_by("station_id").agg(
        pl.col("len").sum().cast(pl.UInt32).alias("total_clustered_sessions")
    )
    return (
        counts.join(totals, on="station_id")
        .with_columns(
            (
                pl.col("len").cast(pl.Float64)
                / pl.col("total_clustered_sessions").cast(pl.Float64)
            ).alias("dominant_share")
        )
        .sort(
            ["station_id", "dominant_share", "cluster_id"],
            descending=[False, True, False],
        )
        .group_by("station_id", maintain_order=True)
        .first()
        .join(st_coords.collect(), on="station_id", how="inner")
        .select(
            pl.col("station_id").cast(pl.Int32),
            "latitude",
            "longitude",
            pl.col("cluster_id").cast(pl.Int32).alias("dominant_cluster_id"),
            pl.col("segment_name").alias("dominant_segment_name"),
            "dominant_share",
            "total_clustered_sessions",
        )
        .sort("station_id")
    )


def _save_figures(
    comparison: pl.DataFrame,
    active_users: pl.DataFrame,
    profiles: pl.DataFrame,
    tower_clusters: pl.DataFrame,
    figures_dir: Path,
) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Сравнение алгоритмов
    comp_pd = comparison.filter(pl.col("n_clusters") >= 2).to_pandas()
    if not comp_pd.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
        sns.barplot(
            data=comp_pd,
            x="candidate",
            y="silhouette",
            hue="family",
            dodge=False,
            ax=axes[0],
        )
        axes[0].tick_params(axis="x", rotation=40)
        axes[0].set_title("Внутренняя компактность (Silhouette, выше — лучше)")
        axes[0].set_xlabel("")

        sns.barplot(
            data=comp_pd,
            x="candidate",
            y="train_split_ari",
            hue="family",
            dodge=False,
            ax=axes[1],
        )
        axes[1].tick_params(axis="x", rotation=40)
        axes[1].set_title(
            "Временная устойчивость внутри Train (ARI июнь–июль vs авг–сен)"
        )
        axes[1].set_xlabel("")
        fig.savefig(figures_dir / "model_comparison.png", dpi=160)
        plt.close(fig)

    # 2. Тепловая карта Z-профилей и размеры сегментов
    active_prof = profiles.filter(pl.col("cluster_id") >= 0).sort("cluster_id")
    if not active_prof.is_empty() and not active_users.is_empty():
        heat_cols = [
            "top1_station_share",
            "top2_station_share",
            "radius_of_gyration_km",
            "handover_rate",
            "stations_per_active_day",
            "night_share",
            "morning_share",
            "evening_share",
            "weekend_share",
            "sessions_per_active_day",
            "median_duration_sec",
        ]
        col_labels = [
            "Доля главной БС",
            "Доля топ-2 БС",
            "Радиус гирации, км",
            "Доля смен БС",
            "Станций / акт. день",
            "Ночь (00–05)",
            "Утро (06–11)",
            "Вечер (18–23)",
            "Выходные",
            "Сессий / акт. день",
            "Мед. длит., с",
        ]
        user_mat = active_users.select(heat_cols).to_numpy().astype(np.float64)
        pop_means = user_mat.mean(axis=0)
        pop_stds = np.maximum(user_mat.std(axis=0), 1e-6)
        prof_mat = active_prof.select(heat_cols).to_numpy().astype(np.float64)
        z_mat = np.clip((prof_mat - pop_means) / pop_stds, -2.5, 2.5)

        seg_labels = [
            f"C{r['cluster_id']}: {r['segment_name']} ({int(r['users'])})"
            for r in active_prof.to_dicts()
        ]
        fig, ax = plt.subplots(figsize=(13, 5.2), layout="constrained")
        sns.heatmap(
            pd.DataFrame(z_mat, index=seg_labels, columns=col_labels),
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0.0,
            cbar_kws={"label": "Отклонение медианы кластера (Z-score)"},
            ax=ax,
        )
        ax.set_title("Поведенческие портреты сегментов абонентов (на периоде Train)")
        fig.savefig(figures_dir / "cluster_profiles_heatmap.png", dpi=160)
        plt.close(fig)

    # 3. Карта доминирующих сегментов по базовым станциям Шанхая
    if not tower_clusters.is_empty():
        tc_pd = tower_clusters.to_pandas()
        fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
        sns.scatterplot(
            data=tc_pd,
            x="longitude",
            y="latitude",
            hue="dominant_segment_name",
            size="total_clustered_sessions",
            sizes=(10, 90),
            alpha=0.72,
            palette="tab10",
            ax=ax,
        )
        ax.set_title(
            "География доминирующих поведенческих сегментов на БС Шанхая (Train)"
        )
        ax.set_xlabel("Долгота (Longitude)")
        ax.set_ylabel("Широта (Latitude)")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
        fig.savefig(figures_dir / "shanghai_clusters_map.png", dpi=160)
        plt.close(fig)


def _atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clust-", dir=path.parent) as tmp_dir:
        tmp_file = Path(tmp_dir) / path.name
        frame.write_parquet(tmp_file, compression="zstd")
        tmp_file.replace(path)


def _eval_split_ari(
    train_active: pl.DataFrame,
    train_labels: np.ndarray,
    eval_features: pl.DataFrame,
    preprocessor: FittedPreprocessor,
    predictor: Callable[[np.ndarray], np.ndarray],
    min_eval_sessions: int,
) -> Stability:
    eval_active = eval_features.filter(
        (pl.col("n_sessions") >= min_eval_sessions) & (pl.col("unique_stations") >= 1)
    )
    train_lookup = pl.DataFrame(
        {
            "user_id": train_active["user_id"],
            "train_cluster": pl.Series(train_labels, dtype=pl.Int32),
        }
    )
    paired = eval_active.join(train_lookup, on="user_id", how="inner").sort("user_id")
    raw_pred = (
        predictor(preprocessor.transform(paired))
        if len(paired)
        else np.array([], dtype=np.int32)
    )
    # ARI инвариантен к нумерации кластеров: маппинг меток не нужен.
    return _paired_stability(paired["train_cluster"].to_numpy(), raw_pred)


def run_clustering(
    clustering_cfg: ClusteringConfig,
    splits: SplitsConfig,
    seed: int = 42,
) -> dict[str, int | float]:
    set_global_seed(seed)
    if not clustering_cfg.sessions_path.is_file():
        raise FileNotFoundError(
            f"Не найден {clustering_cfg.sessions_path} "
            "— запустите python -m telecom_ml.etl"
        )
    if not clustering_cfg.stations_path.is_file():
        raise FileNotFoundError(
            f"Не найден {clustering_cfg.stations_path} "
            "— запустите python -m telecom_ml.etl"
        )

    sessions = pl.scan_parquet(clustering_cfg.sessions_path)
    stations = pl.read_parquet(clustering_cfg.stations_path)

    LOGGER.info("Расчёт поведенческих признаков пользователей на Train")
    train_sessions = filter_split(sessions, splits, "train")
    train_features = extract_user_features(
        train_sessions, stations, cutoff_time=splits.train_end
    )

    is_active = (
        (pl.col("n_sessions") >= clustering_cfg.min_train_sessions)
        & (pl.col("known_sessions") >= clustering_cfg.min_known_sessions)
        & (pl.col("unique_stations") >= 1)
    )
    active_train = train_features.filter(is_active).sort("user_id")
    episodic_train = train_features.filter(~is_active).sort("user_id")
    if len(active_train) < max(clustering_cfg.candidate_k) + 1:
        raise ValueError(
            "Недостаточно активных пользователей для кластеризации: "
            f"{len(active_train)}"
        )

    preprocessor = fit_preprocessor(active_train, clustering_cfg, seed=seed)
    x_train = preprocessor.transform(active_train)

    # Разбиение Train пополам по времени (без участия Val/Test!) для выбора модели
    mid_train = splits.train_start + (splits.train_end - splits.train_start) / 2
    h1_feat = extract_user_features(
        train_sessions.filter(pl.col("start_time") < mid_train),
        stations,
        cutoff_time=mid_train,
    ).filter(
        (pl.col("n_sessions") >= clustering_cfg.min_eval_sessions)
        & (pl.col("unique_stations") >= 1)
    )
    h2_feat = extract_user_features(
        train_sessions.filter(pl.col("start_time") >= mid_train),
        stations,
        cutoff_time=splits.train_end,
    ).filter(
        (pl.col("n_sessions") >= clustering_cfg.min_eval_sessions)
        & (pl.col("unique_stations") >= 1)
    )
    common_h = (
        h1_feat.select("user_id")
        .join(h2_feat.select("user_id"), on="user_id", how="inner")
        .sort("user_id")
    )
    x_h1 = (
        preprocessor.transform(
            common_h.join(h1_feat, on="user_id", how="inner").sort("user_id")
        )
        if len(common_h)
        else np.empty((0, x_train.shape[1]))
    )
    x_h2 = (
        preprocessor.transform(
            common_h.join(h2_feat, on="user_id", how="inner").sort("user_id")
        )
        if len(common_h)
        else np.empty((0, x_train.shape[1]))
    )

    LOGGER.info("Сравнение алгоритмов кластеризации (KMeans, GMM, Ward, HDBSCAN)")
    comparison, winner = evaluate_candidates(
        x_train=x_train,
        n_sessions_train=active_train["n_sessions"].to_numpy().astype(np.float64),
        x_h1=x_h1,
        x_h2=x_h2,
        config=clustering_cfg,
        seed=seed,
    )

    raw_labels = winner.labels
    canon_labels = _canonicalize_labels(raw_labels, active_train)

    labeled_active = active_train.with_columns(
        pl.Series("cluster_id", canon_labels, dtype=pl.Int32)
    )
    labeled_episodic = episodic_train.with_columns(
        pl.lit(EPISODIC_CLUSTER_ID, dtype=pl.Int32).alias("cluster_id")
    )
    all_users = pl.concat([labeled_active, labeled_episodic], how="vertical").sort(
        "user_id"
    )
    profiles = build_cluster_profiles(all_users)
    seg_lookup = profiles.select("cluster_id", "segment_name")
    user_clusters = all_users.join(seg_lookup, on="cluster_id", how="left").sort(
        "user_id"
    )

    LOGGER.info("Оценка временной устойчивости на отложенных месяцах Val и Test")
    val_features = extract_user_features(
        filter_split(sessions, splits, "val", exclude_blackout=True),
        stations,
        cutoff_time=splits.val_end,
    )
    test_features = extract_user_features(
        filter_split(sessions, splits, "test", exclude_right_censored=True),
        stations,
        cutoff_time=splits.right_censor_start,
    )
    val_stability = _eval_split_ari(
        active_train,
        canon_labels,
        val_features,
        preprocessor,
        winner.predict,
        clustering_cfg.min_eval_sessions,
    )
    test_stability = _eval_split_ari(
        active_train,
        canon_labels,
        test_features,
        preprocessor,
        winner.predict,
        clustering_cfg.min_eval_sessions,
    )

    tower_clusters = build_tower_dominant_clusters(
        train_sessions, stations, user_clusters
    )

    best_row = comparison.row(0, named=True)
    metrics_payload: dict[str, int | float] = {
        "n_train_users": len(all_users),
        "n_active_clustered_users": int((canon_labels >= 0).sum()),
        "n_episodic_users": len(episodic_train),
        "n_density_noise_users": int((canon_labels == DENSITY_NOISE_CLUSTER_ID).sum()),
        "pca_components": int(x_train.shape[1]),
        "pca_explained_variance": round(
            float(preprocessor.pca.explained_variance_ratio_.sum()), 6
        ),
        "selected_k": int(best_row["n_clusters"]),
        "silhouette": float(best_row["silhouette"]),
        "davies_bouldin": float(best_row["davies_bouldin"]),
        "calinski_harabasz": float(best_row["calinski_harabasz"]),
        "train_split_ari": float(best_row["train_split_ari"]),
        "train_split_coverage": float(best_row["train_split_coverage"]),
        "train_split_paired_users": int(best_row["train_split_paired_users"]),
        "train_split_clustered_users": int(best_row["train_split_clustered_users"]),
        "val_ari": round(val_stability.ari, 6),
        "test_ari": round(test_stability.ari, 6),
        "val_paired_users": val_stability.paired_users,
        "test_paired_users": test_stability.paired_users,
        "val_clustered_users": val_stability.clustered_users,
        "test_clustered_users": test_stability.clustered_users,
        "val_coverage": round(val_stability.coverage, 6),
        "test_coverage": round(test_stability.coverage, 6),
        "volume_quartile_nmi": float(best_row["volume_quartile_nmi"]),
        "min_cluster_share": float(best_row["min_cluster_share"]),
        "max_cluster_share": float(best_row["max_cluster_share"]),
    }

    _atomic_write_parquet(
        user_clusters, clustering_cfg.output_dir / "user_clusters.parquet"
    )
    _atomic_write_parquet(
        profiles, clustering_cfg.output_dir / "cluster_profiles.parquet"
    )
    _atomic_write_parquet(
        comparison, clustering_cfg.output_dir / "candidate_comparison.parquet"
    )
    _atomic_write_parquet(
        tower_clusters, clustering_cfg.output_dir / "tower_dominant_clusters.parquet"
    )
    _save_figures(
        comparison=comparison,
        active_users=active_train,
        profiles=profiles,
        tower_clusters=tower_clusters,
        figures_dir=clustering_cfg.figures_dir,
    )
    saved = save_metrics(metrics_payload, clustering_cfg.metrics_path)
    LOGGER.info(
        "Кластеризация завершена: победитель=%s, K=%d, "
        "sil=%.4f, val_ari=%.4f, test_ari=%.4f",
        best_row["candidate"],
        best_row["n_clusters"],
        best_row["silhouette"],
        val_stability.ari,
        test_stability.ari,
    )
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Поведенческая кластеризация абонентов мобильной сети"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/params.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    common = load_common_config(args.config)
    clustering_cfg = load_clustering_config(args.config)
    run_clustering(clustering_cfg, common.splits, seed=common.seed)


if __name__ == "__main__":
    main()
