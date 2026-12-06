from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.exceptions import ConvergenceWarning

from telecom_ml.config import SplitsConfig
from telecom_ml.tasks.clustering import (
    DENSITY_NOISE_CLUSTER_ID,
    EPISODIC_CLUSTER_ID,
    Candidate,
    ClusteringConfig,
    _canonicalize_labels,
    _make_centroid_predictor,
    _make_density_predictor,
    _paired_stability,
    _score_candidate,
    assign_segment_names,
    build_tower_dominant_clusters,
    evaluate_candidates,
    extract_user_features,
    load_clustering_config,
    run_clustering,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_stations() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "station_id": pl.Series([0, 1, 2, 3], dtype=pl.Int32),
            "latitude": [31.2000, 31.2500, 31.3200, 45.0000],
            "longitude": [121.4000, 121.4800, 121.5500, 130.0000],
            "is_valid_shanghai_coord": [True, True, True, False],
            "imputed_lat": [None, None, None, 31.2100],
            "imputed_lon": [None, None, None, 121.4100],
            "imputation_neighbors": pl.Series([0, 0, 0, 5], dtype=pl.UInt32),
        }
    )


def test_load_clustering_config_reads_repo_yaml() -> None:
    cfg = load_clustering_config(REPO_ROOT / "configs" / "params.yaml", root=REPO_ROOT)
    assert cfg.min_train_sessions == 20
    assert cfg.candidate_k == (3, 4, 5, 6)
    assert cfg.sessions_path == REPO_ROOT / "data" / "processed" / "sessions.parquet"


def test_extract_features_edge_cases_and_imputed_coords() -> None:
    stations = _make_stations()
    t0 = datetime(2014, 6, 2, 8, 0, 0)
    sessions = pl.DataFrame(
        {
            "user_id": [
                # Стационарный пользователь на одной БС + синхронный дубль старта
                "stationary",
                "stationary",
                "stationary",
                # Разрыв цепочки через station_id = -1 и импутированная БС 3
                "broken_chain",
                "broken_chain",
                "broken_chain",
                "broken_chain",
                # Пользователь только с неизвестными станциями (-1)
                "only_unknown",
            ],
            "start_time": [
                t0,
                t0,
                t0 + timedelta(hours=2),
                t0,
                t0 + timedelta(minutes=10),
                t0 + timedelta(minutes=20),
                t0 + timedelta(minutes=30),
                t0,
            ],
            "end_time": [
                t0 + timedelta(seconds=15),
                t0 + timedelta(minutes=20),
                t0 + timedelta(hours=2, minutes=10),
                t0 + timedelta(minutes=5),
                t0 + timedelta(minutes=12),
                t0 + timedelta(minutes=25),
                t0 + timedelta(minutes=35),
                t0 + timedelta(minutes=1),
            ],
            "duration_sec": [15, 1200, 600, 300, 120, 300, 300, 60],
            "station_id": pl.Series([0, 0, 0, 0, -1, 2, 3, -1], dtype=pl.Int32),
        }
    )

    feat = extract_user_features(sessions, stations)

    stat_row = feat.filter(pl.col("user_id") == "stationary").row(0, named=True)
    assert stat_row["unique_stations"] == 1
    assert stat_row["top1_station_share"] == pytest.approx(1.0)
    assert stat_row["norm_station_entropy"] == pytest.approx(0.0)
    assert stat_row["radius_of_gyration_km"] == pytest.approx(0.0)
    assert stat_row["handover_rate"] == pytest.approx(0.0)

    # Цепочка 0 -> (-1) -> 2 разорвана; остаётся только переход 2 -> 3 (~18 км)
    broken_row = feat.filter(pl.col("user_id") == "broken_chain").row(0, named=True)
    assert broken_row["unique_stations"] == 3
    assert broken_row["handover_rate"] == pytest.approx(1.0)
    assert 10.0 < broken_row["median_handover_km"] < 30.0

    unk_row = feat.filter(pl.col("user_id") == "only_unknown").row(0, named=True)
    assert unk_row["unique_stations"] == 0
    assert unk_row["primary_station_id"] == -1
    assert unk_row["unknown_station_share"] == pytest.approx(1.0)
    assert unk_row["stations_per_active_day"] == 0.0
    assert broken_row["stations_per_active_day"] == 3.0


def test_behavioral_features_are_volume_deconfounded() -> None:
    stations = _make_stations()
    base_day = datetime(2014, 7, 7, 0, 0, 0)  # Понедельник

    def make_pattern(user_id: str, n_weeks: int) -> list[tuple]:
        rows = []
        for w in range(n_weeks):
            for d in range(7):
                day = base_day + timedelta(days=7 * w + d)
                t1 = day + timedelta(hours=9)
                t2 = day + timedelta(hours=19)
                rows.append((user_id, t1, t1 + timedelta(minutes=10), 600, 0))
                rows.append((user_id, t2, t2 + timedelta(minutes=20), 1200, 1))
        return rows

    all_rows = make_pattern("short_obs", 1) + make_pattern("long_obs", 4)
    sessions = pl.DataFrame(
        all_rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "duration_sec": pl.Int64,
            "station_id": pl.Int32,
        },
        orient="row",
    )

    feat = extract_user_features(sessions, stations)
    short = feat.filter(pl.col("user_id") == "short_obs").row(0, named=True)
    long = feat.filter(pl.col("user_id") == "long_obs").row(0, named=True)

    assert long["n_sessions"] == 4 * short["n_sessions"]
    for invariant_col in (
        "top1_station_share",
        "top2_station_share",
        "norm_station_entropy",
        "radius_of_gyration_km",
        "morning_share",
        "evening_share",
        "weekend_share",
        "sessions_per_active_day",
        "stations_per_active_day",
        "median_duration_sec",
    ):
        assert short[invariant_col] == pytest.approx(long[invariant_col], rel=1e-6)
    assert short["stations_per_active_day"] == 2.0


@pytest.mark.parametrize("occupied", [1, 2])
def test_collapsed_candidates_use_actual_cluster_count(occupied: int) -> None:
    config = load_clustering_config(REPO_ROOT / "configs" / "params.yaml")
    matrix = np.repeat(np.arange(occupied, dtype=float), 20).reshape(-1, 1)
    with pytest.warns(ConvergenceWarning):
        model = KMeans(n_clusters=4, n_init=1, random_state=42).fit(matrix)
    row = _score_candidate(
        Candidate("kmeans_k4", "KMeans", model.labels_, model.predict),
        matrix,
        np.ones(len(matrix)),
        matrix,
        matrix,
        config,
    )
    assert row["n_clusters"] == occupied
    assert not row["is_eligible"]
    if occupied == 1:
        assert row["silhouette"] is None
        assert row["selection_score"] is None


def test_candidate_selection_rejects_all_ineligible_partitions() -> None:
    config = replace(
        load_clustering_config(REPO_ROOT / "configs" / "params.yaml"),
        candidate_k=(4,),
        hdbscan_min_cluster_sizes=(8,),
    )
    matrix = np.concatenate([np.zeros((95, 2)), np.ones((5, 2))])
    with (
        pytest.warns(ConvergenceWarning),
        pytest.raises(ValueError, match="Нет допустимых кандидатов"),
    ):
        evaluate_candidates(matrix, np.ones(100), matrix, matrix, config, seed=42)


def test_density_prediction_preserves_noise_and_reports_paired_coverage() -> None:
    points, _ = make_blobs(
        n_samples=160,
        centers=[[-5, -5], [-5, 5], [5, -5], [5, 5]],
        cluster_std=0.15,
        random_state=42,
    )
    outliers = np.array([[100.0, 100.0], [-100.0, -100.0], [100.0, -100.0]])
    model = HDBSCAN(min_cluster_size=15, min_samples=5, prediction_data=True).fit(
        np.vstack([points, outliers])
    )
    predict = _make_density_predictor(model)
    assert (model.labels_[-3:] == -1).all()
    assert (predict(outliers) == -1).all()
    assert (predict(outliers * 2) == -1).all()
    np.testing.assert_array_equal(predict(points), model.labels_[:-3])

    baseline = predict(points[:20])
    later = np.concatenate([baseline[:10], predict(np.tile(outliers[0], (10, 1)))])
    stability = _paired_stability(baseline, later)
    assert stability.ari == 1.0
    assert stability.clustered_users == 10
    assert stability.paired_users == 20
    assert stability.coverage == 0.5
    noise = _paired_stability(predict(outliers), predict(outliers * 2))
    assert noise.ari == 0.0
    assert noise.coverage == 0.0
    config = replace(
        load_clustering_config(REPO_ROOT / "configs" / "params.yaml"),
        candidate_k=(4,),
        hdbscan_min_cluster_sizes=(15,),
    )
    train = np.vstack([points, outliers])
    comparison, _ = evaluate_candidates(
        train,
        np.ones(len(train)),
        points[:20],
        np.vstack([points[:10], np.tile(outliers[0], (10, 1))]),
        config,
        seed=42,
    )
    density_row = comparison.filter(pl.col("family") == "HDBSCAN").row(0, named=True)
    assert density_row["train_split_coverage"] == 0.5
    assert density_row["train_split_clustered_users"] == 10


def test_density_prediction_with_no_clusters_returns_only_noise() -> None:
    points = np.zeros((20, 2))
    model = HDBSCAN(min_cluster_size=10, prediction_data=True).fit(points)
    assert (model.labels_ == -1).all()
    predict = _make_density_predictor(model)
    assert (predict(points) == -1).all()
    assert predict(np.empty((0, 2))).size == 0


def test_run_clustering_is_deterministic_and_saves_all_artifacts(
    tmp_path: Path,
) -> None:
    stations = _make_stations()
    stations_path = tmp_path / "stations.parquet"
    stations.write_parquet(stations_path)

    rows = []
    # Создаём 4 чётких архетипа по 12 пользователей + 4 эпизодических пользователя
    archetypes = [
        ("home", [0, 0, 0, 0], [20, 21, 22, 19], 500),
        ("night", [1, 1, 1, 1], [1, 2, 3, 4], 400),
        ("mobile", [0, 1, 2, 3], [9, 12, 15, 18], 900),
        ("commute", [0, 2, 0, 2], [8, 9, 18, 19], 700),
    ]
    for arch_name, st_seq, hr_seq, dur in archetypes:
        for u_idx in range(12):
            uid = f"{arch_name}_{u_idx:02d}"
            # Покрываем Train (июнь и август), Val (октябрь) и Test (ноябрь)
            for month in (6, 8, 10, 11):
                for day in (3, 10, 17):
                    for step, (st_id, hr) in enumerate(
                        zip(st_seq, hr_seq, strict=True)
                    ):
                        ts = datetime(2014, month, day, hr, step * 5, 0)
                        rows.append(
                            (
                                uid,
                                ts,
                                ts + timedelta(seconds=dur),
                                dur,
                                st_id,
                                True,
                                False,
                                False,
                            )
                        )
    # Эпизодические пользователи (< min_train_sessions)
    for e_idx in range(4):
        ts = datetime(2014, 6, 5, 12, 0, 0)
        rows.append(
            (
                f"episodic_{e_idx}",
                ts,
                ts + timedelta(seconds=60),
                60,
                0,
                True,
                False,
                False,
            )
        )

    sessions = pl.DataFrame(
        rows,
        schema={
            "user_id": pl.String,
            "start_time": pl.Datetime("us"),
            "end_time": pl.Datetime("us"),
            "duration_sec": pl.Int64,
            "station_id": pl.Int32,
            "is_valid_shanghai_coord": pl.Boolean,
            "is_collection_blackout": pl.Boolean,
            "is_right_censored_window": pl.Boolean,
        },
        orient="row",
    )
    sessions_path = tmp_path / "sessions.parquet"
    sessions.write_parquet(sessions_path)

    splits = SplitsConfig(
        train_start=datetime(2014, 6, 1),
        train_end=datetime(2014, 10, 1),
        val_end=datetime(2014, 11, 1),
        test_end=datetime(2014, 12, 1),
        blackout_start=datetime(2014, 10, 11, 23),
        blackout_end=datetime(2014, 10, 12, 23),
        right_censor_start=datetime(2014, 11, 30, 21),
    )
    cfg = ClusteringConfig(
        sessions_path=sessions_path,
        stations_path=stations_path,
        output_dir=tmp_path / "artifacts",
        metrics_path=tmp_path / "reports" / "clustering_metrics.json",
        figures_dir=tmp_path / "figures",
        min_train_sessions=10,
        min_known_sessions=5,
        min_eval_sessions=8,
        winsor_lower_quantile=0.01,
        winsor_upper_quantile=0.99,
        pca_variance=0.90,
        candidate_k=(3, 4),
        hdbscan_min_cluster_sizes=(8, 12),
        min_cluster_share=0.10,
        max_cluster_share=0.50,
    )

    m1 = run_clustering(cfg, splits, seed=42)
    uc1 = pl.read_parquet(cfg.output_dir / "user_clusters.parquet")

    m2 = run_clustering(cfg, splits, seed=42)
    uc2 = pl.read_parquet(cfg.output_dir / "user_clusters.parquet")

    assert m1 == m2
    assert uc1.equals(uc2)
    assert m1["n_train_users"] == 52
    assert m1["n_active_clustered_users"] == 48
    assert m1["n_episodic_users"] == 4
    assert m1["val_ari"] > 0.8
    assert m1["test_ari"] > 0.8
    assert m1["val_coverage"] == m1["test_coverage"] == 1.0
    assert m1["val_clustered_users"] == m1["val_paired_users"] == 48
    assert (
        uc1.filter(pl.col("user_id").str.starts_with("episodic_"))[
            "cluster_id"
        ].to_list()
        == [EPISODIC_CLUSTER_ID] * 4
    )
    towers = pl.read_parquet(cfg.output_dir / "tower_dominant_clusters.parquet")
    assert 3 in towers["station_id"].to_list()
    assert (cfg.figures_dir / "model_comparison.png").is_file()
    assert (cfg.figures_dir / "cluster_profiles_heatmap.png").is_file()
    assert (cfg.figures_dir / "shanghai_clusters_map.png").is_file()


def test_empty_features_schema_and_causal_cutoff_invariance() -> None:
    stations = _make_stations()
    cutoff = datetime(2014, 10, 1, 0, 0, 0)
    t_sync = datetime(2014, 9, 30, 23, 50, 0)

    def build_sessions(end_a_sec: int, end_b_sec: int, future_dur: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "user_id": ["u1", "u1", "u1", "u1"],
                "start_time": [
                    datetime(2014, 9, 30, 23, 0, 0),
                    t_sync,
                    t_sync,
                    datetime(2014, 9, 30, 23, 55, 0),
                ],
                "end_time": [
                    datetime(2014, 9, 30, 23, 5, 0),
                    t_sync + timedelta(seconds=end_a_sec),
                    t_sync + timedelta(seconds=end_b_sec),
                    datetime(2014, 9, 30, 23, 55, 0) + timedelta(seconds=future_dur),
                ],
                "duration_sec": [300, end_a_sec, end_b_sec, future_dur],
                "station_id": pl.Series([0, -1, 1, 2], dtype=pl.Int32),
            }
        )

    f1 = extract_user_features(
        build_sessions(10, 120, 7200), stations, cutoff_time=cutoff
    )
    with_future = pl.concat(
        [
            build_sessions(120, 10, 10800),
            pl.DataFrame(
                {
                    "user_id": ["u1", "u_future"],
                    "start_time": [cutoff, cutoff + timedelta(hours=1)],
                    "end_time": [
                        cutoff + timedelta(minutes=10),
                        cutoff + timedelta(hours=2),
                    ],
                    "duration_sec": [600, 3600],
                    "station_id": pl.Series([2, 1], dtype=pl.Int32),
                }
            ),
        ],
        how="vertical",
    )
    f2 = extract_user_features(with_future, stations, cutoff_time=cutoff)
    empty = extract_user_features(build_sessions(10, 120, 7200).head(0), stations)

    assert f1.schema == empty.schema
    assert len(pl.concat([f1, empty], how="vertical")) == 1
    assert f1.equals(f2)
    assert f1["median_duration_sec"][0] < 600.0


def test_unique_segment_names_and_hdbscan_noise_separation() -> None:
    profiles = pl.DataFrame(
        {
            "cluster_id": pl.Series([0, 1, 2, 3, 4, 5], dtype=pl.Int32),
            "night_share": [0.35, 0.05, 0.05, 0.05, 0.05, 0.05],
            "radius_of_gyration_km": [0.2, 8.5, 0.1, 2.5, 2.2, 2.0],
            "handover_rate": [0.02, 0.65, 0.01, 0.30, 0.28, 0.25],
            "top1_station_share": [0.95, 0.20, 0.98, 0.55, 0.58, 0.60],
            "sessions_per_active_day": [5.0, 6.0, 4.0, 12.0, 7.0, 5.0],
            "morning_share": [0.10, 0.25, 0.20, 0.30, 0.45, 0.42],
            "evening_share": [0.20, 0.25, 0.30, 0.25, 0.20, 0.20],
        }
    )
    names = assign_segment_names(profiles)
    assigned_titles = [title for title, _ in names.values()]
    assert len(assigned_titles) == len(set(assigned_titles)) == 6

    feat = pl.DataFrame(
        {
            "radius_of_gyration_km": [1.0, 1.0, 5.0, 5.0, 2.0],
            "top1_station_share": [0.8, 0.8, 0.3, 0.3, 0.5],
        }
    )
    raw = np.array([2, 2, 5, 5, -1], dtype=np.int32)
    canon = _canonicalize_labels(raw, feat)
    assert canon[-1] == DENSITY_NOISE_CLUSTER_ID
    assert EPISODIC_CLUSTER_ID not in canon.tolist()

    centroids = np.array([[0.0, 0.0], [10.0, 10.0]])
    pred_fn = _make_centroid_predictor(centroids, np.array([2, 5], dtype=np.int32))
    preds = pred_fn(np.array([[0.1, -0.1], [9.8, 10.2]]))
    assert preds.tolist() == [2, 5]

    stations = _make_stations()
    train_sess = pl.DataFrame(
        {
            "user_id": ["u1", "u1"],
            "station_id": pl.Series([3, 3], dtype=pl.Int32),
        }
    )
    uc = pl.DataFrame(
        {
            "user_id": ["u1"],
            "cluster_id": pl.Series([0], dtype=pl.Int32),
            "segment_name": ["Оседлые резиденты района"],
        }
    )
    dom = build_tower_dominant_clusters(train_sess, stations, uc)
    assert dom["station_id"].to_list() == [3]
    assert dom["latitude"][0] == pytest.approx(31.2100)
