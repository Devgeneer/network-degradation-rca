"""Интерактивная витрина сценариев проекта (Issue #11).

Запуск из корня репозитория:
    streamlit run scripts/demo_app.py

Приложение не переобучает модели и не подставляет вымышленные данные:
при отсутствии или несовместимости таблицы показывает точную команду расчёта.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from telecom_ml.demo import (
    ARTIFACT_BY_KEY,
    ArtifactStatus,
    DataOrigin,
    artifact_status_table,
    build_feature_availability_table,
    build_population_bridge,
    compute_blind_zone_counters,
    find_repo_root,
    format_downtime_ground_truth_label,
    inspect_artifacts,
    load_anomaly_user_incidents,
    load_coherent_station_summary,
    load_demo_config,
    load_downtime_episode_trajectory,
    load_json_report,
    load_tower_load_window,
    missing_task_instructions,
    prepare_station_map_frame,
    select_duration_examples,
    select_hero_downtime_episode,
    select_next_station_examples,
)

SCREENS: tuple[str, ...] = (
    "1. Обзор и карта Шанхая",
    "2. Сегменты абонентов (#8)",
    "3. Длительность (#5) и следующая БС (#6)",
    "4. Загруженность БС (#7)",
    "5. Аномалии и коллективный RCA (#9)",
    "6. Тишина БС и Early Warning (#10)",
    "7. Согласованность #7/#9/#10 и мост популяций",
)


def _resolve_root() -> Path:
    override = os.environ.get("TELECOM_DEMO_ROOT")
    if override:
        return Path(override).resolve()
    return find_repo_root()


@st.cache_data(show_spinner=False)
def _cached_statuses(root_str: str) -> dict[str, ArtifactStatus]:
    return inspect_artifacts(Path(root_str))


@st.cache_data(show_spinner=False)
def _cached_map_frame(root_str: str) -> pl.DataFrame:
    root = Path(root_str)
    statuses = inspect_artifacts(root)
    return prepare_station_map_frame(root, statuses)


@st.cache_data(show_spinner=False)
def _cached_blind_zones(root_str: str) -> dict[str, Any]:
    root = Path(root_str)
    statuses = inspect_artifacts(root)
    return compute_blind_zone_counters(root, statuses)


def _render_missing_guard(
    statuses: dict[str, ArtifactStatus], required_keys: tuple[str, ...]
) -> bool:
    """Показывает предупреждения о неполных входах; True, если все OK."""
    problems = missing_task_instructions(statuses, required_keys)
    if not problems:
        return True
    st.warning(
        "Часть необходимых таблиц отсутствует или имеет устаревшую схему "
        "(вымышленные данные не подставляются):"
    )
    for msg in problems:
        st.markdown(f"- {msg}")
    return False


def _render_overview_map(root: Path, statuses: dict[str, ArtifactStatus]) -> None:
    st.header("Карта сети Шанхая и границы наблюдаемости")
    st.caption(
        f"{DataOrigin.FACT.badge} 3 009 БС с исходными координатами в bbox Шанхая • "
        f"{DataOrigin.HYPOTHESIS.badge} 33 БС с восстановленными оценками "
        "(imputed_lat/lon) • "
        "station_id == -1 на карту не наносится."
    )

    bz = _cached_blind_zones(str(root))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Известных БС в справочнике",
        f"{bz['known_stations']:,}" if bz["known_stations"] is not None else "н/д",
        help="3 009 в bbox Шанхая + 33 вне Шанхая с оценками imputed_lat/lon",
    )
    c2.metric(
        "Слепая зона (-1), полгода",
        (
            f"{100.0 * bz['six_months_neg1_share']:.2f}%"
            if bz["six_months_neg1_share"] is not None
            else "н/д"
        ),
        delta=(
            f"{bz['six_months_neg1']:,} сессий"
            if bz["six_months_neg1"] is not None
            else None
        ),
        delta_color="off",
    )
    c3.metric(
        "Слепая зона (-1), нояб. Test (717 ч)",
        (
            f"{100.0 * bz['nov_test_717h_neg1_share']:.2f}%"
            if bz["nov_test_717h_neg1_share"] is not None
            else (
                f"{100.0 * bz['duration_test_neg1_share']:.2f}% (#5)"
                if bz["duration_test_neg1_share"] is not None
                else "н/д"
            )
        ),
        delta=(
            f"{bz['nov_test_717h_neg1']:,} из {bz['nov_test_717h_total']:,}"
            if bz["nov_test_717h_neg1"] is not None
            else None
        ),
        delta_color="off",
    )
    c4.metric(
        "БС с оценками координат",
        (
            f"{bz['invalid_shanghai_stations']}"
            if bz["invalid_shanghai_stations"] is not None
            else "н/д"
        ),
        help=(
            "Исключены из расчёта расстояний в #6, #9, #10; "
            "используются в геопризнаках #8."
        ),
    )

    if not _render_missing_guard(statuses, ("stations",)):
        return

    map_df = _cached_map_frame(str(root))
    col_f1, col_f2, col_f3 = st.columns(3)
    show_imputed = col_f1.checkbox(
        "Показать 33 БС с восстановленными координатами (оценка)", value=True
    )
    only_signals = col_f2.checkbox(
        "Только БС с локальными провалами (#9) в ноябре", value=False
    )
    offline_mode = col_f3.checkbox(
        "Офлайн-карта (без загрузки интернет-тайлов)", value=False
    )

    valid_df = map_df.filter(
        pl.col("is_plottable") & (pl.col("coord_class") == "valid_shanghai")
    )
    imputed_df = map_df.filter(
        pl.col("is_plottable") & (pl.col("coord_class") == "imputed_estimate")
    )
    if only_signals:
        valid_df = valid_df.filter(pl.col("nov_outage_hours") > 0)

    outage_df = valid_df.filter(pl.col("nov_outage_hours") > 0)
    normal_df = valid_df.filter(pl.col("nov_outage_hours") == 0)

    lbl_normal = f"{DataOrigin.FACT.badge} БС в bbox Шанхая ({normal_df.height})"
    lbl_out = (
        f"{DataOrigin.DETECTOR_SIGNAL.badge} Лок. провал #9 ({outage_df.height} БС)"
    )
    lbl_imp = f"{DataOrigin.HYPOTHESIS.badge} Восст. оценки ({imputed_df.height} БС)"
    fig = go.Figure()
    if offline_mode:
        if normal_df.height > 0:
            fig.add_trace(
                go.Scatter(
                    x=normal_df["map_lon"].to_list(),
                    y=normal_df["map_lat"].to_list(),
                    mode="markers",
                    name=lbl_normal,
                    marker={"size": 4, "color": "#4C78A8", "opacity": 0.4},
                    text=[
                        f"БС {r['station_id']} | {r['dominant_segment_name']} "
                        f"| аудит: {r['audit_class']}"
                        for r in normal_df.iter_rows(named=True)
                    ],
                    hoverinfo="text",
                )
            )
        if outage_df.height > 0:
            fig.add_trace(
                go.Scatter(
                    x=outage_df["map_lon"].to_list(),
                    y=outage_df["map_lat"].to_list(),
                    mode="markers",
                    name=lbl_out,
                    marker={
                        "size": 9,
                        "color": "#E45756",
                        "line": {"width": 1, "color": "black"},
                    },
                    text=[
                        f"БС {r['station_id']} | провалов: {r['nov_outage_hours']} "
                        f"ч | spillover: {r['has_nov_spillover']}"
                        for r in outage_df.iter_rows(named=True)
                    ],
                    hoverinfo="text",
                )
            )
        if show_imputed and imputed_df.height > 0:
            fig.add_trace(
                go.Scatter(
                    x=imputed_df["map_lon"].to_list(),
                    y=imputed_df["map_lat"].to_list(),
                    mode="markers",
                    name=lbl_imp,
                    marker={
                        "size": 9,
                        "symbol": "diamond",
                        "color": "#F58518",
                        "line": {"width": 1.2, "color": "black"},
                    },
                    text=[
                        f"БС {r['station_id']} [ОЦЕНКА] | соседей: "
                        f"{r['imputation_neighbors']} | "
                        f"сырые: ({r['raw_lat']:.2f}, {r['raw_lon']:.2f})"
                        for r in imputed_df.iter_rows(named=True)
                    ],
                    hoverinfo="text",
                )
            )
        fig.update_layout(
            xaxis_title="Долгота (WGS84)",
            yaxis_title="Широта (WGS84)",
            height=540,
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
        )
    else:
        if normal_df.height > 0:
            fig.add_trace(
                go.Scattermap(
                    lat=normal_df["map_lat"].to_list(),
                    lon=normal_df["map_lon"].to_list(),
                    mode="markers",
                    name=lbl_normal,
                    marker={"size": 5, "color": "#4C78A8", "opacity": 0.45},
                    text=[
                        f"БС {r['station_id']}<br>Сегмент (Train): "
                        f"{r['dominant_segment_name']}<br>"
                        f"Аудит #9: {r['audit_class']}<br>EW-сигналы "
                        f"(нояб.): {r['nov_ew_signals']}"
                        for r in normal_df.iter_rows(named=True)
                    ],
                    hoverinfo="text",
                )
            )
        if outage_df.height > 0:
            fig.add_trace(
                go.Scattermap(
                    lat=outage_df["map_lat"].to_list(),
                    lon=outage_df["map_lon"].to_list(),
                    mode="markers",
                    name=lbl_out,
                    marker={"size": 10, "color": "#E45756"},
                    text=[
                        f"БС {r['station_id']} [Сигнал #9]<br>Часов "
                        f"провала: {r['nov_outage_hours']}<br>"
                        f"Spillover: {r['has_nov_spillover']}<br>Сегмент: "
                        f"{r['dominant_segment_name']}"
                        for r in outage_df.iter_rows(named=True)
                    ],
                    hoverinfo="text",
                )
            )
        if show_imputed and imputed_df.height > 0:
            fig.add_trace(
                go.Scattermap(
                    lat=imputed_df["map_lat"].to_list(),
                    lon=imputed_df["map_lon"].to_list(),
                    mode="markers",
                    name=lbl_imp,
                    marker={"size": 9, "color": "#F58518"},
                    text=[
                        f"БС {r['station_id']} [ОЦЕНКА, не измерение]<br>"
                        f"Соседей для оценки: {r['imputation_neighbors']}<br>"
                        f"Сырые координаты: ({r['raw_lat']:.2f}, {r['raw_lon']:.2f})"
                        for r in imputed_df.iter_rows(named=True)
                    ],
                    hoverinfo="text",
                )
            )
        fig.update_layout(
            map={
                "style": "carto-positron",
                "center": {"lat": 31.22, "lon": 121.47},
                "zoom": 9.3,
            },
            height=540,
            margin={"l": 0, "r": 0, "t": 10, "b": 0},
            legend={"orientation": "h", "y": -0.04},
        )

    st.plotly_chart(fig, width="stretch", key="shanghai_map_chart")


def _render_clustering(root: Path, statuses: dict[str, ArtifactStatus]) -> None:
    st.header("Сегментация абонентов (#8 — PCA(6) + K-Means, K=5)")
    if not _render_missing_guard(
        statuses, ("clustering_profiles", "clustering_metrics")
    ):
        return

    cm = load_json_report(root, "clustering_metrics")
    prof = pl.read_parquet(root / ARTIFACT_BY_KEY["clustering_profiles"].rel_path).sort(
        "share", descending=True
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Core user-months (Train)", f"{int(cm['n_train_user_months_core']):,}")
    c2.metric("Bootstrap ARI (внутри Train)", f"{float(cm['bootstrap_ari']):.3f}")
    c3.metric(
        "Val Sep→Oct ARI",
        f"{float(cm['val_sep_oct_ari']):.3f}",
        delta=f"n = {int(cm['val_sep_oct_common_users']):,} парных",
        delta_color="off",
    )
    n_on = int(cm["test_oct_nov_common_users"])
    n_tn = int(cm["test_train_nov_common_users"])
    c4.metric(
        "Test Oct→Nov / Train→Nov ARI",
        f"{float(cm['test_oct_nov_ari']):.3f} / {float(cm['test_train_nov_ari']):.3f}",
        delta=f"n = {n_on:,} / {n_tn:,}",
        delta_color="off",
    )

    st.caption(
        f"Разбивка {int(cm['n_train_users']):,} абонентов Train: "
        f"`high_confidence` = {int(cm['n_high_confidence_users']):,}, "
        f"`low_sample_provisional` = {int(cm['n_provisional_users']):,}, "
        f"`unlocated` = {int(cm['n_unlocated_users']):,}. "
        "В геопризнаках #8 используются оценки `imputed_lat/lon` для 33 БС; "
        "«3GPP High-Mobility» — поведенческая метка кластера."
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"{100.0 * v:.1f}%" for v in prof["share"].to_list()],
                y=prof["segment_name"].to_list(),
                orientation="h",
                marker_color="#4C78A8",
                text=[f"{int(u):,} user-months" for u in prof["user_months"].to_list()],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Доли 5 кластеров от 21 699 core user-months (Train, июнь–сентябрь)",
        xaxis_title="Доля user-months",
        height=360,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    st.plotly_chart(fig, width="stretch", key="clustering_shares_chart")
    st.dataframe(prof.to_pandas(), width="stretch")


def _render_duration_and_next_station(
    root: Path, statuses: dict[str, ArtifactStatus], seed: int
) -> None:
    st.header("Прогноз на уровне абонента: длительность (#5) и следующая БС (#6)")
    tab5, tab6 = st.tabs(["#5 Длительность сессии (с)", "#6 Следующая БС (Top-1/3/5)"])

    with tab5:
        if _render_missing_guard(statuses, ("duration_test", "duration_metrics")):
            dm = load_json_report(root, "duration_metrics")
            base_mae = float(dm["baseline"]["test"]["mae"])
            mod_mae = float(dm["catboost_p50_p90"]["test"]["mae"])
            cov = float(dm["catboost_p50_p90"]["test"]["coverage"])
            imp = float(dm["catboost_p50_p90"]["test"]["improvement_pct"])

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Бейзлайн (медиана по БС Train)", f"{base_mae:.1f} с")
            k2.metric(
                "CatBoost p50 (Test MAE)", f"{mod_mae:.1f} с", delta=f"-{imp:.1f}%"
            )
            k3.metric("Покрытие полосы p50–p90", f"{100.0 * cov:.1f}%")
            k4.metric("Строк Test (нояб. до 21:00)", f"{int(dm['test_size']):,}")

            ex = select_duration_examples(root, seed=seed)
            st.caption(
                f"{DataOrigin.FACT.badge} Факт `duration_sec` • "
                f"{DataOrigin.MODEL_FORECAST.badge} `CatBoost p50` "
                "+ квантильная полоса `p50–p90` "
                "(не 90%-й ДИ!) • "
                f"{DataOrigin.BASELINE_FORECAST.badge} реальная по-станционная "
                "медиана `baseline_pred` "
                f"(глобальный fallback = {float(dm['baseline']['global_median']):.0f} "
                "с)."
            )
            if ex.is_empty():
                st.info("В таблице Test нет строк, подходящих под демо-категории #5.")
            else:
                st.dataframe(
                    ex.select(
                        "case_label",
                        pl.col("start_time")
                        .dt.strftime("%Y-%m-%d %H:%M:%S")
                        .alias("start_time_cst"),
                        "station_id",
                        "duration_sec",
                        "baseline_pred",
                        pl.col("pred_p50").round(1),
                        pl.col("pred_p90").round(1),
                        "is_max_duration",
                        "is_cut_0659",
                        "is_cut_2259",
                    ).to_pandas(),
                    width="stretch",
                )

    with tab6:
        if _render_missing_guard(
            statuses, ("next_station_test", "next_station_metrics")
        ):
            nm = load_json_report(root, "next_station_metrics")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "CatBoost All @1 / @3 / @5",
                f"{nm['test_catboost_reranker_all_hit_rate_at_1']:.3f} / "
                f"{nm['test_catboost_reranker_all_hit_rate_at_3']:.3f} / "
                f"{nm['test_catboost_reranker_all_hit_rate_at_5']:.3f}",
            )
            k2.metric(
                "CatBoost Moved @1 / @3 / @5",
                f"{nm['test_catboost_reranker_moved_station_hit_rate_at_1']:.3f} / "
                f"{nm['test_catboost_reranker_moved_station_hit_rate_at_3']:.3f} / "
                f"{nm['test_catboost_reranker_moved_station_hit_rate_at_5']:.3f}",
            )
            k3.metric(
                "Stay Same @1 / Pers. EB Moved @1",
                f"{nm['test_stay_same_all_hit_rate_at_1']:.3f} / "
                f"{nm['test_pers_eb_markov_moved_station_hit_rate_at_1']:.3f}",
            )
            k4.metric(
                "Пар Test (исключено батчей)",
                f"{int(nm['test_valid_pairs']):,}",
                delta=f"-{100.0 * float(nm['test_excluded_batch_share']):.2f}% батчей",
                delta_color="off",
            )
            ns_ex = select_next_station_examples(root, seed=seed)
            st.caption(
                "Стратифицированные примеры из полного Test (включая честный промах "
                "`Top-5 miss` "
                "и `unseen_user` = «нет валидной пары в Train»)."
            )
            if ns_ex.is_empty():
                st.info("В таблице Test нет строк, подходящих под демо-категории #6.")
            else:
                st.dataframe(
                    ns_ex.select(
                        "case_label",
                        pl.col("start_time")
                        .dt.strftime("%Y-%m-%d %H:%M:%S")
                        .alias("start_time_cst"),
                        "current_station_id",
                        "next_station_id",
                        "history_status",
                        "top_k_predictions",
                        "baseline_markov_top_k",
                        "hit_at_1",
                        "hit_at_3",
                        "hit_at_5",
                    ).to_pandas(),
                    width="stretch",
                )


def _render_tower_load(
    root: Path, statuses: dict[str, ArtifactStatus], default_station: int
) -> None:
    st.header("Почасовой прогноз загруженности БС (#7 — CatBoostRegressor)")
    if not _render_missing_guard(statuses, ("tower_load_test", "tower_load_metrics")):
        return

    tm = load_json_report(root, "tower_load_metrics")
    cfg = load_demo_config(root)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Общий Test MAE (2 707 БС)",
        f"{float(tm['model_metrics']['test']['mae']):.3f}",
        delta=f"-{float(tm['improvement_pct']['test']):.1f}% vs lag_168",
    )
    k2.metric("Отн. MAE к seasonal naive", f"{float(tm['mase']['test']):.3f}")
    k3.metric(
        "High-activity MAE (target ≥ 2)",
        f"{float(tm['high_activity_metrics']['test']['mae']):.3f}",
        delta=f"n = {int(tm['high_activity_metrics']['test']['n']):,} ст.-ч",
        delta_color="off",
    )
    k4.metric("Порог Train p90 (всех ст.-ч)", f"{float(tm['p90_threshold_train']):.1f}")

    st.caption(
        "Единица: уникальные абоненты, чья сессия пересекает час "
        "(косвенный прокси активности, не пропускная способность соты; "
        "68.4% Test — реконструированные нули `is_observed == False`, сохранены в "
        "ряде)."
    )

    sample_stations = sorted({default_station, 2473, 2743, 803, 1432, 2543})
    chosen_st = st.selectbox(
        "Выберите станцию (валидные координаты Шанхая)",
        sample_stations,
        index=sample_stations.index(default_station),
    )
    if chosen_st is None:
        return
    win, st_stats = load_tower_load_window(
        root, int(chosen_st), cfg.tower_load_window_start, cfg.tower_load_window_end
    )
    if win.is_empty():
        st.info(f"Для БС {chosen_st} нет записей в выбранном окне.")
        return

    st.info(
        f"Локальный Test MAE выбранной БС {chosen_st} (717 ч): "
        f"CatBoost = {st_stats['station_mae_model']:.3f} vs "
        f"Seasonal Naive = {st_stats['station_mae_baseline']:.3f} | "
        f"доля часов с 0 наблюдений = {100.0 * st_stats['station_zero_share']:.1f}%."
    )
    ts_labels = win["hour_start"].dt.strftime("%m-%d %H:%M").to_list()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts_labels,
            y=win["target"].to_list(),
            mode="lines",
            name=f"{DataOrigin.FACT.badge} Факт unique_users",
            line={"color": "#1F2937", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts_labels,
            y=win["pred"].to_list(),
            mode="lines",
            name=f"{DataOrigin.MODEL_FORECAST.badge} CatBoostRegressor",
            line={"color": "#2563EB", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts_labels,
            y=win["baseline_pred"].to_list(),
            mode="lines",
            name=f"{DataOrigin.BASELINE_FORECAST.badge} Seasonal Naive (lag_168)",
            line={"color": "#9CA3AF", "width": 1.4, "dash": "dot"},
        )
    )
    fig.update_layout(
        title=f"БС {chosen_st} (время журнала, Asia/Shanghai, без сдвига браузера)",
        xaxis_title="Час (ноябрь 2014)",
        yaxis_title="Уник. абонентов / час",
        height=420,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    st.plotly_chart(fig, width="stretch", key=f"tower_load_{chosen_st}")


def _render_anomalies(root: Path, statuses: dict[str, ArtifactStatus]) -> None:
    st.header("Аномалии передвижений и коллективный слой (#9)")
    if not _render_missing_guard(
        statuses,
        ("anomalies_user_test", "anomalies_outages_test", "anomalies_metrics"),
    ):
        return

    am = load_json_report(root, "anomalies_metrics")
    inc = load_anomaly_user_incidents(root)
    out = pl.read_parquet(root / ARTIFACT_BY_KEY["anomalies_outages_test"].rel_path)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Юзер-сигналов Test (5 каналов)",
        f"{int(am['test/user_incidents_total_5ch']):,}",
        delta=f"{inc['user_id'].n_unique()} аб. / 791 user-days",
        delta_color="off",
    )
    k2.metric(
        "Лок. провалов Test (2 ч)",
        f"{int(am['test/collective_local_outages_total'])}",
        delta=f"{out['station_id'].n_unique()} БС",
        delta_color="off",
    )
    n_spill_st = out.filter(pl.col("has_neighbor_spillover"))["station_id"].n_unique()
    k3.metric(
        "Со spillover на соседей [Гипотеза]",
        f"{int(am['test/collective_local_outages_with_spillover'])} ч",
        delta=f"{n_spill_st} БС",
        delta_color="off",
    )
    k4.metric(
        "Сбой 11–12 окт. (Val)",
        f"{int(am['val/collective_blackout_confirmed_hours'])} conf + "
        f"{int(am['val/collective_blackout_suspect_hours'])} susp / 24 ч",
        delta="0 FP вне окна",
        delta_color="off",
    )

    channels = sorted(inc["channel"].unique().to_list())
    sel_ch = st.selectbox("Фильтр по каналу детектора", ["Все каналы", *channels])
    shown = (
        inc
        if sel_ch in (None, "Все каналы")
        else inc.filter(pl.col("channel") == sel_ch)
    )

    st.subheader(
        f"{DataOrigin.DETECTOR_SIGNAL.badge} Примеры сигналов и конкурирующих гипотез"
    )
    st.dataframe(
        shown.head(30)
        .select(
            "channel",
            "incident_bin",
            "station_id",
            "prev_st",
            pl.col("score").round(2),
            pl.col("threshold").round(2),
            "segment_name",
            "observed_signals",
            "competing_hypotheses",
        )
        .to_pandas(),
        width="stretch",
    )

    st.subheader(
        f"{DataOrigin.SYNTHETIC.badge} Синтетические стресс-тесты "
        "S1–S6b (не реальные аварии)"
    )
    synth_rows = [
        {
            "Сценарий": "S1 low (λ=2..6, drop100)",
            "Метрика": "Recall (граница набл.)",
            "Значение": float(am["synthetic/s1_low_2_6_nn_spill100_drop100_recall"]),
        },
        {
            "Сценарий": "S1 med (λ=8..12, drop100)",
            "Метрика": "Recall",
            "Значение": float(am["synthetic/s1_med_8_12_nn_spill100_drop100_recall"]),
        },
        {
            "Сценарий": "S1 high (λ≥12, drop100)",
            "Метрика": "Recall",
            "Значение": float(am["synthetic/s1_high_12p_nn_spill100_drop100_recall"]),
        },
        {
            "Сценарий": "S2 чужой маршрут 2 ч",
            "Метрика": "Spatial recall (ограничение)",
            "Значение": float(am["synthetic/s2_foreign_route_2h_spatial_route_recall"]),
        },
        {
            "Сценарий": "S3 ночной сдвиг (безусл.)",
            "Метрика": "Temporal recall (ограничение)",
            "Значение": float(
                am["synthetic/s3_night_shift_uncond_temporal_context_recall"]
            ),
        },
        {
            "Сценарий": "S4 ping-pong A↔B",
            "Метрика": "Oscillation recall",
            "Значение": float(am["synthetic/s4_pingpong_ab_oscillation_recall"]),
        },
        {
            "Сценарий": "S5 выходной (ложные)",
            "Метрика": "Max 5ch FPR (ниже=лучше)",
            "Значение": float(am["synthetic/s5_weekend_k3_max_5ch_fpr"]),
        },
        {
            "Сценарий": "S6a скачок скорости",
            "Метрика": "Kinematic recall",
            "Значение": float(am["synthetic/s6a_kinematic_jump_kinematic_recall"]),
        },
        {
            "Сценарий": "S6b активное перекрытие",
            "Метрика": "Overlap recall",
            "Значение": float(am["synthetic/s6b_active_overlap_overlap_recall"]),
        },
    ]
    st.dataframe(pl.DataFrame(synth_rows).to_pandas(), width="stretch")


def _render_downtime(root: Path, statuses: dict[str, ArtifactStatus]) -> None:
    st.header("Тишина БС и Early Warning (#10)")
    if not _render_missing_guard(
        statuses, ("downtime_ew_test", "downtime_pred_test", "downtime_metrics")
    ):
        return

    dm = load_json_report(root, "downtime_metrics")
    cfg = load_demo_config(root)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Регрессия Test MAE (все / Активные)",
        f"{float(dm['test/all/catboost_v1/mae_min']):.1f} / "
        f"{float(dm['test/station_group/active/catboost_v1/mae_min']):.1f} мин",
        delta=(
            f"B2: {float(dm['test/all/B2/mae_min']):.1f} / "
            f"{float(dm['test/station_group/active/B2/mae_min']):.1f}"
        ),
        delta_color="off",
    )
    k2.metric(
        "CatBoost two-tier F1 (vs B2)",
        f"{float(dm['test/in_split/early_warning/catboost_two_tier/f1']):.3f}",
        delta=f"B2: {float(dm['test/in_split/early_warning/b2_two_tier/f1']):.3f}",
        delta_color="off",
    )
    ew_cb = "test/in_split/early_warning/catboost_two_tier"
    ew_b2 = "test/in_split/early_warning/b2_two_tier"
    cb_wrec = 100.0 * float(dm[f"{ew_cb}/watch_early_recall"])
    b2_wrec = 100.0 * float(dm[f"{ew_b2}/watch_early_recall"])
    cb_wprec = 100.0 * float(dm[f"{ew_cb}/watch_precision"])
    cb_adv = float(dm[f"{ew_cb}/median_advance_before_p90_min"])
    cb_apd = float(dm[f"{ew_cb}/alerts_per_day"])

    k3.metric(
        "Превентивный watch recall (vs B2)",
        f"{cb_wrec:.1f}%",
        delta=f"B2: {b2_wrec:.1f}% (prec {cb_wprec:.1f}%)",
        delta_color="off",
    )
    k4.metric(
        "Упреждение до P90 (среди ранних TP)",
        f"+{cb_adv:.0f} мин",
        delta=f"~{cb_apd:.0f} эпизодов с 1-м сигналом/день",
        delta_color="off",
    )

    valid_ids: set[int] | None = None
    if statuses["stations"].is_ok:
        st_df = pl.read_parquet(root / ARTIFACT_BY_KEY["stations"].rel_path)
        valid_ids = set(
            st_df.filter(pl.col("is_valid_shanghai_coord"))["station_id"].to_list()
        )
    hero = select_hero_downtime_episode(root, cfg, valid_station_ids=valid_ids)

    # Выбор станция -> эпизод (никогда не выгружаем 219k эпизодов в виджет!)
    station_choices = sorted(
        {
            *cfg.downtime_preferred_stations,
            int(hero["station_id"]) if hero is not None else 2743,
            909,
        }
    )
    sel_st = st.selectbox(
        "1. Выберите станцию (станция → эпизод)",
        station_choices,
        index=station_choices.index(int(hero["station_id"])) if hero is not None else 0,
    )
    if sel_st is None:
        return

    ep_df = (
        pl.scan_parquet(root / ARTIFACT_BY_KEY["downtime_ew_test"].rel_path)
        .filter(
            (pl.col("station_id") == int(sel_st))
            & (~pl.col("is_carried_over").fill_null(True))
            & pl.col("alerted").fill_null(False)
        )
        .sort("silence_start", descending=True)
        .head(40)
        .collect()
    )
    if ep_df.is_empty():
        st.info(f"Для БС {sel_st} нет новых ноябрьских эпизодов с сигналом.")
        return

    ep_ids = ep_df["episode_id"].to_list()
    default_idx = (
        ep_ids.index(str(hero["episode_id"]))
        if hero is not None and str(hero["episode_id"]) in ep_ids
        else 0
    )
    sel_ep = st.selectbox("2. Выберите эпизод тишины", ep_ids, index=default_idx)
    if sel_ep is None:
        return

    ep_row = ep_df.filter(pl.col("episode_id") == sel_ep).row(0, named=True)
    gt_label = format_downtime_ground_truth_label(ep_row["is_anomalous_prolonged"])
    sig_lvl = ep_row["first_signal_level"]
    sig_time = ep_row["first_signal_time"]
    obs_min = float(ep_row["ep_observed_duration_min"])
    p90_val = float(ep_row["threshold_p90"])
    p95_val = float(ep_row["threshold_p95"])
    st.markdown(
        f"**Эпизод `{sel_ep}`** • Группа: `{ep_row['station_group']}` • "
        f"Старт: `{ep_row['silence_start']}` • "
        f"Первый сигнал: **`{sig_lvl}`** в `{sig_time}` "
        f"(возраст `{ep_row['first_signal_elapsed_min']}` мин) • "
        f"Итог {DataOrigin.FACT.badge}: **{gt_label}** (`{obs_min:.0f}` мин) • "
        f"Контекст {DataOrigin.HYPOTHESIS.badge}: `{ep_row['context_hypothesis']}`."
    )

    traj = load_downtime_episode_trajectory(root, sel_ep)
    if traj.is_empty():
        st.warning(
            "Дискретные тики для выбранного эпизода не найдены в "
            "test_model_predictions."
        )
        return

    x_lbl = [
        f"{t.strftime('%m-%d %H:%M')}<br>(+{int(e)}м)"
        for t, e in zip(
            traj["prediction_time"].to_list(),
            traj["elapsed_min"].to_list(),
            strict=True,
        )
    ]
    cb_name = f"{DataOrigin.MODEL_FORECAST.badge} CatBoost: elapsed + прогноз остатка"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_lbl,
            y=traj["expected_total_catboost_min"].to_list(),
            mode="lines+markers",
            name=cb_name,
            line={"color": "#2563EB", "width": 2.5},
            marker={"size": 9},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_lbl,
            y=traj["expected_total_b2_min"].to_list(),
            mode="lines+markers",
            name=f"{DataOrigin.BASELINE_FORECAST.badge} B2: elapsed + прогноз остатка",
            line={"color": "#9CA3AF", "width": 1.8, "dash": "dash"},
            marker={"size": 7},
        )
    )
    fig.add_hline(
        y=p90_val,
        line_dash="dot",
        line_color="#F58518",
        annotation_text=f"KM P90 = {p90_val:.0f} мин",
    )
    fig.add_hline(
        y=p95_val,
        line_dash="dashdot",
        line_color="#E45756",
        annotation_text=f"KM P95 = {p95_val:.0f} мин (watch)",
    )
    fig.add_hline(
        y=obs_min,
        line_color="#111827",
        annotation_text=f"{DataOrigin.FACT.badge} Факт = {obs_min:.0f} мин",
    )
    fig.update_layout(
        title=f"Дискретные тики эпизода {sel_ep} (полная ожидаемая длительность, мин)",
        xaxis_title="Время прогноза (Asia/Shanghai) и накопленный возраст тишины",
        yaxis_title="Полная длительность тишины, мин",
        height=430,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    st.plotly_chart(fig, width="stretch", key=f"downtime_traj_{sel_ep}")


def _render_coherence_bridge(root: Path, statuses: dict[str, ArtifactStatus]) -> None:
    st.header("Согласованность #7 / #9 / #10 и мост популяций")
    cfg = load_demo_config(root)

    st.subheader("1. Реальный кейс полного согласия #7 + #9 + #10 (БС 909, 25 ноября)")
    c909 = load_coherent_station_summary(
        root, statuses, cfg.coherent_agreement_station_id, cfg.coherent_agreement_date
    )
    if c909:
        st.markdown(
            "Последняя сессия на БС 909 завершилась в `16:40:58` → **`#7`** "
            "показывает `0` "
            "уникальных пользователей в `17:00–20:00` → **`#10`** фиксирует эпизод "
            "`909:17059` "
            "(`16:45–20:45`, `alert` в `18:45`) → **`#9`** фиксирует один "
            "непрерывный провал "
            "в 2-часовых окнах `18:00` (доступно в `19:00`) и `19:00` (`obs_2h=0`, "
            "`spillover z=+5.03`)."
        )
        if "local_outages" in c909 and not c909["local_outages"].is_empty():
            st.dataframe(c909["local_outages"].to_pandas(), width="stretch")

    st.subheader("2. Контрпример различия метрик (БС 2743, 25 ноября 20:00)")
    st.markdown(
        "На БС 2743 в 2-ч окне `20:00` детектор **`#9`** видит `0` новых стартов "
        "(`obs_2h=0`), "
        "но **`#7`** видит `1` активного пользователя (длинная сессия "
        "`18:18–21:18`), поэтому "
        "**`#10`** корректно не фиксирует тишину. Это не противоречие, а разные "
        "определения сигнала."
    )

    st.subheader("3. Мост популяций и знаменателей (#4–#10)")
    st.dataframe(build_population_bridge().to_pandas(), width="stretch")

    st.subheader("4. Таблица доступности признаков «момент t → цель → ограничения»")
    st.dataframe(build_feature_availability_table().to_pandas(), width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Telecom RCA — Витрина сценариев (#11)",
        layout="wide",
    )
    root = _resolve_root()
    cfg = load_demo_config(root)

    st.sidebar.title("Витрина сценариев (#11)")
    if st.sidebar.button("Обновить статус артефактов", key="refresh_cache_btn"):
        st.cache_data.clear()

    statuses = _cached_statuses(str(root))
    n_ok = sum(s.is_ok for s in statuses.values())
    st.sidebar.metric("Готовность входов", f"{n_ok} / {len(statuses)}")
    if n_ok < len(statuses):
        st.sidebar.warning("Есть отсутствующие или устаревшие файлы — см. статус ниже.")

    screen = st.sidebar.radio("Раздел сценария", list(SCREENS), index=0)
    with st.sidebar.expander("Статус всех 25 входов", expanded=(n_ok < len(statuses))):
        st.dataframe(
            artifact_status_table(statuses)
            .select("task", "key", "state", "rows_or_keys")
            .to_pandas(),
            width="stretch",
        )

    if screen == SCREENS[0]:
        _render_overview_map(root, statuses)
    elif screen == SCREENS[1]:
        _render_clustering(root, statuses)
    elif screen == SCREENS[2]:
        _render_duration_and_next_station(root, statuses, seed=cfg.seed)
    elif screen == SCREENS[3]:
        _render_tower_load(
            root, statuses, default_station=cfg.tower_load_hero_station_id
        )
    elif screen == SCREENS[4]:
        _render_anomalies(root, statuses)
    elif screen == SCREENS[5]:
        _render_downtime(root, statuses)
    else:
        _render_coherence_bridge(root, statuses)


if __name__ == "__main__":
    main()
