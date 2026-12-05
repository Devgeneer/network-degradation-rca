# Правила разработки и командной работы

Этот документ задаёт единые соглашения для параллельной разработки всех 5 ML-задач и дашборда без Git-конфликтов и утечек данных.

## 1. Изоляция задач без Git-конфликтов

Каждая задача (`<task>`, например `session_duration`, `next_station`, `tower_load`, `clustering`, `anomalies`, `downtime`) работает в изолированных путях:

| Артефакт / слой | Путь в репозитории | Хранение |
|---|---|---|
| Код задачи | `src/telecom_ml/tasks/<task>.py` | Git |
| Конфиг задачи | отдельная секция `<task>:` в `configs/params.yaml` | Git |
| Веса моделей, БД `Optuna`, витрины | `data/artifacts/<task>/` | `.gitignore` / DVC |
| Финальные метрики | `reports/<task>_metrics.json` | Git (`cache: false` в `dvc.yaml`) |
| Иллюстрации и графики | `reports/figures/<task>/` | Git |

Общие зависимости уже зафиксированы в `pyproject.toml` и `uv.lock`. Не добавляйте дублирующие пакеты без согласования и пересборки `uv.lock` через `uv lock`.

## 2. Правила ML и защита от утечек (Zero Data Leakage)

1. **Единый хронологический сплит (`telecom_ml.config`):**
   - Не хардкодьте даты разбиения в коде. Загружайте их через `load_common_config()`:
     - `Train`: `[2014-06-01 00:00:00, 2014-10-01 00:00:00)` — обучение моделей, скейлеров, матриц переходов и порогов.
     - `Validation`: `[2014-10-01 00:00:00, 2014-11-01 00:00:00)` **без окна сетевого сбоя сбора логов** `[2014-10-11 23:00:00, 2014-10-12 23:00:00)` — подбор гиперпараметров в `Optuna`, `early_stopping` и калибровка порогов.
     - `Test`: `[2014-11-01 00:00:00, 2014-12-01 00:00:00)` — строго однократная финальная оценка качества. **Категорически запрещено** передавать `Test` в `Optuna`, `early_stopping` или расчёт нормировок/квантилей.
   - Пример использования общих хелперов:
     ```python
     import polars as pl
     from telecom_ml.config import filter_split, load_common_config, set_global_seed

     common = load_common_config()
     set_global_seed(common.seed)

     sessions = pl.scan_parquet("data/processed/sessions.parquet")
     train_df = filter_split(sessions, common.splits, "train")
     val_df = filter_split(sessions, common.splits, "val", exclude_blackout=True)
     test_df = filter_split(sessions, common.splits, "test")
     ```

2. **Строгая каузальность признаков:**
   - Все исторические агрегаты пользователя и БС, скользящие окна, лаги нагрузки и матрицы переходов вычисляются **строго по событиям, завершившимся к моменту прогноза `t`** (`end_time <= t` для завершённых сессий).
   - Перекрывающиеся параллельные сессии одного абонента (`start_j <= start_i < end_j`) нельзя учитывать по их будущему `end_j` или `duration_sec`.

3. **Обработка неизвестных и битых координат БС:**
   - `station_id == -1` — маркер неизвестной станции (`UNKNOWN`), а **не физическая вышка**.
   - Разрывайте цепочки переходов $s_t \to s_{t+1}$, если между сессиями встретился `station_id == -1` (не склеивайте $s_{t-1} \to s_{t+1}$ через неизвестный сегмент).
   - Исключайте `station_id == -1` из расчёта загруженности вышек, пространственных карт и детекции периодов тишины/простоев.
   - Для географических расстояний проверяйте `is_valid_shanghai_coord` (либо используйте импутированные на `Train` координаты из `stations.parquet`).

4. **Воспроизводимость и трекинг (`MLflow` + `Optuna`):**
   - Фиксируйте `seed = 42` вызовом `set_global_seed(common.seed)` в начале каждой стадии.
   - Логируйте параметры, DVC-хэш данных, вложенные `Optuna` trials и финальные JSON-метрики (без `NaN`/`Inf`) через `telecom_ml.tracking`:
     ```python
     from pathlib import Path
     from telecom_ml.tracking import (
         create_optuna_study,
         make_mlflow_optuna_callback,
         save_and_log_metrics,
         start_task_run,
     )

     with start_task_run("telecom-session-duration", run_name="lgbm-hpo", params={"seed": 42}):
         study = create_optuna_study(
             study_name="session_duration_lgbm",
             direction="minimize",
             seed=42,
             storage_path=Path("data/artifacts/session_duration/optuna.db"),
         )
         study.optimize(objective, n_trials=30, callbacks=[make_mlflow_optuna_callback()])
         save_and_log_metrics(
             {"val_mae": study.best_value},
             Path("reports/session_duration_metrics.json"),
         )
     ```

## 3. Стиль кода, проверки и оформление PR

- **Версия языка:** Python `3.12`. Для публичных функций, датаклассов конфигураций и интерфейсов модулей обязательны аннотации типов.
- **Инструменты качества:** `ruff` (линтер и форматтер), `mypy` (проверка типов), `pytest` (автотесты).
- **Обязательные проверки перед открытием PR:**
  ```bash
  make format   # автоформатирование и исправление импортов
  make lint     # ruff check + ruff format --check + mypy
  make test     # запуск unit-тестов pytest
  ```
- **Оформление PR и ограничения:**
  - Заголовки, описания Pull Request и документацию пишем **на русском языке**.
  - Исследовательские ноутбуки коллег в `notebooks/` и корневой `requirements.txt` **не изменяем**.
  - Секреты (`.env`), локальные базы (`.mlflow/`, `mlruns/`) и тяжёлые бинарные данные не добавляются в Git.
