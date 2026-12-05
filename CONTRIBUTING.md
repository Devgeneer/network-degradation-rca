# Правила разработки и командной работы

Этот документ задаёт единые соглашения для совместной работы над проектом в общем виртуальном окружении `.venv` (`requirements.txt`) без конфликтов в Git и утечек данных.

## 1. Единое окружение и изоляция задач

Все участники (и исследовательские ноутбуки в `notebooks/`, и модули в `src/telecom_ml/`) используют одно виртуальное окружение `.venv`, установленное через `pip install -r requirements.txt` (включая локальный пакет `-e .`). Не добавляйте новые зависимости без согласования и обновления `requirements.txt`.

Каждая задача (`<task>`, например `eda`, `session_duration`, `next_station`, `tower_load`, `clustering`, `anomalies`, `downtime`) хранит свои файлы в отдельных путях, чтобы параллельные PR не конфликтовали:

| Артефакт / слой | Путь в репозитории | Хранение |
|---|---|---|
| Код задачи | `src/telecom_ml/tasks/<task>.py` (`python -m telecom_ml.tasks.<task>`) | Git |
| Конфиг задачи | отдельная секция `<task>:` в `configs/params.yaml` | Git |
| Модели, БД `Optuna`, витрины для дашборда | `data/artifacts/<task>/` | `.gitignore` |
| Финальные метрики | `reports/<task>_metrics.json` | Git |
| Иллюстрации и графики | `reports/figures/<task>/` | Git |

Ориентир по ресурсам: выполнение одной задачи не должно превышать **~5–10 минут и 6 ГБ RAM** на обычном ноутбуке, чтобы каждый участник и проверяющий могли воспроизвести результаты локально.

## 2. Правила ML и защита от утечек (Zero Data Leakage)

1. **Единый хронологический сплит (`telecom_ml.config`):**
   - Не хардкодьте даты разбиения в коде. Загружайте их через `load_common_config()`:
     - `Train`: `[2014-06-01 00:00:00, 2014-10-01 00:00:00)` — обучение моделей, скейлеров, матриц переходов и порогов.
     - `Validation`: `[2014-10-01 00:00:00, 2014-11-01 00:00:00)` **без окна сетевого сбоя сбора логов** `[2014-10-11 23:00:00, 2014-10-12 23:00:00)` — подбор гиперпараметров в `Optuna`, `early_stopping` и калибровка порогов.
     - `Test`: `[2014-11-01 00:00:00, 2014-12-01 00:00:00)` — строго однократная финальная оценка качества (при оценке длительности сессий учитывайте правую цензуру хвоста `>= 2014-11-30 21:00:00` через `is_right_censored_window` или `exclude_right_censored=True`). **Категорически запрещено** передавать `Test` в `Optuna`, `early_stopping` или расчёт нормировок/квантилей.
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
   - Перекрывающиеся параллельные сессии одного абонента (`start_j <= start_i < end_j`), включая синхронные мульти-bearer старты в одну секунду (`is_simultaneous_start`), нельзя учитывать по их будущему `end_j` или `duration_sec`, а в цепочках переходов `next_station` они не должны порождать фиктивные `0s`-самопереходы.

3. **Обработка неизвестных и битых координат БС:**
   - `station_id == -1` — маркер неизвестной станции (`UNKNOWN`), а **не физическая вышка**.
   - Разрывайте цепочки переходов $s_t \to s_{t+1}$, если между сессиями встретился `station_id == -1` (не склеивайте $s_{t-1} \to s_{t+1}$ через неизвестный сегмент).
   - Исключайте `station_id == -1` из расчёта загруженности вышек, пространственных карт и детекции периодов тишины/простоев.
   - Для географических расстояний и карт учитывайте `is_valid_shanghai_coord` (для 33 станций с ошибочными координатами вне Шанхая в `stations.parquet` уже рассчитаны оценки `imputed_lat`, `imputed_lon`).
   - Классификация расчётных колонок `sessions.parquet` по допустимости использования в моделях:
     - **Строго каузальные на момент `start_time` (безопасные признаки):** `sec_to_07h_rollover`, `sec_to_23h_rollover`, `sec_to_tariff_rollover`.
     - **Служебные маски периодов (для фильтрации сплитов/оценки, не как признаки):** `is_collection_blackout`, `is_right_censored_window`.
     - **Постфактум / зависящие от `end_time` (запрещены как входные признаки текущей сессии):** `duration_sec`, `is_capped_3h` (`10 795..10 805` с), `is_over_3h` (`> 10 805` с), а также `is_simultaneous_start` (после дедупликации физических сессий зависит от `end_1 != end_2`). При одинаковом `(user_id, start_time)` строки в таблице упорядочены по будущему `end_time` — **никогда** не используйте физический порядок строк или `shift` внутри одной секунды старта.

4. **Воспроизводимость метрик и `Optuna` (`telecom_ml.tracking`):**
   - Фиксируйте `seed = 42` вызовом `set_global_seed(common.seed)`.
   - Сохраняйте финальные JSON-метрики (с проверкой отсутствия `NaN`/`Inf`) через `save_metrics()` и создавайте воспроизводимые исследования `Optuna` через `create_optuna_study()`:
     ```python
     from pathlib import Path
     from telecom_ml.tracking import create_optuna_study, save_metrics

     study = create_optuna_study(
         study_name="session_duration_lgbm",
         direction="minimize",
         seed=42,
         storage_path=Path("data/artifacts/session_duration/optuna.db"),
     )
     study.optimize(objective, n_trials=30)
     save_metrics(
         {"val_mae": study.best_value},
         Path("reports/session_duration_metrics.json"),
     )
     ```

## 3. Стиль кода, проверки и оформление PR

- **Версия языка:** Python `3.12+`. Для публичных функций, датаклассов конфигураций и интерфейсов модулей обязательны аннотации типов.
- **Инструменты качества:** `ruff` (линтер и форматтер), `mypy` (проверка типов), `pytest` (автотесты).
- **Обязательные проверки перед открытием PR:**
  ```bash
  ruff check --fix src scripts tests
  ruff format src scripts tests
  mypy
  pytest -q
  ```
- **Оформление PR и ограничения:**
  - Заголовки, описания Pull Request и документацию пишем **на русском языке**.
  - Исследовательские ноутбуки коллег в `notebooks/` не ломаем.
  - Секреты (`.env`), кэш загрузки (`.cache/`) и тяжёлые бинарные данные не добавляются в Git (видео для защиты выкладывается на внешний сервис со ссылкой в `README.md`).
