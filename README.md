# network-degradation-rca
ML Engineer — Predictive Network Degradation & Root Cause

## Быстрый старт

Нужны Git и Python 3.12+ — весь проект и исследовательские ноутбуки работают в едином виртуальном окружении `.venv` через `requirements.txt`.

**1. Клонируйте репозиторий и создайте виртуальное окружение:**

Windows (PowerShell):
```powershell
git clone https://github.com/Devgeneer/network-degradation-rca.git
cd network-degradation-rca
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:
```bash
git clone https://github.com/Devgeneer/network-degradation-rca.git
cd network-degradation-rca
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Скачайте исходный датасет и запустите подготовку данных (ETL):**

```bash
python scripts/bootstrap.py
python -m telecom_ml.etl
```

- `python scripts/bootstrap.py` скачивает [архив Shanghai Telecom](https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view) в локальный кэш `.cache/datasets/`, проверяет SHA-256 и распаковывает 12 файлов `.xlsx` в `data/raw/`. Если архив уже скачан браузером, передайте путь вручную:
  ```bash
  python scripts/bootstrap.py --archive "/путь/к/Shanghai-Telcome-Six-Months-DataSet.zip"
  ```
- `python -m telecom_ml.etl` очищает данные и создаёт:
  - `data/processed/sessions.parquet` — очищенные и отсортированные сессии;
  - `data/processed/stations.parquet` — справочник известных базовых станций;
  - `reports/etl_report.json` — сводку показателей качества данных.

## Исследование данных и ноутбуки

После очистки в журнале осталось `6 949 752` сессии за июнь–ноябрь 2014 года (`9 739` абонентов, `3 042` известные базовые станции; при очистке удалено `2 055` совпадений по ключу сессии — `2 044` полных дубля строк и `11` кросс-батчевых совпадений с отличающейся датой выгрузки — а также `1 114` записей со стартом до 1 июня).

- [`notebooks/001_data_ingestion.ipynb`](notebooks/001_data_ingestion.ipynb) — разбор 12 исходных Excel-файлов, обоснование правил очистки ETL и проверка конвертации в Parquet.
- [`notebooks/002_eda.ipynb`](notebooks/002_eda.ipynb) — аудит качества данных и ограничений журнала: параллельные сессии (`14.3%`), срезы биллинга `07:00`/`23:00`, трёхчасовой потолок (`93 029` записей), правый край ноября (`3 676` записей), сбой сбора `11–12 октября` (`1 520` стартов, `4.4%` от обычной медианы), рост пропусков координат `station_id == -1` (`7.95% → 13.26%`), 33 станции вне Шанхая с восстановлением координат, а также ориентиры для модельных задач: медиана длительности (`729 с` на `Train` / `732 с` за полгода), точность повтора текущей БС (`59.35%` на `3 603 886` пригодных парах `Train`) и распределение расстояний при переходах.
- [`notebooks/002b_ts_diagnostics.ipynb`](notebooks/002b_ts_diagnostics.ipynb) — диагностика 15-минутной занятости БС (в сумме по всем известным станциям между `07:00–07:15` и `07:15–07:30` старты падают `988 → 362`, тогда как занятость растёт `992 → 1 113`), сопоставление общегородской и постанционной динамики, а также анализ длительности периодов тишины с учётом активности БС, времени суток и правого цензурирования.
- Иллюстрации ноутбуков 002 и 002b сохранены в [reports/figures/eda/](reports/figures/eda/)  
- [`notebooks/003_user_clustering.ipynb`](notebooks/003_user_clustering.ipynb) — пространственно-временная кластеризация абонентов (`PCA + K-Means, K = 5`) на 30-дневных профилях с Empirical Bayes сглаживанием и внешней проверкой на отложенном ноябре.

Чтобы воспроизвести исследование, выполните команды из раздела «Быстрый старт» и запустите все ячейки нужных ноутбуков в окружении `.venv`. Для `001_data_ingestion.ipynb` достаточно скачать исходные файлы командой `python scripts/bootstrap.py`.

## Проверка кода и тесты

Все проверки выполняются в том же активированном `.venv` (и автоматически запускаются в GitHub Actions CI на каждый PR):

```bash
ruff check --fix src scripts tests   # автоисправление импортов и замечаний линтера
ruff format src scripts tests        # форматирование кода
mypy                                 # проверка типов
pytest -q                            # запуск автотестов
```

Правила командной разработки, изоляции файлов по задачам и единого хронологического сплита описаны в [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Воспроизведение Issue #10: прогноз тишины БС

После общего ETL откройте `notebooks/010_downtime_prediction.ipynb`, выберите окружение проекта `.venv` и выполните все ячейки с чистого ядра. Необходимые локальные артефакты создаются автоматически: при отсутствии кэша обучается исходная конфигурация CatBoost v1, совместимая модель загружается. Неполный или несовместимый существующий кэш вызывает ошибку и не перезаписывается; для полного воспроизведения используйте чистый клон. Бинарные модели и Parquet в Git не хранятся. Метрики Validation находятся в `reports/downtime_metrics.json`, результаты оптимизации — в `reports/downtime_optimization_metrics.json`; основной моделью остаётся v1.

После выполнения ноутбука отдельно создайте ноябрьскую таблицу командой `python scripts/run_downtime_test.py` из корня проекта в том же окружении (PowerShell: `.\.venv\Scripts\python.exe scripts/run_downtime_test.py`). Результат — `data/artifacts/downtime/test_model_predictions.parquet`, диагностика — `test_metadata.json` рядом с ним. Используется непрерывная история с июня, прогнозы за [01.11.2014 00:00, 30.11.2014 21:00); последние три часа ноября исключены консервативно из-за неполноты наблюдения. Неизвестные цели остаются null. Исполнитель только загружает замороженную v1 и сохранённые baseline/пороги, без обучения, выбора параметров и оценки качества на Test. При повторном запуске совпадающие таблицы проверяются без перезаписи; несовпадение вызывает ошибку.

Для раннего оповещения (Early Warning), каузального контекста 5 ближайших валидных соседних БС и финальной оценки на `Test` выполните с чистого ядра [`notebooks/010b_downtime_early_warning.ipynb`](notebooks/010b_downtime_early_warning.ipynb) (логика — `src/telecom_ml/tasks/downtime_warning.py`). Ноутбук формирует витрины сигналов `data/artifacts/downtime/{val,test}_early_warning_signals.parquet`, графики в [`reports/figures/downtime/`](reports/figures/downtime/) и дополняет `reports/downtime_metrics.json` метриками `Test` и Early Warning.
