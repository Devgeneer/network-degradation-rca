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
