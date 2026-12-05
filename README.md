# network-degradation-rca
ML Engineer — Predictive Network Degradation &amp; Root Cause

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

## Проверка кода и тесты

Все проверки выполняются в том же активированном `.venv` (и автоматически запускаются в GitHub Actions CI на каждый PR):

```bash
ruff check --fix src scripts tests   # автоисправление импортов и замечаний линтера
ruff format src scripts tests        # форматирование кода
mypy                                 # проверка типов
pytest -q                            # запуск автотестов
```

Правила командной разработки, изоляции файлов по задачам и единого хронологического сплита описаны в [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Правила обработки данных (ETL)

ETL читает 12 файлов `.xlsx` из `data/raw/`, объединяет и глобально удаляет дубликаты физических сессий по `(user_id, start_time, end_time, latitude, longitude)`, включая повторные выгрузки одной сессии с разными датами экспорта `month`/`date`. Время определяется по самим данным, а не по имени файла. Даты Excel округляются до секунды; нулевые сессии сохраняются, отрицательные длительности и неполный час до 1 июня исключаются.

Строки без одной или обеих координат сохраняются с `station_id = -1`: это признак неизвестной станции, а не отдельная вышка. Координаты вне заданного в `configs/params.yaml` прямоугольника Шанхая помечаются флагом `is_valid_shanghai_coord = False` (прямоугольник опирается на [опубликованные городом границы](https://english.shanghai.gov.cn/en-Overview/20231209/705180b43f794c1ca43f4d1ddaa049a2.html)). Для таких станций в `stations.parquet` вычисляется взвешенная по числу переходов пространственная медиана соседних валидных станций по последовательным хэндоверам `< 60 с` **только на периоде `Train`** (`imputed_lat`, `imputed_lon`). Неизвестная станция (`-1`) разрывает цепочку. Флаг `is_capped_3h` означает длительность от `10 795` секунд, а `is_collection_blackout` помечает окно сетевого сбоя сбора логов `2014-10-11 23:00 .. 2014-10-12 23:00`.

SHA-256 исходного архива: `2befb86ce82bb5fc4ec17c95c5db3ff5e3cc563b11f06f81ac7c6adbd7d90edb`.
