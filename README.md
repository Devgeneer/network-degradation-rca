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

## Исследование данных  

- [Первичное исследование и конвертация](notebooks/001_data_ingestion.ipynb) - схема исходных Excel файлов, проверка сохранения записей при конвертации в Parquet и сравнение скорости чтения форматов.  
- [Разведочный анализ данных](notebooks/002_eda.ipynb) - проверка очищенной таблицы, временное покрытие журнала, длительности сессий, координаты и активность пользователей.

Для воспроизведения EDA выполните команды подготовки данных из раздела "Быстрый старт", откройте `002_eda.ipynb` и запустите все ячейки в окружении проекта. Ноутбук `001_data_ingestion.ipynb` можно воспроизвести отдельно.

## Проверка кода и тесты

Все проверки выполняются в том же активированном `.venv` (и автоматически запускаются в GitHub Actions CI на каждый PR):

```bash
ruff check --fix src scripts tests   # автоисправление импортов и замечаний линтера
ruff format src scripts tests        # форматирование кода
mypy                                 # проверка типов
pytest -q                            # запуск автотестов
```

Правила командной разработки, изоляции файлов по задачам и единого хронологического сплита описаны в [`CONTRIBUTING.md`](CONTRIBUTING.md).
