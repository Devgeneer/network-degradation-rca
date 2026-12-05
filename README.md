# network-degradation-rca
ML Engineer — Predictive Network Degradation &amp; Root Cause

## Первый запуск

**macOS / Linux:** нужны Git, Python 3.10+, `make` и запущенный
[Docker Desktop](https://www.docker.com/products/docker-desktop/)
или Docker Engine с Compose v2.
**Windows:** сначала выполните настройку WSL2 ниже. Команды `make` в обычном
PowerShell / CMD не поддерживаются — запускайте их в терминале Ubuntu.
Airflow, DVC, MLflow и зависимости проекта установятся автоматически в Docker.

<details>
<summary><strong>Windows: настройка один раз перед первым запуском</strong></summary>

1. В PowerShell **от имени администратора** установите Ubuntu в WSL:

   ```powershell
   wsl --install -d Ubuntu
   wsl --update
   ```

   Перезагрузите компьютер, если Windows попросит. Откройте **Ubuntu** из меню
   «Пуск» и создайте обычного Linux-пользователя. В PowerShell проверьте
   `wsl -l -v`: у Ubuntu должна быть версия `2`. Если указана `1`, выполните
   `wsl --set-version Ubuntu 2`.

2. Установите и откройте
   [Docker Desktop для Windows](https://docs.docker.com/desktop/setup/install/windows-install/).
   В Settings → General выберите **Use WSL 2 based engine**, а в
   Settings → Resources → WSL Integration включите **Ubuntu** и нажмите
   Apply. Нужен режим **Linux containers**, не Windows containers.
   Не устанавливайте отдельный Docker Engine внутри Ubuntu.

3. Дальше — **только в терминале Ubuntu**:

   ```bash
   sudo apt-get update
   sudo apt-get install -y git make python3
   docker info
   docker compose version
   mkdir -p ~/projects
   cd ~/projects
   ```

   Если `docker info` выдаёт ошибку, проверьте, что Docker Desktop запущен,
   а интеграция с Ubuntu включена. Клонируйте проект в `~/projects`,
   **не в `/mnt/c/...`, OneDrive или папку Windows**.
   Остальные команды, включая `make bootstrap`, запускайте без `sudo`.
   Интерфейсы Airflow и MLflow открываются в обычном браузере Windows.

Официальные инструкции:
[установка WSL](https://learn.microsoft.com/en-us/windows/wsl/install),
[интеграция Docker с WSL2](https://docs.docker.com/desktop/features/wsl/).
WSL должен соответствовать актуальным требованиям Docker Desktop.

</details>

**1. Скачайте проект:**

```bash
git clone https://github.com/Devgeneer/network-degradation-rca.git
cd network-degradation-rca
```

**2. Запустите окружение и пайплайн:**

```bash
make bootstrap
make run
```

Первая команда сама скачает
[архив из Google Drive](https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view),
проверит SHA-256, распакует данные, создаст настройки и запустит сервисы.
Первый запуск требует интернета и может занять несколько минут.
ZIP сохраняется в Docker volume `dataset-cache`: повторный bootstrap
проверяет кэш и использует его без повторного скачивания.
Вторая команда поставит пайплайн в очередь.

**3. Откройте интерфейсы:**

| Адрес | Что смотреть |
|---|---|
| [Airflow](http://127.0.0.1:8080) | DAG `telecom_pipeline`: статус запуска и логи |
| [MLflow](http://127.0.0.1:5001) | Эксперимент `telecom-etl`: метрики и отчёт |

Логин Airflow — **`admin`**. Пароль — значение `AIRFLOW_ADMIN_PASSWORD`
в файле `.env` в корне проекта: откройте его в редакторе.
Файл создаётся автоматически; не отправляйте его в Git или общий чат.

Запуск закончен, когда в Airflow статус DAG стал **`success`**.
Результаты ETL: `data/processed/sessions.parquet`,
`data/processed/stations.parquet` и `reports/etl_report.json`.
Сейчас пайплайн содержит **ETL**; стадии обучения и другие задачи добавляются
командой по мере реализации.

## Следующие запуски

Все команды выполняются из каталога проекта.

```bash
make up       # включить окружение
make run      # запустить пайплайн
make status   # посмотреть состояние
make down     # выключить окружение, сохранив данные
```

Данные, кэш архива, пароли, история Airflow и эксперименты MLflow сохраняются после
`make down`. **Не используйте `docker compose down -v`: эта команда удалит
тома с кэшем, историей и артефактами.**
Если код, параметры и данные не изменились, DVC пропустит пересчёт — это
нормально, новый эксперимент MLflow в таком случае не создаётся.

## Если не запускается

| Проблема | Что сделать |
|---|---|
| Docker недоступен | Откройте Docker Desktop и дождитесь его запуска |
| Порт уже занят | В `.env` поменяйте `AIRFLOW_PORT=18080` или `MLFLOW_PORT=15001`, затем `make up`; открывайте новый порт |
| Google Drive недоступен или ограничил скачивания | Повторите `make bootstrap` позже либо скачайте ZIP браузером и укажите `ARCHIVE`, как показано ниже |
| Ошибка SHA-256 | Неверный скачанный ZIP не попадает в кэш; повторите bootstrap. Повреждённый кэш автоматически скачивается заново |
| `make: command not found` в Windows | Выполняйте команды в Ubuntu WSL2; установите `make` по инструкции выше |
| Ошибка доступа к файлам в WSL / Linux | Работайте обычным пользователем без `sudo`; удалите `.env` и повторите `make bootstrap`, чтобы `AIRFLOW_UID` определился под ваш режим Docker |
| Сервис не стал готов или DAG завершился ошибкой | `make logs` для сервисов; в Airflow откройте запуск → задачу `dvc_repro` → Logs |
| Процесс завершился с кодом 137 | Проверьте доступную память Docker и другие контейнеры; увеличьте выделенную Docker память |

Повторный `make bootstrap` не меняет существующий `.env` и не перезаписывает
изменённые XLSX. Для использования уже скачанного ZIP без обращения к Google
Drive остаётся альтернативная команда:

```bash
make bootstrap ARCHIVE="/полный/путь/Shanghai-Telcome-Six-Months-DataSet.zip"
```

В WSL путь к файлу из Windows выглядит как `/mnt/c/Users/имя/Downloads/архив.zip`,
не `C:\Users\...`. Проект при этом оставьте в `~/projects`.
Режим `ARCHIVE` читает локальный ZIP и не копирует его в Docker-кэш.
Окружение предназначено для локальной работы, интерфейсы доступны только
на localhost. Настройка GitHub Actions — отдельная задача.

## Разработка

Код — `src/telecom_ml/` (задачи — `src/telecom_ml/tasks/<task>.py`), параметры —
`configs/params.yaml`, стадии — `dvc.yaml`. Правила изоляции задач, единого
временного сплита без утечек, трекинга `MLflow` + `Optuna` и оформления PR
описаны в [`CONTRIBUTING.md`](CONTRIBUTING.md).
Добавляйте `cmd`, `deps`, `params`, `outs`, связывая стадии
зависимостями на выходные файлы. `make run` выполняет **весь** DVC-граф;
новые стадии подхватываются без изменения DAG.
Для MLflow используйте `MLFLOW_TRACKING_URI`, уже заданный в контейнере.
Ноутбуки и их `requirements.txt` не изменяются.

Необязательно: для разработки без Docker установите Python 3.12 и
[uv](https://docs.astral.sh/uv/), затем:

```bash
make setup       # создать отдельное окружение .venv-etl
make lint        # проверить стиль кода (ruff) и типы (mypy)
make format      # отформатировать код через ruff
make test        # запустить тесты
make run-local   # при необходимости скачать данные в .cache/datasets и выполнить DVC-пайплайн
```

Для локального ZIP в режиме без Docker можно передать
`make run-local ARCHIVE="/путь/к/архиву.zip"`.
Для записи в Docker MLflow:
`MLFLOW_TRACKING_URI=http://127.0.0.1:5001 make run-local`.
Без этой переменной используется отдельная локальная база `.mlflow/mlflow.db`
и каталог `mlruns/`.
Не запускайте локальный DVC одновременно с DAG.
После изменения зависимостей обновите `pyproject.toml` и `uv.lock` через uv,
затем выполните `make setup` и `make up`.
Общий DVC remote пока не настроен: каждый участник готовит данные локально.

<details>
<summary>Правила обработки данных и устройство окружения</summary>

## Подготовка данных

ETL читает 12 файлов `.xlsx` из `data/raw/`, объединяет и глобально удаляет
дубликаты физических сессий по `(user_id, start_time, end_time, latitude, longitude)`,
включая повторные выгрузки одной сессии с разными датами экспорта `month`/`date`.
Время определяется по самим данным,
а не по имени файла. Даты Excel округляются до секунды; нулевые сессии
сохраняются, отрицательные длительности и неполный час до 1 июня исключаются.

Результаты:

- `data/processed/sessions.parquet` — сессии, отсортированные по пользователю
  и времени, с длительностью и флагами длительных сессий и провала сбора;
- `data/processed/stations.parquet` — стабильные ID координат и справочник
  станций;
- `reports/etl_report.json` — показатели качества и количество строк на этапах.

Строки без одной или обеих координат сохраняются с `station_id = -1`: это
признак неизвестной станции, а не отдельная вышка. Координаты вне заданного в
`configs/params.yaml` прямоугольника Шанхая помечаются как недостоверные.
Прямоугольник использует [опубликованные городом границы](https://english.shanghai.gov.cn/en-Overview/20231209/705180b43f794c1ca43f4d1ddaa049a2.html)
и является приближением, а не проверкой по административному полигону.
Для них в справочнике дополнительно указывается взвешенная по числу переходов
пространственная медиана соседних известных станций из последовательных
переходов за менее чем 60 секунд **только на train**. Неизвестная станция разрывает цепочку;
при недостатке наблюдений приближённые координаты остаются пустыми. Эти
оценки не являются проверенными координатами вышек.
Флаг `is_capped_3h` означает длительность от 10 795 секунд и не доказывает
принудительное завершение сессии: в данных встречаются сессии длиннее трёх часов.

SHA-256 архива:
`2befb86ce82bb5fc4ec17c95c5db3ff5e3cc563b11f06f81ac7c6adbd7d90edb`.

### Постоянное хранение в Docker Compose

Каталог репозитория монтируется в контейнеры, поэтому данные, результаты,
отчёты и DVC-кэш остаются на хосте. Volume `dataset-cache` содержит проверенный
исходный ZIP. Именованные volumes `airflow-db`,
`airflow-logs` и `mlflow-data` сохраняют metadata Airflow, логи и базу с
артефактами MLflow при перезапуске и обычном `docker compose down`. Не
используйте `docker compose down -v`, если эти данные нужно сохранить.
Для Airflow используется PostgreSQL и `LocalExecutor`; ML-зависимости
установлены в отдельном окружении от Airflow. Для экономии памяти количество
процессов Airflow ограничено, а выполнение фоновых заданий MLflow отключено;
запись экспериментов, метрик и артефактов при этом доступна.

Этот Compose предназначен для локальной разработки: интерфейсы открыты только
на localhost, MLflow не настроен для многопользовательской аутентификации.
Смените конфигурацию безопасности перед развёртыванием вне локальной машины.

</details>
