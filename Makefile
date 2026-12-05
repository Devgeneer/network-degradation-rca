PYTHON ?= python3
COMPOSE ?= docker compose
UV ?= uv
ARCHIVE ?=

.PHONY: help prepare bootstrap up down run status logs setup run-local lint format test

help:
	@printf '%s\n' \
	  'make bootstrap — скачать данные в кэш и запустить сервисы' \
	  'make bootstrap ARCHIVE="/path/dataset.zip" — использовать локальный архив' \
	  'make run — запустить весь DVC-пайплайн через Airflow' \
	  'make status / make logs — состояние и логи сервисов' \
	  'make down / make up — остановить / запустить без удаления данных' \
	  'make setup / make run-local / make test — разработка без Docker' \
	  'make lint / make format — проверка типов, стиля и автоформатирование кода'

prepare:
	$(PYTHON) scripts/bootstrap.py --env-only
ifneq ($(strip $(ARCHIVE)),)
	$(PYTHON) scripts/bootstrap.py --archive "$(ARCHIVE)"
else
	$(COMPOSE) run --build --rm --no-deps dataset
endif

bootstrap: prepare
	$(MAKE) up

up:
	$(COMPOSE) up --build --detach --wait --wait-timeout 300

down:
	$(COMPOSE) down

run:
	$(COMPOSE) exec -T airflow-scheduler airflow dags trigger telecom_pipeline

status:
	$(COMPOSE) ps
	$(COMPOSE) exec -T airflow-scheduler airflow dags list-runs -d telecom_pipeline

logs:
	$(COMPOSE) logs --tail=100 --follow

setup:
	UV_PROJECT_ENVIRONMENT=.venv-etl $(UV) sync --frozen --extra data --extra test --extra dev --python 3.12

run-local:
ifneq ($(strip $(ARCHIVE)),)
	.venv-etl/bin/python scripts/bootstrap.py --archive "$(ARCHIVE)"
else
	.venv-etl/bin/python scripts/bootstrap.py --cache-dir .cache/datasets --if-missing
endif
	PATH="$(CURDIR)/.venv-etl/bin:$$PATH" .venv-etl/bin/python -m dvc repro

lint:
	.venv-etl/bin/ruff check src scripts tests airflow/dags
	.venv-etl/bin/ruff format --check src scripts tests airflow/dags
	.venv-etl/bin/mypy

format:
	.venv-etl/bin/ruff check --fix src scripts tests airflow/dags
	.venv-etl/bin/ruff format src scripts tests airflow/dags

test:
	.venv-etl/bin/python -m pytest -q
