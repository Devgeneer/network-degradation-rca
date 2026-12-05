FROM apache/airflow:2.10.5-python3.12

USER root
COPY --from=ghcr.io/astral-sh/uv:0.11.20 /uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system safe.directory /opt/airflow/project \
    && mkdir -p /opt/telecom-build /home/airflow/mlflow /home/airflow/datasets \
    && chown -R airflow:root /opt/telecom-build /home/airflow/mlflow /home/airflow/datasets \
    && chmod 0775 /home/airflow/mlflow /home/airflow/datasets

USER airflow
COPY --chown=airflow:root pyproject.toml /opt/telecom-build/pyproject.toml
COPY --chown=airflow:root uv.lock /opt/telecom-build/uv.lock
COPY --chown=airflow:root src /opt/telecom-build/src
WORKDIR /opt/telecom-build
RUN UV_PROJECT_ENVIRONMENT=/home/airflow/telecom-venv UV_PYTHON_DOWNLOADS=never \
    uv sync --frozen --no-dev --extra data --python 3.12 --no-cache
WORKDIR /opt/airflow
