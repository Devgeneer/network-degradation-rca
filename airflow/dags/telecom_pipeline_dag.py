from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="telecom_pipeline",
    description="Полный DVC-пайплайн проекта с записью результатов в MLflow",
    start_date=datetime(2014, 6, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    tags=["telecom", "etl"],
) as dag:
    BashOperator(
        task_id="dvc_repro",
        bash_command=(
            "set -euo pipefail && "
            "cd /opt/airflow/project && "
            "export PYTHONPATH=/opt/airflow/project/src && "
            "export PATH=/home/airflow/telecom-venv/bin:$PATH && "
            "dvc repro"
        ),
    )
