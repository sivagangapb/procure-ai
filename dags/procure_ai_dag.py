"""Airflow DAG: run the whole ProcureAI pipeline automatically every morning.

extract -> data quality -> quality gate -> load to Snowflake -> retrain ML models
"""
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PROJECT = Path(__file__).resolve().parents[1]   # the procure-ai folder


def step(script: str) -> str:
    """Shell command that runs one of our Python scripts inside the project environment."""
    return f"cd '{PROJECT}' && uv run python src/{script}"


with DAG(
    dag_id="procure_ai_daily",
    description="Daily purchasing data pipeline: quality checks, Snowflake load, ML",
    start_date=datetime(2026, 12, 1),
    schedule="0 6 * * *",          # every day at 06:00
    catchup=False,                 # don't run all missed days since start_date
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["procurement", "data-quality", "ml"],
) as dag:

    extract = BashOperator(
        task_id="extract_data",
        bash_command=step("generate_data.py"),      # simulates the daily ERP export
    )
    data_quality = BashOperator(
        task_id="data_quality",
        bash_command=step("data_quality.py"),       # profile -> clean -> before/after report
    )
    quality_gate = BashOperator(
        task_id="quality_gate",
        bash_command=step("quality_gate.py"),       # STOP the pipeline if cleaning didn't work
    )
    load = BashOperator(
        task_id="load_snowflake",
        bash_command=step("load_snowflake.py"),     # RAW / CLEAN / ANALYTICS
    )
    train = BashOperator(
        task_id="train_models",
        bash_command=step("train_models.py"),       # retrain + write predictions back
    )

    extract >> data_quality >> quality_gate >> load >> train