"""Ежедневная проверка размеченного батча. ML и Airflow используют разные venv."""

from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

ROOT = Path(__file__).resolve().parents[1]

with DAG(
    "credit_g_retraining",
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    tags=["credit-g"],
) as dag:

    def task(name, command):
        return BashOperator(
            task_id=name,
            cwd=str(ROOT),
            skip_on_exit_code=42,
            bash_command=f"exec .venv/bin/python {command}",
            env={
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
            append_env=True,
        )

    monitor = task("monitor_drift", "monitor.py")
    gate = task("check_psi", "monitor.py --check")
    train = task("pycaret_automl", "train.py automl")
    stage = task("register_staging", "train.py register")
    replay = task("flask_ab", "experiment.py replay")
    decide = task("evaluate_and_promote", "experiment.py analyze")
    monitor >> gate >> train >> stage >> replay >> decide
