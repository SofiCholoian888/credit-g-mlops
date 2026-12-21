#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export AIRFLOW_HOME="$PWD/runtime/airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__ENABLE_XCOM_PICKLING=False
export AIRFLOW__WEBSERVER__WORKERS=1
exec .airflow/bin/airflow "$@"
