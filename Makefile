PY = .venv/bin/python
DAG = credit_g_retraining
DAY ?= 2025-01-02
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export OMP_NUM_THREADS = 1

.PHONY: setup init monitor demo test api mlflow prometheus
setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements.lock
	uv venv --python 3.11 .airflow
	uv pip install --python .airflow/bin/python apache-airflow==2.10.5 --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
	./airflow.sh db migrate

init:
	$(PY) prepare.py
	$(PY) train.py baseline

monitor: init
	$(PY) monitor.py

demo: init
	./airflow.sh dags test $(DAG) $(DAY)
	$(PY) export_runs.py

test:
	$(PY) -m pytest -q

api:
	$(PY) app.py

mlflow:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///$(CURDIR)/runtime/mlflow.db --host 127.0.0.1 --port 5051 --workers 1

prometheus:
	promtool check config monitoring/prometheus.yml
	prometheus --config.file=monitoring/prometheus.yml --storage.tsdb.path=runtime/prometheus --web.listen-address=127.0.0.1:9090
