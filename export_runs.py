"""Экспорт протокола эксперимента без бинарных моделей и сырых признаков."""

from common import MODEL, OUT, save, tracking

client = tracking()
experiment = client.get_experiment_by_name(MODEL)
runs = client.search_runs([experiment.experiment_id], order_by=["start_time ASC"])
save(
    OUT / "mlflow.json",
    [
        {
            "name": r.info.run_name,
            "run_id": r.info.run_id,
            "status": r.info.status,
            "params": r.data.params,
            "metrics": r.data.metrics,
        }
        for r in runs
    ],
)
