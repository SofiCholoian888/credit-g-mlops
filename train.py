"""Локальный MLflow Registry. Модель B публикуется отдельно от выбора алгоритма."""

import sys

import joblib
import mlflow
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (
    DATA,
    MIN_F1,
    MODEL,
    OUT,
    SEED,
    features,
    read,
    sample,
    save,
    scores,
    tracking,
)


def evaluate(model):
    val = sample("validation")
    x = features(val)
    return scores(val.bad, model.predict(x), model.predict_proba(x)[:, 1])


def publish(model, stage, params):
    client = tracking()
    metrics = evaluate(model)
    if stage == "Staging" and metrics["f1"] < MIN_F1:
        raise ValueError(f"Validation failed: {metrics['f1']} < {MIN_F1}")
    with mlflow.start_run(run_name=stage) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "matrix"})
        mlflow.log_dict(metrics, "validation.json")
        if stage == "Staging":
            mlflow.log_artifact(str(OUT / "automl.csv"))
        mlflow.sklearn.log_model(model, "model", pip_requirements="requirements.txt")
        result = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL)
        client.transition_model_version_stage(
            MODEL, result.version, stage, archive_existing_versions=True
        )
        record = dict(
            version=result.version,
            stage=stage,
            run_id=run.info.run_id,
            validation=metrics,
            **params,
        )
        save(OUT / f"{stage.lower()}.json", record)
        print(record)


def baseline():
    client = tracking()
    if client.search_model_versions(f"name='{MODEL}'"):
        print("Registry already initialized")
        return
    df = sample("reference")
    x = features(df)
    prep = make_column_transformer(
        (
            OneHotEncoder(handle_unknown="ignore"),
            x.select_dtypes("object").columns.tolist(),
        ),
        (StandardScaler(), x.select_dtypes("number").columns.tolist()),
    )
    model = make_pipeline(
        prep,
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
    )
    publish(
        model.fit(x, df.bad),
        "Production",
        {"algorithm": "LogisticRegression", "class_weight": "balanced"},
    )


def automl():
    from pycaret.classification import ClassificationExperiment

    tracking()
    data = sample("current").drop(columns="personal_status")
    exp = ClassificationExperiment()
    exp.setup(
        data=data,
        target="bad",
        session_id=SEED,
        fold=5,
        fold_shuffle=True,
        train_size=0.8,
        normalize=True,
        n_jobs=1,
        html=False,
        verbose=False,
        log_experiment=True,
        experiment_name=MODEL,
        system_log=False,
    )
    best = exp.compare_models(
        include=["lr", "rf", "et", "lightgbm", "nb", "lda", "dt"],
        sort="F1",
        errors="raise",
        verbose=False,
    )
    board = exp.pull()
    print(board.to_string())
    board.to_csv(OUT / "automl.csv", index=False)
    final = exp.finalize_model(best)
    exp.save_model(final, str(DATA / "best_model"))
    save(
        DATA / "params.json",
        {"algorithm": type(best).__name__, **best.get_params(deep=False)},
    )


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        baseline()
    elif sys.argv[1] == "automl":
        automl()
    elif sys.argv[1] == "register":
        publish(
            joblib.load(DATA / "best_model.pkl"), "Staging", read(DATA / "params.json")
        )
