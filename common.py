import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DATA = ROOT / "runtime"
OUT = ROOT / "reports"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
MODEL = "credit-g-risk"
SEED = 42
THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.20"))
MIN_F1 = float(os.getenv("MIN_VALID_F1", "0.50"))


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sample(name):
    return pd.read_csv(DATA / f"{name}.csv", index_col="row_id")


def features(frame):
    return frame.drop(columns=["bad", "personal_status"])


def scores(y, pred, prob):
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def tracking():
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{DATA}/mlflow.db")
    if mlflow.get_experiment_by_name(MODEL) is None:
        mlflow.create_experiment(MODEL, artifact_location=(DATA / "artifacts").as_uri())
    mlflow.set_experiment(MODEL)
    return mlflow.tracking.MlflowClient()


class NoVersion(RuntimeError):
    pass


def version(client, stage):
    rows = client.get_latest_versions(MODEL, stages=[stage])
    if not rows:
        raise NoVersion(f"No {stage} version")
    return rows[0].version


def load_model(number):
    import mlflow

    return mlflow.sklearn.load_model(f"models:/{MODEL}/{number}")
