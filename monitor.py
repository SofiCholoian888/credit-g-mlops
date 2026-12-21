"""Мониторинг по размеченному окну и проверка условия для DAG."""

import hashlib
import sys

import numpy as np
from sklearn.metrics import confusion_matrix

from common import (
    DATA,
    OUT,
    THRESHOLD,
    features,
    load_model,
    read,
    sample,
    save,
    scores,
    tracking,
    version,
)


def psi(reference, current):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
    bins = [-np.inf, *edges, np.inf]

    def freq(values):
        counts = np.histogram(values, bins=bins)[0] + 0.5
        return counts / counts.sum()

    p, q = freq(reference), freq(current)
    return float(((q - p) * np.log(q / p)).sum())


def fairness(df, pred):
    sex = df.personal_status.str.extract(r"^(female|male) ", expand=False)
    if sex.isna().any() or sex.nunique() != 2:
        raise ValueError("Expected both known sex groups")
    groups = {}
    for label in ["female", "male"]:
        mask = sex == label
        tn, fp, fn, tp = confusion_matrix(
            df.bad[mask], pred[mask], labels=[0, 1]
        ).ravel()
        groups[label] = {
            "n": int(mask.sum()),
            "bad": int(tp + fn),
            "flagged": float(pred[mask].mean()),
            "tpr": float(tp / (tp + fn)),
            "fpr": float(fp / (fp + tn)),
        }
    groups["abs_gap"] = {
        k: abs(groups["female"][k] - groups["male"][k])
        for k in ["flagged", "tpr", "fpr"]
    }
    return groups


def drift_report(ref, cur):
    from evidently import ColumnMapping
    from evidently.metrics import DataDriftTable
    from evidently.report import Report

    report = Report(
        metrics=[
            DataDriftTable(num_stattest="ks", cat_stattest="z", stattest_threshold=0.05)
        ]
    )
    mapping = ColumnMapping(
        target=None, numerical_features=["age"], categorical_features=["bad"]
    )
    report.run(
        reference_data=ref[["age", "bad"]],
        current_data=cur[["age", "bad"]],
        column_mapping=mapping,
    )
    report.save_html(str(DATA / "evidently.html"))
    columns = report.as_dict()["metrics"][0]["result"]["drift_by_columns"]
    return {
        key: {k: col[k] for k in ("stattest_name", "drift_score", "drift_detected")}
        for key, col in columns.items()
    }


def needs_training(value, threshold, batch, done):
    return value > threshold and batch != done


def monitor():
    ref, cur = sample("reference"), sample("current")
    number = version(tracking(), "Production")
    model = load_model(number)
    x = features(cur)
    pred = np.asarray(model.predict(x))
    age_psi = psi(ref.age, cur.age)
    batch = hashlib.sha256((DATA / "current.csv").read_bytes()).hexdigest()
    done = read(DATA / "completed.json") if (DATA / "completed.json").exists() else None
    result = {
        "version": number,
        "age_psi": age_psi,
        "threshold": THRESHOLD,
        "batch": batch,
        "retrain": needs_training(age_psi, THRESHOLD, batch, done),
        "reference": {"age": ref.age.mean(), "bad": ref.bad.mean(), "n": len(ref)},
        "current": {"age": cur.age.mean(), "bad": cur.bad.mean(), "n": len(cur)},
        "evidently": drift_report(ref, cur),
        "fairness": fairness(cur, pred),
        "metrics": scores(cur.bad, pred, model.predict_proba(x)[:, 1]),
    }
    save(OUT / "monitor.json", result)
    print(result)


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if read(OUT / "monitor.json")["retrain"] else 42)
    monitor()
