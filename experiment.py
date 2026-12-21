"""Тест через настоящий HTTP с отложенной разметкой. Признаки остаются локально."""

import os
import sys
import threading

import mlflow
import pandas as pd
import requests
from scipy.stats import chi2_contingency, fisher_exact
from werkzeug.serving import make_server

from app import create_app
from common import (
    DATA,
    MODEL,
    OUT,
    features,
    read,
    sample,
    save,
    scores,
    tracking,
    version,
)


def replay():
    log = DATA / "replay.jsonl"
    log.write_text("")
    server = make_server("127.0.0.1", 0, create_app(log))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        with requests.Session() as session:
            for uid, row in features(sample("ab")).iterrows():
                response = session.post(
                    url + "/predict",
                    json={"user_id": uid, "features": row.to_dict()},
                    timeout=90,
                )
                response.raise_for_status()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def decision(a, b, p, alpha, min_arm):
    return bool(
        min(a["n"], b["n"]) >= min_arm
        and p < alpha
        and b["accuracy"] > a["accuracy"]
        and b["recall"] >= a["recall"]
        and b["f1"] >= a["f1"]
        and b["cost_per_100"] <= a["cost_per_100"]
    )


def analyze():
    df = pd.read_json(DATA / "replay.jsonl", lines=True, dtype={"version": str})
    truth = sample("ab").bad
    if len(df) != len(truth) or set(df.user_id) != set(truth.index):
        raise ValueError("Incomplete or duplicated replay")
    df["bad"] = df.user_id.map(truth)
    df.drop(columns="features").to_csv(OUT / "predictions.csv", index=False)
    client = tracking()
    arms, counts = {}, []
    for key, stage in [("A", "Production"), ("B", "Staging")]:
        group = df[df.arm == key]
        number = version(client, stage)
        if set(group.version) != {str(number)} or group.bad.nunique() < 2:
            raise ValueError(f"Invalid assignment or missing class in {key}")
        stats = scores(group.bad, group.prediction, group.probability)
        (tn, fp), (fn, tp) = stats["matrix"]
        counts.append([tn + tp, fp + fn])
        arms[key] = dict(
            n=len(group),
            version=number,
            cost_per_100=100 * (5 * fn + fp) / len(group),
            approval_rate=(tn + fn) / len(group),
            **stats,
        )
    _, p, _, expected = chi2_contingency(counts, correction=False)
    test = "Pearson chi-square"
    if expected.min() < 5:
        _, p = fisher_exact(counts)
        test = "Fisher exact"
    alpha = float(os.getenv("ALPHA", "0.05"))
    minimum = int(os.getenv("MIN_ARM", "100"))
    promote = decision(arms["A"], arms["B"], p, alpha, minimum)
    result = {
        "arms": arms,
        "test": test,
        "p_value": float(p),
        "alpha": alpha,
        "min_arm": minimum,
        "promote": promote,
        "start": str(df.timestamp.min()),
        "end": str(df.timestamp.max()),
        "share_b": float(df.share_b.iloc[0]),
    }
    with mlflow.start_run(run_name="A-B"):
        for key, arm in arms.items():
            mlflow.log_metrics(
                {
                    f"{key}_{k}": v
                    for k, v in arm.items()
                    if k not in ["matrix", "version"]
                }
            )
        mlflow.log_dict(result, "ab.json")
        mlflow.log_metric("p_value", p)
    if promote:
        client.transition_model_version_stage(
            MODEL, arms["B"]["version"], "Production", archive_existing_versions=True
        )
    save(OUT / "ab.json", result)
    save(DATA / "completed.json", read(OUT / "monitor.json")["batch"])
    print(result)


if __name__ == "__main__":
    {"replay": replay, "analyze": analyze}[sys.argv[1]]()
