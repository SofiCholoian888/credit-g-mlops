import json

import numpy as np
import pandas as pd
import pytest

import app
from common import OUT, features, read, sample
from experiment import decision
from monitor import fairness, needs_training, psi


def test_psi_and_trigger():
    ages = np.arange(20, 70)
    assert psi(ages, ages) == 0
    assert psi(ages, ages + 12) > 0.2
    assert not needs_training(0.2, 0.2, "a", None)
    assert not needs_training(0.01, 0.2, "a", None)
    assert not needs_training(0.3, 0.2, "a", "a")
    assert needs_training(0.3, 0.2, "a", "b")


def test_separation():
    parts = [sample(k) for k in ("reference", "current", "validation", "ab")]
    assert [len(x) for x in parts] == [400, 200, 100, 300]
    assert pd.concat(parts).index.nunique() == 1000
    assert [x.bad.mean() for x in parts] == [0.15, 0.4, 0.4, 0.4]
    assert not {"bad", "personal_status", "row_id"} & set(features(parts[0]).columns)


def test_fairness():
    data = pd.DataFrame(
        {
            "personal_status": ["male single", "female div/dep/mar"] * 2,
            "bad": [1, 1, 0, 0],
        }
    )
    result = fairness(data, np.array([1, 0, 0, 0]))
    assert result["abs_gap"] == {"flagged": 0.5, "tpr": 1.0, "fpr": 0.0}


@pytest.mark.parametrize("share", [0, 0.3, 0.5, 1])
def test_assignment(share):
    values = [app.arm(i, share) for i in range(10000)]
    assert abs(values.count("B") / len(values) - share) < 0.015
    assert values[1] == app.arm("1", share)


def test_api(tmp_path, monkeypatch):
    class Stub:
        def predict_proba(self, frame):
            return np.array([[0.2, 0.8]])

        def predict(self, frame):
            return [1]

    monkeypatch.setattr(app, "tracking", lambda: None)
    monkeypatch.setattr(
        app, "version", lambda c, stage: 1 if stage == "Production" else 2
    )
    monkeypatch.setattr(app, "load_model", lambda version: Stub())
    path = tmp_path / "log.jsonl"
    api = app.create_app(path).test_client()
    assert api.post("/traffic", json={"share_b": 1.5}).status_code == 400
    assert api.post("/predict", json={}).status_code == 400
    x = features(sample("ab")).iloc[0].to_dict()
    for share, label in [(0, "A"), (1, "B")]:
        assert api.post("/traffic", json={"share_b": share}).status_code == 200
        res = api.post("/predict", json={"features": x, "user_id": 1}).get_json()
        assert res["arm"] == label and res["version"] == share + 1
    assert [json.loads(line)["features"] for line in path.read_text().splitlines()] == [
        x,
        x,
    ]
    assert b"credit_f1{" in api.get("/metrics").data


def test_promotion_rule():
    a = {"n": 150, "accuracy": 0.7, "recall": 0.5, "f1": 0.6, "cost_per_100": 100}
    b = dict(a, accuracy=0.8)
    assert decision(a, b, 0.04, 0.05, 100)
    assert not decision(a, b, 0.05, 0.05, 100)
    for key, v in {
        "n": 90,
        "recall": 0.4,
        "cost_per_100": 101,
        "f1": 0.5,
        "accuracy": 0.7,
    }.items():
        assert not decision(a, {**b, key: v}, 0.01, 0.05, 100)


def test_replay_integrity():
    result = read(OUT / "ab.json")
    rows = pd.read_csv(OUT / "predictions.csv")
    assert rows.user_id.nunique() == len(rows) == 300
    assert set(rows.user_id) == set(sample("ab").index)
    for key, stats in result["arms"].items():
        group = rows[rows.arm == key]
        assert len(group) == stats["n"]
        assert (group.prediction == group.bad).mean() == pytest.approx(
            stats["accuracy"]
        )
