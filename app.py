"""Локальный Flask-роутер, предсказания и экспорт F1."""

import hashlib
import json
import os
from datetime import UTC, datetime
from functools import lru_cache
from threading import Lock

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Gauge,
    generate_latest,
)

from common import (
    DATA,
    OUT,
    NoVersion,
    features,
    load_model,
    read,
    sample,
    tracking,
    version,
)


def arm(user, share):
    bucket = int.from_bytes(hashlib.sha256(str(user).encode()).digest()[:8], "big")
    return "B" if bucket / 2**64 < share else "A"


def create_app(log_path=DATA / "requests.jsonl"):
    app = Flask(__name__)
    lock = Lock()
    share = float(os.getenv("TRAFFIC_B", "0.5"))
    if not 0 <= share <= 1:
        raise ValueError("TRAFFIC_B must be in [0,1]")
    schema = features(sample("reference"))
    registry = CollectorRegistry()
    f1 = Gauge(
        "credit_f1",
        "F1 of bad credit on labeled monitoring window",
        ["version"],
        registry=registry,
    )

    @lru_cache(maxsize=1)
    def models():
        client = tracking()
        active = version(client, "Production")
        registry_models = {"A": (active, load_model(active))}
        try:
            candidate = version(client, "Staging")
        except NoVersion:
            return registry_models
        registry_models["B"] = (candidate, load_model(candidate))
        return registry_models

    @app.route("/traffic", methods=["GET", "POST"])
    def traffic():
        nonlocal share
        if request.method == "POST":
            body = request.get_json(silent=True)
            value = body.get("share_b") if isinstance(body, dict) else None
            if type(value) not in (float, int) or not 0 <= value <= 1:
                return jsonify(error="share_b must be in [0,1]"), 400
            share = value
        return jsonify(share_b=share)

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(
            payload.get("user_id"), (str, int)
        ):
            return jsonify(error="user_id required"), 400
        x = payload.get("features")
        if not isinstance(x, dict) or set(x) != set(schema.columns):
            return jsonify(error="Expected 19 model features"), 400
        fraction = share if "B" in models() else 0.0
        group = arm(payload["user_id"], fraction)
        number, model = models()[group]
        try:
            frame = pd.DataFrame([x], columns=schema.columns).astype(schema.dtypes)
            prob = float(model.predict_proba(frame)[0, 1])
            pred = int(model.predict(frame)[0])
        except (ValueError, TypeError):
            return jsonify(error="Invalid features"), 400
        result = {
            "user_id": payload["user_id"],
            "arm": group,
            "version": number,
            "share_b": fraction,
            "prediction": pred,
            "probability": prob,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with lock, log_path.open("a") as f:
            f.write(json.dumps(dict(**result, features=x)) + "\n")
        return jsonify(result)

    @app.get("/metrics")
    def metrics():
        data = read(OUT / "monitor.json")
        with lock:
            f1.clear()
            f1.labels(str(data["version"])).set(data["metrics"]["f1"])
            return Response(generate_latest(registry), content_type=CONTENT_TYPE_LATEST)

    @app.get("/")
    def dashboard():
        return render_template(
            "dashboard.html",
            m=read(OUT / "monitor.json"),
            ab=read(OUT / "ab.json") if (OUT / "ab.json").exists() else None,
            rows=pd.read_csv(OUT / "automl.csv").to_dict("records")
            if (OUT / "automl.csv").exists()
            else [],
        )

    return app


if __name__ == "__main__":
    create_app().run(port=5050)
