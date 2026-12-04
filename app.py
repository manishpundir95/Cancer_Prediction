from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "model.pkl"

if not MODEL_FILE.exists():
    raise SystemExit("model.pkl not found. Run: python train_model.py")

ARTIFACT = joblib.load(MODEL_FILE)
MODEL = ARTIFACT["model"]
FEATURES = ARTIFACT["features"]
LABELS = ARTIFACT["labels"]
DEFAULTS = ARTIFACT["defaults"]
RANGES = ARTIFACT["ranges"]
PRESETS = ARTIFACT["presets"]
METRICS = ARTIFACT["metrics"]

app = Flask(__name__, static_folder="public/assets", static_url_path="/assets")


def pretty_label(name):
    base, _, suffix = name.rpartition("_")
    pretty = base.replace("_", " ").title()
    if suffix == "se":
        return f"{pretty} (SE)"
    if suffix == "worst":
        return f"{pretty} (Worst)"
    return pretty


def build_groups():
    buckets = {"mean": [], "se": [], "worst": []}
    for feature in FEATURES:
        suffix = feature.rsplit("_", 1)[-1]
        buckets[suffix].append(
            {
                "name": feature,
                "label": pretty_label(feature),
                "default": DEFAULTS[feature],
                "min": RANGES[feature][0],
                "max": RANGES[feature][1],
            }
        )
    titles = {"mean": "Mean", "se": "Standard Error", "worst": "Worst / Largest"}
    return [
        {"key": key, "title": titles[key], "features": items}
        for key, items in buckets.items()
    ]


GROUPS = build_groups()


def predict_row(values):
    frame = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    prediction = MODEL.predict(frame)[0]
    probabilities = MODEL.predict_proba(frame)[0]
    probs = {
        LABELS[label]: round(float(prob) * 100, 2)
        for label, prob in zip(MODEL.classes_, probabilities)
    }
    return LABELS[prediction], probs


def render_form(errors=None, values=None, status=200):
    return (
        render_template(
            "index.html",
            groups=GROUPS,
            defaults=DEFAULTS,
            metrics=METRICS,
            presets=PRESETS,
            errors=errors,
            values=values,
        ),
        status,
    )


@app.get("/")
def index():
    return render_form()


@app.post("/predict")
def predict():
    values = {}
    errors = []
    for feature in FEATURES:
        raw = request.form.get(feature, "").strip()
        if raw == "":
            errors.append(f"{pretty_label(feature)} is required.")
            values[feature] = ""
            continue
        try:
            values[feature] = float(raw)
        except ValueError:
            errors.append(f"{pretty_label(feature)} must be a number.")
            values[feature] = raw
    if errors:
        return render_form(errors=errors, values=values, status=400)
    label, probs = predict_row(values)
    return render_template(
        "result.html", label=label, confidence=probs[label], probs=probs, metrics=METRICS
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    missing = [f for f in FEATURES if f not in payload]
    if missing:
        return jsonify({"error": "missing features", "missing": missing}), 400
    try:
        values = {f: float(payload[f]) for f in FEATURES}
    except (TypeError, ValueError):
        return jsonify({"error": "all features must be numeric"}), 400
    label, probs = predict_row(values)
    return jsonify(
        {"diagnosis": label, "confidence": probs[label], "probabilities": probs}
    )


@app.get("/api/health")
def health():
    return jsonify(
        {"status": "ok", "features": len(FEATURES), "accuracy": METRICS["accuracy"]}
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
