"""Emberline web app (Flask). Runs on Vercel, and on your laptop with:  python app.py

The page (templates/index.html + public/app.js) calls these small JSON APIs:
    GET  /api/meta            slider ranges + defaults from the training data
    GET  /api/search?q=Lahore find places (Open-Meteo geocoding)
    GET  /api/live?lat=&lon=  today's weather + fire indices + 30-day history
    POST /api/predict         fire probability for the given inputs
    GET  /api/model           test results from reports/metrics.json
    GET  /api/samples         training sample locations for the world map
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import weather  # noqa: E402
from data import FEATURES, WEATHER_FEATURES, climate_zone, load_data, month_features  # noqa: E402
from train import MODEL_PATH, REPORTS, refit_best  # noqa: E402

app = Flask(__name__, static_folder=str(ROOT / "public"), static_url_path="")

DF = load_data()
METRICS = json.loads((REPORTS / "metrics.json").read_text())


def load_model():
    """Load the saved pipeline. If it can't be loaded safely (missing file or a
    different scikit-learn version), rebuild it from the best settings."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # treat a version-mismatch warning as a failure
            return joblib.load(MODEL_PATH)
    except Exception:
        return refit_best(METRICS)


MODEL = load_model()

RISK_BANDS = [(0.25, "Low"), (0.50, "Moderate"), (0.75, "High"), (1.01, "Extreme")]


def risk_band(prob):
    return next(name for limit, name in RISK_BANDS if prob < limit)


def make_row(values):
    """Turn the page's inputs into one row with exactly the model's columns."""
    lat, lon, month = float(values["Latitude"]), float(values["Longitude"]), int(values["Month"])
    row = {col: float(values[col]) for col in WEATHER_FEATURES}
    row.update({"Latitude": lat, "Longitude": lon, "ClimateZone": climate_zone(lat)})
    row["MonthSin"], row["MonthCos"] = month_features(month)
    return pd.DataFrame([row])[FEATURES]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/meta")
def meta():
    stats = {c: {"min": float(DF[c].min()), "max": float(DF[c].max()), "median": float(DF[c].median())}
             for c in WEATHER_FEATURES}
    return jsonify({"features": stats, "n_samples": len(DF)})


@app.route("/api/search")
def search():
    try:
        return jsonify(weather.search_city(request.args.get("q", "")))
    except Exception:
        return jsonify({"error": "Weather service not reachable"}), 502


@app.route("/api/live")
def live():
    lat, lon = float(request.args["lat"]), float(request.args["lon"])
    try:
        values, date, days = weather.get_live_inputs(lat, lon)
    except Exception:
        return jsonify({"error": "Couldn't load the weather right now"}), 502
    history = [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in d.items()}
               for d in weather.daily_indices(days, lat)]
    return jsonify({"values": values, "date": date, "month": int(date[5:7]), "history": history})


@app.route("/api/predict", methods=["POST"])
def predict():
    values = request.get_json()
    prob = float(MODEL.predict_proba(make_row(values))[0, 1])
    percentiles = {c: float((DF[c] < float(values[c])).mean()) for c in WEATHER_FEATURES}
    outside = [c for c in WEATHER_FEATURES if not DF[c].min() <= float(values[c]) <= DF[c].max()]
    return jsonify({"probability": prob, "band": risk_band(prob), "percentiles": percentiles,
                    "outside": outside, "climate_zone": climate_zone(float(values["Latitude"]))})


@app.route("/api/model")
def model_info():
    return jsonify(METRICS)


@app.route("/api/samples")
def samples():
    pts = DF[["Latitude", "Longitude", "Fire"]].round(2).values.tolist()
    return jsonify(pts)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
