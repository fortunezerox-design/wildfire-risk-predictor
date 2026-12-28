"""Load our worldwide fire / no-fire dataset.

The dataset is created by src/collect_data.py (NASA fire archive + Open-Meteo
weather). Each row is one place on one day of 2023.
"""
import math
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "global_fire_weather.csv"

WEATHER_FEATURES = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]
# Where and when: fire seasons depend on place + time of year
# (e.g. West Africa burns in Dec-Feb, Australia in Sep-Dec).
PLACE_TIME_FEATURES = ["Latitude", "Longitude", "MonthSin", "MonthCos"]
NUMERIC_FEATURES = WEATHER_FEATURES + PLACE_TIME_FEATURES
CATEGORICAL_FEATURES = ["ClimateZone"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Fire"  # 1 = fire, 0 = no fire

CLIMATE_ZONES = ["Tropical", "Subtropical", "Temperate", "Polar/Boreal"]


def climate_zone(lat):
    """Simple climate zone from latitude (a text feature for the pipeline)."""
    a = abs(lat)
    if a < 23.5:
        return "Tropical"
    if a < 35:
        return "Subtropical"
    if a < 55:
        return "Temperate"
    return "Polar/Boreal"


def month_features(month):
    """Turn a month (1-12) into two numbers on a circle, so December and January are close."""
    angle = 2 * math.pi * (month - 1) / 12
    return math.sin(angle), math.cos(angle)


def continent(lat, lon):
    """Rough continent from coordinates (only used for the per-continent report)."""
    if lon < -30:
        return "North America" if lat >= 13 else "South America"
    if lon < 60:
        if lat >= 35:
            return "Europe"
        if lon > 35 and lat > 12:
            return "Asia"  # Arabian Peninsula / Middle East
        return "Africa"
    if lat < -10 and lon > 110:
        return "Oceania"
    return "Asia"


def load_data(path=DATA_PATH):
    """Read the CSV, fix types, add month + continent columns, drop broken rows."""
    df = pd.read_csv(path)
    for col in WEATHER_FEATURES + ["Latitude", "Longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")  # bad values -> NaN (imputed later)
    df = df.dropna(subset=[TARGET]).drop_duplicates(subset=["id"]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    df["Month"] = pd.to_datetime(df["Date"]).dt.month
    df["MonthSin"], df["MonthCos"] = zip(*df["Month"].map(month_features))
    df["Continent"] = [continent(a, b) for a, b in zip(df["Latitude"], df["Longitude"])]
    return df


if __name__ == "__main__":
    data = load_data()
    print(data.head())
    print("\nShape:", data.shape)
    print("\nMissing values per column:\n", data[FEATURES].isna().sum())
    print("\nFire vs no fire:\n", data[TARGET].value_counts())
    print("\nRows per continent:\n", data["Continent"].value_counts())
