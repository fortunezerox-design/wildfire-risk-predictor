"""Build our worldwide fire / no-fire training dataset (run this ONCE).

How it works:
1. FIRE days: download real fire detections from NASA FIRMS (MODIS standard
   archive) for one day in each month of 2023, for the whole world. Keep only
   high-confidence vegetation fires and spread them out over the map.
2. NO-FIRE days: the same places on a random 2023 date at least 45 days away
   from the fire. So the model has to learn from the WEATHER, not the place.
3. WEATHER: for every place + date, get 30 days of noon weather from the free
   Open-Meteo historical archive and calculate the fire weather indices.
4. Save everything to data/global_fire_weather.csv.

Usage (needs a free NASA FIRMS MAP_KEY, see README):
    python src/collect_data.py YOUR_MAP_KEY

Takes about 30-60 minutes. If it stops (internet, rate limit), just run it
again: it continues where it left off.
"""
import io
import random
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from data import climate_zone
import weather

ROOT = Path(__file__).resolve().parent.parent
FIRES_FILE = ROOT / "data" / "fire_points_2023.csv"   # step 1 result
OUT_FILE = ROOT / "data" / "global_fire_weather.csv"  # final dataset

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/MODIS_SP/-180,-90,180,90/1/{day}"
YEAR = 2023
N_FIRES = 1000          # fire days; we add the same number of no-fire days
MAX_PER_CELL = 3        # max fires per 10°x10° map square per month (spreads them out)
SEED = 42


def download_fires(map_key):
    """Step 1: one world-wide day of fire detections per month."""
    if FIRES_FILE.exists():
        print(f"Using saved fire points: {FIRES_FILE}")
        return pd.read_csv(FIRES_FILE)

    frames = []
    for month in range(1, 13):
        day = date(YEAR, month, 15)
        print(f"Downloading NASA fire detections for {day} ...", end=" ", flush=True)
        r = requests.get(FIRMS_URL.format(key=map_key, day=day), timeout=120)
        r.raise_for_status()
        if not r.text.lower().startswith("latitude"):
            sys.exit(f"\nNASA FIRMS said: {r.text[:300]}\nCheck your MAP_KEY.")
        df = pd.read_csv(io.StringIO(r.text))
        print(f"{len(df)} detections")
        frames.append(df)
        time.sleep(2)  # be polite to the server
    fires = pd.concat(frames, ignore_index=True)

    # Keep high-confidence detections. type 0 = vegetation fire (if the column exists).
    fires = fires[pd.to_numeric(fires["confidence"], errors="coerce") >= 80]
    if "type" in fires.columns:
        fires = fires[fires["type"] == 0]

    # Spread out: at most MAX_PER_CELL fires per 10°x10° square per day.
    fires["cell"] = (fires["latitude"] // 10).astype(int).astype(str) + "_" + (fires["longitude"] // 10).astype(int).astype(str)
    fires = (fires.sample(frac=1, random_state=SEED)
                  .groupby(["acq_date", "cell"]).head(MAX_PER_CELL))
    fires = fires.sample(n=min(N_FIRES, len(fires)), random_state=SEED)

    fires = fires[["latitude", "longitude", "acq_date"]].round(3).reset_index(drop=True)
    FIRES_FILE.parent.mkdir(exist_ok=True)
    fires.to_csv(FIRES_FILE, index=False)
    print(f"Kept {len(fires)} fire points from around the world -> {FIRES_FILE}")
    return fires


def build_samples(fires):
    """Step 2: list of (id, lat, lon, date, fire) to look up."""
    rng = random.Random(SEED)
    samples = []
    for i, row in fires.iterrows():
        fire_day = date.fromisoformat(str(row["acq_date"]))
        samples.append((f"f{i}", row["latitude"], row["longitude"], fire_day, 1))
        while True:  # a random 2023 day at least 45 days away from the fire
            other = date(YEAR, 1, 1) + timedelta(days=rng.randrange(365))
            if abs((other - fire_day).days) >= 45:
                break
        samples.append((f"n{i}", row["latitude"], row["longitude"], other, 0))
    return samples


def get_weather_with_retry(lat, lon, day):
    """Step 3 for one sample, waiting and retrying if the API says 'slow down'."""
    for attempt in range(5):
        try:
            return weather.fetch_history_noon_weather(lat, lon, day)
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                wait = 60 * (attempt + 1)
                print(f"  rate limit reached, waiting {wait} s ...")
                time.sleep(wait)
            else:
                raise
        except requests.RequestException:
            print("  connection problem, retrying in 10 s ...")
            time.sleep(10)
    raise RuntimeError("Weather API kept failing. Run the script again later.")


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python src/collect_data.py YOUR_NASA_FIRMS_MAP_KEY")
    fires = download_fires(sys.argv[1].strip())
    samples = build_samples(fires)

    done = set()
    if OUT_FILE.exists():
        done = set(pd.read_csv(OUT_FILE)["id"])
        print(f"Resuming: {len(done)} of {len(samples)} already collected.")

    start = time.time()
    for n, (sid, lat, lon, day, fire) in enumerate(samples, 1):
        if sid in done:
            continue
        try:
            days = get_weather_with_retry(lat, lon, day)
            row = {"id": sid, "Latitude": lat, "Longitude": lon, "Date": day.isoformat(),
                   "ClimateZone": climate_zone(lat), **weather.inputs_from_days(days, lat), "Fire": fire}
        except (ValueError, KeyError) as e:  # e.g. no weather for a point in the ocean
            print(f"  skipped {sid}: {e}")
            continue
        pd.DataFrame([row]).to_csv(OUT_FILE, mode="a", header=not OUT_FILE.exists(), index=False)
        if n % 25 == 0:
            mins = (time.time() - start) / 60
            print(f"{n}/{len(samples)} done ({mins:.1f} min)")
        time.sleep(0.5)  # stay under Open-Meteo's free limits

    df = pd.read_csv(OUT_FILE)
    print(f"\nFinished! {len(df)} rows saved to {OUT_FILE}")
    print(df["Fire"].value_counts().rename({1: "fire", 0: "no fire"}))


if __name__ == "__main__":
    main()
