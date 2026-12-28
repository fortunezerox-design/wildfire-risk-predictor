# Emberline: Global Wildfire Risk Predictor

A complete scikit-learn machine learning pipeline that predicts whether a wildfire is likely at a place on a given day, from the weather and Fire Weather Index (FWI) values. It works for any location in the world, with live weather in the web app.

**Live app:** _add your Vercel link here_

## Problem
Wildfires spread fast, and early warning saves forests, property and lives. Given a place's recent weather, can we predict whether a fire is likely there today?

## Data
We built our own worldwide dataset (`data/global_fire_weather.csv`, about 2,000 rows) with `src/collect_data.py`:

- **Fire days (label 1):** about 1,000 high-confidence vegetation fires from the [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) MODIS standard archive, one day per month in 2023, spread across the world (at most 3 per 10°×10° square per day).
- **No-fire days (label 0):** the same places on a random 2023 date at least 45 days away from the fire, so the model learns from weather and not from location.
- **Weather:** for each place and date, 30 days of noon weather from the free [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api). From it we calculate the Canadian FWI system values with the official equations (Van Wagner, 1987).

| Feature | Meaning |
|---|---|
| Temperature | Noon temperature (°C) |
| RH | Noon relative humidity (%) |
| Ws | Noon wind speed (km/h) |
| Rain | Rain in the 24 h up to noon (mm) |
| FFMC, DMC, DC | Fuel moisture codes (surface litter, top soil, deep soil dryness) |
| ISI, BUI, FWI | Spread, buildup and overall fire weather indices |
| Latitude, Longitude | Where the sample is |
| MonthSin, MonthCos | Month of the year as a circle (so Dec and Jan are close), from `Date` |
| ClimateZone | Tropical / Subtropical / Temperate / Polar-Boreal (from latitude) |
| **Fire** (target) | 1 = fire, 0 = no fire |

## How it works
1. **Collect** (`src/collect_data.py`): builds the dataset described above. Run once (30 to 60 min).
2. **Load and clean** (`src/data.py`): reads the CSV, fixes types, drops broken or duplicate rows, adds month features and a rough continent label (used only for the report).
3. **Explore** (`src/eda.py`): class balance, world map of samples, feature boxplots, correlation heatmap, fire rate by climate zone (saved in `reports/`).
4. **Pipeline** (`src/train.py`): one scikit-learn `Pipeline`:
   - `ColumnTransformer`
     - numbers: `SimpleImputer(median)` → `StandardScaler`
     - climate zone: `SimpleImputer(most_frequent)` → `OneHotEncoder`
   - model: K-Nearest Neighbors, Random Forest or Histogram Gradient Boosting
5. **Hyperparameter search**: `GridSearchCV` with 5-fold `StratifiedKFold` cross-validation, scored on F1. It compares KNN (`n_neighbors`, `weights`), Random Forest (`max_depth`, `min_samples_leaf`) and HistGradientBoosting (`learning_rate`, `max_depth`). As a baseline, the same search is also run on the weather columns alone.
6. **Held-out test set**: 20% of the data is split off at the start (stratified) and used only once, at the end, for accuracy, precision, recall, F1, ROC-AUC, a confusion matrix and accuracy per continent (`reports/metrics.json`, `reports/confusion_matrix.png`).
7. **Web app: the Emberline dashboard**, a Flask app deployed on Vercel. `app.py` loads the trained pipeline and offers small JSON APIs; the page is `templates/index.html` with `public/style.css` and `public/app.js`. Search any city and pick it from the list. The app gets the last 30 days of weather from Open-Meteo, calculates today's fire indices, fills in the sliders and shows the fire risk instantly, with weather tiles, the six fire indices compared to the training data, 30-day charts and a map. A **Model card** tab shows the pipeline and test results, and a **Data** tab maps the training samples. Without internet, the sliders still work by hand.

## Run it locally
```bash
pip install -r requirements-dev.txt
python src/collect_data.py YOUR_MAP_KEY   # only if data/global_fire_weather.csv is missing
python src/data.py      # check the data loads
python src/eda.py       # make charts
python src/train.py     # train, tune and evaluate the model
python app.py           # open http://localhost:5000
```
A free NASA FIRMS MAP_KEY is only needed to rebuild the dataset: https://firms.modaps.eosdis.nasa.gov/api/map_key/

## Project structure
```
├── app.py                      # Flask web app + JSON API (Vercel entrypoint)
├── templates/index.html        # the dashboard page
├── public/style.css, app.js    # look and behaviour of the page
├── vercel.json                 # Vercel settings
├── requirements.txt            # what the web app needs (Vercel installs this)
├── requirements-dev.txt        # + matplotlib, for charts and training
├── data/
│   ├── fire_points_2023.csv    # sampled NASA fire points
│   └── global_fire_weather.csv # final dataset
├── models/                     # wildfire_model.joblib (created by train.py)
├── reports/                    # charts + metrics
├── src/
│   ├── collect_data.py         # builds the dataset (NASA + Open-Meteo)
│   ├── data.py                 # load + clean
│   ├── eda.py                  # exploratory charts
│   ├── train.py                # pipeline, GridSearchCV, test evaluation
│   └── weather.py              # weather API + fire index equations
└── requirements.txt
```

## Results
_Paste the numbers from `reports/metrics.json` here after training._

## Limitations
- One year (2023) and about 2,000 samples; more data would help.
- No-fire days are assumed to have no fire at that exact spot (very likely, but not checked day by day).
- MODIS sees fires from space at about 1 km resolution, so very small fires are missed.

## Team
- Member 1: repo setup, README, data collection
- Member 2: data cleaning and EDA
- Member 3: pipeline, hyperparameter search, evaluation
- Member 4: Flask web app, dashboard and Vercel deployment
