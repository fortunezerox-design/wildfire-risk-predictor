"""Live weather for the web app.

1. Find a city's latitude/longitude (Open-Meteo geocoding, free, no API key).
2. Download noon weather for the last 30 days + today (Open-Meteo forecast API),
   or for any past date (Open-Meteo historical archive API, used by collect_data.py).
3. Run the Canadian Fire Weather Index (FWI) equations day by day, so we get
   today's FFMC, DMC, DC, ISI, BUI and FWI, the same kind of values that are in
   the training dataset. (These codes "remember" past weather, which is why we
   need the previous days and not just today.)

Equations: Van Wagner (1987), Canadian Forest Fire Weather Index System.
"""
import math
from datetime import datetime, timedelta

import requests

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
TIMEOUT = 10  # seconds

# Standard starting values used when no earlier FWI values are known.
START_FFMC, START_DMC, START_DC = 85.0, 6.0, 15.0
WARMUP_DAYS = 30  # days of past weather used to build up the fire indices


# ---------------------------------------------------------------- API calls
def search_city(name):
    """Return a list of matching places: dicts with name, country, lat, lon."""
    r = requests.get(GEOCODE_URL, params={"name": name, "count": 5}, timeout=TIMEOUT)
    r.raise_for_status()
    places = []
    for p in r.json().get("results", []) or []:
        label = ", ".join(x for x in [p.get("name"), p.get("admin1"), p.get("country")] if x)
        places.append({"label": label, "lat": p["latitude"], "lon": p["longitude"]})
    return places


COMMON_PARAMS = {
    "hourly": HOURLY_VARS,
    "wind_speed_unit": "kmh",  # dataset uses km/h
    "precipitation_unit": "mm",  # dataset uses mm
    "temperature_unit": "celsius",
    "timezone": "auto",  # times in the place's local time
}


def fetch_daily_noon_weather(lat, lon):
    """Live: noon weather for the last WARMUP_DAYS days + today (oldest first)."""
    params = {"latitude": lat, "longitude": lon, "past_days": WARMUP_DAYS, "forecast_days": 1, **COMMON_PARAMS}
    r = requests.get(FORECAST_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return hourly_to_daily(r.json()["hourly"])


def fetch_history_noon_weather(lat, lon, end_date):
    """History: noon weather for the WARMUP_DAYS days before end_date + end_date itself.

    end_date is a datetime.date. Returns days oldest first.
    """
    start = end_date - timedelta(days=WARMUP_DAYS)
    params = {"latitude": lat, "longitude": lon, "start_date": start.isoformat(),
              "end_date": end_date.isoformat(), **COMMON_PARAMS}
    r = requests.get(ARCHIVE_URL, params=params, timeout=30)
    r.raise_for_status()
    return hourly_to_daily(r.json()["hourly"])


def hourly_to_daily(hourly):
    """Pick the 12:00 reading for each day; rain = total of the 24 hours up to noon."""
    times = hourly["time"]
    days = []
    for i, t in enumerate(times):
        if not t.endswith("T12:00"):
            continue
        rain = sum(v or 0 for v in hourly["precipitation"][max(0, i - 23): i + 1])
        temp = hourly["temperature_2m"][i]
        rh = hourly["relative_humidity_2m"][i]
        wind = hourly["wind_speed_10m"][i]
        if None in (temp, rh, wind):
            continue
        days.append({
            "date": t[:10],
            "Temperature": float(temp),
            "RH": float(rh),
            "Ws": float(wind),
            "Rain": round(float(rain), 1),
        })
    return days


# ------------------------------------------------------- FWI equations
def ffmc(temp, rh, wind, rain, prev):
    """Fine Fuel Moisture Code."""
    mo = 147.2 * (101.0 - prev) / (59.5 + prev)
    if rain > 0.5:
        rf = rain - 0.5
        mr = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        if mo > 150.0:
            mr += 0.0015 * (mo - 150.0) ** 2 * math.sqrt(rf)
        mo = min(mr, 250.0)
    ed = 0.942 * rh ** 0.679 + 11.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - math.exp(-0.115 * rh))
    if mo > ed:
        ko = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * math.sqrt(wind) * (1.0 - (rh / 100.0) ** 8)
        kd = ko * 0.581 * math.exp(0.0365 * temp)
        m = ed + (mo - ed) * 10.0 ** (-kd)
    else:
        ew = 0.618 * rh ** 0.753 + 10.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - math.exp(-0.115 * rh))
        if mo < ew:
            k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * math.sqrt(wind) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
            kw = k1 * 0.581 * math.exp(0.0365 * temp)
            m = ew - (ew - mo) * 10.0 ** (-kw)
        else:
            m = mo
    return min(max(59.5 * (250.0 - m) / (147.2 + m), 0.0), 101.0)


# Day-length factors per month. They depend on latitude (days are longer in
# summer far from the equator, and seasons flip in the southern hemisphere).
# Values from the Canadian FWI system / R package cffdrs.
DMC_FACTORS = {
    "north": [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0],      # lat > 30
    "north_sub": [7.9, 8.4, 8.9, 9.5, 9.9, 10.2, 10.1, 9.7, 9.1, 8.6, 8.1, 7.8],     # 10 < lat <= 30
    "equator": [9.0] * 12,                                                          # -10 < lat <= 10
    "south_sub": [10.1, 9.6, 9.1, 8.5, 8.1, 7.8, 7.9, 8.3, 8.9, 9.4, 9.9, 10.2],    # -30 < lat <= -10
    "south": [11.5, 10.5, 9.2, 7.9, 6.8, 6.2, 6.5, 7.4, 8.7, 10.0, 11.2, 11.8],      # lat <= -30
}
DC_FACTORS = {
    "north": [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6],      # lat > 20
    "equator": [1.39] * 12,                                                         # -20 < lat <= 20
    "south": [6.4, 5.0, 2.4, 0.4, -1.6, -1.6, -1.6, -1.6, -1.6, 0.9, 3.8, 5.8],      # lat <= -20
}


def day_length_factors(lat):
    """Pick the DMC and DC monthly factor lists for a latitude."""
    if lat > 30:
        dmc_key = "north"
    elif lat > 10:
        dmc_key = "north_sub"
    elif lat > -10:
        dmc_key = "equator"
    elif lat > -30:
        dmc_key = "south_sub"
    else:
        dmc_key = "south"
    dc_key = "north" if lat > 20 else ("equator" if lat > -20 else "south")
    return DMC_FACTORS[dmc_key], DC_FACTORS[dc_key]


def dmc(temp, rh, rain, prev, month, lat=46.0):
    """Duff Moisture Code."""
    temp = max(temp, -1.1)
    rk = 1.894 * (temp + 1.1) * (100.0 - rh) * day_length_factors(lat)[0][month - 1] * 1e-6
    pr = prev
    if rain > 1.5:
        re = 0.92 * rain - 1.27
        mo = 20.0 + math.exp(5.6348 - prev / 43.43)
        if prev <= 33.0:
            b = 100.0 / (0.5 + 0.3 * prev)
        elif prev <= 65.0:
            b = 14.0 - 1.3 * math.log(prev)
        else:
            b = 6.2 * math.log(prev) - 17.2
        mr = mo + 1000.0 * re / (48.77 + b * re)
        pr = max(244.72 - 43.43 * math.log(mr - 20.0), 0.0)
    return max(pr + 100.0 * rk, 0.0)


def dc(temp, rain, prev, month, lat=46.0):
    """Drought Code."""
    temp = max(temp, -2.8)
    pe = max((0.36 * (temp + 2.8) + day_length_factors(lat)[1][month - 1]) / 2.0, 0.0)
    dr = prev
    if rain > 2.8:
        rd = 0.83 * rain - 1.27
        qo = 800.0 * math.exp(-prev / 400.0)
        qr = qo + 3.937 * rd
        dr = max(400.0 * math.log(800.0 / qr), 0.0)
    return dr + pe


def isi(wind, ffmc_value):
    """Initial Spread Index."""
    mo = 147.2 * (101.0 - ffmc_value) / (59.5 + ffmc_value)
    ff = 19.115 * math.exp(-0.1386 * mo) * (1.0 + mo ** 5.31 / 49300000.0)
    return ff * math.exp(0.05039 * wind)


def bui(dmc_value, dc_value):
    """Buildup Index."""
    if dmc_value == 0 and dc_value == 0:
        return 0.0
    if dmc_value <= 0.4 * dc_value:
        u = 0.8 * dmc_value * dc_value / (dmc_value + 0.4 * dc_value)
    else:
        u = dmc_value - (1.0 - 0.8 * dc_value / (dmc_value + 0.4 * dc_value)) * (0.92 + (0.0114 * dmc_value) ** 1.7)
    return max(u, 0.0)


def fwi(isi_value, bui_value):
    """Fire Weather Index."""
    if bui_value <= 80.0:
        fd = 0.626 * bui_value ** 0.809 + 2.0
    else:
        fd = 1000.0 / (25.0 + 108.64 * math.exp(-0.023 * bui_value))
    b = 0.1 * isi_value * fd
    return math.exp(2.72 * (0.434 * math.log(b)) ** 0.647) if b > 1.0 else b


def daily_indices(days, lat=46.0):
    """Run the FWI system over consecutive days.

    Returns one dict per day: the day's weather plus its FFMC, DMC, DC, ISI, BUI, FWI.
    (Used for the 30-day charts in the app.)
    """
    f, p, d = START_FFMC, START_DMC, START_DC
    rows = []
    for day in days:
        month = datetime.strptime(day["date"], "%Y-%m-%d").month
        rh = min(max(day["RH"], 0.0), 100.0)
        f = ffmc(day["Temperature"], rh, day["Ws"], day["Rain"], f)
        p = dmc(day["Temperature"], rh, day["Rain"], p, month, lat)
        d = dc(day["Temperature"], day["Rain"], d, month, lat)
        i = isi(day["Ws"], f)
        u = bui(p, d)
        rows.append({**day, "FFMC": f, "DMC": p, "DC": d, "ISI": i, "BUI": u, "FWI": fwi(i, u)})
    return rows


def compute_fwi_series(days, lat=46.0):
    """FWI values for the last day in `days`."""
    last = daily_indices(days, lat)[-1]
    return {k: last[k] for k in ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]}


def inputs_from_days(days, lat):
    """Model inputs for the LAST day in `days`: its weather + fire indices (rounded)."""
    if not days:
        raise ValueError("No weather data for this place/date.")
    values = {k: days[-1][k] for k in ["Temperature", "RH", "Ws", "Rain"]}
    values.update(compute_fwi_series(days, lat))
    return {k: round(v, 1) for k, v in values.items()}


def get_live_inputs(lat, lon):
    """Everything the model needs for today, from live weather.

    Returns (values, date, days): today's inputs, today's date, and the
    daily weather used for the calculation (so the app can show it).
    """
    days = fetch_daily_noon_weather(lat, lon)
    return inputs_from_days(days, lat), days[-1]["date"], days
