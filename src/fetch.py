"""Phase 1: download the raw data and build one clean hourly table.

What this script does, in order:
  1. Downloads DK1 and German day-ahead prices from Energi Data Service.
     Two datasets are needed because the market switched to 15-minute
     prices on 1 October 2025 (Elspotprices before, DayAheadPrices after).
  2. Downloads Energinet's wind and solar forecasts for DK1.
  3. Downloads archived weather forecasts (made 48 hours ahead) from Open-Meteo.
  4. Joins everything on one hourly UTC time index and saves it as Parquet.

Every download is cached month by month in data/raw/, so running the script
again only fetches what is new.

Run from the repo root:
    uv run python -m src.fetch                      # 2023-01-01 up to today
    uv run python -m src.fetch --start 2024-01-01   # a shorter period
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import re

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

EDS_URL = "https://api.energidataservice.dk/dataset/{dataset}"
WEATHER_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

RAW_DIR = Path("data/raw")
PROCESSED_FILE = Path("data/processed/dk1_hourly.parquet")

# First delivery day priced in 15-minute slots (and published in DayAheadPrices).
SWITCH_DATE = "2025-10-01"

PRICE_AREAS = ["DK1", "DE"]

# Open-Meteo's archive of past forecast runs starts in January 2024.
WEATHER_START = "2024-01-01"

# Three points that represent where DK1's wind (and sun) is.
WEATHER_POINTS = {
    "offshore": (55.50, 7.90),  # Horns Rev wind farms, North Sea
    "west": (56.10, 8.40),      # west Jutland, dense onshore wind
    "north": (57.05, 9.90),     # north Jutland, Aalborg area
}

# "_previous_day2" = the value forecast 48 hours before the target hour.
# For any hour of delivery day D, that forecast was made on D-2,
# so it is safely known before our 11:00 cutoff on D-1.
WEATHER_VARIABLES = [
    "wind_speed_100m_previous_day2",
    "temperature_2m_previous_day2",
    "shortwave_radiation_previous_day2",
]

FORECAST_NAMES = {
    "Onshore Wind": "wind_onshore",
    "Offshore Wind": "wind_offshore",
    "Solar": "solar",
}


# ---------------------------------------------------------------------------
# Talking to the APIs
# ---------------------------------------------------------------------------

def get_json(url: str, params: dict, retries: int = 6) -> dict:
    """GET a URL and return its JSON, waiting as long as the server asks if rate limited."""
    for attempt in range(1, retries + 1):
        response = requests.get(url, params=params, timeout=300)
        if response.status_code == 429:  # "Too Many Requests"
            print(f"    429 from server: {response.text[:200]}")
            wait = server_wait_seconds(response) or 60 * attempt
            wait += 5  # small safety margin
            print(f"    waiting {wait} s (attempt {attempt}/{retries})")
            time.sleep(wait)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Gave up after {retries} rate-limited attempts: {url}")


def server_wait_seconds(response: requests.Response) -> int | None:
    """Read how long the server wants us to wait, or None if it doesn't say."""
    header = response.headers.get(
        "Retry-After")  # standard HTTP header for this
    if header and header.isdigit():
        return int(header)
    # "Try again in 37 seconds"
    match = re.search(r"(\d+)\s*second", response.text)
    return int(match.group(1)) if match else None


def month_chunks(start: str, end: str, freq: str = "M") -> list[tuple[str, date, date]]:
    """Split [start, end) into calendar months (freq="M") or years (freq="Y")."""
    fmt = {"M": "%Y-%m", "Y": "%Y"}[freq]  # label format: "2024-01" or "2024"
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    for period in pd.period_range(first, last - pd.Timedelta(days=1), freq=freq):
        chunk_start = max(period.start_time, first).date()
        chunk_end = min((period + 1).start_time, last).date()
        chunks.append((period.strftime(fmt), chunk_start, chunk_end))
    return chunks


def is_finished(chunk_end: date) -> bool:
    """A month is safe to cache forever once it lies fully in the past."""
    return chunk_end <= date.today()


def download_eds(dataset: str, start: str, end: str, areas: list[str]) -> pd.DataFrame:
    """Download one Energi Data Service dataset, month by month, with caching.

    Note: the API reads start and end as Danish local time; end is excluded.
    """
    folder = RAW_DIR / dataset
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for label, chunk_start, chunk_end in month_chunks(start, end, freq="Y"):
        cache = folder / f"{label}.parquet"
        if cache.exists() and is_finished(chunk_end):
            frames.append(pd.read_parquet(cache))
            continue
        print(f"  {dataset} {label}: downloading")
        params = {
            "start": chunk_start.isoformat(),
            "end": chunk_end.isoformat(),
            "filter": json.dumps({"PriceArea": areas}),
            "limit": 0,  # 0 = return every matching record
        }
        records = get_json(EDS_URL.format(dataset=dataset), params)["records"]
        frame = pd.DataFrame(records)
        frame.to_parquet(cache, index=False)
        frames.append(frame)
        time.sleep(5)  # be polite to a free public API
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_weather(name: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Download archived weather forecasts for one point, month by month."""
    folder = RAW_DIR / "weather" / name
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for label, chunk_start, chunk_end in month_chunks(start, end):
        cache = folder / f"{label}.parquet"
        if cache.exists() and is_finished(chunk_end):
            frames.append(pd.read_parquet(cache))
            continue
        print(f"  weather {name} {label}: downloading")
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(WEATHER_VARIABLES),
            # Our months are in Danish time but Open-Meteo works in UTC dates,
            # so ask for one extra day on each side. Overlapping hours between
            # months are removed later in clean_weather().
            "start_date": (chunk_start - timedelta(days=1)).isoformat(),
            "end_date": chunk_end.isoformat(),  # end_date is INCLUDED here
            "timezone": "GMT",
            "wind_speed_unit": "ms",
        }
        hourly = get_json(WEATHER_URL, params)["hourly"]
        frame = pd.DataFrame(hourly)
        frame.to_parquet(cache, index=False)
        frames.append(frame)
        time.sleep(1)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Cleaning (pure functions: DataFrame in, DataFrame out, so they are testable)
# ---------------------------------------------------------------------------

def clean_hourly_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Elspotprices (hourly, before Oct 2025) -> columns time_utc, area, price_eur."""
    return pd.DataFrame({
        "time_utc": pd.to_datetime(raw["HourUTC"]),
        "area": raw["PriceArea"],
        "price_eur": raw["SpotPriceEUR"].astype(float),
    })


def clean_quarter_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """DayAheadPrices (15-minute, from Oct 2025) -> hourly averages, same columns."""
    quarters = pd.DataFrame({
        # 10:15 -> 10:00
        "time_utc": pd.to_datetime(raw["TimeUTC"]).dt.floor("h"),
        "area": raw["PriceArea"],
        "price_eur": raw["DayAheadPriceEUR"].astype(float),
    })
    return quarters.groupby(["time_utc", "area"], as_index=False)["price_eur"].mean()


def combine_prices(hourly: pd.DataFrame, from_quarters: pd.DataFrame) -> pd.DataFrame:
    """Stitch both price series and turn areas into columns: price_dk1, price_de."""
    both = pd.concat([p for p in (hourly, from_quarters)
                     if not p.empty], ignore_index=True)
    both = both.drop_duplicates(subset=["time_utc", "area"], keep="last")
    wide = both.pivot(index="time_utc", columns="area", values="price_eur")
    wide.columns = [f"price_{area.lower()}" for area in wide.columns]
    return wide.sort_index()


def clean_forecasts(raw: pd.DataFrame) -> pd.DataFrame:
    """Forecasts_Hour -> one row per hour, one column per forecast type.

    Keeps ForecastDayAhead, which Energinet publishes at 18:00 Danish time on
    the day before delivery. That is AFTER the 12:00 auction, so these columns
    are not allowed as model features on their own (see the Phase 1 guide).
    """
    frame = pd.DataFrame({
        "time_utc": pd.to_datetime(raw["HourUTC"]),
        "type": raw["ForecastType"].map(FORECAST_NAMES),
        "value": raw["ForecastDayAhead"].astype(float),
    })
    wide = frame.pivot_table(
        index="time_utc", columns="type", values="value", aggfunc="mean")
    wide.columns = [f"{name}_fc_energinet" for name in wide.columns]
    return wide.sort_index()


def clean_weather(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """Open-Meteo hourly block -> time index, columns prefixed with the point name."""
    frame = raw.copy()
    frame["time_utc"] = pd.to_datetime(frame.pop("time"))
    frame = frame.drop_duplicates(subset="time_utc").set_index("time_utc")
    short = {var: var.replace("_previous_day2", "")
             for var in WEATHER_VARIABLES}
    return frame.rename(columns=lambda c: f"{name}_{short.get(c, c)}")


def hourly_index(start: str, end: str) -> pd.DatetimeIndex:
    """Every UTC hour from local midnight of start up to local midnight of end."""
    first = pd.Timestamp(
        start, tz="Europe/Copenhagen").tz_convert("UTC").tz_localize(None)
    last = pd.Timestamp(
        end, tz="Europe/Copenhagen").tz_convert("UTC").tz_localize(None)
    return pd.date_range(first, last, freq="h", inclusive="left", name="time_utc")


def build_table(index: pd.DatetimeIndex, *parts: pd.DataFrame) -> pd.DataFrame:
    """Left-join every part onto the full hourly index, so missing hours become NaN."""
    table = pd.DataFrame(index=index)
    for part in parts:
        table = table.join(part, how="left")
    return table


def quality_report(table: pd.DataFrame) -> None:
    """Print the checks you should read every time the data is rebuilt."""
    print("\n=== Data quality report ===")
    print(f"Rows (hours): {len(table):,}")
    print(f"From {table.index.min()} to {table.index.max()} (UTC)")
    print(f"Duplicate hours: {table.index.duplicated().sum()}")
    print("\nMissing hours per column:")
    print(table.isna().sum().to_string())
    if "price_dk1" in table:
        price = table["price_dk1"]
        print(f"\nDK1 price EUR/MWh: min {price.min():.1f}, mean {price.mean():.1f}, "
              f"max {price.max():.1f}")
        print(f"Negative-price hours: {(price < 0).sum():,}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build data/processed/dk1_hourly.parquet")
    parser.add_argument("--start", default="2023-01-01",
                        help="first day, Danish time")
    parser.add_argument("--end", default=(date.today() + timedelta(days=1)).isoformat(),
                        help="day after the last day, Danish time")
    args = parser.parse_args()
    start, end = args.start, args.end

    print("1/3 Prices")
    old = download_eds("Elspotprices", start, min(end, SWITCH_DATE), PRICE_AREAS) \
        if start < SWITCH_DATE else pd.DataFrame()
    new = download_eds("DayAheadPrices", max(start, SWITCH_DATE), end, PRICE_AREAS) \
        if end > SWITCH_DATE else pd.DataFrame()
    prices = combine_prices(
        clean_hourly_prices(old) if not old.empty else pd.DataFrame(),
        clean_quarter_prices(new) if not new.empty else pd.DataFrame(),
    )

    print("2/3 Energinet wind and solar forecasts")
    forecasts = clean_forecasts(download_eds(
        "Forecasts_Hour", start, end, ["DK1"]))

    print("3/3 Weather forecasts made 48 hours ahead")
    weather_start = max(start, WEATHER_START)
    weather = [
        clean_weather(download_weather(
            name, lat, lon, weather_start, end), name)
        for name, (lat, lon) in WEATHER_POINTS.items()
    ]

    table = build_table(hourly_index(start, end), prices, forecasts, *weather)
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(PROCESSED_FILE)
    print(f"\nSaved {PROCESSED_FILE} with {table.shape[1]} columns.")
    quality_report(table)


if __name__ == "__main__":
    main()
