"""Tests for the Phase 1 cleaning functions.

They use small, made-up tables with the same column names as the real API,
so they run in a second, offline. Run them with:  uv run pytest
"""

import pandas as pd

from src.fetch import (
    clean_forecasts,
    clean_hourly_prices,
    clean_quarter_prices,
    combine_prices,
    hourly_index,
    month_chunks,
)


def test_quarter_prices_average_to_the_hour():
    raw = pd.DataFrame({
        "TimeUTC": ["2025-10-01T10:00:00", "2025-10-01T10:15:00",
                    "2025-10-01T10:30:00", "2025-10-01T10:45:00"],
        "PriceArea": ["DK1"] * 4,
        "DayAheadPriceEUR": [100.0, 110.0, 120.0, 130.0],
    })
    hourly = clean_quarter_prices(raw)
    assert len(hourly) == 1
    assert hourly["price_eur"].iloc[0] == 115.0


def test_stitching_at_the_switch_has_no_gap_or_duplicate():
    old = clean_hourly_prices(pd.DataFrame({
        "HourUTC": ["2025-09-30T21:00:00"],
        "PriceArea": ["DK1"],
        "SpotPriceEUR": [90.0],
    }))
    new = clean_quarter_prices(pd.DataFrame({
        "TimeUTC": ["2025-09-30T22:00:00", "2025-09-30T22:15:00",
                    "2025-09-30T22:30:00", "2025-09-30T22:45:00"],
        "PriceArea": ["DK1"] * 4,
        "DayAheadPriceEUR": [80.0] * 4,
    }))
    prices = combine_prices(old, new)
    assert list(prices.columns) == ["price_dk1"]
    assert prices.index.is_unique
    # 21:00 UTC is the last old hour, 22:00 UTC (00:00 Danish time) the first new one.
    assert (prices.index[1] - prices.index[0]) == pd.Timedelta(hours=1)


def test_forecasts_become_one_column_per_type():
    raw = pd.DataFrame({
        "HourUTC": ["2024-01-01T00:00:00"] * 3,
        "ForecastType": ["Onshore Wind", "Offshore Wind", "Solar"],
        "ForecastDayAhead": [1200.0, 800.0, 0.0],
    })
    wide = clean_forecasts(raw)
    assert set(wide.columns) == {
        "wind_onshore_fc_energinet", "wind_offshore_fc_energinet", "solar_fc_energinet"}


def test_daylight_saving_days_have_23_and_25_hours():
    spring = hourly_index("2025-03-30", "2025-03-31")  # clocks go forward
    autumn = hourly_index("2025-10-26", "2025-10-27")  # clocks go back
    assert len(spring) == 23
    assert len(autumn) == 25


def test_month_chunks_cover_the_period_without_overlap():
    chunks = month_chunks("2024-01-15", "2024-03-10")
    assert [c[0] for c in chunks] == ["2024-01", "2024-02", "2024-03"]
    assert str(chunks[0][1]) == "2024-01-15"
    assert str(chunks[-1][2]) == "2024-03-10"
    for (_, _, end), (_, next_start, _) in zip(chunks, chunks[1:]):
        assert end == next_start
