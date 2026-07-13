"""Feature encoding shared by training and prediction."""

from __future__ import annotations

import math


FEATURE_NAMES = (
    "pm25_bin",
    "temperature_bin",
    "humidity_bin",
    "base_air_quality_score",
)

PM25_RANGE_TO_BIN = {
    "<=5": 0,
    ">5-12": 1,
    ">12-15": 2,
    ">15-35": 3,
    ">35-55": 4,
    ">55": 5,
}

TEMPERATURE_RANGE_TO_BIN = {
    "<20": 0,
    "20-30": 1,
    ">30": 2,
}

HUMIDITY_RANGE_TO_BIN = {
    "30-60": 0,
    "61-70": 1,
    ">70": 2,
}

# The numeric names follow the assignment. The spreadsheet calls class 0
# "Standby/OFF", which is equivalent to "Off/Standby" here.
MODE_NAMES = {
    0: "Off/Standby",
    1: "Low",
    2: "Medium",
    3: "High",
}

DATASET_MODE_NAMES = {
    0: "Standby/OFF",
    1: "Low",
    2: "Medium",
    3: "High",
}


def base_score_from_pm25_bin(pm25_bin: int) -> int:
    """Convert the six PM2.5 bands into the four spreadsheet scores."""
    if pm25_bin <= 1:
        return 0
    if pm25_bin <= 3:
        return 1
    if pm25_bin == 4:
        return 2
    return 3


def pm25_to_bin(pm25: float) -> int:
    """Encode a raw PM2.5 reading (micrograms/m^3)."""
    if not math.isfinite(pm25) or pm25 < 0:
        raise ValueError("PM2.5 must be a finite number greater than or equal to 0")
    if pm25 <= 5:
        return 0
    if pm25 <= 12:
        return 1
    if pm25 <= 15:
        return 2
    if pm25 <= 35:
        return 3
    if pm25 <= 55:
        return 4
    return 5


def temperature_to_bin(temperature_c: float) -> int:
    """Encode a raw temperature reading in degrees Celsius."""
    if not math.isfinite(temperature_c):
        raise ValueError("Temperature must be a finite number")
    if temperature_c < 20:
        return 0
    if temperature_c <= 30:
        return 1
    return 2


def humidity_to_bin(humidity_percent: float) -> int:
    """Encode relative humidity; 60-61 is assigned to the next band."""
    if not math.isfinite(humidity_percent) or not 0 <= humidity_percent <= 100:
        raise ValueError("Humidity must be a finite number between 0 and 100 percent")
    if humidity_percent <= 60:
        return 0
    if humidity_percent <= 70:
        return 1
    return 2


def encode_raw_reading(
    pm25: float, temperature_c: float, humidity_percent: float
) -> list[int]:
    """Turn raw sensor readings into the four model features."""
    pm25_bin = pm25_to_bin(pm25)
    return [
        pm25_bin,
        temperature_to_bin(temperature_c),
        humidity_to_bin(humidity_percent),
        base_score_from_pm25_bin(pm25_bin),
    ]


def encode_spreadsheet_row(row: dict[str, object]) -> list[int]:
    """Encode and validate one row from decision_control.xlsx."""
    try:
        pm25_bin = PM25_RANGE_TO_BIN[str(row["pm25_range"])]
        temperature_bin = TEMPERATURE_RANGE_TO_BIN[str(row["temp_range"])]
        humidity_bin = HUMIDITY_RANGE_TO_BIN[str(row["humid_range"])]
    except KeyError as exc:
        raise ValueError(f"Unknown range value in spreadsheet: {exc}") from exc

    base_score = int(row["base_air_quality_score"])
    expected_score = base_score_from_pm25_bin(pm25_bin)
    if base_score != expected_score:
        raise ValueError(
            f"Invalid base_air_quality_score={base_score}; expected "
            f"{expected_score} for pm25_range={row['pm25_range']}"
        )

    return [pm25_bin, temperature_bin, humidity_bin, base_score]
