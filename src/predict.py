"""Run one prediction from raw sensor values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from air_purifier_features import FEATURE_NAMES, encode_raw_reading


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts" / "air_purifier_model.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pm25", type=float, required=True, help="PM2.5 in micrograms/m^3")
    parser.add_argument("--temperature", type=float, required=True, help="Temperature in Celsius")
    parser.add_argument("--humidity", type=float, required=True, help="Relative humidity in percent")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model not found: {args.model}. Run src/train_model.py first."
        )

    bundle = joblib.load(args.model)
    features = encode_raw_reading(args.pm25, args.temperature, args.humidity)
    if list(bundle["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("Model feature schema is incompatible with this predictor")

    mode = int(bundle["model"].predict([features])[0])
    result = {
        "input": {
            "pm25": args.pm25,
            "temperature_c": args.temperature,
            "humidity_percent": args.humidity,
        },
        "encoded_features": dict(zip(FEATURE_NAMES, features)),
        "mode": mode,
        "mode_name": bundle["mode_names"][mode],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

