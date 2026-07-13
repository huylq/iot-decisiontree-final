"""Small regression tests for feature boundaries and trained predictions."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from air_purifier_features import (  # noqa: E402
    encode_raw_reading,
    humidity_to_bin,
    pm25_to_bin,
    temperature_to_bin,
)
from train_model import load_dataset  # noqa: E402


class FeatureBoundaryTests(unittest.TestCase):
    def test_pm25_boundaries(self) -> None:
        self.assertEqual([pm25_to_bin(v) for v in [5, 12, 15, 35, 55, 56]], [0, 1, 2, 3, 4, 5])

    def test_temperature_boundaries(self) -> None:
        self.assertEqual([temperature_to_bin(v) for v in [19.9, 20, 30, 30.1]], [0, 1, 1, 2])

    def test_humidity_boundaries(self) -> None:
        self.assertEqual([humidity_to_bin(v) for v in [30, 60, 61, 70, 71]], [0, 0, 1, 1, 2])

    def test_raw_encoding_includes_derived_score(self) -> None:
        self.assertEqual(encode_raw_reading(40, 25, 75), [4, 1, 2, 2])

    def test_invalid_sensor_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pm25_to_bin(float("nan"))
        with self.assertRaises(ValueError):
            humidity_to_bin(101)


class TrainedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model_path = ROOT / "artifacts" / "air_purifier_model.joblib"
        if not model_path.is_file():
            raise RuntimeError("Run src/train_model.py before this test")
        cls.bundle = joblib.load(model_path)

    def test_model_matches_all_spreadsheet_rules(self) -> None:
        x, y, _ = load_dataset(ROOT / "data" / "decision_control.xlsx")
        predictions = self.bundle["model"].predict(x).tolist()
        self.assertEqual(predictions, y)

    def test_portable_json_matches_all_spreadsheet_rules(self) -> None:
        artifact_path = ROOT / "artifacts" / "air_purifier_model.json"
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))

        def predict_tree(node: dict[str, object], features: list[int]) -> int:
            while node["type"] == "decision":
                feature_index = int(node["feature_index"])
                branch = "left" if features[feature_index] <= float(node["threshold"]) else "right"
                node = node[branch]
            return int(node["mode"])

        x, y, _ = load_dataset(ROOT / "data" / "decision_control.xlsx")
        predictions = [predict_tree(artifact["tree"], features) for features in x]
        self.assertEqual(predictions, y)

    def test_representative_modes(self) -> None:
        cases = [
            (2, 25, 50, 0),
            (2, 25, 75, 1),
            (20, 25, 50, 1),
            (20, 25, 75, 2),
            (40, 25, 80, 2),
            (80, 25, 50, 3),
        ]
        for pm25, temperature, humidity, expected in cases:
            with self.subTest(pm25=pm25, humidity=humidity):
                features = encode_raw_reading(pm25, temperature, humidity)
                actual = int(self.bundle["model"].predict([features])[0])
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
