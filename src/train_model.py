"""Train, evaluate, and export the air-purifier decision model."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
from openpyxl import load_workbook
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.tree._tree import TREE_UNDEFINED

from air_purifier_features import (
    DATASET_MODE_NAMES,
    FEATURE_NAMES,
    HUMIDITY_RANGE_TO_BIN,
    MODE_NAMES,
    PM25_RANGE_TO_BIN,
    TEMPERATURE_RANGE_TO_BIN,
    encode_spreadsheet_row,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "decision_control.xlsx"
DEFAULT_MODEL = ROOT / "artifacts" / "air_purifier_model.joblib"
DEFAULT_JSON = ROOT / "artifacts" / "air_purifier_model.json"
DEFAULT_REPORT = ROOT / "reports" / "metrics.json"
DEFAULT_HEADER = ROOT / "firmware" / "air_purifier_model.h"

REQUIRED_COLUMNS = (
    "rule_id",
    "pm25_range",
    "temp_range",
    "humid_range",
    "base_air_quality_score",
    "target_level",
    "level_name",
)


def load_dataset(path: Path) -> tuple[list[list[int]], list[int], str]:
    """Load the first worksheet and validate all rows."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook["all_cases"] if "all_cases" in workbook.sheetnames else workbook.active
        values = worksheet.iter_rows(values_only=True)
        headers = next(values, None)
        if headers is None:
            raise ValueError("The worksheet is empty")

        missing = [name for name in REQUIRED_COLUMNS if name not in headers]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        x: list[list[int]] = []
        y: list[int] = []
        rule_ids: set[int] = set()
        seen_features: set[tuple[int, ...]] = set()

        for excel_row, values_row in enumerate(values, start=2):
            if all(value is None for value in values_row):
                continue
            row = dict(zip(headers, values_row))

            rule_id = int(row["rule_id"])
            if rule_id in rule_ids:
                raise ValueError(f"Duplicate rule_id={rule_id} at Excel row {excel_row}")
            rule_ids.add(rule_id)

            features = encode_spreadsheet_row(row)
            features_key = tuple(features)
            if features_key in seen_features:
                raise ValueError(f"Duplicate feature combination at Excel row {excel_row}")
            seen_features.add(features_key)

            target = int(row["target_level"])
            if target not in MODE_NAMES:
                raise ValueError(f"Unknown target_level={target} at Excel row {excel_row}")
            if str(row["level_name"]) != DATASET_MODE_NAMES[target]:
                raise ValueError(
                    f"level_name does not match target_level at Excel row {excel_row}"
                )

            x.append(features)
            y.append(target)

        if not x:
            raise ValueError("The worksheet has no data rows")
        if set(y) != set(MODE_NAMES):
            raise ValueError("The dataset must contain all four target classes 0, 1, 2, 3")
        return x, y, worksheet.title
    finally:
        workbook.close()


def make_model(random_state: int) -> DecisionTreeClassifier:
    """Build an intentionally small, deterministic classifier."""
    return DecisionTreeClassifier(max_depth=4, random_state=random_state)


def tree_as_dict(model: DecisionTreeClassifier, node_id: int = 0) -> dict[str, Any]:
    tree = model.tree_
    feature_index = int(tree.feature[node_id])
    if feature_index == TREE_UNDEFINED:
        counts = tree.value[node_id][0]
        class_index = int(counts.argmax())
        return {
            "type": "leaf",
            "mode": int(model.classes_[class_index]),
            "samples": int(tree.n_node_samples[node_id]),
        }

    return {
        "type": "decision",
        "feature": FEATURE_NAMES[feature_index],
        "feature_index": feature_index,
        "threshold": round(float(tree.threshold[node_id]), 8),
        "left": tree_as_dict(model, int(tree.children_left[node_id])),
        "right": tree_as_dict(model, int(tree.children_right[node_id])),
    }


def c_tree_lines(model: DecisionTreeClassifier, node_id: int, indent: str) -> list[str]:
    tree = model.tree_
    feature_index = int(tree.feature[node_id])
    if feature_index == TREE_UNDEFINED:
        counts = tree.value[node_id][0]
        class_index = int(counts.argmax())
        mode = int(model.classes_[class_index])
        return [f"{indent}return {mode};  // {MODE_NAMES[mode]}"]

    threshold = float(tree.threshold[node_id])
    left_id = int(tree.children_left[node_id])
    right_id = int(tree.children_right[node_id])
    lines = [f"{indent}if (features[{feature_index}] <= {threshold:.8g}f) {{"]
    lines.extend(c_tree_lines(model, left_id, indent + "    "))
    lines.append(f"{indent}}} else {{")
    lines.extend(c_tree_lines(model, right_id, indent + "    "))
    lines.append(f"{indent}}}")
    return lines


def write_firmware_header(model: DecisionTreeClassifier, path: Path) -> None:
    tree_code = "\n".join(c_tree_lines(model, 0, "    "))
    content = f"""// Auto-generated by src/train_model.py. Do not edit manually.
#ifndef AIR_PURIFIER_MODEL_H
#define AIR_PURIFIER_MODEL_H

#include <stdint.h>

typedef enum AirPurifierMode {{
    AIR_PURIFIER_OFF_STANDBY = 0,
    AIR_PURIFIER_LOW = 1,
    AIR_PURIFIER_MEDIUM = 2,
    AIR_PURIFIER_HIGH = 3
}} AirPurifierMode;

static inline uint8_t ap_pm25_bin(float pm25) {{
    if (pm25 <= 5.0f) return 0;
    if (pm25 <= 12.0f) return 1;
    if (pm25 <= 15.0f) return 2;
    if (pm25 <= 35.0f) return 3;
    if (pm25 <= 55.0f) return 4;
    return 5;
}}

static inline uint8_t ap_temperature_bin(float temperature_c) {{
    if (temperature_c < 20.0f) return 0;
    if (temperature_c <= 30.0f) return 1;
    return 2;
}}

static inline uint8_t ap_humidity_bin(float humidity_percent) {{
    if (humidity_percent <= 60.0f) return 0;
    if (humidity_percent <= 70.0f) return 1;
    return 2;
}}

static inline uint8_t ap_base_score(uint8_t pm25_bin) {{
    if (pm25_bin <= 1) return 0;
    if (pm25_bin <= 3) return 1;
    if (pm25_bin == 4) return 2;
    return 3;
}}

// Inputs are raw sensor values. Output: 0=Off/Standby, 1=Low,
// 2=Medium, 3=High. Validate sensor errors before calling this function.
static inline uint8_t predict_air_purifier_mode(
    float pm25, float temperature_c, float humidity_percent) {{
    const uint8_t pm25_bin = ap_pm25_bin(pm25);
    const float features[4] = {{
        (float)pm25_bin,
        (float)ap_temperature_bin(temperature_c),
        (float)ap_humidity_bin(humidity_percent),
        (float)ap_base_score(pm25_bin)
    }};

{tree_code}
}}

#endif  // AIR_PURIFIER_MODEL_H
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--header-out", type=Path, default=DEFAULT_HEADER)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x, y, sheet_name = load_dataset(args.data)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    evaluation_model = make_model(args.random_state)
    evaluation_model.fit(x_train, y_train)
    y_pred = evaluation_model.predict(x_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    cv_scores = cross_val_score(make_model(args.random_state), x, y, cv=cv)

    # Refit on every validated rule for the deployable artifact.
    final_model = make_model(args.random_state)
    final_model.fit(x, y)

    label_ids = sorted(MODE_NAMES)
    label_distribution = Counter(y)
    report = {
        "dataset": {
            "path": str(args.data.resolve()),
            "sheet": sheet_name,
            "rows": len(y),
            "features": list(FEATURE_NAMES),
            "excluded_columns": ["rule_id", "target_level", "level_name"],
            "class_distribution": {
                str(label): label_distribution[label] for label in label_ids
            },
        },
        "holdout": {
            "test_size": len(y_test),
            "random_state": args.random_state,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "confusion_matrix": confusion_matrix(
                y_test, y_pred, labels=label_ids
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                y_pred,
                labels=label_ids,
                target_names=[MODE_NAMES[label] for label in label_ids],
                output_dict=True,
                zero_division=0,
            ),
        },
        "cross_validation": {
            "method": "StratifiedKFold(n_splits=5, shuffle=True)",
            "accuracy_scores": [float(score) for score in cv_scores],
            "mean_accuracy": float(cv_scores.mean()),
            "std_accuracy": float(cv_scores.std()),
        },
        "final_model": {
            "algorithm": "DecisionTreeClassifier",
            "trained_rows": len(y),
            "max_depth_limit": 4,
            "actual_depth": int(final_model.tree_.max_depth),
            "node_count": int(final_model.tree_.node_count),
            "leaf_count": int(final_model.tree_.n_leaves),
            "feature_importance": {
                name: float(value)
                for name, value in zip(FEATURE_NAMES, final_model.feature_importances_)
            },
            "rules": export_text(final_model, feature_names=list(FEATURE_NAMES)),
        },
    }

    bundle = {
        "model": final_model,
        "feature_names": list(FEATURE_NAMES),
        "mode_names": MODE_NAMES,
        "metadata": report["final_model"],
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)

    portable_model = {
        "format_version": 1,
        "feature_names": list(FEATURE_NAMES),
        "mode_names": {str(key): value for key, value in MODE_NAMES.items()},
        "encoding": {
            "pm25_range": PM25_RANGE_TO_BIN,
            "temperature_range": TEMPERATURE_RANGE_TO_BIN,
            "humidity_range": HUMIDITY_RANGE_TO_BIN,
        },
        "tree": tree_as_dict(final_model),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(portable_model, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_firmware_header(final_model, args.header_out)

    print(f"Rows: {len(y)} | class distribution: {dict(sorted(label_distribution.items()))}")
    print(f"Holdout accuracy: {report['holdout']['accuracy']:.4f} ({len(y_test)} rows)")
    print(
        "5-fold CV accuracy: "
        f"{report['cross_validation']['mean_accuracy']:.4f} "
        f"+/- {report['cross_validation']['std_accuracy']:.4f}"
    )
    print(
        f"Final tree: depth={final_model.tree_.max_depth}, "
        f"nodes={final_model.tree_.node_count}, leaves={final_model.tree_.n_leaves}"
    )
    print("\nLearned rules:\n" + report["final_model"]["rules"])
    print(f"Saved model: {args.model_out}")
    print(f"Saved portable JSON: {args.json_out}")
    print(f"Saved metrics: {args.report_out}")
    print(f"Saved firmware header: {args.header_out}")


if __name__ == "__main__":
    main()
