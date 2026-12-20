from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import json
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step69_utils import apply_condition


ROOT = Path(__file__).resolve().parents[1]

DATA = (
    ROOT / "data/kitti_raw/2011_09_26"
    / "2011_09_26_drive_0005_sync"
    / "image_02/data"
)

OUT = ROOT / "outputs/adaptive_perception"
OUT.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    "original",
    "low_brightness",
    "high_brightness",
    "gaussian_blur",
    "fog",
    "rain",
    "noise"
]

SEED = 42


# =====================================
# IMAGE FEATURE EXTRACTION
# =====================================

def extract_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    gray_float = gray.astype(np.float32)

    laplacian = cv2.Laplacian(
        gray, cv2.CV_64F
    )

    smooth = cv2.GaussianBlur(
        gray_float, (5, 5), 0
    )

    residual = gray_float - smooth

    edges = cv2.Canny(gray, 50, 150)

    dark_channel = np.min(
        image, axis=2
    ).astype(np.float32)

    dark_channel = cv2.erode(
        dark_channel,
        np.ones((15, 15), np.uint8)
    )

    gx = cv2.Sobel(
        gray_float, cv2.CV_32F, 1, 0
    )

    gy = cv2.Sobel(
        gray_float, cv2.CV_32F, 0, 1
    )

    histogram = np.histogram(
        gray, bins=16, range=(0, 256)
    )[0].astype(float)

    histogram /= max(histogram.sum(), 1)

    features = {
        "brightness_mean": float(gray.mean()),
        "brightness_std": float(gray.std()),
        "brightness_p10": float(np.percentile(gray, 10)),
        "brightness_p50": float(np.percentile(gray, 50)),
        "brightness_p90": float(np.percentile(gray, 90)),
        "dark_pixel_ratio": float(np.mean(gray < 40)),
        "bright_pixel_ratio": float(np.mean(gray > 220)),
        "saturation_mean": float(hsv[:, :, 1].mean()),
        "saturation_std": float(hsv[:, :, 1].std()),
        "laplacian_variance": float(laplacian.var()),
        "noise_residual_std": float(residual.std()),
        "noise_residual_mean": float(np.abs(residual).mean()),
        "edge_density": float(np.mean(edges > 0)),
        "dark_channel_mean": float(dark_channel.mean()),
        "gradient_x": float(np.abs(gx).mean()),
        "gradient_y": float(np.abs(gy).mean()),
        "gradient_ratio": float(
            np.abs(gx).mean() /
            (np.abs(gy).mean() + 1e-6)
        )
    }

    for i, value in enumerate(histogram):

        features[f"histogram_{i}"] = float(value)

    return features


# =====================================
# BUILD SYNTHETIC TRAINING DATASET
# =====================================

def main():

    files = sorted(
        p for p in DATA.iterdir()
        if p.suffix.lower() in [
            ".png", ".jpg", ".jpeg"
        ]
    )

    assert len(files) == 154, (
        "Unexpected dataset size"
    )

    records = []

    print("\nSTEP 70 CLASSIFIER STARTED")

    for idx, path in enumerate(files):

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(str(path))

        for condition in CONDITIONS:

            modified = apply_condition(
                image, condition
            )

            features = extract_features(modified)

            records.append({
                "frame_id": path.stem,
                "condition": condition,
                **features
            })

        print(
            f"[{idx + 1}/{len(files)}] "
            f"Features extracted",
            flush=True
        )

    df = pd.DataFrame(records)

    df.to_csv(
        OUT / "environment_features.csv",
        index=False
    )

    feature_columns = [
        c for c in df.columns
        if c not in ["frame_id", "condition"]
    ]

    X = df[feature_columns]
    y = df["condition"]

    # Keep variants of the same frame together.
    # Also group nearby frames into temporal blocks.

    groups = (
        df["frame_id"].astype(int) // 10
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=SEED
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_frames = set(
        df.iloc[train_idx]["frame_id"]
    )

    test_frames = set(
        df.iloc[test_idx]["frame_id"]
    )

    assert train_frames.isdisjoint(test_frames)

    # =====================================
    # TRAIN RANDOM FOREST
    # =====================================

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=SEED,
        class_weight="balanced",
        n_jobs=-1
    )

    classifier.fit(X_train, y_train)

    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CONDITIONS,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        OUT / "classification_report.csv"
    )

    # =====================================
    # SAVE TRAINED MODEL
    # =====================================

    model_path = (
        ROOT / "models"
        / "environment_classifier.joblib"
    )

    joblib.dump({
        "model": classifier,
        "feature_columns": feature_columns,
        "conditions": CONDITIONS
    }, model_path)

    # =====================================
    # SAVE TEST PREDICTIONS
    # =====================================

    test_results = df.iloc[test_idx][[
        "frame_id", "condition"
    ]].copy()

    test_results["predicted_condition"] = predictions

    test_results["correct"] = (
        test_results["condition"]
        == test_results["predicted_condition"]
    )

    test_results.to_csv(
        OUT / "condition_predictions.csv",
        index=False
    )

    # =====================================
    # CONFUSION MATRIX
    # =====================================

    fig, ax = plt.subplots(figsize=(11, 9))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=CONDITIONS,
        cmap="Blues",
        xticks_rotation=40,
        ax=ax
    )

    ax.set_title(
        "RoadVision AI | Environmental Classification"
    )

    plt.tight_layout()

    plt.savefig(
        OUT / "environment_confusion_matrix.png",
        dpi=180
    )

    plt.close(fig)

    # =====================================
    # FEATURE IMPORTANCE
    # =====================================

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": classifier.feature_importances_
    }).sort_values(
        "importance", ascending=False
    )

    importance.to_csv(
        OUT / "feature_importance.csv",
        index=False
    )

    top = importance.head(15).sort_values(
        "importance"
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        top["feature"],
        top["importance"],
        color="#0891b2"
    )

    ax.set_title(
        "RoadVision AI | Environmental Feature Importance"
    )

    ax.set_xlabel("Random Forest Importance")

    plt.tight_layout()

    plt.savefig(
        OUT / "environment_feature_importance.png",
        dpi=180
    )

    plt.close(fig)

    # =====================================
    # FINAL SUMMARY
    # =====================================

    summary = {
        "project": "RoadVision AI",
        "step": 70,
        "source_frames": len(files),
        "conditions": len(CONDITIONS),
        "total_samples": len(df),
        "feature_count": len(feature_columns),
        "training_samples": len(train_idx),
        "testing_samples": len(test_idx),
        "training_frames": len(train_frames),
        "testing_frames": len(test_frames),
        "frame_overlap": 0,
        "accuracy_pct": round(accuracy * 100, 4),
        "macro_f1": round(
            report["macro avg"]["f1-score"], 4
        ),
        "model": "RandomForestClassifier",
        "synthetic_conditions": True,
        "real_weather_validation": False,
        "safety_validation": False
    }

    (OUT / "environment_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print("\n========== STEP 70 CLASSIFIER SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        y_test,
        predictions,
        labels=CONDITIONS,
        zero_division=0
    ))

    print("Model saved:", model_path)

    print("STEP 70.1 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()