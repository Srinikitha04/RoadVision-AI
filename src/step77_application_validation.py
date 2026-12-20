import ast
import json
import sys
import time
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]

APP = ROOT / "app"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"

VALIDATION = ROOT / "validation"
VALIDATION.mkdir(exist_ok=True)

sys.path.insert(0, str(APP))

results = []


# ==========================================
# TEST EXECUTION
# ==========================================

def test(name, function):

    start = time.perf_counter()

    try:
        detail = function()
        status = "PASS"

    except Exception as error:
        status = "FAIL"
        detail = str(error)

    elapsed = round(time.perf_counter() - start, 3)

    results.append({
        "test": name,
        "status": status,
        "details": str(detail),
        "elapsed_seconds": elapsed
    })

    print(
        f"{status} | {name} | {detail}",
        flush=True
    )


# ==========================================
# PYTHON SYNTAX VERIFICATION
# ==========================================

def validate_syntax():

    files = sorted(APP.rglob("*.py"))

    assert files, "No application files found"

    for path in files:

        source = path.read_text(
            encoding="utf-8-sig"
        )

        ast.parse(
            source,
            filename=str(path)
        )

    return f"{len(files)} Python files verified"


# ==========================================
# MODEL VERIFICATION
# ==========================================

def validate_models():

    names = [
        "yolov8n.pt",
        "environment_classifier.joblib"
    ]

    for name in names:

        path = MODELS / name

        assert path.is_file(), (
            f"Missing model: {name}"
        )

        assert path.stat().st_size > 0, (
            f"Empty model: {name}"
        )

    return "2/2 model artifacts available"


# ==========================================
# DATASET VERIFICATION
# ==========================================

def validate_dataset():

    sequence = (
        ROOT
        / "data"
        / "kitti_raw"
        / "2011_09_26"
        / "2011_09_26_drive_0005_sync"
    )

    camera_folder = (
        sequence / "image_02" / "data"
    )

    lidar_folder = (
        sequence / "velodyne_points" / "data"
    )

    images = {
        path.stem
        for path in camera_folder.glob("*.png")
    }

    lidar = {
        path.stem
        for path in lidar_folder.glob("*.bin")
    }

    assert images, "Camera frames not found"

    assert lidar, "LiDAR frames not found"

    assert images == lidar, (
        "Camera-LiDAR frame IDs mismatch"
    )

    assert len(images) == 154, (
        f"Unexpected frame count: {len(images)}"
    )

    return "154 camera and LiDAR frame IDs matched"


# ==========================================
# RESEARCH SOURCE VERIFICATION
# ==========================================

def validate_sources():

    sources = [
        "detection_robustness/robustness_summary.json",
        "detection_robustness/robustness_condition_summary.csv",
        "detection_recovery/recovery_condition_summary.csv",
        "adaptive_perception/adaptive_summary.json",
        "adaptive_perception/adaptive_condition_summary.csv",
        "explainable_ai/xai_final_summary.json",
        "gis_mapping/gis_frame_metrics.csv",
        "final_annotation_qa/qa_frame_review_queue.csv",
        "integrated_adas_research/integrated_adas_frame_metrics.csv",
        "movement_trajectory_analysis/trajectory_tracks.csv",
        "movement_trajectory_analysis/motion_observations.csv"
    ]

    for source in sources:

        path = OUTPUTS / source

        assert path.is_file(), (
            f"Missing source: {source}"
        )

        if path.suffix == ".json":

            data = json.loads(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

            assert data, (
                f"Empty JSON: {source}"
            )

        elif path.suffix == ".csv":

            data = pd.read_csv(path)

            assert not data.empty, (
                f"Empty CSV: {source}"
            )

    return "11/11 research sources readable"


# ==========================================
# EXPLAINABLE AI VERIFICATION
# ==========================================

def validate_xai():

    path = (
        OUTPUTS
        / "explainable_ai"
        / "xai_final_summary.json"
    )

    data = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    assert data["explained_samples"] == 280

    assert data["feature_count"] == 33

    assert data["environment_classes"] == 7

    assert data["explained_objects"] == 3

    assert data["explanation_records"] == 216

    assert data["shap_additivity_verified"] is True

    assert data["dashboard_verification_passed"] is True

    assert data["max_additivity_error"] < 1e-10

    return "Saved SHAP and YOLO XAI metrics verified"


# ==========================================
# STREAMLIT APPLICATION TESTING
# ==========================================

PAGES = [
    "Overview",
    "Camera & Road Perception",
    "LiDAR & Sensor Fusion",
    "Object Tracking",
    "GIS & Cartography",
    "Annotation Quality",
    "ADAS Intelligence",
    "Environmental Robustness",
    "Adaptive Perception",
    "Explainable AI",
    "Reports & Data Explorer"
]


def assert_no_ui_exceptions(app):

    errors = [
        str(getattr(error, "message", error))
        for error in app.exception
    ]

    assert not errors, " | ".join(errors)


def validate_page(page):

    app = AppTest.from_file(
        str(APP / "main.py"),
        default_timeout=120
    )

    app.run()

    assert_no_ui_exceptions(app)

    navigation = None

    for radio in app.sidebar.radio:

        if (
            page in radio.options
            and "Overview" in radio.options
        ):

            navigation = radio
            break

    assert navigation is not None, (
        "Navigation radio not found"
    )

    if navigation.value != page:

        navigation.set_value(page)

        app.run()

    assert_no_ui_exceptions(app)

    selected = any(
        radio.value == page
        and "Overview" in radio.options
        for radio in app.sidebar.radio
    )

    assert selected, (
        f"Page navigation failed: {page}"
    )

    return "Page rendered without reported exceptions"


# ==========================================
# MAIN APPLICATION VALIDATION
# ==========================================

def main():

    print("\n" + "=" * 60)

    print(
        "ROADVISION AI - STEP 77 APPLICATION VALIDATION"
    )

    print("=" * 60)

    test(
        "Python syntax",
        validate_syntax
    )

    test(
        "Model availability",
        validate_models
    )

    test(
        "Camera-LiDAR frame alignment",
        validate_dataset
    )

    test(
        "Research source files",
        validate_sources
    )

    test(
        "Saved XAI verification",
        validate_xai
    )

    for page in PAGES:

        test(
            f"UI: {page}",
            lambda selected=page:
            validate_page(selected)
        )

    passed = sum(
        item["status"] == "PASS"
        for item in results
    )

    failed = sum(
        item["status"] == "FAIL"
        for item in results
    )

    summary = {
        "project": "RoadVision AI",
        "step": 77,
        "total_tests": len(results),
        "passed": passed,
        "failed": failed,
        "automated_checks_passed": failed == 0,
        "manual_browser_testing_required": True,
        "safety_validation": False,
        "results": results
    }

    pd.DataFrame(results).to_csv(
        VALIDATION / "application_tests.csv",
        index=False
    )

    with open(
        VALIDATION / "application_validation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(
        "\n========== FINAL VALIDATION SUMMARY =========="
    )

    print("Total tests:", len(results))
    print("Passed:", passed)
    print("Failed:", failed)

    print("Output:", VALIDATION)

    if failed == 0:

        print(
            "AUTOMATED APPLICATION CHECKS PASSED"
        )

    else:

        print(
            "REVIEW FAILED TESTS BEFORE FINAL COMPLETION"
        )


if __name__ == "__main__":
    main()