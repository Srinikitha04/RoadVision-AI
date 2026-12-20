
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".csv",
    ".json",
    ".txt",
    ".mp4",
    ".html",
    ".pdf"
}


MODULE_GROUPS = {

    "Camera & Road Perception": [
        "real_road",
        "batch_evaluation",
        "failure_analysis",
        "shadow_robust",
        "object_detection",
        "object_detection_analysis",
        "integrated_perception",
        "road_segmentation",
        "road_boundaries",
        "drivable_area",
        "road_evaluation",
        "final_road_module"
    ],

    "LiDAR & Sensor Fusion": [
        "lidar",
        "noise_removal",
        "voxel_downsampling",
        "ground_segmentation",
        "obstacle_clustering",
        "bounding_boxes",
        "sensor_fusion",
        "multiframe_sensor_fusion",
        "coordinate_transformation",
        "advanced_lidar_projection",
        "yolo_lidar_association",
        "object_distance_estimation",
        "integrated_fusion_dashboard"
    ],

    "Object Tracking": [
        "sequential_perception",
        "bytetrack_tracking",
        "unique_tracking_ids",
        "movement_trajectory_analysis",
        "integrated_video_perception"
    ],

    "GIS & Cartography": [
        "birds_eye_view",
        "road_geometry",
        "lane_boundary_mapping",
        "road_segment_centerlines",
        "road_marking_mapping",
        "gis_mapping"
    ],

    "Annotation Quality": [
        "annotation_schema_validation",
        "annotation_completeness",
        "annotation_geometry_validation",
        "temporal_annotation_quality",
        "final_annotation_qa"
    ],

    "ADAS Intelligence": [
        "object_proximity_analysis",
        "relative_closing_rate",
        "ttc_proxy_analysis",
        "road_lane_context",
        "integrated_adas_research"
    ],

    "Environmental Robustness": [
        "detection_robustness",
        "detection_recovery"
    ],

    "Adaptive Perception": [
        "adaptive_perception"
    ],

    "Explainable AI": [
        "explainable_ai"
    ]
}


def friendly_name(name):

    return name.replace("_", " ").title()


def available_folders():

    if not OUTPUTS.is_dir():
        return []

    return sorted(
        p.name
        for p in OUTPUTS.iterdir()
        if p.is_dir()
    )


def list_artifacts(folder):

    directory = OUTPUTS / folder

    if not directory.is_dir():
        return []

    return sorted(
        p for p in directory.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def read_json(relative_path):

    path = OUTPUTS / relative_path

    try:
        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return data if isinstance(data, dict) else {}

    except (OSError, ValueError):
        return {}


def read_csv_preview(path, rows=200):

    try:
        return pd.read_csv(
            path,
            nrows=rows
        )

    except UnicodeDecodeError:

        return pd.read_csv(
            path,
            nrows=rows,
            encoding="latin-1"
        )


def model_status():

    return {
        "YOLOv8n": (
            MODELS / "yolov8n.pt"
        ).is_file(),

        "Environmental Classifier": (
            MODELS / "environment_classifier.joblib"
        ).is_file()
    }


def file_size_mb(path):

    return path.stat().st_size / (1024 ** 2)


def project_inventory():

    folders = available_folders()

    records = []

    for folder in folders:

        artifacts = list_artifacts(folder)

        records.append({
            "Module": friendly_name(folder),
            "Folder": folder,
            "Available artifacts": len(artifacts),

            "Images": sum(
                p.suffix.lower() in {
                    ".png", ".jpg", ".jpeg", ".webp"
                }
                for p in artifacts
            ),

            "CSV files": sum(
                p.suffix.lower() == ".csv"
                for p in artifacts
            ),

            "Videos": sum(
                p.suffix.lower() == ".mp4"
                for p in artifacts
            )
        })

    return pd.DataFrame(
        records,
        columns=[
            "Module",
            "Folder",
            "Available artifacts",
            "Images",
            "CSV files",
            "Videos"
        ]
    )


if __name__ == "__main__":

    inventory = project_inventory()

    print("ROADVISION AI DATA LOADER")

    print("Project root:", ROOT)

    print(
        "Output folders:",
        len(available_folders())
    )

    print(
        "Available artifacts:",
        inventory["Available artifacts"].sum()
    )

    print("Model status:", model_status())

    print("DATA LOADER VERIFICATION COMPLETED")
