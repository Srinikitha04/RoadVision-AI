
from pathlib import Path
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "explainable_ai"
YOLO = OUT / "yolo"

print("\nSTEP 71.4 XAI DASHBOARD STARTED")

# Load previous results
with open(OUT / "shap_summary.json") as f:
    shap_summary = json.load(f)

with open(YOLO / "yolo_xai_summary.json") as f:
    yolo_summary = json.load(f)

objects = pd.read_csv(
    YOLO / "object_explanation_summary.csv"
)

required_images = [
    OUT / "shap_global_importance.png",
    OUT / "shap_class_heatmap.png",
    OUT / "individual_explanations" / "fog_waterfall.png",
    OUT / "individual_explanations" / "low_brightness_waterfall.png",
    YOLO / "car_explanation.png",
    YOLO / "person_explanation.png",
    YOLO / "bicycle_explanation.png"
]

for path in required_images:
    if not path.exists():
        raise FileNotFoundError(path)

assert shap_summary["additivity_verified"]
assert yolo_summary["verification_passed"]
assert len(objects) == yolo_summary["explained_objects"]

# Dashboard theme
BG = "#0f172a"
PANEL = "#1e293b"
WHITE = "#f8fafc"
CYAN = "#38bdf8"
MUTED = "#94a3b8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": WHITE,
    "axes.labelcolor": WHITE,
    "xtick.color": WHITE,
    "ytick.color": WHITE
})

def show_image(ax, path, title):
    ax.imshow(mpimg.imread(path))
    ax.set_title(
        title,
        color=WHITE,
        fontsize=14,
        fontweight="bold",
        pad=12
    )
    ax.axis("off")

# ==========================================
# DASHBOARD 1: INTEGRATED XAI
# ==========================================

fig = plt.figure(figsize=(24, 17), facecolor=BG)

gs = fig.add_gridspec(
    3, 3,
    left=0.035,
    right=0.965,
    top=0.87,
    bottom=0.09,
    hspace=0.30,
    wspace=0.18
)

fig.suptitle(
    "ROADVISION AI | EXPLAINABLE ARTIFICIAL INTELLIGENCE",
    fontsize=28,
    fontweight="bold",
    y=0.975
)

fig.text(
    0.5, 0.935,
    "Random Forest + SHAP | YOLOv8n + Occlusion Sensitivity",
    ha="center",
    fontsize=17,
    color=CYAN
)

fig.text(
    0.5, 0.902,
    "280 Explained Samples | 33 Features | 7 Conditions | "
    "3 Objects | 216 Occlusion Records",
    ha="center",
    fontsize=14,
    color=MUTED
)

show_image(
    fig.add_subplot(gs[0, 0]),
    required_images[0],
    "Global SHAP Importance"
)

show_image(
    fig.add_subplot(gs[0, 1]),
    required_images[1],
    "Class-wise SHAP Explanations"
)

# Object confidence comparison
ax = fig.add_subplot(gs[0, 2])
ax.set_facecolor(PANEL)

labels = objects["target_class"].str.title()
x = range(len(objects))

ax.bar(
    [i - 0.18 for i in x],
    objects["baseline_confidence"] * 100,
    width=0.36,
    color=CYAN,
    label="Baseline confidence"
)

ax.bar(
    [i + 0.18 for i in x],
    objects["maximum_confidence_drop"] * 100,
    width=0.36,
    color="#fb923c",
    label="Maximum drop (pp)"
)

ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylim(0, 110)
ax.set_ylabel("Confidence (%) / Drop (pp)")
ax.set_title(
    "Object Confidence Sensitivity",
    fontsize=14,
    fontweight="bold"
)

ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

ax.legend(
    facecolor=PANEL,
    labelcolor=WHITE,
    fontsize=10
)

for spine in ax.spines.values():
    spine.set_color(MUTED)

# Individual SHAP explanations
show_image(
    fig.add_subplot(gs[1, 0]),
    required_images[2],
    "Fog Prediction Explanation"
)

show_image(
    fig.add_subplot(gs[1, 1]),
    required_images[3],
    "Low Brightness Explanation"
)

# Verification panel
ax = fig.add_subplot(gs[1, 2])
ax.axis("off")

ax.text(
    0.05, 0.95,
    "XAI VERIFICATION",
    fontsize=19,
    fontweight="bold",
    color=CYAN,
    transform=ax.transAxes
)

verification_text = (
    "SHAP TreeExplainer: VERIFIED\n\n"
    "SHAP additivity: PASSED\n\n"
    f"Maximum additivity error:\n"
    f"{shap_summary['max_additivity_error']:.2e}\n\n"
    "YOLO occlusion checks: PASSED\n\n"
    f"Inference images: "
    f"{yolo_summary['inference_images']}\n\n"
    f"Execution time: "
    f"{yolo_summary['elapsed_seconds']:.2f} seconds\n\n"
    f"Top SHAP feature:\n"
    f"{shap_summary['top_feature']}"
)

ax.text(
    0.05, 0.83,
    verification_text,
    fontsize=13,
    va="top",
    transform=ax.transAxes,
    bbox=dict(
        facecolor=PANEL,
        edgecolor=CYAN,
        boxstyle="round,pad=0.8"
    )
)

# YOLO explanations
show_image(
    fig.add_subplot(gs[2, 0]),
    required_images[4],
    "Car Explainability"
)

show_image(
    fig.add_subplot(gs[2, 1]),
    required_images[5],
    "Person Explainability"
)

show_image(
    fig.add_subplot(gs[2, 2]),
    required_images[6],
    "Bicycle Explainability"
)

fig.text(
    0.5, 0.045,
    "Research prototype | Synthetic conditions | "
    "Not independently validated for real weather, "
    "causality or driving safety",
    ha="center",
    fontsize=13,
    color=MUTED
)

dashboard_path = OUT / "integrated_xai_dashboard.png"

fig.savefig(
    dashboard_path,
    dpi=180,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# DASHBOARD 2: ALL CONDITION EXPLANATIONS
# ==========================================

conditions = [
    "original",
    "low_brightness",
    "high_brightness",
    "gaussian_blur",
    "fog",
    "rain",
    "noise"
]

fig, axes = plt.subplots(
    2, 4,
    figsize=(25, 14),
    facecolor=BG
)

fig.suptitle(
    "ROADVISION AI | ENVIRONMENTAL DECISION EXPLANATIONS",
    fontsize=26,
    fontweight="bold",
    y=0.97
)

for ax, condition in zip(axes.flat, conditions):
    path = (
        OUT / "individual_explanations"
        / f"{condition}_waterfall.png"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    show_image(
        ax,
        path,
        condition.replace("_", " ").title()
    )

ax = axes.flat[-1]
ax.axis("off")

ax.text(
    0.5, 0.83,
    "ROADVISION AI",
    ha="center",
    fontsize=23,
    fontweight="bold",
    color=CYAN
)

ax.text(
    0.5, 0.65,
    "SHAP TreeExplainer\n\n"
    "7 Environmental Conditions\n\n"
    "33 Input Features\n\n"
    "280 Explained Samples",
    ha="center",
    fontsize=17,
    va="top",
    linespacing=1.2,
    color=WHITE
)

fig.text(
    0.5, 0.025,
    "Synthetic-condition model explanations | "
    "Not independent real-world validation",
    ha="center",
    color=MUTED,
    fontsize=13
)

fig.subplots_adjust(left=0.025, right=0.975, bottom=0.075, top=0.87, wspace=0.07, hspace=0.20)

condition_path = OUT / "condition_xai_dashboard.png"

fig.savefig(
    condition_path,
    dpi=180,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)

# ==========================================
# FINAL VERIFICATION AND SUMMARY
# ==========================================

assert dashboard_path.stat().st_size > 0
assert condition_path.stat().st_size > 0

summary = {
    "project": "RoadVision AI",
    "step": "71.4",
    "module": "Integrated Explainable AI",
    "environment_model": shap_summary["model"],
    "environment_explainer": "SHAP TreeExplainer",
    "object_detection_model": yolo_summary["model"],
    "object_explainer": "Occlusion Sensitivity",
    "explained_samples": shap_summary["explained_samples"],
    "feature_count": shap_summary["feature_count"],
    "environment_classes": shap_summary["class_count"],
    "individual_shap_explanations": len(conditions),
    "shap_additivity_verified": True,
    "max_additivity_error":
        shap_summary["max_additivity_error"],
    "top_shap_feature": shap_summary["top_feature"],
    "explained_objects": yolo_summary["explained_objects"],
    "occluded_images": yolo_summary["occluded_images"],
    "inference_images": yolo_summary["inference_images"],
    "explanation_records": yolo_summary["explanation_records"],
    "integrated_dashboards": 2,
    "dashboard_verification_passed": True,
    "independent_test_only": False,
    "synthetic_conditions": True,
    "real_weather_validation": False,
    "causal_validation": False,
    "ground_truth_validation": False,
    "safety_validation": False
}

with open(OUT / "xai_final_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

report = [
    "ROADVISION AI - FINAL XAI REPORT",
    "=" * 50,
    ""
]

report.extend(
    f"{key}: {value}"
    for key, value in summary.items()
)

report.extend([
    "",
    "OBJECT EXPLANATION RESULTS",
    objects.to_string(index=False),
    "",
    "LIMITATIONS",
    "SHAP explains the environmental classifier.",
    "Occlusion measures detector sensitivity.",
    "Neither method establishes driving safety.",
    "Independent real-world validation is pending."
])

(OUT / "xai_final_report.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n========== STEP 71 FINAL SUMMARY ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nIntegrated XAI dashboard generated")
print("Environmental explanation dashboard generated")
print("Final report generated")
print("Verification checks passed")
print(f"Output: {OUT}")
print("STEP 71 COMPLETED SUCCESSFULLY")
