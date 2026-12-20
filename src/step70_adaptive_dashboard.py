from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/adaptive_perception"

df = pd.read_csv(
    OUT / "adaptive_condition_summary.csv"
)

actions = pd.read_csv(
    OUT / "adaptive_action_summary.csv",
    index_col=0
)

summary = json.loads(
    (OUT / "adaptive_summary.json").read_text()
)

conditions = df["actual_condition"].tolist()

labels = [
    c.replace("_", " ").title()
    for c in conditions
]

x = np.arange(len(labels))
width = 0.35

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 3, figsize=(22, 12)
)

fig.patch.set_facecolor("#0f172a")

for ax in axes.flat:
    ax.set_facecolor("#1e293b")
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

# 1. Detection retention

ax = axes[0, 0]

ax.bar(
    x - width / 2,
    df["before_retention_pct"],
    width,
    label="Before",
    color="#64748b"
)

ax.bar(
    x + width / 2,
    df["after_retention_pct"],
    width,
    label="Adaptive",
    color="#38bdf8"
)

ax.set_title("Detection Retention (%)")
ax.set_ylim(0, 110)
ax.legend()

# 2. Improvement

ax = axes[0, 1]

bars = ax.bar(
    x,
    df["improvement_pp"],
    color="#22c55e"
)

ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_title("Retention Improvement (pp)")
ax.axhline(0, color="white", linewidth=0.8)
ax.margins(y=0.2)

# 3. Net additional matches

ax = axes[0, 2]

bars = ax.bar(
    x,
    df["net_gain"],
    color="#2dd4bf"
)

ax.bar_label(bars, padding=3)
ax.set_title("Net Additional Baseline Matches")
ax.margins(y=0.2)

# 4. Automatic decision distribution

ax = axes[1, 0]

actions = actions.reindex(
    conditions, fill_value=0
)

bottom = np.zeros(len(conditions))

palette = [
    "#64748b",
    "#38bdf8",
    "#22c55e",
    "#a78bfa",
    "#f59e0b"
]

for i, action in enumerate(actions.columns):

    values = actions[action].to_numpy()

    ax.bar(
        x,
        values,
        bottom=bottom,
        label=action.replace("_", " ").title(),
        color=palette[i % len(palette)]
    )

    bottom += values

ax.set_title("Automatic Enhancement Decisions")
ax.legend(fontsize=8)

# 5. Classifier accuracy

ax = axes[1, 1]

bars = ax.bar(
    x,
    df["classifier_accuracy"],
    color="#a78bfa"
)

ax.bar_label(bars, fmt="%.1f", padding=3)
ax.set_ylim(0, 115)
ax.set_title("Synthetic Condition Accuracy (%)")

# 6. Processing latency

ax = axes[1, 2]

ax.bar(
    x - width / 2,
    df["mean_preprocessing_ms"],
    width,
    label="Preprocessing",
    color="#f59e0b"
)

ax.bar(
    x + width / 2,
    df["mean_pipeline_ms"],
    width,
    label="Full Adaptive Pipeline",
    color="#38bdf8"
)

ax.set_title("Processing Latency (ms)")
ax.legend(fontsize=8)

# Common formatting

for ax in axes.flat:

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
        fontsize=9
    )

fig.suptitle(
    "ROADVISION AI | ADAPTIVE PERCEPTION",
    fontsize=26,
    fontweight="bold"
)

fig.text(
    0.5, 0.925,
    f'{summary["evaluated_frames"]} Held-out Frames | '
    f'{summary["evaluations"]} Evaluations | '
    f'{summary["inference_runs"]} Inference Runs | '
    f'+{summary["net_additional_matches"]} Net Matches',
    ha="center",
    fontsize=13,
    color="#94a3b8"
)

fig.text(
    0.5, 0.015,
    "Synthetic baseline consistency evaluation | "
    "Not ground-truth accuracy or safety validation",
    ha="center",
    fontsize=11,
    color="#94a3b8"
)

plt.tight_layout(rect=[0, 0.04, 1, 0.90])

plt.savefig(
    OUT / "adaptive_dashboard.png",
    dpi=180,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.close(fig)

# =====================================
# VISUAL COMPARISON DASHBOARD
# =====================================

fig, axes = plt.subplots(
    2, 4, figsize=(22, 12)
)

fig.patch.set_facecolor("#0f172a")

for ax in axes.flat:
    ax.axis("off")

for ax, condition in zip(
    axes.flat, conditions
):

    path = (
        OUT / "comparisons"
        / f"{condition}.jpg"
    )

    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    ax.imshow(
        cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )
    )

    ax.set_title(
        condition.replace("_", " ").title(),
        fontsize=14,
        fontweight="bold"
    )

axes.flat[-1].text(
    0.5, 0.5,
    "ROADVISION AI\n\n"
    "Random Forest + YOLOv8n\n\n"
    f'{summary["classifier_accuracy_pct"]:.1f}% '
    "Synthetic Accuracy\n\n"
    f'+{summary["net_additional_matches"]} '
    "Net Matches",
    ha="center",
    va="center",
    fontsize=17,
    color="#38bdf8",
    transform=axes.flat[-1].transAxes
)

fig.suptitle(
    "ROADVISION AI | INTELLIGENT ENVIRONMENT ADAPTATION",
    fontsize=24,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

plt.savefig(
    OUT / "adaptive_visual_comparison.png",
    dpi=180,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.close(fig)

# =====================================
# FINAL VERIFICATION
# =====================================

assert summary["evaluations"] == 280
assert summary["evaluated_frames"] == 40

assert (
    summary["enhancement_applied"]
    + summary["enhancement_bypassed"]
    == summary["evaluations"]
)

assert (
    int(df["net_gain"].sum())
    == summary["net_additional_matches"]
)

print("\n========== STEP 70 FINAL SUMMARY ==========")

print("Classifier accuracy:",
      summary["classifier_accuracy_pct"])

print("Evaluations:",
      summary["evaluations"])

print("Enhancement applied:",
      summary["enhancement_applied"])

print("Enhancement bypassed:",
      summary["enhancement_bypassed"])

print("Net additional matches:",
      summary["net_additional_matches"])

print("Dashboard generated successfully")
print("Visual comparison generated successfully")
print("Verification checks passed")
print("Output:", OUT)

print("STEP 70 COMPLETED SUCCESSFULLY")