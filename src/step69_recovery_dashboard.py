from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "detection_recovery"

df = pd.read_csv(
    OUT / "recovery_condition_summary.csv"
)

labels = [
    c.replace("_", " ").title()
    for c in df["condition"]
]

x = np.arange(len(labels))
width = 0.35

plt.style.use("dark_background")

fig, axes = plt.subplots(
    2, 3, figsize=(21, 12)
)

fig.patch.set_facecolor("#0f172a")

for ax in axes.flatten():
    ax.set_facecolor("#1e293b")
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

# 1. Before vs After Retention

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
    label="After",
    color="#38bdf8"
)

ax.set_title("Detection Retention (%)")
ax.set_ylim(0, 110)
ax.legend()

# 2. Improvement

ax = axes[0, 1]

values = df["improvement_pp"]

colors = [
    "#22c55e" if v >= 0 else "#ef4444"
    for v in values
]

bars = ax.bar(x, values, color=colors)

ax.axhline(0, color="white", linewidth=0.8)
ax.set_title("Retention Improvement (pp)")
ax.bar_label(bars, fmt="%.2f", padding=3)
ax.margins(y=0.2)

# 3. Recovered vs Lost

ax = axes[0, 2]

ax.bar(
    x - width / 2,
    df["recovered"],
    width,
    color="#22c55e",
    label="Recovered"
)

ax.bar(
    x + width / 2,
    df["lost"],
    width,
    color="#ef4444",
    label="Lost"
)

ax.set_title("Recovered vs Lost Matches")
ax.legend()

# 4. Recovery Percentage

ax = axes[1, 0]

bars = ax.bar(
    x,
    df["recovery_pct"],
    color="#a78bfa"
)

ax.set_title("Previously Missed Matches Recovered (%)")
ax.set_ylim(0, 100)
ax.bar_label(bars, fmt="%.2f", padding=3)

# 5. Bounding Box Consistency

ax = axes[1, 1]

ax.bar(
    x - width / 2,
    df["mean_before_iou"],
    width,
    color="#64748b",
    label="Before"
)

ax.bar(
    x + width / 2,
    df["mean_after_iou"],
    width,
    color="#2dd4bf",
    label="After"
)

ax.set_title("Mean Matched IoU")
ax.set_ylim(0, 1.1)
ax.legend()

# 6. Enhancement Latency

ax = axes[1, 2]

bars = ax.bar(
    x,
    df["mean_enhancement_ms"],
    color="#f59e0b"
)

ax.set_yscale("log")
ax.set_title("Enhancement Latency (ms, log scale)")
ax.bar_label(bars, fmt="%.1f", padding=3)
ax.margins(y=0.2)

# Common formatting

for ax in axes.flatten():

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
        fontsize=9
    )

fig.suptitle(
    "ROADVISION AI | DETECTION RECOVERY",
    fontsize=25,
    fontweight="bold"
)

fig.text(
    0.5,
    0.925,
    "Step 69 | 154 Frames | 924 Paired Evaluations | "
    "2,002 Inference Runs",
    ha="center",
    fontsize=13,
    color="#94a3b8"
)

fig.text(
    0.5,
    0.015,
    "Synthetic perturbation evaluation | "
    "Baseline consistency, not ground-truth accuracy",
    ha="center",
    fontsize=11,
    color="#94a3b8"
)

plt.tight_layout(rect=[0, 0.04, 1, 0.90])

plt.savefig(
    OUT / "recovery_dashboard.png",
    dpi=180,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.close(fig)


# ==========================================
# BEFORE / AFTER VISUAL COMPARISON
# ==========================================

fig, axes = plt.subplots(
    3, 6, figsize=(25, 10)
)

stage_names = [
    "Original",
    "Degraded",
    "Enhanced"
]

for col, condition in enumerate(df["condition"]):

    path = OUT / "comparisons" / f"{condition}.jpg"

    panel = cv2.imread(str(path))

    if panel is None:
        raise FileNotFoundError(path)

    if panel.shape[0] % 3 != 0:
        raise ValueError(
            f"Invalid comparison dimensions: {path}"
        )

    images = np.split(panel, 3, axis=0)

    for row, image in enumerate(images):

        ax = axes[row, col]

        ax.imshow(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
        )

        ax.axis("off")

        if row == 0:

            ax.set_title(
                condition.replace("_", " ").title(),
                fontsize=13,
                fontweight="bold"
            )

        if col == 0:

            ax.text(
                -0.05,
                0.5,
                stage_names[row],
                transform=ax.transAxes,
                rotation=90,
                va="center",
                ha="right",
                fontsize=13,
                fontweight="bold"
            )

fig.suptitle(
    "RoadVision AI | Original vs Degraded vs Enhanced",
    fontsize=23,
    fontweight="bold"
)

plt.tight_layout(rect=[0.02, 0, 1, 0.94])

plt.savefig(
    OUT / "before_after_comparison.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("\n========== STEP 69 FINAL DASHBOARD ==========")
print("Conditions:", len(df))
print("Recovered:", int(df["recovered"].sum()))
print("Lost:", int(df["lost"].sum()))
print("Net gain:", int(df["net_gain"].sum()))
print("Dashboard generated successfully")
print("Comparison generated successfully")
print("Output:", OUT)
print("STEP 69 COMPLETED SUCCESSFULLY")