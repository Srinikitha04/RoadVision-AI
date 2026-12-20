
from pathlib import Path
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "explainable_ai"
OUT.mkdir(parents=True, exist_ok=True)

print("STEP 71.2 SHAP EXPLAINABILITY STARTED")

# Load existing trained model
bundle = joblib.load(
    ROOT / "models" / "environment_classifier.joblib"
)

model = bundle["model"]
features = bundle["feature_columns"]
classes = list(model.classes_)

# Load environmental features
df = pd.read_csv(
    ROOT / "outputs" / "adaptive_perception"
    / "environment_features.csv"
)

# Select balanced explanation samples
sample = pd.concat([
    group.sample(
        n=min(40, len(group)),
        random_state=42
    )
    for _, group in df.groupby("condition")
]).reset_index(drop=True)

X = sample[features]

print("Samples:", len(X))
print("Features:", len(features))
print("Classes:", classes)

# Generate SHAP explanations
explainer = shap.TreeExplainer(model)
explanation = explainer(X)

values = np.asarray(explanation.values)
base = np.asarray(explanation.base_values)

print("SHAP shape:", values.shape)

expected_shape = (
    len(X), len(features), len(classes)
)

assert values.shape == expected_shape

# Verify SHAP additivity
probabilities = model.predict_proba(X)
reconstructed = base + values.sum(axis=1)

max_error = float(
    np.max(np.abs(probabilities - reconstructed))
)

assert max_error < 1e-5, "SHAP verification failed"

# Global feature importance
importance = np.abs(values).mean(axis=(0, 2))

importance_df = pd.DataFrame({
    "feature": features,
    "mean_absolute_shap": importance
}).sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance_df.to_csv(
    OUT / "shap_global_importance.csv",
    index=False
)

# Global importance chart
top = importance_df.head(15).iloc[::-1]

plt.figure(figsize=(12, 8))
plt.barh(
    top["feature"],
    top["mean_absolute_shap"],
    color="#0891b2"
)
plt.xlabel("Mean absolute SHAP value")
plt.title("RoadVision AI | Global SHAP Importance")
plt.tight_layout()
plt.savefig(
    OUT / "shap_global_importance.png",
    dpi=220
)
plt.close()

# Class-specific feature importance
class_importance = np.abs(values).mean(axis=0)

class_df = pd.DataFrame(
    class_importance,
    index=features,
    columns=classes
)

class_df.to_csv(
    OUT / "shap_class_importance.csv"
)

top_features = importance_df.head(15)["feature"]

heatmap_data = class_df.loc[top_features]

fig, ax = plt.subplots(figsize=(14, 9))

im = ax.imshow(
    heatmap_data.values,
    cmap="Blues",
    aspect="auto"
)

ax.set_xticks(range(len(classes)))
ax.set_xticklabels(
    classes,
    rotation=30,
    ha="right"
)

ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features)

fig.colorbar(im, ax=ax, label="Mean absolute SHAP")
ax.set_title(
    "RoadVision AI | Class-wise SHAP Explanations"
)

plt.tight_layout()
plt.savefig(
    OUT / "shap_class_heatmap.png",
    dpi=220
)
plt.close()

# Individual prediction explanations
local_dir = OUT / "individual_explanations"
local_dir.mkdir(exist_ok=True)

predictions = model.predict(X)
records = []

for condition in sample["condition"].unique():

    candidates = np.flatnonzero(
        (sample["condition"].to_numpy() == condition)
        & (predictions == condition)
    )

    if len(candidates) == 0:
        candidates = np.flatnonzero(
            sample["condition"].to_numpy() == condition
        )

    i = int(candidates[0])

    predicted = predictions[i]
    class_index = classes.index(predicted)

    local = shap.Explanation(
        values=values[i, :, class_index],
        base_values=float(base[i, class_index]),
        data=X.iloc[i].to_numpy(),
        feature_names=features
    )

    shap.plots.waterfall(
        local,
        max_display=12,
        show=False
    )

    plt.title(
        f"RoadVision AI | {condition}\n"
        f"Predicted: {predicted}"
    )

    plt.tight_layout()

    plt.savefig(
        local_dir / f"{condition}_waterfall.png",
        dpi=220,
        bbox_inches="tight"
    )

    plt.close("all")

    ranked = np.argsort(
        np.abs(values[i, :, class_index])
    )[::-1][:5]

    for rank, j in enumerate(ranked, start=1):
        records.append({
            "frame_id": str(sample.iloc[i]["frame_id"]),
            "actual_condition": condition,
            "predicted_condition": str(predicted),
            "prediction_probability": float(
                probabilities[i, class_index]
            ),
            "rank": rank,
            "feature": features[j],
            "feature_value": float(X.iloc[i, j]),
            "shap_value": float(
                values[i, j, class_index]
            )
        })

pd.DataFrame(records).to_csv(
    OUT / "shap_individual_explanations.csv",
    index=False
)

# Final summary
summary = {
    "project": "RoadVision AI",
    "step": "71.2",
    "model": "RandomForestClassifier",
    "explainer": "TreeExplainer",
    "explained_samples": len(X),
    "feature_count": len(features),
    "class_count": len(classes),
    "shap_shape": list(values.shape),
    "max_additivity_error": max_error,
    "additivity_verified": True,
    "top_feature": str(
        importance_df.iloc[0]["feature"]
    ),
    "individual_explanations": len(
        sample["condition"].unique()
    ),
    "independent_test_only": False,
    "synthetic_conditions": True,
    "real_weather_validation": False,
    "safety_validation": False
}

with open(
    OUT / "shap_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4)

print("\n========== STEP 71.2 SHAP SUMMARY ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nTOP 10 IMPORTANT FEATURES")
print(importance_df.head(10).to_string(index=False))

print("\nOutput:", OUT)
print("STEP 71.2 COMPLETED SUCCESSFULLY")
