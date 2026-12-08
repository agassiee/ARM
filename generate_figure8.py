from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

source = Path("results/models/random_forest_feature_importance.csv")
out = Path("figures")
out.mkdir(exist_ok=True)

df = pd.read_csv(source)

required = {"feature", "importance"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing required columns: {required - set(df.columns)}")
if df[["feature", "importance"]].isna().any().any():
    raise ValueError("Missing values found")
if df["feature"].duplicated().any():
    raise ValueError("Duplicate feature names found")
if not df["importance"].between(0, 1).all():
    raise ValueError("Importance values outside [0, 1]")
if abs(df["importance"].sum() - 1.0) > 1e-6:
    raise ValueError("Importance values do not sum to 1")

top = df.nlargest(10, "importance").copy()
top["feature_type"] = top["feature"].apply(
    lambda x: "QRDR mutation"
    if x.startswith(("gyrA_", "gyrB_", "parC_", "parE_"))
    else "Acquired feature"
)
top = top.sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6.5))
colors = [
    "tab:blue" if t == "QRDR mutation" else "tab:orange"
    for t in top["feature_type"]
]

bars = ax.barh(top["feature"], top["importance"], color=colors)

ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
ax.set_xlabel("Mean decrease in impurity importance")
ax.set_ylabel("Genomic feature")
ax.set_title(
    "Top 10 Random Forest features\n"
    "Exploratory importance from the full development cohort"
)
ax.set_xlim(0, top["importance"].max() * 1.22)
ax.grid(axis="x", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)

from matplotlib.patches import Patch
ax.legend(
    handles=[
        Patch(color="tab:blue", label="QRDR mutation"),
        Patch(color="tab:orange", label="Acquired feature"),
    ],
    loc="lower right"
)

fig.text(
    0.5, 0.015,
    "Impurity-based importance is model-dependent and does not establish "
    "causation. This is a full-cohort exploratory analysis, not held-out "
    "feature importance.",
    ha="center", fontsize=8, wrap=True
)

fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.savefig(out / "figure8_rf_feature_importance.png", dpi=300, bbox_inches="tight")
fig.savefig(out / "figure8_rf_feature_importance.pdf", bbox_inches="tight")
top.to_csv(out / "figure8_rf_feature_importance_data.csv", index=False)
plt.close(fig)

print("Figure 8 generated successfully.")
print("Top 10 QRDR importance share:",
      round(top.loc[top["feature_type"] == "QRDR mutation", "importance"].sum(), 4))
print("Files:")
for name in [
    "figure8_rf_feature_importance.png",
    "figure8_rf_feature_importance.pdf",
    "figure8_rf_feature_importance_data.csv",
]:
    print(out / name)
