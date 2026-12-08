from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

source = Path("results/models/pataki_external_final_development_models/external_lineage_performance.csv")
df = pd.read_csv(source)

required = {
    "lineage_group", "model", "n", "accuracy",
    "recall", "f1", "TN", "FP", "FN", "TP"
}
assert required.issubset(df.columns)
assert len(df) == 4
assert not df[list(required)].isna().any().any()

expected = {
    ("ST131", "Random Forest"),
    ("ST131", "Logistic Regression"),
    ("Non-ST131", "Random Forest"),
    ("Non-ST131", "Logistic Regression")
}
assert set(zip(df["lineage_group"], df["model"])) == expected

# Calculate specificity from confusion-matrix counts.
df["specificity"] = df["TN"] / (df["TN"] + df["FP"])

# Verify confusion-matrix totals.
assert (df["TN"] + df["FP"] + df["FN"] + df["TP"] == df["n"]).all()

# Save derived data separately; original source remains unchanged.
derived = OUT / "figure5_lineage_metrics_final_models.csv"
df.to_csv(derived, index=False)

metrics = [
    ("accuracy", "Accuracy"),
    ("recall", "Sensitivity"),
    ("specificity", "Specificity"),
    ("f1", "F1-score")
]

lineages = ["ST131", "Non-ST131"]
models = ["Logistic Regression", "Random Forest"]

colors = {
    "Logistic Regression": "#3977A8",
    "Random Forest": "#B65353"
}

fig, axes = plt.subplots(1, 2, figsize=(14, 7))

for ax, lineage in zip(axes, lineages):
    subset = df[df["lineage_group"] == lineage]
    n = int(subset["n"].iloc[0])

    x = np.arange(len(metrics))
    width = 0.34

    for i, model in enumerate(models):
        row = subset[subset["model"] == model].iloc[0]
        values = [row[key] for key, _ in metrics]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=model,
            color=colors[model],
            edgecolor="black",
            linewidth=0.4
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

    ax.set_title(f"{lineage} (n={n})", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [label for _, label in metrics],
        rotation=15,
        ha="right"
    )
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

axes[0].legend(loc="upper left", frameon=False)

fig.suptitle(
    "External model performance by lineage in the Pataki cohort",
    fontsize=15,
    y=0.98
)

fig.text(
    0.5, 0.015,
    "Specificity = TN/(TN+FP). Sensitivity = TP/(TP+FN). "
    "Subgroup results are descriptive; they do not establish causation.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.06, 1, 0.92])

png = OUT / "figure5_external_lineage_performance_final_models.png"
pdf = OUT / "figure5_external_lineage_performance_final_models.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

print("[SAVED]", png)
print("[SAVED]", pdf)
print("[SAVED]", derived)

print("\nVerified subgroup metrics:")
print(df[[
    "lineage_group", "model", "n",
    "accuracy", "recall", "specificity", "f1"
]].to_string(index=False))

print("\nFigure 5 generation completed.")
