from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(".")
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

path = (
    "results/reports/evaluation_consolidation/"
    "consolidated_evaluation_metrics.csv"
)

df = pd.read_csv(path)

required = {
    "stage", "dataset", "model", "n_total",
    "f1", "roc_auc", "pr_auc",
    "f1_sd", "roc_auc_sd", "pr_auc_sd"
}
assert required.issubset(df.columns), "Missing required columns"

# Main analysis: original 596-feature representation.
primary = df[df["dataset"] == "Primary_596"].copy()

# The internal holdout majority baseline is stored separately
# under dataset="Baseline" in the consolidated source.
holdout_baseline = df[
    (df["stage"] == "Internal_Holdout") &
    (df["dataset"] == "Baseline") &
    (df["model"] == "Majority_Baseline")
].copy()

expected = {
    ("Development_5Fold_CV", "Logistic_Regression"),
    ("Development_5Fold_CV", "Random_Forest"),
    ("Development_5Fold_CV", "Majority_Baseline"),
    ("Internal_Holdout", "Logistic_Regression"),
    ("Internal_Holdout", "Random_Forest"),
    ("External_Pataki", "Logistic_Regression"),
    ("External_Pataki", "Random_Forest"),
}

actual = set(zip(primary["stage"], primary["model"]))
assert actual == expected, "Unexpected primary evaluation records"
assert len(holdout_baseline) == 1, "Holdout baseline missing or duplicated"

metrics = [
    ("f1", "f1_sd", "F1-score"),
    ("roc_auc", "roc_auc_sd", "ROC-AUC"),
    ("pr_auc", "pr_auc_sd", "PR-AUC")
]

stages = [
    ("Development_5Fold_CV", "Development CV"),
    ("Internal_Holdout", "Internal holdout"),
    ("External_Pataki", "Pataki external")
]

models = [
    ("Logistic_Regression", "Logistic Regression"),
    ("Random_Forest", "Random Forest"),
    ("Majority_Baseline", "Majority baseline")
]

colors = {
    "Logistic_Regression": "#3977A8",
    "Random_Forest": "#B65353",
    "Majority_Baseline": "#858585"
}

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

x = np.arange(len(stages))
width = 0.23

for ax, (metric, sd_col, title) in zip(axes, metrics):
    for i, (model, label) in enumerate(models):
        values = []
        errors = []

        for stage, _ in stages:
            source = (
                holdout_baseline
                if stage == "Internal_Holdout"
                and model == "Majority_Baseline"
                else primary
            )

            row = source[
                (source["stage"] == stage) &
                (source["model"] == model)
            ]

            if row.empty:
                values.append(np.nan)
                errors.append(0)
            else:
                values.append(float(row.iloc[0][metric]))
                sd = row.iloc[0][sd_col]
                errors.append(
                    0 if pd.isna(sd) else float(sd)
                )

        positions = x + (i - 1) * width

        ax.bar(
            positions,
            values,
            width,
            yerr=errors,
            capsize=3,
            label=label,
            color=colors[model],
            edgecolor="black",
            linewidth=0.4
        )

    ax.set_title(title, fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [label for _, label in stages],
        rotation=15,
        ha="right"
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

axes[0].legend(
    loc="lower left",
    fontsize=8,
    frameon=False
)

fig.suptitle(
    "Model performance across validation stages",
    fontsize=16,
    y=0.98
)

fig.text(
    0.5, 0.015,
    "Development: mean ± SD across five grouped folds. "
    "Internal holdout and Pataki: single evaluations. "
    "Pataki phenotype labels use a provisional MIC breakpoint policy.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 0.92])

png = OUT / "figure4_model_performance.png"
pdf = OUT / "figure4_model_performance.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

print("[SAVED]", png)
print("[SAVED]", pdf)

print("\nValues used:")
print(
    primary[[
        "stage", "model", "n_total",
        "f1", "f1_sd", "roc_auc", "roc_auc_sd",
        "pr_auc", "pr_auc_sd"
    ]].to_string(index=False)
)

print("\nFigure 4 generation completed.")
