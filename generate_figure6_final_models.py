from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

internal_path = Path(
    "results/models/internal_holdout_evaluation/"
    "internal_holdout_confusion_matrices.csv"
)
external_path = Path(
    "results/models/pataki_external_final_development_models/"
    "pataki_external_metrics_provisional.csv"
)

internal = pd.read_csv(internal_path)
external = pd.read_csv(external_path)

# Select only the primary 596-feature internal models.
internal = internal[
    internal["dataset"] == "Primary_596"
].copy()

assert len(internal) == 2
assert set(internal["model"]) == {
    "Logistic_Regression", "Random_Forest"
}
assert len(external) == 2

def get_counts(df, model, columns):
    row = df[df["model"] == model]
    assert len(row) == 1
    values = row.iloc[0][columns].astype(int).tolist()
    return values

models = [
    ("Logistic_Regression", "Logistic Regression"),
    ("Random_Forest", "Random Forest")
]

cohorts = [
    ("Internal holdout", internal, ["tn", "fp", "fn", "tp"], 1380),
    ("Pataki external", external, ["TN", "FP", "FN", "TP"], 559)
]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for row_index, (cohort_name, data, cols, expected_n) in enumerate(cohorts):
    for col_index, (model_key, model_label) in enumerate(models):

        tn, fp, fn, tp = get_counts(data, model_key, cols)

        assert tn + fp + fn + tp == expected_n

        matrix = np.array([
            [tn, fp],
            [fn, tp]
        ])

        ax = axes[row_index, col_index]

        image = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=int(matrix.max())
        )

        for i in range(2):
            for j in range(2):
                value = matrix[i, j]
                text_color = (
                    "white" if value > matrix.max() * 0.55
                    else "black"
                )
                ax.text(
                    j, i, f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color=text_color
                )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Susceptible", "Resistant"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Susceptible", "Resistant"])

        ax.set_xlabel("Predicted phenotype")
        ax.set_ylabel("Actual phenotype")

        ax.set_title(
            f"{cohort_name}\n{model_label} (n={expected_n})",
            fontsize=12
        )

        ax.text(
            0.5, -0.19,
            f"TN={tn}  FP={fp}  FN={fn}  TP={tp}",
            transform=ax.transAxes,
            ha="center",
            fontsize=9
        )

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

fig.suptitle(
    "Confusion matrices: internal and external evaluation",
    fontsize=16,
    y=0.98
)

fig.text(
    0.5, 0.015,
    "Rows = actual phenotype; columns = predicted phenotype. "
    "Positive class = Resistant. Counts are raw isolate counts; "
    "color scales are independently normalized within each panel.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.055, 1, 0.93])

png = OUT / "figure6_confusion_matrices_final_models.png"
pdf = OUT / "figure6_confusion_matrices_final_models.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

print("[SAVED]", png)
print("[SAVED]", pdf)

print("\nVerified confusion matrices:")
for cohort_name, data, cols, expected_n in cohorts:
    for model_key, model_label in models:
        tn, fp, fn, tp = get_counts(data, model_key, cols)
        print(
            f"{cohort_name} | {model_label} | "
            f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
        )

print("\nFigure 6 generation completed.")
