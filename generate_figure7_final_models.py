from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

internal_path = (
    "results/models/internal_holdout_evaluation/"
    "internal_holdout_predictions.csv"
)
pataki_path = (
    "results/models/pataki_external_final_development_models/pataki_external_predictions_provisional.csv"
)
metrics_path = (
    "results/reports/evaluation_consolidation/"
    "consolidated_evaluation_metrics.csv"
)

internal = pd.read_csv(
    internal_path, dtype={"genome_id": str}
)
pataki = pd.read_csv(
    pataki_path, dtype={"sample_accession": str}
)
reference = pd.read_csv(metrics_path)
reference = reference[reference["stage"] != "External_Pataki"].copy()

external_reference = pd.read_csv(
    "results/models/pataki_external_final_development_models/"
    "pataki_external_metrics_provisional.csv"
)

external_reference["stage"] = "External_Pataki"
external_reference["dataset"] = "Primary_596"

reference = pd.concat(
    [reference, external_reference],
    ignore_index=True,
    sort=False
)

internal = internal[
    (internal["dataset"] == "Primary_596") &
    (internal["model"].isin([
        "Logistic_Regression", "Random_Forest"
    ]))
].copy()

models = [
    ("Logistic_Regression", "Logistic Regression", "#3977A8"),
    ("Random_Forest", "Random Forest", "#B65353")
]

cohorts = [
    {
        "name": "Internal holdout",
        "data": internal,
        "truth": "y_true",
        "probability": "probability_resistant",
        "model_column": "model",
        "n_expected": 1380,
        "stage": "Internal_Holdout"
    },
    {
        "name": "Pataki external",
        "data": pataki,
        "truth": "y_true",
        "probability": None,
        "model_column": None,
        "n_expected": 559,
        "stage": "External_Pataki"
    }
]

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
audit_rows = []

for ax, cohort in zip(axes, cohorts):
    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="grey",
        label="Random classifier (AUC = 0.50)"
    )

    for model_key, model_label, color in models:

        if cohort["name"] == "Internal holdout":
            data = cohort["data"][
                cohort["data"]["model"] == model_key
            ].copy()
            probability_col = cohort["probability"]
        else:
            data = cohort["data"].copy()
            probability_col = (
                "Random_Forest_probability"
                if model_key == "Random_Forest"
                else "Logistic_Regression_probability"
            )

        assert len(data) == cohort["n_expected"]
        assert data[cohort["truth"]].notna().all()
        assert data[probability_col].notna().all()
        assert data[probability_col].between(0, 1).all()

        y_true = data[cohort["truth"]].astype(int)
        y_score = data[probability_col].astype(float)

        assert set(y_true.unique()) == {0, 1}

        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        auc_value = roc_auc_score(y_true, y_score)

        expected_row = reference[
            (reference["stage"] == cohort["stage"]) &
            (reference["dataset"] == "Primary_596") &
            (reference["model"] == model_key)
        ]
        assert len(expected_row) == 1

        expected_auc = float(expected_row.iloc[0]["roc_auc"])
        assert abs(auc_value - expected_auc) < 1e-6, (
            f"AUC mismatch for {cohort['name']} {model_label}: "
            f"{auc_value} vs {expected_auc}"
        )

        ax.plot(
            fpr, tpr,
            linewidth=2.2,
            color=color,
            label=f"{model_label} (AUC = {auc_value:.3f})"
        )

        audit_rows.append({
            "cohort": cohort["name"],
            "model": model_label,
            "n": len(data),
            "susceptible": int((y_true == 0).sum()),
            "resistant": int((y_true == 1).sum()),
            "roc_auc_calculated": auc_value,
            "roc_auc_reference": expected_auc,
            "auc_verified": True
        })

    ax.set_title(
        f"{cohort['name']} (n={cohort['n_expected']})",
        fontsize=13
    )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

fig.suptitle(
    "ROC curves: internal and external evaluation",
    fontsize=16,
    y=0.98
)

fig.text(
    0.5, 0.015,
    "Positive class = Resistant. Curves calculated from saved "
    "predicted probabilities. Pataki labels use a provisional "
    "MIC breakpoint policy.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.06, 1, 0.92])

png = OUT / "figure7_roc_curves_final_models.png"
pdf = OUT / "figure7_roc_curves_final_models.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

audit = pd.DataFrame(audit_rows)
audit.to_csv(OUT / "figure7_roc_auc_audit_final_models.csv", index=False)

print("[SAVED]", png)
print("[SAVED]", pdf)
print("[SAVED]", OUT / "figure7_roc_auc_audit.csv")
print("\nROC verification:")
print(audit.to_string(index=False))

assert audit["auc_verified"].all()
print("\nAll ROC-AUC values match the consolidated evaluation.")
print("Figure 7 generation completed.")
