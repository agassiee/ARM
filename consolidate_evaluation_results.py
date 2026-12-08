from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path.cwd()

CV_DIR = ROOT / "results/models/corrected_development_cv"
HOLDOUT_DIR = ROOT / "results/models/internal_holdout_evaluation"

CV_FILE = CV_DIR / "development_cv_fold_metrics.csv"
HOLDOUT_FILE = HOLDOUT_DIR / "internal_holdout_metrics.csv"
PATAKI_FILE = ROOT / "results/models/pataki_external_metrics_provisional.csv"

OUTPUT_DIR = ROOT / "results/reports/evaluation_consolidation"

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc"
]


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")
    return path


def validate_confusion_counts(df, tn, fp, fn, tp, n):
    total = df[[tn, fp, fn, tp]].sum(axis=1)
    if not (total == df[n]).all():
        raise ValueError("Confusion matrix counts do not sum to sample size")


def main():
    print("[1/6] Loading source evaluation files...")

    cv = pd.read_csv(require_file(CV_FILE))
    holdout = pd.read_csv(require_file(HOLDOUT_FILE))
    pataki = pd.read_csv(require_file(PATAKI_FILE))

    # --------------------------------------------------------
    # Validate development CV
    # --------------------------------------------------------

    print("[2/6] Validating development CV...")

    required_cv = {
        "dataset", "model", "fold", "genomes",
        "resistant", "susceptible", *METRICS,
        "TN", "FP", "FN", "TP"
    }

    if not required_cv.issubset(cv.columns):
        raise ValueError(
            f"CV columns missing: {required_cv - set(cv.columns)}"
        )

    if len(cv) != 30:
        raise ValueError(f"Expected 30 CV rows, got {len(cv)}")

    if cv.duplicated(["dataset", "model", "fold"]).any():
        raise ValueError("Duplicate CV model/fold records")

    if not (cv.groupby(["dataset", "model"]).size() == 5).all():
        raise ValueError("Every CV model must have exactly 5 folds")

    if not (
        cv["genomes"] == cv["TN"] + cv["FP"] + cv["FN"] + cv["TP"]
    ).all():
        raise ValueError("CV confusion counts do not match fold sizes")

    cv_summary = (
        cv.groupby(["dataset", "model"])[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Flatten the multi-level column names.
    cv_summary.columns = [
        "_".join(str(x) for x in col if str(x) != "")
        if isinstance(col, tuple) else col
        for col in cv_summary.columns
    ]

    cv_summary["stage"] = "Development_5Fold_CV"
    cv_summary["cohort"] = "BV-BRC development"
    cv_summary["n_total"] = 6522
    cv_summary["metric_basis"] = "Mean and SD across five folds"

    # --------------------------------------------------------
    # Validate internal holdout
    # --------------------------------------------------------

    print("[3/6] Validating internal holdout...")

    required_holdout = {
        "dataset", "model", "n_samples",
        "accuracy", "precision", "recall",
        "specificity", "f1", "balanced_accuracy",
        "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"
    }

    if not required_holdout.issubset(holdout.columns):
        raise ValueError(
            f"Holdout columns missing: "
            f"{required_holdout - set(holdout.columns)}"
        )

    if len(holdout) != 5:
        raise ValueError("Expected five holdout metric records")

    if holdout.duplicated(["dataset", "model"]).any():
        raise ValueError("Duplicate holdout model records")

    validate_confusion_counts(
        holdout, "tn", "fp", "fn", "tp", "n_samples"
    )

    holdout_summary = holdout.copy()
    holdout_summary = holdout_summary.rename(
        columns={"n_samples": "n_total"}
    )
    holdout_summary["stage"] = "Internal_Holdout"
    holdout_summary["cohort"] = "BV-BRC internal holdout"
    holdout_summary["metric_basis"] = "Single untouched holdout"

    # --------------------------------------------------------
    # Validate Pataki external evaluation
    # --------------------------------------------------------

    print("[4/6] Validating frozen Pataki external results...")

    required_pataki = {
        "model", "n", "accuracy", "precision",
        "recall", "f1", "roc_auc", "pr_auc",
        "TN", "FP", "FN", "TP"
    }

    if not required_pataki.issubset(pataki.columns):
        raise ValueError(
            f"Pataki columns missing: "
            f"{required_pataki - set(pataki.columns)}"
        )

    if len(pataki) != 2:
        raise ValueError("Expected two Pataki model records")

    validate_confusion_counts(
        pataki, "TN", "FP", "FN", "TP", "n"
    )

    pataki_summary = pataki.rename(
        columns={"n": "n_total"}
    ).copy()

    pataki_summary["dataset"] = "Primary_596"
    pataki_summary["stage"] = "External_Pataki"
    pataki_summary["cohort"] = "Pataki 2020"
    pataki_summary["metric_basis"] = (
        "Frozen external evaluation; provisional phenotype policy"
    )

    # --------------------------------------------------------
    # Normalize into a common schema
    # --------------------------------------------------------

    print("[5/6] Building consolidated tables...")

    common_columns = [
        "stage", "cohort", "dataset", "model", "n_total",
        "metric_basis",
        "accuracy", "precision", "recall", "specificity",
        "f1", "balanced_accuracy", "roc_auc", "pr_auc",
        "TN", "FP", "FN", "TP"
    ]

    cv_normalized = cv_summary.copy()

    # CV metrics are represented by mean and standard deviation.
    for metric in METRICS:
        cv_normalized[metric] = cv_normalized[f"{metric}_mean"]
        cv_normalized[f"{metric}_sd"] = cv_normalized[f"{metric}_std"]

    cv_normalized["specificity"] = np.nan
    cv_normalized["balanced_accuracy"] = np.nan

    for col in ["TN", "FP", "FN", "TP"]:
        cv_normalized[col] = np.nan

    for metric in METRICS:
        holdout_summary[f"{metric}_sd"] = np.nan
        pataki_summary[f"{metric}_sd"] = np.nan

    for frame in [holdout_summary, pataki_summary]:
        for col in common_columns:
            if col not in frame.columns:
                frame[col] = np.nan

    for metric in METRICS:
        cv_normalized[metric] = cv_normalized[metric]
        holdout_summary[metric] = holdout_summary[metric]
        pataki_summary[metric] = pataki_summary[metric]

    consolidated = pd.concat(
        [
            cv_normalized[common_columns + [
                f"{m}_sd" for m in METRICS
            ]],
            holdout_summary[common_columns + [
                f"{m}_sd" for m in METRICS
            ]],
            pataki_summary[common_columns + [
                f"{m}_sd" for m in METRICS
            ]]
        ],
        ignore_index=True
    )

    # Keep a clean full-precision CSV.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    consolidated.to_csv(
        OUTPUT_DIR / "consolidated_evaluation_metrics.csv",
        index=False
    )

    cv.to_csv(
        OUTPUT_DIR / "source_development_cv_fold_metrics.csv",
        index=False
    )

    holdout.to_csv(
        OUTPUT_DIR / "source_internal_holdout_metrics.csv",
        index=False
    )

    pataki.to_csv(
        OUTPUT_DIR / "source_pataki_external_metrics.csv",
        index=False
    )

    # --------------------------------------------------------
    # Evaluation cohort and methodology notes
    # --------------------------------------------------------

    notes = {
        "project": "E. coli ciprofloxacin phenotype prediction",
        "purpose": "Research prototype; not a clinical diagnostic",
        "development_cv": {
            "cohort_size": 6522,
            "folds": 5,
            "grouping": (
                "Connected components preserving both lineage and "
                "isolate-group relationships; StratifiedGroupKFold"
            ),
            "summary": "Mean and standard deviation across folds",
            "pooled_oof_metrics": (
                "Not substituted for fold-level mean and SD in this table"
            )
        },
        "internal_holdout": {
            "cohort_size": 1380,
            "susceptible": 968,
            "resistant": 412,
            "evaluation_count": 1,
            "tuning_on_holdout": False
        },
        "external_pataki": {
            "evaluated_samples": 559,
            "source_metrics_file": str(PATAKI_FILE.relative_to(ROOT)),
            "frozen": True,
            "tuning_on_external_cohort": False,
            "phenotype_breakpoint_policy": "Provisional; requires confirmation",
            "assembly_availability_bias": (
                "Assembly availability was phenotype-dependent; "
                "external results apply to the eligible assembled subset"
            )
        },
        "sensitivity_analysis": (
            "404-feature representation is a feature-vector deduplication "
            "sensitivity analysis, not a separate biological feature set"
        ),
        "interpretation": (
            "Internal and external results must be interpreted separately. "
            "No clinical validity is established."
        )
    }

    with open(OUTPUT_DIR / "evaluation_methodology_notes.json", "w") as f:
        json.dump(notes, f, indent=4)

    print("\n[6/6] Consolidation complete.")
    print("Rows:", len(consolidated))
    print("Output directory:", OUTPUT_DIR)
    print("\nConsolidated results:")
    print(
        consolidated[
            [
                "stage", "dataset", "model", "n_total",
                "accuracy", "f1", "roc_auc", "pr_auc"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
