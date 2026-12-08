from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from sklearn.dummy import DummyClassifier


ROOT = Path.cwd()

PRIMARY_PATH = ROOT / "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
SENSITIVITY_PATH = ROOT / "results/features/ecoli_ciprofloxacin_deduplicated_sensitivity.csv"
ASSIGNMENT_PATH = ROOT / "results/validation/final_validation_assignment_stratified_groupkfold_seed42.csv"

MODEL_DIR = ROOT / "results/models/final_development_models"
OUTPUT_DIR = ROOT / "results/models/internal_holdout_evaluation"

RANDOM_STATE = 42


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype={"genome_id": str})


def calculate_metrics(y_true, y_pred, probabilities):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "n_samples": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def main():
    print("[1/6] Loading inputs...")

    primary = load_csv(PRIMARY_PATH)
    sensitivity = load_csv(SENSITIVITY_PATH)
    assignment = load_csv(ASSIGNMENT_PATH)

    with open(MODEL_DIR / "model_metadata.json") as f:
        metadata = json.load(f)

    if metadata["holdout_used_for_training"]:
        raise RuntimeError("Metadata indicates holdout was used for training")

    holdout_ids = set(
        assignment.loc[
            assignment["partition"] == "holdout", "genome_id"
        ]
    )

    development_ids = set(
        assignment.loc[
            assignment["partition"] == "development", "genome_id"
        ]
    )

    if len(holdout_ids) != 1380 or len(development_ids) != 6522:
        raise ValueError("Unexpected partition sizes")

    if holdout_ids & development_ids:
        raise ValueError("Development/holdout overlap detected")

    print("[2/6] Building feature sets...")

    card = pd.read_csv(
        ROOT / "results/features/card_gene_presence_matrix.csv",
        dtype={"genome_id": str}
    )
    resfinder = pd.read_csv(
        ROOT / "results/features/resfinder_gene_presence_matrix.csv",
        dtype={"genome_id": str}
    )
    pointfinder = pd.read_csv(
        ROOT / "results/features/pointfinder_mutation_presence_matrix.csv",
        dtype={"genome_id": str}
    )

    primary_features = [
        c for frame in [card, resfinder, pointfinder]
        for c in frame.columns if c != "genome_id"
    ]

    if len(primary_features) != 596:
        raise ValueError("Expected 596 primary features")

    sensitivity_features = [
        c for c in primary_features if c in sensitivity.columns
    ]

    if len(sensitivity_features) != 404:
        raise ValueError("Expected 404 sensitivity features")

    print("[3/6] Preparing holdout data only...")

    holdout_assignment = assignment.loc[
        assignment["partition"] == "holdout",
        ["genome_id"]
    ].copy()

    datasets = {
        "Primary_596": (primary, primary_features),
        "Sensitivity_404": (sensitivity, sensitivity_features)
    }

    prepared = {}

    for name, (source, features) in datasets.items():
        required = ["genome_id", "resistant_phenotype"] + features

        missing_columns = set(required) - set(source.columns)
        if missing_columns:
            raise ValueError(
                f"{name}: missing columns {sorted(missing_columns)[:10]}"
            )

        frame = holdout_assignment.merge(
            source[required],
            on="genome_id",
            how="left",
            validate="one_to_one"
        )

        if len(frame) != 1380:
            raise ValueError(f"{name}: incorrect holdout row count")

        if frame["resistant_phenotype"].isna().any():
            raise ValueError(f"{name}: missing holdout labels")

        if frame[features].isna().any().any():
            raise ValueError(f"{name}: missing feature values")

        if frame["genome_id"].duplicated().any():
            raise ValueError(f"{name}: duplicate holdout IDs")

        y = frame["resistant_phenotype"].map({
            "Susceptible": 0,
            "Resistant": 1
        })

        if y.isna().any() or set(y.unique()) != {0, 1}:
            raise ValueError(f"{name}: invalid holdout labels")

        prepared[name] = (frame, features, y.to_numpy(dtype=int))

    y_primary = prepared["Primary_596"][2]
    y_sensitivity = prepared["Sensitivity_404"][2]

    if not np.array_equal(y_primary, y_sensitivity):
        raise ValueError("Holdout labels differ between representations")

    print("Holdout genomes:", len(y_primary))
    print("Holdout class counts:", {
        "Susceptible": int((y_primary == 0).sum()),
        "Resistant": int((y_primary == 1).sum())
    })

    print("[4/6] Evaluating saved models...")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}. "
            "Do not overwrite a previous evaluation."
        )

    OUTPUT_DIR.mkdir(parents=True)

    all_metrics = []
    all_predictions = []

    for dataset_name, (frame, features, y_true) in prepared.items():
        X = frame[features]

        for model_name in ["Logistic_Regression", "Random_Forest"]:
            filename = f"{dataset_name}_{model_name}.joblib"
            model_path = MODEL_DIR / filename

            if not model_path.exists():
                raise FileNotFoundError(model_path)

            model = joblib.load(model_path)

            if list(model.classes_) != [0, 1]:
                raise ValueError(
                    f"{filename}: unexpected model class ordering"
                )

            y_pred = model.predict(X).astype(int)
            probabilities = model.predict_proba(X)[:, 1]

            metrics = calculate_metrics(
                y_true, y_pred, probabilities
            )

            metrics.update({
                "dataset": dataset_name,
                "model": model_name
            })
            all_metrics.append(metrics)

            for i, genome_id in enumerate(frame["genome_id"]):
                all_predictions.append({
                    "dataset": dataset_name,
                    "model": model_name,
                    "genome_id": genome_id,
                    "y_true": int(y_true[i]),
                    "prediction": int(y_pred[i]),
                    "probability_resistant": float(probabilities[i])
                })

            print(
                dataset_name, model_name,
                "| accuracy:", round(metrics["accuracy"], 4),
                "| F1:", round(metrics["f1"], 4),
                "| ROC-AUC:", round(metrics["roc_auc"], 4)
            )

    print("[5/6] Evaluating majority-class baseline...")

    # Baseline is fitted on development labels only.
    development_labels = (
        primary.loc[
            primary["genome_id"].isin(development_ids),
            "resistant_phenotype"
        ].map({"Susceptible": 0, "Resistant": 1}).to_numpy()
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(
        np.zeros((len(development_labels), 1)),
        development_labels
    )

    baseline_X = np.zeros((len(y_primary), 1))
    baseline_pred = baseline.predict(baseline_X).astype(int)
    baseline_prob = baseline.predict_proba(baseline_X)[:, 1]

    baseline_metrics = calculate_metrics(
        y_primary, baseline_pred, baseline_prob
    )
    baseline_metrics.update({
        "dataset": "Baseline",
        "model": "Majority_Baseline"
    })
    all_metrics.append(baseline_metrics)

    for i, genome_id in enumerate(
        prepared["Primary_596"][0]["genome_id"]
    ):
        all_predictions.append({
            "dataset": "Baseline",
            "model": "Majority_Baseline",
            "genome_id": genome_id,
            "y_true": int(y_primary[i]),
            "prediction": int(baseline_pred[i]),
            "probability_resistant": float(baseline_prob[i])
        })

    print("[6/6] Saving evaluation outputs...")

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.DataFrame(all_predictions)

    metrics_df.to_csv(
        OUTPUT_DIR / "internal_holdout_metrics.csv",
        index=False
    )
    predictions_df.to_csv(
        OUTPUT_DIR / "internal_holdout_predictions.csv",
        index=False
    )

    confusion_rows = []

    for _, row in metrics_df.iterrows():
        confusion_rows.append({
            "dataset": row["dataset"],
            "model": row["model"],
            "tn": row["tn"],
            "fp": row["fp"],
            "fn": row["fn"],
            "tp": row["tp"]
        })

    pd.DataFrame(confusion_rows).to_csv(
        OUTPUT_DIR / "internal_holdout_confusion_matrices.csv",
        index=False
    )

    print("\n===== INTERNAL HOLDOUT RESULTS =====")
    print(metrics_df.to_string(index=False))

    print("\nSaved files:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(" -", path.name)

    print("\nEvaluation complete.")
    print("No model was retrained or tuned.")
    print("No Pataki data was used.")
    print("Holdout results were evaluated once.")


if __name__ == "__main__":
    main()
