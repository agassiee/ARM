import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE = Path("results")
FEATURES = BASE / "features"
VALIDATION = BASE / "validation"

PRIMARY_FILE = FEATURES / "ecoli_ciprofloxacin_ml_ready_provisional.csv"
SENSITIVITY_FILE = FEATURES / "ecoli_ciprofloxacin_deduplicated_sensitivity.csv"
ASSIGNMENT_FILE = VALIDATION / "final_validation_assignment_stratified_groupkfold_seed42.csv"

OUTPUT = BASE / "models" / "corrected_development_cv"

if OUTPUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing directory: {OUTPUT}"
    )

OUTPUT.mkdir(parents=True)

# --------------------------------------------------
# LOAD VALIDATION ASSIGNMENT
# --------------------------------------------------

assignment = pd.read_csv(
    ASSIGNMENT_FILE,
    dtype={"genome_id": str}
)

assert assignment["genome_id"].is_unique
assert len(assignment) == 7902

dev_assignment = assignment[
    assignment["partition"] == "development"
].copy()

holdout_assignment = assignment[
    assignment["partition"] == "holdout"
].copy()

assert len(dev_assignment) == 6522
assert len(holdout_assignment) == 1380
assert set(dev_assignment["fold"]) == {1, 2, 3, 4, 5}
assert set(holdout_assignment["fold"]) == {0}

# --------------------------------------------------
# SOURCE-BASED FEATURE DEFINITIONS
# --------------------------------------------------

source_files = {
    "CARD": FEATURES / "card_gene_presence_matrix.csv",
    "ResFinder": FEATURES / "resfinder_gene_presence_matrix.csv",
    "PointFinder": FEATURES / "pointfinder_mutation_presence_matrix.csv"
}

source_features = {}

for source, path in source_files.items():
    header = pd.read_csv(path, nrows=0)
    source_features[source] = (
        set(header.columns) - {"genome_id"}
    )

all_features = set.union(*source_features.values())

assert len(all_features) == 596

# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

models = {
    "Majority_Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic_Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random_Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    )
}

# --------------------------------------------------
# METRIC FUNCTION
# --------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

# --------------------------------------------------
# LOAD AND VALIDATE FEATURE REPRESENTATIONS
# --------------------------------------------------

datasets = {
    "Primary_596": PRIMARY_FILE,
    "Sensitivity_404": SENSITIVITY_FILE
}

all_fold_results = []
all_oof_results = []

for dataset_name, path in datasets.items():

    print(f"\n{'=' * 60}")
    print("DATASET:", dataset_name)
    print("=" * 60)

    df = pd.read_csv(path, dtype={"genome_id": str})

    assert df["genome_id"].is_unique
    assert set(df["genome_id"]) == set(assignment["genome_id"])

    # Features are selected exclusively from source matrices.
    expected_features = (
        all_features if dataset_name == "Primary_596"
        else set(df.columns) & all_features
    )

    expected_count = 596 if dataset_name == "Primary_596" else 404

    assert len(expected_features) == expected_count

    # Join saved assignment without changing the feature values.
    df = df.merge(
        assignment[
            ["genome_id", "partition", "fold"]
        ],
        on="genome_id",
        how="inner",
        validate="one_to_one"
    )

    df = df[df["partition"] == "development"].copy()

    assert len(df) == 6522

    y = df["resistant_phenotype"].map({
        "Susceptible": 0,
        "Resistant": 1
    })

    assert y.notna().all()

    X = df[sorted(expected_features)].copy()

    assert X.shape == (6522, expected_count)
    assert not X.isna().any().any()
    assert set(np.unique(X.to_numpy())).issubset({0, 1})

    # --------------------------------------------------
    # FOLD-BASED TRAINING
    # --------------------------------------------------

    for model_name, model_template in models.items():

        print(f"\nTraining: {model_name}")

        oof_predictions = np.full(len(df), -1, dtype=int)
        oof_probabilities = np.full(len(df), np.nan, dtype=float)

        for fold in range(1, 6):

            train_mask = df["fold"].to_numpy() != fold
            test_mask = df["fold"].to_numpy() == fold

            X_train = X.iloc[np.where(train_mask)[0]]
            X_test = X.iloc[np.where(test_mask)[0]]

            y_train = y.iloc[np.where(train_mask)[0]]
            y_test = y.iloc[np.where(test_mask)[0]]

            model = clone(model_template)
            model.fit(X_train, y_train)

            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            oof_predictions[test_mask] = predictions
            oof_probabilities[test_mask] = probabilities

            fold_metrics = calculate_metrics(
                y_test,
                predictions,
                probabilities
            )

            all_fold_results.append({
                "dataset": dataset_name,
                "model": model_name,
                "fold": fold,
                "genomes": len(y_test),
                "resistant": int(y_test.sum()),
                "susceptible": int((y_test == 0).sum()),
                **fold_metrics
            })

            print(
                f"Fold {fold}: "
                f"Accuracy={fold_metrics['accuracy']:.3f}, "
                f"F1={fold_metrics['f1']:.3f}, "
                f"ROC-AUC={fold_metrics['roc_auc']:.3f}, "
                f"PR-AUC={fold_metrics['pr_auc']:.3f}"
            )

        assert (oof_predictions >= 0).all()
        assert np.isfinite(oof_probabilities).all()

        pooled_metrics = calculate_metrics(
            y,
            oof_predictions,
            oof_probabilities
        )

        for index, row in enumerate(df.itertuples(index=False)):
            all_oof_results.append({
                "dataset": dataset_name,
                "model": model_name,
                "genome_id": row.genome_id,
                "fold": row.fold,
                "y_true": int(y.iloc[index]),
                "prediction": int(oof_predictions[index]),
                "probability_resistant": float(
                    oof_probabilities[index]
                )
            })

        print(
            f"POOLED OOF: "
            f"Accuracy={pooled_metrics['accuracy']:.4f}, "
            f"F1={pooled_metrics['f1']:.4f}, "
            f"ROC-AUC={pooled_metrics['roc_auc']:.4f}, "
            f"PR-AUC={pooled_metrics['pr_auc']:.4f}"
        )

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

fold_df = pd.DataFrame(all_fold_results)
oof_df = pd.DataFrame(all_oof_results)

fold_df.to_csv(
    OUTPUT / "development_cv_fold_metrics.csv",
    index=False
)

oof_df.to_csv(
    OUTPUT / "development_cv_oof_predictions.csv",
    index=False
)

summary = (
    fold_df.groupby(["dataset", "model"])
    [["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    .agg(["mean", "std"])
)

summary.to_csv(
    OUTPUT / "development_cv_summary.csv"
)

print("\n" + "=" * 60)
print("DEVELOPMENT CV SUMMARY")
print("=" * 60)
print(summary.round(4))

print("\nSaved results to:", OUTPUT)
print("Internal holdout was not used.")
print("Pataki external cohort was not used.")
print("All training runs completed.")
