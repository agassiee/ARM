import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold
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
    confusion_matrix
)

from pathlib import Path

BASE = Path("results")
INPUT = BASE / "features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
OUTPUT = BASE / "models"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, dtype={"genome_id": str})

target = df["resistant_phenotype"].map({
    "Susceptible": 0,
    "Resistant": 1
})

metadata = [
    "genome_id",
    "resistant_phenotype",
    "isolate_group_id",
    "mlst_scheme",
    "mlst_st",
    "mlst_status",
    "lineage_group",
    "grouping_method"
]

X = df.drop(columns=metadata, errors="ignore")
y = target
groups = df["lineage_group"]

assert not y.isna().any()
assert not X.isna().any().any()
assert set(X.stack().unique()).issubset({0, 1})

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

cv = GroupKFold(n_splits=5)

results = []

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), 1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]
        else:
            probabilities = predictions

        auc = roc_auc_score(y_test, probabilities)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        row = {
            "model": model_name,
            "fold": fold,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        }

        results.append(row)

        print(
            f"Fold {fold}: "
            f"Accuracy={row['accuracy']:.3f}, "
            f"Precision={row['precision']:.3f}, "
            f"Recall={row['recall']:.3f}, "
            f"F1={row['f1']:.3f}, "
            f"AUC={row['roc_auc']:.3f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "grouped_cv_fold_results.csv",
    index=False
)

summary = (
    results_df.groupby("model")
    [["accuracy", "precision", "recall", "f1", "roc_auc"]]
    .agg(["mean", "std"])
)

summary.to_csv(
    OUTPUT / "grouped_cv_summary.csv"
)

print("\nFINAL MODEL SUMMARY")
print(summary.round(4))

print("\nSaved results in:", OUTPUT)
