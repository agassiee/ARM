import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)

from pathlib import Path

INPUT = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
OUTPUT = Path("results/models")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, dtype={"genome_id": str})

metadata = [
    "genome_id", "resistant_phenotype", "isolate_group_id",
    "mlst_scheme", "mlst_st", "mlst_status",
    "lineage_group", "grouping_method"
]

X = df.drop(columns=metadata, errors="ignore")
y = df["resistant_phenotype"].map({
    "Susceptible": 0,
    "Resistant": 1
})
groups = df["lineage_group"]

models = {
    "Logistic_Regression": Pipeline([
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
all_predictions = []

for name, model in models.items():
    print(f"\nEvaluating {name}")

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), 1
    ):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        for i, actual, predicted, probability in zip(
            test_idx, y_test, predictions, probabilities
        ):
            all_predictions.append({
                "model": name,
                "fold": fold,
                "genome_id": df.iloc[i]["genome_id"],
                "lineage_group": groups.iloc[i],
                "actual": actual,
                "predicted": predicted,
                "probability_resistant": probability
            })

pred_df = pd.DataFrame(all_predictions)

pred_df.to_csv(
    OUTPUT / "out_of_fold_predictions.csv",
    index=False
)

print("\nPOOLED OUT-OF-FOLD METRICS")

summary = []

for name, group in pred_df.groupby("model"):
    actual = group["actual"]
    predicted = group["predicted"]
    probabilities = group["probability_resistant"]

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    row = {
        "model": name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted),
        "recall": recall_score(actual, predicted),
        "f1": f1_score(actual, predicted),
        "roc_auc": roc_auc_score(actual, probabilities),
        "pr_auc": average_precision_score(actual, probabilities),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    summary.append(row)

    print(f"\n{name}")
    for key, value in row.items():
        if key != "model":
            print(f"{key}: {value:.4f}" if isinstance(value, float)
                  else f"{key}: {value}")

pd.DataFrame(summary).to_csv(
    OUTPUT / "pooled_oof_metrics.csv",
    index=False
)

print("\nSaved out-of-fold predictions and pooled metrics.")
