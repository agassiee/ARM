import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

BASE = Path("results")
OUTPUT = BASE / "models"
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "Original_596": BASE / "features/ecoli_ciprofloxacin_ml_ready_provisional.csv",
    "Deduplicated_592": BASE / "features/ecoli_ciprofloxacin_deduplicated_provisional.csv"
}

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

all_predictions = []

for dataset_name, filepath in FILES.items():

    print(f"\nDATASET: {dataset_name}")

    df = pd.read_csv(filepath, dtype={"genome_id": str})

    y = df["resistant_phenotype"].map({
        "Susceptible": 0,
        "Resistant": 1
    })

    groups = df["lineage_group"]
    X = df.drop(columns=metadata, errors="ignore")

    assert not y.isna().any()
    assert not X.isna().any().any()
    assert set(X.stack().unique()).issubset({0, 1})

    models = {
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

    for model_name, model in models.items():

        print(f"Training: {model_name}")

        predictions = np.zeros(len(df))
        probabilities = np.zeros(len(df))

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y, groups), 1
        ):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]

            model.fit(X_train, y_train)

            predictions[test_idx] = model.predict(X_test)
            probabilities[test_idx] = model.predict_proba(X_test)[:, 1]

            print(f"  Fold {fold} complete")

        all_predictions.extend([
            {
                "dataset": dataset_name,
                "model": model_name,
                "genome_id": df.iloc[i]["genome_id"],
                "actual": int(y.iloc[i]),
                "prediction": int(predictions[i]),
                "probability": float(probabilities[i])
            }
            for i in range(len(df))
        ])

pred_df = pd.DataFrame(all_predictions)

pred_df.to_csv(
    OUTPUT / "feature_representation_oof_predictions.csv",
    index=False
)

results = []

for (dataset, model), group in pred_df.groupby(["dataset", "model"]):

    actual = group["actual"]
    predicted = group["prediction"]
    probability = group["probability"]

    results.append({
        "dataset": dataset,
        "model": model,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probability),
        "pr_auc": average_precision_score(actual, probability)
    })

summary = pd.DataFrame(results)

summary.to_csv(
    OUTPUT / "feature_representation_comparison.csv",
    index=False
)

print("\nFEATURE REPRESENTATION COMPARISON")
print(summary.round(4).to_string(index=False))

print("\nSaved:")
print(OUTPUT / "feature_representation_oof_predictions.csv")
print(OUTPUT / "feature_representation_comparison.csv")
