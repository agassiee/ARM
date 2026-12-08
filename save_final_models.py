import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

BASE = Path("results")
df = pd.read_csv(
    BASE / "features/ecoli_ciprofloxacin_ml_ready_provisional.csv",
    dtype={"genome_id": str}
)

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

assert not y.isna().any()
assert not X.isna().any().any()
assert set(X.stack().unique()).issubset({0, 1})

models = {
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    ),
    "logistic_regression": Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ])
}

output = BASE / "models"
output.mkdir(exist_ok=True)

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X, y)

    path = output / f"{name}_final.joblib"
    joblib.dump(model, path)
    print(f"Saved: {path}")

print("\nTraining cohort:", len(df))
print("Feature count:", X.shape[1])
print("Phenotype distribution:")
print(y.value_counts().to_string())
print("\nFinal models saved successfully.")
