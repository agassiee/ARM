import pandas as pd
from sklearn.ensemble import RandomForestClassifier

INPUT = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
OUTPUT = "results/models/random_forest_feature_importance.csv"

df = pd.read_csv(INPUT, dtype={"genome_id": str})

metadata = [
    "genome_id", "resistant_phenotype",
    "isolate_group_id", "mlst_scheme",
    "mlst_st", "mlst_status",
    "lineage_group", "grouping_method"
]

X = df.drop(columns=metadata, errors="ignore")
y = df["resistant_phenotype"].map({
    "Susceptible": 0,
    "Resistant": 1
})

model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

model.fit(X, y)

importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance", ascending=False
)

importance.to_csv(OUTPUT, index=False)

print("Total features:", len(importance))

print("\nTOP 20 FEATURES:")
print(importance.head(20).to_string(index=False))

print("\nTOP POINTFINDER FEATURES:")
print(
    importance[
        importance["feature"].str.startswith(
            ("gyrA_p.", "gyrB_p.", "parC_p.", "parE_p.")
        )
    ].head(15).to_string(index=False)
)

print("\nSaved:", OUTPUT)
