import pandas as pd
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)

BASE = Path(".")

bv = pd.read_csv(
    BASE / "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv",
    dtype={"genome_id": str}
)

labels = pd.read_csv(
    BASE / "data/pataki/pataki_phenotype_audit.csv",
    dtype=str
)

assemblies = pd.read_csv(
    BASE / "data/pataki/pataki_selected_assemblies.csv",
    dtype=str
)

features_df = pd.read_csv(
    BASE / "data/pataki/features/pataki_integrated_features_provisional.csv",
    dtype={"assembly_accession": str}
)

metadata = [
    "genome_id", "resistant_phenotype", "isolate_group_id",
    "mlst_scheme", "mlst_st", "mlst_status",
    "lineage_group", "grouping_method"
]
features = [c for c in bv.columns if c not in metadata]

labels["sample_accession"] = labels["sample_accession"].str.strip()
assemblies["sample_accession"] = assemblies["sample_accession"].str.strip()

merged = labels.merge(
    assemblies, on="sample_accession",
    how="inner", validate="one_to_one"
)

eligible = merged[
    merged["external_binary_eligible"].str.lower().eq("true")
].copy()

eligible["y_true"] = eligible["phenotype"].map({
    "Susceptible": 0,
    "Resistant": 1
})

data = eligible.merge(
    features_df,
    on="assembly_accession",
    how="inner",
    validate="one_to_one"
)

assert len(data) == 559, f"Expected 559 samples, found {len(data)}"
assert data["y_true"].notna().all()
assert data[features].notna().all().all()
assert set(data[features].stack().unique()).issubset({0, 1})

X = data[features]
y = data["y_true"].astype(int)

models = {
    "Random_Forest": BASE / "results/models/final_development_models/Primary_596_Random_Forest.joblib",
    "Logistic_Regression": BASE / "results/models/final_development_models/Primary_596_Logistic_Regression.joblib"
}

results = []
predictions = data[[
    "sample_accession", "assembly_accession",
    "MIC_mg_L", "phenotype", "y_true"
]].copy()

for name, path in models.items():
    model = joblib.load(path)
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    results.append({
        "model": name,
        "n": len(y),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp
    })

    predictions[f"{name}_prediction"] = pred
    predictions[f"{name}_probability"] = prob

out = BASE / "results/models/pataki_external_final_development_models"
out.mkdir(parents=True, exist_ok=False)
pd.DataFrame(results).to_csv(
    out / "pataki_external_metrics_provisional.csv", index=False
)
predictions.to_csv(
    out / "pataki_external_predictions_provisional.csv", index=False
)

print(pd.DataFrame(results).to_string(index=False))
print("\nSaved external metrics and predictions.")
print("NOTE: phenotype breakpoint policy remains provisional.")
