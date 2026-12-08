import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

PRED = "results/models/pataki_external_final_development_models/pataki_external_predictions_provisional.csv"
MLST = "data/pataki/mlst/mlst_results.csv"

pred = pd.read_csv(PRED)
mlst = pd.read_csv(MLST)

df = pred.merge(
    mlst[["assembly_accession", "ST"]],
    on="assembly_accession",
    how="left",
    validate="one_to_one"
)

df["lineage_group"] = "Non-ST131"
df.loc[df["ST"].astype(str) == "131", "lineage_group"] = "ST131"

models = {
    "Random Forest": "Random_Forest_prediction",
    "Logistic Regression": "Logistic_Regression_prediction"
}

rows = []

for group_name, group in df.groupby("lineage_group"):
    print(f"\n{'='*65}")
    print(group_name, "| Isolates:", len(group))
    print("Phenotype counts:")
    print(group["y_true"].value_counts().to_dict())

    for model_name, prediction_col in models.items():
        y_true = group["y_true"].astype(int)
        y_pred = group[prediction_col].astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        result = {
            "lineage_group": group_name,
            "model": model_name,
            "n": len(group),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        }

        rows.append(result)

        print(f"\n{model_name}")
        for key, value in result.items():
            if key not in ["lineage_group", "model"]:
                print(
                    f"{key}: {value:.4f}"
                    if isinstance(value, float)
                    else f"{key}: {value}"
                )

out = pd.DataFrame(rows)

path = "results/models/pataki_external_final_development_models/external_lineage_performance.csv"
out.to_csv(path, index=False)

print("\nSaved:", path)
