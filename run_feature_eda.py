import pandas as pd

path = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"

df = pd.read_csv(path, dtype={"genome_id": str})

target = "resistant_phenotype"

metadata = {
    "genome_id", "resistant_phenotype",
    "isolate_group_id", "mlst_scheme", "mlst_st",
    "mlst_status", "lineage_group", "grouping_method"
}

feature_cols = [c for c in df.columns if c not in metadata]

results = []

for feature in feature_cols:
    resistant = df[df[target] == "Resistant"][feature]
    susceptible = df[df[target] == "Susceptible"][feature]

    results.append({
        "feature": feature,
        "resistant_positive": int(resistant.sum()),
        "resistant_total": len(resistant),
        "resistant_percent": round(resistant.mean() * 100, 3),
        "susceptible_positive": int(susceptible.sum()),
        "susceptible_total": len(susceptible),
        "susceptible_percent": round(susceptible.mean() * 100, 3)
    })

eda = pd.DataFrame(results)

eda.to_csv(
    "results/features/feature_frequency_by_phenotype.csv",
    index=False
)

print("Features analyzed:", len(eda))

print("\nTOP 15 FEATURES IN RESISTANT ISOLATES:")
print(
    eda.sort_values("resistant_percent", ascending=False)
       .head(15).to_string(index=False)
)

print("\nTOP 15 POINTFINDER FEATURES:")
print(
    eda[eda["feature"].str.startswith(
        ("gyrA_p.", "gyrB_p.", "parC_p.", "parE_p.")
    )].sort_values("resistant_percent", ascending=False)
     .to_string(index=False)
)

print("\nSaved: results/features/feature_frequency_by_phenotype.csv")
