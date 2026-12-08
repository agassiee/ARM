import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
from pathlib import Path

base = Path(".")

datasets = {
    "BV-BRC": (
        base / "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv",
        "resistant_phenotype"
    ),
    "Pataki": (
        base / "results/models/pataki_external_predictions_provisional.csv",
        "phenotype"
    )
}

mutations = ["parC_p.S80I", "gyrA_p.D87N", "gyrA_p.S83L"]
rows = []

for cohort, (path, target) in datasets.items():
    df = pd.read_csv(path)

    if cohort == "Pataki":
        features = pd.read_csv(
            base / "data/pataki/features/pataki_integrated_features_provisional.csv"
        )
        df = df.merge(features, on="assembly_accession", validate="one_to_one")

    for feature in mutations:
        r = df[target] == "Resistant"
        s = df[target] == "Susceptible"
        m = df[feature] == 1

        a = int((r & m).sum())
        b = int((r & ~m).sum())
        c = int((s & m).sum())
        d = int((s & ~m).sum())

        odds_ratio, p = fisher_exact([[a, b], [c, d]])

        rows.append({
            "cohort": cohort,
            "feature": feature,
            "odds_ratio": odds_ratio,
            "p_value": p,
            "resistant_present": a,
            "resistant_absent": b,
            "susceptible_present": c,
            "susceptible_absent": d
        })

result = pd.DataFrame(rows)

result["adjusted_p_BH"] = 0.0

for cohort, group in result.groupby("cohort"):
    result.loc[group.index, "adjusted_p_BH"] = multipletests(
        group["p_value"], method="fdr_bh"
    )[1]

out = base / "results/features/mutation_association_cohort_comparison.csv"
result.to_csv(out, index=False)

print(result.to_string(index=False))
print("\nSaved:", out)
