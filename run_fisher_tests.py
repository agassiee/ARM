import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

INPUT = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
OUTPUT = "results/features/fisher_exact_results.csv"

df = pd.read_csv(INPUT, dtype={"genome_id": str})

target = "resistant_phenotype"

metadata = {
    "genome_id", "resistant_phenotype",
    "isolate_group_id", "mlst_scheme", "mlst_st",
    "mlst_status", "lineage_group", "grouping_method"
}

features = [c for c in df.columns if c not in metadata]

results = []

for feature in features:
    resistant = df[df[target] == "Resistant"][feature]
    susceptible = df[df[target] == "Susceptible"][feature]

    a = int(resistant.sum())
    b = len(resistant) - a
    c = int(susceptible.sum())
    d = len(susceptible) - c

    odds_ratio, p_value = fisher_exact(
        [[a, b], [c, d]],
        alternative="two-sided"
    )

    results.append({
        "feature": feature,
        "resistant_positive": a,
        "resistant_negative": b,
        "susceptible_positive": c,
        "susceptible_negative": d,
        "odds_ratio": odds_ratio,
        "p_value": p_value
    })

result = pd.DataFrame(results)

result["fdr_adjusted_p"] = multipletests(
    result["p_value"],
    method="fdr_bh"
)[1]

result.to_csv(OUTPUT, index=False)

print("Features tested:", len(result))
print("FDR significant (q < 0.05):",
      (result["fdr_adjusted_p"] < 0.05).sum())

print("\nTOP 20 FEATURES BY P-VALUE:")
print(
    result.sort_values("p_value")
    .head(20).to_string(index=False)
)

print("\nSaved:", OUTPUT)
