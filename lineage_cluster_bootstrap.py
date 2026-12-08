import pandas as pd
import numpy as np

MUTATIONS = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

N_BOOT = 2000
SEED = 42

def mh_or(tables):
    numerator = 0.0
    denominator = 0.0

    for t in tables:
        a, b = t[0]
        c, d = t[1]
        n = t.sum()

        if n == 0:
            continue

        numerator += (a * d) / n
        denominator += (b * c) / n

    if denominator == 0:
        return np.inf if numerator > 0 else np.nan

    return numerator / denominator


def make_lineage_tables(df, mutation):
    tables = []

    for lineage, g in df.groupby("lineage"):
        if g["outcome"].nunique() != 2:
            continue

        r = g[g["outcome"] == 1][mutation]
        s = g[g["outcome"] == 0][mutation]

        table = np.array([
            [(r == 1).sum(), (r == 0).sum()],
            [(s == 1).sum(), (s == 0).sum()]
        ], dtype=float)

        tables.append((lineage, table))

    return tables


def bootstrap(df, cohort):
    rng = np.random.default_rng(SEED)
    results = []

    for mutation in MUTATIONS:
        lineage_tables = make_lineage_tables(df, mutation)

        if not lineage_tables:
            continue

        names = [x[0] for x in lineage_tables]
        tables = [x[1] for x in lineage_tables]
        n_lineages = len(tables)

        estimates = []

        for _ in range(N_BOOT):
            sampled = rng.integers(0, n_lineages, size=n_lineages)
            selected_tables = [tables[i] for i in sampled]

            estimates.append(mh_or(selected_tables))

        estimates = np.array(estimates)
        finite = estimates[np.isfinite(estimates)]
        infinite_count = np.isinf(estimates).sum()
        undefined_count = np.isnan(estimates).sum()

        if len(finite):
            ci_low, ci_high = np.percentile(finite, [2.5, 97.5])
            median = np.median(finite)
        else:
            ci_low = ci_high = median = np.nan

        results.append({
            "cohort": cohort,
            "mutation": mutation,
            "informative_lineages": n_lineages,
            "bootstrap_iterations": N_BOOT,
            "finite_estimates": len(finite),
            "infinite_estimates": int(infinite_count),
            "undefined_estimates": int(undefined_count),
            "finite_OR_median": median,
            "finite_OR_ci_lower": ci_low,
            "finite_OR_ci_upper": ci_high
        })

        print(f"\n{cohort} - {mutation}")
        print("Informative lineages:", n_lineages)
        print("Finite estimates:", len(finite))
        print("Infinite estimates:", infinite_count)
        print("Undefined estimates:", undefined_count)
        print("Finite-only median OR:", median)
        print("Finite-only 95% interval:", ci_low, ci_high)

    return pd.DataFrame(results)


# BV-BRC
bv = pd.read_csv(
    "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
)
bv = bv[
    bv["resistant_phenotype"].isin(["Resistant", "Susceptible"])
].copy()
bv["outcome"] = (
    bv["resistant_phenotype"] == "Resistant"
).astype(int)
bv["lineage"] = bv["lineage_group"].astype(str)

# Pataki
labels = pd.read_csv("data/pataki/pataki_binary_eligible_labels.csv")
mapping = pd.read_csv("data/pataki/pataki_selected_assemblies.csv")
mlst = pd.read_csv("data/pataki/mlst/mlst_results.csv")
features = pd.read_csv(
    "data/pataki/features/pataki_integrated_features_provisional.csv"
)

pataki = (
    labels.merge(
        mapping[["sample_accession", "assembly_accession"]],
        on="sample_accession",
        validate="one_to_one"
    )
    .merge(
        mlst[["assembly_accession", "ST", "status"]],
        on="assembly_accession",
        validate="one_to_one"
    )
    .merge(
        features,
        on="assembly_accession",
        validate="one_to_one"
    )
)

pataki = pataki[
    (pataki["external_binary_eligible"].astype(str).str.lower() == "true") &
    pataki["phenotype"].isin(["Resistant", "Susceptible"]) &
    (pataki["status"] == "SUCCESS")
].copy()

pataki["outcome"] = (
    pataki["phenotype"] == "Resistant"
).astype(int)
pataki["lineage"] = pataki["ST"].astype(str)

all_results = pd.concat([
    bootstrap(bv, "BV-BRC"),
    bootstrap(pataki, "Pataki")
], ignore_index=True)

out = "results/features/lineage_cluster_bootstrap_summary.csv"
all_results.to_csv(out, index=False)

print("\nSaved:", out)
print("\nFinal summary:")
print(all_results.to_string(index=False))
