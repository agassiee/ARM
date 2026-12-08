import pandas as pd
import numpy as np
from statsmodels.stats.contingency_tables import StratifiedTable

MUTATIONS = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

def analyze(df, cohort):
    print(f"\n===== {cohort}: excluding ST131 =====")

    df = df[df["lineage"] != "ST_131"].copy()

    for mutation in MUTATIONS:
        tables = []

        for lineage, g in df.groupby("lineage"):
            if g["outcome"].nunique() != 2:
                continue

            r = g[g["outcome"] == 1][mutation]
            s = g[g["outcome"] == 0][mutation]

            tables.append(np.array([
                [(r == 1).sum(), (r == 0).sum()],
                [(s == 1).sum(), (s == 0).sum()]
            ], dtype=float))

        if not tables:
            print(mutation, "No informative lineages")
            continue

        st = StratifiedTable(tables)
        ci = st.oddsratio_pooled_confint()

        print(
            mutation,
            "lineages =", len(tables),
            "isolates =", int(sum(t.sum() for t in tables)),
            "MH OR =", round(float(st.oddsratio_pooled), 4),
            "95% CI =", tuple(round(float(x), 4) for x in ci)
        )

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
pataki["lineage"] = "ST_" + pataki["ST"].astype(str)

analyze(bv, "BV-BRC")
analyze(pataki, "Pataki")
