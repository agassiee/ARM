import pandas as pd

MUTATIONS = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

def summarize(df, cohort):
    print(f"\n{'='*60}")
    print(cohort)
    print(f"{'='*60}")

    for group_name, g in [
        ("ST131", df[df["lineage"] == "ST_131"]),
        ("Non-ST131", df[df["lineage"] != "ST_131"])
    ]:
        print(f"\n{group_name}")
        print("Total:", len(g))
        print("Resistant:", int((g["outcome"] == 1).sum()))
        print("Susceptible:", int((g["outcome"] == 0).sum()))

        for mutation in MUTATIONS:
            print(
                mutation,
                "overall prevalence:",
                round(g[mutation].mean() * 100, 2),
                "%",
                "| Resistant:",
                round(g.loc[g["outcome"] == 1, mutation].mean() * 100, 2),
                "%",
                "| Susceptible:",
                round(g.loc[g["outcome"] == 0, mutation].mean() * 100, 2),
                "%"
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

summarize(bv, "BV-BRC")
summarize(pataki, "Pataki")
