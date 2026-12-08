import pandas as pd

# BV-BRC
bv = pd.read_csv(
    "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
)

bv_counts = (
    bv.groupby(["lineage_group", "resistant_phenotype"])
       .size()
       .unstack(fill_value=0)
)

bv_both = (
    (bv_counts.get("Resistant", 0) > 0) &
    (bv_counts.get("Susceptible", 0) > 0)
)

print("BV-BRC")
print("Total isolates:", len(bv))
print("Unique lineages:", bv["lineage_group"].nunique())
print("Lineages with both phenotypes:", int(bv_both.sum()))

# Pataki
labels = pd.read_csv("data/pataki/pataki_binary_eligible_labels.csv")
mapping = pd.read_csv("data/pataki/pataki_selected_assemblies.csv")
mlst = pd.read_csv("data/pataki/mlst/mlst_results.csv")

pataki = (
    labels[labels["external_binary_eligible"].astype(str).str.lower() == "true"]
    .merge(
        mapping[["sample_accession", "assembly_accession"]],
        on="sample_accession",
        how="inner",
        validate="one_to_one"
    )
    .merge(
        mlst[["assembly_accession", "ST", "status"]],
        on="assembly_accession",
        how="inner",
        validate="one_to_one"
    )
)

print("\nPATAKI")
print("Matched eligible isolates:", len(pataki))
print("Unique STs:", pataki["ST"].nunique())

pataki_counts = (
    pataki.groupby(["ST", "phenotype"])
           .size()
           .unstack(fill_value=0)
)

pataki_both = (
    (pataki_counts.get("Resistant", 0) > 0) &
    (pataki_counts.get("Susceptible", 0) > 0)
)

print("STs with both phenotypes:", int(pataki_both.sum()))

print("\nLargest Pataki STs:")
print(pataki_counts.sum(axis=1).sort_values(ascending=False).head(15))

# Save audit tables
bv_counts.to_csv("results/features/bvbrc_lineage_phenotype_counts.csv")
pataki_counts.to_csv("results/features/pataki_lineage_phenotype_counts.csv")

print("\nSaved both lineage distribution tables.")
