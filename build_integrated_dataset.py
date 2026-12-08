import pandas as pd
from pathlib import Path

features = Path("results/features")

labels = pd.read_csv(
    features / "provisional_qc_curated_labels.csv",
    dtype={"genome_id": str}
)

acquired = pd.read_csv(
    features / "acquired_gene_presence_matrix.csv",
    dtype={"genome_id": str}
)

mutations = pd.read_csv(
    features / "pointfinder_mutation_presence_matrix.csv",
    dtype={"genome_id": str}
)

for name, df in [
    ("Labels", labels),
    ("Acquired genes", acquired),
    ("PointFinder", mutations)
]:
    if df["genome_id"].duplicated().any():
        raise ValueError(f"Duplicate genome IDs in {name}")

expected = set(labels["genome_id"])

for name, df in [
    ("Acquired genes", acquired),
    ("PointFinder", mutations)
]:
    if set(df["genome_id"]) != expected:
        raise ValueError(f"Genome ID mismatch in {name}")

dataset = labels[["genome_id", "resistant_phenotype"]].merge(
    acquired, on="genome_id", validate="one_to_one"
).merge(
    mutations, on="genome_id", validate="one_to_one"
)

feature_columns = [
    c for c in dataset.columns
    if c not in ["genome_id", "resistant_phenotype"]
]

if dataset[feature_columns].isna().any().any():
    raise ValueError("Missing feature values detected")

if not dataset[feature_columns].isin([0, 1]).all().all():
    raise ValueError("Non-binary feature values detected")

output = features / "ecoli_ciprofloxacin_integrated_dataset.csv"
dataset.to_csv(output, index=False)

print("Genomes:", len(dataset))
print("Unique IDs:", dataset["genome_id"].nunique())
print("Genomic features:", len(feature_columns))
print("Phenotype distribution:")
print(dataset["resistant_phenotype"].value_counts().to_string())
print("Missing values:", int(dataset.isna().sum().sum()))
print("Saved:", output)
