import pandas as pd
from pathlib import Path

card_path = Path("results/features/card_gene_presence_matrix.csv")
res_path = Path("results/features/resfinder_gene_presence_matrix.csv")
labels_path = Path("results/features/provisional_qc_curated_labels.csv")
output_path = Path("results/features/acquired_gene_presence_matrix.csv")

card = pd.read_csv(card_path, dtype={"genome_id": str})
res = pd.read_csv(res_path, dtype={"genome_id": str})
labels = pd.read_csv(labels_path, dtype={"genome_id": str})

card = card[card["genome_id"].isin(labels["genome_id"])]

merged = card.merge(
    res,
    on="genome_id",
    how="inner",
    suffixes=("_card", "_resfinder"),
    validate="one_to_one"
)

print("Expected genomes:", len(labels))
print("Merged genomes:", len(merged))
print("Unique IDs:", merged["genome_id"].nunique())
print("Total gene features:", merged.shape[1] - 1)
print("Missing values:", merged.isna().sum().sum())
print("Non-binary values:", (~merged.drop(columns="genome_id").isin([0, 1])).sum().sum())

if len(merged) != len(labels):
    raise ValueError("Genome count mismatch")

if merged["genome_id"].nunique() != len(labels):
    raise ValueError("Duplicate genome IDs")

merged.to_csv(output_path, index=False)
print("Saved:", output_path)
