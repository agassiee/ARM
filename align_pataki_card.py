import pandas as pd
from pathlib import Path

base = Path("data/pataki/features")

train = pd.read_csv(
    "results/features/card_gene_presence_matrix.csv",
    dtype={"genome_id": str}
)

test = pd.read_csv(
    base / "pataki_card_gene_presence_matrix.csv",
    dtype={"assembly_accession": str}
)

train_features = [c for c in train.columns if c != "genome_id"]
test_features = [c for c in test.columns if c != "assembly_accession"]

aligned = pd.DataFrame({
    "assembly_accession": test["assembly_accession"]
})

for feature in train_features:
    if feature in test.columns:
        aligned[feature] = test[feature].fillna(0).astype("int8")
    else:
        aligned[feature] = 0

assert aligned.shape == (567, 306)
assert aligned["assembly_accession"].is_unique
assert aligned[train_features].isna().sum().sum() == 0
assert set(aligned[train_features].stack().unique()).issubset({0, 1})

out = base / "pataki_card_aligned_provisional.csv"
aligned.to_csv(out, index=False)

print("Pataki genomes:", len(aligned))
print("Aligned CARD features:", len(train_features))
print("Pataki-only features excluded:", len(set(test_features) - set(train_features)))
print("Missing values:", aligned.isna().sum().sum())
print("Final shape:", aligned.shape)
print("Saved:", out)
