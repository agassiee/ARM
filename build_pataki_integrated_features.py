from pathlib import Path
import pandas as pd

BASE = Path("data/pataki/features")

card = pd.read_csv(BASE / "pataki_card_aligned_provisional.csv",
                   dtype={"assembly_accession": str})
res = pd.read_csv(BASE / "pataki_resfinder_aligned_provisional.csv",
                  dtype={"assembly_accession": str})
point = pd.read_csv(BASE / "pataki_pointfinder_aligned_final_provisional.csv",
                    dtype={"assembly_accession": str})

for name, df in [("CARD", card), ("ResFinder", res), ("PointFinder", point)]:
    if df["assembly_accession"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {name}")

ids = card["assembly_accession"].tolist()

if res["assembly_accession"].tolist() != ids:
    raise ValueError("ResFinder genome order/IDs differ")
if point["assembly_accession"].tolist() != ids:
    raise ValueError("PointFinder genome order/IDs differ")

features = pd.concat(
    [
        card.drop(columns="assembly_accession"),
        res.drop(columns="assembly_accession"),
        point.drop(columns="assembly_accession")
    ],
    axis=1
)

if features.columns.duplicated().any():
    raise ValueError("Duplicate feature names across databases")

integrated = pd.concat(
    [pd.Series(ids, name="assembly_accession"), features],
    axis=1
)

print("Integrated shape:", integrated.shape)
print("Genomes:", len(integrated))
print("Genomic features:", len(features.columns))
print("Missing values:", int(integrated.isna().sum().sum()))
print("Non-binary values:",
      int((~features.isin([0, 1])).sum().sum()))

output = BASE / "pataki_integrated_features_provisional.csv"
integrated.to_csv(output, index=False)
print("Saved:", output)

if len(features.columns) != 596:
    raise ValueError("Expected exactly 596 genomic features")
if integrated.isna().sum().sum() != 0:
    raise ValueError("Missing values found")
if not features.isin([0, 1]).all().all():
    raise ValueError("Non-binary values found")
