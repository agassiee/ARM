import pandas as pd
import re
from pathlib import Path

BASE = Path("data/pataki/features")

train = pd.read_csv(
    "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv",
    nrows=1
)

pataki = pd.read_csv(
    BASE / "pataki_pointfinder_mutation_presence.csv"
)

audit = pd.read_csv(
    BASE / "pointfinder_feature_mapping_audit.csv"
)

def mutation_key(name):
    m = re.search(
        r"(gyrA|gyrB|parC|parE)_?p\.([A-Z])(\d+)([A-Z])",
        name
    )
    return "".join(m.groups()) if m else None

training_features = [
    c for c in train.columns
    if re.match(r"(gyrA|gyrB|parC|parE)_p\.", c)
]

aligned = pd.DataFrame({
    "assembly_accession": pataki["assembly_accession"]
})

for feature in training_features:
    row = audit.loc[audit["training_feature"] == feature]

    if row.empty:
        aligned[feature] = pd.NA
        continue

    matches = str(row.iloc[0]["matching_pataki_features"]).split(";")
    matches = [x for x in matches if x in pataki.columns]

    if matches:
        aligned[feature] = pataki[matches].max(axis=1).astype(int)
    else:
        # Unmatched features remain missing pending coverage review.
        aligned[feature] = pd.NA

aligned.to_csv(
    BASE / "pataki_pointfinder_aligned_provisional.csv",
    index=False
)

print("Aligned shape:", aligned.shape)
print("Matched features:",
      aligned.iloc[:, 1:].notna().all(axis=0).sum())
print("Unmatched features:",
      aligned.iloc[:, 1:].isna().all(axis=0).sum())
print("Missing feature cells:", aligned.iloc[:, 1:].isna().sum().sum())
print("Output: pataki_pointfinder_aligned_provisional.csv")
