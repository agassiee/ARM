import pandas as pd
import re
from pathlib import Path

train_path = Path(
    "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
)
pataki_path = Path(
    "data/pataki/features/pataki_pointfinder_mutation_presence.csv"
)
output = Path("data/pataki/features/pointfinder_feature_mapping_audit.csv")

train = pd.read_csv(train_path, nrows=1)
pataki = pd.read_csv(pataki_path, nrows=1)

def mutation_key(name):
    match = re.search(
        r"(gyrA|gyrB|parC|parE)_?p\.([A-Z])(\d+)([A-Z])",
        name
    )
    if not match:
        return None
    return "".join(match.groups())

train_features = [
    c for c in train.columns if re.match(r"(gyrA|gyrB|parC|parE)_p\.", c)
]

pataki_features = [
    c for c in pataki.columns if c != "assembly_accession"
]

pataki_by_key = {}
for feature in pataki_features:
    key = mutation_key(feature)
    if key:
        pataki_by_key.setdefault(key, []).append(feature)

rows = []

for feature in train_features:
    key = mutation_key(feature)
    matches = pataki_by_key.get(key, []) if key else []

    rows.append({
        "training_feature": feature,
        "mutation_key": key or "",
        "matching_pataki_features": ";".join(matches),
        "match_count": len(matches),
        "mapping_status": (
            "EXACT_AMINO_ACID_MATCH" if len(matches) == 1
            else "MULTIPLE_PATaki_MATCHES" if len(matches) > 1
            else "NO_MATCH"
        )
    })

audit = pd.DataFrame(rows)
audit.to_csv(output, index=False)

print("Training mutation features:", len(train_features))
print("Pataki mutation features:", len(pataki_features))
print("\nMapping status:")
print(audit["mapping_status"].value_counts().to_string())
print("\nUnmatched training mutations:")
print(audit.loc[
    audit["mapping_status"] == "NO_MATCH",
    "training_feature"
].to_string(index=False))
print("\nPataki features not mapped to training:")
mapped = {
    x
    for value in audit["matching_pataki_features"]
    for x in value.split(";") if x
}
print(sorted(set(pataki_features) - mapped))
print("\nSaved:", output)
