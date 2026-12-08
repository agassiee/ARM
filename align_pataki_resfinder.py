from pathlib import Path
import pandas as pd

PROJECT = Path.home() / "amr_project"

TRAIN_FILE = PROJECT / "results/features/resfinder_gene_presence_matrix.csv"
PATAKI_FILE = PROJECT / "data/pataki/features/pataki_resfinder_gene_presence_matrix.csv"

OUT_DIR = PROJECT / "data/pataki/features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT_DIR / "pataki_resfinder_aligned_provisional.csv"
EXTRA_OUTPUT = OUT_DIR / "pataki_resfinder_only_features.csv"
AUDIT_OUTPUT = OUT_DIR / "resfinder_alignment_audit.csv"

train = pd.read_csv(TRAIN_FILE, dtype={"genome_id": str})
pataki = pd.read_csv(PATAKI_FILE, dtype={"assembly_accession": str})

if train["genome_id"].duplicated().any():
    raise ValueError("Duplicate training genome IDs found")

if pataki["assembly_accession"].duplicated().any():
    raise ValueError("Duplicate Pataki assembly IDs found")

train_features = [
    col for col in train.columns if col != "genome_id"
]
pataki_features = [
    col for col in pataki.columns if col != "assembly_accession"
]

common = sorted(set(train_features) & set(pataki_features))
training_only = sorted(set(train_features) - set(pataki_features))
pataki_only = sorted(set(pataki_features) - set(train_features))

aligned = pd.DataFrame({
    "assembly_accession": pataki["assembly_accession"]
})

for feature in train_features:
    if feature in pataki.columns:
        aligned[feature] = pataki[feature].fillna(0).astype("int8")
    else:
        aligned[feature] = 0

extra = pataki[["assembly_accession"] + pataki_only]
extra.to_csv(EXTRA_OUTPUT, index=False)

aligned.to_csv(OUTPUT, index=False)

audit = pd.DataFrame([
    ["Training features", len(train_features)],
    ["Pataki features", len(pataki_features)],
    ["Exact common features", len(common)],
    ["Training-only features zero-filled", len(training_only)],
    ["Pataki-only features excluded from model schema", len(pataki_only)],
    ["Pataki genomes", len(aligned)],
    ["Duplicate Pataki IDs", int(aligned["assembly_accession"].duplicated().sum())],
    ["Missing values", int(aligned.isna().sum().sum())],
    ["Non-binary values", int((~aligned[train_features].isin([0, 1])).sum().sum())],
], columns=["check", "value"])

audit.to_csv(AUDIT_OUTPUT, index=False)

print(audit.to_string(index=False))
print("\nAligned matrix shape:", aligned.shape)
print("Saved:", OUTPUT)
print("Pataki-only features saved:", EXTRA_OUTPUT)
print("Audit saved:", AUDIT_OUTPUT)

if aligned.isna().sum().sum() != 0:
    raise ValueError("Missing values remain")

if not aligned[train_features].isin([0, 1]).all().all():
    raise ValueError("Non-binary values found")
