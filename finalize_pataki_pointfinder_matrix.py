import pandas as pd
from pathlib import Path

base = Path("data/pataki/features")

aligned_path = base / "pataki_pointfinder_aligned_provisional.csv"
coverage_path = base / "pointfinder_gene_coverage_audit.csv"
split_path = base / "gyrB_split_coverage_audit.csv"
status_path = Path("data/pataki/pointfinder/pointfinder_log.csv")

df = pd.read_csv(aligned_path, dtype={"assembly_accession": str})
coverage = pd.read_csv(coverage_path, dtype={"assembly_accession": str})
split = pd.read_csv(split_path, dtype={"assembly_accession": str})
status = pd.read_csv(status_path, dtype={"assembly_accession": str})

mutation_cols = [c for c in df.columns if c != "assembly_accession"]

# Resolve combined gyrB coverage for the nine fragmented assemblies.
split_map = split.set_index("assembly_accession")["combined_coverage_pct"]
coverage["gyrB_effective_coverage"] = coverage.apply(
    lambda r: split_map.get(r["assembly_accession"], r["gyrB_coverage"]),
    axis=1
)

# Require all four genes to meet the 95% coverage criterion.
coverage_ok = (
    (coverage["gyrA_coverage"] >= 95) &
    (coverage["gyrB_effective_coverage"] >= 95) &
    (coverage["parC_coverage"] >= 95) &
    (coverage["parE_coverage"] >= 95)
)

good_ids = set(coverage.loc[coverage_ok, "assembly_accession"])

# Require successful PointFinder scans.
success_ids = set(
    status.loc[
        status["status"].astype(str).str.startswith("SUCCESS"),
        "assembly_accession"
    ]
)

eligible_ids = good_ids & success_ids

mask = df["assembly_accession"].isin(eligible_ids)

# Convert only eligible rows' unmatched mutation values to zero.
before_missing = int(df[mutation_cols].isna().sum().sum())
df.loc[mask, mutation_cols] = df.loc[mask, mutation_cols].fillna(0)
after_missing = int(df[mutation_cols].isna().sum().sum())

# Ensure binary values.
values = set(pd.unique(df[mutation_cols].stack()))
assert values.issubset({0, 1, 0.0, 1.0}), values

out = base / "pataki_pointfinder_aligned_final_provisional.csv"
df.to_csv(out, index=False)

print("Pataki assemblies:", len(df))
print("Coverage-eligible assemblies:", len(good_ids))
print("Successful PointFinder scans:", len(success_ids))
print("Eligible for zero imputation:", len(eligible_ids))
print("Missing mutation cells before:", before_missing)
print("Missing mutation cells after:", after_missing)
print("Final shape:", df.shape)
print("Saved:", out)
