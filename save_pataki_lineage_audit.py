from pathlib import Path
import pandas as pd

project = Path.home() / "amr_project"

bv = pd.read_csv(project / "results/mlst/mlst_results.csv", dtype=str)
pataki = pd.read_csv(project / "data/pataki/mlst/mlst_results.csv", dtype=str)

bv = bv[
    (bv["status"] == "PERFECT") &
    (bv["scheme"] == "ecoli_achtman_4")
]

pataki = pataki[
    (pataki["status"] == "SUCCESS") &
    (pataki["ST"].str.fullmatch(r"\d+", na=False))
]

bv_st = set(bv["ST"])
pataki_st = set(pataki["ST"])
bv_profiles = set(bv["alleles"].dropna())
pataki_profiles = set(pataki["alleles"].dropna())

summary = pd.DataFrame([
    ["BV-BRC confirmed unique STs", len(bv_st)],
    ["Pataki assigned unique STs", len(pataki_st)],
    ["Shared STs", len(bv_st & pataki_st)],
    ["Pataki-only STs", len(pataki_st - bv_st)],
    ["BV-BRC unique allele profiles", len(bv_profiles)],
    ["Pataki unique allele profiles", len(pataki_profiles)],
    ["Exact shared allele profiles", len(bv_profiles & pataki_profiles)],
    ["Pataki profiles not found in BV-BRC", len(pataki_profiles - bv_profiles)],
], columns=["metric", "value"])

out = project / "data/pataki/mlst/pataki_lineage_overlap_audit.csv"
summary.to_csv(out, index=False)

print(summary.to_string(index=False))
print(f"\nSaved: {out}")
