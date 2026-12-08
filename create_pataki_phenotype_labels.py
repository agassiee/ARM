from pathlib import Path
import pandas as pd

BASE = Path("data/pataki")
INPUT = BASE / "supplementary_meta_table.csv"

df = pd.read_csv(INPUT, dtype=str)
df["MIC_mg_L"] = pd.to_numeric(df["measurement"], errors="coerce")

def classify(mic):
    if pd.isna(mic):
        return "INVALID_OR_MISSING"
    if mic <= 0.25:
        return "Susceptible"
    if mic == 0.5:
        return "Intermediate"
    if mic >= 1:
        return "Resistant"
    return "Breakpoint-indeterminate"

df["phenotype"] = df["MIC_mg_L"].apply(classify)
df["phenotype_source"] = "Pataki et al. (2020), laboratory MIC"
df["breakpoint_standard"] = "CLSI"
df["breakpoint_policy"] = (
    "S <= 0.25 mg/L; I = 0.5 mg/L; R >= 1 mg/L"
)

df["external_binary_eligible"] = df["phenotype"].isin(
    ["Susceptible", "Resistant"]
)

output = BASE / "pataki_phenotype_audit.csv"
df.to_csv(output, index=False)

eligible = df[df["external_binary_eligible"]].copy()
eligible.to_csv(BASE / "pataki_binary_eligible_labels.csv", index=False)

print("All samples:", len(df))
print("\nPhenotype counts:")
print(df["phenotype"].value_counts().to_string())
print("\nBinary eligible:", len(eligible))
print("Unique sample accessions:", df["sample_accession"].nunique())
print("Missing MIC:", int(df["MIC_mg_L"].isna().sum()))
print("Saved audit:", output)
print("Saved eligible labels:", BASE / "pataki_binary_eligible_labels.csv")

assert len(df) == 704
assert df["sample_accession"].nunique() == 704
assert len(eligible) == 679
assert not eligible["phenotype"].isin(
    ["Intermediate", "Breakpoint-indeterminate"]
).any()
