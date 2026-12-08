import pandas as pd

path = "results/features/top10_biological_verdict_table.csv"
df = pd.read_csv(path)

evidence = {
    "parC_p.S80I": (
        "Established ciprofloxacin mechanism",
        "Established QRDR target mutation; associated with increased ciprofloxacin MIC",
        "PMID:19781915; DOI:10.1093/jac/dky417"
    ),
    "gyrA_p.D87N": (
        "Established ciprofloxacin mechanism",
        "Established DNA gyrase target mutation",
        "PMID:19781915; DOI:10.1093/jac/dky417"
    ),
    "gyrA_p.S83L": (
        "Established ciprofloxacin mechanism",
        "Established DNA gyrase target mutation; frequently an early resistance-associated mutation",
        "DOI:10.1093/jac/dky417"
    ),
    "Mrx": (
        "Other antibiotic-class marker",
        "CARD identifies macrolide phosphotransferase; original characterization is in Aeromonas hydrophila",
        "CARD ARO:3003839"
    ),
    "mphA": (
        "Other antibiotic-class resistance",
        "Macrolide resistance determinant",
        "PMID:19781915; CARD database"
    ),
    "parC_p.E84V": (
        "Ciprofloxacin-associated mutation",
        "Reported in ciprofloxacin-resistant E. coli; individual contribution requires caution",
        "DOI:10.1128/jcm.01093-07"
    ),
    "mph(A)_2": (
        "Other antibiotic-class resistance",
        "Macrolide resistance determinant detected by ResFinder",
        "ResFinder database"
    ),
    "CTX-M-15": (
        "Other antibiotic-class resistance",
        "Extended-spectrum beta-lactamase",
        "DOI:10.1128/mSystems.00913-20"
    ),
    "parE_p.S458A": (
        "Ciprofloxacin-associated mutation",
        "Reported in ciprofloxacin-resistant E. coli; contribution may depend on accompanying mutations",
        "PMID:19781915; DOI:10.1128/jcm.01093-07"
    ),
    "tet(A)": (
        "Other antibiotic-class resistance",
        "Tetracycline resistance determinant",
        "DOI:10.1128/mSystems.00913-20"
    )
}

for i, row in df.iterrows():
    verdict, interpretation, reference = evidence[row["feature"]]
    df.loc[i, "verdict"] = verdict
    df.loc[i, "biological_interpretation"] = interpretation
    df.loc[i, "literature_reference"] = reference
    df.loc[i, "literature_verified"] = "Yes - preliminary"

df.to_csv(path, index=False)

print(df[[
    "feature", "verdict", "literature_reference"
]].to_string(index=False))
print("\nUpdated:", path)
