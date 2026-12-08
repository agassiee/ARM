import pandas as pd
from pathlib import Path

base = Path(".")

importance = pd.read_csv(
    base / "results/models/random_forest_feature_importance.csv"
)

verdicts = {
    "parC_p.S80I": ("Established ciprofloxacin mechanism", "Chromosomal target mutation"),
    "gyrA_p.D87N": ("Established ciprofloxacin mechanism", "Chromosomal target mutation"),
    "gyrA_p.S83L": ("Established ciprofloxacin mechanism", "Chromosomal target mutation"),
    "Mrx": ("Requires investigation", "Biological role requires verification"),
    "mphA": ("Other antibiotic-class resistance", "Macrolide resistance"),
    "parC_p.E84V": ("Requires literature verification", "Topoisomerase IV mutation"),
    "mph(A)_2": ("Other antibiotic-class resistance", "Macrolide resistance"),
    "CTX-M-15": ("Other antibiotic-class resistance", "Beta-lactam resistance"),
    "parE_p.S458A": ("Requires literature verification", "Topoisomerase IV mutation"),
    "tet(A)": ("Other antibiotic-class resistance", "Tetracycline resistance")
}

rows = []

for _, row in importance.head(10).iterrows():
    feature = row["feature"]
    verdict, interpretation = verdicts.get(
        feature,
        ("Unexplained / requires investigation", "Literature verification pending")
    )

    rows.append({
        "feature": feature,
        "importance": row["importance"],
        "biological_interpretation": interpretation,
        "verdict": verdict,
        "literature_verified": "No"
    })

result = pd.DataFrame(rows)

output = base / "results/features/top10_biological_verdict_table.csv"
result.to_csv(output, index=False)

print(result.to_string(index=False))
print("\nSaved:", output)
