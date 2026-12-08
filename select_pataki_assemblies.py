import pandas as pd
import re

source = "data/pataki/pataki_assembly_manifest.csv"
output = "data/pataki/pataki_selected_assemblies.csv"

df = pd.read_csv(source, dtype=str).fillna("")
found = df[df["status"] == "FOUND"].copy()

def version(accession):
    match = re.search(r"\.(\d+)$", accession)
    return int(match.group(1)) if match else 0

found["version"] = found["assembly_name"].apply(version)

selected = (
    found.sort_values(["sample_accession", "version"])
         .drop_duplicates("sample_accession", keep="last")
         .drop(columns="version")
)

selected.to_csv(output, index=False)

print("Selected unique samples:", selected["sample_accession"].nunique())
print("Selected assemblies:", len(selected))
print("Output:", output)
print("\nSelected duplicate cases:")
for sample in found.groupby("sample_accession").filter(
    lambda x: len(x) > 1
)["sample_accession"].unique():
    print(selected[selected["sample_accession"] == sample][
        ["sample_accession", "assembly_name"]
    ].to_string(index=False))
