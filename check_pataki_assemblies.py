import pandas as pd
import requests
import time
from pathlib import Path

source = Path("data/pataki/pataki_sample_sequence_audit.csv")
output = Path("data/pataki/pataki_assembly_manifest.csv")

df = pd.read_csv(source, dtype=str)
samples = df["sample_accession"].dropna().unique()

session = requests.Session()
url = "https://www.ebi.ac.uk/ena/portal/api/search"

results = []

for i, sample in enumerate(samples, 1):
    params = {
        "result": "assembly",
        "query": f'sample_accession="{sample}"',
        "fields": "assembly_accession,sample_accession,assembly_name,assembly_level",
        "format": "tsv",
        "limit": "10"
    }

    success = False

    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=60)
            response.raise_for_status()

            from io import StringIO
            data = pd.read_csv(StringIO(response.text), sep="\t")

            if not data.empty:
                for _, row in data.iterrows():
                    results.append({
                        "sample_accession": sample,
                        "assembly_accession": row.get("assembly_accession", ""),
                        "assembly_name": row.get("assembly_name", ""),
                        "assembly_level": row.get("assembly_level", ""),
                        "status": "FOUND"
                    })
            else:
                results.append({
                    "sample_accession": sample,
                    "assembly_accession": "",
                    "assembly_name": "",
                    "assembly_level": "",
                    "status": "NO_ASSEMBLY_FOUND"
                })

            success = True
            break

        except Exception as e:
            if attempt == 2:
                results.append({
                    "sample_accession": sample,
                    "assembly_accession": "",
                    "assembly_name": "",
                    "assembly_level": "",
                    "status": "QUERY_ERROR"
                })
                print(f"ERROR {sample}: {e}")
            else:
                time.sleep(3 * (attempt + 1))

    if i % 25 == 0:
        pd.DataFrame(results).to_csv(output, index=False)
        print(f"Checked {i}/{len(samples)} samples")

    time.sleep(0.15)

pd.DataFrame(results).to_csv(output, index=False)

result = pd.DataFrame(results)
print("\nFINAL SUMMARY")
print(result["status"].value_counts().to_string())
print("\nUnique samples checked:", result["sample_accession"].nunique())
print("Manifest:", output)
