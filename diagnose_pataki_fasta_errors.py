import pandas as pd
import requests
import time

source = "data/pataki/pataki_fasta_download_manifest.csv"
output = "data/pataki/pataki_fasta_error_diagnostics.csv"

df = pd.read_csv(source, dtype=str).fillna("")
errors = df[df["status"] == "ERROR"]

session = requests.Session()
results = []

for i, row in errors.iterrows():
    url = row["fasta_url"]
    result = {
        "sample_accession": row["sample_accession"],
        "assembly_accession": row["assembly_accession"],
        "http_status": "",
        "error": ""
    }

    for attempt in range(3):
        try:
            response = session.get(
                url,
                stream=True,
                timeout=60
            )

            result["http_status"] = response.status_code
            response.raise_for_status()

            first = next(response.iter_lines(), b"")
            if not first.startswith(b">"):
                result["error"] = "Invalid FASTA response: " + repr(first[:150])
            else:
                result["error"] = "FASTA_AVAILABLE_ON_RETRY"

            response.close()
            break

        except Exception as e:
            result["error"] = str(e)
            if attempt < 2:
                time.sleep(5 * (attempt + 1))

    results.append(result)
    print(
        f"{len(results)}/{len(errors)}",
        result["assembly_accession"],
        result["http_status"],
        result["error"][:120]
    )

    pd.DataFrame(results).to_csv(output, index=False)
    time.sleep(0.5)

print("\nDIAGNOSTIC SUMMARY")
print(pd.DataFrame(results)["error"].value_counts().to_string())
print("Saved:", output)
