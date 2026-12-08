import pandas as pd
import requests
import time

source = "data/pataki/pataki_selected_assemblies.csv"
output = "data/pataki/pataki_fasta_download_manifest.csv"

df = pd.read_csv(source, dtype=str).fillna("")
session = requests.Session()

results = []

for i, row in df.iterrows():
    accession = row["assembly_accession"]
    url = (
        "https://www.ebi.ac.uk/ena/browser/api/fasta/"
        + accession
        + "?download=true"
    )

    status = "ERROR"
    size = ""

    for attempt in range(3):
        try:
            r = session.get(url, stream=True, timeout=45)
            r.raise_for_status()

            if r.headers.get("Content-Type", "").lower().find("text/html") >= 0:
                raise ValueError("HTML response instead of FASTA")

            first = next(r.iter_lines(), b"")
            if not first.startswith(b">"):
                raise ValueError("Response does not begin with FASTA header")

            size = r.headers.get("Content-Length", "")
            status = "FASTA_AVAILABLE"
            r.close()
            break

        except Exception as e:
            if attempt == 2:
                print("ERROR", accession, e)
            else:
                time.sleep(3 * (attempt + 1))

    results.append({
        "sample_accession": row["sample_accession"],
        "assembly_accession": accession,
        "assembly_name": row["assembly_name"],
        "fasta_url": url,
        "content_length": size,
        "status": status
    })

    if (i + 1) % 25 == 0:
        pd.DataFrame(results).to_csv(output, index=False)
        print(f"Checked {i + 1}/{len(df)}")

pd.DataFrame(results).to_csv(output, index=False)

print("\nFINAL SUMMARY")
print(pd.DataFrame(results)["status"].value_counts())
print("Saved:", output)
