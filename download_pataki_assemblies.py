import pandas as pd
import requests
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = Path("data/pataki")
OUT = BASE / "genomes"
OUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    BASE / "pataki_fasta_download_manifest.csv", dtype=str
).fillna("")

diagnostics = pd.read_csv(
    BASE / "pataki_fasta_error_diagnostics.csv", dtype=str
).fillna("")

retry_ok = set(
    diagnostics.loc[
        diagnostics["error"] == "FASTA_AVAILABLE_ON_RETRY",
        "assembly_accession"
    ]
)

manifest.loc[
    manifest["assembly_accession"].isin(retry_ok), "status"
] = "FASTA_AVAILABLE"

verified = manifest[manifest["status"] == "FASTA_AVAILABLE"].copy()
verified = verified.drop_duplicates("assembly_accession")

log_path = BASE / "pataki_download_log.csv"

if log_path.exists():
    old = pd.read_csv(log_path, dtype=str).fillna("")
    completed = set(
        old.loc[old["status"] == "DOWNLOADED", "assembly_accession"]
    )
    records = old.to_dict("records")
else:
    completed = set()
    records = []

def valid_fasta(path):
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f:
        first = f.readline().strip()
        return first.startswith(b">")

def download(row):
    accession = row["assembly_accession"]
    final = OUT / f"{accession}.fna"
    part = OUT / f"{accession}.fna.part"

    if valid_fasta(final):
        return {
            "assembly_accession": accession,
            "status": "DOWNLOADED",
            "bytes": final.stat().st_size,
            "error": ""
        }

    if final.exists():
        final.unlink()

    for attempt in range(4):
        try:
            with requests.get(
                row["fasta_url"],
                stream=True,
                timeout=(30, 180)
            ) as response:
                response.raise_for_status()

                with part.open("wb") as f:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)

            if not valid_fasta(part):
                raise ValueError("Downloaded file is not valid FASTA")

            part.replace(final)

            return {
                "assembly_accession": accession,
                "status": "DOWNLOADED",
                "bytes": final.stat().st_size,
                "error": ""
            }

        except Exception as e:
            if attempt == 3:
                part.unlink(missing_ok=True)
                return {
                    "assembly_accession": accession,
                    "status": "FAILED",
                    "bytes": 0,
                    "error": str(e)
                }
            time.sleep(5 * (attempt + 1))

def save_log(record):
    records[:] = [
        r for r in records
        if r["assembly_accession"] != record["assembly_accession"]
    ]
    records.append(record)
    pd.DataFrame(records).to_csv(log_path, index=False)

todo = verified[
    ~verified["assembly_accession"].isin(completed)
].to_dict("records")

print("Verified assemblies:", len(verified))
print("Already downloaded:", len(completed))
print("Remaining:", len(todo))
print("Starting downloads in batches of 20...")

for start in range(0, len(todo), 20):
    batch = todo[start:start + 20]

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(download, row) for row in batch]

        for future in as_completed(futures):
            result = future.result()
            save_log(result)
            print(
                result["assembly_accession"],
                result["status"],
                result["bytes"],
                result["error"][:100]
            )

    downloaded = sum(
        r["status"] == "DOWNLOADED" for r in records
    )
    failed = sum(r["status"] == "FAILED" for r in records)

    print(
        f"\nProgress: {min(start + 20, len(todo))}/{len(todo)} "
        f"| Downloaded: {downloaded} | Failed: {failed}\n"
    )

print("\nFINAL DOWNLOAD SUMMARY")
print(pd.DataFrame(records)["status"].value_counts().to_string())
print("Download log:", log_path)
print("Genome directory:", OUT)
