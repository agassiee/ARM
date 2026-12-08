from pathlib import Path
import pandas as pd
import subprocess
import csv

PROJECT = Path.home() / "amr_project"
GENOME_DIR = PROJECT / "data/pataki/genomes"
OUTPUT_DIR = PROJECT / "data/pataki/card"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    PROJECT / "data/pataki/pataki_selected_assemblies.csv",
    dtype=str
)

log_path = OUTPUT_DIR / "card_log.csv"

with open(log_path, "w", newline="") as log_file:
    writer = csv.writer(log_file)
    writer.writerow(["assembly_accession", "status", "message"])

    for i, row in manifest.iterrows():
        accession = row["assembly_accession"]
        fasta = GENOME_DIR / f"{accession}.fna"
        output = OUTPUT_DIR / f"{accession}_card.tsv"

        if output.exists() and output.stat().st_size > 0:
            writer.writerow([accession, "SKIPPED_EXISTING", ""])
            continue

        command = [
            "abricate",
            "--db", "card",
            "--quiet",
            str(fasta)
        ]

        try:
            with open(output, "w") as out:
                subprocess.run(
                    command,
                    stdout=out,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True
                )

            if output.stat().st_size == 0:
                raise ValueError("Empty output")

            writer.writerow([accession, "SUCCESS", ""])

        except Exception as e:
            output.unlink(missing_ok=True)
            writer.writerow([accession, "FAILED", str(e)])
            print("FAILED:", accession, e, flush=True)

        if (i + 1) % 25 == 0:
            log_file.flush()
            print(f"Progress: {i+1}/{len(manifest)}", flush=True)

print("\nCARD scan finished.")
print("Log:", log_path)
