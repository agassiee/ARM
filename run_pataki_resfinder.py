from pathlib import Path
import pandas as pd
import subprocess
import csv

PROJECT = Path.home() / "amr_project"
GENOME_DIR = PROJECT / "data/pataki/genomes"
OUTPUT_DIR = PROJECT / "data/pataki/resfinder"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    PROJECT / "data/pataki/pataki_selected_assemblies.csv",
    dtype=str
)

LOG = OUTPUT_DIR / "resfinder_batch_log.csv"
BATCH_SIZE = 100

with open(LOG, "w", newline="") as log_file:
    writer = csv.writer(log_file)
    writer.writerow(["batch", "genomes", "status", "message"])

    for start in range(0, len(manifest), BATCH_SIZE):
        batch_no = start // BATCH_SIZE + 1
        batch = manifest.iloc[start:start + BATCH_SIZE]

        output = OUTPUT_DIR / f"batch_{batch_no:03d}.tsv"
        fasta_files = [
            str(GENOME_DIR / f"{x}.fna")
            for x in batch["assembly_accession"]
        ]

        print(
            f"Running batch {batch_no}: {len(fasta_files)} genomes",
            flush=True
        )

        try:
            with open(output, "w") as out:
                subprocess.run(
                    ["abricate", "--db", "resfinder",
                     "--quiet", *fasta_files],
                    stdout=out,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True
                )

            if output.stat().st_size == 0:
                raise ValueError("Empty batch output")

            writer.writerow([batch_no, len(batch), "SUCCESS", ""])

        except Exception as e:
            output.unlink(missing_ok=True)
            writer.writerow([batch_no, len(batch), "FAILED", str(e)])
            log_file.flush()
            raise

        log_file.flush()
        print(f"Completed batch {batch_no}", flush=True)

print("\nResFinder scan completed.")
print("Log:", LOG)
