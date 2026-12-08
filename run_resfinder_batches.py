from pathlib import Path
import subprocess
import pandas as pd
import csv

PROJECT = Path.home() / "amr_project"
GENOME_DIR = PROJECT / "full_genomes"
OUTPUT_DIR = PROJECT / "results" / "resfinder"
LABELS = PROJECT / "results" / "features" / "provisional_qc_curated_labels.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(LABELS, dtype={"genome_id": str})
genome_ids = df["genome_id"].tolist()

batch_size = 100
log_path = OUTPUT_DIR / "resfinder_batch_log.csv"

with open(log_path, "w", newline="") as log_file:
    writer = csv.writer(log_file)
    writer.writerow(["batch", "genomes", "status", "message"])

    for start in range(0, len(genome_ids), batch_size):
        batch_number = start // batch_size + 1
        batch_ids = genome_ids[start:start + batch_size]

        output_file = OUTPUT_DIR / f"batch_{batch_number:03d}.tsv"
        fasta_files = [
            str(GENOME_DIR / f"{genome_id}.fna")
            for genome_id in batch_ids
        ]

        print(
            f"Running batch {batch_number}: "
            f"{len(fasta_files)} genomes",
            flush=True
        )

        command = [
            "abricate",
            "--db", "resfinder",
            "--quiet",
            *fasta_files
        ]

        try:
            with open(output_file, "w") as out:
                subprocess.run(
                    command,
                    stdout=out,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=True
                )

            writer.writerow([
                batch_number,
                len(batch_ids),
                "SUCCESS",
                ""
            ])

        except subprocess.CalledProcessError as error:
            writer.writerow([
                batch_number,
                len(batch_ids),
                "FAILED",
                error.stderr[-1000:]
            ])
            print(f"FAILED batch {batch_number}", flush=True)
            raise

print("\nAll ResFinder batches completed.")
print("Log:", log_path)
