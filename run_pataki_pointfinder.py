from pathlib import Path
import subprocess
import pandas as pd
import csv

PROJECT = Path.home() / "amr_project"
GENOME_DIR = PROJECT / "data/pataki/genomes"
DB_DIR = PROJECT / "pointfinder_db"
POINTFINDER = PROJECT / "pointfinder/PointFinder.py"
OUTPUT_DIR = PROJECT / "data/pataki/pointfinder"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    PROJECT / "data/pataki/pataki_selected_assemblies.csv",
    dtype=str
)

LOG = OUTPUT_DIR / "pointfinder_log.csv"
GENES = ["gyrA", "gyrB", "parC", "parE"]

completed = set()

if LOG.exists():
    old = pd.read_csv(LOG, dtype=str).fillna("")
    for _, row in old.iterrows():
        if row["status"].startswith("SUCCESS"):
            accession = row["assembly_accession"]
            out_dir = OUTPUT_DIR / accession
            results = list(out_dir.glob("*_blastn_results.tsv"))
            predictions = list(out_dir.glob("*_blastn_prediction.txt"))

            if results and predictions and all(
                f.stat().st_size > 0 for f in results + predictions
            ):
                completed.add(accession)

new_log = not LOG.exists()

with open(LOG, "a", newline="") as log_file:
    writer = csv.writer(log_file)

    if new_log:
        writer.writerow([
            "assembly_accession", "status",
            "mutation_records", "message"
        ])

    for i, row in manifest.iterrows():
        accession = row["assembly_accession"]

        if accession in completed:
            continue

        fasta = GENOME_DIR / f"{accession}.fna"
        out_dir = OUTPUT_DIR / accession
        out_dir.mkdir(parents=True, exist_ok=True)

        if not fasta.exists() or fasta.stat().st_size == 0:
            writer.writerow([accession, "FAILED", 0, "Missing FASTA"])
            log_file.flush()
            continue

        command = [
            "python", str(POINTFINDER),
            "-i", str(fasta),
            "-o", str(out_dir),
            "-p", str(DB_DIR),
            "-s", "escherichia_coli",
            "-m", "blastn",
            "-m_p", "/usr/bin/blastn",
            "-g", *GENES
        ]

        print(f"[{i+1}/{len(manifest)}] {accession}", flush=True)

        try:
            result = subprocess.run(
                command,
                cwd=PROJECT,
                capture_output=True,
                text=True
            )

            (out_dir / "stdout.log").write_text(result.stdout or "")
            (out_dir / "stderr.log").write_text(result.stderr or "")

            result_files = list(out_dir.glob("*_blastn_results.tsv"))
            prediction_files = list(
                out_dir.glob("*_blastn_prediction.txt")
            )

            if result.returncode != 0:
                status, count, message = (
                    "FAILED", 0, f"Exit code {result.returncode}"
                )
            elif not result_files or not prediction_files:
                status, count, message = (
                    "FAILED", 0, "Missing expected output"
                )
            else:
                result_df = pd.read_csv(
                    result_files[0], sep="\t", dtype=str
                )
                count = len(result_df)
                status = (
                    "SUCCESS_WITH_REPORTED_MUTATIONS"
                    if count else "SUCCESS_NO_REPORTED_MUTATIONS"
                )
                message = "Output generated"

        except Exception as e:
            status, count, message = "FAILED", 0, str(e)

        writer.writerow([accession, status, count, message])
        log_file.flush()

        if (i + 1) % 25 == 0:
            print(f"Checkpoint: {i+1}/567", flush=True)

print("\nPointFinder processing finished.")
print("Log:", LOG)
