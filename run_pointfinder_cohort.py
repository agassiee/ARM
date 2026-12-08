from pathlib import Path
import subprocess
import pandas as pd
import csv

PROJECT = Path.home() / "amr_project"
LABELS = PROJECT / "results/features/provisional_qc_curated_labels.csv"
GENOME_DIR = PROJECT / "full_genomes"
DB_DIR = PROJECT / "pointfinder_db"
POINTFINDER = PROJECT / "pointfinder/PointFinder.py"

OUTPUT_DIR = PROJECT / "results/pointfinder"
LOG_FILE = OUTPUT_DIR / "pointfinder_cohort_log.csv"

GENES = ["gyrA", "parC", "parE", "gyrB"]
BATCH_SIZE = 100

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(LABELS, dtype={"genome_id": str})
genome_ids = labels["genome_id"].tolist()

completed = set()

if LOG_FILE.exists():
    old_log = pd.read_csv(LOG_FILE, dtype=str)

    for _, row in old_log.iterrows():
        if not str(row["status"]).startswith("SUCCESS"):
            continue

        genome_id = str(row["genome_id"])
        out_dir = OUTPUT_DIR / genome_id

        result_files = list(out_dir.glob("*_blastn_results.tsv"))
        prediction_files = list(
            out_dir.glob("*_blastn_prediction.txt")
        )

        if result_files and prediction_files:
            if all(f.is_file() and f.stat().st_size > 0
                   for f in result_files + prediction_files):
                completed.add(genome_id)

new_log = not LOG_FILE.exists()

with open(LOG_FILE, "a", newline="") as log_file:
    writer = csv.writer(log_file)

    if new_log:
        writer.writerow([
            "genome_id", "status", "mutation_records", "message"
        ])

    for index, genome_id in enumerate(genome_ids, start=1):

        if genome_id in completed:
            continue

        fasta = GENOME_DIR / f"{genome_id}.fna"
        out_dir = OUTPUT_DIR / genome_id
        out_dir.mkdir(parents=True, exist_ok=True)

        if not fasta.is_file() or fasta.stat().st_size == 0:
            writer.writerow([
                genome_id, "FAILED", 0, "Missing or empty FASTA"
            ])
            log_file.flush()
            continue

        command = [
            "python",
            str(POINTFINDER),
            "-i", str(fasta),
            "-o", str(out_dir),
            "-p", str(DB_DIR),
            "-s", "escherichia_coli",
            "-m", "blastn",
            "-m_p", "/usr/bin/blastn",
            "-g", *GENES
        ]

        print(
            f"[{index}/{len(genome_ids)}] Processing {genome_id}",
            flush=True
        )

        try:
            result = subprocess.run(
                command,
                cwd=PROJECT,
                capture_output=True,
                text=True
            )

            (out_dir / "pointfinder_stdout.log").write_text(
                result.stdout or ""
            )
            (out_dir / "pointfinder_stderr.log").write_text(
                result.stderr or ""
            )

            result_files = list(out_dir.glob("*_blastn_results.tsv"))
            prediction_files = list(
                out_dir.glob("*_blastn_prediction.txt")
            )

            if result.returncode != 0:
                status = "FAILED"
                message = f"Exit code {result.returncode}"

            elif not result_files or not prediction_files:
                status = "FAILED"
                message = "Expected result or prediction file missing"

            else:
                result_file = result_files[0]
                result_df = pd.read_csv(
                    result_file,
                    sep="\t",
                    dtype=str
                )

                mutation_count = len(result_df)

                if mutation_count:
                    status = "SUCCESS_WITH_REPORTED_MUTATIONS"
                else:
                    status = "SUCCESS_NO_REPORTED_MUTATIONS"

                message = "Output files generated"

            writer.writerow([
                genome_id, status,
                mutation_count if status.startswith("SUCCESS") else 0,
                message
            ])
            log_file.flush()

        except Exception as error:
            writer.writerow([
                genome_id, "FAILED", 0, str(error)
            ])
            log_file.flush()

        if index % BATCH_SIZE == 0:
            print(f"Progress checkpoint: {index} genomes", flush=True)

print("\nPointFinder cohort processing finished.")
print("Log:", LOG_FILE)
