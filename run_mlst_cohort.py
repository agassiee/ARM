import csv
import subprocess
from pathlib import Path

BASE = Path.home() / "amr_project"
GENOME_DIR = BASE / "full_genomes"
OUTPUT_DIR = BASE / "results" / "mlst"

INPUT_CSV = BASE / "results" / "features" / "provisional_qc_curated_labels.csv"
RESULT_CSV = OUTPUT_DIR / "mlst_results.csv"
LOG_CSV = OUTPUT_DIR / "mlst_log.csv"

MLST = BASE / "mlst_tool" / "bin" / "mlst"
SCHEME = "ecoli_achtman_4"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

completed = set()

if RESULT_CSV.exists():
    with open(RESULT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] == "PERFECT":
                completed.add(row["genome_id"])

with open(INPUT_CSV, newline="") as f:
    genomes = list(csv.DictReader(f))

results_exists = RESULT_CSV.exists()

with open(RESULT_CSV, "a", newline="") as result_file, \
     open(LOG_CSV, "a", newline="") as log_file:

    result_writer = csv.writer(result_file)
    log_writer = csv.writer(log_file)

    if not results_exists:
        result_writer.writerow([
            "genome_id", "scheme", "ST", "status",
            "score", "alleles"
        ])

    if LOG_CSV.stat().st_size == 0:
        log_writer.writerow(["genome_id", "status", "message"])

    for index, row in enumerate(genomes, 1):
        genome_id = row["genome_id"].strip()

        if genome_id in completed:
            continue

        fasta = GENOME_DIR / f"{genome_id}.fna"

        if not fasta.exists():
            log_writer.writerow([
                genome_id, "MISSING_FASTA", str(fasta)
            ])
            log_file.flush()
            continue

        command = [
            "perl", str(MLST),
            "--scheme", SCHEME,
            "--full", str(fasta)
        ]

        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=180
            )

            output_lines = process.stdout.strip().splitlines()
            data_lines = [
                line for line in output_lines
                if line.startswith(str(fasta))
            ]

            if process.returncode == 0 and data_lines:
                fields = data_lines[-1].split("\t")

                if len(fields) >= 6:
                    result_writer.writerow([
                        genome_id,
                        fields[1],
                        fields[2],
                        fields[3],
                        fields[4],
                        fields[5]
                    ])
                    result_file.flush()

                    log_writer.writerow([
                        genome_id, fields[3], "Completed"
                    ])
                else:
                    log_writer.writerow([
                        genome_id, "PARSE_ERROR", process.stdout[-500:]
                    ])
            else:
                log_writer.writerow([
                    genome_id, "FAILED", process.stderr[-500:]
                ])

        except subprocess.TimeoutExpired:
            log_writer.writerow([
                genome_id, "TIMEOUT", "Exceeded 180 seconds"
            ])

        except Exception as error:
            log_writer.writerow([
                genome_id, "ERROR", str(error)
            ])

        log_file.flush()

        if index % 100 == 0:
            print(f"Checked {index}/{len(genomes)} genomes")

print("MLST cohort processing finished.")
