import subprocess
import pandas as pd
from pathlib import Path
from datetime import datetime
import tempfile
import sys

ROOT = Path.cwd()
BATCH_ROOT = ROOT / "checkm2_full_batches"
OUTPUT_ROOT = ROOT / "results" / "checkm2_full"
LOG_FILE = ROOT / "results" / "features" / "checkm2_batch_run_log.csv"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

print("Temporary directory:", tempfile.gettempdir())

def validate_report(report, expected_ids):
    df = pd.read_csv(report, sep="\t", dtype={"Name": str})

    actual_ids = set(df["Name"].dropna())
    required = {"Completeness", "Contamination"}

    if len(df) != len(expected_ids):
        raise RuntimeError("Incorrect report row count")

    if actual_ids != expected_ids:
        raise RuntimeError("Genome IDs do not match input batch")

    if df["Name"].duplicated().any():
        raise RuntimeError("Duplicate genome IDs in report")

    if not required.issubset(df.columns):
        raise RuntimeError("Required quality columns missing")

    if df[list(required)].isnull().any().any():
        raise RuntimeError("Missing quality measurements")

    return df

def log_result(record):
    new = pd.DataFrame([record])
    new.to_csv(
        LOG_FILE,
        mode="a",
        header=not LOG_FILE.exists(),
        index=False
    )

for batch_num in range(3, 160):
    batch_name = f"batch_{batch_num:03d}"
    input_dir = BATCH_ROOT / batch_name
    output_dir = OUTPUT_ROOT / batch_name
    report = output_dir / "quality_report.tsv"

    if not input_dir.is_dir():
        print(f"STOP: Missing input folder {batch_name}")
        sys.exit(1)

    expected_ids = {p.stem for p in input_dir.glob("*.fna")}

    if not expected_ids:
        print(f"STOP: No FASTA files in {batch_name}")
        sys.exit(1)

    if report.is_file():
        try:
            validate_report(report, expected_ids)
            print(f"SKIP: {batch_name} already validated")
            log_result({
                "batch": batch_name,
                "status": "SKIPPED_VALID",
                "genomes": len(expected_ids),
                "finished": datetime.now().isoformat(timespec="seconds")
            })
            continue
        except Exception as error:
            print(f"STOP: Existing report for {batch_name} is invalid: {error}")
            sys.exit(1)

    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"STOP: Incomplete output exists for {batch_name}")
        print("Inspect it before rerunning. No files overwritten.")
        sys.exit(1)

    print(f"\nSTARTING {batch_name}: {len(expected_ids)} genomes")
    start = datetime.now()

    command = [
        "checkm2", "predict",
        "-i", str(input_dir),
        "-o", str(output_dir),
        "--threads", "2",
        "--lowmem"
    ]

    try:
        subprocess.run(command, check=True)
        df = validate_report(report, expected_ids)

        status = "SUCCESS"
        print(f"SUCCESS: {batch_name}")
        print("Mean contamination:", round(df["Contamination"].mean(), 3))

    except Exception as error:
        status = "FAILED"
        print(f"FAILED: {batch_name}: {error}")

    log_result({
        "batch": batch_name,
        "status": status,
        "genomes": len(expected_ids),
        "started": start.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds")
    })

    if status == "FAILED":
        print("Stopping. Investigate this batch before continuing.")
        sys.exit(1)

print("\nAll remaining batches processed.")
print("Run log:", LOG_FILE)
