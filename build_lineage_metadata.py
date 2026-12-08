import csv
from pathlib import Path

BASE = Path.home() / "amr_project"

INPUT = BASE / "results/mlst/mlst_results.csv"
OUTPUT = BASE / "results/mlst/lineage_metadata.csv"

with open(INPUT, newline="") as f:
    rows = list(csv.DictReader(f))

with open(OUTPUT, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "genome_id",
        "mlst_scheme",
        "mlst_st",
        "mlst_status",
        "lineage_group",
        "grouping_method"
    ])

    for row in rows:
        genome_id = row["genome_id"]
        status = row["status"]
        st = row["ST"]

        if status == "PERFECT" and st != "-":
            lineage_group = f"ST_{st}"
            method = "Achtman_ST"
        else:
            lineage_group = f"UNRESOLVED_{genome_id}"
            method = "Singleton_unresolved"

        writer.writerow([
            genome_id,
            row["scheme"],
            st,
            status,
            lineage_group,
            method
        ])

print(f"Created: {OUTPUT}")
print(f"Total genomes: {len(rows)}")
