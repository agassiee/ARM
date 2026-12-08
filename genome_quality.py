import os
import csv
from Bio import SeqIO
from Bio.SeqUtils import gc_fraction

GENOME_DIR = "full_genomes"
OUTPUT = "results/features/genome_quality_report.csv"

os.makedirs("results/features", exist_ok=True)

results = []

for filename in os.listdir(GENOME_DIR):

    if not filename.endswith(".fna"):
        continue

    filepath = os.path.join(GENOME_DIR, filename)

    records = list(SeqIO.parse(filepath, "fasta"))

    lengths = [len(record.seq) for record in records]

    if not lengths:
        continue

    total_length = sum(lengths)
    sorted_lengths = sorted(lengths, reverse=True)

    cumulative = 0
    n50 = 0

    for length in sorted_lengths:
        cumulative += length
        if cumulative >= total_length / 2:
            n50 = length
            break

    sequence = "".join(str(record.seq).upper() for record in records)

    gc_count = sequence.count("G") + sequence.count("C")
    valid_bases = sum(sequence.count(base) for base in "ATGC")
    n_count = sequence.count("N")

    gc_percent = (
        gc_count / valid_bases * 100 if valid_bases else 0
    )

    n_percent = (
        n_count / total_length * 100 if total_length else 0
    )

    results.append({
        "genome_id": filename.replace(".fna", ""),
        "genome_length": total_length,
        "contig_count": len(records),
        "N50": n50,
        "GC_percent": round(gc_percent, 3),
        "N_percent": round(n_percent, 3)
    })

    print("Processed:", filename)

with open(OUTPUT, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "genome_id",
            "genome_length",
            "contig_count",
            "N50",
            "GC_percent",
            "N_percent"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nGenome quality assessment completed!")
print("Total genomes processed:", len(results))
print("Report saved:", OUTPUT)
