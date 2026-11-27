
import csv
from pathlib import Path
import pandas as pd

RESULT_DIR = Path("results/card")
OUTPUT_DIR = Path("results/features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

gene_data = {}
all_genes = set()
bad_files = []

files = sorted(RESULT_DIR.glob("*_card.tsv"))

print(f"Found {len(files)} CARD result files")

for i, file in enumerate(files, 1):
    genome_id = file.name.replace("_card.tsv", "")
    detected = set()

    try:
        with file.open("r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader)

            header = [x.strip().lstrip("#") for x in header]

            if "GENE" not in header:
                raise ValueError(f"GENE column missing: {header}")

            gene_index = header.index("GENE")

            for row in reader:
                if len(row) > gene_index:
                    gene = row[gene_index].strip()
                    if gene:
                        detected.add(gene)

        gene_data[genome_id] = detected
        all_genes.update(detected)

    except Exception as e:
        bad_files.append((genome_id, str(e)))

    if i % 500 == 0:
        print(f"Processed {i}/{len(files)}")

genes = sorted(all_genes)

matrix = pd.DataFrame(
    0,
    index=sorted(gene_data),
    columns=genes,
    dtype="int8"
)

for genome_id, detected in gene_data.items():
    if detected:
        matrix.loc[genome_id, list(detected)] = 1

matrix.index.name = "genome_id"

output_file = OUTPUT_DIR / "card_gene_presence_matrix.csv"
matrix.to_csv(output_file)

print("\nCARD matrix creation finished")
print("Genomes processed:", len(gene_data))
print("Unique genes:", len(genes))
print("Files with errors:", len(bad_files))
print("Output:", output_file)

if bad_files:
    with open(OUTPUT_DIR / "card_parse_errors.txt", "w") as f:
        for genome_id, error in bad_files:
            f.write(f"{genome_id}\t{error}\n")
