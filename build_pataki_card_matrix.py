from pathlib import Path
import pandas as pd
from collections import defaultdict

BASE = Path("data/pataki")
INPUT = BASE / "card"
OUTPUT = BASE / "features"
OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    BASE / "pataki_selected_assemblies.csv", dtype=str
)

genes_by_genome = defaultdict(set)

for file in sorted(INPUT.glob("*_card.tsv")):
    df = pd.read_csv(file, sep="\t", dtype=str)

    if df.empty:
        continue

    for _, row in df.iterrows():
        gene = str(row.get("GENE", "")).strip()
        if gene and gene.lower() != "nan":
            genes_by_genome[file.name.replace("_card.tsv", "")].add(gene)

all_genes = sorted({
    gene
    for genes in genes_by_genome.values()
    for gene in genes
})

rows = []

for accession in manifest["assembly_accession"]:
    detected = genes_by_genome.get(accession, set())
    row = {"assembly_accession": accession}
    row.update({gene: int(gene in detected) for gene in all_genes})
    rows.append(row)

matrix = pd.DataFrame(rows)

path = OUTPUT / "pataki_card_gene_presence_matrix.csv"
matrix.to_csv(path, index=False)

print("Matrix shape:", matrix.shape)
print("Unique genomes:", matrix["assembly_accession"].nunique())
print("CARD features:", len(all_genes))
print("Genomes with detected genes:",
      int(matrix[all_genes].sum(axis=1).gt(0).sum()))
print("Genomes with zero detections:",
      int(matrix[all_genes].sum(axis=1).eq(0).sum()))
print("Missing values:", matrix.isna().sum().sum())
print("Output:", path)
