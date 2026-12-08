from pathlib import Path
import pandas as pd
from collections import defaultdict

BASE = Path("data/pataki")
INPUT = BASE / "resfinder"
OUTPUT = BASE / "features"
OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    BASE / "pataki_selected_assemblies.csv", dtype=str
)

genes_by_genome = defaultdict(set)

for file in sorted(INPUT.glob("batch_*.tsv")):
    df = pd.read_csv(file, sep="\t", dtype=str)

    if df.empty:
        continue

    for _, row in df.iterrows():
        genome = Path(str(row["#FILE"])).stem
        gene = str(row["GENE"]).strip()

        if gene and gene.lower() != "nan":
            genes_by_genome[genome].add(gene)

all_genes = sorted({
    gene
    for genes in genes_by_genome.values()
    for gene in genes
})

rows = []

for accession in manifest["assembly_accession"]:
    genes = genes_by_genome.get(accession, set())

    row = {"assembly_accession": accession}
    row.update({gene: int(gene in genes) for gene in all_genes})
    rows.append(row)

matrix = pd.DataFrame(rows)
matrix.to_csv(
    OUTPUT / "pataki_resfinder_gene_presence_matrix.csv",
    index=False
)

print("Matrix shape:", matrix.shape)
print("Unique genomes:", matrix["assembly_accession"].nunique())
print("Gene features:", len(all_genes))
print("Genomes with detected genes:",
      sum(matrix[all_genes].sum(axis=1) > 0) if all_genes else 0)
print("Genomes with zero detected genes:",
      sum(matrix[all_genes].sum(axis=1) == 0) if all_genes else len(matrix))
print("Missing values:", matrix.isna().sum().sum())
print("Output:", OUTPUT / "pataki_resfinder_gene_presence_matrix.csv")
