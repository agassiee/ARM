from pathlib import Path
import pandas as pd

PROJECT = Path.home() / "amr_project"
RESULTS = PROJECT / "results" / "resfinder"
LABELS = PROJECT / "results" / "features" / "provisional_qc_curated_labels.csv"
OUTPUT = PROJECT / "results" / "features" / "resfinder_gene_presence_matrix.csv"

labels = pd.read_csv(LABELS, dtype={"genome_id": str})
genome_ids = labels["genome_id"].tolist()

gene_sets = {genome_id: set() for genome_id in genome_ids}

for file in sorted(RESULTS.glob("batch_*.tsv")):
    df = pd.read_csv(file, sep="\t", dtype=str)

    if df.empty:
        continue

    df["genome_id"] = (
        df["#FILE"]
        .str.rsplit("/", n=1)
        .str[-1]
        .str.replace(".fna", "", regex=False)
    )

    for genome_id, group in df.groupby("genome_id"):
        if genome_id in gene_sets:
            gene_sets[genome_id].update(group["GENE"].dropna())

all_genes = sorted({
    gene
    for genes in gene_sets.values()
    for gene in genes
})

matrix = pd.DataFrame(0, index=genome_ids, columns=all_genes, dtype="int8")
matrix.index.name = "genome_id"

for genome_id, genes in gene_sets.items():
    if genes:
        matrix.loc[genome_id, list(genes)] = 1

matrix.reset_index().to_csv(OUTPUT, index=False)

print("Genomes:", len(matrix))
print("Unique genome IDs:", matrix.index.nunique())
print("ResFinder gene features:", len(all_genes))
print("Matrix shape:", matrix.shape)
print("Missing values:", int(matrix.isna().sum().sum()))
print("Non-binary values:", int((~matrix.isin([0, 1])).sum().sum()))
print("Genomes with at least one detected gene:", sum(bool(x) for x in gene_sets.values()))
print("Saved:", OUTPUT)
