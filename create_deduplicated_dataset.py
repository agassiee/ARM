import pandas as pd

INPUT = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
OUTPUT = "results/features/ecoli_ciprofloxacin_deduplicated_provisional.csv"

df = pd.read_csv(INPUT, dtype={"genome_id": str})

duplicates_to_remove = [
    "blaCTX-M-15_1",
    "tet(A)_6",
    "dfrA17_1",
    "FloR_4"
]

dedup = df.drop(columns=duplicates_to_remove)

dedup.to_csv(OUTPUT, index=False)

print("Original columns:", len(df.columns))
print("Deduplicated columns:", len(dedup.columns))
print("Removed columns:", len(duplicates_to_remove))
print("Remaining genomic features:", len(dedup.columns) - 7)
print("Genomes:", len(dedup))
print("Missing values:", dedup.isna().sum().sum())

print("\nSaved:", OUTPUT)
