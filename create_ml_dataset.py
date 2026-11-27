
import pandas as pd
from pathlib import Path

FEATURE_FILE = Path(
    "results/features/card_gene_presence_matrix.csv"
)

LABEL_FILE = Path(
    "/mnt/c/Users/AGASTHYA CHERUKU/OneDrive/Desktop/ARM/data/processed/final_curated_labels.csv"
)

OUTPUT_DIR = Path("results/features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read IDs as strings
features = pd.read_csv(
    FEATURE_FILE,
    dtype={"genome_id": str}
)

labels = pd.read_csv(
    LABEL_FILE,
    dtype={"genome_id": str}
)

# Keep only required tracking and target columns
labels = labels[
    ["genome_id", "isolate_group_id", "resistant_phenotype"]
].copy()

# Validate unique genome IDs
assert features["genome_id"].is_unique
assert labels["genome_id"].is_unique

# Merge using exact genome IDs
dataset = features.merge(
    labels,
    on="genome_id",
    how="inner",
    validate="one_to_one"
)

# Validate phenotype labels
assert set(dataset["resistant_phenotype"]) == {
    "Resistant", "Susceptible"
}

# Save integrated dataset
output_file = OUTPUT_DIR / "ecoli_ciprofloxacin_ml_dataset.csv"
dataset.to_csv(output_file, index=False)

print("Integrated dataset created!")
print("Shape:", dataset.shape)
print("\nPhenotype distribution:")
print(dataset["resistant_phenotype"].value_counts())
print("\nOutput:", output_file)
