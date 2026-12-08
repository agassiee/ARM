import pandas as pd

phenotypes = pd.read_csv(
    "data/pataki/supplementary_meta_table.csv"
)

sequences = pd.read_csv(
    "data/pataki/meta.tsv",
    sep="\t"
)

print("Phenotype records:", len(phenotypes))
print("Sequence records:", len(sequences))

print("Unique phenotype aliases:",
      phenotypes["sample_alias"].nunique())

print("Unique sequence aliases:",
      sequences["sample_alias"].nunique())

merged = phenotypes.merge(
    sequences,
    on="sample_alias",
    how="left",
    indicator=True
)

print("\nMatching results:")
print(merged["_merge"].value_counts())

print("\nUnmatched samples:")
print(
    merged.loc[
        merged["_merge"] == "left_only",
        ["sample_alias", "sample_accession", "measurement"]
    ].to_string(index=False)
)

print("\nDuplicate sequence aliases:",
      sequences["sample_alias"].duplicated().sum())

merged.to_csv(
    "data/pataki/pataki_sample_sequence_audit.csv",
    index=False
)

print("\nAudit saved successfully.")
