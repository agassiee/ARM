import pandas as pd

BV_PATH = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
PATAKI_FEATURES = "data/pataki/features/pataki_integrated_features_provisional.csv"
PATAKI_LABELS = "data/pataki/pataki_binary_eligible_labels.csv"
PATAKI_MAPPING = "data/pataki/pataki_selected_assemblies.csv"
PATAKI_MLST = "data/pataki/mlst/mlst_results.csv"

mutations = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

bv = pd.read_csv(BV_PATH)
pf = pd.read_csv(PATAKI_FEATURES)
labels = pd.read_csv(PATAKI_LABELS)
mapping = pd.read_csv(PATAKI_MAPPING)
mlst = pd.read_csv(PATAKI_MLST)

print("BV-BRC")
print("Phenotype counts:")
print(bv["resistant_phenotype"].value_counts())
print("\nMutation availability:")
for m in mutations:
    print(m, m in bv.columns)

print("\nPATAKI")
print("Phenotype labels:")
print(labels["phenotype"].value_counts())
print("\nMutation availability:")
for m in mutations:
    print(m, m in pf.columns)

print("\nPataki feature key:")
print(pf.columns[0])

print("\nMapping sample:")
print(mapping.head(2).to_string(index=False))

print("\nMLST sample:")
print(mlst.head(2).to_string(index=False))

print("\nPataki label eligibility:")
print(labels["external_binary_eligible"].value_counts(dropna=False))
