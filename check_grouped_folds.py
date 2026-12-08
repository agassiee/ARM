import pandas as pd
from sklearn.model_selection import GroupKFold

path = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"

df = pd.read_csv(path, dtype={"genome_id": str})

X = df.drop(columns=[
    "genome_id",
    "resistant_phenotype",
    "isolate_group_id",
    "mlst_scheme",
    "mlst_st",
    "mlst_status",
    "lineage_group",
    "grouping_method"
], errors="ignore")

y = df["resistant_phenotype"].map({
    "Susceptible": 0,
    "Resistant": 1
})

groups = df["lineage_group"]

cv = GroupKFold(n_splits=5)

print("FEATURES:", X.shape[1])
print("GENOMES:", len(df))
print("UNIQUE GROUPS:", groups.nunique())

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), 1
):
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    print(f"\nFOLD {fold}")
    print("Train genomes:", len(train_idx))
    print("Test genomes:", len(test_idx))
    print("Train resistant:", int(y.iloc[train_idx].sum()))
    print("Test resistant:", int(y.iloc[test_idx].sum()))
    print("Train susceptible:", int((y.iloc[train_idx] == 0).sum()))
    print("Test susceptible:", int((y.iloc[test_idx] == 0).sum()))
    print("Group overlap:", len(train_groups & test_groups))
