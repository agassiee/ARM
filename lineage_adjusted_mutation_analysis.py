import pandas as pd
import numpy as np
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

MUTATIONS = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

# ---------- Load BV-BRC ----------
bv = pd.read_csv(
    "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
)

bv = bv[
    bv["resistant_phenotype"].isin(["Resistant", "Susceptible"])
].copy()

bv["outcome"] = (
    bv["resistant_phenotype"] == "Resistant"
).astype(int)

# ---------- Load and join Pataki ----------
labels = pd.read_csv("data/pataki/pataki_binary_eligible_labels.csv")
mapping = pd.read_csv("data/pataki/pataki_selected_assemblies.csv")
mlst = pd.read_csv("data/pataki/mlst/mlst_results.csv")
features = pd.read_csv(
    "data/pataki/features/pataki_integrated_features_provisional.csv"
)

pataki = (
    labels.merge(
        mapping[["sample_accession", "assembly_accession"]],
        on="sample_accession",
        how="inner",
        validate="one_to_one"
    )
    .merge(
        mlst[["assembly_accession", "ST", "status"]],
        on="assembly_accession",
        how="inner",
        validate="one_to_one"
    )
    .merge(
        features,
        on="assembly_accession",
        how="inner",
        validate="one_to_one"
    )
)

pataki = pataki[
    (pataki["external_binary_eligible"].astype(str).str.lower() == "true") &
    (pataki["phenotype"].isin(["Resistant", "Susceptible"])) &
    (pataki["status"] == "SUCCESS")
].copy()

pataki["outcome"] = (
    pataki["phenotype"] == "Resistant"
).astype(int)

def run_cohort(name, df, lineage_col):
    results = []

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    for mutation in MUTATIONS:
        tables = []
        informative_isolates = 0
        informative_lineages = 0

        for lineage, group in df.groupby(lineage_col):
            # Require both resistant and susceptible isolates
            if group["outcome"].nunique() != 2:
                continue

            # Rows: Resistant, Susceptible
            # Columns: Mutation present, Mutation absent
            resistant = group[group["outcome"] == 1][mutation]
            susceptible = group[group["outcome"] == 0][mutation]

            table = np.array([
                [
                    int((resistant == 1).sum()),
                    int((resistant == 0).sum())
                ],
                [
                    int((susceptible == 1).sum()),
                    int((susceptible == 0).sum())
                ]
            ])

            tables.append(table)
            informative_isolates += len(group)
            informative_lineages += 1

        if not tables:
            print(f"\n{mutation}: No informative strata")
            continue

        st = StratifiedTable(tables)

        # Common Mantel-Haenszel odds ratio and confidence interval
        common_or = float(st.oddsratio_pooled)
        ci_low, ci_high = st.oddsratio_pooled_confint()

        # Conditional CMH test
        test = st.test_null_odds()

        results.append({
            "cohort": name,
            "mutation": mutation,
            "informative_lineages": informative_lineages,
            "informative_isolates": informative_isolates,
            "common_mh_odds_ratio": common_or,
            "ci_95_lower": float(ci_low),
            "ci_95_upper": float(ci_high),
            "cmh_p_value": float(test.pvalue)
        })

        print(f"\nMutation: {mutation}")
        print("Informative lineages:", informative_lineages)
        print("Informative isolates:", informative_isolates)
        print(f"Common MH OR: {common_or:.4f}")
        print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
        print(f"CMH p-value: {test.pvalue:.6g}")

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        result_df["adjusted_p_BH"] = multipletests(
            result_df["cmh_p_value"],
            method="fdr_bh"
        )[1]

    return result_df


bv_results = run_cohort("BV-BRC", bv, "lineage_group")
pataki_results = run_cohort("Pataki", pataki, "ST")

combined = pd.concat(
    [bv_results, pataki_results],
    ignore_index=True
)

output = "results/features/lineage_adjusted_mutation_associations.csv"
combined.to_csv(output, index=False)

print(f"\nSaved results to: {output}")
print("\nFinal results:")
print(combined.to_string(index=False))
