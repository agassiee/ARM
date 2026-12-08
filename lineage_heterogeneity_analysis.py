import pandas as pd
import numpy as np
from statsmodels.stats.contingency_tables import StratifiedTable

MUTATIONS = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

def load_cohorts():
    bv = pd.read_csv(
        "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
    )
    bv = bv[
        bv["resistant_phenotype"].isin(["Resistant", "Susceptible"])
    ].copy()
    bv["outcome"] = (
        bv["resistant_phenotype"] == "Resistant"
    ).astype(int)
    bv["lineage"] = bv["lineage_group"].astype(str)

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
            validate="one_to_one"
        )
        .merge(
            mlst[["assembly_accession", "ST", "status"]],
            on="assembly_accession",
            validate="one_to_one"
        )
        .merge(
            features,
            on="assembly_accession",
            validate="one_to_one"
        )
    )

    pataki = pataki[
        (pataki["external_binary_eligible"].astype(str).str.lower() == "true") &
        pataki["phenotype"].isin(["Resistant", "Susceptible"]) &
        (pataki["status"] == "SUCCESS")
    ].copy()

    pataki["outcome"] = (
        pataki["phenotype"] == "Resistant"
    ).astype(int)
    pataki["lineage"] = pataki["ST"].astype(str)

    return {"BV-BRC": bv, "Pataki": pataki}


def analyze(name, df):
    summary = []
    detail = []

    for mutation in MUTATIONS:
        tables = []
        lineage_names = []

        for lineage, group in df.groupby("lineage"):
            if group["outcome"].nunique() != 2:
                continue

            r = group[group["outcome"] == 1][mutation]
            s = group[group["outcome"] == 0][mutation]

            # Rows: Resistant, Susceptible
            # Columns: Mutation present, absent
            table = np.array([
                [(r == 1).sum(), (r == 0).sum()],
                [(s == 1).sum(), (s == 0).sum()]
            ], dtype=int)

            tables.append(table)
            lineage_names.append(lineage)

            a, b = table[0]
            c, d = table[1]

            # Report finite OR only when all cells permit it.
            if b * c > 0:
                or_value = (a * d) / (b * c)
            elif a * d > 0 and b * c == 0:
                or_value = np.inf
            else:
                or_value = np.nan

            detail.append({
                "cohort": name,
                "mutation": mutation,
                "lineage": lineage,
                "resistant_mutation_present": int(a),
                "resistant_mutation_absent": int(b),
                "susceptible_mutation_present": int(c),
                "susceptible_mutation_absent": int(d),
                "lineage_odds_ratio": or_value,
                "lineage_isolates": int(table.sum())
            })

        if not tables:
            continue

        st = StratifiedTable(tables)
        bd = st.test_equal_odds()

        ci_low, ci_high = st.oddsratio_pooled_confint()

        # Classify lineage-specific direction using cross-products.
        positive = 0
        negative = 0
        tied = 0

        for t in tables:
            a, b = t[0]
            c, d = t[1]
            diff = a * d - b * c

            if diff > 0:
                positive += 1
            elif diff < 0:
                negative += 1
            else:
                tied += 1

        summary.append({
            "cohort": name,
            "mutation": mutation,
            "informative_lineages": len(tables),
            "informative_isolates": int(sum(t.sum() for t in tables)),
            "common_mh_OR": float(st.oddsratio_pooled),
            "common_OR_CI_lower": float(ci_low),
            "common_OR_CI_upper": float(ci_high),
            "breslow_day_statistic": float(bd.statistic),
            "breslow_day_p_value": float(bd.pvalue),
            "lineages_positive": positive,
            "lineages_negative": negative,
            "lineages_tied": tied
        })

    return pd.DataFrame(summary), pd.DataFrame(detail)


cohorts = load_cohorts()
all_summary = []
all_detail = []

for name, df in cohorts.items():
    print(f"\n{'=' * 65}\n{name}\n{'=' * 65}")

    summary, detail = analyze(name, df)

    all_summary.append(summary)
    all_detail.append(detail)

    for _, row in summary.iterrows():
        print(f"\n{row['mutation']}")
        print("Informative lineages:", row["informative_lineages"])
        print("Informative isolates:", row["informative_isolates"])
        print(f"Common MH OR: {row['common_mh_OR']:.4f}")
        print(
            "95% CI:",
            f"[{row['common_OR_CI_lower']:.4f}, "
            f"{row['common_OR_CI_upper']:.4f}]"
        )
        print(
            f"Breslow-Day: statistic={row['breslow_day_statistic']:.4f}, "
            f"p={row['breslow_day_p_value']:.6g}"
        )
        print(
            "Lineage directions:",
            f"positive={row['lineages_positive']},",
            f"negative={row['lineages_negative']},",
            f"tied={row['lineages_tied']}"
        )

summary_df = pd.concat(all_summary, ignore_index=True)
detail_df = pd.concat(all_detail, ignore_index=True)

summary_path = (
    "results/features/lineage_heterogeneity_summary.csv"
)
detail_path = (
    "results/features/lineage_specific_mutation_associations.csv"
)

summary_df.to_csv(summary_path, index=False)
detail_df.to_csv(detail_path, index=False)

print("\nSaved:")
print(summary_path)
print(detail_path)
