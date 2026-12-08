import pandas as pd
from scipy.stats import fisher_exact

datasets = {
    "BV-BRC": (
        "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv",
        "resistant_phenotype"
    ),
    "Pataki": (
        "results/models/pataki_external_predictions_provisional.csv",
        "phenotype"
    )
}

mutations = [
    "parC_p.S80I",
    "gyrA_p.D87N",
    "gyrA_p.S83L"
]

for name, (path, target) in datasets.items():
    df = pd.read_csv(path)

    if name == "Pataki":
        features = pd.read_csv(
            "data/pataki/features/pataki_integrated_features_provisional.csv"
        )
        df = df.merge(
            features,
            on="assembly_accession",
            validate="one_to_one"
        )

    print(f"\n{name}")

    for mutation in mutations:
        resistant = df[target] == "Resistant"
        susceptible = df[target] == "Susceptible"
        present = df[mutation] == 1

        a = int((resistant & present).sum())
        b = int((resistant & ~present).sum())
        c = int((susceptible & present).sum())
        d = int((susceptible & ~present).sum())

        odds_ratio, p_value = fisher_exact([[a, b], [c, d]])

        print(
            f"{mutation}: OR={odds_ratio:.2f}, "
            f"p={p_value:.3e}, "
            f"R+={a}, R-={b}, S+={c}, S-={d}"
        )
