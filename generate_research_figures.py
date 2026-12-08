from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# Consistent publication-friendly formatting
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 10,
    "figure.titlesize": 15,
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("[SAVED]", OUT / name)

def read_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)

# ---------------------------------------------------------
# FIGURE 1 — Research workflow
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

steps = [
    (0.3, 3.0, 2.0, 1.0, "BV-BRC cohort\n7,902 E. coli genomes"),
    (2.7, 3.0, 2.0, 1.0, "Genomic features\nCARD • ResFinder • PointFinder"),
    (5.1, 3.0, 2.0, 1.0, "Feature integration\n596 genomic features"),
    (7.5, 3.0, 2.0, 1.0, "Model evaluation\nLineage-grouped 5-fold CV"),
    (9.9, 3.0, 1.8, 1.0, "External cohort\nPataki • 559 isolates"),
]

for x, y, w, h, label in steps:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08",
        linewidth=1.4,
        edgecolor="#315A7D",
        facecolor="#EAF2F8"
    )
    ax.add_patch(patch)
    ax.text(x+w/2, y+h/2, label, ha="center", va="center", wrap=True)

for i in range(len(steps)-1):
    x1 = steps[i][0] + steps[i][2]
    x2 = steps[i+1][0]
    ax.add_patch(FancyArrowPatch(
        (x1+0.04, 3.5), (x2-0.04, 3.5),
        arrowstyle="->", mutation_scale=14,
        linewidth=1.3, color="#555555"
    ))

ax.text(6, 1.8,
        "Biological interpretation and lineage analysis\n"
        "QRDR mutations • acquired resistance genes • ST131 subgroup assessment",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.5", fc="#F4F1E8", ec="#9A8555"))
ax.add_patch(FancyArrowPatch((10.8, 2.9), (7.0, 2.25),
                             connectionstyle="arc3,rad=-0.15",
                             arrowstyle="->", mutation_scale=14,
                             color="#555555"))
ax.set_title("Genomic prediction of ciprofloxacin resistance in E. coli")
save(fig, "figure1_research_workflow.png")

# ---------------------------------------------------------
# FIGURE 2 — Cohort phenotype composition
# ---------------------------------------------------------
bv = read_csv("results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv")
pataki = read_csv("results/models/pataki_external_predictions_provisional.csv")

def phenotype_counts(df, col):
    s = df[col].astype(str).str.strip().str.lower()
    return {
        "Susceptible": int((s == "susceptible").sum()),
        "Resistant": int((s == "resistant").sum())
    }

bv_counts = phenotype_counts(bv, "resistant_phenotype")
pataki_counts = phenotype_counts(pataki, "phenotype")

labels = ["BV-BRC\ntraining cohort", "Pataki\nexternal cohort"]
sus = [bv_counts["Susceptible"], pataki_counts["Susceptible"]]
res = [bv_counts["Resistant"], pataki_counts["Resistant"]]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(2)
ax.bar(x, sus, label="Susceptible")
ax.bar(x, res, bottom=sus, label="Resistant")
for i in range(2):
    ax.text(i, sus[i]/2, f"S: {sus[i]:,}", ha="center", va="center")
    ax.text(i, sus[i]+res[i]/2, f"R: {res[i]:,}", ha="center", va="center")
ax.set_xticks(x, labels)
ax.set_ylabel("Number of isolates")
ax.set_title("Phenotype composition of the study cohorts")
ax.legend()
save(fig, "figure2_cohort_phenotype_composition.png")

# ---------------------------------------------------------
# FIGURE 3 — Internal versus external performance
cv = read_csv("results/models/grouped_cv_summary.csv")
model_col = cv.columns[0]

cv[model_col] = cv[model_col].astype(str)
cv = cv[cv[model_col].isin(
    ["Logistic_Regression", "Random_Forest"]
)].copy()

external = read_csv("results/models/pataki_external_metrics_provisional.csv")

metrics = ["accuracy", "f1", "roc_auc"]
metric_labels = ["Accuracy", "F1-score", "ROC-AUC"]

models = ["Logistic_Regression", "Random_Forest"]
short_names = ["LR", "RF"]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
width = 0.34
positions = np.arange(2)

for ax, metric, label in zip(axes, metrics, metric_labels):
    internal_means = []
    internal_stds = []
    external_vals = []

    for model in models:
        row = cv[cv[model_col] == model].iloc[0]
        erow = external[external["model"] == model].iloc[0]

        internal_means.append(float(row[metric]))
        internal_stds.append(float(row[metric + ".1"]))
        external_vals.append(float(erow[metric]))

    bars_internal = ax.bar(
        positions - width/2,
        internal_means,
        width,
        yerr=internal_stds,
        capsize=5,
        label="Grouped CV (mean ± SD)"
    )

    bars_external = ax.bar(
        positions + width/2,
        external_vals,
        width,
        label="Pataki external (n=559)"
    )

    for bar, mean, std in zip(
        bars_internal, internal_means, internal_stds
    ):
        ax.annotate(
            f"{mean:.3f} ± {std:.3f}",
            (bar.get_x() + bar.get_width()/2, bar.get_height()),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            rotation=0
        )

    for bar, value in zip(bars_external, external_vals):
        ax.annotate(
            f"{value:.3f}",
            (bar.get_x() + bar.get_width()/2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

    ax.set_xticks(positions, short_names)
    ax.set_ylim(0, 1.18)
    ax.set_title(label)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)

# Remove any individual subplot legends; keep one shared legend only.
for ax in axes:
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()

fig.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 0.94),
    ncol=2,
    fontsize=9,
    frameon=False
)
fig.suptitle(
    "Internal lineage-grouped CV versus Pataki external evaluation",
    y=1.02
)
fig.tight_layout(rect=[0, 0, 1, 0.86])

save(fig, "figure3_internal_vs_external_performance.png")

# FIGURE 4 — Lineage-adjusted QRDR mutation associations
assoc = read_csv("results/features/lineage_adjusted_mutation_associations.csv")

required = [
    "cohort", "mutation", "common_mh_odds_ratio",
    "ci_95_lower", "ci_95_upper", "adjusted_p_BH"
]
missing = [c for c in required if c not in assoc.columns]
if missing:
    raise ValueError(f"Missing expected association columns: {missing}")

plot = assoc[required].copy()

for col in ["common_mh_odds_ratio", "ci_95_lower", "ci_95_upper", "adjusted_p_BH"]:
    plot[col] = pd.to_numeric(plot[col], errors="coerce")

plot = plot.dropna(subset=[
    "common_mh_odds_ratio", "ci_95_lower", "ci_95_upper"
])
plot = plot[
    (plot["common_mh_odds_ratio"] > 0) &
    (plot["ci_95_lower"] > 0) &
    (plot["ci_95_upper"] > 0)
].copy()

cohort_order = ["BV-BRC", "Pataki"]
mutation_order = ["parC_p.S80I", "gyrA_p.D87N", "gyrA_p.S83L"]

plot["cohort"] = pd.Categorical(
    plot["cohort"], categories=cohort_order, ordered=True
)
plot["mutation"] = pd.Categorical(
    plot["mutation"], categories=mutation_order, ordered=True
)
plot = plot.sort_values(["mutation", "cohort"]).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, 6))

colors = {
    "BV-BRC": "tab:blue",
    "Pataki": "tab:orange"
}

for y, row in plot.iterrows():
    odds_ratio = row["common_mh_odds_ratio"]
    lower = row["ci_95_lower"]
    upper = row["ci_95_upper"]
    cohort = str(row["cohort"])

    ax.errorbar(
        odds_ratio, y,
        xerr=[[odds_ratio - lower], [upper - odds_ratio]],
        fmt="o",
        color=colors[cohort],
        capsize=4,
        markersize=7,
        linewidth=1.8,
        label=cohort if cohort not in ax.get_legend_handles_labels()[1] else None
    )

    q = row["adjusted_p_BH"]
    q_text = ("BH q<0.001" if pd.notna(q) and q < 0.001 else f"BH q={q:.3f}" if pd.notna(q) else "BH q=NA")
    ax.annotate(
        q_text,
        (upper, y),
        xytext=(5, 0),
        textcoords="offset points",
        va="center",
        fontsize=8
    )

labels = [
    f"{row['mutation']} — {row['cohort']}"
    for _, row in plot.iterrows()
]
ax.set_yticks(range(len(plot)))
ax.set_yticklabels(labels)

ax.axvline(1, color="black", linestyle="--", linewidth=1.2,
           label="No association (OR = 1)")

ax.set_xscale("log")
ax.set_xlabel("Lineage-adjusted common odds ratio (95% CI, log scale)")
ax.set_title("Lineage-adjusted QRDR mutation associations")
ax.grid(axis="x", which="both", alpha=0.25)
ax.legend()
fig.tight_layout()

save(fig, "figure4_lineage_adjusted_mutation_associations.png")

# FIGURE 5 — External performance by lineage group
# ---------------------------------------------------------
lineage = read_csv("results/models/external_lineage_performance.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

for ax, metric, label in zip(axes, ["accuracy", "recall"], ["Accuracy", "Resistant-class recall"]):
    pivot = lineage.pivot(index="lineage_group", columns="model", values=metric)
    pivot.plot(kind="bar", ax=ax)
    ax.set_title(label)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle("Pataki external performance by lineage group")
save(fig, "figure5_external_lineage_performance.png")

print("\nAll figure-generation steps completed.")
