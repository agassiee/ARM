from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path.cwd()
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Load and verify source data
# ------------------------------------------------------------

qc = pd.read_csv(
    ROOT / "results/features/qc_decision_register.csv",
    dtype={"genome_id": str}
)

bv = pd.read_csv(
    ROOT / "results/features/provisional_qc_curated_labels.csv",
    dtype={"genome_id": str}
)

pataki = pd.read_csv(
    ROOT / "data/pataki/pataki_phenotype_audit.csv",
    dtype={"sample_accession": str}
)

eligible = pd.read_csv(
    ROOT / "data/pataki/pataki_binary_eligible_labels.csv",
    dtype={"sample_accession": str}
)

assemblies = pd.read_csv(
    ROOT / "data/pataki/pataki_selected_assemblies.csv",
    dtype={"sample_accession": str}
)

# BV-BRC counts
assert len(bv) == 7902
assert bv["genome_id"].nunique() == 7902
assert len(qc) == 34

qc_counts = qc["qc_decision"].value_counts().to_dict()
assert qc_counts == {
    "PROPOSED_EXCLUDE": 29,
    "RETAIN_WITH_FLAG": 5
}

bv_counts = bv["resistant_phenotype"].value_counts().to_dict()
assert bv_counts == {"Susceptible": 5530, "Resistant": 2372}

# Pataki counts
assert len(pataki) == 704
assert len(eligible) == 679
assert len(assemblies) == 567

eligible_counts = eligible["phenotype"].value_counts().to_dict()
assert eligible_counts == {"Susceptible": 451, "Resistant": 228}

eligible_ids = set(eligible["sample_accession"])
assembly_ids = set(assemblies["sample_accession"])

eligible_assembled = len(eligible_ids & assembly_ids)
eligible_missing = len(eligible_ids - assembly_ids)
ineligible_assembled = len(assembly_ids - eligible_ids)

assert eligible_assembled == 559
assert eligible_missing == 120
assert ineligible_assembled == 8

# ------------------------------------------------------------
# Visual helpers
# ------------------------------------------------------------

def box(ax, x, y, w, h, title, subtitle="", face="#F3F5F7",
        edge="#344054", title_size=10):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.2,
        edgecolor=edge,
        facecolor=face
    )
    ax.add_patch(patch)

    ax.text(
        x + w/2, y + h*0.64, title,
        ha="center", va="center",
        fontsize=title_size, fontweight="bold",
        color="#172B4D", wrap=True
    )

    if subtitle:
        ax.text(
            x + w/2, y + h*0.29, subtitle,
            ha="center", va="center",
            fontsize=8.2, color="#344054",
            wrap=True
        )


def arrow(ax, x1, y1, x2, y2, color="#667085"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.35,
        color=color
    ))


def save_figure(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] figures/{name}.png")
    print(f"[SAVED] figures/{name}.pdf")


# ------------------------------------------------------------
# FIGURE 1: Research workflow
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(16, 8))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ax.text(
    0.5, 0.96,
    "Research workflow: genomic prediction of ciprofloxacin phenotype",
    ha="center", va="center",
    fontsize=16, fontweight="bold", color="#172B4D"
)

# BV-BRC pipeline
ax.text(
    0.04, 0.84, "DEVELOPMENT COHORT",
    fontsize=10, fontweight="bold", color="#175CD3"
)

box(ax, 0.04, 0.64, 0.15, 0.15,
    "BV-BRC genomes",
    "7,931 original records",
    face="#EAF2FF")

box(ax, 0.25, 0.64, 0.17, 0.15,
    "QC curation",
    "29 proposed exclusions\n5 retained with flags",
    face="#FFF4E5")

box(ax, 0.48, 0.64, 0.17, 0.15,
    "Retained cohort",
    "7,902 genomes\n2,372 R | 5,530 S",
    face="#E8F5E9")

box(ax, 0.71, 0.64, 0.24, 0.15,
    "Genomic feature extraction",
    "CARD + ResFinder + PointFinder\n596 primary features",
    face="#EAF2FF")

arrow(ax, 0.19, 0.715, 0.25, 0.715)
arrow(ax, 0.42, 0.715, 0.48, 0.715)
arrow(ax, 0.65, 0.715, 0.71, 0.715)

# Validation
ax.text(
    0.04, 0.53, "MODEL DEVELOPMENT AND INTERNAL VALIDATION",
    fontsize=10, fontweight="bold", color="#175CD3"
)

box(ax, 0.17, 0.34, 0.25, 0.14,
    "Development partition",
    "6,522 genomes\n5-fold stratified grouped CV",
    face="#EAF2FF")

box(ax, 0.58, 0.34, 0.25, 0.14,
    "Internal holdout",
    "1,380 genomes\nOne-time evaluation",
    face="#E8F5E9")

arrow(ax, 0.79, 0.64, 0.30, 0.49)
arrow(ax, 0.79, 0.64, 0.70, 0.49)

# External validation branch
ax.text(
    0.04, 0.25, "EXTERNAL EVALUATION",
    fontsize=10, fontweight="bold", color="#B54708"
)

box(ax, 0.17, 0.06, 0.25, 0.13,
    "Pataki et al. (2020)",
    "704 phenotype records\n679 binary-eligible labels",
    face="#FFF4E5")

box(ax, 0.58, 0.06, 0.25, 0.13,
    "Assembled eligible subset",
    "559 genomes\nFrozen external evaluation",
    face="#FFF4E5")

arrow(ax, 0.42, 0.125, 0.58, 0.125)

ax.text(
    0.94, 0.125,
    "External cohort\nnot used for training",
    ha="right", va="center",
    fontsize=8, color="#B54708"
)

ax.text(
    0.5, 0.015,
    "Research prototype; not a clinical diagnostic. QC exclusions remain proposed.",
    ha="center", fontsize=8, color="#667085"
)

save_figure(fig, "figure1_research_workflow_verified")


# ------------------------------------------------------------
# FIGURE 2: Cohort and QC flow
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(15, 8))
fig.suptitle(
    "Cohort composition and quality-control flow",
    fontsize=16, fontweight="bold", color="#172B4D"
)

# BV-BRC panel
ax = axes[0]
ax.set_title("A. BV-BRC development cohort", fontsize=12, fontweight="bold")
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

box(ax, 0.18, 0.82, 0.64, 0.11,
    "Original cohort: 7,931 genomes",
    "Laboratory ciprofloxacin phenotypes",
    face="#EAF2FF")

box(ax, 0.03, 0.56, 0.42, 0.15,
    "29 proposed exclusions",
    "23 susceptible | 6 resistant",
    face="#FEE4E2", edge="#B42318")

box(ax, 0.55, 0.56, 0.42, 0.15,
    "7,902 retained genomes",
    "5,530 susceptible | 2,372 resistant",
    face="#E8F5E9", edge="#027A48")

arrow(ax, 0.42, 0.82, 0.25, 0.72)
arrow(ax, 0.58, 0.82, 0.76, 0.72)

box(ax, 0.55, 0.30, 0.42, 0.13,
    "Retained cohort QC flags",
    "5 retained with flags",
    face="#FFF4E5", edge="#B54708")

arrow(ax, 0.76, 0.56, 0.76, 0.44)

ax.text(
    0.5, 0.15,
    "The 5 flagged genomes are included in the 7,902 retained genomes.\n"
    "The 29 exclusions are proposed, not finalized.",
    ha="center", va="center", fontsize=9, color="#344054"
)

# Pataki panel
ax = axes[1]
ax.set_title("B. Pataki external cohort", fontsize=12, fontweight="bold")
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

box(ax, 0.18, 0.82, 0.64, 0.11,
    "704 phenotype records",
    "451 S | 228 R | 19 I | 6 indeterminate",
    face="#EAF2FF")

box(ax, 0.03, 0.56, 0.42, 0.15,
    "25 not binary-eligible",
    "19 intermediate | 6 indeterminate",
    face="#FEE4E2", edge="#B42318")

box(ax, 0.55, 0.56, 0.42, 0.15,
    "679 binary-eligible",
    "451 susceptible | 228 resistant",
    face="#E8F5E9", edge="#027A48")

arrow(ax, 0.42, 0.82, 0.25, 0.72)
arrow(ax, 0.58, 0.82, 0.76, 0.72)

box(ax, 0.03, 0.29, 0.42, 0.15,
    "120 eligible samples",
    "No assembly available",
    face="#FFF4E5", edge="#B54708")

box(ax, 0.55, 0.29, 0.42, 0.15,
    "559 eligible samples",
    "Assembly available; external evaluation",
    face="#E8F5E9", edge="#027A48")

arrow(ax, 0.65, 0.56, 0.25, 0.45)
arrow(ax, 0.82, 0.56, 0.76, 0.45)

ax.text(
    0.5, 0.13,
    "567 assemblies were available overall: 559 eligible and 8 ineligible.\n"
    "Assembly availability was phenotype-dependent.",
    ha="center", va="center", fontsize=9, color="#344054"
)

fig.tight_layout(rect=[0, 0.02, 1, 0.94])
save_figure(fig, "figure2_cohort_qc_flow_verified")

print("\nBoth figures generated from verified source data.")
