from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(".")
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

freq_path = BASE / "results/features/feature_frequency_by_phenotype.csv"
map_path = BASE / "results/features/deduplicated_feature_representative_mapping.csv"

freq = pd.read_csv(freq_path)
mapping = pd.read_csv(map_path)

required_freq = {
    "feature", "resistant_percent", "susceptible_percent"
}
required_map = {
    "feature", "source", "retained", "duplicate_group_size"
}

assert required_freq.issubset(freq.columns)
assert required_map.issubset(mapping.columns)
assert len(freq) == 596
assert len(mapping) == 596
assert freq["feature"].is_unique
assert mapping["feature"].is_unique

df = freq.merge(
    mapping[["feature", "source", "retained", "duplicate_group_size"]],
    on="feature",
    how="inner",
    validate="one_to_one"
)

assert len(df) == 596

df["difference"] = (
    df["resistant_percent"] - df["susceptible_percent"]
)

# Select three established primary QRDR markers.
qrdr_names = [
    "parC_p.S80I",
    "gyrA_p.S83L",
    "gyrA_p.D87N"
]

qrdr = df[df["feature"].isin(qrdr_names)].copy()
assert set(qrdr["feature"]) == set(qrdr_names)
assert qrdr["source"].eq("PointFinder").all()
assert qrdr["retained"].all()

# Select the eight highest-prevalence-difference retained
# acquired-gene features, without duplicate feature vectors.
genes = df[
    df["retained"].eq(True) &
    df["source"].isin(["CARD", "ResFinder"])
].copy()

genes = genes.sort_values(
    "difference", ascending=False
).head(8)

assert len(genes) == 8
assert genes["feature"].is_unique
assert genes["retained"].all()

# Preserve selected feature data for auditability.
selected = pd.concat([qrdr, genes], ignore_index=True)
selected.to_csv(
    OUT / "figure3_selected_feature_data.csv",
    index=False
)

# Plot two panels.
fig, axes = plt.subplots(
    1, 2, figsize=(16, 8),
    gridspec_kw={"width_ratios": [1, 1.35]}
)

panels = [
    (axes[0], qrdr, "Key QRDR mutations"),
    (axes[1], genes, "Selected acquired-gene features")
]

for ax, data, title in panels:
    data = data.sort_values("difference", ascending=True)
    y = np.arange(len(data))

    ax.barh(
        y - 0.18,
        data["resistant_percent"],
        height=0.34,
        label="Resistant",
        color="#B65353"
    )
    ax.barh(
        y + 0.18,
        data["susceptible_percent"],
        height=0.34,
        label="Susceptible",
        color="#4C83B6"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(data["feature"])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Feature prevalence (%)")
    ax.set_title(title, fontsize=13, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

axes[0].legend(loc="lower right", frameon=False)
axes[1].legend(loc="lower right", frameon=False)

fig.suptitle(
    "Genomic feature prevalence by ciprofloxacin phenotype",
    fontsize=16,
    y=0.98
)

fig.text(
    0.5, 0.015,
    "Prevalence is descriptive and does not establish causality. "
    "Acquired-gene markers may reflect resistance to other drug classes "
    "or population structure.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.055, 1, 0.94])

png = OUT / "figure3_feature_prevalence.png"
pdf = OUT / "figure3_feature_prevalence.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)

print("[SAVED]", png)
print("[SAVED]", pdf)
print("[SAVED]", OUT / "figure3_selected_feature_data.csv")
print("\nSelected features:")
print(selected[[
    "feature", "source", "resistant_percent",
    "susceptible_percent", "difference"
]].to_string(index=False))
print("\nFigure 3 generation completed.")
