from pathlib import Path
from Bio import SearchIO
import pandas as pd

audit = pd.read_csv(
    "data/pataki/features/pointfinder_gene_coverage_audit.csv",
    dtype={"assembly_accession": str}
)

low = audit.loc[audit["gyrB_coverage"] < 95, "assembly_accession"]
root = Path("data/pataki/pointfinder")
reference_length = 2415

rows = []

for assembly in low:
    xml = root / assembly / "tmp" / "out_gyrB.xml"
    intervals = []
    identities = []

    for result in SearchIO.parse(str(xml), "blast-xml"):
        for hit in result.hits:
            for hsp in hit.hsps:
                intervals.append((hsp.hit_start, hsp.hit_end))
                identities.append(
                    hsp.ident_num / hsp.aln_span * 100
                    if hsp.aln_span else 0
                )

    covered = set()
    for start, end in intervals:
        covered.update(range(start, end))

    rows.append({
        "assembly_accession": assembly,
        "alignment_count": len(intervals),
        "combined_coverage_pct": len(covered) / reference_length * 100,
        "mean_alignment_identity_pct": (
            sum(identities) / len(identities) if identities else None
        ),
        "uncovered_reference_bp": reference_length - len(covered)
    })

df = pd.DataFrame(rows)
out = Path("data/pataki/features/gyrB_split_coverage_audit.csv")
df.to_csv(out, index=False)

print(df.to_string(index=False))
print("\nAssemblies with combined coverage >=95%:",
      int((df["combined_coverage_pct"] >= 95).sum()), "/", len(df))
print("Saved:", out)
