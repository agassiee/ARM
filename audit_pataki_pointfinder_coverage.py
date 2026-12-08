from pathlib import Path
from Bio import SearchIO
import pandas as pd

ROOT = Path("data/pataki/pointfinder")
GENES = ["gyrA", "gyrB", "parC", "parE"]

rows = []

for folder in sorted(ROOT.iterdir()):
    if not folder.is_dir():
        continue

    row = {"assembly_accession": folder.name}

    for gene in GENES:
        xml = folder / "tmp" / f"out_{gene}.xml"
        best = None

        if xml.exists():
            for result in SearchIO.parse(str(xml), "blast-xml"):
                for hit in result.hits:
                    for hsp in hit.hsps:
                        coverage = (
                            hsp.hit_span / hit.seq_len * 100
                            if hit.seq_len else 0
                        )
                        identity = (
                            hsp.ident_num / hsp.aln_span * 100
                            if hsp.aln_span else 0
                        )
                        candidate = {
                            "coverage": coverage,
                            "identity": identity,
                            "reference_length": hit.seq_len,
                            "aligned_length": hsp.aln_span,
                        }
                        if best is None or coverage > best["coverage"]:
                            best = candidate

        row[f"{gene}_coverage"] = best["coverage"] if best else None
        row[f"{gene}_identity"] = best["identity"] if best else None
        row[f"{gene}_reference_length"] = best["reference_length"] if best else None
        row[f"{gene}_aligned_length"] = best["aligned_length"] if best else None

    rows.append(row)

df = pd.DataFrame(rows)
out = Path("data/pataki/features/pointfinder_gene_coverage_audit.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)

print("Assemblies audited:", len(df))

for gene in GENES:
    col = f"{gene}_coverage"
    print(f"\n{gene}")
    print("  Alignments found:", int(df[col].notna().sum()))
    print("  Coverage >= 95%:", int((df[col] >= 95).sum()))
    print("  Coverage 90-95%:", int(((df[col] >= 90) & (df[col] < 95)).sum()))
    print("  Coverage < 90%:", int((df[col] < 90).sum()))
    print("  No alignment:", int(df[col].isna().sum()))

print("\nSaved:", out)
