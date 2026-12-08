import pandas as pd

INPUT = "results/features/ecoli_ciprofloxacin_ml_ready_provisional.csv"
OUTPUT = "results/features/duplicate_gene_detection_audit.csv"

df = pd.read_csv(INPUT, dtype={"genome_id": str})

pairs = [
    ("CTX-M-15", "blaCTX-M-15_1"),
    ("tet(A)", "tet(A)_6"),
    ("dfrA17", "dfrA17_1"),
    ("floR", "FloR_4")
]

results = []

for card, resfinder in pairs:
    a = df[card]
    b = df[resfinder]

    results.append({
        "CARD_feature": card,
        "ResFinder_feature": resfinder,
        "CARD_positive": int(a.sum()),
        "ResFinder_positive": int(b.sum()),
        "Both_positive": int(((a == 1) & (b == 1)).sum()),
        "CARD_only": int(((a == 1) & (b == 0)).sum()),
        "ResFinder_only": int(((a == 0) & (b == 1)).sum()),
        "identical_patterns": bool((a == b).all())
    })

result = pd.DataFrame(results)
result.to_csv(OUTPUT, index=False)

print(result.to_string(index=False))
print("\nSaved:", OUTPUT)
