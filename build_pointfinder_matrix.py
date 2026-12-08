from pathlib import Path
import pandas as pd
import re

PROJECT = Path.home() / "amr_project"

MANIFEST = (
    PROJECT / "data/pataki/pataki_selected_assemblies.csv"
)

PF_DIR = PROJECT / "data/pataki/pointfinder"
LOG_FILE = PF_DIR / "pointfinder_log.csv"

OUT_DIR = PROJECT / "data/pataki/features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MATRIX_FILE = OUT_DIR / "pataki_pointfinder_mutation_presence.csv"
LONG_FILE = OUT_DIR / "pataki_pointfinder_mutations_long.csv"
SUMMARY_FILE = OUT_DIR / "pataki_pointfinder_summary.csv"
AUDIT_FILE = OUT_DIR / "pataki_pointfinder_audit.csv"


def normalize_column(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def find_column(columns, aliases):
    normalized = {
        normalize_column(col): col for col in columns
    }

    for alias in aliases:
        if normalize_column(alias) in normalized:
            return normalized[normalize_column(alias)]

    return None


def clean(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def valid_value(value):
    value = clean(value)

    if not value:
        return False

    ignored = {
        "-", "na", "n/a", "nan", "none",
        "no mutation", "no mutations",
        "no mutations found", "not found"
    }

    return value.lower() not in ignored


def safe_feature(value):
    value = re.sub(r"\s+", "", str(value))
    return value.replace("/", "_").replace("\\", "_")


print("Loading genome manifest...")

manifest = pd.read_csv(MANIFEST, dtype=str)

if "assembly_accession" not in manifest.columns:
    raise ValueError(
        "assembly_accession column missing from manifest"
    )

genomes = (
    manifest["assembly_accession"]
    .dropna()
    .str.strip()
    .drop_duplicates()
    .tolist()
)

print(f"Total unique genomes: {len(genomes)}")

if len(genomes) != 567:
    raise ValueError(
        f"Expected 567 genomes, found {len(genomes)}. "
        "Check the manifest before continuing."
    )


# Load PointFinder processing log

log_status = {}

if LOG_FILE.exists():
    log = pd.read_csv(LOG_FILE, dtype=str).fillna("")

    accession_col = find_column(
        log.columns,
        ["assembly_accession", "accession", "genome_id"]
    )

    status_col = find_column(
        log.columns,
        ["status", "result", "processing_status"]
    )

    if accession_col and status_col:
        for _, row in log.iterrows():
            log_status[clean(row[accession_col])] = (
                clean(row[status_col])
            )

print("Loaded PointFinder processing log.")


# Initialize all 567 genomes with zero mutations

mutation_records = []
audit_records = []
genome_features = {}

for index, accession in enumerate(genomes, start=1):

    print(f"[{index}/{len(genomes)}] {accession}")

    result_files = sorted(
        (PF_DIR / accession).rglob("*_blastn_results.tsv")
    )

    detected_features = set()
    files_processed = 0
    parsing_errors = []

    for result_file in result_files:

        try:
            df = pd.read_csv(
                result_file,
                sep="\t",
                dtype=str,
                keep_default_na=False
            )

            if df.empty:
                continue

            gene_col = find_column(
                df.columns,
                ["gene", "gene_name", "locus"]
            )

            mutation_col = find_column(
                df.columns,
                ["mutation", "variant", "substitution"]
            )

            nucleotide_col = find_column(
                df.columns,
                ["nucleotide_change", "nucleotide_mutation"]
            )

            amino_col = find_column(
                df.columns,
                ["amino_acid_change", "amino_acid_mutation"]
            )

            if not any([
                mutation_col,
                nucleotide_col,
                amino_col
            ]):
                parsing_errors.append(
                    f"Unrecognized mutation columns: "
                    f"{list(df.columns)}"
                )
                continue

            files_processed += 1

            for _, row in df.iterrows():

                gene = (
                    clean(row[gene_col])
                    if gene_col else ""
                )

                mutation = (
                    clean(row[mutation_col])
                    if mutation_col else ""
                )

                nucleotide = (
                    clean(row[nucleotide_col])
                    if nucleotide_col else ""
                )

                amino = (
                    clean(row[amino_col])
                    if amino_col else ""
                )

                details = [
                    value for value in
                    [mutation, nucleotide, amino]
                    if valid_value(value)
                ]

                if not details:
                    continue

                # Preserve the original mutation information.
                detail = " | ".join(dict.fromkeys(details))

                feature = (
                    f"{gene}_{detail}" if gene
                    else detail
                )

                feature = safe_feature(feature)

                detected_features.add(feature)

                record = {
                    "assembly_accession": accession,
                    "mutation_feature": feature,
                    "gene": gene,
                    "mutation": mutation,
                    "nucleotide_change": nucleotide,
                    "amino_acid_change": amino,
                    "source_file": str(result_file)
                }

                # Preserve every original result column.
                for col in df.columns:
                    record[f"original_{col}"] = clean(row[col])

                mutation_records.append(record)

        except Exception as error:
            parsing_errors.append(
                f"{result_file.name}: {error}"
            )

    genome_features[accession] = detected_features

    status = log_status.get(accession, "UNKNOWN")

    if parsing_errors:
        audit_status = "CHECK_PARSING"
    elif files_processed > 0 and detected_features:
        audit_status = "SUCCESS_WITH_REPORTED_MUTATIONS"
    elif files_processed > 0:
        audit_status = "SUCCESS_NO_REPORTED_MUTATIONS"
    elif status == "SUCCESS_NO_REPORTED_MUTATIONS":
        audit_status = "SUCCESS_NO_REPORTED_MUTATIONS"
    else:
        audit_status = "MISSING_OR_UNVERIFIED_OUTPUT"

    audit_records.append({
        "assembly_accession": accession,
        "pointfinder_log_status": status,
        "result_files_found": len(result_files),
        "result_files_processed": files_processed,
        "mutation_count": len(detected_features),
        "audit_status": audit_status,
        "errors": "; ".join(parsing_errors)
    })


# Build binary mutation presence/absence matrix

print("\nBuilding mutation matrix...")

all_features = sorted({
    feature
    for features in genome_features.values()
    for feature in features
})

matrix = pd.DataFrame(
    0,
    index=genomes,
    columns=all_features,
    dtype="int8"
)

matrix.index.name = "assembly_accession"

for accession, features in genome_features.items():
    for feature in features:
        matrix.at[accession, feature] = 1

matrix.to_csv(MATRIX_FILE)


# Save detailed mutation records

long_df = pd.DataFrame(mutation_records)

if long_df.empty:
    long_df = pd.DataFrame(columns=[
        "assembly_accession",
        "mutation_feature",
        "gene",
        "mutation",
        "nucleotide_change",
        "amino_acid_change",
        "source_file"
    ])

long_df.to_csv(LONG_FILE, index=False)


# Build per-genome summary

summary = pd.DataFrame({
    "assembly_accession": genomes,
    "total_detected_mutations": [
        len(genome_features[accession])
        for accession in genomes
    ]
})

summary.to_csv(SUMMARY_FILE, index=False)


# Save audit report

audit = pd.DataFrame(audit_records)
audit.to_csv(AUDIT_FILE, index=False)


# Final validation

print("\n========== FINAL VALIDATION ==========")

print("Expected genomes:", 567)
print("Matrix genomes:", len(matrix))
print("Mutation features:", len(all_features))
print("Long-table records:", len(long_df))

print("\nAudit status:")
print(audit["audit_status"].value_counts().to_string())

print("\nTotal positive genome-mutation entries:", int(matrix.sum().sum()))

print("\nMissing or unverified genomes:")
print(
    audit.loc[
        audit["audit_status"] == "MISSING_OR_UNVERIFIED_OUTPUT",
        "assembly_accession"
    ].tolist()
)

print("\nOutput files:")

for file in [
    MATRIX_FILE,
    LONG_FILE,
    SUMMARY_FILE,
    AUDIT_FILE
]:
    print(f"{file} | {file.stat().st_size:,} bytes")

print("\nPointFinder matrix generation finished.")
