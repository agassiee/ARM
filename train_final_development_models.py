from pathlib import Path
import json
import hashlib
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

PRIMARY_PATH = (
    ROOT / "results/features/"
    "ecoli_ciprofloxacin_ml_ready_provisional.csv"
)

SENSITIVITY_PATH = (
    ROOT / "results/features/"
    "ecoli_ciprofloxacin_deduplicated_sensitivity.csv"
)

ASSIGNMENT_PATH = (
    ROOT / "results/validation/"
    "final_validation_assignment_stratified_groupkfold_seed42.csv"
)

CARD_PATH = (
    ROOT / "results/features/card_gene_presence_matrix.csv"
)

RESFINDER_PATH = (
    ROOT / "results/features/resfinder_gene_presence_matrix.csv"
)

POINTFINDER_PATH = (
    ROOT / "results/features/pointfinder_mutation_presence_matrix.csv"
)

OUTPUT_DIR = ROOT / "results/models/final_development_models"

RANDOM_STATE = 42


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    return pd.read_csv(path, dtype={"genome_id": str})


def validate_binary_features(df, features, name):
    if not features:
        raise ValueError(f"{name}: no features selected")

    missing = [c for c in features if c not in df.columns]

    if missing:
        raise ValueError(f"{name}: missing features: {missing[:10]}")

    values = df[features]

    if values.isna().any().any():
        raise ValueError(f"{name}: missing feature values detected")

    invalid = set(pd.unique(values.to_numpy().ravel())) - {0, 1, 0.0, 1.0}

    if invalid:
        raise ValueError(
            f"{name}: non-binary feature values detected: {invalid}"
        )


def build_models():
    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ])

    forest = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2
    )

    return {
        "Logistic_Regression": logistic,
        "Random_Forest": forest
    }


# ============================================================
# LOAD INPUTS
# ============================================================

print("\n[1/7] Loading datasets and validation assignment...")

primary = load_csv(PRIMARY_PATH)
sensitivity = load_csv(SENSITIVITY_PATH)
assignment = load_csv(ASSIGNMENT_PATH)

card = pd.read_csv(CARD_PATH, dtype={"genome_id": str})
resfinder = pd.read_csv(RESFINDER_PATH, dtype={"genome_id": str})
pointfinder = pd.read_csv(POINTFINDER_PATH, dtype={"genome_id": str})


# ============================================================
# VALIDATE IDENTIFIERS AND PARTITIONS
# ============================================================

print("\n[2/7] Validating genome identifiers and partitions...")

for name, frame in [
    ("Primary", primary),
    ("Sensitivity", sensitivity),
    ("Assignment", assignment)
]:
    if frame["genome_id"].isna().any():
        raise ValueError(f"{name}: missing genome IDs")

    if frame["genome_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate genome IDs")

    frame["genome_id"] = frame["genome_id"].astype(str)

if set(primary["genome_id"]) != set(assignment["genome_id"]):
    raise ValueError("Primary dataset and assignment genome IDs differ")

if set(sensitivity["genome_id"]) != set(assignment["genome_id"]):
    raise ValueError("Sensitivity dataset and assignment genome IDs differ")

if set(assignment["partition"]) != {"development", "holdout"}:
    raise ValueError("Unexpected partition labels")

development_ids = set(
    assignment.loc[
        assignment["partition"] == "development", "genome_id"
    ]
)

holdout_ids = set(
    assignment.loc[
        assignment["partition"] == "holdout", "genome_id"
    ]
)

if development_ids & holdout_ids:
    raise ValueError("Development/holdout overlap detected")

if len(development_ids) != 6522:
    raise ValueError(
        f"Expected 6,522 development genomes, got {len(development_ids)}"
    )

if len(holdout_ids) != 1380:
    raise ValueError(
        f"Expected 1,380 holdout genomes, got {len(holdout_ids)}"
    )

print("Development genomes:", len(development_ids))
print("Holdout genomes:", len(holdout_ids))
print("Identifier checks passed.")


# ============================================================
# BUILD FEATURE LISTS FROM ORIGINAL SOURCE MATRICES
# ============================================================

print("\n[3/7] Building feature lists...")

source_features = []

for frame in [card, resfinder, pointfinder]:
    if "genome_id" not in frame.columns:
        raise ValueError("A source feature matrix lacks genome_id")

    source_features.extend(
        [column for column in frame.columns if column != "genome_id"]
    )

if len(source_features) != 596:
    raise ValueError(
        f"Expected 596 original features, found {len(source_features)}"
    )

if len(set(source_features)) != 596:
    raise ValueError("Feature names overlap between source matrices")

primary_features = source_features

sensitivity_features = [
    feature for feature in primary_features
    if feature in sensitivity.columns
]

if len(sensitivity_features) != 404:
    raise ValueError(
        "Expected 404 sensitivity features, "
        f"found {len(sensitivity_features)}"
    )

validate_binary_features(
    primary, primary_features, "Primary dataset"
)

validate_binary_features(
    sensitivity, sensitivity_features, "Sensitivity dataset"
)

print("Primary features:", len(primary_features))
print("Sensitivity features:", len(sensitivity_features))


# ============================================================
# PREPARE DEVELOPMENT DATA ONLY
# ============================================================

print("\n[4/7] Preparing development data...")

assignment_dev = assignment[
    assignment["partition"] == "development"
][["genome_id"]].copy()

primary_dev = assignment_dev.merge(
    primary[["genome_id", "resistant_phenotype"] + primary_features],
    on="genome_id",
    how="left",
    validate="one_to_one"
)

sensitivity_dev = assignment_dev.merge(
    sensitivity[["genome_id", "resistant_phenotype"] + sensitivity_features],
    on="genome_id",
    how="left",
    validate="one_to_one"
)

for name, frame in [
    ("Primary development", primary_dev),
    ("Sensitivity development", sensitivity_dev)
]:
    if len(frame) != 6522:
        raise ValueError(f"{name}: incorrect row count")

    if frame["resistant_phenotype"].isna().any():
        raise ValueError(f"{name}: missing phenotype labels")

    if set(frame["resistant_phenotype"].unique()) != {
        "Resistant", "Susceptible"
    }:
        raise ValueError(f"{name}: unexpected phenotype labels")

    if frame["genome_id"].duplicated().any():
        raise ValueError(f"{name}: duplicate genome IDs")

    if frame[["resistant_phenotype"]].isna().any().any():
        raise ValueError(f"{name}: missing labels")

    if frame["genome_id"].isin(holdout_ids).any():
        raise ValueError(f"{name}: holdout genome detected")

y_primary = (
    primary_dev["resistant_phenotype"]
    .map({"Susceptible": 0, "Resistant": 1})
    .to_numpy()
)

y_sensitivity = (
    sensitivity_dev["resistant_phenotype"]
    .map({"Susceptible": 0, "Resistant": 1})
    .to_numpy()
)

if not np.array_equal(y_primary, y_sensitivity):
    raise ValueError("Primary and sensitivity labels do not match")

print("Development labels:")
print(pd.Series(y_primary).value_counts().sort_index().to_dict())


# ============================================================
# TRAIN FOUR FINAL MODELS
# ============================================================

print("\n[5/7] Training final development models...")

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

datasets = {
    "Primary_596": (primary_dev, primary_features, y_primary),
    "Sensitivity_404": (
        sensitivity_dev,
        sensitivity_features,
        y_sensitivity
    )
}

model_records = []

for dataset_name, (frame, features, y) in datasets.items():

    X = frame[features]

    for model_name, model in build_models().items():

        print(f"\nTraining {dataset_name} / {model_name}...")

        model.fit(X, y)

        model_filename = f"{dataset_name}_{model_name}.joblib"
        model_path = OUTPUT_DIR / model_filename

        joblib.dump(model, model_path)

        record = {
            "dataset": dataset_name,
            "model": model_name,
            "filename": model_filename,
            "training_genomes": len(frame),
            "feature_count": len(features),
            "random_state": RANDOM_STATE,
            "training_partition": "development_only",
            "holdout_used_for_training": False,
            "sha256": sha256_file(model_path)
        }

        model_records.append(record)

        print("Saved:", model_path)


# ============================================================
# SAVE REPRODUCIBILITY METADATA
# ============================================================

print("\n[6/7] Saving model metadata...")

metadata = {
    "project": "E. coli ciprofloxacin phenotype prediction",
    "purpose": "Research prototype; not for clinical diagnosis",
    "training_partition": "development",
    "development_genomes": len(development_ids),
    "holdout_genomes": len(holdout_ids),
    "holdout_used_for_training": False,
    "external_pataki_used_for_training": False,
    "primary_feature_count": len(primary_features),
    "sensitivity_feature_count": len(sensitivity_features),
    "label_encoding": {
        "Susceptible": 0,
        "Resistant": 1
    },
    "random_state": RANDOM_STATE,
    "models": model_records,
    "input_sha256": {
        "primary_dataset": sha256_file(PRIMARY_PATH),
        "sensitivity_dataset": sha256_file(SENSITIVITY_PATH),
        "validation_assignment": sha256_file(ASSIGNMENT_PATH)
    }
}

with open(OUTPUT_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)


# ============================================================
# FINAL CHECKS
# ============================================================

print("\n[7/7] Verifying saved model artifacts...")

saved_models = list(OUTPUT_DIR.glob("*.joblib"))

if len(saved_models) != 4:
    raise RuntimeError(
        f"Expected 4 saved models, found {len(saved_models)}"
    )

for path in saved_models:
    loaded = joblib.load(path)
    if not hasattr(loaded, "predict"):
        raise RuntimeError(f"Invalid model artifact: {path}")

print("\n============================================")
print("FINAL DEVELOPMENT MODEL TRAINING COMPLETE")
print("============================================")
print("Models saved:", len(saved_models))
print("Development genomes:", len(development_ids))
print("Holdout genomes untouched:", len(holdout_ids))
print("Output directory:", OUTPUT_DIR)
print("\nSaved files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    print(" -", path.name)

print("\nNo holdout evaluation was performed.")
print("No Pataki data was used.")
