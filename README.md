# E. coli Ciprofloxacin Resistance Prediction

Research project exploring genomic prediction of laboratory-supported ciprofloxacin resistance in *Escherichia coli*. This is a research prototype, not a clinical diagnostic system.

## Research Scope

- Organism: *Escherichia coli*
- Antibiotic: Ciprofloxacin
- Prediction: Resistant / Susceptible classification
- Intermediate and indeterminate phenotypes are excluded from binary evaluation.
- Only laboratory-supported phenotype labels are used as targets.

## Cohorts

### BV-BRC Development Cohort

- Original records: 7,931 (2,378 Resistant; 5,553 Susceptible).
- Provisionally retained: 7,902 (2,372 Resistant; 5,530 Susceptible).
- The 29 proposed QC exclusions have not been approved as final exclusions.
- Five records were retained with QC flags.

### Pataki External Cohort

- 704 phenotype samples; 679 provisionally eligible for binary analysis.
- 559 eligible samples had assemblies available: 164 Resistant and 395 Susceptible.
- Assembly availability was phenotype-dependent and may introduce selection bias.
- The MIC breakpoint policy requires confirmation against the original laboratory standard. External results should therefore be interpreted as provisional.
- The Pataki cohort was not used for model tuning.

## Genomic Features

The primary representation contains 596 genomic features:

- 305 CARD features
- 262 ResFinder features
- 29 PointFinder features

PointFinder analysis covers *gyrA*, *gyrB*, *parC*, and *parE*. Detection of an acquired resistance gene does not establish its expression or causal role. Similarly, the absence of a reported mutation call does not establish the absence of genetic variation.

## Quality Control and Lineage

Achtman seven-locus MLST is used as a practical lineage proxy, not as a substitute for whole-genome relatedness. Connected components preserve lineage and known isolate-group relationships when constructing development and holdout partitions.

The QC register contains 34 specifically reviewed records; it is not a complete manual review of all 7,931 genomes.

## Models and Validation

The evaluated models are Logistic Regression, Random Forest, and a majority-class baseline. The primary representation uses 596 features; a 404-pattern representation was used for sensitivity analysis.

- Development partition: 6,522 genomes.
- Internal holdout: 1,380 genomes.
- Development evaluation: five-fold `StratifiedGroupKFold` using connected-component groups.
- The Pataki external cohort was not used for model tuning.

### External Evaluation

| Model | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.7585 | 0.5970 | 0.7050 | 0.5082 |
| Logistic Regression | 0.7585 | 0.5994 | 0.7820 | 0.5612 |

External performance is lower than internal holdout performance. Lineage-associated error patterns do not establish that a particular lineage causes the generalization gap.

## Biological Interpretation

Leading features include QRDR mutations in *gyrA* and *parC*, which are established ciprofloxacin-resistance mechanisms. Other acquired resistance features may relate to other antibiotic classes or population structure. Feature-importance and association analyses are exploratory and do not establish causation.

## Repository Contents and Data Availability

This repository contains source code, dependency information, documentation, and selected research figures. Large or locally generated research artifacts are intentionally **not** included:

- `/data/` — cohort files, genome assemblies, and local datasets.
- `/results/` — generated feature matrices, trained models, predictions, evaluation outputs, reports, validation assignments, and local environment records.
- `/mlst_tool/`, `/pointfinder/`, and `/pointfinder_db/` — local external tool installations and databases.

These paths are excluded by `.gitignore`. Cohort data and external databases must be obtained separately from their respective sources, subject to their terms of use. The local directory layout expected by the scripts must be recreated before running the pipeline. This repository does not currently provide a complete data-download-and-run workflow.

The `figures/` directory contains selected research figures. Final-model versions are used for the external lineage, confusion-matrix, and ROC-curve figures. Figure 8 feature importance is exploratory and based on the full cohort; it is not a held-out explanation and should not be interpreted causally.

## Installation

Python 3.12 is recommended for the pinned dependencies in `requirements.txt`.

### Windows (CMD)

Create a virtual environment:

```cmd
py -3.12 -m venv .venv
```

Activate it:

```cmd
.venv\Scripts\activate
```

Upgrade pip and install dependencies:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

Create a virtual environment:

```bash
python3.12 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Upgrade pip and install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

External bioinformatics tools and databases (including CARD, ResFinder, PointFinder, MLST, and CheckM2 where required) must be installed and configured separately. Their versions and historical provenance are not fully confirmed in this project snapshot.

The analysis scripts expect local input data and output directories that are not distributed in this repository. Inspect each script's inputs and configuration before execution. Some historical scripts may contain machine-specific paths and are not guaranteed to run unchanged on another system.

## Docker Setup

Docker provides a portable Python 3.12 environment for the project's supported genome-download workflow.

### Prerequisites

- Docker Desktop on Windows or Docker Engine with Docker Compose on Linux/macOS.
- Git.

### Clone the Repository

```bash
git clone https://github.com/agassiee/ARM.git
cd ARM
```

### Build the Docker Image

```bash
docker compose build
```

### Verify the Python Environment

```bash
docker compose run --rm amr python --version
```

Expected version: Python 3.12.x.

### Download Test Genomes

Create the test-genome directory.

**Windows CMD:**

```cmd
mkdir results\test_genomes
```

**Linux / macOS:**

```bash
mkdir -p results/test_genomes
```

Create a file named `genome_list.txt` inside `results/test_genomes/`. Add one BV-BRC genome ID per line.

Example:

```text
1328432.3
1328433.3
1328434.3
1438684.3
1438685.3
```

Run the portable downloader:

```bash
docker compose run --rm amr python download_genomes_portable.py --input /app/test_genomes/genome_list.txt --output /app/test_genomes/downloads
```

Downloaded FASTA files will be available on the host under:

```text
results/test_genomes/downloads/
```

### Docker Scope and Limitations

- Research datasets and generated results are not included in the Docker image.
- The Docker configuration provides a portable Python environment and supports the genome-download workflow.
- External bioinformatics tools and databases must be installed separately.
- Full end-to-end AMR model execution has not yet been validated in Docker.
- The Docker image does not automatically reproduce the complete research pipeline.

## Reproducibility Status

Python package versions are pinned in `requirements.txt`. However, a clean end-to-end reproduction from raw cohort inputs has not yet been completed for this release.

Local environment manifests and generated validation artifacts are stored under the ignored `results/` directory and are not part of this GitHub release.

## Limitations

- QC decisions remain provisional; 29 proposed exclusions have not been approved.
- External assembly availability may introduce phenotype-dependent selection bias.
- MIC breakpoint interpretation for the Pataki cohort requires confirmation against the original laboratory standard.
- Seven-locus MLST is not equivalent to whole-genome relatedness.
- Historical database and tool provenance is incomplete.
- Resistance-gene detection, mutation associations, and feature importance do not establish expression or causation.
- External performance does not establish clinical validity or suitability for patient-level decisions.

## Intended Use

Research and educational use only. Not intended for clinical diagnosis, treatment selection, or other medical decision-making.
## Docker Setup

This project provides a Docker-based Python environment to simplify dependency installation and genome-download workflows across Windows, Linux, and macOS.

### Prerequisites

- Docker Desktop (Windows/macOS) or Docker Engine with Docker Compose (Linux).
- Git.
- Internet connection for BV-BRC genome downloads.

### 1. Clone the repository

```bash
git clone https://github.com/agassiee/ARM.git
cd ARM
```

### 2. Build the Docker image

```bash
docker compose build
```

### 3. Prepare a genome ID list

Create the directory `results/test_genomes/` and place a text file containing one BV-BRC genome ID per line inside it.

Example: `results/test_genomes/genome_list.txt`

```text
1328432.3
1328433.3
1328434.3
```

### 4. Download genome sequences

Run:

```bash
docker compose run --rm amr python download_genomes_portable.py --input /app/test_genomes/genome_list.txt --output /app/test_genomes/downloads
```

The downloader retrieves genome sequences from BV-BRC and validates the generated FASTA files.

### 5. Access downloaded files

Downloaded FASTA files are saved on the host machine under:

```text
results/test_genomes/downloads/
```

The Docker Compose volume mount makes these files accessible outside the container.

### Docker Validation

The following have been tested:

- Docker image builds successfully.
- Python dependencies import successfully.
- Python source files pass syntax compilation.
- BV-BRC genome downloading works inside the container.
- Five test genomes were downloaded and validated successfully.

### Current Scope and Limitations

Docker currently provides a reproducible Python environment and a portable BV-BRC genome-download utility.

It does not yet provide a complete automated AMR prediction workflow. External bioinformatics tools, databases, cohort data, and other required research inputs must be obtained and configured separately.

Full end-to-end model reproduction has not yet been validated.
