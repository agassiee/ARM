# E. coli Ciprofloxacin Resistance Prediction

## Project Overview

An ML research project to investigate the prediction of
laboratory-confirmed ciprofloxacin resistance in
Escherichia coli using genomic features.

The project combines acquired antimicrobial resistance
gene screening with chromosomal mutation analysis.

## Dataset

- Total genomes: 7,931
- Resistant isolates: 2,378
- Susceptible isolates: 5,553
- Organism: Escherichia coli
- Antibiotic: Ciprofloxacin

## Technologies

- Python
- Pandas
- ABRicate
- CARD database
- BLAST+
- Snippy
- BCFtools
- Biopython
- Git

## Project Structure

```text
amr_project/
├── build_card_matrix.py
├── create_ml_dataset.py
├── download_genomes.py
├── run_card_batch.sh
├── requirements.txt
├── references/
├── full_genomes/
├── results/
└── README.md

## Current Progress

- Curated 7,931 genome phenotype records.
- Downloaded and validated genome FASTA files.
- Screened genomes using ABRicate with CARD.
- Generated a 305-feature gene presence matrix.
- Integrated genomic features with phenotype labels.
- Performed a two-isolate Snippy mutation-analysis pilot.

## Scientific Considerations

- Phenotype labels are based on laboratory evidence.
- MIC and zone diameter are separate measurement types.
- Duplicate-isolate groups must be considered during validation.
- Lineage-aware validation is required.
- Gene detection does not prove gene expression or resistance.
- The two-isolate pilot is for pipeline validation, not model training.

## Research Scope

For research and educational purposes only. Not a clinical diagnostic tool.

## Installation

Install dependencies using:

    pip install -r requirements.txt

## License

To be decided.
