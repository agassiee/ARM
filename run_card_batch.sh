#!/bin/bash

INPUT_DIR="full_genomes"
OUTPUT_DIR="results/card"
LOG_DIR="results/logs"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

SUCCESS=0
FAILED=0
SKIPPED=0

for fasta in "$INPUT_DIR"/*.fna; do

    filename=$(basename "$fasta" .fna)
    output="$OUTPUT_DIR/${filename}_card.tsv"

    if [ -s "$output" ]; then
        ((SKIPPED++))
        continue
    fi

    if abricate --db card "$fasta" > "$output" 2>> "$LOG_DIR/card_errors.log"; then
        ((SUCCESS++))
    else
        rm -f "$output"
        echo "$filename" >> "$LOG_DIR/card_failed.txt"
        ((FAILED++))
    fi

    if (( (SUCCESS + FAILED) % 100 == 0 )); then
        echo "Processed: $((SUCCESS + FAILED)) | Success: $SUCCESS | Failed: $FAILED | Skipped: $SKIPPED"
    fi

done

echo "CARD screening completed."
echo "Success: $SUCCESS"
echo "Failed: $FAILED"
echo "Skipped: $SKIPPED"
