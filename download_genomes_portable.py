
import argparse
import requests
from pathlib import Path
from Bio import SeqIO
from io import StringIO

API_URL = "https://www.bv-brc.org/api/genome_sequence/"
TIMEOUT = 120


def download_genome(genome_id, output_dir):
    url = (
        f"{API_URL}?eq(genome_id,{genome_id})"
        "&select(sequence_id,sequence_type,sequence)&limit(10000)"
    )

    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    records = response.json()

    if not records:
        raise RuntimeError(f"No sequences found for {genome_id}")

    fasta_parts = []

    for record in records:
        sequence_id = record.get("sequence_id")
        sequence = record.get("sequence", "")

        if not sequence_id or not sequence:
            raise RuntimeError(f"Incomplete record for {genome_id}")

        sequence = sequence.upper()

        invalid = set(sequence) - set("ACGTN")
        if invalid:
            raise RuntimeError(f"Invalid DNA symbols: {invalid}")

        sequence_type = record.get("sequence_type", "unknown")

        fasta_parts.append(
            f">{sequence_id} {sequence_type}\n"
            + "\n".join(
                sequence[i:i + 80]
                for i in range(0, len(sequence), 80)
            )
            + "\n"
        )

    fasta_text = "".join(fasta_parts)
    parsed = list(SeqIO.parse(StringIO(fasta_text), "fasta"))

    if len(parsed) != len(records):
        raise RuntimeError("FASTA record count mismatch")

    if len({r.id for r in parsed}) != len(parsed):
        raise RuntimeError("Duplicate sequence IDs detected")

    output_file = output_dir / f"{genome_id}.fna"

    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_file}")

    output_file.write_text(fasta_text, encoding="utf-8")

    print(f"\nSUCCESS: {genome_id}")
    print(f"Records: {len(parsed)}")
    print(f"Total bases: {sum(len(r.seq) for r in parsed)}")
    print(f"File size: {output_file.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser(
        description="Download BV-BRC genome sequences"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="downloads")

    args = parser.parse_args()

    input_file = Path(args.input)
    output_dir = Path(args.output)

    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    genome_ids = [
        line.strip()
        for line in input_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not genome_ids:
        raise RuntimeError("Genome list is empty")

    if len(genome_ids) != len(set(genome_ids)):
        raise RuntimeError("Duplicate genome IDs in input")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Genomes requested: {len(genome_ids)}")

    failures = []

    for genome_id in genome_ids:
        try:
            download_genome(genome_id, output_dir)
        except Exception as error:
            failures.append((genome_id, str(error)))
            print(f"\nFAILED: {genome_id}: {error}")

    print("\n========== DOWNLOAD SUMMARY ==========")
    print(f"Successful: {len(genome_ids) - len(failures)}")
    print(f"Failed: {len(failures)}")

    if failures:
        for genome_id, error in failures:
            print(genome_id, error)

        raise SystemExit(1)


if __name__ == "__main__":
    main()
