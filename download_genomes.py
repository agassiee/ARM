import csv
import ftplib
import os
import ssl
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

# ---------------- CONFIGURATION ----------------

FTP_HOST = "ftp.bv-brc.org"
FTP_BASE = "/genomes"
API_BASE = "https://www.bv-brc.org/api"

GENOME_LIST = Path(
    "/mnt/c/Users/AGASTHYA CHERUKU/OneDrive/Desktop/ARM/data/processed/genome_list.txt"
)

OUTPUT_DIR = Path.home() / "amr_project/full_genomes"
LOG_DIR = Path.home() / "amr_project/download_logs"
REPORT_FILE = LOG_DIR / "full_download_report.csv"
MISSING_FILE = LOG_DIR / "missing_genome_ids.txt"

BATCH_SIZE = 100
MAX_RETRIES = 3
TIMEOUT = 90
BLOCK_SIZE = 1024 * 1024

VALID_BASES = set("ACGTNRYSWKMBDHVacgtnryswkmbdhv")

session = requests.Session()
session.headers.update({"User-Agent": "Ecoli-AMR-Research/1.0"})


# ---------------- SECURE FTP ----------------

class ReuseFTP_TLS(ftplib.FTP_TLS):
    def ntransfercmd(self, cmd, rest=None):
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)

        if self._prot_p:
            try:
                conn = self.context.wrap_socket(
                    conn,
                    server_hostname=self.host,
                    session=self.sock.session
                )
                if not conn.session_reused:
                    conn.close()
                    raise RuntimeError("TLS session reuse failed")
            except Exception:
                conn.close()
                raise

        return conn, size


def connect_ftp():
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2

    ftp = ReuseFTP_TLS(context=context, timeout=TIMEOUT)

    try:
        ftp.connect(FTP_HOST, 21)
        ftp.auth()
        ftp.login()
        ftp.prot_p()
        ftp.set_pasv(True)
        ftp.voidcmd("TYPE I")
        return ftp
    except Exception:
        try:
            ftp.close()
        except Exception:
            pass
        raise


def close_ftp(ftp):
    if ftp is not None:
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass


# ---------------- FASTA VALIDATION ----------------

def validate_fasta(path):
    if not path.exists() or path.stat().st_size == 0:
        return False, 0, 0

    contigs = 0
    total_bases = 0
    current_bases = 0

    try:
        with path.open("r", encoding="ascii") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if line.startswith(">"):
                    if contigs and current_bases == 0:
                        return False, 0, 0
                    contigs += 1
                    current_bases = 0
                else:
                    if contigs == 0:
                        return False, 0, 0
                    if not set(line).issubset(VALID_BASES):
                        return False, 0, 0
                    current_bases += len(line)
                    total_bases += len(line)

        if contigs == 0 or current_bases == 0:
            return False, 0, 0

        return True, contigs, total_bases

    except Exception:
        return False, 0, 0


# ---------------- BV-BRC API FALLBACK ----------------

def get_api_metadata(genome_id):
    encoded_id = quote(genome_id, safe=".")

    url = (
        f"{API_BASE}/genome_sequence/"
        f"?eq(genome_id,{encoded_id})"
        "&select(accession,length,sequence_id,sequence_type)"
        "&sort(+accession)&limit(25000)"
    )

    response = session.get(url, timeout=TIMEOUT)
    response.raise_for_status()

    records = response.json()

    if not isinstance(records, list) or not records:
        raise ValueError("API returned no sequence metadata")

    lengths = []
    for record in records:
        length = int(record["length"])
        if length <= 0:
            raise ValueError("Invalid contig length in API metadata")
        lengths.append(length)

    return len(records), sum(lengths)


def download_from_api(genome_id, temp_file):
    encoded_id = quote(genome_id, safe=".")

    expected_contigs, expected_bases = get_api_metadata(genome_id)

    url = (
        f"{API_BASE}/genome_sequence/"
        f"?eq(genome_id,{encoded_id})"
        "&limit(25000)&http_accept=application/dna+fasta"
    )

    response = session.get(url, timeout=TIMEOUT, stream=True)
    response.raise_for_status()

    with temp_file.open("wb") as output:
        for chunk in response.iter_content(chunk_size=BLOCK_SIZE):
            if chunk:
                output.write(chunk)
        output.flush()
        os.fsync(output.fileno())

    valid, contigs, bases = validate_fasta(temp_file)

    if not valid:
        raise ValueError("API FASTA validation failed")

    if contigs != expected_contigs:
        raise ValueError(
            f"API contig mismatch: {contigs}/{expected_contigs}"
        )

    if bases != expected_bases:
        raise ValueError(
            f"API base mismatch: {bases}/{expected_bases}"
        )

    return contigs, bases


# ---------------- FTP DOWNLOAD ----------------

def download_from_ftp(ftp, genome_id, temp_file):
    if ftp is None:
        ftp = connect_ftp()

    ftp.voidcmd("TYPE I")
    ftp.cwd(f"{FTP_BASE}/{genome_id}")

    expected_size = None
    try:
        size = ftp.size(f"{genome_id}.fna")
        if size and size > 0:
            expected_size = size
    except ftplib.error_perm:
        pass

    downloaded = 0

    with temp_file.open("wb") as output:
        def write_block(block):
            nonlocal downloaded
            output.write(block)
            downloaded += len(block)

        ftp.retrbinary(
            f"RETR {genome_id}.fna",
            write_block,
            blocksize=BLOCK_SIZE
        )
        output.flush()
        os.fsync(output.fileno())

    if downloaded == 0:
        raise ValueError("FTP returned an empty file")

    if expected_size is not None and downloaded != expected_size:
        raise ValueError(
            f"FTP size mismatch: {downloaded}/{expected_size}"
        )

    valid, contigs, bases = validate_fasta(temp_file)
    if not valid:
        raise ValueError("FTP FASTA validation failed")

    return ftp, contigs, bases


# ---------------- REPORT ----------------

def save_report(results, genome_ids):
    with REPORT_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "genome_id", "status", "contigs", "bases", "message"
            ]
        )
        writer.writeheader()
        writer.writerows(
            results[g] for g in genome_ids if g in results
        )


def result(genome_id, status, contigs=0, bases=0, message=""):
    return {
        "genome_id": genome_id,
        "status": status,
        "contigs": contigs,
        "bases": bases,
        "message": message
    }


# ---------------- DOWNLOAD ONE GENOME ----------------

def download_one(ftp, genome_id):
    final_file = OUTPUT_DIR / f"{genome_id}.fna"
    temp_file = OUTPUT_DIR / f"{genome_id}.fna.part"

    if final_file.exists():
        valid, contigs, bases = validate_fasta(final_file)
        if valid:
            return ftp, result(
                genome_id, "SKIPPED", contigs, bases,
                "Existing FASTA validated"
            )
        final_file.unlink()

    ftp_error = "FTP not attempted"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            ftp, contigs, bases = download_from_ftp(
                ftp, genome_id, temp_file
            )
            os.replace(temp_file, final_file)
            return ftp, result(
                genome_id, "OK_FTP", contigs, bases,
                "Downloaded and validated through FTP"
            )
        except Exception as exc:
            ftp_error = f"{type(exc).__name__}: {exc}"
            print(f"    FTP attempt {attempt}: {ftp_error}")
            temp_file.unlink(missing_ok=True)
            close_ftp(ftp)
            ftp = None

            if attempt < MAX_RETRIES:
                time.sleep(attempt * 2)

    print("    Trying BV-BRC API fallback...")

    try:
        contigs, bases = download_from_api(genome_id, temp_file)
        os.replace(temp_file, final_file)

        return ftp, result(
            genome_id, "OK_API", contigs, bases,
            f"API fallback successful; FTP error: {ftp_error}"
        )

    except Exception as exc:
        temp_file.unlink(missing_ok=True)
        message = (
            f"FTP failed: {ftp_error}; "
            f"API failed: {type(exc).__name__}: {exc}"
        )
        return ftp, result(genome_id, "FAILED", message=message)


# ---------------- MAIN ----------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    with GENOME_LIST.open() as f:
        genome_ids = [line.strip() for line in f if line.strip()]

    if len(genome_ids) != len(set(genome_ids)):
        raise ValueError("Duplicate genome IDs in genome list")

    previous = {}

    if REPORT_FILE.exists():
        with REPORT_FILE.open(newline="") as f:
            for row in csv.DictReader(f):
                previous[row["genome_id"]] = row

    pending = []

    for genome_id in genome_ids:
        path = OUTPUT_DIR / f"{genome_id}.fna"
        if path.exists():
            valid, contigs, bases = validate_fasta(path)
            if valid:
                previous[genome_id] = result(
                    genome_id, "SKIPPED", contigs, bases,
                    "Existing FASTA validated"
                )
                continue
        pending.append(genome_id)

    if "--test-failed" in sys.argv:
        if not MISSING_FILE.exists():
            raise FileNotFoundError(MISSING_FILE)
        with MISSING_FILE.open() as f:
            failed_ids = [line.strip() for line in f if line.strip()]
        pending = [
            genome_id for genome_id in failed_ids
            if genome_id in set(genome_ids)
            and not (
                OUTPUT_DIR / f"{genome_id}.fna"
            ).exists()
        ][:5]

    elif "--test" in sys.argv:
        pending = pending[:5]

    print("\nBV-BRC FTP + API GENOME DOWNLOADER")
    print("Total genome IDs:", len(genome_ids))
    print("Pending in this run:", len(pending))
    print("Output directory:", OUTPUT_DIR)

    if not pending:
        print("No pending genomes.")
        return

    ftp = None

    try:
        for index, genome_id in enumerate(pending, 1):
            print(f"\n[{index}/{len(pending)}] {genome_id}", flush=True)

            ftp, row = download_one(ftp, genome_id)
            previous[genome_id] = row

            print(
                f"    {row['status']} | "
                f"{row['contigs']} contigs | {row['bases']} bases"
            )

            if index % BATCH_SIZE == 0:
                save_report(previous, genome_ids)
                print("    Report saved.")

    except KeyboardInterrupt:
        print("\nInterrupted. Saving progress.")

    finally:
        close_ftp(ftp)

    save_report(previous, genome_ids)

    statuses = [
        "OK_FTP", "OK_API", "SKIPPED", "FAILED"
    ]

    print("\n========== SUMMARY ==========")
    print("Total IDs:", len(genome_ids))
    for status in statuses:
        count = sum(
            row["status"] == status for row in previous.values()
        )
        print(f"{status}: {count}")

    print("Report:", REPORT_FILE)


if __name__ == "__main__":
    main()
