import pandas as pd
import requests
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor

INPUT = "data/pataki/pataki_fastq_manifest.csv"

df = pd.read_csv(INPUT)

urls = set(df["fastq_1"].tolist() + df["fastq_2"].tolist())

def check_size(url):
    url = "https://" + url.lstrip("/")
    try:
        response = requests.head(
            url,
            allow_redirects=True,
            timeout=30
        )

        size = response.headers.get("Content-Length")

        return {
            "url": url,
            "status": response.status_code,
            "size_bytes": int(size) if size else None
        }

    except Exception as e:
        return {
            "url": url,
            "status": "ERROR",
            "size_bytes": None
        }

with ThreadPoolExecutor(max_workers=8) as executor:
    results = list(executor.map(check_size, urls))

sizes = pd.DataFrame(results)

sizes.to_csv(
    "data/pataki/fastq_size_estimates.csv",
    index=False
)

valid = sizes["size_bytes"].dropna()

print("FASTQ files:", len(sizes))
print("Files with size:", len(valid))
print("Files without size:", len(sizes) - len(valid))

if len(valid):
    total = valid.sum()
    print(f"Estimated total: {total / (1024**3):.2f} GiB")

print("\nSaved: data/pataki/fastq_size_estimates.csv")
