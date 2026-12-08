import pandas as pd
import requests

df = pd.read_csv("data/pataki/pataki_fastq_manifest.csv")

urls = list(df["fastq_1"].head(10)) + list(df["fastq_2"].head(10))

total = 0
success = 0

for i, url in enumerate(urls, 1):
    try:
        r = requests.head(
            "https://" + url,
            allow_redirects=True,
            timeout=15
        )

        size = r.headers.get("Content-Length")

        if size:
            size = int(size)
            total += size
            success += 1
            print(f"{i}/20: {size / 1024**2:.2f} MB")
        else:
            print(f"{i}/20: Size unavailable")

    except Exception as e:
        print(f"{i}/20: Failed - {e}")

print("\nSuccessful checks:", success)
print("Average file size:", total / max(success, 1) / 1024**2, "MB")
print("Estimated total for 1408 files:",
      total / max(success, 1) * 1408 / 1024**3, "GB")
