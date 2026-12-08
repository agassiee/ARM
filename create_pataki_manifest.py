import pandas as pd

df = pd.read_csv(
    "data/pataki/pataki_sample_sequence_audit.csv"
)

df = df[df["_merge"] == "both"].copy()

df["fastq_1"] = df["fastq_ftp"].str.split(";").str[0]
df["fastq_2"] = df["fastq_ftp"].str.split(";").str[1]

df["md5_1"] = df["fastq_md5"].str.split(";").str[0]
df["md5_2"] = df["fastq_md5"].str.split(";").str[1]

manifest = df[[
    "sample_accession",
    "sample_alias",
    "measurement",
    "train_test",
    "fastq_1",
    "fastq_2",
    "md5_1",
    "md5_2"
]]

manifest.to_csv(
    "data/pataki/pataki_fastq_manifest.csv",
    index=False
)

print("Matched samples:", len(manifest))
print("Missing FASTQ 1:", manifest["fastq_1"].isna().sum())
print("Missing FASTQ 2:", manifest["fastq_2"].isna().sum())
print("Missing MD5 1:", manifest["md5_1"].isna().sum())
print("Missing MD5 2:", manifest["md5_2"].isna().sum())

print("\nLibrary layouts:")
print(df["library_layout"].value_counts())

print("\nManifest saved.")
