# Sources and fingerprints

[assets.json](assets.json) records 73 frozen A-share inputs, extracts and intermediate files from the private research workspace. Each entry records its project-relative path, byte length and SHA-256. The 42 entries with a direct URL point to their original retrieval hosts. The other 31 record an API query, archive member, copy or private-build instruction. Entries count file paths, including identical content used at two paths.

## Check your copy

Run these commands from the project root with Python 3.11 or later. Listing the manifest requires no market data, external packages or network connection.

```bash
python3 provenance/assets.py list
python3 provenance/assets.py verify moneytree-20120910 --root /path/to/private-study
python3 provenance/assets.py verify --root /path/to/private-study
```

The last command hashes each private file and fails on the first missing or mismatched object. It does not inspect observations, calculate historical returns or score a model.

## Retrieve one named input

After checking the [source terms](../DATA_LICENSE.md), point the command at a private directory. This example restores the small 2012 Laiwu Steel delisting notice from the archived publication URL.

```bash
python3 provenance/assets.py fetch exit-600102.SH --root /path/to/private-study
```

The notice was downloaded and verified against its original SHA-256 during this review on 2026-12-10. The Money Tree endpoint for 2012-09-10 returned HTTP 403 when checked on the same day. Its preserved local copy matched the recorded hash.

A verified existing file is reused. A response with a different size or digest is rejected and an existing local file is preserved. If a host changes policy or removes a version, obtain the historical copy directly under your access arrangements or record the new vintage separately. For API entries, the recorded query describes the historical call, and only identical bytes reproduce the frozen copy. The local build and extracted-member entries are check targets with no download URL.

The pinned DuckDB is the primary Shanghai/Shenzhen bar source. Seven Hugging Face Parquet files use the conversion commit `02f0387a96fc161d5eb8ccb5b0b9a262402d0310`. The December 2026 RiceQuant archive supplies limit and suspension evidence. Checking these vintages establishes byte identity. Trading-time availability and exchange coverage are separate research questions.
