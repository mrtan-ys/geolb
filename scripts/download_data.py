"""Download the public raw data into data/raw/ (skips files that already exist).

Usage:
    uv run python scripts/download_data.py

Sources:
  - Azure LLM Inference Trace 2024 (CC-BY), https://github.com/Azure/AzurePublicDataset
    Cite: Stojkovic et al., "DynamoLLM: Designing LLM Inference Clusters for Performance and
    Energy Efficiency", HPCA 2025.
  - US Census Bureau, 2020 Centers of Population by state (public domain).
    If census.gov refuses the connection, download the file in a browser and save it as
    data/raw/census_cenpop2020/CenPop2020_Mean_ST.txt
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024"

FILES = {
    "azure_llm_2024/AzureLLMInferenceTrace_code_1week.csv": f"{AZURE}/AzureLLMInferenceTrace_code_1week.csv",
    "azure_llm_2024/AzureLLMInferenceTrace_conv_1week.csv": f"{AZURE}/AzureLLMInferenceTrace_conv_1week.csv",
    "census_cenpop2020/CenPop2020_Mean_ST.txt":
        "https://www2.census.gov/geo/docs/reference/cenpop2020/CenPop2020_Mean_ST.txt",
}


def main() -> None:
    for rel, url in FILES.items():
        dest = RAW / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"exists  {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetch   {url}")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dest.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            dest.with_suffix(".part").rename(dest)
        except OSError as err:
            print(f"FAILED  {rel}: {err}\n        download {url} manually and save it as {dest}")


if __name__ == "__main__":
    main()
