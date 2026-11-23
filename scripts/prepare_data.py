"""Turn the raw downloads into the small processed tables used by the real case.

Outputs (data/processed/):
  azure_hourly_utc.csv  requests per UTC hour for each trace (code, conversation)
  demand_profile.csv    168-hour weekly profile by local hour of week (0 = Monday 00:00 local)
  regions.csv           48 contiguous states + DC: population, population centroid, UTC offset (May)

Profile construction: each trace covers 7 full days. Requests are counted per UTC hour, re-indexed
by (weekday, hour) so the two weeks line up, summed, and shifted from UTC to US Central time
(UTC-5 in May), the time zone nearest the US population center. The result is read as
demand per local hour; real_case.py shifts it to each state's own time zone.

Usage:
    uv run python scripts/prepare_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
TRACES = {"code": "AzureLLMInferenceTrace_code_1week.csv", "conv": "AzureLLMInferenceTrace_conv_1week.csv"}
PROFILE_UTC_OFFSET = -5  # US Central daylight time

# Dominant time zone of each state's population in May (daylight saving in effect; Arizona has none).
UTC_OFFSET_MAY = {
    **dict.fromkeys(["CT", "DE", "DC", "FL", "GA", "IN", "KY", "ME", "MD", "MA", "MI", "NH", "NJ",
                     "NY", "NC", "OH", "PA", "RI", "SC", "VT", "VA", "WV"], -4),
    **dict.fromkeys(["AL", "AR", "IL", "IA", "KS", "LA", "MN", "MS", "MO", "NE", "ND", "OK", "SD",
                     "TN", "TX", "WI"], -5),
    **dict.fromkeys(["CO", "ID", "MT", "NM", "UT", "WY"], -6),
    **dict.fromkeys(["AZ", "CA", "NV", "OR", "WA"], -7),
}
STATE_ABBR = {
    "Alabama": "AL", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL",
    "Georgia": "GA", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}  # 48 contiguous states + DC (Alaska, Hawaii, Puerto Rico excluded)


def hourly_counts(path: Path) -> pd.Series:
    counts = None
    for chunk in pd.read_csv(path, usecols=["TIMESTAMP"], dtype=str, chunksize=5_000_000):
        c = chunk["TIMESTAMP"].str.slice(0, 13).value_counts()  # "YYYY-MM-DD HH"
        counts = c if counts is None else counts.add(c, fill_value=0)
    assert counts is not None
    s = counts.sort_index().astype(np.int64)
    s.index = pd.to_datetime(s.index, format="%Y-%m-%d %H", utc=True)
    if len(s) != 168:
        raise ValueError(f"{path.name}: expected 168 hours, found {len(s)}")
    return s


def build_profile() -> None:
    hourly = {name: hourly_counts(RAW / "azure_llm_2024" / f) for name, f in TRACES.items()}
    utc = pd.concat({k: v.reset_index(drop=True) for k, v in hourly.items()}, axis=1)
    utc.insert(0, "utc_hour_start_conv", hourly["conv"].index.strftime("%Y-%m-%d %H:00"))
    utc.insert(0, "utc_hour_start_code", hourly["code"].index.strftime("%Y-%m-%d %H:00"))
    utc.to_csv(OUT / "azure_hourly_utc.csv", index=False)

    def by_local_hour_of_week(s: pd.Series) -> np.ndarray:
        local = s.index + pd.Timedelta(hours=PROFILE_UTC_OFFSET)
        how = local.day_of_week * 24 + local.hour  # 0 = Monday 00:00 local
        out = np.zeros(168)
        out[how] = s.to_numpy()
        return out

    code, conv = by_local_hour_of_week(hourly["code"]), by_local_hour_of_week(hourly["conv"])
    total = code + conv
    pd.DataFrame({"local_hour_of_week": np.arange(168), "code_requests": code.astype(int),
                  "conv_requests": conv.astype(int), "total_requests": total.astype(int),
                  "share": total / total.mean()}).to_csv(OUT / "demand_profile.csv", index=False)
    print(f"demand profile: min/median/max requests per hour "
          f"{total.min():.0f} / {np.median(total):.0f} / {total.max():.0f}")


def build_regions() -> None:
    path = RAW / "census_cenpop2020" / "CenPop2020_Mean_ST.txt"
    if not path.exists():
        print(f"missing {path}; regions.csv not built (see scripts/download_data.py)")
        return
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"STATEFP": str})
    df.columns = [c.strip().upper() for c in df.columns]
    need = {"STNAME", "POPULATION", "LATITUDE", "LONGITUDE"}
    if not need <= set(df.columns):
        raise ValueError(f"unexpected Census columns: {list(df.columns)}")
    df = df[df["STNAME"].isin(STATE_ABBR)].copy()
    if len(df) != 49:
        raise ValueError(f"expected 49 regions, found {len(df)}")
    df["state"] = df["STNAME"].map(STATE_ABBR)
    df["utc_offset_may"] = df["state"].map(UTC_OFFSET_MAY)
    out = df.rename(columns={"STNAME": "name", "POPULATION": "population",
                             "LATITUDE": "lat", "LONGITUDE": "lon"})
    out[["state", "name", "population", "lat", "lon", "utc_offset_may"]].sort_values("state") \
        .to_csv(OUT / "regions.csv", index=False)
    print(f"regions: {len(out)} rows, total population {out['population'].sum():,}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_profile()
    build_regions()
