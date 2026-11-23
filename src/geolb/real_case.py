"""Real-data case study: 7 US data center sites, 49 regions (48 contiguous states + DC), 168 hours.

Real inputs (see data/README.md):
  data/processed/regions.csv         state population and population-weighted centroid (US Census 2020)
  data/processed/demand_profile.csv  168-hour request profile from the Azure LLM inference trace 2024
  data/sites.csv                     data center locations (public city coordinates)
Synthetic inputs, generated from a seed with documented rules:
  hourly prices (site base price x local daily cycle x noise), capacities, batch jobs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from geolb.model import build_glb_lp, diurnal_price, rtt_ms, synthetic_batches
from geolb.problem import LPData

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def load_inputs(data_dir: str | Path = DATA):
    data_dir = Path(data_dir)
    sites = pd.read_csv(data_dir / "sites.csv")
    regions = pd.read_csv(data_dir / "processed" / "regions.csv")
    profile = pd.read_csv(data_dir / "processed" / "demand_profile.csv")
    return sites, regions, profile


def regional_demand(regions: pd.DataFrame, profile: pd.DataFrame, T: int,
                    mean_total: float) -> np.ndarray:
    """Split the trace's hourly profile across regions by population, shifted to each local time.

    The profile is read as demand by local hour of the week; model periods are UTC hours, so
    region j at UTC hour t sees profile[(t + utc_offset_j) mod len(profile)].
    """
    shape = profile["share"].to_numpy()
    H = len(shape)
    share = regions["population"].to_numpy() / regions["population"].sum()
    offset = regions["utc_offset_may"].to_numpy().astype(int)
    idx = (np.arange(T)[None, :] + offset[:, None]) % H
    return mean_total * share[:, None] * shape[idx]


def real_case_instance(*, T: int = 168, dmax_ms: float = 30.0, cap_ratio: float = 1.3,
                       batch_share: float = 0.3, B: int = 50, mean_total: float = 1000.0,
                       price_amplitude: float = 0.4, price_noise: float = 0.15,
                       seed: int = 0, data_dir: str | Path = DATA) -> LPData:
    sites, regions, profile = load_inputs(data_dir)
    rng = np.random.default_rng(seed)
    demand = regional_demand(regions, profile, T, mean_total)
    price = diurnal_price(rng, sites["base_price_usd_mwh"].to_numpy(float),
                          sites["utc_offset_may"].to_numpy(float), T, price_amplitude, price_noise)
    release, deadline, volume = synthetic_batches(rng, T, B, demand.sum(), batch_share)
    peak = demand.sum(axis=0).max() + volume.sum() / T
    w = sites["capacity_weight"].to_numpy(float)
    capacity = w / w.sum() * cap_ratio * peak
    rtt = rtt_ms(sites["lat"].to_numpy(float), sites["lon"].to_numpy(float),
                 regions["lat"].to_numpy(float), regions["lon"].to_numpy(float))
    return build_glb_lp(
        rtt, demand, price, sites["pue"].to_numpy(float), capacity, release, deadline, volume,
        dmax_ms=dmax_ms,
        extra_meta={"family": "real", "seed": seed, "cap_ratio": cap_ratio, "batch_share": batch_share,
                    "sites": ",".join(sites["site_id"]), "regions": ",".join(regions["state"])},
    )
