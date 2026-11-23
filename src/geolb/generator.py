"""Seeded synthetic instance families for scaling and sensitivity experiments."""

from __future__ import annotations

import numpy as np

from geolb.model import build_glb_lp, diurnal_price, rtt_ms, synthetic_batches
from geolb.problem import LPData

# Size ladder used in the plan: about 8e3, 2.8e5 and 5e6 variables at dmax = 25 ms.
SIZES = {
    "XS": dict(N=3, J=6, T=6, B=2),
    "S": dict(N=10, J=50, T=24, B=10),
    "M": dict(N=30, J=300, T=48, B=40),
    "L": dict(N=50, J=1000, T=168, B=200),
}


def synthetic_instance(N: int, J: int, T: int, B: int, *, dmax_ms: float = 25.0,
                       cap_ratio: float = 1.3, batch_share: float = 0.3,
                       price_amplitude: float = 0.4, price_noise: float = 0.15,
                       seed: int = 0) -> LPData:
    """Random data centers and regions in a continental-US box, diurnal demand and prices.

    cap_ratio: total capacity / peak (interactive + average batch) load.
    """
    rng = np.random.default_rng(seed)
    dc_lat, dc_lon = rng.uniform(25, 48, N), rng.uniform(-123, -70, N)
    rg_lat, rg_lon = rng.uniform(25, 48, J), rng.uniform(-123, -70, J)
    dc_off = np.round((dc_lon + 75) / 15) - 4  # rough UTC offset from longitude
    rg_off = np.round((rg_lon + 75) / 15) - 4

    pop = rng.lognormal(0.0, 1.0, J)
    local = (np.arange(T)[None, :] + rg_off[:, None]) % 24
    demand = pop[:, None] * (1 + 0.6 * np.cos(2 * np.pi * (local - 14) / 24)) * rng.uniform(0.9, 1.1, (J, T))

    price = diurnal_price(rng, rng.uniform(30, 80, N), dc_off, T, price_amplitude, price_noise)
    pue = rng.uniform(1.1, 1.6, N)
    release, deadline, volume = synthetic_batches(rng, T, B, demand.sum(), batch_share,
                                                  max_window=max(4, T // 2))
    peak = demand.sum(axis=0).max() + volume.sum() / T
    weights = rng.uniform(0.5, 1.5, N)
    capacity = weights / weights.sum() * cap_ratio * peak

    return build_glb_lp(
        rtt_ms(dc_lat, dc_lon, rg_lat, rg_lon), demand, price, pue, capacity,
        release, deadline, volume, dmax_ms=dmax_ms,
        extra_meta={"family": "synthetic", "seed": seed, "cap_ratio": cap_ratio,
                    "batch_share": batch_share},
    )


def sized_instance(size: str, seed: int = 0, **kwargs) -> LPData:
    return synthetic_instance(**SIZES[size], seed=seed, **kwargs)
