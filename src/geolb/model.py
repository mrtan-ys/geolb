"""Build the multi-period geographical load balancing LP.

Variables (all continuous, >= 0), stored in this order:
  x[e, t]  interactive load of pair e = (i, j) in the latency-feasible set E, period t
  y[b, i, t]  batch work of class b at data center i, for t in [release_b, deadline_b]
  s[j, t]  unserved interactive demand of region j in period t

    min  sum_{i,t} phi_it (sum_j x_ijt + sum_b y_ibt) + sum_{e,t} kappa_e x_et + M sum_{j,t} s_jt
    s.t. sum_{i:(i,j) in E} x_ijt + s_jt = L_jt                  (demand, J*T rows)
         sum_{b} sum_{i,t in window_b} y_ibt = V_b                 (batch completion, B rows)
         sum_{j:(i,j) in E} x_ijt + sum_b y_ibt <= C_it          (capacity, N*T rows)
         0 <= y_ibt <= r_b (optional per-period cap)

phi_it = energy_per_unit * pue_i * price_it ; kappa_e = net_cost_per_ms * rtt_e.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from geolb.problem import LPData


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def rtt_ms(dc_lat, dc_lon, rg_lat, rg_lon, base_ms=5.0, km_per_ms=100.0):
    """Round-trip latency estimate: fixed overhead plus about 1 ms per 100 km of distance."""
    dist = haversine_km(dc_lat[:, None], dc_lon[:, None], rg_lat[None, :], rg_lon[None, :])
    return base_ms + dist / km_per_ms


def build_glb_lp(
    rtt: np.ndarray,  # (N, J) round-trip latency in ms
    demand: np.ndarray,  # (J, T) interactive demand
    price: np.ndarray,  # (N, T) electricity price, $/MWh
    pue: np.ndarray,  # (N,)
    capacity: np.ndarray,  # (N,) or (N, T)
    batch_release: np.ndarray,  # (B,) first period index (inclusive)
    batch_deadline: np.ndarray,  # (B,) last period index (inclusive)
    batch_volume: np.ndarray,  # (B,)
    dmax_ms: float = 30.0,
    net_cost_per_ms: float = 0.02,
    energy_per_unit: float = 1e-2,
    unserved_penalty: float | None = None,
    batch_rate_cap: np.ndarray | None = None,  # (B,) optional upper bound r_b on y_ibt
    extra_meta: dict | None = None,
) -> LPData:
    N, J = rtt.shape
    T = demand.shape[1]
    B = len(batch_volume)
    capacity = np.broadcast_to(np.asarray(capacity, dtype=float).reshape(N, -1), (N, T))

    elig = rtt <= dmax_ms
    elig[np.argmin(rtt, axis=0), np.arange(J)] = True  # every region can reach its nearest DC
    pair_i, pair_j = np.nonzero(elig)
    E = len(pair_i)

    phi = energy_per_unit * pue[:, None] * price  # (N, T)
    kappa = net_cost_per_ms * rtt[pair_i, pair_j]  # (E,)

    # ---- variable blocks
    nx = E * T
    windows = [(int(a), int(e) - int(a) + 1) for a, e in zip(batch_release, batch_deadline)]
    ny = sum(N * w for _, w in windows)
    ns = J * T
    n = nx + ny + ns

    c = np.empty(n)
    xe, xt = np.divmod(np.arange(nx), T)  # pair index, period index of each x variable
    c[:nx] = phi[pair_i[xe], xt] + kappa[xe]
    y_dc, y_t, y_b = [], [], []
    for b, (a, w) in enumerate(windows):
        ii, tt = np.meshgrid(np.arange(N), np.arange(a, a + w), indexing="ij")
        y_dc.append(ii.ravel()); y_t.append(tt.ravel()); y_b.append(np.full(N * w, b))
    y_dc = np.concatenate(y_dc) if B else np.zeros(0, int)
    y_t = np.concatenate(y_t) if B else np.zeros(0, int)
    y_b = np.concatenate(y_b) if B else np.zeros(0, int)
    c[nx:nx + ny] = phi[y_dc, y_t]
    if unserved_penalty is None:
        unserved_penalty = 10.0 * float(c[:nx + ny].max())
    c[nx + ny:] = unserved_penalty

    # ---- equality rows: demand (j, t) -> j*T + t ; batch b -> J*T + b
    xi, yi, si = np.arange(nx), nx + np.arange(ny), nx + ny + np.arange(ns)
    rows = np.concatenate([pair_j[xe] * T + xt, np.arange(ns), J * T + y_b])
    cols = np.concatenate([xi, si, yi])
    A_eq = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(J * T + B, n))
    b_eq = np.concatenate([demand.ravel(), batch_volume])

    # ---- capacity rows (i, t) -> i*T + t
    rows = np.concatenate([pair_i[xe] * T + xt, y_dc * T + y_t])
    cols = np.concatenate([xi, yi])
    A_ub = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N * T, n))
    b_ub = capacity.ravel().copy()

    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    if batch_rate_cap is not None:
        ub[nx:nx + ny] = np.asarray(batch_rate_cap)[y_b]

    meta = {
        "N": N, "J": J, "T": T, "B": B, "E": E,
        "nx": nx, "ny": ny, "ns": ns, "dmax_ms": float(dmax_ms),
        "pair_i": pair_i, "pair_j": pair_j,  # x block: index e*T + t
        "y_dc": y_dc, "y_t": y_t, "y_b": y_b,  # y block: one entry per y variable
        "demand": demand, "price": price, "capacity": np.ascontiguousarray(capacity),
    }
    if extra_meta:
        meta.update(extra_meta)
    return LPData(c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, lb=lb, ub=ub, meta=meta)


def synthetic_batches(rng, T: int, B: int, total_interactive: float, batch_share: float,
                      min_window: int = 4, max_window: int = 48):
    """Batch classes with random release times, windows and volumes summing to the batch share."""
    release = rng.integers(0, max(1, T - min_window), B)
    window = rng.integers(min_window, max(min_window + 1, min(max_window, T) + 1), B)
    deadline = np.minimum(release + window - 1, T - 1)
    volume = rng.dirichlet(np.ones(B)) * total_interactive * batch_share / (1.0 - batch_share)
    return release, deadline, volume


def diurnal_price(rng, base: np.ndarray, utc_offset: np.ndarray, T: int,
                  amplitude: float = 0.4, noise: float = 0.15, peak_hour: float = 16.0):
    """Hourly prices: base level times a local-time daily cycle (peak in the afternoon) times noise."""
    local_hour = (np.arange(T)[None, :] + utc_offset[:, None]) % 24
    cycle = 1.0 + amplitude * np.cos(2 * np.pi * (local_hour - peak_hour) / 24)
    return base[:, None] * cycle * rng.uniform(1 - noise, 1 + noise, (len(base), T))
