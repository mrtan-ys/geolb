"""Common LP container and solver result types shared by every algorithm.

All solvers receive an :class:`LPData` in the form

    min  c^T x
    s.t. A_eq x  = b_eq
         A_ub x <= b_ub
         lb <= x <= ub

and return a :class:`Result`. Dual vectors follow the Lagrangian sign convention
``c - A_eq^T y_eq - A_ub^T y_ub = z`` with ``y_ub <= 0`` (as HiGHS reports them).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp


@dataclass
class LPData:
    c: np.ndarray
    A_eq: sp.csr_matrix
    b_eq: np.ndarray
    A_ub: sp.csr_matrix
    b_ub: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.c.shape[0]

    @property
    def m_eq(self) -> int:
        return self.A_eq.shape[0]

    @property
    def m_ub(self) -> int:
        return self.A_ub.shape[0]

    @property
    def nnz(self) -> int:
        return self.A_eq.nnz + self.A_ub.nnz

    def summary(self) -> dict:
        return {"n": self.n, "m_eq": self.m_eq, "m_ub": self.m_ub, "nnz": self.nnz}

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> None:
        """Save to a compressed ``.npz`` file (matrices stored in CSR parts)."""
        arrays = {"c": self.c, "b_eq": self.b_eq, "b_ub": self.b_ub, "lb": self.lb, "ub": self.ub}
        for name in ("A_eq", "A_ub"):
            mat = getattr(self, name).tocsr()
            arrays[f"{name}_data"] = mat.data
            arrays[f"{name}_indices"] = mat.indices
            arrays[f"{name}_indptr"] = mat.indptr
            arrays[f"{name}_shape"] = np.asarray(mat.shape)
        scalars = {}
        for key, value in self.meta.items():
            if isinstance(value, np.ndarray):
                arrays[f"meta__{key}"] = value
            else:
                scalars[key] = value
        arrays["meta_json"] = np.frombuffer(json.dumps(scalars).encode(), dtype=np.uint8)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "LPData":
        with np.load(path) as f:
            mats = {}
            for name in ("A_eq", "A_ub"):
                mats[name] = sp.csr_matrix(
                    (f[f"{name}_data"], f[f"{name}_indices"], f[f"{name}_indptr"]),
                    shape=tuple(f[f"{name}_shape"]),
                )
            meta = json.loads(bytes(f["meta_json"]).decode())
            for key in f.files:
                if key.startswith("meta__"):
                    meta[key[len("meta__"):]] = f[key]
            return cls(c=f["c"], A_eq=mats["A_eq"], b_eq=f["b_eq"], A_ub=mats["A_ub"],
                       b_ub=f["b_ub"], lb=f["lb"], ub=f["ub"], meta=meta)


@dataclass
class Result:
    x: np.ndarray
    y_eq: np.ndarray | None
    y_ub: np.ndarray | None
    obj: float
    status: str  # "optimal", "max_iter", "time_limit", "infeasible", "error"
    iters: int
    time: float
    history: dict = field(default_factory=dict)  # lists keyed by metric name
    extra: dict = field(default_factory=dict)  # algorithm-specific counters
