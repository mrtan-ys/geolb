"""Two-phase primal revised simplex (member A), without a library LP solver.

Options (all passed through solve's **opts):
  pricing='dantzig': 'dantzig' or 'bland'; ties always use variable indices.
  degeneracy_limit=20: consecutive zero steps before permanent Bland fallback.
  every=50: record the original problem's KKT measures every this many pivots.
  pivot_tol=1e-10: coefficient/reduced-cost threshold (independent of KKT tol).
  basis=None: a previous Result.extra['basis']; rejected starts fall back to Phase I.
  verbose=False: print only the final diagnostic when enabled.

Bounds are transformed to nonnegative variables; finite upper bounds become
extra rows. Every pivot refactorizes the sparse basis with scipy.sparse.linalg.splu.
A singleton-column crash basis reduces Phase I work. Zero artificial basics are
pivoted out, or their redundant original rows are removed. Returned duals use the
project's c - A.T @ y convention. 'optimal' requires shared converged() on the
original LP. The contract has no 'unbounded' status: use 'error' with reason
'unbounded'. Phase I limit exits may be infeasible, explicitly identified in extra.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from geolb.metrics import Recorder, converged
from geolb.problem import LPData, Result


@dataclass
class _Standard:
    A: sp.csc_matrix
    b: np.ndarray
    c: np.ndarray
    transform: sp.csr_matrix
    offset: np.ndarray
    signs: np.ndarray
    signature: str


def _standard_form(lp: LPData) -> _Standard:
    """x = offset + transform @ v, v >= 0; add upper-bound and <= slacks."""
    n = lp.n
    if (lp.lb.shape != (n,) or lp.ub.shape != (n,) or
            np.any(np.isnan(lp.lb)) or np.any(np.isnan(lp.ub)) or
            np.any(np.isposinf(lp.lb)) or np.any(np.isneginf(lp.ub))):
        raise ValueError('invalid variable bounds')
    if not all(np.all(np.isfinite(v)) for v in
               (lp.c, lp.b_eq, lp.b_ub, lp.A_eq.data, lp.A_ub.data)):
        raise ValueError('LP coefficients must be finite')
    lower = np.isfinite(lp.lb)
    upper_only = ~lower & np.isfinite(lp.ub)
    free = ~lower & ~upper_only
    offset = np.where(lower, lp.lb, np.where(upper_only, lp.ub, 0.0))
    direction = np.where(upper_only, -1.0, 1.0)
    free_ids = np.flatnonzero(free)
    transform = sp.coo_matrix(
        (np.r_[direction, -np.ones(len(free_ids))],
         (np.r_[np.arange(n), free_ids], np.arange(n + len(free_ids)))),
        shape=(n, n + len(free_ids))).tocsr()
    both = np.flatnonzero(lower & np.isfinite(lp.ub))
    bound_rows = sp.coo_matrix((np.ones(len(both)), (np.arange(len(both)), both)),
                               shape=(len(both), transform.shape[1])).tocsr()
    eq = lp.A_eq @ transform
    ub = sp.vstack([lp.A_ub @ transform, bound_rows], format='csr')
    A = sp.vstack([sp.hstack([eq, sp.csr_matrix((lp.m_eq, ub.shape[0]))]),
                   sp.hstack([ub, sp.eye(ub.shape[0], format='csr')])], format='csc')
    b = np.r_[lp.b_eq - lp.A_eq @ offset, lp.b_ub - lp.A_ub @ offset,
              lp.ub[both] - lp.lb[both]]
    signs = np.where(b < 0, -1.0, 1.0)
    A = (sp.diags(signs) @ A).tocsc()
    A.eliminate_zeros()
    A.sort_indices()
    c = np.r_[np.asarray(transform.T @ lp.c).ravel(), np.zeros(ub.shape[0])]
    digest = hashlib.sha256()
    for arr in (np.asarray(A.shape), A.indptr, A.indices, A.data, lp.lb, lp.ub):
        digest.update(np.ascontiguousarray(arr).tobytes())
    return _Standard(A, b * signs, c, transform, offset, signs, digest.hexdigest())


class _Stop(Exception):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason


class _Simplex:
    def __init__(self, lp, form, rec, tol, max_iter, time_limit, opts):
        self.lp, self.form, self.rec = lp, form, rec
        self.tol, self.max_iter, self.time_limit = tol, max_iter, time_limit
        self.pricing = opts.get('pricing', 'dantzig')
        self.limit = int(opts.get('degeneracy_limit', 20))
        self.every = int(opts.get('every', 50))
        self.eps = float(opts.get('pivot_tol', 1e-10))
        if self.pricing not in ('dantzig', 'bland'):
            raise ValueError("pricing must be 'dantzig' or 'bland'")
        if self.every < 1 or self.limit < 1 or not 0 < self.eps < tol:
            raise ValueError('every/degeneracy_limit must be positive; 0 < pivot_tol < tol')
        self.use_bland = self.pricing == 'bland'
        self.k = self.phase1_pivots = self.degenerate = self.streak = self.fallbacks = 0
        self.factorizations = self.removed_rows = 0
        self.phase = 1
        self.rows = np.arange(form.A.shape[0])
        self.A, self.b = form.A, form.b
        self.nstruct = self.A.shape[1]
        self.basis = np.empty(0, dtype=int)
        self.xb = np.empty(0)
        self.y = np.zeros(len(self.b))
        self.warm_accepted = False
        self.warm_message = 'not requested'
        self.x = form.offset.copy()
        self.ye, self.yu = np.zeros(lp.m_eq), np.zeros(lp.m_ub)

    def check_limit(self):
        if self.rec.elapsed() >= self.time_limit:
            raise _Stop('time_limit', 'time limit reached')
        if self.k >= self.max_iter:
            raise _Stop('max_iter', 'pivot limit reached')

    def factor(self):
        self.check_limit()
        self.lu = splu(self.A[:, self.basis])
        self.factorizations += 1
        self.xb = self.lu.solve(self.b)
        # Small roundoff may be clipped; a materially infeasible basis is an error.
        if np.min(self.xb, initial=0) < -1e-8 * (1 + np.linalg.norm(self.b, np.inf)):
            raise _Stop('error', 'basis lost primal feasibility')
        self.xb = np.maximum(self.xb, 0)

    def snapshot(self, record=False):
        v = np.zeros(self.nstruct)
        ids = self.basis < self.nstruct
        if len(self.basis):
            v[self.basis[ids]] = self.xb[ids]
        self.x = self.form.offset + self.form.transform @ v[:self.form.transform.shape[1]]
        y_full = np.zeros(self.form.A.shape[0])
        y_full[self.rows] = self.y
        y_full *= self.form.signs
        self.ye = y_full[:self.lp.m_eq]
        self.yu = y_full[self.lp.m_eq:self.lp.m_eq + self.lp.m_ub]
        if record:
            return self.rec(self.k, self.x, self.ye, self.yu)
        return None

    def initialize(self, warm):
        if warm is not None:
            try:
                ids = np.asarray(warm['indices'], dtype=int)
                rows = np.asarray(warm['rows'], dtype=int)
                if (warm['signature'] != self.form.signature or ids.ndim != 1 or rows.ndim != 1
                        or len(ids) != len(rows) or len(np.unique(ids)) != len(ids)
                        or len(np.unique(rows)) != len(rows) or np.any(ids < 0)
                        or np.any(ids >= self.nstruct) or np.any(rows < 0)
                        or np.any(rows >= len(self.form.b))):
                    raise ValueError('incompatible basis')
                if len(ids):
                    lu = splu(self.form.A[rows, :][:, ids])
                    xb = lu.solve(self.form.b[rows])
                else:
                    xb = np.empty(0)
                v = np.zeros(self.nstruct)
                v[ids] = xb
                residual = self.form.A @ v - self.form.b
                if (np.min(xb, initial=0) < -self.eps or
                        np.linalg.norm(residual) > self.eps * (1 + np.linalg.norm(self.form.b))):
                    raise ValueError('basis is not primal feasible for new RHS')
                self.rows, self.basis = rows, ids
                self.A, self.b = self.form.A[rows, :].tocsc(), self.form.b[rows]
                self.xb, self.y = np.maximum(xb, 0), np.zeros(len(rows))
                self.warm_accepted, self.phase = True, 2
                self.warm_message = 'accepted feasible structural basis'
                return
            except (KeyError, TypeError, ValueError, RuntimeError, IndexError) as exc:
                self.warm_message = f'rejected: {exc}; cold start used'
        # Select one feasible singleton per row (prefer the cheaper original cost).
        m = len(self.b)
        self.basis = np.full(m, -1, dtype=int)
        counts = np.diff(self.A.indptr)
        for j in np.flatnonzero(counts == 1):
            pos = self.A.indptr[j]
            row, value = self.A.indices[pos], self.A.data[pos]
            old = self.basis[row]
            if value > self.eps and (old < 0 or
                    self.form.c[j] / value < self.form.c[old] / self.A[row, old]):
                self.basis[row] = j
        missing = np.flatnonzero(self.basis < 0)
        art = sp.coo_matrix((np.ones(len(missing)), (missing, np.arange(len(missing)))),
                             shape=(m, len(missing))).tocsc()
        self.A = sp.hstack([self.A, art], format='csc')
        self.basis[missing] = self.nstruct + np.arange(len(missing))
        self.phase = 1 if len(missing) else 2
        self.xb = np.zeros(m)
        if m:
            self.xb = self.b / np.asarray(self.A[np.arange(m), self.basis]).ravel()

    def optimize(self, cost):
        if not len(self.b):
            self.y = np.empty(0)
            if np.min(cost, initial=0) < -self.eps:
                raise _Stop('error', 'unbounded')
            return
        while True:
            self.factor()
            self.y = self.lu.solve(cost[self.basis], trans='T')
            if self.k % self.every == 0:
                self.snapshot(record=True)
            reduced = cost - self.A.T @ self.y
            reduced[self.basis] = 0
            # Artificial variables never re-enter after leaving the Phase I basis.
            candidates = np.flatnonzero(reduced[:self.nstruct] < -self.eps)
            if not len(candidates):
                self.snapshot()
                return
            self.check_limit()
            entering = int(candidates[0] if self.use_bland else
                           candidates[np.argmin(reduced[candidates])])
            column = self.A[:, entering].toarray().ravel()
            direction = self.lu.solve(column)
            eligible = np.flatnonzero(direction > self.eps)
            if not len(eligible):
                raise _Stop('error', 'unbounded' if self.phase == 2 else 'Phase I numerical failure')
            ratios = self.xb[eligible] / direction[eligible]
            theta = float(ratios.min())
            # Tolerant ties must not permit a materially infeasible next basis.
            tied = eligible[np.abs(ratios - theta) <= self.eps * max(1, abs(theta))]
            leaving = int(tied[np.argmin(self.basis[tied])])
            theta = float(self.xb[leaving] / direction[leaving])
            if theta <= self.eps:
                self.degenerate += 1
                self.streak += 1
                if self.streak >= self.limit and not self.use_bland:
                    self.use_bland = True
                    self.fallbacks += 1
            else:
                self.streak = 0
            self.xb = np.maximum(self.xb - theta * direction, 0)
            self.xb[leaving] = theta
            self.basis[leaving] = entering
            self.k += 1
            if self.phase == 1:
                self.phase1_pivots += 1
            # Ensure a limit exit returns this updated basis, not an old iterate.
            self.snapshot()

    def remove_artificials(self):
        while np.any(self.basis >= self.nstruct):
            self.factor()
            r = int(np.flatnonzero(self.basis >= self.nstruct)[0])
            unit = np.zeros(len(self.b))
            unit[r] = 1
            row = self.lu.solve(unit, trans='T') @ self.A[:, :self.nstruct]
            row[self.basis[self.basis < self.nstruct]] = 0
            candidates = np.flatnonzero(np.abs(row) > self.eps)
            if len(candidates):
                self.basis[r] = candidates[0]
                self.xb[r] = 0.0
                self.k += 1
                self.phase1_pivots += 1
            else:
                # The artificial column has one nonzero: remove that original row
                # and the artificial basic column, leaving an invertible minor.
                j = int(self.A[:, self.basis[r]].indices[0])
                keep = np.arange(len(self.b)) != j
                self.A = self.A[keep, :].tocsc()
                self.b, self.rows = self.b[keep], self.rows[keep]
                self.y = self.y[keep]
                self.basis, self.xb = np.delete(self.basis, r), np.delete(self.xb, r)
                self.removed_rows += 1
        self.A = self.A[:, :self.nstruct].tocsc()

    def run(self, warm):
        self.initialize(warm)
        self.snapshot(record=True)
        self.check_limit()
        if self.phase == 1:
            cost = np.r_[np.zeros(self.nstruct), np.ones(self.A.shape[1] - self.nstruct)]
            self.optimize(cost)
            artificial_sum = float(self.xb[self.basis >= self.nstruct].sum())
            if artificial_sum > self.eps * (1 + np.linalg.norm(self.b)):
                raise _Stop('infeasible', f'Phase I artificial objective {artificial_sum:.6g} > tolerance')
            self.remove_artificials()
        self.phase = 2
        self.optimize(self.form.c)
        metrics = self.snapshot(record=True)
        if not all(np.isfinite(metrics[key]) for key in ('primal_res', 'dual_res', 'gap')):
            raise _Stop('error', 'nonfinite original KKT metrics')
        if not converged(metrics, self.tol):
            raise _Stop('error', 'basis optimality test passed but original KKT check failed')


def solve(lp: LPData, tol: float = 1e-6, max_iter: int = 10**6,
          time_limit: float = 600.0, **opts) -> Result:
    """Solve an LP with two-phase revised simplex; see module docstring for options."""
    if not np.isfinite(tol) or tol <= 0 or max_iter < 0 or time_limit < 0:
        raise ValueError('tol must be positive; iteration/time limits must be nonnegative')
    allowed = {'pricing', 'degeneracy_limit', 'every', 'pivot_tol', 'basis', 'verbose'}
    if unknown := set(opts) - allowed:
        raise ValueError(f'unknown simplex options: {sorted(unknown)}')
    rec = Recorder(lp)
    if np.any(lp.lb > lp.ub):
        x = np.where(np.isfinite(lp.lb), lp.lb, 0.0)
        return Result(x, np.zeros(lp.m_eq), np.zeros(lp.m_ub), float(lp.c @ x),
                      'infeasible', 0, rec.elapsed(), {}, {'reason': 'inconsistent bounds'})
    form = _standard_form(lp)
    solver = _Simplex(lp, form, rec, tol, max_iter, time_limit, opts)
    status, reason = 'optimal', 'original KKT tolerance satisfied'
    try:
        solver.run(opts.get('basis'))
    except _Stop as stop:
        status, reason = stop.status, stop.reason
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        status, reason = 'error', f'sparse basis factorization failed: {exc}'
    solver.snapshot(record=True)
    extra = dict(reason=reason, phase=solver.phase, phase1_pivots=solver.phase1_pivots,
                 phase2_pivots=solver.k - solver.phase1_pivots, pricing=solver.pricing,
                 final_pricing='bland' if solver.use_bland else 'dantzig',
                 degenerate_pivots=solver.degenerate, bland_fallbacks=solver.fallbacks,
                 factorizations=solver.factorizations, redundant_rows=solver.removed_rows,
                 warm_start_accepted=solver.warm_accepted, warm_start_message=solver.warm_message)
    if solver.phase == 2 and np.all(solver.basis < solver.nstruct):
        extra['basis'] = dict(indices=solver.basis.tolist(), rows=solver.rows.tolist(),
                              signature=form.signature)
    if opts.get('verbose', False):
        print(f'simplex: {status}, {solver.k} pivots; {reason}')
    return Result(solver.x, solver.ye, solver.yu, float(lp.c @ solver.x), status,
                  solver.k, rec.elapsed(), rec.history, extra)
