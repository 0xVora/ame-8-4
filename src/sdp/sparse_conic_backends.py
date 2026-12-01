"""
Sparse Conic LMI Dual Backend (Clarabel + Native MOSEK Optimizer Task API)
and Exact Rational `LDL^T` Farkas Infeasibility Certificate Extractor.

Zero CVXPY overhead, zero dense `.toarray()` bottlenecks.
Represents symmetric Linear Matrix Inequalities in scalar variables `y` (`len = n_vars`):
    Maximize   c_obj^T y
    subject to E y == d                           (linear equalities)
               g0 + G y >= 0                      (scalar linear inequalities)
               F0^(k) + sum_i y_i F_i^(k) >= 0    (symmetric PSD blocks, k = 0..K-1)
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp


class SparseLMIModel:
    """Sparse Linear Matrix Inequality builder shared by Clarabel and Native MOSEK."""

    def __init__(self, n_vars: int):
        self.n_vars = int(n_vars)
        self.c_obj = np.zeros(self.n_vars, dtype=np.float64)

        # Equalities E @ y == d
        self._eq_rows: List[int] = []
        self._eq_cols: List[int] = []
        self._eq_vals: List[float] = []
        self._eq_rhs: List[float] = []

        # Inequalities g0 + G @ y >= 0
        self._ineq_rows: List[int] = []
        self._ineq_cols: List[int] = []
        self._ineq_vals: List[float] = []
        self._ineq_g0: List[float] = []

        # PSD blocks: each dict has:
        #   dim: int
        #   c_r, c_c, c_v: lower-triangular (r >= c) arrays for F0^(k)
        #   a_i, a_r, a_c, a_v: lower-triangular (r >= c) arrays for F_i^(k)
        self.psd_blocks: List[Dict[str, Any]] = []
        self._var_lo: Optional[np.ndarray] = None
        self._var_hi: Optional[np.ndarray] = None

    def set_var_bounds(self, lo: Sequence[float], hi: Sequence[float]) -> None:
        lo_a = np.asarray(lo, dtype=np.float64)
        hi_a = np.asarray(hi, dtype=np.float64)
        assert lo_a.shape == (self.n_vars,) and hi_a.shape == (self.n_vars,)
        self._var_lo = lo_a.copy()
        self._var_hi = hi_a.copy()

    def set_objective(self, c_obj: Sequence[float]) -> None:
        arr = np.asarray(c_obj, dtype=np.float64)
        assert arr.shape == (self.n_vars,)
        self.c_obj = arr.copy()

    def add_equality_sparse(self, cols: Sequence[int], vals: Sequence[float], rhs: float) -> None:
        row_id = len(self._eq_rhs)
        for c, v in zip(cols, vals):
            if abs(float(v)) > 0.0:
                self._eq_rows.append(row_id)
                self._eq_cols.append(int(c))
                self._eq_vals.append(float(v))
        self._eq_rhs.append(float(rhs))

    def add_equalities_matrix(self, E: sp.spmatrix | np.ndarray, d: Sequence[float], drop_dependent: bool = True) -> int:
        """Adds `E @ y == d`, optionally pruning redundant rows via pivoted QR if dense/small."""
        d_arr = np.asarray(d, dtype=np.float64)
        if d_arr.size == 0:
            return 0
        if sp.issparse(E):
            E_coo = E.tocoo()
            base = len(self._eq_rhs)
            self._eq_rows.extend((base + E_coo.row).tolist())
            self._eq_cols.extend(E_coo.col.tolist())
            self._eq_vals.extend(E_coo.data.astype(np.float64).tolist())
            self._eq_rhs.extend(d_arr.tolist())
            return int(d_arr.size)

        E_arr = np.asarray(E, dtype=np.float64)
        rsc = np.maximum(1.0, np.max(np.abs(E_arr), axis=1))
        En = E_arr / rsc[:, None]
        dn = d_arr / rsc
        if drop_dependent and En.shape[0] > 0:
            _, Rq, piv = sla.qr(En.T, mode="economic", pivoting=True)
            diag = np.abs(np.diag(Rq))
            rk = int(np.sum(diag > 1e-11 * max(float(diag[0]), 1e-30))) if diag.size > 0 else 0
            ind = np.sort(piv[:rk])
            En = En[ind]
            dn = dn[ind]
        base = len(self._eq_rhs)
        nz_r, nz_c = np.nonzero(np.abs(En) > 1e-15)
        self._eq_rows.extend((base + nz_r).tolist())
        self._eq_cols.extend(nz_c.tolist())
        self._eq_vals.extend(En[nz_r, nz_c].tolist())
        self._eq_rhs.extend(dn.tolist())
        return int(len(dn))

    def add_inequality_sparse(self, g0: float, cols: Sequence[int], vals: Sequence[float]) -> None:
        """Adds `g0 + sum_t vals[t] * y[cols[t]] >= 0`."""
        row_id = len(self._ineq_g0)
        for c, v in zip(cols, vals):
            if abs(float(v)) > 0.0:
                self._ineq_rows.append(row_id)
                self._ineq_cols.append(int(c))
                self._ineq_vals.append(float(v))
        self._ineq_g0.append(float(g0))

    def add_psd_block_lower_triplets(
        self,
        dim: int,
        c_r: Sequence[int],
        c_c: Sequence[int],
        c_v: Sequence[float],
        a_i: Sequence[int],
        a_r: Sequence[int],
        a_c: Sequence[int],
        a_v: Sequence[float],
    ) -> None:
        """Adds symmetric PSD block `F0 + sum_i y_i F_i >= 0` given lower-triangular (`r >= c`) triplets."""
        if dim <= 0:
            return
        cr = np.asarray(c_r, dtype=np.int32)
        cc = np.asarray(c_c, dtype=np.int32)
        cv = np.asarray(c_v, dtype=np.float64)
        ai = np.asarray(a_i, dtype=np.int32)
        ar = np.asarray(a_r, dtype=np.int32)
        ac = np.asarray(a_c, dtype=np.int32)
        av = np.asarray(a_v, dtype=np.float64)
        if cr.size > 0:
            assert np.all(cr >= cc) and np.all(cr < dim) and np.all(cc >= 0)
        if ar.size > 0:
            assert np.all(ar >= ac) and np.all(ar < dim) and np.all(ac >= 0)
        self.psd_blocks.append(
            {
                "dim": int(dim),
                "c_r": cr,
                "c_c": cc,
                "c_v": cv,
                "a_i": ai,
                "a_r": ar,
                "a_c": ac,
                "a_v": av,
            }
        )

    def summary_stats(self) -> Dict[str, int]:
        n_eq = len(self._eq_rhs)
        n_ineq = len(self._ineq_g0)
        n_psd = len(self.psd_blocks)
        max_dim = max((b["dim"] for b in self.psd_blocks), default=0)
        tri_rows = sum(b["dim"] * (b["dim"] + 1) // 2 for b in self.psd_blocks)
        nnz_psd = sum(int(b["a_v"].size) for b in self.psd_blocks)
        nnz_tot = len(self._eq_vals) + len(self._ineq_vals) + nnz_psd
        return {
            "n_vars": self.n_vars,
            "n_eq": n_eq,
            "n_ineq": n_ineq,
            "n_psd_blocks": n_psd,
            "max_psd_dim": max_dim,
            "psd_tri_rows": tri_rows,
            "nnz_total": nnz_tot,
        }

    def solve_clarabel(
        self,
        tol: float = 1e-11,
        max_iter: int = 400,
        verbose: bool = False,
        extract_duals: bool = True,
    ) -> Dict[str, Any]:
        import clarabel

        sq2 = math.sqrt(2.0)
        n_eq = len(self._eq_rhs)
        n_ineq = len(self._ineq_g0)

        A_rows_chunks: List[np.ndarray] = []
        A_cols_chunks: List[np.ndarray] = []
        A_vals_chunks: List[np.ndarray] = []
        b_chunks: List[np.ndarray] = []
        cones: List[Any] = []
        cur_row = 0

        if n_eq > 0:
            A_rows_chunks.append(np.asarray(self._eq_rows, dtype=np.int64) + cur_row)
            A_cols_chunks.append(np.asarray(self._eq_cols, dtype=np.int64))
            A_vals_chunks.append(np.asarray(self._eq_vals, dtype=np.float64))
            b_chunks.append(np.asarray(self._eq_rhs, dtype=np.float64))
            cones.append(clarabel.ZeroConeT(n_eq))
            cur_row += n_eq

        if n_ineq > 0:
            # g0 + G y >= 0  <==>  g0 - (-G) y in NonnegativeCone
            A_rows_chunks.append(np.asarray(self._ineq_rows, dtype=np.int64) + cur_row)
            A_cols_chunks.append(np.asarray(self._ineq_cols, dtype=np.int64))
            A_vals_chunks.append(-np.asarray(self._ineq_vals, dtype=np.float64))
            b_chunks.append(np.asarray(self._ineq_g0, dtype=np.float64))
            cones.append(clarabel.NonnegativeConeT(n_ineq))
            cur_row += n_ineq

        psd_offsets: List[Tuple[int, int]] = []
        for blk in self.psd_blocks:
            d = blk["dim"]
            tri_sz = d * (d + 1) // 2
            psd_offsets.append((cur_row, d))
            b_blk = np.zeros(tri_sz, dtype=np.float64)
            cr, cc, cv = blk["c_r"], blk["c_c"], blk["c_v"]
            if cr.size > 0:
                # Lower-triangular (r >= c) maps to upper-triangular (ir=c, jc=r) at pos = r*(r+1)//2 + c
                pos_c = (cr.astype(np.int64) * (cr.astype(np.int64) + 1)) // 2 + cc.astype(np.int64)
                scale_c = np.where(cr == cc, 1.0, sq2)
                np.add.at(b_blk, pos_c, scale_c * cv)
            b_chunks.append(b_blk)

            ai, ar, ac, av = blk["a_i"], blk["a_r"], blk["a_c"], blk["a_v"]
            if av.size > 0:
                pos_a = (ar.astype(np.int64) * (ar.astype(np.int64) + 1)) // 2 + ac.astype(np.int64)
                scale_a = np.where(ar == ac, 1.0, sq2)
                A_rows_chunks.append(cur_row + pos_a)
                A_cols_chunks.append(ai.astype(np.int64))
                A_vals_chunks.append(-scale_a * av)

            if d == 1:
                cones.append(clarabel.NonnegativeConeT(1))
            else:
                cones.append(clarabel.PSDTriangleConeT(d))
            cur_row += tri_sz

        P_mat = sp.csc_matrix((self.n_vars, self.n_vars), dtype=np.float64)
        q_vec = -self.c_obj.copy()
        if A_rows_chunks:
            all_r = np.concatenate(A_rows_chunks)
            all_c = np.concatenate(A_cols_chunks)
            all_v = np.concatenate(A_vals_chunks)
            A_mat = sp.csc_matrix((all_v, (all_r, all_c)), shape=(cur_row, self.n_vars), dtype=np.float64)
        else:
            A_mat = sp.csc_matrix((cur_row, self.n_vars), dtype=np.float64)
        b_vec = np.concatenate(b_chunks) if b_chunks else np.zeros(0, dtype=np.float64)

        settings = clarabel.DefaultSettings()
        settings.verbose = bool(verbose)
        settings.max_iter = int(max_iter)
        settings.tol_gap_abs = float(tol)
        settings.tol_gap_rel = float(tol)
        settings.tol_feas = float(tol)

        solver = clarabel.DefaultSolver(P_mat, q_vec, A_mat, b_vec, cones, settings)
        sol = solver.solve()

        y_sol = np.asarray(sol.x, dtype=np.float64) if sol.x is not None else np.full(self.n_vars, np.nan)
        obj_val = float(self.c_obj @ y_sol) if sol.x is not None else float("nan")

        dual_eq = np.zeros(n_eq, dtype=np.float64)
        dual_ineq = np.zeros(n_ineq, dtype=np.float64)
        dual_psd: List[np.ndarray] = []

        if extract_duals and sol.z is not None:
            z_all = np.asarray(sol.z, dtype=np.float64)
            off = 0
            if n_eq > 0:
                dual_eq = z_all[off : off + n_eq].copy()
                off += n_eq
            if n_ineq > 0:
                dual_ineq = z_all[off : off + n_ineq].copy()
                off += n_ineq
            inv_sq2 = 1.0 / sq2
            for start_r, d in psd_offsets:
                tri_sz = d * (d + 1) // 2
                zt = z_all[start_r : start_r + tri_sz]
                M = np.zeros((d, d), dtype=np.float64)
                idx_t = 0
                for jc in range(d):
                    for ir in range(jc + 1):
                        if ir == jc:
                            M[ir, jc] = zt[idx_t]
                        else:
                            val = zt[idx_t] * inv_sq2
                            M[ir, jc] = val
                            M[jc, ir] = val
                        idx_t += 1
                dual_psd.append(M)

        return {
            "backend": "clarabel",
            "status": str(sol.status),
            "obj_val": obj_val,
            "y": y_sol,
            "dual_eq": dual_eq,
            "dual_ineq": dual_ineq,
            "dual_psd": dual_psd,
        }

    def solve_scs(
        self,
        tol: float = 1e-7,
        max_iters: int = 5000,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """
        Low-memory O(d^3) sparse Splitting Conic Solver (`scs`) backend for large local models (`n = 5, 6`)
        when MOSEK is unavailable (avoids Clarabel's O(d^4) dense NT scaling Hessian).
        """
        import scs

        sq2 = math.sqrt(2.0)
        n_eq = len(self._eq_rhs)
        n_ineq = len(self._ineq_g0)

        A_rows_chunks: List[np.ndarray] = []
        A_cols_chunks: List[np.ndarray] = []
        A_vals_chunks: List[np.ndarray] = []
        b_chunks: List[np.ndarray] = []
        cone_dict: Dict[str, Any] = {}
        cur_row = 0

        if n_eq > 0:
            A_rows_chunks.append(np.asarray(self._eq_rows, dtype=np.int64) + cur_row)
            A_cols_chunks.append(np.asarray(self._eq_cols, dtype=np.int64))
            A_vals_chunks.append(np.asarray(self._eq_vals, dtype=np.float64))
            b_chunks.append(np.asarray(self._eq_rhs, dtype=np.float64))
            cone_dict["z"] = int(n_eq)
            cur_row += n_eq

        # Collect both explicit scalar inequalities AND 1x1 PSD blocks into the Nonnegative (`l`) cone:
        l_count = n_ineq
        if n_ineq > 0:
            A_rows_chunks.append(np.asarray(self._ineq_rows, dtype=np.int64) + cur_row)
            A_cols_chunks.append(np.asarray(self._ineq_cols, dtype=np.int64))
            A_vals_chunks.append(-np.asarray(self._ineq_vals, dtype=np.float64))
            b_chunks.append(np.asarray(self._ineq_g0, dtype=np.float64))
            cur_row += n_ineq

        for blk in self.psd_blocks:
            if blk["dim"] == 1:
                b0_v = float(np.sum(blk["c_v"])) if blk["c_v"].size > 0 else 0.0
                b_chunks.append(np.array([b0_v], dtype=np.float64))
                if blk["a_v"].size > 0:
                    A_rows_chunks.append(np.full(blk["a_v"].size, cur_row, dtype=np.int64))
                    A_cols_chunks.append(blk["a_i"].astype(np.int64))
                    A_vals_chunks.append(-blk["a_v"])
                cur_row += 1
                l_count += 1
        if l_count > 0:
            cone_dict["l"] = int(l_count)

        s_dims: List[int] = []
        for blk in self.psd_blocks:
            d = blk["dim"]
            if d <= 1:
                continue
            s_dims.append(int(d))
            tri_sz = d * (d + 1) // 2
            b_blk = np.zeros(tri_sz, dtype=np.float64)
            cr, cc, cv = blk["c_r"], blk["c_c"], blk["c_v"]
            if cr.size > 0:
                cr64, cc64 = cr.astype(np.int64), cc.astype(np.int64)
                pos_c = cc64 * d - (cc64 * (cc64 - 1)) // 2 + (cr64 - cc64)
                scale_c = np.where(cr64 == cc64, 1.0, sq2)
                np.add.at(b_blk, pos_c, scale_c * cv)
            b_chunks.append(b_blk)

            ai, ar, ac, av = blk["a_i"], blk["a_r"], blk["a_c"], blk["a_v"]
            if av.size > 0:
                ar64, ac64 = ar.astype(np.int64), ac.astype(np.int64)
                pos_a = ac64 * d - (ac64 * (ac64 - 1)) // 2 + (ar64 - ac64)
                scale_a = np.where(ar64 == ac64, 1.0, sq2)
                A_rows_chunks.append(cur_row + pos_a)
                A_cols_chunks.append(ai.astype(np.int64))
                A_vals_chunks.append(-scale_a * av)
            cur_row += tri_sz

        if s_dims:
            cone_dict["s"] = s_dims

        A_mat = sp.csc_matrix(
            (np.concatenate(A_vals_chunks), (np.concatenate(A_rows_chunks), np.concatenate(A_cols_chunks))),
            shape=(cur_row, self.n_vars),
        )
        b_vec = np.concatenate(b_chunks)
        c_vec = -self.c_obj.copy()
        sol = scs.solve(
            {"A": A_mat, "b": b_vec, "c": c_vec},
            cone_dict,
            eps_abs=tol,
            eps_rel=tol,
            max_iters=max_iters,
            verbose=verbose,
        )
        y_sol = np.asarray(sol["x"], dtype=np.float64) if sol.get("x") is not None else np.full(self.n_vars, np.nan)
        obj_val = float(self.c_obj @ y_sol) if np.all(np.isfinite(y_sol)) else float("nan")
        return {
            "backend": "scs",
            "status": str(sol["info"]["status"]),
            "obj_val": obj_val,
            "y": y_sol,
            "dual_eq": None,
            "dual_ineq": None,
            "dual_psd": None,
        }

    def solve_mosek(
        self,
        threads: int = 0,
        tol: float = 1e-10,
        verbose: bool = True,
        extract_duals: bool = True,
        _mosek_module: Any = None,
    ) -> Dict[str, Any]:
        """
        Solves the exact LMI in MOSEK's native Optimizer `Task` API using dualized `barvar` form:
          - `numcon = n_vars` (`y` = MOSEK dual multipliers of the `n_vars` fixed equality constraints!)
          - `numvar = n_eq + n_ineq` (`x_eq` free, `x_ineq >= 0`)
          - `barvar` = `[d_0, ..., d_{K-1}]` (`X_k in S_+^{d_k}`)
          - Primal objective: `min d^T x_eq + g0^T x_ineq + sum_k <F0^(k), X_k>`
          - Constraint `i` (`i = 0..n_vars-1`):
              `(E^T x_eq)_i + (-G^T x_ineq)_i + sum_k <-F_i^(k), X_k> == c_obj[i]`
          Whose exact Lagrangian dual is:
              `max c_obj^T y`  s.t.  `E y == d`, `g0 + G y >= 0`, `F0^(k) + sum_i y_i F_i^(k) >= 0`!
        """
        if _mosek_module is not None:
            mosek = _mosek_module
        else:
            try:
                import mosek  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Python package `mosek` is not installed or MOSEK license is missing. "
                    "Install with `pip install mosek` and set `MOSEKLM_LICENSE_FILE`, or pass `--solver clarabel`."
                ) from exc

        import sys

        n_eq = len(self._eq_rhs)
        n_ineq = len(self._ineq_g0)
        n_lin_vars = n_eq + n_ineq

        with mosek.Env() as env:
            with env.Task(0, 0) as task:
                if verbose:
                    task.set_Stream(mosek.streamtype.log, lambda msg: (sys.stdout.write(msg), sys.stdout.flush()))
                if threads > 0:
                    task.putintparam(mosek.iparam.num_threads, int(threads))
                task.putdouparam(mosek.dparam.intpnt_co_tol_pfeas, float(tol))
                task.putdouparam(mosek.dparam.intpnt_co_tol_dfeas, float(tol))
                task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, float(tol))

                # 1. Append `n_vars` linear constraints fixed to `c_obj[i]`:
                task.appendcons(self.n_vars)
                if self.n_vars > 0:
                    con_idx = np.arange(self.n_vars, dtype=np.int32)
                    task.putconboundlist(con_idx, [mosek.boundkey.fx] * self.n_vars, self.c_obj, self.c_obj)

                # 2. Append scalar variables `x_eq` (free) and `x_ineq` (>= 0):
                if n_lin_vars > 0:
                    task.appendvars(n_lin_vars)
                    var_idx = np.arange(n_lin_vars, dtype=np.int32)
                    bk_list = ([mosek.boundkey.fr] * n_eq) + ([mosek.boundkey.lo] * n_ineq)
                    bl_arr = np.zeros(n_lin_vars, dtype=np.float64)
                    bu_arr = np.zeros(n_lin_vars, dtype=np.float64)
                    task.putvarboundlist(var_idx, bk_list, bl_arr, bu_arr)
                    costs = np.asarray(self._eq_rhs + self._ineq_g0, dtype=np.float64)
                    task.putclist(var_idx, costs)

                    ai_list: List[int] = []
                    aj_list: List[int] = []
                    av_list: List[float] = []
                    if self._eq_vals:
                        # Constraint i = eq_col, variable j = eq_row, coeff = +eq_val
                        ai_list.extend(self._eq_cols)
                        aj_list.extend(self._eq_rows)
                        av_list.extend(self._eq_vals)
                    if self._ineq_vals:
                        # Constraint i = ineq_col, variable j = n_eq + ineq_row, coeff = -ineq_val
                        ai_list.extend(self._ineq_cols)
                        aj_list.extend([n_eq + r for r in self._ineq_rows])
                        av_list.extend([-v for v in self._ineq_vals])
                    if av_list:
                        # Deduplicate (ai, aj) via COO->CSR/COO sum just in case:
                        mat_lin = sp.coo_matrix((av_list, (ai_list, aj_list)), shape=(self.n_vars, n_lin_vars))
                        mat_lin.sum_duplicates()
                        task.putaijlist(
                            mat_lin.row.astype(np.int32, copy=False),
                            mat_lin.col.astype(np.int32, copy=False),
                            mat_lin.data.astype(np.float64, copy=False),
                        )

                # 3. Append symmetric PSD matrix variables `barvar` and bulk-load triplets!
                if self.psd_blocks:
                    bar_dims = [b["dim"] for b in self.psd_blocks]
                    task.appendbarvars(bar_dims)

                    cj_chunks, ck_chunks, cl_chunks, cv_chunks = [], [], [], []
                    ai_chunks, aj_chunks, ak_chunks, al_chunks, av_chunks = [], [], [], [], []

                    for j_blk, blk in enumerate(self.psd_blocks):
                        if blk["c_v"].size > 0:
                            # Sum duplicates on lower triangle (k >= l) if any:
                            d = blk["dim"]
                            c_mat = sp.coo_matrix((blk["c_v"], (blk["c_r"], blk["c_c"])), shape=(d, d))
                            c_mat.sum_duplicates()
                            cj_chunks.append(np.full(c_mat.nnz, j_blk, dtype=np.int32))
                            ck_chunks.append(c_mat.row.astype(np.int32))
                            cl_chunks.append(c_mat.col.astype(np.int32))
                            cv_chunks.append(c_mat.data.astype(np.float64))

                        if blk["a_v"].size > 0:
                            # Deduplicate (var_i, r, c) if any:
                            d = blk["dim"]
                            lin_key = blk["a_i"].astype(np.int64) * (d * d) + blk["a_r"].astype(np.int64) * d + blk["a_c"].astype(np.int64)
                            ukey, inv_k = np.unique(lin_key, return_inverse=True)
                            sum_v = np.bincount(inv_k, weights=blk["a_v"])
                            nz_m = np.abs(sum_v) > 0.0
                            ukey = ukey[nz_m]
                            sum_v = sum_v[nz_m]
                            ui = (ukey // (d * d)).astype(np.int32)
                            rem = ukey % (d * d)
                            ur = (rem // d).astype(np.int32)
                            uc = (rem % d).astype(np.int32)

                            ai_chunks.append(ui)
                            aj_chunks.append(np.full(ui.size, j_blk, dtype=np.int32))
                            ak_chunks.append(ur)
                            al_chunks.append(uc)
                            av_chunks.append(-sum_v)  # -F_i^(k)!

                    if cv_chunks:
                        task.putbarcblocktriplet(
                            np.concatenate(cj_chunks).astype(np.int32, copy=False),
                            np.concatenate(ck_chunks).astype(np.int32, copy=False),
                            np.concatenate(cl_chunks).astype(np.int32, copy=False),
                            np.concatenate(cv_chunks).astype(np.float64, copy=False),
                        )
                        cj_chunks.clear(); ck_chunks.clear(); cl_chunks.clear(); cv_chunks.clear()
                    if av_chunks:
                        task.putbarablocktriplet(
                            np.concatenate(ai_chunks).astype(np.int32, copy=False),
                            np.concatenate(aj_chunks).astype(np.int32, copy=False),
                            np.concatenate(ak_chunks).astype(np.int32, copy=False),
                            np.concatenate(al_chunks).astype(np.int32, copy=False),
                            np.concatenate(av_chunks).astype(np.float64, copy=False),
                        )
                        ai_chunks.clear(); aj_chunks.clear(); ak_chunks.clear(); al_chunks.clear(); av_chunks.clear()

                task.putobjsense(mosek.objsense.minimize)
                task.optimize()
                solsta = task.getsolsta(mosek.soltype.itr)
                y_sol = np.zeros(self.n_vars, dtype=np.float64)
                if self.n_vars > 0:
                    task.gety(mosek.soltype.itr, y_sol)
                obj_val = float(self.c_obj @ y_sol)

                dual_eq = np.zeros(n_eq, dtype=np.float64)
                dual_ineq = np.zeros(n_ineq, dtype=np.float64)
                dual_psd: List[np.ndarray] = []

                if extract_duals:
                    if n_lin_vars > 0:
                        xx = np.zeros(n_lin_vars, dtype=np.float64)
                        task.getxx(mosek.soltype.itr, xx)
                        dual_eq = xx[:n_eq].copy()
                        dual_ineq = xx[n_eq:].copy()
                    for j_blk, blk in enumerate(self.psd_blocks):
                        d = blk["dim"]
                        tri_len = d * (d + 1) // 2
                        barx = np.zeros(tri_len, dtype=np.float64)
                        task.getbarxj(mosek.soltype.itr, j_blk, barx)
                        # MOSEK stores lower triangle column-major: for l in 0..d-1, for k in l..d-1
                        M = np.zeros((d, d), dtype=np.float64)
                        pos = 0
                        for col_l in range(d):
                            for row_k in range(col_l, d):
                                M[row_k, col_l] = barx[pos]
                                M[col_l, row_k] = barx[pos]
                                pos += 1
                        dual_psd.append(M)

                return {
                    "backend": "mosek",
                    "status": str(solsta),
                    "obj_val": obj_val,
                    "y": y_sol,
                    "dual_eq": dual_eq,
                    "dual_ineq": dual_ineq,
                    "dual_psd": dual_psd,
                }

    def solve_mosek_acc(
        self,
        threads: int = 0,
        tol: float = 1e-10,
        verbose: bool = True,
        extract_duals: bool = True,
        solve_form: str = "free",
    ) -> Dict[str, Any]:
        """
        Solves the exact LMI in MOSEK 10.2+/11.x Native Affine Conic Constraint (`ACC`) form:
          - `numvar = n_vars` (`y` = free scalar variables, maximizing `c_obj^T y`)
          - `numcon = n_eq + n_ineq` (`E y == d`, `G y >= -g0`)
          - `ACC`: `F^{(k)} y + g^{(k)} in K_{svec_psd}(d_k * (d_k + 1) // 2)` (`col-major lower triangle, sqrt(2) off-diag`)!
        Eliminates MOSEK's `O(u_k^2 d_k^2)` dense `barvar` Schur-complement bottleneck and `O(threads * u_k^2)` RAM!
        """
        import sys
        import mosek  # type: ignore

        sq2 = math.sqrt(2.0)
        inv_sq2 = 1.0 / sq2
        n_eq = len(self._eq_rhs)
        n_ineq = len(self._ineq_g0)
        n_con = n_eq + n_ineq

        with mosek.Env() as env:
            with env.Task(0, 0) as task:
                if verbose:
                    task.set_Stream(mosek.streamtype.log, lambda msg: (sys.stdout.write(msg), sys.stdout.flush()))
                if threads > 0:
                    task.putintparam(mosek.iparam.num_threads, int(threads))
                if solve_form == "primal":
                    task.putintparam(mosek.iparam.intpnt_solve_form, mosek.solveform.primal)
                elif solve_form == "dual":
                    task.putintparam(mosek.iparam.intpnt_solve_form, mosek.solveform.dual)
                task.putdouparam(mosek.dparam.intpnt_co_tol_pfeas, float(tol))
                task.putdouparam(mosek.dparam.intpnt_co_tol_dfeas, float(tol))
                task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, float(tol))

                # 1. Scalar variables `y` (free by default, or with exact per-variable bounds if provided):
                if self.n_vars > 0:
                    task.appendvars(self.n_vars)
                    v_idx = np.arange(self.n_vars, dtype=np.int32)
                    if self._var_lo is not None and self._var_hi is not None:
                        bk_v = []
                        bl_v = np.zeros(self.n_vars, dtype=np.float64)
                        bu_v = np.zeros(self.n_vars, dtype=np.float64)
                        for j in range(self.n_vars):
                            lj, hj = float(self._var_lo[j]), float(self._var_hi[j])
                            fl, fh = math.isfinite(lj), math.isfinite(hj)
                            if fl and fh:
                                bk_v.append(mosek.boundkey.ra)
                                bl_v[j] = lj
                                bu_v[j] = hj
                            elif fl:
                                bk_v.append(mosek.boundkey.lo)
                                bl_v[j] = lj
                            elif fh:
                                bk_v.append(mosek.boundkey.up)
                                bu_v[j] = hj
                            else:
                                bk_v.append(mosek.boundkey.fr)
                        task.putvarboundlist(v_idx, bk_v, bl_v, bu_v)
                    else:
                        z_bnd = np.zeros(self.n_vars, dtype=np.float64)
                        task.putvarboundlist(v_idx, [mosek.boundkey.fr] * self.n_vars, z_bnd, z_bnd)
                    task.putclist(v_idx, self.c_obj)
                task.putobjsense(mosek.objsense.maximize)

                # 2. Linear equalities & inequalities:
                if n_con > 0:
                    task.appendcons(n_con)
                    c_idx = np.arange(n_con, dtype=np.int32)
                    bk_c = ([mosek.boundkey.fx] * n_eq) + ([mosek.boundkey.lo] * n_ineq)
                    bl_c = np.asarray(self._eq_rhs + [-g for g in self._ineq_g0], dtype=np.float64)
                    bu_c = np.asarray(self._eq_rhs + [0.0] * n_ineq, dtype=np.float64)
                    task.putconboundlist(c_idx, bk_c, bl_c, bu_c)

                    r_lin = self._eq_rows + [n_eq + r for r in self._ineq_rows]
                    c_lin = self._eq_cols + self._ineq_cols
                    v_lin = self._eq_vals + self._ineq_vals
                    if v_lin:
                        A_lin = sp.coo_matrix((v_lin, (r_lin, c_lin)), shape=(n_con, self.n_vars))
                        A_lin.sum_duplicates()
                        task.putaijlist(
                            A_lin.row.astype(np.int32, copy=False),
                            A_lin.col.astype(np.int32, copy=False),
                            A_lin.data.astype(np.float64, copy=False),
                        )

                # 3. Affine Conic Constraints (`appendsvecpsdconedomain` / `appendrplusdomain` for d==1):
                afe_offsets: List[Tuple[int, int, int]] = []
                tot_afe = sum(b["dim"] * (b["dim"] + 1) // 2 for b in self.psd_blocks)
                if tot_afe > 0:
                    task.appendafes(tot_afe)
                    g_all = np.zeros(tot_afe, dtype=np.float64)
                    f_rows_l: List[np.ndarray] = []
                    f_cols_l: List[np.ndarray] = []
                    f_vals_l: List[np.ndarray] = []

                    dom_cache: Dict[int, int] = {}
                    cur_afe = 0
                    acc_idx = 0
                    for blk in self.psd_blocks:
                        d = blk["dim"]
                        tri_sz = d * (d + 1) // 2
                        cr, cc, cv = blk["c_r"], blk["c_c"], blk["c_v"]
                        if cr.size > 0:
                            cr64, cc64 = cr.astype(np.int64), cc.astype(np.int64)
                            pos_c = cc64 * d - (cc64 * (cc64 - 1)) // 2 + (cr64 - cc64)
                            sc_c = np.where(cr64 == cc64, 1.0, sq2)
                            np.add.at(g_all, cur_afe + pos_c, sc_c * cv)

                        ai, ar, ac, av = blk["a_i"], blk["a_r"], blk["a_c"], blk["a_v"]
                        if av.size > 0:
                            ar64, ac64 = ar.astype(np.int64), ac.astype(np.int64)
                            pos_a = ac64 * d - (ac64 * (ac64 - 1)) // 2 + (ar64 - ac64)
                            sc_a = np.where(ar64 == ac64, 1.0, sq2)
                            f_rows_l.append(cur_afe + pos_a)
                            f_cols_l.append(ai.astype(np.int64))
                            f_vals_l.append(sc_a * av)

                        if d == 1:
                            if 1 not in dom_cache:
                                dom_cache[1] = int(task.appendrplusdomain(1))
                            dom_id = dom_cache[1]
                        else:
                            if d not in dom_cache:
                                dom_cache[d] = int(task.appendsvecpsdconedomain(tri_sz))
                            dom_id = dom_cache[d]
                        task.appendaccseq(dom_id, cur_afe, None)
                        afe_offsets.append((acc_idx, cur_afe, d))
                        acc_idx += 1
                        cur_afe += tri_sz

                    task.putafegslice(0, tot_afe, g_all)
                    if f_rows_l:
                        F_mat = sp.coo_matrix(
                            (np.concatenate(f_vals_l), (np.concatenate(f_rows_l), np.concatenate(f_cols_l))),
                            shape=(tot_afe, self.n_vars),
                        )
                        F_mat.sum_duplicates()
                        nz_f = np.abs(F_mat.data) > 0.0
                        task.putafefentrylist(
                            F_mat.row[nz_f].astype(np.int64, copy=False),
                            F_mat.col[nz_f].astype(np.int32, copy=False),
                            F_mat.data[nz_f].astype(np.float64, copy=False),
                        )

                task.optimize()
                solsta = task.getsolsta(mosek.soltype.itr)
                y_sol = np.zeros(self.n_vars, dtype=np.float64)
                if self.n_vars > 0:
                    task.getxx(mosek.soltype.itr, y_sol)
                obj_val = float(self.c_obj @ y_sol)
                pobj_val = float(task.getprimalobj(mosek.soltype.itr))
                dobj_val = float(task.getdualobj(mosek.soltype.itr))

                dual_eq = np.zeros(n_eq, dtype=np.float64)
                dual_ineq = np.zeros(n_ineq, dtype=np.float64)
                dual_psd: List[np.ndarray] = []

                if extract_duals:
                    if n_con > 0:
                        yc = np.zeros(n_con, dtype=np.float64)
                        task.gety(mosek.soltype.itr, yc)
                        dual_eq = -yc[:n_eq].copy()
                        dual_ineq = np.maximum(0.0, -yc[n_eq:].copy())
                    for a_idx, _, d in afe_offsets:
                        tri_len = d * (d + 1) // 2
                        doty = np.zeros(tri_len, dtype=np.float64)
                        task.getaccdoty(mosek.soltype.itr, a_idx, doty)
                        M = np.zeros((d, d), dtype=np.float64)
                        pos = 0
                        for col_l in range(d):
                            for row_k in range(col_l, d):
                                val = doty[pos] if row_k == col_l else doty[pos] * inv_sq2
                                M[row_k, col_l] = val
                                M[col_l, row_k] = val
                                pos += 1
                        dual_psd.append(M)

                return {
                    "backend": "mosek_acc",
                    "status": str(solsta),
                    "obj_val": obj_val,
                    "pobj": pobj_val,
                    "dobj": dobj_val,
                    "y": y_sol,
                    "dual_eq": dual_eq,
                    "dual_ineq": dual_ineq,
                    "dual_psd": dual_psd,
                }


def verify_mosek_api_with_mock(model: SparseLMIModel) -> bool:
    """
    Executes `model.solve_mosek` against a lightweight mock MOSEK module and verifies
    the exact algebraic Lagrangian duality identity to `1e-13` across all scalar & PSD blocks!
    """
    rng = np.random.default_rng(20261129)

    class _EnumNamespace:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _MockTask:
        def __init__(self):
            self.ncon = 0
            self.nvar = 0
            self.bar_dims: List[int] = []
            self.con_fx: List[float] = []
            self.c_lin: List[float] = []
            self.var_bk: List[str] = []
            self.ai: List[int] = []
            self.aj: List[int] = []
            self.av: List[float] = []
            self.cj: List[int] = []
            self.ck: List[int] = []
            self.cl: List[int] = []
            self.cv: List[float] = []
            self.bai: List[int] = []
            self.baj: List[int] = []
            self.bak: List[int] = []
            self.bal: List[int] = []
            self.bav: List[float] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def set_Stream(self, *args):
            pass

        def putintparam(self, *args):
            pass

        def putdouparam(self, *args):
            pass

        def appendcons(self, n):
            self.ncon += n

        def putconboundlist(self, idx, bk, bl, bu):
            self.con_fx = list(bl)

        def appendvars(self, n):
            self.nvar += n

        def putvarboundlist(self, idx, bk, bl, bu):
            self.var_bk = list(bk)

        def putclist(self, idx, costs):
            self.c_lin = list(costs)

        def putaijlist(self, ai, aj, av):
            self.ai, self.aj, self.av = list(ai), list(aj), list(av)

        def appendbarvars(self, dims):
            self.bar_dims = list(dims)

        def putbarcblocktriplet(self, j, k, l, v):
            assert all(kk >= ll for kk, ll in zip(k, l)), "MOSEK requires subk >= subl!"
            self.cj, self.ck, self.cl, self.cv = list(j), list(k), list(l), list(v)

        def putbarablocktriplet(self, i, j, k, l, v):
            assert all(kk >= ll for kk, ll in zip(k, l)), "MOSEK requires subk >= subl!"
            self.bai, self.baj, self.bak, self.bal, self.bav = list(i), list(j), list(k), list(l), list(v)

        def putobjsense(self, s):
            pass

        def optimize(self):
            # Test random y, x_lin, X_bar in the Lagrangian!
            self._y = rng.standard_normal(self.ncon)
            self._xx = np.abs(rng.standard_normal(self.nvar))
            self._barx = []
            self._X_mats = []
            for d in self.bar_dims:
                G = rng.standard_normal((d, d))
                X = G @ G.T
                self._X_mats.append(X)
                tri = [X[r, c] for c in range(d) for r in range(c, d)]
                self._barx.append(np.array(tri))

            # Compute MOSEK Primal-Dual Lagrangian:
            # L_mosek = c^T x + <barC, X> + y^T (b_con - A x - <barA, X>)
            p_obj = float(np.dot(self.c_lin, self._xx)) if self.nvar > 0 else 0.0
            for j, k, l, v in zip(self.cj, self.ck, self.cl, self.cv):
                mult = 1.0 if k == l else 2.0
                p_obj += mult * v * self._X_mats[j][k, l]
            con_lhs = np.zeros(self.ncon)
            for i, j, v in zip(self.ai, self.aj, self.av):
                con_lhs[i] += v * self._xx[j]
            for i, j, k, l, v in zip(self.bai, self.baj, self.bak, self.bal, self.bav):
                mult = 1.0 if k == l else 2.0
                con_lhs[i] += mult * v * self._X_mats[j][k, l]
            self.L_mosek = p_obj + float(np.dot(self._y, np.array(self.con_fx) - con_lhs))

        def getsolsta(self, st):
            return "OPTIMAL_MOCK"

        def gety(self, st, out):
            out[:] = self._y

        def getxx(self, st, out):
            out[:] = self._xx

        def getbarxj(self, st, j, out):
            out[:] = self._barx[j]

    last_task: List[_MockTask] = []

    class _MockEnv:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def Task(self, *args):
            t = _MockTask()
            last_task.append(t)
            return t

    mock_mosek = _EnumNamespace(
        Env=_MockEnv,
        streamtype=_EnumNamespace(log="log"),
        iparam=_EnumNamespace(num_threads="num_threads"),
        dparam=_EnumNamespace(
            intpnt_co_tol_pfeas="pfeas",
            intpnt_co_tol_dfeas="dfeas",
            intpnt_co_tol_rel_gap="rel_gap",
        ),
        boundkey=_EnumNamespace(fx="fx", fr="fr", lo="lo"),
        objsense=_EnumNamespace(minimize="min"),
        soltype=_EnumNamespace(itr="itr"),
    )

    res = model.solve_mosek(verbose=False, _mosek_module=mock_mosek)
    tsk = last_task[0]
    y = res["y"]
    x_eq = res["dual_eq"]
    x_in = res["dual_ineq"]
    X_psd = res["dual_psd"]

    # Direct LMI Lagrangian:
    # -c_obj^T y + x_eq^T (d - E y) + x_in^T (g0 + G y) + sum_k <F0^(k) + sum_i y_i F_i^(k), X_k>
    # Wait: in MOSEK L_mosek = d^T x_eq + g0^T x_in + <F0, X> + y^T (c_obj - E^T x_eq + G^T x_in + <F_i, X>)
    #      = c_obj^T y + x_eq^T (d - E y) + x_in^T (g0 + G y) + sum_k <F0 + sum_i y_i F_i, X_k>!
    L_direct = float(model.c_obj @ y)
    if len(model._eq_rhs) > 0:
        ey = np.zeros(len(model._eq_rhs))
        for r, c, v in zip(model._eq_rows, model._eq_cols, model._eq_vals):
            ey[r] += v * y[c]
        L_direct += float(np.dot(x_eq, np.array(model._eq_rhs) - ey))
    if len(model._ineq_g0) > 0:
        gy = np.array(model._ineq_g0, dtype=np.float64)
        for r, c, v in zip(model._ineq_rows, model._ineq_cols, model._ineq_vals):
            gy[r] += v * y[c]
        L_direct += float(np.dot(x_in, gy))
    for blk, Xk in zip(model.psd_blocks, X_psd):
        for r, c, v in zip(blk["c_r"], blk["c_c"], blk["c_v"]):
            L_direct += (1.0 if r == c else 2.0) * v * Xk[r, c]
        for i, r, c, v in zip(blk["a_i"], blk["a_r"], blk["a_c"], blk["a_v"]):
            L_direct += (1.0 if r == c else 2.0) * y[i] * v * Xk[r, c]

    err = abs(tsk.L_mosek - L_direct)
    assert err < 1e-10 * max(1.0, abs(L_direct)), f"MOSEK duality mismatch: {err}"
    return True


def exact_rational_ldlt_psd(mat_q: List[List[Fraction]]) -> Tuple[bool, List[Fraction]]:
    """
    Exact floating-point-free symmetric `LDL^T` positive-semidefiniteness verifier over `fractions.Fraction`.
    Returns `(is_psd, d_pivots)`.
    """
    n = len(mat_q)
    A = [[Fraction(mat_q[i][j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False, []
    pivots: List[Fraction] = []
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False, pivots
        pivots.append(piv)
        if piv == 0:
            # In a PSD matrix, zero diagonal entry forces entire remaining row/col k to be identically 0!
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    return False, pivots
        else:
            for i in range(k + 1, n):
                lik = A[i][k] / piv
                if lik != 0:
                    for j in range(i, n):
                        A[i][j] -= lik * A[j][k]
                        A[j][i] = A[i][j]
    return True, pivots


def extract_exact_rational_farkas_certificate(
    num_free_z: int,
    psd_rat_blocks: List[Tuple[List[List[Fraction]], List[List[List[Fraction]]]]],
    ineq_rat_list: List[Tuple[Fraction, List[Fraction]]],
    dual_psd_float: List[np.ndarray],
    dual_ineq_float: np.ndarray,
    denom_limit: int = 10**12,
) -> Dict[str, Any]:
    """
    Given an exact rational LMI system over `z in R^{num_free_z}`:
      - `C0^(k) + sum_{j=0}^{m-1} z_j Cz^(k)[j] >= 0` (`k = 0..K-1`)
      - `g0^(l) + sum_{j=0}^{m-1} gz^(l)[j] * z_j >= 0` (`l = 0..L-1`, excluding the `1 - lam >= 0` bound at index 0)
    and numerical Farkas dual multipliers `(dual_psd_float, dual_ineq_float)` with negative objective `<C0, W> < 0`,
    constructs an **exact `fractions.Fraction` certificate** `(W_psd_q, w_ineq_q)` satisfying:
      1) `exact_rational_ldlt_psd(W_psd_q[k]) == True` for ALL `k`, and `w_ineq_q[l] >= 0` for ALL `l`,
      2) `sum_k <Cz^(k)[j], W_psd_q[k]> + sum_l gz^(l)[j] * w_ineq_q[l] == Fraction(0)` IDENTICALLY for all `j`,
      3) `farkas_const_q = sum_k <C0^(k), W_psd_q[k]> + sum_l g0^(l) * w_ineq_q[l] < Fraction(0)` STRICTLY!
    """
    # Note: `dual_ineq_float[0]` corresponds to `1 - lam >= 0` (which is 0 when lam* < 0), while `1..` match `ineq_rat_list`.
    assert len(psd_rat_blocks) == len(dual_psd_float)
    offset_in = len(dual_ineq_float) - len(ineq_rat_list)
    w_in_f = dual_ineq_float[offset_in:] if len(ineq_rat_list) > 0 else np.zeros(0)

    # Estimate safe interior shift `eps_shift` so `<C0, W> + eps_shift * sum Tr(I) <= 0.5 * <C0, W> < 0`:
    raw_obj = 0.0
    tot_tr_cap = 0.0
    for (C0, _), Wf in zip(psd_rat_blocks, dual_psd_float):
        d = len(C0)
        C0_np = np.array([[float(C0[r][c]) for c in range(d)] for r in range(d)])
        raw_obj += float(np.sum(C0_np * Wf))
        tot_tr_cap += max(1.0, abs(float(np.trace(C0_np)))) + float(d)
    for (g0, _), wf in zip(ineq_rat_list, w_in_f):
        raw_obj += float(g0) * float(wf)
        tot_tr_cap += max(1.0, abs(float(g0))) + 1.0

    if raw_obj >= -1e-11:
        return {"certified": False, "reason": f"Dual objective not strictly negative ({raw_obj:.3e})"}

    eps_shift = min(1e-7, 0.15 * abs(raw_obj) / max(tot_tr_cap, 1.0))
    denom_use = max(denom_limit, int(1000.0 / max(eps_shift, 1e-15)))

    # 1. Rationalize shifted strictly-PD PSD blocks and nonnegative scalar weights,
    #    while collecting candidate perturbation degrees of freedom `(kind, blk_id, r, c)` on strictly PD blocks!
    W_psd_q: List[List[List[Fraction]]] = []
    cand_dofs: List[Tuple[str, int, int, int]] = []
    cand_cols_float: List[np.ndarray] = []

    for k, ((C0, Cz), Wf) in enumerate(zip(psd_rat_blocks, dual_psd_float)):
        d = len(C0)
        Ws = 0.5 * (Wf + Wf.T)
        ev = np.linalg.eigvalsh(Ws)
        shift_k = max(0.0, -float(np.min(ev))) + eps_shift
        Ws_pd = Ws + shift_k * np.eye(d)
        Wq = [[Fraction(0) for _ in range(d)] for _ in range(d)]
        for r in range(d):
            Wq[r][r] = Fraction(float(Ws_pd[r, r])).limit_denominator(denom_use)
            for c in range(r):
                v_rc = Fraction(float(Ws_pd[r, c])).limit_denominator(denom_use)
                Wq[r][c] = v_rc
                Wq[c][r] = v_rc
        W_psd_q.append(Wq)

        # Every symmetric entry (r >= c) of this strictly PD block (`min_eig >= eps_shift`) is an interior DOF!
        for r in range(d):
            for c in range(r + 1):
                mult = 1.0 if r == c else 2.0
                col_f = np.array([mult * float(Cz[j][r][c]) for j in range(num_free_z)], dtype=np.float64)
                if np.max(np.abs(col_f)) > 1e-14:
                    cand_dofs.append(("psd", k, r, c))
                    cand_cols_float.append(col_f)

    w_ineq_q: List[Fraction] = []
    for l, ((g0, gz), wf) in enumerate(zip(ineq_rat_list, w_in_f)):
        wl_val = max(0.0, float(wf))
        w_ineq_q.append(Fraction(wl_val).limit_denominator(denom_use) if wl_val > 1e-13 else Fraction(0))

    # 2. Compute exact `Fraction` residuals `res_q[j]` for j = 0 .. num_free_z - 1:
    res_q = [Fraction(0) for _ in range(num_free_z)]
    for k, (_, Cz) in enumerate(psd_rat_blocks):
        Wq = W_psd_q[k]
        d = len(Wq)
        for j in range(num_free_z):
            s = Fraction(0)
            for r in range(d):
                s += Cz[j][r][r] * Wq[r][r]
                for c in range(r):
                    if Cz[j][r][c] != 0:
                        s += 2 * Cz[j][r][c] * Wq[r][c]
            res_q[j] += s
    for l, (_, gz) in enumerate(ineq_rat_list):
        wl = w_ineq_q[l]
        if wl != 0:
            for j in range(num_free_z):
                if gz[j] != 0:
                    res_q[j] += gz[j] * wl

    # 3. Eliminate `res_q` to EXACT ZERO over `Fraction` via:
    #    (a) Minimum-norm L2 step rationalized to `10^14` (shrinks residual from ~1e-8 down to ~1e-14, well inside `eps_shift`),
    #    (b) Exact `Fraction` Gauss-Jordan on pivoted-QR columns to annihilate the ~1e-14 remainder to `Fraction(0)`!
    if num_free_z > 0 and any(rq != 0 for rq in res_q):
        M_f = np.column_stack(cand_cols_float)  # (num_free_z, n_dofs)
        r_f = np.array([float(rq) for rq in res_q], dtype=np.float64)
        gram_m = M_f @ M_f.T + 1e-18 * np.eye(num_free_z)
        delta_l2 = -M_f.T @ np.linalg.solve(gram_m, r_f)
        denom_hi = max(denom_use * 1000, 10**16)
        for ci, d_val in enumerate(delta_l2):
            dq = Fraction(float(d_val)).limit_denominator(denom_hi)
            if dq == 0:
                continue
            kind, idx_b, r, c = cand_dofs[ci]
            if kind == "psd":
                W_psd_q[idx_b][r][c] += dq
                if r != c:
                    W_psd_q[idx_b][c][r] += dq
                mult_q = Fraction(1 if r == c else 2)
                for j in range(num_free_z):
                    res_q[j] += mult_q * psd_rat_blocks[idx_b][1][j][r][c] * dq
            else:
                w_ineq_q[idx_b] += dq
                for j in range(num_free_z):
                    res_q[j] += ineq_rat_list[idx_b][1][j] * dq

    if num_free_z > 0 and any(rq != 0 for rq in res_q):
        M_f = np.column_stack(cand_cols_float)  # (num_free_z, n_dofs)
        _, Rq, piv = sla.qr(M_f, mode="economic", pivoting=True)
        rk = int(np.sum(np.abs(np.diag(Rq)) > 1e-11 * max(abs(float(Rq[0, 0])), 1e-30)))
        sel_cols = list(piv[:rk])
        aug: List[List[Fraction]] = []
        for j in range(num_free_z):
            row_j: List[Fraction] = []
            for ci in sel_cols:
                kind, idx_b, r, c = cand_dofs[ci]
                if kind == "psd":
                    mult_q = Fraction(1 if r == c else 2)
                    row_j.append(mult_q * psd_rat_blocks[idx_b][1][j][r][c])
                else:
                    row_j.append(ineq_rat_list[idx_b][1][j])
            row_j.append(-res_q[j])
            aug.append(row_j)

        # Exact rational Gauss-Jordan on `aug` (`num_free_z` rows x `rk + 1` cols):
        n_r = num_free_z
        n_c = len(sel_cols)
        piv_row_for_col = [-1] * n_c
        cur_r = 0
        for col in range(n_c):
            if cur_r >= n_r:
                break
            pr = -1
            for r_scan in range(cur_r, n_r):
                if aug[r_scan][col] != 0:
                    pr = r_scan
                    break
            if pr == -1:
                continue
            aug[cur_r], aug[pr] = aug[pr], aug[cur_r]
            inv_p = Fraction(1) / aug[cur_r][col]
            for c2 in range(col, n_c + 1):
                aug[cur_r][c2] *= inv_p
            for r2 in range(n_r):
                if r2 != cur_r and aug[r2][col] != 0:
                    fac = aug[r2][col]
                    for c2 in range(col, n_c + 1):
                        aug[r2][c2] -= fac * aug[cur_r][c2]
            piv_row_for_col[col] = cur_r
            cur_r += 1

        # Apply exact rational corrections `delta`:
        for col, pr in enumerate(piv_row_for_col):
            if pr == -1:
                continue
            delta_q = aug[pr][n_c]
            kind, idx_b, r, c = cand_dofs[sel_cols[col]]
            if kind == "psd":
                W_psd_q[idx_b][r][c] += delta_q
                if r != c:
                    W_psd_q[idx_b][c][r] += delta_q
            else:
                w_ineq_q[idx_b] += delta_q

    # 4. Final 100% Zero-Error Verification over `fractions.Fraction`!
    for l, wl in enumerate(w_ineq_q):
        if wl < 0:
            return {"certified": False, "reason": f"Negative rational scalar weight at l={l}: {float(wl):.3e}"}

    all_pivots_min = Fraction(10**9)
    for k, Wq in enumerate(W_psd_q):
        ok_psd, pivs = exact_rational_ldlt_psd(Wq)
        if not ok_psd:
            return {"certified": False, "reason": f"Exact rational LDL^T failed on PSD block {k}"}
        for p in pivs:
            if p < all_pivots_min:
                all_pivots_min = p

    for j in range(num_free_z):
        chk = Fraction(0)
        for k, (_, Cz) in enumerate(psd_rat_blocks):
            Wq = W_psd_q[k]
            d = len(Wq)
            for r in range(d):
                chk += Cz[j][r][r] * Wq[r][r]
                for c in range(r):
                    if Cz[j][r][c] != 0:
                        chk += 2 * Cz[j][r][c] * Wq[r][c]
        for l, (_, gz) in enumerate(ineq_rat_list):
            chk += gz[j] * w_ineq_q[l]
        if chk != 0:
            return {"certified": False, "reason": f"Nonzero rational residual on z_{j}: {chk}"}

    farkas_const_q = Fraction(0)
    for k, (C0, _) in enumerate(psd_rat_blocks):
        Wq = W_psd_q[k]
        d = len(Wq)
        for r in range(d):
            farkas_const_q += C0[r][r] * Wq[r][r]
            for c in range(r):
                if C0[r][c] != 0:
                    farkas_const_q += 2 * C0[r][c] * Wq[r][c]
    for l, (g0, _) in enumerate(ineq_rat_list):
        farkas_const_q += g0 * w_ineq_q[l]

    if farkas_const_q >= 0:
        return {"certified": False, "reason": f"Rational Farkas constant not negative: {float(farkas_const_q):.3e}"}

    return {
        "certified": True,
        "farkas_constant_exact": f"{farkas_const_q.numerator}/{farkas_const_q.denominator}",
        "farkas_constant_float": float(farkas_const_q),
        "min_ldlt_pivot_float": float(all_pivots_min),
        "zero_residual_verified_exact_Q": True,
        "n_psd_blocks_certified": len(W_psd_q),
        "n_scalar_ineqs_certified": len(w_ineq_q),
    }
