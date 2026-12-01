"""
Symplectic-Wreath Terwilliger Moment SDP & Partial-Transpose Moment Hierarchy
for General (Stabilizer and Non-Stabilizer) Quantum Codes and AME(n, D) States
in Even Characteristic Local Dimension D in {2, 4}.

Uses exact rational RREF to eliminate linearly dependent equality constraints,
strips identically-zero rows/columns from every irreducible block, and solves
the strictly feasible Slater-regularized eigenvalue maximization problem:
    max_{x in [-1, 1]^d, lam}  lam
    s.t.  B_alpha(x) - lam * I >= 0   for all active blocks alpha,
          A_rref * x == b_rref.
If lam* < 0, no AME(n, D) state can exist; if lam* >= 0, the relaxation is feasible.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import math
from typing import Dict, List, Tuple, Any
import numpy as np
import cvxpy as cp


def multinomial(params: Tuple[int, ...]) -> int:
    total = sum(params)
    res = math.factorial(total)
    for p in params:
        res //= math.factorial(p)
    return res


def binom(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def beta_bin_terw(i0: int, j0: int, k: int, n0: int, t0: int) -> int:
    s = 0
    for u in range(t0, n0 - k + 1):
        term = (
            binom(u, t0)
            * binom(n0 - 2 * k, n0 - k - u)
            * binom(n0 - k - u, i0 - u)
            * binom(n0 - k - u, j0 - u)
        )
        if (t0 - u) & 1:
            s -= term
        else:
            s += term
    return s


class SymplecticTerwilligerAlgebra:
    def __init__(self, n: int, D: int = 4):
        assert D in (2, 4)
        self.n = n
        self.D = D
        self.q = D * D
        self.qm1 = self.q - 1
        self.val_com = 0 if D == 2 else 6
        self.val_anti = 2 if D == 2 else 8

        self.tuples: List[Tuple[int, int, int, int, int, int]] = []
        for a00 in range(n + 1):
            for a10 in range(n - a00 + 1):
                for a01 in range(n - a00 - a10 + 1):
                    for p in range(n - a00 - a10 - a01 + 1):
                        rem = n - a00 - a10 - a01 - p
                        if D == 2:
                            self.tuples.append((a00, a10, a01, p, 0, rem))
                        else:
                            for c in range(rem + 1):
                                self.tuples.append((a00, a10, a01, p, c, rem - c))

        self.tuple_to_idx = {t: idx for idx, t in enumerate(self.tuples)}
        self.gammas: List[int] = []
        for (a00, a10, a01, p, c, u) in self.tuples:
            non_zero_sites = a10 + a01 + p + c + u
            g = (
                multinomial((a00, a10, a01, p, c, u))
                * (self.qm1 ** non_zero_sites)
                * ((self.val_com ** c) if c > 0 else 1)
                * ((self.val_anti ** u) if u > 0 else 1)
            )
            self.gammas.append(g)

        assert sum(self.gammas) == (self.q ** (2 * n))
        self.blocks = self._precompute_blocks()

    def _precompute_blocks(self) -> List[Dict[str, Any]]:
        n, D, qm1 = self.n, self.D, self.qm1
        c_eq_0 = qm1
        c_com_0 = qm1 * self.val_com
        c_anti_0 = qm1 * self.val_anti

        compositions = (
            [(n0, n - n0, 0) for n0 in range(n + 1)]
            if D == 2
            else [(n0, n1, n - n0 - n1) for n0 in range(n + 1) for n1 in range(n - n0 + 1)]
        )

        blocks = []
        for (n0, n1, n2) in compositions:
            for k in range(n0 // 2 + 1):
                dim = n0 - 2 * k + 1
                coeff_mats: Dict[int, np.ndarray] = {}
                for t_idx, (a00, a10, a01, p, c, u) in enumerate(self.tuples):
                    if a00 + a10 + a01 > n0:
                        continue
                    t_total = p + c + u
                    if t_total < n1 + n2:
                        continue
                    t0 = t_total - n1 - n2
                    i0 = a10 + t0
                    j0 = a01 + t0
                    if not (k <= i0 <= n0 - k and k <= j0 <= n0 - k):
                        continue
                    b_val = beta_bin_terw(i0, j0, k, n0, t0)
                    if b_val == 0:
                        continue

                    scalar_split = 0
                    for p1 in range(max(0, n1 - c - u), min(p, n1) + 1):
                        for c1 in range(max(0, n1 - p1 - u), min(c, n1 - p1) + 1):
                            u1 = n1 - p1 - c1
                            if u1 < 0 or u1 > u:
                                continue
                            w1 = multinomial((p1, c1, u1))
                            if D == 2:
                                eig1 = (-1) ** u1
                                p0, c0, u0 = p - p1, 0, u - u1
                                w0 = multinomial((p0, c0, u0)) * (c_eq_0 ** p0) * (c_anti_0 ** u0)
                                scalar_split += w1 * eig1 * w0
                            else:
                                eig1 = (-2) ** u1
                                rem_p, rem_c, rem_u = p - p1, c - c1, u - u1
                                for p2 in range(max(0, n2 - rem_c - rem_u), min(rem_p, n2) + 1):
                                    for c2 in range(max(0, n2 - p2 - rem_u), min(rem_c, n2 - p2) + 1):
                                        u2 = n2 - p2 - c2
                                        if u2 < 0 or u2 > rem_u:
                                            continue
                                        w2 = multinomial((p2, c2, u2))
                                        eig2 = ((-3) ** c2) * (2 ** u2)
                                        p0, c0, u0 = rem_p - p2, rem_c - c2, rem_u - u2
                                        w0 = (
                                            multinomial((p0, c0, u0))
                                            * (c_eq_0 ** p0)
                                            * (c_com_0 ** c0)
                                            * (c_anti_0 ** u0)
                                        )
                                        scalar_split += w1 * eig1 * w2 * eig2 * w0

                    if scalar_split == 0:
                        continue
                    total_entry = b_val * (qm1 ** (a10 + a01)) * scalar_split
                    if total_entry != 0:
                        mat = coeff_mats.get(t_idx)
                        if mat is None:
                            mat = np.zeros((dim, dim), dtype=object)
                            coeff_mats[t_idx] = mat
                        mat[i0 - k, j0 - k] = int(mat[i0 - k, j0 - k]) + int(total_entry)

                blocks.append({"sector": (n0, n1, n2, k), "dim": dim, "coeff_mats": coeff_mats})
        return blocks


def exact_rational_rref(rows: List[Tuple[Dict[int, Fraction], Fraction]], num_vars: int):
    """
    Exact rational Gaussian elimination over Q on sparse equations sum_j row[j] x_j == rhs.
    Returns (is_consistent, indep_rows), where indep_rows is a list of (dict_coeffs, rhs).
    """
    work = [( dict(r), Fraction(rhs) ) for r, rhs in rows]
    pivots: Dict[int, Tuple[Dict[int, Fraction], Fraction]] = {}

    for coeffs, rhs in work:
        # Eliminate existing pivots
        for pcol in sorted(pivots.keys()):
            if pcol in coeffs and coeffs[pcol] != 0:
                factor = coeffs[pcol]
                p_coeffs, p_rhs = pivots[pcol]
                for k, v in p_coeffs.items():
                    coeffs[k] = coeffs.get(k, Fraction(0)) - factor * v
                    if coeffs[k] == 0:
                        del coeffs[k]
                rhs -= factor * p_rhs

        # Clean zeros
        coeffs = {k: v for k, v in coeffs.items() if v != 0}
        if not coeffs:
            if rhs != 0:
                return False, []
            continue

        # New pivot
        lead = min(coeffs.keys())
        inv_lead = Fraction(1, 1) / coeffs[lead]
        coeffs = {k: v * inv_lead for k, v in coeffs.items()}
        rhs = rhs * inv_lead
        # Back-substitute into existing pivots to keep RREF clean
        for opcol, (op_coeffs, op_rhs) in list(pivots.items()):
            if lead in op_coeffs and op_coeffs[lead] != 0:
                f = op_coeffs[lead]
                for k, v in coeffs.items():
                    op_coeffs[k] = op_coeffs.get(k, Fraction(0)) - f * v
                    if op_coeffs[k] == 0:
                        del op_coeffs[k]
                pivots[opcol] = (op_coeffs, op_rhs - f * rhs)
        pivots[lead] = (coeffs, rhs)

    indep = [pivots[k] for k in sorted(pivots.keys())]
    return True, indep


def solve_ame_moment_sdp(
    n: int,
    D: int = 4,
    include_complement_psd: bool = True,
    include_pt_identities: bool = True,
    extra_stabilizer_bounds: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    m0 = n // 2
    delta = m0 + 1
    D_pow_n = D ** n

    # 1. Exact AME Weight Enumerators A_0.A_n
    A_exact = []
    for k_wt in range(n + 1):
        val = 0
        for r in range(k_wt + 1):
            purity_scaled = D ** (r - min(r, n - r))
            val += ((-1) ** (k_wt - r)) * binom(n - r, k_wt - r) * binom(n, r) * purity_scaled
        A_exact.append(val)
        if A_exact[k_wt] < 0:
            return {
                "n": n,
                "D": D,
                "feasible": False,
                "reason": f"negative_weight_enumerator A_{k_wt} = {A_exact[k_wt]}",
                "lambda_opt": -1.0,
                "status": "infeasible_enumerator",
                "num_canon_vars": 0,
                "num_indep_eqs": 0,
                "num_reduced_free_vars": 0,
                "num_active_blocks": 0,
            }

    # 2. Canonical free variables under u-even, pure-code zeros, and S_3 commuting-triple symmetry
    canon_keys: List[Tuple[int, Tuple[int, int, int], int, int]] = []
    key_to_var_idx: Dict[Tuple[int, Tuple[int, int, int], int, int], int] = {}
    tuple_to_var_idx: List[int] = [-1] * len(alg.tuples)

    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if u & 1:
            continue
        i = a10 + p + c + u
        j = a01 + p + c + u
        k = a10 + a01 + c + u
        if (0 < i < delta) or (0 < j < delta) or (0 < k < delta):
            continue
        ckey = (a00, tuple(sorted((a10, a01, p))), c, u)
        v_idx = key_to_var_idx.get(ckey)
        if v_idx is None:
            v_idx = len(canon_keys)
            key_to_var_idx[ckey] = v_idx
            canon_keys.append(ckey)
        tuple_to_var_idx[t_idx] = v_idx

    num_vars = len(canon_keys)

    # 3. Collect ALL linear equations over Q and run exact rational RREF.
    eq_rows: List[Tuple[Dict[int, Fraction], Fraction]] = []

    # x_{0,0}^{0,0,0} == 1
    v0 = key_to_var_idx[(n, (0, 0, 0), 0, 0)]
    eq_rows.append(({v0: Fraction(1)}, Fraction(1)))

    # Fixed A_k for k >= delta
    for k_wt in range(delta, n + 1):
        t_k0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
        vk = tuple_to_var_idx[t_k0]
        eq_rows.append(({vk: Fraction(1)}, Fraction(A_exact[k_wt], alg.gammas[t_k0])))

    # Projector row-sum (s=0) and Partial-Transpose Moment Identities (s=1.min(m0, j))
    for j_wt in range(delta, n + 1):
        u_groups: Dict[int, List[int]] = {}
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01 + p + c + u) == j_wt and tuple_to_var_idx[t_idx] != -1:
                u_groups.setdefault(u, []).append(t_idx)

        # s = 0
        row0: Dict[int, Fraction] = {}
        for t_list in u_groups.values():
            for ti in t_list:
                vi = tuple_to_var_idx[ti]
                row0[vi] = row0.get(vi, Fraction(0)) + Fraction(alg.gammas[ti])
        t_0j = alg.tuple_to_idx[(n - j_wt, 0, j_wt, 0, 0, 0)]
        vj = tuple_to_var_idx[t_0j]
        row0[vj] = row0.get(vj, Fraction(0)) - Fraction(D_pow_n * alg.gammas[t_0j])
        eq_rows.append((row0, Fraction(0)))

        if include_pt_identities:
            for s in range(1, min(m0, j_wt) + 1):
                rows_s: Dict[int, Fraction] = {}
                for u_val, t_list in u_groups.items():
                    k_bin = sum(
                        ((-1) ** r) * binom(u_val, r) * binom(j_wt - u_val, s - r)
                        for r in range(min(s, u_val) + 1)
                    )
                    if k_bin != 0:
                        for ti in t_list:
                            vi = tuple_to_var_idx[ti]
                            rows_s[vi] = rows_s.get(vi, Fraction(0)) + Fraction(k_bin * alg.gammas[ti])
                if rows_s:
                    eq_rows.append((rows_s, Fraction(0)))

    consistent, indep_eqs = exact_rational_rref(eq_rows, num_vars)
    if not consistent:
        return {
            "n": n,
            "D": D,
            "feasible": False,
            "reason": "linear_equations_inconsistent_over_Q",
            "lambda_opt": -1.0,
            "status": "infeasible_linear_Q",
            "num_canon_vars": num_vars,
            "num_indep_eqs": len(eq_rows),
            "num_reduced_free_vars": 0,
            "num_active_blocks": 0,
        }

    # Express pivot variables in terms of truly free parameter vector z of dimension (num_vars - len(indep_eqs))!
    # THIS ELIMINATES ALL EQUALITY CONSTRAINTS COMPLETELY SO THE SDP HAS ZERO REDUNDANT EQUATIONS AND STRICT INTERIOR.
    pivot_cols = [ min(c.keys()) for c, _ in indep_eqs ]
    pivot_set = set(pivot_cols)
    free_cols = [j for j in range(num_vars) if j not in pivot_set]
    free_col_to_z = {col: idx for idx, col in enumerate(free_cols)}
    num_z = len(free_cols)

    # x[v] = const_vec_rat[v] + sum_{fz} M_af_rat[v][fz] * z[fz]  (EXACT over Q to prevent float-zero dust magnification.)
    const_vec_rat = [Fraction(0) for _ in range(num_vars)]
    M_af_rat = [[Fraction(0) for _ in range(num_z)] for _ in range(num_vars)]
    const_vec = np.zeros(num_vars, dtype=np.float64)
    M_af = np.zeros((num_vars, num_z), dtype=np.float64)
    for col, z_idx in free_col_to_z.items():
        M_af_rat[col][z_idx] = Fraction(1)
        M_af[col, z_idx] = 1.0
    for coeffs, rhs in indep_eqs:
        pcol = min(coeffs.keys())
        const_vec_rat[pcol] = rhs
        const_vec[pcol] = float(rhs)
        for col, val in coeffs.items():
            if col != pcol:
                zf = free_col_to_z[col]
                M_af_rat[pcol][zf] = -val
                M_af[pcol, zf] = -float(val)

    z = cp.Variable(num_z) if num_z > 0 else None
    lam = cp.Variable()
    x_aff = const_vec if z is None else (const_vec + M_af @ z)

    constraints = []
    if z is not None:
        constraints.append(x_aff >= -1.0)
        constraints.append(x_aff <= 1.0)
    constraints.append(lam <= 1.0)

    if extra_stabilizer_bounds:
        # For stabilizer codes: 0 <= x(t) <= x_{i,0}
        constraints.append(x_aff >= 0.0)
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            vi = tuple_to_var_idx[t_idx]
            if vi != -1:
                i_wt = a10 + p + c + u
                ti0 = alg.tuple_to_idx[(n - i_wt, i_wt, 0, 0, 0, 0)]
                vi0 = tuple_to_var_idx[ti0]
                if vi != vi0:
                    constraints.append(x_aff[vi] <= x_aff[vi0])

    def build_active_block(is_comp: bool, blk: Dict[str, Any]):
        dim = blk["dim"]
        coeff_mats = blk["coeff_mats"]
        # Build exact rational C0_rat and Cz_rat so identically-zero rows/blocks are detected with ZERO float noise.
        C0_rat = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
        Cz_rat = [[[Fraction(0) for _ in range(dim)] for _ in range(dim)] for _ in range(num_z)]

        for t_idx, cmat in coeff_mats.items():
            vi = tuple_to_var_idx[t_idx]
            if not is_comp:
                if vi == -1:
                    continue
                c_v = const_vec_rat[vi]
                for rw in range(dim):
                    for cl in range(dim):
                        entry = int(cmat[rw, cl]) + int(cmat[cl, rw])  # 2 * sym(cmat)
                        if entry != 0:
                            if c_v != 0:
                                C0_rat[rw][cl] += c_v * entry
                            for fz in range(num_z):
                                m_vf = M_af_rat[vi][fz]
                                if m_vf != 0:
                                    Cz_rat[fz][rw][cl] += m_vf * entry
            else:
                a00, a10, a01, p, c, u = alg.tuples[t_idx]
                k_wt = a10 + a01 + c + u
                tk0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
                vk0 = tuple_to_var_idx[tk0]
                for rw in range(dim):
                    for cl in range(dim):
                        entry = int(cmat[rw, cl]) + int(cmat[cl, rw])
                        if entry == 0:
                            continue
                        if vk0 != -1:
                            if const_vec_rat[vk0] != 0:
                                C0_rat[rw][cl] += const_vec_rat[vk0] * entry
                            for fz in range(num_z):
                                if M_af_rat[vk0][fz] != 0:
                                    Cz_rat[fz][rw][cl] += M_af_rat[vk0][fz] * entry
                        if vi != -1:
                            if const_vec_rat[vi] != 0:
                                C0_rat[rw][cl] -= const_vec_rat[vi] * entry
                            for fz in range(num_z):
                                if M_af_rat[vi][fz] != 0:
                                    Cz_rat[fz][rw][cl] -= M_af_rat[vi][fz] * entry

        active = []
        for rw in range(dim):
            row_nz = any(C0_rat[rw][cl] != 0 for cl in range(dim)) or any(
                Cz_rat[fz][rw][cl] != 0 for fz in range(num_z) for cl in range(dim)
            )
            if row_nz:
                active.append(rw)
        if not active:
            return None

        d_sub = len(active)
        C0_sub = np.array([[0.5 * float(C0_rat[r1][r2]) for r2 in active] for r1 in active], dtype=np.float64)
        Cz_sub = np.array(
            [[[0.5 * float(Cz_rat[fz][r1][r2]) for r2 in active] for r1 in active] for fz in range(num_z)],
            dtype=np.float64,
        ) if num_z > 0 else np.zeros((0, d_sub, d_sub), dtype=np.float64)

        scale = max(float(np.max(np.abs(C0_sub))), float(np.max(np.abs(Cz_sub))) if num_z > 0 else 0.0)
        if scale == 0.0:
            return None
        C0_sub = 0.5 * (C0_sub + C0_sub.T) / scale
        if num_z > 0:
            Cz_sub = 0.5 * (Cz_sub + np.swapaxes(Cz_sub, 1, 2)) / scale
        return C0_sub, Cz_sub

    active_blocks_count = 0
    for blk in alg.blocks:
        res_g = build_active_block(False, blk)
        if res_g is not None:
            C0_sub, Cz_sub = res_g
            d_sub = C0_sub.shape[0]
            mat_expr = C0_sub + sum(z[fz] * Cz_sub[fz] for fz in range(num_z)) if num_z > 0 else C0_sub
            constraints.append(mat_expr - lam * np.eye(d_sub) >> 0)
            active_blocks_count += 1

        if include_complement_psd:
            res_gc = build_active_block(True, blk)
            if res_gc is not None:
                C0_sub, Cz_sub = res_gc
                d_sub = C0_sub.shape[0]
                mat_expr = C0_sub + sum(z[fz] * Cz_sub[fz] for fz in range(num_z)) if num_z > 0 else C0_sub
                constraints.append(mat_expr - lam * np.eye(d_sub) >> 0)
                active_blocks_count += 1

    prob = cp.Problem(cp.Maximize(lam), constraints)
    try:
        prob.solve(solver=cp.CLARABEL, verbose=verbose, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    except Exception:
        prob.solve(solver=cp.SCS, verbose=verbose, eps=1e-9, max_iters=50000)

    lam_val = float(lam.value) if lam.value is not None else float("nan")
    x_sol = None
    if lam.value is not None:
        x_sol = (const_vec + M_af @ z.value).tolist() if num_z > 0 else const_vec.tolist()

    return {
        "n": n,
        "D": D,
        "delta": delta,
        "status": prob.status,
        "lambda_opt": lam_val,
        "feasible": lam_val >= -1e-8,
        "num_canon_vars": num_vars,
        "num_indep_eqs": len(indep_eqs),
        "num_reduced_free_vars": num_z,
        "num_active_blocks": active_blocks_count,
        "x_sol": x_sol,
    }


if __name__ == "__main__":
    print("=== 1. Benchmark on Known NON-EXISTENT Qubit AME States ===")
    for n_test in (4, 7, 8):
        r = solve_ame_moment_sdp(n=n_test, D=2, include_complement_psd=True, include_pt_identities=True)
        print(
            f"  AME({n_test}, 2): feasible={r['feasible']} | lambda*={r['lambda_opt']:.6e} "
            f"| canon_vars={r['num_canon_vars']} -> free_z={r['num_reduced_free_vars']} | blocks={r['num_active_blocks']} ({r.get('reason', r['status'])})"
        )

    print("\n=== 2. Benchmark on Known EXISTING AME States ===")
    for (n_test, d_test) in [(5, 2), (6, 2), (4, 4), (6, 4), (7, 4)]:
        r = solve_ame_moment_sdp(n=n_test, D=d_test, include_complement_psd=True, include_pt_identities=True)
        print(
            f"  AME({n_test}, {d_test}): feasible={r['feasible']} | lambda*={r['lambda_opt']:.6e} "
            f"| canon_vars={r['num_canon_vars']} -> free_z={r['num_reduced_free_vars']} | blocks={r['num_active_blocks']}"
        )

    print("\n=== 3. TARGET OPEN PROBLEM: AME(8, 4) = ((8, 1, 5))_4 ===")
    results_84 = {}
    for (use_comp, use_pt, use_stab, label) in [
        (False, False, False, "L1_SymplecticTerwilliger_Only"),
        (True, False, False, "L1_Plus_SchurCovariance"),
        (False, True, False, "L1_Plus_35Cut_PT_Identities"),
        (True, True, False, "Full_SymplecticTerwilliger_Schur_35CutPT"),
        (True, True, True, "Full_Plus_StabilizerBounds_0<=x<=x_i0"),
    ]:
        r84 = solve_ame_moment_sdp(
            n=8,
            D=4,
            include_complement_psd=use_comp,
            include_pt_identities=use_pt,
            extra_stabilizer_bounds=use_stab,
        )
        results_84[label] = r84
        print(
            f"  [{label}]\n"
            f"     feasible = {r84['feasible']} | lambda* = {r84['lambda_opt']:.9e} | status = {r84['status']}\n"
            f"     canon_vars = {r84['num_canon_vars']} | indep_eqs = {r84['num_indep_eqs']} | free_z = {r84['num_reduced_free_vars']} | blocks = {r84['num_active_blocks']}"
        )

    with open(str(_REPO_ROOT / "certificates/sdp_symplectic_terwilliger_ame84.json"), "w") as f:
        json.dump(results_84, f, indent=2)
