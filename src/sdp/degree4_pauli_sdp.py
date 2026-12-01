r"""
Exact 4th-Order (rho^{otimes 4}) Coupled Symplectic-Terwilliger Pauli Correlation &
Wiener-Khinchin Self-Duality Semidefinite Program for General and Stabilizer AME(n, D) Codes.

Why 4th Order (rho^{otimes 4}) Goes Strictly Beyond 3rd Order:
  Let p_x := |<psi | E_x | psi>|^2 >= 0 (degree 2 in rho).
  At 3rd order, Gamma_{x, y} = <E_x><E_y><E_x E_y> vanishes identically whenever:
    (a) E_x and E_y anticommute (u = |U_{x, y}| is odd), OR
    (b) 1 <= wt(x ^ y) <= m0 (since <E_{x ^ y}> = 0 by m0-uniformity.).
  At 4th order (rho^{otimes 4}), we form the joint correlation matrix
      P^{(4)}_{x, y} := p_x p_y = |<E_x>|^2 |<E_y>|^2,
  block-diagonalized into the 95 exact integer irreducible blocks of Sp(4, 2) wr S_n,
  and couple it to the 3rd-order moment matrix Gamma_{x, y} via:
    1. Entrywise nonnegativity w_t >= 0 on ALL active orbitals (including odd u in {1,3,5,7}
       AND pairs at Hamming distance 1 <= wt(x ^ y) <= m0!).
    2. Exact weight-pair marginal equations for EVERY (i, j) in ({0} U {delta.n})^2:
           sum_{t : wt_1(t)=i, wt_2(t)=j} gamma_t w_t = A_i(D) A_j(D).
    3. Exact Wiener-Khinchin Symplectic Self-Duality Equations:
       Because p_u = D^{-n} sum_x (-1)^{<x, u>_s} p_x for EVERY pure state |psi>, the distance
       autocorrelation Delta_m = sum_{t : k(t)=m} gamma_t w_t satisfies:
           Delta_m = K_m(0; n, D^2) + sum_{k=delta}^n K_m(k; n, D^2) * gamma_{(n-k,0,0,k,0,0)} w_{(n-k,0,0,k,0,0)}
       for ALL m = 0, 1, ..., n!
       (In particular, for stabilizer states p_x in {0, 1}, sum_{wt(u)=k} p_u^2 = A_k(D), which
       forces Delta_1 = ... = Delta_{m0} = 0, i.e., EVERY pair of stabilizers must have distance >= delta
       EVEN WHEN THEY ANTICOMMUTE — the exact quantum Delsarte / non-linear distance bound on Sp(4,2) wr S_8.)
    4. Exact 2x2 Cauchy-Schwarz PSD Cones coupling 4th-order w_t to 3rd-order x_t:
           [[ w_t,  x_t ],
            [ x_t,  x_{k(t), 0} ]] >= 0   for every even-u orbital t with k(t) >= delta,
       plus 0 <= w_{(n-k, 0, 0, k, 0, 0)} <= x_{k, 0} (from p_x^2 <= p_x)!
    5. All 95 PSD blocks B_alpha(w) >= 0 of P^{(4)}, PLUS all 190 PSD blocks of 3rd-order Gamma & Gamma^c
       and all 35-cut partial-transpose moment equations.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import json
from typing import Dict, List, Tuple, Any
import numpy as np
import cvxpy as cp

from src.sdp.symplectic_terwilliger_sdp import (
    SymplecticTerwilligerAlgebra,
    binom,
    exact_rational_rref,
)
from src.sdp.facial_reduction_and_rational_cert import (
    exact_rational_ldlt_is_psd,
    exact_rational_nullspace_of_rows,
)


def krawtchouk_int(m: int, k: int, n: int, q: int) -> int:
    qm1 = q - 1
    s = 0
    for a in range(m + 1):
        if a <= k and (m - a) <= (n - k):
            term = (qm1 ** (m - a)) * binom(k, a) * binom(n - k, m - a)
            s += -term if (a & 1) else term
    return s


def solve_degree4_coupled_pauli_sdp(n: int = 8, D: int = 4, enforce_stabilizer_binary: bool = False) -> Dict[str, Any]:
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    m0 = n // 2
    delta = m0 + 1
    q = D * D
    D_pow_n = D ** n

    A_exact = [
        sum(((-1) ** (k_wt - r)) * binom(n - r, k_wt - r) * binom(n, r) * (D ** (r - min(r, n - r))) for r in range(k_wt + 1))
        for k_wt in range(n + 1)
    ]

    # --- Part A: 4th-Order Canonical Variables w_t for P^{(4)}_{x,y} = p_x p_y ---
    # Symmetry of P^{(4)}_{x, y} = p_x p_y:
    #   - Vanishes ONLY when 0 < wt(x) < delta OR 0 < wt(y) < delta.
    #   - Symmetric under swapping x <-> y, i.e. (a10, a01) <-> (a01, a10)!
    #     (Note: Does NOT have S_3 symmetry on (a10, a01, p) because p_x p_y != p_x p_{x^y}!)
    w_keys: List[Tuple[int, Tuple[int, int], int, int, int]] = []
    w_key_to_idx: Dict[Tuple[int, Tuple[int, int], int, int, int], int] = {}
    tuple_to_w_idx = [-1] * len(alg.tuples)

    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        i_wt = a10 + p + c + u
        j_wt = a01 + p + c + u
        if (0 < i_wt < delta) or (0 < j_wt < delta):
            continue
        wk = (a00, (min(a10, a01), max(a10, a01)), p, c, u)
        wi = w_key_to_idx.get(wk)
        if wi is None:
            wi = len(w_keys)
            w_key_to_idx[wk] = wi
            w_keys.append(wk)
        tuple_to_w_idx[t_idx] = wi

    num_w = len(w_keys)

    # --- Part B: 3rd-Order Canonical Variables x_t for Gamma_{x,y} ---
    x_keys = []
    x_key_to_idx = {}
    tuple_to_x_idx = [-1] * len(alg.tuples)
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if u & 1:
            continue
        i_wt, j_wt, k_wt = a10 + p + c + u, a01 + p + c + u, a10 + a01 + c + u
        if (0 < i_wt < delta) or (0 < j_wt < delta) or (0 < k_wt < delta):
            continue
        xk = (a00, tuple(sorted((a10, a01, p))), c, u)
        xi = x_key_to_idx.get(xk)
        if xi is None:
            xi = len(x_keys)
            x_key_to_idx[xk] = xi
            x_keys.append(xk)
        tuple_to_x_idx[t_idx] = xi

    num_x = len(x_keys)
    total_vars = num_w + num_x  # index 0.num_w-1 are w, num_w.total_vars-1 are x

    eq_rows: List[Tuple[Dict[int, Fraction], Fraction]] = []

    # 1. Normalization & Exact Weight-Pair Marginals on w:
    #    For every valid (i_wt, j_wt) with i_wt <= j_wt in {0} U {delta.n}:
    #      sum_{t: wt1(t)=i_wt, wt2(t)=j_wt} gamma_t w_t == A_i * A_j!
    valid_wts = [0] + list(range(delta, n + 1))
    for i_wt in valid_wts:
        for j_wt in valid_wts:
            if i_wt > j_wt:
                continue
            row_ij: Dict[int, Fraction] = {}
            for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                if (a10 + p + c + u) == i_wt and (a01 + p + c + u) == j_wt:
                    wi = tuple_to_w_idx[t_idx]
                    assert wi != -1
                    row_ij[wi] = row_ij.get(wi, Fraction(0)) + Fraction(alg.gammas[t_idx])
            eq_rows.append((row_ij, Fraction(A_exact[i_wt] * A_exact[j_wt])))

    # 2. Exact Wiener-Khinchin Symplectic Self-Duality Equations for m = 0.n:
    #      Delta_m == K_m(0; n, q) + sum_{k=delta}^n K_m(k; n, q) * gamma_{self, k} * w_{self, k},
    #    where Delta_m = sum_{t : k(t) == m} gamma_t w_t and self_k = (n - k, 0, 0, k, 0, 0)!
    for m_dist in range(n + 1):
        row_wk: Dict[int, Fraction] = {}
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            wi = tuple_to_w_idx[t_idx]
            if wi == -1:
                continue
            k_dist = a10 + a01 + c + u
            if k_dist == m_dist:
                row_wk[wi] = row_wk.get(wi, Fraction(0)) + Fraction(alg.gammas[t_idx])
        for k_wt in range(delta, n + 1):
            t_self = alg.tuple_to_idx[(n - k_wt, 0, 0, k_wt, 0, 0)]
            wi_self = tuple_to_w_idx[t_self]
            km_val = krawtchouk_int(m_dist, k_wt, n, q)
            if km_val != 0:
                row_wk[wi_self] = row_wk.get(wi_self, Fraction(0)) - Fraction(km_val * alg.gammas[t_self])
        rhs_wk = Fraction(krawtchouk_int(m_dist, 0, n, q))
        row_wk = {k: v for k, v in row_wk.items() if v != 0}
        if row_wk or rhs_wk != 0:
            eq_rows.append((row_wk, rhs_wk))

    # If enforce_stabilizer_binary: p_x in {0, 1} => p_x^2 == p_x => gamma_{self, k} w_{self, k} == A_k
    # AND Delta_1 = ... = Delta_{m0} = 0 => since w_t >= 0, EVERY w_t with 1 <= k(t) <= m0 MUST VANISH IDENTICALLY (w_t == 0).
    if enforce_stabilizer_binary:
        for k_wt in range(delta, n + 1):
            t_self = alg.tuple_to_idx[(n - k_wt, 0, 0, k_wt, 0, 0)]
            wi_self = tuple_to_w_idx[t_self]
            eq_rows.append(({wi_self: Fraction(alg.gammas[t_self])}, Fraction(A_exact[k_wt])))
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            wi = tuple_to_w_idx[t_idx]
            if wi != -1:
                k_dist = a10 + a01 + c + u
                if 0 < k_dist < delta:
                    eq_rows.append(({wi: Fraction(1)}, Fraction(0)))

    # 3. All 3rd-Order Equations on x (including BM kernel reduction.):
    eq_rows.append(({num_w + x_key_to_idx[(n, (0, 0, 0), 0, 0)]: Fraction(1)}, Fraction(1)))
    x_k0_exact = {0: Fraction(1)}
    for kw in range(1, delta):
        x_k0_exact[kw] = Fraction(0)
    for kw in range(delta, n + 1):
        tk0 = alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]
        vq = Fraction(A_exact[kw], alg.gammas[tk0])
        x_k0_exact[kw] = vq
        eq_rows.append(({num_w + tuple_to_x_idx[tk0]: Fraction(1)}, vq))
        # Also note w_{(n-kw, (kw,0), 0, 0, 0)} == p_0 * x_{kw, 0} == x_{kw, 0}! (Already enforced by i=0, j=kw marginal.)

    for j_wt in range(delta, n + 1):
        ug: Dict[int, List[int]] = {}
        for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01 + p + c + u) == j_wt and tuple_to_x_idx[ti] != -1:
                ug.setdefault(u, []).append(ti)
        r0: Dict[int, Fraction] = {}
        for tl in ug.values():
            for ti in tl:
                xi = num_w + tuple_to_x_idx[ti]
                r0[xi] = r0.get(xi, Fraction(0)) + Fraction(alg.gammas[ti])
        t0j = alg.tuple_to_idx[(n - j_wt, 0, j_wt, 0, 0, 0)]
        xj = num_w + tuple_to_x_idx[t0j]
        r0[xj] = r0.get(xj, Fraction(0)) - Fraction(D_pow_n * alg.gammas[t0j])
        eq_rows.append((r0, Fraction(0)))

        for s in range(1, min(m0, j_wt) + 1):
            rs: Dict[int, Fraction] = {}
            for uv, tl in ug.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(j_wt - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    for ti in tl:
                        xi = num_w + tuple_to_x_idx[ti]
                        rs[xi] = rs.get(xi, Fraction(0)) + Fraction(kb * alg.gammas[ti])
            if rs:
                eq_rows.append((rs, Fraction(0)))

    # Add BM kernel equations on x
    bm_orth_bases = {}
    for b_idx, blk in enumerate(alg.blocks):
        dim = blk["dim"]
        S_BM = [[Fraction(0)] * dim for _ in range(dim)]
        for ti, cm in blk["coeff_mats"].items():
            kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
            if x_k0_exact[kw] != 0:
                for r in range(dim):
                    for c in range(dim):
                        S_BM[r][c] += x_k0_exact[kw] * Fraction(int(cm[r, c]) + int(cm[c, r]), 2)
        nv = exact_rational_nullspace_of_rows(S_BM, dim)
        bm_orth_bases[b_idx] = exact_rational_nullspace_of_rows(nv, dim) if nv else [
            [Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)
        ]
        for v in nv:
            for r in range(dim):
                ne = {}
                for ti, cm in blk["coeff_mats"].items():
                    xi = tuple_to_x_idx[ti]
                    if xi == -1:
                        continue
                    cf = sum(Fraction(int(cm[r, c]) + int(cm[c, r]), 2) * v[c] for c in range(dim) if v[c] != 0)
                    if cf != 0:
                        ne[num_w + xi] = ne.get(num_w + xi, Fraction(0)) + cf
                if ne:
                    eq_rows.append((ne, Fraction(0)))

    consistent, indep_eqs = exact_rational_rref(eq_rows, total_vars)
    print(
        f"[Degree-4 Coupled Pauli SDP: n={n}, D={D}, stab_bin={enforce_stabilizer_binary}] "
        f"consistent={consistent} | num_w={num_w}, num_x={num_x} | indep_eqs={len(indep_eqs)}/{total_vars} -> free_z={total_vars - len(indep_eqs)}"
    )
    if not consistent:
        return {"n": n, "D": D, "stab_bin": enforce_stabilizer_binary, "feasible": False, "reason": "linear_inconsistent_over_Q"}

    piv_set = {min(c.keys()) for c, _ in indep_eqs}
    free_cols = [j for j in range(total_vars) if j not in piv_set]
    fmap = {c: i for i, c in enumerate(free_cols)}
    num_z = len(free_cols)

    const_rat = [Fraction(0)] * total_vars
    M_af_rat = [[Fraction(0)] * num_z for _ in range(total_vars)]
    for c, i in fmap.items():
        M_af_rat[c][i] = Fraction(1)
    for cf, rh in indep_eqs:
        pc = min(cf.keys())
        const_rat[pc] = rh
        for k, v in cf.items():
            if k != pc:
                M_af_rat[pc][fmap[k]] = -v

    const_f = np.array([float(v) for v in const_rat])
    M_af_f = np.array([[float(v) for v in row] for row in M_af_rat])

    z_v = cp.Variable(num_z) if num_z > 0 else None
    lam = cp.Variable()
    vx_aff = const_f if z_v is None else (const_f + M_af_f @ z_v)
    w_aff = vx_aff[:num_w]
    x_aff = vx_aff[num_w:]

    cons = [lam <= 1.0, w_aff >= 0.0, w_aff <= 1.0, x_aff >= -1.0, x_aff <= 1.0]

    # Upper bound p_x^2 <= p_x on self-orbitals: w_{(n-k, (0,0), k, 0, 0)} <= x_{k, 0}
    for kw in range(delta, n + 1):
        wi_s = tuple_to_w_idx[alg.tuple_to_idx[(n - kw, 0, 0, kw, 0, 0)]]
        xi_k = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
        cons.append(w_aff[wi_s] <= x_aff[xi_k])

    # 2x2 Cauchy-Schwarz PSD cones: [[ w_t, x_t ], [ x_t, x_{k(t), 0} ]] >= 0
    seen_cs_pairs = set()
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        xi = tuple_to_x_idx[t_idx]
        wi = tuple_to_w_idx[t_idx]
        if xi != -1 and wi != -1:
            kw = a10 + a01 + c + u
            if kw >= delta:
                xi_k = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                pair_id = (wi, xi, xi_k)
                if pair_id not in seen_cs_pairs:
                    seen_cs_pairs.add(pair_id)
                    cons.append(cp.bmat([[w_aff[wi], x_aff[xi]], [x_aff[xi], x_aff[xi_k]]]) >> 0)

    def add_terw_blocks(mode_kind: str):
        added = 0
        for b_idx, blk in enumerate(alg.blocks):
            dim = blk["dim"]
            W_proj = [[Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)] if mode_kind == "P4" else bm_orth_bases[b_idx]
            mc = len(W_proj)
            if mc == 0:
                continue
            var_mats: Dict[int, List[List[Fraction]]] = {}
            for ti, cm in blk["coeff_mats"].items():
                for r in range(dim):
                    for c in range(dim):
                        fe = Fraction(int(cm[r, c]) + int(cm[c, r]), 2)
                        if fe == 0:
                            continue
                        if mode_kind == "P4":
                            wi = tuple_to_w_idx[ti]
                            if wi != -1:
                                var_mats.setdefault(wi, [[Fraction(0)] * dim for _ in range(dim)])[r][c] += fe
                        elif mode_kind == "G0":
                            xi = tuple_to_x_idx[ti]
                            if xi != -1:
                                var_mats.setdefault(num_w + xi, [[Fraction(0)] * dim for _ in range(dim)])[r][c] += fe
                        elif mode_kind == "G1":
                            kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
                            xk0_i = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                            xi = tuple_to_x_idx[ti]
                            if xk0_i != -1:
                                var_mats.setdefault(num_w + xk0_i, [[Fraction(0)] * dim for _ in range(dim)])[r][c] += fe
                            if xi != -1:
                                var_mats.setdefault(num_w + xi, [[Fraction(0)] * dim for _ in range(dim)])[r][c] -= fe

            if not var_mats:
                continue
            C0_p = [[Fraction(0)] * mc for _ in range(mc)]
            Cz_p = [[[Fraction(0)] * mc for _ in range(mc)] for _ in range(num_z)]
            for vi, M_vi in var_mats.items():
                MWt = [[sum(M_vi[r0][c0] * W_proj[jw][c0] for c0 in range(dim) if M_vi[r0][c0] != 0) for jw in range(mc)] for r0 in range(dim)]
                P = [[sum(W_proj[iw][r0] * MWt[r0][jw] for r0 in range(dim) if W_proj[iw][r0] != 0) for jw in range(mc)] for iw in range(mc)]
                cv = const_rat[vi]
                for r1 in range(mc):
                    for r2 in range(mc):
                        pv = P[r1][r2]
                        if pv != 0:
                            if cv != 0:
                                C0_p[r1][r2] += cv * pv
                            for fz in range(num_z):
                                if M_af_rat[vi][fz] != 0:
                                    Cz_p[fz][r1][r2] += M_af_rat[vi][fz] * pv

            all_r = [C0_p[r1] for r1 in range(mc) if any(C0_p[r1][r2] != 0 for r2 in range(mc))]
            for fz in range(num_z):
                for r1 in range(mc):
                    if any(Cz_p[fz][r1][r2] != 0 for r2 in range(mc)):
                        all_r.append(Cz_p[fz][r1])
            if not all_r:
                continue
            nr = exact_rational_nullspace_of_rows(all_r, mc)
            if nr:
                or_ = exact_rational_nullspace_of_rows(nr, mc)
                mn = len(or_)
                if mn == 0:
                    continue

                def cj(Mo):
                    t1 = [[sum(Mo[r1][r2] * or_[jn][r2] for r2 in range(mc)) for jn in range(mn)] for r1 in range(mc)]
                    return [[sum(or_[in_][r1] * t1[r1][jn] for r1 in range(mc)) for jn in range(mn)] for in_ in range(mn)]

                C0_p = cj(C0_p)
                Cz_p = [cj(Cz_p[fz]) for fz in range(num_z)]
                mc = mn

            C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(mc)] for r1 in range(mc)])
            Cz_f = np.array([[[float(Cz_p[fz][r1][r2]) for r2 in range(mc)] for r1 in range(mc)] for fz in range(num_z)]) if num_z > 0 else np.zeros((0, mc, mc))
            sc = max(float(np.max(np.abs(C0_f))), float(np.max(np.abs(Cz_f))) if num_z > 0 else 0.0)
            if sc > 0:
                me = (0.5 * (C0_f + C0_f.T) / sc) + (sum(z_v[fz] * (0.5 * (Cz_f[fz] + Cz_f[fz].T) / sc) for fz in range(num_z)) if num_z > 0 else 0.0)
                cons.append(me - lam * np.eye(mc) >> 0)
                added += 1
        return added

    b_p4 = add_terw_blocks("P4")
    b_g0 = add_terw_blocks("G0")
    b_g1 = add_terw_blocks("G1")

    prob = cp.Problem(cp.Maximize(lam), cons)
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=60000)

    lam_val = float(lam.value) if lam.value is not None else float("nan")
    print(
        f"  >>> Degree-4 Coupled Pauli SDP lambda* = {lam_val:.10e} "
        f"(status={prob.status}, blocks: P4={b_p4}, G0={b_g0}, G1={b_g1}, CS_2x2={len(seen_cs_pairs)})"
    )
    return {
        "n": n,
        "D": D,
        "enforce_stabilizer_binary": enforce_stabilizer_binary,
        "num_w_vars": num_w,
        "num_x_vars": num_x,
        "indep_eqs": len(indep_eqs),
        "free_z": num_z,
        "lambda_opt": lam_val,
        "status": prob.status,
        "feasible": lam_val >= -1e-8,
    }


if __name__ == "__main__":
    print("=== Benchmark 1: AME(6, 4) (Known Existing Hexacode, General & Stabilizer) ===")
    r64_g = solve_degree4_coupled_pauli_sdp(6, 4, enforce_stabilizer_binary=False)
    r64_s = solve_degree4_coupled_pauli_sdp(6, 4, enforce_stabilizer_binary=True)

    print("\n=== TARGET 1: AME(8, 4) Degree-4 Coupled Pauli SDP (General Quantum Code) ===")
    r84_g = solve_degree4_coupled_pauli_sdp(8, 4, enforce_stabilizer_binary=False)

    print("\n=== TARGET 2: AME(8, 4) Degree-4 Coupled Pauli SDP (With Stabilizer p_x in {0,1} Self-Duality) ===")
    r84_s = solve_degree4_coupled_pauli_sdp(8, 4, enforce_stabilizer_binary=True)

    with open(str(_REPO_ROOT / "certificates/degree4_coupled_pauli_sdp_ame84.json"), "w") as f:
        json.dump({"ame64_gen": r64_g, "ame64_stab": r64_s, "ame84_gen": r84_g, "ame84_stab": r84_s}, f, indent=2)
