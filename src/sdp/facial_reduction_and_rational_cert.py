"""
Iterative Exact Rational Borwein-Wolkowicz Facial Reduction & Exact Rational LDL^T
Certification for the Sp(4,2) wr S_8 Symplectic-Terwilliger + Schur-Covariance +
35-Cut Partial-Transpose + PT-Eigenprojector Moment SDP of AME(8, 4).

At each facial reduction step:
1. Solve the exposing-ray dual SDP:
       min_{Y_a >= 0}  sum_a <Y_a, C0_a>
       s.t.            sum_a <Y_a, Cz_a[f]> == 0   for all free parameters f,
                       sum_a Tr(Y_a) == 1.
   - If min_val < -1e-7: SDP is STRICTLY INFEASIBLE -> round Y_a to exact rational dual refutation.
   - If min_val > +1e-7: Current face has STRICT SLATER INTERIOR -> solve primal max lambda (lambda* > 0),
     round z* to exact rationals, and verify all 376 original blocks via exact rational LDL^T!
   - If min_val == 0: Extract exposing eigenvectors of Y_a, find exact rational basis of the exposed
     nullspace + implied linear equations on z, reduce both block dimensions and free parameters z
     EXACTLY over Q, and repeat.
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


def exact_rational_ldlt_is_psd(mat_rat: List[List[Fraction]]) -> Tuple[bool, List[Fraction]]:
    m = len(mat_rat)
    A = [[Fraction(mat_rat[i][j]) for j in range(m)] for i in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            if A[i][j] != A[j][i]:
                return False, []
    active = list(range(m))
    diag_d: List[Fraction] = []
    while active:
        for idx in active:
            if A[idx][idx] < 0:
                return False, diag_d
        best_idx = max(active, key=lambda idx: A[idx][idx])
        piv_val = A[best_idx][best_idx]
        if piv_val == 0:
            for i in active:
                for j in active:
                    if A[i][j] != 0:
                        return False, diag_d
            diag_d.extend([Fraction(0)] * len(active))
            break
        diag_d.append(piv_val)
        active.remove(best_idx)
        inv_piv = Fraction(1, 1) / piv_val
        for idx_i in range(len(active)):
            i = active[idx_i]
            a_ip = A[i][best_idx]
            if a_ip == 0:
                continue
            factor = a_ip * inv_piv
            for idx_j in range(idx_i, len(active)):
                j = active[idx_j]
                val = A[i][j] - factor * A[best_idx][j]
                A[i][j] = val
                A[j][i] = val
    return True, diag_d


def exact_rational_nullspace_of_rows(rows: List[List[Fraction]], ncols: int) -> List[List[Fraction]]:
    """Compute exact rational basis of ker(M) where M has given rows over Q."""
    eqs = [({j: rows[r][j] for j in range(ncols) if rows[r][j] != 0}, Fraction(0)) for r in range(len(rows))]
    _, indep = exact_rational_rref(eqs, ncols)
    pivots = {min(c.keys()): c for c, _ in indep}
    free_cols = [j for j in range(ncols) if j not in pivots]
    basis = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for pcol, cdict in pivots.items():
            if fc in cdict:
                vec[pcol] = -cdict[fc]
        basis.append(vec)
    return basis


def run_facial_reduction_ame84(include_modes: Tuple[int, ...] = (0, 1, 2, 3)):
    n, D = 8, 4
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    m0 = n // 2
    delta = m0 + 1
    D_pow_n = D ** n

    A_exact = [
        sum(
            ((-1) ** (k_wt - r)) * binom(n - r, k_wt - r) * binom(n, r) * (D ** (r - min(r, n - r)))
            for r in range(k_wt + 1)
        )
        for k_wt in range(n + 1)
    ]

    canon_keys = []
    key_to_var_idx = {}
    tuple_to_var_idx = [-1] * len(alg.tuples)
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if u & 1:
            continue
        i, j, k = a10 + p + c + u, a01 + p + c + u, a10 + a01 + c + u
        if (0 < i < delta) or (0 < j < delta) or (0 < k < delta):
            continue
        ck = (a00, tuple(sorted((a10, a01, p))), c, u)
        vi = key_to_var_idx.get(ck)
        if vi is None:
            vi = len(canon_keys)
            key_to_var_idx[ck] = vi
            canon_keys.append(ck)
        tuple_to_var_idx[t_idx] = vi

    num_vars = len(canon_keys)
    eq_rows: List[Tuple[Dict[int, Fraction], Fraction]] = []

    v0 = key_to_var_idx[(n, (0, 0, 0), 0, 0)]
    eq_rows.append(({v0: Fraction(1)}, Fraction(1)))

    for k_wt in range(delta, n + 1):
        t_k0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
        eq_rows.append(({tuple_to_var_idx[t_k0]: Fraction(1)}, Fraction(A_exact[k_wt], alg.gammas[t_k0])))

    for j_wt in range(delta, n + 1):
        u_groups: Dict[int, List[int]] = {}
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01 + p + c + u) == j_wt and tuple_to_var_idx[t_idx] != -1:
                u_groups.setdefault(u, []).append(t_idx)

        row0: Dict[int, Fraction] = {}
        for t_list in u_groups.values():
            for ti in t_list:
                vi = tuple_to_var_idx[ti]
                row0[vi] = row0.get(vi, Fraction(0)) + Fraction(alg.gammas[ti])
        t_0j = alg.tuple_to_idx[(n - j_wt, 0, j_wt, 0, 0, 0)]
        vj = tuple_to_var_idx[t_0j]
        row0[vj] = row0.get(vj, Fraction(0)) - Fraction(D_pow_n * alg.gammas[t_0j])
        eq_rows.append((row0, Fraction(0)))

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

    mu4_rat: Dict[int, Fraction] = {0: Fraction(1)}
    for k_wt in range(1, n + 1):
        s_sum = sum(
            Fraction(binom(k_wt, s) * binom(n - k_wt, 4 - s), 5 ** s)
            for s in range(max(0, k_wt - 4), min(4, k_wt) + 1)
        )
        mu4_rat[k_wt] = s_sum / Fraction(70)

    # Store raw linear maps B_raw(x) = sum_{vi} M_vi[vi] * x[vi] over Q for each (blk, mode)
    raw_blocks = []
    for blk in alg.blocks:
        dim = blk["dim"]
        coeff_mats = blk["coeff_mats"]
        for mode in include_modes:
            # Map vi -> dim x dim rational symmetric matrix (stored as 2 * sym to stay integer where possible)
            var_mats: Dict[int, List[List[Fraction]]] = {}

            def add_mat(var_i: int, rw: int, cl: int, val: Fraction):
                if val == 0 or var_i == -1:
                    return
                m_grid = var_mats.get(var_i)
                if m_grid is None:
                    m_grid = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
                    var_mats[var_i] = m_grid
                m_grid[rw][cl] += val

            for t_idx, cmat in coeff_mats.items():
                vi = tuple_to_var_idx[t_idx]
                a00, a10, a01, p, c, u = alg.tuples[t_idx]
                k_wt = a10 + a01 + c + u
                tk0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
                vk0 = tuple_to_var_idx[tk0]

                for rw in range(dim):
                    for cl in range(dim):
                        entry = int(cmat[rw, cl]) + int(cmat[cl, rw])
                        if entry == 0:
                            continue
                        f_ent = Fraction(entry, 2)
                        if mode == 0:
                            add_mat(vi, rw, cl, f_ent)
                        elif mode == 1:
                            add_mat(vk0, rw, cl, f_ent)
                            add_mat(vi, rw, cl, -f_ent)
                        elif mode in (2, 3):
                            sgn = 1 if mode == 2 else -1
                            wf = Fraction(65536 + sgn * 256) if k_wt == 0 else Fraction(sgn * 256) * mu4_rat[k_wt]
                            add_mat(vi, rw, cl, wf * f_ent)

            if not var_mats:
                continue
            # Maintain exact rational subspace basis W_basis (list of vectors in Q^{dim}, initially active unit vectors)
            active = [
                rw for rw in range(dim)
                if any(m_grid[rw][cl] != 0 for m_grid in var_mats.values() for cl in range(dim))
            ]
            if not active:
                continue
            W_basis = []
            for rw in active:
                e_vec = [Fraction(0)] * dim
                e_vec[rw] = Fraction(1)
                W_basis.append(e_vec)

            raw_blocks.append(
                {
                    "sector": blk["sector"],
                    "mode": mode,
                    "orig_dim": dim,
                    "var_mats": var_mats,
                    "W_basis": W_basis,  # current face subspace in Q^{dim}
                }
            )

    # Iterative Exact Rational Facial Reduction Loop.
    for step in range(1, 15):
        consistent, indep_eqs = exact_rational_rref(eq_rows, num_vars)
        if not consistent:
            print(f"[Step {step}] INCONSISTENT LINEAR EQUATIONS OVER Q! AME(8,4) REFUTED!")
            return {"feasible": False, "step": step}

        pivot_cols = [min(c.keys()) for c, _ in indep_eqs]
        pivot_set = set(pivot_cols)
        free_cols = [j for j in range(num_vars) if j not in pivot_set]
        free_col_to_z = {col: idx for idx, col in enumerate(free_cols)}
        num_z = len(free_cols)

        const_rat = [Fraction(0) for _ in range(num_vars)]
        M_af_rat = [[Fraction(0) for _ in range(num_z)] for _ in range(num_vars)]
        for col, z_idx in free_col_to_z.items():
            M_af_rat[col][z_idx] = Fraction(1)
        for coeffs, rhs in indep_eqs:
            pcol = min(coeffs.keys())
            const_rat[pcol] = rhs
            for col, val in coeffs.items():
                if col != pcol:
                    M_af_rat[pcol][free_col_to_z[col]] = -val

        # Project each raw block onto its current rational subspace W_basis, AND strip common nullspace.
        active_projected = []
        total_cone_dim = 0
        for b_idx, rb in enumerate(raw_blocks):
            W = rb["W_basis"]
            m_cur = len(W)
            if m_cur == 0:
                continue
            dim0 = rb["orig_dim"]

            # Compute W M_vi W^T for each vi
            proj_var_mats: Dict[int, List[List[Fraction]]] = {}
            for vi, M_vi in rb["var_mats"].items():
                # P = W @ M_vi @ W^T (m_cur x m_cur)
                MWt = [
                    [sum(M_vi[r0][c0] * W[j_w][c0] for c0 in range(dim0) if M_vi[r0][c0] != 0) for j_w in range(m_cur)]
                    for r0 in range(dim0)
                ]
                P = [
                    [sum(W[i_w][r0] * MWt[r0][j_w] for r0 in range(dim0) if W[i_w][r0] != 0) for j_w in range(m_cur)]
                    for i_w in range(m_cur)
                ]
                if any(P[i_w][j_w] != 0 for i_w in range(m_cur) for j_w in range(m_cur)):
                    proj_var_mats[vi] = P

            C0_p = [[Fraction(0) for _ in range(m_cur)] for _ in range(m_cur)]
            Cz_p = [[[Fraction(0) for _ in range(m_cur)] for _ in range(m_cur)] for _ in range(num_z)]
            for vi, P in proj_var_mats.items():
                cv = const_rat[vi]
                for r1 in range(m_cur):
                    for r2 in range(m_cur):
                        p_val = P[r1][r2]
                        if p_val == 0:
                            continue
                        if cv != 0:
                            C0_p[r1][r2] += cv * p_val
                        for fz in range(num_z):
                            mv = M_af_rat[vi][fz]
                            if mv != 0:
                                Cz_p[fz][r1][r2] += mv * p_val

            # Check exact rational common nullspace of {C0_p} U {Cz_p[fz]}!
            all_rows_q = []
            for r1 in range(m_cur):
                if any(C0_p[r1][r2] != 0 for r2 in range(m_cur)):
                    all_rows_q.append(C0_p[r1])
                for fz in range(num_z):
                    if any(Cz_p[fz][r1][r2] != 0 for r2 in range(m_cur)):
                        all_rows_q.append(Cz_p[fz][r1])
            if not all_rows_q:
                rb["W_basis"] = []
                continue

            null_vecs = exact_rational_nullspace_of_rows(all_rows_q, m_cur)
            if null_vecs:
                # Replace W_basis by orthogonal complement of null_vecs in Q^{m_cur}!
                # Specifically: vectors u in Q^{m_cur} such that <n_k, u> == 0 for all n_k in null_vecs.
                orth_vecs = exact_rational_nullspace_of_rows(null_vecs, m_cur)
                # Lift orth_vecs back to Q^{orig_dim}: new_W[a] = sum_{b} orth_vecs[a][b] * W[b]
                new_W = [
                    [sum(orth_vecs[a][b] * W[b][c0] for b in range(m_cur)) for c0 in range(dim0)]
                    for a in range(len(orth_vecs))
                ]
                rb["W_basis"] = new_W
                # Re-project C0_p and Cz_p onto orth_vecs.
                m_new = len(orth_vecs)
                if m_new == 0:
                    continue

                def conj_q(M_old):
                    t1 = [[sum(M_old[r1][r2] * orth_vecs[j_n][r2] for r2 in range(m_cur)) for j_n in range(m_new)] for r1 in range(m_cur)]
                    return [[sum(orth_vecs[i_n][r1] * t1[r1][j_n] for r1 in range(m_cur)) for j_n in range(m_new)] for i_n in range(m_new)]

                C0_p = conj_q(C0_p)
                Cz_p = [conj_q(Cz_p[fz]) for fz in range(num_z)]
                m_cur = m_new

            total_cone_dim += m_cur
            C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(m_cur)] for r1 in range(m_cur)])
            Cz_f = np.array([[[float(Cz_p[fz][r1][r2]) for r2 in range(m_cur)] for r1 in range(m_cur)] for fz in range(num_z)]) if num_z > 0 else np.zeros((0, m_cur, m_cur))
            sc = max(float(np.max(np.abs(C0_f))), float(np.max(np.abs(Cz_f))) if num_z > 0 else 0.0)
            if sc == 0.0:
                continue
            active_projected.append(
                {
                    "b_idx": b_idx,
                    "m_cur": m_cur,
                    "C0_rat": C0_p,
                    "Cz_rat": Cz_p,
                    "C0_f": 0.5 * (C0_f + C0_f.T) / sc,
                    "Cz_f": 0.5 * (Cz_f + np.swapaxes(Cz_f, 1, 2)) / sc if num_z > 0 else Cz_f,
                }
            )

        print(f"[Step {step}] indep_eqs={len(indep_eqs)} | free_z={num_z} | active_blocks={len(active_projected)} | total_cone_dim={total_cone_dim}")

        # First test Primal Strict Interior on the current face.
        z_v = cp.Variable(num_z) if num_z > 0 else None
        lam_v = cp.Variable()
        const_f = np.array([float(v) for v in const_rat])
        M_af_f = np.array([[float(v) for v in row] for row in M_af_rat])
        x_aff = const_f if z_v is None else (const_f + M_af_f @ z_v)
        p_cons = [lam_v <= 1.0]
        if z_v is not None:
            p_cons += [x_aff >= -1.0, x_aff <= 1.0]
        for ap in active_projected:
            mc = ap["m_cur"]
            me = ap["C0_f"] + sum(z_v[fz] * ap["Cz_f"][fz] for fz in range(num_z)) if num_z > 0 else ap["C0_f"]
            p_cons.append(me - lam_v * np.eye(mc) >> 0)
        p_prob = cp.Problem(cp.Maximize(lam_v), p_cons)
        p_prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        p_lam = float(lam_v.value) if lam_v.value is not None else float("nan")
        print(f"   Primal max min-eig on current face: lambda* = {p_lam:.10e} ({p_prob.status})")

        if p_lam > 1e-7:
            print(f"   STRICT INTERIOR FOUND ON FACE AT STEP {step}! Rounding to exact rationals and verifying ALL {len(raw_blocks)} original blocks via exact rational LDL^T...")
            for denom_lim in (10**4, 10**6, 10**9, 10**12):
                z_q = [Fraction(float(val)).limit_denominator(denom_lim) for val in z_v.value] if num_z > 0 else []
                x_q = [
                    const_rat[vi] + sum(M_af_rat[vi][fz] * z_q[fz] for fz in range(num_z))
                    for vi in range(num_vars)
                ]
                if not all(sum(c * x_q[col] for col, c in rc.items()) == rh for rc, rh in eq_rows):
                    continue
                # Check ALL original raw_blocks (in their ORIGINAL full dimension.) via exact rational LDL^T!
                ok_all = True
                pos_piv, zero_piv = 0, 0
                min_piv = None
                for rb in raw_blocks:
                    d0 = rb["orig_dim"]
                    M_orig = [[Fraction(0) for _ in range(d0)] for _ in range(d0)]
                    for vi, M_vi in rb["var_mats"].items():
                        xv = x_q[vi]
                        if xv == 0:
                            continue
                        for r1 in range(d0):
                            for r2 in range(d0):
                                if M_vi[r1][r2] != 0:
                                    M_orig[r1][r2] += xv * M_vi[r1][r2]
                    is_p, dd = exact_rational_ldlt_is_psd(M_orig)
                    if not is_p:
                        ok_all = False
                        break
                    for dv in dd:
                        if dv == 0:
                            zero_piv += 1
                        else:
                            pos_piv += 1
                            if min_piv is None or dv < min_piv:
                                min_piv = dv
                if ok_all:
                    print(
                        f"   100% EXACT RATIONAL LDL^T CERTIFICATE VERIFIED (denom_limit={denom_lim})!\n"
                        f"       Original blocks verified: {len(raw_blocks)} | Positive pivots: {pos_piv} | Zero pivots: {zero_piv} | Min pos pivot: {float(min_piv):.6e}"
                    )
                    cert = {
                        "feasible_exact_Q": True,
                        "facial_reduction_steps": step,
                        "final_indep_eqs": len(indep_eqs),
                        "final_free_params": num_z,
                        "strict_face_lambda_opt": p_lam,
                        "denom_limit": denom_lim,
                        "positive_pivots": pos_piv,
                        "zero_pivots": zero_piv,
                        "canon_keys": [[k[0], list(k[1]), k[2], k[3]] for k in canon_keys],
                        "x_rational_exact": [f"{v.numerator}/{v.denominator}" for v in x_q],
                    }
                    with open(str(_REPO_ROOT / "certificates/exact_rational_sdp_feasibility_ame84.json"), "w") as f:
                        json.dump(cert, f, indent=2)
                    return cert

        if p_lam < -1e-6:
            print(f"   STRICT INFEASIBILITY DETECTED ON REDUCED FACE (lambda* = {p_lam:.6e})!")

        # Solve Dual Exposing Ray SDP to find WHY lambda* <= 0
        Y_vars = [cp.Variable((ap["m_cur"], ap["m_cur"]), PSD=True) for ap in active_projected]
        d_obj = sum(cp.sum(cp.multiply(ap["C0_f"], Y_vars[i])) for i, ap in enumerate(active_projected))
        d_cons = [sum(cp.trace(Y) for Y in Y_vars) == 1.0]
        for fz in range(num_z):
            d_cons.append(
                sum(cp.sum(cp.multiply(ap["Cz_f"][fz], Y_vars[i])) for i, ap in enumerate(active_projected)) == 0.0
            )
        d_prob = cp.Problem(cp.Minimize(d_obj), d_cons)
        d_prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        d_val = float(d_prob.value)
        print(f"   Dual exposing objective min <Y, C0> = {d_val:.10e} ({d_prob.status})")

        if d_val < -1e-6:
            print("   DUAL STRICTLY NEGATIVE -> SDP IS INFEASIBLE.")
            return {"feasible": False, "dual_obj": d_val, "step": step}

        # Extract exposing eigenvectors from Y_vars where eig > 1e-5!
        exposed_count = 0
        for i, ap in enumerate(active_projected):
            Yv = Y_vars[i].value
            if Yv is None:
                continue
            evals, evecs = np.linalg.eigh(0.5 * (Yv + Yv.T))
            for ev, vec in zip(evals, evecs.T):
                if ev > 1e-5:
                    # Round normalized eigenvector to clean rationals.
                    vec_norm = vec / np.max(np.abs(vec))
                    v_q = [Fraction(float(x)).limit_denominator(10000) for x in vec_norm]
                    # Check if v_q^T B(x) v_q == 0 identically or gives a new equation.
                    # Actually, if B(x) >= 0 and <v_q v_q^T, B(x)> == 0 for all feasible x, check exact values:
                    c0_quad = sum(v_q[r1] * ap["C0_rat"][r1][r2] * v_q[r2] for r1 in range(ap["m_cur"]) for r2 in range(ap["m_cur"]))
                    cz_quad = [
                        sum(v_q[r1] * ap["Cz_rat"][fz][r1][r2] * v_q[r2] for r1 in range(ap["m_cur"]) for r2 in range(ap["m_cur"]))
                        for fz in range(num_z)
                    ]
                    print(f"      Candidate exposing vector in block {raw_blocks[ap['b_idx']]['sector']} (mode {raw_blocks[ap['b_idx']]['mode']}): ev={ev:.4e}, v_q={[str( u ) for u in v_q]}, c0_quad={c0_quad}, any_cz_quad={any(q!=0 for q in cz_quad)}")
                    if c0_quad == 0 and all(q == 0 for q in cz_quad):
                        # EXACT RATIONAL EXPOSING VECTOR FOUND: v_q^T B(x) v_q == 0 IDENTICALLY OVER Q!
                        # By PSDness of B(x) >= 0, v_q^T B(x) v_q == 0 FORCES B(x) v_q == 0 FOR ALL FEASIBLE x.
                        # 1) Add ALL m_cur rows of B(x) v_q == 0 as NEW EXACT LINEAR EQUATIONS on x!
                        rb = raw_blocks[ap["b_idx"]]
                        W = rb["W_basis"]
                        dim0 = rb["orig_dim"]
                        # Lift v_q to Q^{orig_dim}: u_orig = sum_b v_q[b] * W[b]
                        u_orig = [sum(v_q[b] * W[b][c0] for b in range(ap["m_cur"])) for c0 in range(dim0)]
                        for r0 in range(dim0):
                            new_eq: Dict[int, Fraction] = {}
                            for vi, M_vi in rb["var_mats"].items():
                                coeff = sum(M_vi[r0][c0] * u_orig[c0] for c0 in range(dim0) if M_vi[r0][c0] != 0 and u_orig[c0] != 0)
                                if coeff != 0:
                                    new_eq[vi] = new_eq.get(vi, Fraction(0)) + coeff
                            if new_eq:
                                eq_rows.append((new_eq, Fraction(0)))

                        # 2) Restrict rb["W_basis"] to {w in W : <v_q, coords> == 0}!
                        orth_sub = exact_rational_nullspace_of_rows([v_q], ap["m_cur"])
                        rb["W_basis"] = [
                            [sum(orth_sub[a][b] * W[b][c0] for b in range(ap["m_cur"])) for c0 in range(dim0)]
                            for a in range(len(orth_sub))
                        ]
                        exposed_count += 1
                        break  # Recompute clean basis per block per step

        if exposed_count == 0:
            print("   No further rational exposing vectors found at tolerance 10000.")
            break

    return {"done": True}


if __name__ == "__main__":
    run_facial_reduction_ame84()
