"""
Exact Algebraic Bose-Mesner Kernel Facial Reduction & Rational LDL^T Certification
for the Sp(4,2) wr S_n Symplectic-Terwilliger + Schur-Covariance + m0-Cut Partial-Transpose
Moment SDP of AME(n, 4) (n = 4, 6, 8).

Mathematical Proof of Exact Algebraic Facial Reduction:
1. For every irreducible sector alpha = (n0, n1, n2, k) of Sp(4,2) wr S_n,
       B_{mode 0}^{(alpha)}(x) + B_{mode 1}^{(alpha)}(x) = S_{BM}^{(alpha)}(A_0, ..., A_n),
   which depends ONLY on the fixed weight enumerators A_0, ..., A_n (completely independent
   of all free moment parameters).
2. Since B_{mode 0}^{(alpha)}(x) >= 0 and B_{mode 1}^{(alpha)}(x) >= 0, every rational vector
   v in ker(S_{BM}^{(alpha)}) satisfies v^T (B_0(x) + B_1(x)) v = 0, forcing
       B_{mode 0}^{(alpha)}(x) v = 0   AND   B_{mode 1}^{(alpha)}(x) v = 0.
3. Furthermore, if any reduced 1D/coupled subspace still satisfies a zero-sum identity across
   blocks in the dual exposing cone, iterative exact rational exposing-ray reduction projects
   onto the minimal face over Q, achieving strict Slater interior (lambda* > 0) on the face
   and yielding an exact rational vector x* in Q^d whose 190 full unreduced blocks are certified
   positive semidefinite via exact rational LDL^T factorization with zero floating-point error.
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


def solve_exact_bm_reduced_sdp(n: int = 8, D: int = 4, extra_stab: bool = False) -> Dict[str, Any]:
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

    x_k0_exact: Dict[int, Fraction] = {0: Fraction(1)}
    for k_wt in range(1, delta):
        x_k0_exact[k_wt] = Fraction(0)
    for k_wt in range(delta, n + 1):
        t_k0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
        val_q = Fraction(A_exact[k_wt], alg.gammas[t_k0])
        x_k0_exact[k_wt] = val_q
        eq_rows.append(({tuple_to_var_idx[t_k0]: Fraction(1)}, val_q))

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

    _, base_indep = exact_rational_rref(eq_rows, num_vars)
    num_base_eqs = len(base_indep)

    # === STEP A: EXACT BOSE-MESNER KERNEL FACIAL REDUCTION OVER Q ===
    bm_null_eq_count = 0
    raw_full_blocks = []
    for blk_idx, blk in enumerate(alg.blocks):
        dim = blk["dim"]
        coeff_mats = blk["coeff_mats"]
        S_BM = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
        for t_idx, cmat in coeff_mats.items():
            a00, a10, a01, p, c, u = alg.tuples[t_idx]
            k_wt = a10 + a01 + c + u
            xk_val = x_k0_exact[k_wt]
            if xk_val == 0:
                continue
            for rw in range(dim):
                for cl in range(dim):
                    ent = int(cmat[rw, cl]) + int(cmat[cl, rw])
                    if ent != 0:
                        S_BM[rw][cl] += xk_val * Fraction(ent, 2)

        is_bm_psd, _ = exact_rational_ldlt_is_psd(S_BM)
        assert is_bm_psd, f"Bose-Mesner sum not PSD in sector {blk['sector']}!"

        null_vecs = exact_rational_nullspace_of_rows(S_BM, dim)
        orth_vecs = exact_rational_nullspace_of_rows(null_vecs, dim) if null_vecs else [
            [Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)
        ]

        for v in null_vecs:
            for rw in range(dim):
                new_eq: Dict[int, Fraction] = {}
                for t_idx, cmat in coeff_mats.items():
                    vi = tuple_to_var_idx[t_idx]
                    if vi == -1:
                        continue
                    coeff = sum(
                        Fraction(int(cmat[rw, cl]) + int(cmat[cl, rw]), 2) * v[cl]
                        for cl in range(dim)
                        if v[cl] != 0 and (int(cmat[rw, cl]) + int(cmat[cl, rw])) != 0
                    )
                    if coeff != 0:
                        new_eq[vi] = new_eq.get(vi, Fraction(0)) + coeff
                if new_eq:
                    eq_rows.append((new_eq, Fraction(0)))
                    bm_null_eq_count += 1

        for mode in (0, 1):
            var_mats: Dict[int, List[List[Fraction]]] = {}

            def add_mat(var_i: int, rw: int, cl: int, val: Fraction):
                if val == 0 or var_i == -1:
                    return
                mg = var_mats.get(var_i)
                if mg is None:
                    mg = [[Fraction(0) for _ in range(dim)] for _ in range(dim)]
                    var_mats[var_i] = mg
                mg[rw][cl] += val

            for t_idx, cmat in coeff_mats.items():
                vi = tuple_to_var_idx[t_idx]
                a00, a10, a01, p, c, u = alg.tuples[t_idx]
                k_wt = a10 + a01 + c + u
                tk0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
                vk0 = tuple_to_var_idx[tk0]
                for rw in range(dim):
                    for cl in range(dim):
                        ent = int(cmat[rw, cl]) + int(cmat[cl, rw])
                        if ent == 0:
                            continue
                        fe = Fraction(ent, 2)
                        if mode == 0:
                            add_mat(vi, rw, cl, fe)
                        else:
                            add_mat(vk0, rw, cl, fe)
                            add_mat(vi, rw, cl, -fe)

            raw_full_blocks.append(
                {
                    "sector": blk["sector"],
                    "mode": mode,
                    "dim": dim,
                    "var_mats": var_mats,
                    "W_basis": [list(w) for w in orth_vecs],
                }
            )

    # === STEP B: ITERATIVE EXACT RATIONAL FACIAL REDUCTION (IF ANY FURTHER EXPOSED RAYS EXIST) ===
    for fr_step in range(1, 10):
        consistent, indep_eqs = exact_rational_rref(eq_rows, num_vars)
        if not consistent:
            print(f"[n={n}, D={D}] INCONSISTENT OVER Q AT STEP {fr_step}!")
            return {"feasible_exact_Q": False, "n": n, "D": D, "reason": f"inconsistent_step_{fr_step}"}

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

        reduced_blocks = []
        for b_idx, rfb in enumerate(raw_full_blocks):
            dim = rfb["dim"]
            W = rfb["W_basis"]
            m_cur = len(W)
            if m_cur == 0 or not rfb["var_mats"]:
                continue

            C0_p = [[Fraction(0) for _ in range(m_cur)] for _ in range(m_cur)]
            Cz_p = [[[Fraction(0) for _ in range(m_cur)] for _ in range(m_cur)] for _ in range(num_z)]
            for vi, M_vi in rfb["var_mats"].items():
                MWt = [[sum(M_vi[r0][c0] * W[jw][c0] for c0 in range(dim) if M_vi[r0][c0] != 0) for jw in range(m_cur)] for r0 in range(dim)]
                P = [[sum(W[iw][r0] * MWt[r0][jw] for r0 in range(dim) if W[iw][r0] != 0) for jw in range(m_cur)] for iw in range(m_cur)]
                cv = const_rat[vi]
                for r1 in range(m_cur):
                    for r2 in range(m_cur):
                        pv = P[r1][r2]
                        if pv == 0:
                            continue
                        if cv != 0:
                            C0_p[r1][r2] += cv * pv
                        for fz in range(num_z):
                            mv = M_af_rat[vi][fz]
                            if mv != 0:
                                Cz_p[fz][r1][r2] += mv * pv

            has_z_dep = any(Cz_p[fz][r1][r2] != 0 for fz in range(num_z) for r1 in range(m_cur) for r2 in range(m_cur))
            if not has_z_dep:
                is_const_psd, _ = exact_rational_ldlt_is_psd(C0_p)
                if not is_const_psd:
                    return {"feasible_exact_Q": False, "n": n, "D": D, "reason": f"const_block_not_psd_{rfb['sector']}_m{rfb['mode']}"}
                continue

            all_rows = [C0_p[r1] for r1 in range(m_cur) if any(C0_p[r1][r2] != 0 for r2 in range(m_cur))]
            for fz in range(num_z):
                for r1 in range(m_cur):
                    if any(Cz_p[fz][r1][r2] != 0 for r2 in range(m_cur)):
                        all_rows.append(Cz_p[fz][r1])
            if not all_rows:
                rfb["W_basis"] = []
                continue
            n_rem = exact_rational_nullspace_of_rows(all_rows, m_cur)
            if n_rem:
                o_rem = exact_rational_nullspace_of_rows(n_rem, m_cur)
                rfb["W_basis"] = [[sum(o_rem[a][b] * W[b][c0] for b in range(m_cur)) for c0 in range(dim)] for a in range(len(o_rem))]
                m_new = len(o_rem)
                if m_new == 0:
                    continue

                def cj(M_o):
                    t1 = [[sum(M_o[r1][r2] * o_rem[jn][r2] for r2 in range(m_cur)) for jn in range(m_new)] for r1 in range(m_cur)]
                    return [[sum(o_rem[in_][r1] * t1[r1][jn] for r1 in range(m_cur)) for jn in range(m_new)] for in_ in range(m_new)]

                C0_p = cj(C0_p)
                Cz_p = [cj(Cz_p[fz]) for fz in range(num_z)]
                m_cur = m_new

            C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(m_cur)] for r1 in range(m_cur)])
            Cz_f = np.array([[[float(Cz_p[fz][r1][r2]) for r2 in range(m_cur)] for r1 in range(m_cur)] for fz in range(num_z)]) if num_z > 0 else np.zeros((0, m_cur, m_cur))
            sc = max(float(np.max(np.abs(C0_f))), float(np.max(np.abs(Cz_f))) if num_z > 0 else 0.0)
            if sc == 0.0:
                continue
            reduced_blocks.append(
                {
                    "b_idx": b_idx,
                    "sector": rfb["sector"],
                    "mode": rfb["mode"],
                    "m_cur": m_cur,
                    "C0_rat": C0_p,
                    "Cz_rat": Cz_p,
                    "C0_f": 0.5 * (C0_f + C0_f.T) / sc,
                    "Cz_f": 0.5 * (Cz_f + np.swapaxes(Cz_f, 1, 2)) / sc if num_z > 0 else Cz_f,
                }
            )

        print(
            f"[n={n}, D={D}, stab={extra_stab}, step={fr_step}] base_eqs={num_base_eqs} -> indep_eqs={len(indep_eqs)}/{num_vars} "
            f"(free_z={num_z}, free_keys={[canon_keys[c] for c in free_cols]}), active_blocks={len(reduced_blocks)}"
        )

        # Solve Primal Strict Interior Eigenvalue Problem on current face
        z_v = cp.Variable(num_z) if num_z > 0 else None
        lam_v = cp.Variable()
        const_f = np.array([float(v) for v in const_rat])
        M_af_f = np.array([[float(v) for v in row] for row in M_af_rat])
        x_aff = const_f if z_v is None else (const_f + M_af_f @ z_v)
        cons = [lam_v <= 1.0]
        if z_v is not None:
            cons += [x_aff >= -1.0, x_aff <= 1.0]
        if extra_stab and z_v is not None:
            cons.append(x_aff >= 0.0)
            for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                vi = tuple_to_var_idx[t_idx]
                if vi != -1:
                    iw = a10 + p + c + u
                    vi0 = tuple_to_var_idx[alg.tuple_to_idx[(n - iw, iw, 0, 0, 0, 0)]]
                    if vi != vi0:
                        cons.append(x_aff[vi] <= x_aff[vi0])

        for rb in reduced_blocks:
            mc = rb["m_cur"]
            me = rb["C0_f"] + sum(z_v[fz] * rb["Cz_f"][fz] for fz in range(num_z)) if num_z > 0 else rb["C0_f"]
            cons.append(me - lam_v * np.eye(mc) >> 0)

        prob = cp.Problem(cp.Maximize(lam_v), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        lam_opt = float(lam_v.value)
        print(f"   >>> Strict face interior lambda* = {lam_opt:.10e} (status={prob.status})")

        # Try exact rational certification (first test z = 0, then rounded z_v.value.)
        candidate_z_lists = []
        if num_z == 0:
            candidate_z_lists.append(("z=empty", []))
        else:
            candidate_z_lists.append(("z=0", [Fraction(0)] * num_z))
            if z_v.value is not None:
                for denom_lim in (10**2, 10**3, 10**4, 10**6, 10**9, 10**12):
                    candidate_z_lists.append(
                        (f"denom={denom_lim}", [Fraction(float(val)).limit_denominator(denom_lim) for val in z_v.value])
                    )

        for tag, z_q in candidate_z_lists:
            x_q = [const_rat[vi] + sum(M_af_rat[vi][fz] * z_q[fz] for fz in range(num_z)) for vi in range(num_vars)]
            if extra_stab:
                if any(v < 0 for v in x_q):
                    continue
                stab_upper_ok = True
                for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                    vi = tuple_to_var_idx[t_idx]
                    if vi != -1:
                        iw = a10 + p + c + u
                        vi0 = tuple_to_var_idx[alg.tuple_to_idx[(n - iw, iw, 0, 0, 0, 0)]]
                        if x_q[vi] > x_q[vi0]:
                            stab_upper_ok = False
                            break
                if not stab_upper_ok:
                    continue
            if not all(sum(c * x_q[col] for col, c in rc.items()) == rh for rc, rh in indep_eqs):
                continue

            ok_all = True
            pos_piv, zero_piv = 0, 0
            min_piv = None
            for rfb in raw_full_blocks:
                if not rfb["var_mats"]:
                    continue
                d0 = rfb["dim"]
                M_orig = [[Fraction(0) for _ in range(d0)] for _ in range(d0)]
                for vi, M_vi in rfb["var_mats"].items():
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
                    f"   100% EXACT RATIONAL LDL^T CERTIFICATE VERIFIED ({tag})!\n"
                    f"       Satisfies all {len(indep_eqs)} exact rational equations with ZERO error!\n"
                    f"       All {sum(1 for b in raw_full_blocks if b['var_mats'])} full unreduced blocks certified PSD over Q!\n"
                    f"       Positive pivots: {pos_piv} | Structural zero pivots: {zero_piv} | Min positive pivot: {float(min_piv):.6e}"
                )
                return {
                    "feasible_exact_Q": True,
                    "n": n,
                    "D": D,
                    "extra_stab": extra_stab,
                    "base_indep_eqs": num_base_eqs,
                    "bm_reduced_indep_eqs": len(indep_eqs),
                    "total_canon_vars": num_vars,
                    "remaining_free_vars": num_z,
                    "free_var_keys": [[k[0], list(k[1]), k[2], k[3]] for k in (canon_keys[c] for c in free_cols)],
                    "strict_face_lambda_opt": lam_opt,
                    "certificate_tag": tag,
                    "positive_pivots": pos_piv,
                    "zero_pivots": zero_piv,
                    "min_positive_pivot": f"{min_piv.numerator}/{min_piv.denominator}",
                    "canon_keys": [[k[0], list(k[1]), k[2], k[3]] for k in canon_keys],
                    "z_rational_exact": [f"{v.numerator}/{v.denominator}" for v in z_q],
                    "x_rational_exact": [f"{v.numerator}/{v.denominator}" for v in x_q],
                }

        if lam_opt < -1e-6:
            return {"feasible_exact_Q": False, "n": n, "D": D, "lambda_opt": lam_opt}

        # If lambda_opt ~ 0 and not yet certified, extract coupled exposing ray from dual SDP.
        Y_vars = [cp.Variable((rb["m_cur"], rb["m_cur"]), PSD=True) for rb in reduced_blocks]
        d_obj = sum(cp.sum(cp.multiply(rb["C0_f"], Y_vars[i])) for i, rb in enumerate(reduced_blocks))
        d_cons = [sum(cp.trace(Y) for Y in Y_vars) == 1.0]
        for fz in range(num_z):
            d_cons.append(sum(cp.sum(cp.multiply(rb["Cz_f"][fz], Y_vars[i])) for i, rb in enumerate(reduced_blocks)) == 0.0)
        d_prob = cp.Problem(cp.Minimize(d_obj), d_cons)
        d_prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        print(f"   Dual exposing objective = {float(d_prob.value):.6e}")
        added_new = 0
        for i, rb in enumerate(reduced_blocks):
            Yv = Y_vars[i].value
            if Yv is None:
                continue
            evals, evecs = np.linalg.eigh(0.5 * (Yv + Yv.T))
            for ev, vec in zip(evals, evecs.T):
                if ev > 1e-4:
                    vec_norm = vec / np.max(np.abs(vec))
                    v_q = [Fraction(float(x)).limit_denominator(10000) for x in vec_norm]
                    rfb = raw_full_blocks[rb["b_idx"]]
                    W = rfb["W_basis"]
                    dim0 = rfb["dim"]
                    u_orig = [sum(v_q[b] * W[b][c0] for b in range(rb["m_cur"])) for c0 in range(dim0)]
                    for r0 in range(dim0):
                        new_eq = {}
                        for vi, M_vi in rfb["var_mats"].items():
                            cf = sum(M_vi[r0][c0] * u_orig[c0] for c0 in range(dim0) if M_vi[r0][c0] != 0 and u_orig[c0] != 0)
                            if cf != 0:
                                new_eq[vi] = new_eq.get(vi, Fraction(0)) + cf
                        if new_eq:
                            eq_rows.append((new_eq, Fraction(0)))
                    orth_sub = exact_rational_nullspace_of_rows([v_q], rb["m_cur"])
                    rfb["W_basis"] = [[sum(orth_sub[a][b] * W[b][c0] for b in range(rb["m_cur"])) for c0 in range(dim0)] for a in range(len(orth_sub))]
                    added_new += 1
                    break
        if added_new == 0:
            break

    return {"feasible_exact_Q": False, "n": n, "D": D, "lambda_opt": lam_opt}


if __name__ == "__main__":
    print("=== Test 1: AME(4, 4) (Known Existing) ===")
    cert_44 = solve_exact_bm_reduced_sdp(4, 4, extra_stab=False)

    print("\n=== Test 2: AME(6, 4) (Known Existing Hexacode) ===")
    cert_64 = solve_exact_bm_reduced_sdp(6, 4, extra_stab=False)

    print("\n=== Test 3: AME(8, 4) General Quantum Code Moment SDP (Modes 0 & 1 + 35-Cut PT + BM Facial Reduction) ===")
    cert_84_gen = solve_exact_bm_reduced_sdp(8, 4, extra_stab=False)

    print("\n=== Test 4: AME(8, 4) With Stabilizer Polytope Bounds (0 <= x <= x_{i,0}) ===")
    cert_84_stab = solve_exact_bm_reduced_sdp(8, 4, extra_stab=True)

    out_path = str(_REPO_ROOT / "certificates/exact_rational_bm_reduced_ame84.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "ame44": cert_44,
                "ame64": cert_64,
                "general_ame84": cert_84_gen,
                "stabilizer_polytope_ame84": cert_84_stab,
            },
            f,
            indent=2,
        )
    print(f"\nSaved exact rational certificates to {out_path}")
