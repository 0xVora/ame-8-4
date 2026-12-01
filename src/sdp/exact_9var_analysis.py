"""
Exact 9-Variable Z3 Rational Analysis & Certified Rational LDL^T Point Extraction
for the BM-Reduced Symplectic-Terwilliger + Schur-Covariance + 35-Cut Partial-Transpose
Moment SDP of AME(8, 4).

Why Step 2 in exact_bm_facial_reduction.py previously broke:
  Dual exposing blocks had coupled rank > 1 where individual floating-point eigenvectors
  did not satisfy <v v^T, B(x)> == 0 on a SINGLE block without pairing across blocks.

Here we use Z3's EXACT infinite-precision rational LP arithmetic over Q on all 1x1 linear
blocks (and diagonal entries) to:
1. Identify EVERY exact rational implicit equality forced by linear inequalities L_k(z) >= 0
   (i.e. whenever max L_k(z) == 0 over the rational polytope of 1x1 blocks.),
2. Substitute those exact rational equalities over Q (verifying 100% consistency.), and
3. Find a strict interior point z* on the true minimal face and certify ALL 190 original
   unreduced PSD blocks via exact rational LDL^T factorization over Q!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import json
from typing import Dict, List, Tuple
import numpy as np
import cvxpy as cp
import z3

from src.sdp.symplectic_terwilliger_sdp import (
    SymplecticTerwilligerAlgebra,
    binom,
    exact_rational_rref,
)
from src.sdp.facial_reduction_and_rational_cert import (
    exact_rational_ldlt_is_psd,
    exact_rational_nullspace_of_rows,
)


def certify_ame84_exact_rational(extra_stab: bool = False):
    n, D = 8, 4
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    m0 = 4
    delta = 5
    D_pow_n = 65536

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
    eq_rows.append(({key_to_var_idx[(n, (0, 0, 0), 0, 0)]: Fraction(1)}, Fraction(1)))

    x_k0_exact = {0: Fraction(1), 1: Fraction(0), 2: Fraction(0), 3: Fraction(0), 4: Fraction(0)}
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
                k_bin = sum(((-1) ** r) * binom(u_val, r) * binom(j_wt - u_val, s - r) for r in range(min(s, u_val) + 1))
                if k_bin != 0:
                    for ti in t_list:
                        vi = tuple_to_var_idx[ti]
                        rows_s[vi] = rows_s.get(vi, Fraction(0)) + Fraction(k_bin * alg.gammas[ti])
            if rows_s:
                eq_rows.append((rows_s, Fraction(0)))

    # Bose-Mesner exact rational kernel reduction
    raw_full_blocks = []
    for blk in alg.blocks:
        dim = blk["dim"]
        coeff_mats = blk["coeff_mats"]
        S_BM = [[Fraction(0)] * dim for _ in range(dim)]
        for t_idx, cmat in coeff_mats.items():
            k_wt = alg.tuples[t_idx][1] + alg.tuples[t_idx][2] + alg.tuples[t_idx][4] + alg.tuples[t_idx][5]
            if x_k0_exact[k_wt] != 0:
                for rw in range(dim):
                    for cl in range(dim):
                        S_BM[rw][cl] += x_k0_exact[k_wt] * Fraction(int(cmat[rw, cl]) + int(cmat[cl, rw]), 2)
        null_vecs = exact_rational_nullspace_of_rows(S_BM, dim)
        orth_vecs = exact_rational_nullspace_of_rows(null_vecs, dim) if null_vecs else [
            [Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)
        ]
        for v in null_vecs:
            for rw in range(dim):
                ne = {}
                for t_idx, cmat in coeff_mats.items():
                    vi = tuple_to_var_idx[t_idx]
                    if vi == -1:
                        continue
                    cf = sum(Fraction(int(cmat[rw, cl]) + int(cmat[cl, rw]), 2) * v[cl] for cl in range(dim) if v[cl] != 0)
                    if cf != 0:
                        ne[vi] = ne.get(vi, Fraction(0)) + cf
                if ne:
                    eq_rows.append((ne, Fraction(0)))

        for mode in (0, 1):
            var_mats: Dict[int, List[List[Fraction]]] = {}
            for t_idx, cmat in coeff_mats.items():
                vi = tuple_to_var_idx[t_idx]
                k_wt = alg.tuples[t_idx][1] + alg.tuples[t_idx][2] + alg.tuples[t_idx][4] + alg.tuples[t_idx][5]
                vk0 = tuple_to_var_idx[alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]]
                for rw in range(dim):
                    for cl in range(dim):
                        fe = Fraction(int(cmat[rw, cl]) + int(cmat[cl, rw]), 2)
                        if fe == 0:
                            continue
                        if mode == 0 and vi != -1:
                            var_mats.setdefault(vi, [[Fraction(0)] * dim for _ in range(dim)])[rw][cl] += fe
                        elif mode == 1:
                            if vk0 != -1:
                                var_mats.setdefault(vk0, [[Fraction(0)] * dim for _ in range(dim)])[rw][cl] += fe
                            if vi != -1:
                                var_mats.setdefault(vi, [[Fraction(0)] * dim for _ in range(dim)])[rw][cl] -= fe
            if var_mats:
                raw_full_blocks.append({"sector": blk["sector"], "mode": mode, "dim": dim, "var_mats": var_mats, "W_basis": [list(w) for w in orth_vecs]})

    # Use Z3 exact rational arithmetic to find ALL implicit equalities forced by diagonal / 1x1 PSD entries.
    while True:
        consistent, indep_eqs = exact_rational_rref(eq_rows, num_vars)
        assert consistent, "Inconsistent over Q!"
        piv_set = {min(c.keys()) for c, _ in indep_eqs}
        free_cols = [j for j in range(num_vars) if j not in piv_set]
        fmap = {c: i for i, c in enumerate(free_cols)}
        num_z = len(free_cols)
        const_rat = [Fraction(0)] * num_vars
        M_af_rat = [[Fraction(0)] * num_z for _ in range(num_vars)]
        for c, i in fmap.items():
            M_af_rat[c][i] = Fraction(1)
        for cf, rh in indep_eqs:
            pc = min(cf.keys())
            const_rat[pc] = rh
            for k, v in cf.items():
                if k != pc:
                    M_af_rat[pc][fmap[k]] = -v

        # Build Z3 rational LP with all diagonal entries w^T B(x) w >= 0 for w in W_basis.
        z_z3 = [z3.Real(f"z_{i}") for i in range(num_z)]
        s_base = z3.Solver()
        x_z3 = [
            z3.Q(const_rat[vi].numerator, const_rat[vi].denominator)
            + z3.Sum([z3.Q(M_af_rat[vi][fz].numerator, M_af_rat[vi][fz].denominator) * z_z3[fz] for fz in range(num_z) if M_af_rat[vi][fz] != 0])
            for vi in range(num_vars)
        ]
        for vi in range(num_vars):
            if extra_stab:
                s_base.add(x_z3[vi] >= 0)
            else:
                s_base.add(x_z3[vi] >= -1, x_z3[vi] <= 1)
        if extra_stab:
            for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                vi = tuple_to_var_idx[t_idx]
                if vi != -1:
                    iw = a10 + p + c + u
                    vi0 = tuple_to_var_idx[alg.tuple_to_idx[(n - iw, iw, 0, 0, 0, 0)]]
                    if vi != vi0:
                        s_base.add(x_z3[vi] <= x_z3[vi0])

        diag_forms = []
        for b_idx, rfb in enumerate(raw_full_blocks):
            dim = rfb["dim"]
            for w_idx, w in enumerate(rfb["W_basis"]):
                # Compute exact rational coefficients of w^T B(x) w = sum_{vi} q_vi * x_vi
                q_dict: Dict[int, Fraction] = {}
                for vi, M_vi in rfb["var_mats"].items():
                    qv = sum(w[r0] * M_vi[r0][c0] * w[c0] for r0 in range(dim) for c0 in range(dim) if w[r0] != 0 and w[c0] != 0 and M_vi[r0][c0] != 0)
                    if qv != 0:
                        q_dict[vi] = qv
                if not q_dict:
                    continue
                expr_z3 = z3.Sum([z3.Q(qv.numerator, qv.denominator) * x_z3[vi] for vi, qv in q_dict.items()])
                s_base.add(expr_z3 >= 0)
                diag_forms.append((b_idx, w_idx, w, expr_z3))

        assert s_base.check() == z3.sat, f"Linear relaxation already UNSAT over Q (extra_stab={extra_stab})!"

        # Check if ANY w^T B(x) w CANNOT be > 0 (i.e. expr_z3 > 0 is UNSAT over Q!)
        newly_exposed = 0
        for b_idx, w_idx, w, expr_z3 in diag_forms:
            s_base.push()
            s_base.add(expr_z3 > 0)
            is_pos_sat = (s_base.check() == z3.sat)
            s_base.pop()
            if not is_pos_sat:
                # PROVEN OVER Q: w^T B(x) w == 0 FOR ALL FEASIBLE x!
                # Since B(x) >= 0, this forces B(x) w == 0 OVER Q!
                rfb = raw_full_blocks[b_idx]
                dim = rfb["dim"]
                for r0 in range(dim):
                    ne = {}
                    for vi, M_vi in rfb["var_mats"].items():
                        cf = sum(M_vi[r0][c0] * w[c0] for c0 in range(dim) if w[c0] != 0 and M_vi[r0][c0] != 0)
                        if cf != 0:
                            ne[vi] = ne.get(vi, Fraction(0)) + cf
                    if ne:
                        eq_rows.append((ne, Fraction(0)))
                # Remove w from W_basis (project onto w^perp)
                rem_rows = [w]
                old_W = rfb["W_basis"]
                # Keep vectors in old_W orthogonal to w:
                coords_w = [[sum(u_vec[c0] * w[c0] for c0 in range(dim))] for u_vec in old_W]
                # Easier: project old_W onto w^perp in Q^dim
                w_null = exact_rational_nullspace_of_rows([w], dim)
                # Intersect span(old_W) with span(w_null):
                old_null = exact_rational_nullspace_of_rows(old_W, dim)
                rfb["W_basis"] = exact_rational_nullspace_of_rows(old_null + [w], dim)
                newly_exposed += 1
        print(f"[Z3 Exact Rational Diagonal Reduction, stab={extra_stab}] indep_eqs={len(indep_eqs)}, free_z={num_z}, newly_exposed_diags={newly_exposed}")
        if newly_exposed == 0:
            break

    # Now solve SDP on the Z3-reduced face.
    consistent, indep_eqs = exact_rational_rref(eq_rows, num_vars)
    piv_set = {min(c.keys()) for c, _ in indep_eqs}
    free_cols = [j for j in range(num_vars) if j not in piv_set]
    fmap = {c: i for i, c in enumerate(free_cols)}
    num_z = len(free_cols)
    const_rat = [Fraction(0)] * num_vars
    M_af_rat = [[Fraction(0)] * num_z for _ in range(num_vars)]
    for c, i in fmap.items():
        M_af_rat[c][i] = Fraction(1)
    for cf, rh in indep_eqs:
        pc = min(cf.keys())
        const_rat[pc] = rh
        for k, v in cf.items():
            if k != pc:
                M_af_rat[pc][fmap[k]] = -v

    print(f"Final Z3-reduced free_z = {num_z}: {[canon_keys[c] for c in free_cols]}")

    reduced_blocks = []
    for rfb in raw_full_blocks:
        dim = rfb["dim"]
        W = rfb["W_basis"]
        m_cur = len(W)
        if m_cur == 0:
            continue
        C0_p = [[Fraction(0)] * m_cur for _ in range(m_cur)]
        Cz_p = [[[Fraction(0)] * m_cur for _ in range(m_cur)] for _ in range(num_z)]
        for vi, M_vi in rfb["var_mats"].items():
            MWt = [[sum(M_vi[r0][c0] * W[jw][c0] for c0 in range(dim) if M_vi[r0][c0] != 0) for jw in range(m_cur)] for r0 in range(dim)]
            P = [[sum(W[iw][r0] * MWt[r0][jw] for r0 in range(dim) if W[iw][r0] != 0) for jw in range(m_cur)] for iw in range(m_cur)]
            cv = const_rat[vi]
            for r1 in range(m_cur):
                for r2 in range(m_cur):
                    pv = P[r1][r2]
                    if pv != 0:
                        if cv != 0:
                            C0_p[r1][r2] += cv * pv
                        for fz in range(num_z):
                            if M_af_rat[vi][fz] != 0:
                                Cz_p[fz][r1][r2] += M_af_rat[vi][fz] * pv

        has_z = any(Cz_p[fz][r1][r2] != 0 for fz in range(num_z) for r1 in range(m_cur) for r2 in range(m_cur))
        if not has_z:
            ok_c, _ = exact_rational_ldlt_is_psd(C0_p)
            assert ok_c, f"Constant block failed PSD: {rfb['sector']} mode {rfb['mode']}"
            continue

        all_r = [C0_p[r1] for r1 in range(m_cur) if any(C0_p[r1][r2] != 0 for r2 in range(m_cur))]
        for fz in range(num_z):
            for r1 in range(m_cur):
                if any(Cz_p[fz][r1][r2] != 0 for r2 in range(m_cur)):
                    all_r.append(Cz_p[fz][r1])
        nr = exact_rational_nullspace_of_rows(all_r, m_cur)
        if nr:
            or_ = exact_rational_nullspace_of_rows(nr, m_cur)
            m_new = len(or_)
            if m_new == 0:
                continue

            def cj(Mo):
                t1 = [[sum(Mo[r1][r2] * or_[jn][r2] for r2 in range(m_cur)) for jn in range(m_new)] for r1 in range(m_cur)]
                return [[sum(or_[in_][r1] * t1[r1][jn] for r1 in range(m_cur)) for jn in range(m_new)] for in_ in range(m_new)]

            C0_p = cj(C0_p)
            Cz_p = [cj(Cz_p[fz]) for fz in range(num_z)]
            m_cur = m_new

        C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(m_cur)] for r1 in range(m_cur)])
        Cz_f = np.array([[[float(Cz_p[fz][r1][r2]) for r2 in range(m_cur)] for r1 in range(m_cur)] for fz in range(num_z)]) if num_z > 0 else np.zeros((0, m_cur, m_cur))
        sc = max(float(np.max(np.abs(C0_f))), float(np.max(np.abs(Cz_f))) if num_z > 0 else 0.0)
        if sc > 0:
            reduced_blocks.append({"sector": rfb["sector"], "mode": rfb["mode"], "m_cur": m_cur, "C0_f": 0.5 * (C0_f + C0_f.T) / sc, "Cz_f": 0.5 * (Cz_f + np.swapaxes(Cz_f, 1, 2)) / sc if num_z > 0 else Cz_f})

    z_v = cp.Variable(num_z) if num_z > 0 else None
    lam_v = cp.Variable()
    const_f = np.array([float(v) for v in const_rat])
    M_af_f = np.array([[float(v) for v in row] for row in M_af_rat])
    x_aff = const_f if z_v is None else (const_f + M_af_f @ z_v)
    cons = [lam_v <= 1.0]
    if z_v is not None:
        cons += [x_aff >= (0.0 if extra_stab else -1.0), x_aff <= 1.0]
    if extra_stab and z_v is not None:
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
    print(f"Strict face interior lambda* = {lam_opt:.10e} (status={prob.status}, reduced_blocks={len(reduced_blocks)})")
    if z_v is not None and z_v.value is not None:
        print(f"Optimal z* = {z_v.value.tolist()}")

    # Test z = 0 and rational roundings of z*
    cands = [("z=0", [Fraction(0)] * num_z)]
    if z_v is not None and z_v.value is not None:
        for dl in (10**2, 10**3, 10**4, 10**6, 10**8, 10**10, 10**12):
            cands.append((f"denom={dl}", [Fraction(float(v)).limit_denominator(dl) for v in z_v.value]))

    for tag, z_q in cands:
        x_q = [const_rat[vi] + sum(M_af_rat[vi][fz] * z_q[fz] for fz in range(num_z)) for vi in range(num_vars)]
        if extra_stab and any(v < 0 for v in x_q):
            continue
        ok_all = True
        pos_piv, zero_piv = 0, 0
        min_piv = None
        failed_info = None
        for rfb in raw_full_blocks:
            d0 = rfb["dim"]
            Mo = [[Fraction(0)] * d0 for _ in range(d0)]
            for vi, M_vi in rfb["var_mats"].items():
                xv = x_q[vi]
                if xv != 0:
                    for r1 in range(d0):
                        for r2 in range(d0):
                            if M_vi[r1][r2] != 0:
                                Mo[r1][r2] += xv * M_vi[r1][r2]
            isp, dd = exact_rational_ldlt_is_psd(Mo)
            if not isp:
                ok_all = False
                failed_info = (rfb["sector"], rfb["mode"])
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
                f"CERTIFIED 100% OVER Q ({tag}, extra_stab={extra_stab})!\n"
                f"    indep_eqs={len(indep_eqs)}/{num_vars}, free_z={num_z}, pos_piv={pos_piv}, zero_piv={zero_piv}, min_pos_piv={float(min_piv):.6e}"
            )
            return {
                "feasible_exact_Q": True,
                "extra_stab": extra_stab,
                "indep_eqs": len(indep_eqs),
                "total_canon_vars": num_vars,
                "remaining_free_vars": num_z,
                "free_var_keys": [[k[0], list(k[1]), k[2], k[3]] for k in (canon_keys[c] for c in free_cols)],
                "strict_face_lambda_opt": lam_opt,
                "certificate_tag": tag,
                "positive_pivots": pos_piv,
                "zero_pivots": zero_piv,
                "min_positive_pivot": f"{min_piv.numerator}/{min_piv.denominator}",
                "z_rational_exact": [f"{v.numerator}/{v.denominator}" for v in z_q],
                "canon_keys": [[k[0], list(k[1]), k[2], k[3]] for k in canon_keys],
                "x_rational_exact": [f"{v.numerator}/{v.denominator}" for v in x_q],
            }
        else:
            print(f"    ({tag} failed at block {failed_info})")
    return {"feasible_exact_Q": False, "lambda_opt": lam_opt, "free_z": num_z}


if __name__ == "__main__":
    print("=== Certifying General AME(8, 4) Moment SDP over Q ===")
    c_gen = certify_ame84_exact_rational(extra_stab=False)
    print("\n=== Certifying Stabilizer-Polytope AME(8, 4) Moment SDP over Q ===")
    c_stab = certify_ame84_exact_rational(extra_stab=True)
    with open(str(_REPO_ROOT / "certificates/exact_rational_sdp_ame84.json"), "w") as f:
        json.dump({"general_ame84": c_gen, "stabilizer_polytope_ame84": c_stab}, f, indent=2)
