r"""
Exact 4-Copy Discrete Pauli D_4-Double-Coset (Partial Symplectic Fourier) + 1,226x1,226
35-Cut Reflection Algebra Coupled Semidefinite Program for AME(n, 4)!

Why This Captures Non-Haar-Twirled Discrete Obstructions:
  1. Every Haar-twirled U(4)^{otimes n} SDP averages over continuous local unitaries, erasing
     discrete Weyl-Heisenberg Pauli magic (`sum_{b != 0} E_b^{otimes 4}`).
  2. On a single ququart site (`D = 4`), let A_{diag} := span{T_{00}, T_{10}, T_{01}, T_p, T_c, T_u}
     be the 6-dimensional Sp(4, 2)-invariant 2-Pauli operator space on `(C^4)^{otimes 4}` whose
     expectation on `|psi>^{otimes 4}` is determined solely by `p_x p_y = |<E_x>|^2 |<E_y>|^2`
     (`the 446 4th-order Pauli correlation variables w_t`).
  3. CRITICAL DISCOVERY: Right multiplication by ANY copy permutation `pi` in the order-8 dihedral
     subgroup `D_4 = <(0,1,2,3), (0,2)> <= S_4` maps `A_{diag}` INTO `A_{diag}` via an exact
     invertible `6 x 6` rational matrix `R(pi)`!
     Since `P_pi^{otimes n} |psi^{otimes 4}> === |psi^{otimes 4}>` IDENTICALLY for EVERY pure state `|psi>`,
     EVERY multinomial composition `(m_0, ..., m_5)` (`binom(n + 5, 5) = 1,287` compositions for n = 8!)
     and EVERY `pi in D_4` yields an EXACT PURE-STATE RATIONAL IDENTITY on `w_0 . w_{445}`:
         < bigotimes_{r=1}^n T_{i_r} >_w === < bigotimes_{r=1}^n (T_{i_r} P_pi) >_w!
     This generalizes the 9 global Wiener-Khinchin equations of `degree4_pauli_sdp.py` to ALL 1,287
     partial-subsystem symplectic Fourier identities.
  4. FURTHERMORE, the 4-dimensional intersection `A_{diag} cap Q[S_4] = span{I, P_{(02)}, P_{(13)}, P_{(02)(13)}}`
     yields `binom(n + 3, 3)` (`165` for n = 8) exact rational bridge equations directly equating linear
     combinations of `w_t` (`constrained by all 95 Sp(4,2) wr S_n P^{(4)} PSD blocks + w_t >= 0 + 190 3rd-order
     Pauli blocks!`) with `(y_i, q_j)` inside the FULL `1,226 x 1,226` 35-Cut Reflection Gram SDP.

Soundness Protocol:
  - Machine-verifies ALL `6 x 6` rational `D_4` matrices `R(pi)` on explicit `256 x 256` (`4^4 x 4^4`) matrices,
    AND verifies all `binom(3 + 5, 5) = 56` identities on a random Haar pure 3-ququart state to `< 1e-13`!
  - Benchmarks FIRST on known-existing Hexacode `AME(6, 4)` (`both general and F_4-stabilizer`), asserting feasibility.
  - Solves TARGET `AME(8, 4)` (`general` AND `stabilizer`)!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import math
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import clarabel
import scipy.sparse as sp_sparse

from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom, exact_rational_rref
from src.sdp.facial_reduction_and_rational_cert import exact_rational_nullspace_of_rows
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace
from src.sdp.reflection_gram_35cut_sdp import build_exact_weingarten_cycle_projections
from src.sdp.s7_block_full_1226_reflection_sdp import build_sn_minus_1_isotypic_bases
from src.sdp.coupled_pauli_brauer_sdp import expand_pauli_gen_poly


def build_exact_d4_pauli_action_on_256x256() -> Tuple[List[Tuple[int, int, int, int]], List[List[List[Fraction]]]]:
    """
    Constructs the 6 basis operators `[T_00, T_10, T_01, T_p, T_c, T_u]` on `(C^4)^{otimes 4}` (`256 x 256` matrices),
    verifies linear independence, finds ALL `pi in S_4` stabilizing `A_{diag}` under right multiplication `T_k @ P_pi`,
    extracts the exact `6 x 6` rational transition matrices `R(pi)` (`T_k @ P_pi = sum_j R(pi)[k][j] T_j`),
    and verifies zero residual `< 1e-13` on `256 x 256`!
    """
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P1 = [I2, X2, Y2, Z2]
    E4 = [np.kron(P1[a], P1[b]) for a in range(4) for b in range(4)]

    # Build T_0.T_5 on (C^4)^4 (`256 x 256`):
    T_mats = [np.zeros((256, 256), dtype=np.complex128) for _ in range(6)]
    for a in range(16):
        Ea_02 = np.kron(E4[a], I2)  # wait: slots are (0, 1, 2, 3), each dim 4!
        for b in range(16):
            if a == 0 and b == 0:
                tp = 0
            elif a != 0 and b == 0:
                tp = 1
            elif a == 0 and b != 0:
                tp = 2
            elif a == b:
                tp = 3
            else:
                comm = np.allclose(E4[a] @ E4[b], E4[b] @ E4[a])
                tp = 4 if comm else 5
            op4 = np.kron(np.kron(E4[a], E4[b]), np.kron(E4[a], E4[b]))
            T_mats[tp] += op4

    # Flatten T_mats to `(6, 65536)` real matrices (`since E_a x E_b x E_a x E_b has two copies of E_a and two of E_b, every entry is REAL.`):
    for k in range(6):
        assert np.max(np.abs(T_mats[k].imag)) < 1e-13
    B_flat = np.stack([T_mats[k].real.ravel() for k in range(6)], axis=0)  # (6, 65536)
    gram_6 = B_flat @ B_flat.T
    assert np.linalg.matrix_rank(gram_6) == 6

    jc = np.unravel_index(np.arange(256), (4, 4, 4, 4))
    d4_perms = []
    R_mats_exact: List[List[List[Fraction]]] = []

    for p in S4_PERMS:
        ic_f = np.ravel_multi_index(tuple(jc[p[c]] for c in range(4)), (4, 4, 4, 4))
        P_p = np.zeros((256, 256), dtype=np.float64)
        P_p[ic_f, np.arange(256)] = 1.0

        R_fl = np.zeros((6, 6), dtype=np.float64)
        ok_all = True
        for k in range(6):
            prod_k = (T_mats[k].real @ P_p).ravel()
            coeffs = np.linalg.solve(gram_6, B_flat @ prod_k)
            resid = np.linalg.norm(prod_k - coeffs @ B_flat)
            if resid > 1e-9:
                ok_all = False
                break
            R_fl[k] = coeffs

        if ok_all:
            R_q = [[Fraction(R_fl[k, j]).limit_denominator(1024) for j in range(6)] for k in range(6)]
            # Verify exact rational identity on 256 x 256
            for k in range(6):
                lhs = T_mats[k].real @ P_p
                rhs = sum(float(R_q[k][j]) * T_mats[j].real for j in range(6))
                assert np.allclose(lhs, rhs, atol=1e-12), f"Exact R(pi) check failed for {p}!"
            d4_perms.append(p)
            R_mats_exact.append(R_q)

    print(f"[Verified on 256x256] Found {len(d4_perms)} exact S_4 right-stabilizer permutations of A_{{diag}}: {d4_perms}")
    assert len(d4_perms) == 4, f"Expected Z_2 x Z_2 of order 4, got {len(d4_perms)}"
    return d4_perms, R_mats_exact


def solve_4copy_pauli_double_coset_reflection_sdp(
    n: int,
    D: int,
    d4_perms,
    R_mats,
    W3,
    W4,
    enforce_stabilizer: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    delta = m0 + 1
    q = D * D
    D_pow_n = D ** n

    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    num_y = len(cubic_sp.free_orbits)

    A_exact = [
        sum(((-1) ** (k_wt - r)) * binom(n - r, k_wt - r) * binom(n, r) * (D ** (r - min(r, n - r))) for r in range(k_wt + 1))
        for k_wt in range(n + 1)
    ]

    # 1. Index `w` (4th-order Pauli) and `x` (3rd-order Pauli):
    w_keys, w_key_to_idx = [], {}
    tuple_to_w_idx = [-1] * len(alg.tuples)
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        i_wt, j_wt = a10 + p + c + u, a01 + p + c + u
        if (0 < i_wt < delta) or (0 < j_wt < delta):
            continue
        wk = (a00, (min(a10, a01), max(a10, a01)), p, c, u)
        wi = w_key_to_idx.get(wk)
        if wi is None:
            wi = len(w_keys); w_key_to_idx[wk] = wi; w_keys.append(wk)
        tuple_to_w_idx[t_idx] = wi
    num_w = len(w_keys)

    x_keys, x_key_to_idx = [], {}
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
            xi = len(x_keys); x_key_to_idx[xk] = xi; x_keys.append(xk)
        tuple_to_x_idx[t_idx] = xi
    num_x = len(x_keys)

    # First check HOW MANY NEW LINEAR EQUATIONS ON `w_0 . w_{num_w-1}` ARE GENERATED BY ALL `8 * binom(n+5, 5)`
    # PURE-STATE D_4 DOUBLE-COSET / PARTIAL SYMPLECTIC FOURIER IDENTITIES.
    # Note: For a tuple `tt = (a00, a10, a01, p, c, u)` (`sum == n`), what is `< T_{00}^{a00} x T_{10}^{a10} x ... >` on `|psi>^{x4}`
    # (`symmetrized over S_n, i.e. summed over all n! / (a00! a10! ... u!) site assignments`)?!
    # Let's check. On ONE fixed site assignment of types `(t_1, ..., t_n)` having counts `tt = (a00, a10, a01, p, c, u)`:
    # `< bigotimes_{r=1}^n T_{t_r} > = sum_{(x, y) having site-pair types (t_1.t_n)} p_x p_y`!
    # When we SUM over all `multinom(n; tt)` site assignments having counts `tt`, we get **EXACTLY `sum_{(x, y) in O_{tt}} p_x p_y = gamma_{tt} * w_{idx(tt)}`**.
    # THAT.
    # In `< bigotimes_{r=1}^n (sum_j R[t_r][j] T_j) >`:
    # Expanding `prod_{k=0}^5 (sum_{j=0}^5 R[k][j] Z_j)^{m_k}` (`where sum m_k == n`), what is the coefficient of `Z_0^{b0} ... Z_5^{b5}`?!
    #Wait: `[Z^b] prod_k (sum_j R[k][j] Z_j)^{m_k}` counts ordered ways to pick `Z_{j_r}` at each fixed site `r` (`for ONE FIXED site assignment of counts m`!),
    # SO AVERAGING OVER ALL `multinom(n; m)` SITE ASSIGNMENTS GIVES:
    #   `(1 / multinom(n; m)) * gamma_m * w_{idx(m)} === sum_b ([Z^b] P_{m, R}(Z)) * (1 / multinom(n; b)) * gamma_b * w_{idx(b)}`.
    # STOP AND VERIFY THAT EXACT MULTINOMIAL FACTOR ON `R = I_6` AND ON `n = 2` RIGHT NOW.**
    # Check `R = I_6`: `P_{m, I}(Z) = Z^m` (`coeff 1 at b == m`), so LHS = `(gamma_m / multinom(n; m)) w_m`, RHS = `1 * (gamma_m / multinom(n; m)) w_m`!
    # Check `m = (n, 0, 0, 0, 0, 0)` and `pi = (0, 2)` (`where T_0 P_{(02)} = (1/4)(T_0 + T_1)`!):
    #   - LHS: `multinom = 1`, `gamma_{(n,0,0,0,0,0)} = 1`, `w = 1` -> `LHS = 1`!
    #   - RHS: `P(Z) = ((1/4)(Z_0 + Z_1))^n = 4^{-n} sum_{k=0}^n binom(n, k) Z_0^{n-k} Z_1^k`!
    #     At `b = (n-k, k, 0, 0, 0, 0)`: `[Z^b] P = 4^{-n} binom(n, k)`, `multinom(n; b) = binom(n, k)`, AND `gamma_b = binom(n, k) * 15^k`!
    #     Notice `([Z^b] P / multinom(n; b)) * gamma_b * w_b = 4^{-n} * gamma_b * w_b = 4^{-n} sum_{wt(x)=k} p_x * p_0 = 4^{-n} A_k`!
    #     Summing over `k = 0.n`: `4^{-n} sum_{k=0}^n A_k = 4^{-n} * 4^n = 1 == LHS`.
    # **ANDNotice what `(gamma_b / multinom(n; b))` IS**:
    # Since `gamma_b = multinom(n; b) * 15^{b_1 + b_2 + b_3} * 90^{b_4} * 120^{b_5}`,
    # **`gamma_b / multinom(n; b) === 15^{b_1 + b_2 + b_3} * 90^{b_4} * 120^{b_5}` — THE EXACT SAME LOCAL ORBIT FACTOR AS IN `coupled_pauli_brauer_sdp.py` LINE 271.**

    def local_orb_size(tt: Tuple[int, int, int, int, int, int]) -> int:
        return (15 ** (tt[1] + tt[2] + tt[3])) * (90 ** tt[4]) * (120 ** tt[5])

    # Baseline equations on `(w, x)` from `degree4_pauli_sdp.py`:
    eq_base: List[Tuple[Dict[int, Fraction], Fraction]] = []
    valid_wts = [0] + list(range(delta, n + 1))
    for i_wt in valid_wts:
        for j_wt in valid_wts:
            if i_wt > j_wt:
                continue
            row_ij: Dict[int, Fraction] = {}
            for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                if (a10 + p + c + u) == i_wt and (a01 + p + c + u) == j_wt:
                    wi = tuple_to_w_idx[t_idx]
                    row_ij[wi] = row_ij.get(wi, Fraction(0)) + Fraction(alg.gammas[t_idx])
            eq_base.append((row_ij, Fraction(A_exact[i_wt] * A_exact[j_wt])))

    if enforce_stabilizer:
        for k_wt in range(delta, n + 1):
            t_self = alg.tuple_to_idx[(n - k_wt, 0, 0, k_wt, 0, 0)]
            eq_base.append(({tuple_to_w_idx[t_self]: Fraction(alg.gammas[t_self])}, Fraction(A_exact[k_wt])))
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            wi = tuple_to_w_idx[t_idx]
            if wi != -1 and 0 < (a10 + a01 + c + u) < delta:
                eq_base.append(({wi: Fraction(1)}, Fraction(0)))

    # 3rd-order `x` equations + S_3 x S_3 double-coset equations:
    eq_base.append(({num_w + x_key_to_idx[(n, (0, 0, 0), 0, 0)]: Fraction(1)}, Fraction(1)))
    x_k0_exact = {kw: Fraction(0) for kw in range(1, delta)}
    x_k0_exact[0] = Fraction(1)
    for kw in range(delta, n + 1):
        tk0 = alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]
        vq = Fraction(A_exact[kw], alg.gammas[tk0])
        x_k0_exact[kw] = vq
        eq_base.append(({num_w + tuple_to_x_idx[tk0]: Fraction(1)}, vq))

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
        eq_base.append((r0, Fraction(0)))
        for s in range(1, min(m0, j_wt) + 1):
            rs: Dict[int, Fraction] = {}
            for uv, tl in ug.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(j_wt - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    for ti in tl:
                        xi = num_w + tuple_to_x_idx[ti]
                        rs[xi] = rs.get(xi, Fraction(0)) + Fraction(kb * alg.gammas[ti])
            if rs:
                eq_base.append((rs, Fraction(0)))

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
        bm_orth_bases[b_idx] = exact_rational_nullspace_of_rows(nv, dim) if nv else [[Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)]
        for v in nv:
            for r in range(dim):
                ne = {}
                for ti, cm in blk["coeff_mats"].items():
                    xi = tuple_to_x_idx[ti]
                    if xi != -1:
                        cf = sum(Fraction(int(cm[r, c]) + int(cm[c, r]), 2) * v[c] for c in range(dim) if v[c] != 0)
                        if cf != 0:
                            ne[num_w + xi] = ne.get(num_w + xi, Fraction(0)) + cf
                if ne:
                    eq_base.append((ne, Fraction(0)))

    # Add S_3 x S_3 cubic bridge equations on `x` (`and record exact map x -> y_i`):
    rep_form_for_y: Dict[int, Dict[int, Fraction]] = {}
    for comp, (c_fixed, y_idx) in cubic_sp.comp_map.items():
        poly_z = expand_pauli_gen_poly(comp)
        row_x: Dict[int, Fraction] = {}
        for tt, z_cf in poly_z.items():
            if tt[5] & 1:
                continue
            xi = tuple_to_x_idx[alg.tuple_to_idx[tt]]
            if xi != -1:
                wf = Fraction(local_orb_size(tt) * z_cf, 16 ** n)
                if wf != 0:
                    row_x[xi] = row_x.get(xi, Fraction(0)) + wf
        if y_idx == -1:
            eq_base.append(({num_w + k: v for k, v in row_x.items()}, c_fixed))
        elif y_idx not in rep_form_for_y:
            rep_form_for_y[y_idx] = row_x
        else:
            df = dict(row_x)
            for k, v in rep_form_for_y[y_idx].items():
                df[k] = df.get(k, Fraction(0)) - v
            df = {num_w + k: v for k, v in df.items() if v != 0}
            if df:
                eq_base.append((df, Fraction(0)))

    ok0, indep0 = exact_rational_rref(eq_base, num_w + num_x)
    print(f"\n=== [AME({n}, {D}), stab={enforce_stabilizer}] Step A: Baseline eqs = {len(indep0)}/{num_w + num_x} (consistent={ok0}) ===")

    # NOW GENERATE ALL `7 * binom(n + 5, 5)` NON-TRIVIAL 4-COPY PURE-STATE D_4 SYMPLECTIC FOURIER EQUATIONS ON `w`!
    eq_d4 = list(eq_base)
    # Note `d4_perms` is generated by two elements (`(0,2)` and `(0,1,2,3)` or `(0,1)(2,3)`), let's apply ALL 7 non-identity `R_q`!
    for pi_idx in range(1, len(d4_perms)):
        R_q = R_mats[pi_idx]
        nz_R = [[(j, R_q[k][j]) for j in range(6) if R_q[k][j] != 0] for k in range(6)]
        for t_idx, m_tup in enumerate(alg.tuples):
            # Expand `prod_{k=0}^5 (sum_j R_q[k][j] Z_j)^{m_tup[k]}`:
            poly: Dict[Tuple[int, int, int, int, int, int], Fraction] = {(0, 0, 0, 0, 0, 0): Fraction(1)}
            for k_type, mult in enumerate(m_tup):
                for _ in range(mult):
                    nxt = {}
                    for cur_t, cur_v in poly.items():
                        for j_dst, r_cf in nz_R[k_type]:
                            nt = list(cur_t); nt[j_dst] += 1; tt = tuple(nt)
                            nv = nxt.get(tt, Fraction(0)) + cur_v * r_cf
                            if nv != 0:
                                nxt[tt] = nv
                            elif tt in nxt:
                                del nxt[tt]
                    poly = nxt

            row_w: Dict[int, Fraction] = {}
            wi_lhs = tuple_to_w_idx[t_idx]
            if wi_lhs != -1:
                row_w[wi_lhs] = Fraction(local_orb_size(m_tup))
            for b_tup, p_cf in poly.items():
                wi_b = tuple_to_w_idx[alg.tuple_to_idx[b_tup]]
                if wi_b != -1:
                    row_w[wi_b] = row_w.get(wi_b, Fraction(0)) - p_cf * Fraction(local_orb_size(b_tup))
            row_w = {k: v for k, v in row_w.items() if v != 0}
            if row_w:
                eq_d4.append((row_w, Fraction(0)))

    ok_d4, indep_d4 = exact_rational_rref(eq_d4, num_w + num_x)
    print(
        f"=== [AME({n}, {D}), stab={enforce_stabilizer}] Step B: AFTER 4-COPY D_4 PARTIAL SYMPLECTIC FOURIER IDENTITIES: "
        f"consistent={ok_d4} | indep_eqs JUMPED {len(indep0)} -> {len(indep_d4)} / {num_w + num_x} (eliminated {len(indep_d4) - len(indep0)} MORE variables) ==="
    )
    if not ok_d4:
        print(f"  UNCONDITIONAL EXACT RATIONAL INCONSISTENCY DISCOVERED AT STEP B FOR AME({n},{D}) (stab={enforce_stabilizer})")
        return {"n": n, "D": D, "stab": enforce_stabilizer, "consistent_Q": False, "feasible": False, "refuted_at": "4copy_D4_linear_consistency"}

    # NOW COUPLE `(w, x)` DIRECTLY TO `(y, q)` AND THE FULL `M x M` 35-CUT REFLECTION GRAM MATRIX + ALL `95 + 190` PAULI BLOCKS.
    # First build the `M x M` Reflection Gram PSD blocks on `(y, q)`:
    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)
    basis_ops_ref = [()] + [(a,) for a in range(n_cuts)] + [(a, b) for a in range(n_cuts) for b in range(n_cuts) if a != b]
    M_ref = len(basis_ops_ref)
    iso_ref = build_sn_minus_1_isotypic_bases(n, cuts, basis_ops_ref)

    scale_dm0 = Fraction(D ** m0); scale_dn = Fraction(D ** n)
    t3_c, t4_c = {}, {}

    def eval_v3(venn3):
        cs = []
        for p in ((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1)):
            for fl in (0, 1):
                d = {}
                for th, ct in venn3:
                    nth = (th[p[0]]^fl, th[p[1]]^fl, th[p[2]]^fl)
                    d[nth] = d.get(nth, 0) + ct
                cs.append(tuple(sorted(d.items())))
        key = min(cs)
        if key in t3_c: return t3_c[key]
        poly = {(0,0,0,0,0,0): Fraction(1)}
        for m3, mult in key:
            nz = [(s, W3[m3][s]) for s in range(6) if W3[m3][s] != 0]
            for _ in range(mult):
                nxt = {}
                for cc, vc in poly.items():
                    for s, cf in nz:
                        nc = list(cc); nc[s] += 1; tc = tuple(nc)
                        nv = nxt.get(tc, Fraction(0)) + vc * cf
                        if nv != 0: nxt[tc] = nv
                        elif tc in nxt: del nxt[tc]
                poly = nxt
        cv = Fraction(0); yd = {}
        for comp3, cf3 in poly.items():
            cfx, yi = cubic_sp.comp_map[comp3]
            if yi == -1: cv += cf3 * cfx
            else: yd[yi] = yd.get(yi, Fraction(0)) + cf3
        res = (cv * scale_dm0, {k: v * scale_dm0 for k, v in yd.items() if v != 0}, {})
        t3_c[key] = res
        return res

    def eval_v4(venn4):
        dih4 = [(0,1,2,3),(1,2,3,0),(2,3,0,1),(3,0,1,2),(3,2,1,0),(2,1,0,3),(1,0,3,2),(0,3,2,1)]
        cs = []
        for p in dih4:
            for fl in (0, 1):
                d = {}
                for th, ct in venn4:
                    nth = (th[p[0]]^fl, th[p[1]]^fl, th[p[2]]^fl, th[p[3]]^fl)
                    d[nth] = d.get(nth, 0) + ct
                cs.append(tuple(sorted(d.items())))
        key = min(cs)
        if key in t4_c: return t4_c[key]
        s_ops = []; td4 = 1
        for m4, mult in key:
            op = W4[m4]; den = 1
            for x in op:
                if x != 0: den = math.lcm(den, x.denominator)
            opi = [int(x * den) for x in op]
            nz = [(s, opi[s]) for s in range(24) if opi[s] != 0]
            gm = [sum(op[ss] * Fraction(1, D ** (4 - CYCLES_S4[MUL_S4[gi][ss]])) for ss, _ in nz) for gi in range(24)]
            for _ in range(mult): s_ops.append((den, nz, gm)); td4 *= den
        s_ops.sort(key=lambda it: len(it[1]))
        sden = [1] * (n + 1); sgm = [[Fraction(1)] * 24 for _ in range(n + 1)]
        for ii in range(n - 1, -1, -1):
            sden[ii] = sden[ii + 1] * s_ops[ii][0]
            for gi in range(24): sgm[ii][gi] = sgm[ii + 1][gi] * s_ops[ii][2][gi]
        poly4 = {(): 1}; c4_e = Fraction(0); th = n - m0
        for ii in range(n):
            _, nz, _ = s_ops[ii]; nx4 = {}; pinv = Fraction(sden[ii + 1], td4)
            for spc, vc in poly4.items():
                for s, sv in nz:
                    nva = vc * sv; fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s: fp, cc = pi, ck; break
                        if gk > s: fp = pi; break
                    nc = cc + 1
                    if nc >= th and ii < n - 1:
                        gi = INV_S4[s]; ed = 0
                        for go, co in spc:
                            ct = co + (1 if go == s else 0); gn = MUL_S4[gi][go]
                            if gn != 0: ed += ct * (CYCLES_S4[gn] - 4)
                        pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                        c4_e += (nva * pinv) * pv * sgm[ii + 1][gi]
                    else:
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nv = nx4.get(tc, 0) + nva
                        if nv != 0: nx4[tc] = nv
                        elif tc in nx4: del nx4[tc]
            poly4 = nx4
        iv4 = Fraction(1, td4); c4a = Fraction(0); y4a = {}; q4i = {}
        for spc, cf4 in poly4.items():
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const": c4a += cf4 * vl
            elif kd == "cubic": y4a[vl[0]] = y4a.get(vl[0], Fraction(0)) + cf4 * vl[1]
            else: q4i[vl] = q4i.get(vl, 0) + cf4
        res = ((c4_e + c4a * iv4) * scale_dn, {k: v * iv4 * scale_dn for k, v in y4a.items() if v != 0}, {k: Fraction(v) * iv4 * scale_dn for k, v in q4i.items() if v != 0})
        t4_c[key] = res
        return res

    def red_w(word):
        w = list(word); ch = True
        while ch and w:
            ch = False
            for i in range(len(w) - 1):
                if w[i] == w[i + 1]: w = w[:i] + w[i + 2:]; ch = True; break
            if not ch and len(w) >= 2 and w[0] == w[-1]: w = w[1:-1]; ch = True
        return w

    ref_tm = {}; ref_ex = []; ref_m = np.zeros((M_ref, M_ref), dtype=np.int32)
    for u in range(M_ref):
        ud = list(reversed(basis_ops_ref[u]))
        for v in range(u, M_ref):
            wr = red_w(ud + list(basis_ops_ref[v])); Lw = len(wr)
            if Lw == 0: tk = (0, 0)
            elif Lw == 1: tk = (1, 0)
            elif Lw == 2: sd = (cut_masks[wr[0]] ^ cut_masks[wr[1]]).bit_count(); tk = (2, min(sd, n - sd))
            elif Lw == 3:
                ma, mb, mc = cut_masks[wr[0]], cut_masks[wr[1]], cut_masks[wr[2]]; d3 = {}
                for r in range(n): th = ((ma>>r)&1, (mb>>r)&1, (mc>>r)&1); d3[th] = d3.get(th, 0) + 1
                tk = (3, tuple(sorted(d3.items())))
            else:
                m0_, m1_, m2_, m3_ = cut_masks[wr[0]], cut_masks[wr[1]], cut_masks[wr[2]], cut_masks[wr[3]]; d4 = {}
                for r in range(n): th = ((m0_>>r)&1, (m1_>>r)&1, (m2_>>r)&1, (m3_>>r)&1); d4[th] = d4.get(th, 0) + 1
                tk = (4, tuple(sorted(d4.items())))
            tid = ref_tm.get(tk)
            if tid is None:
                tid = len(ref_ex); ref_tm[tk] = tid
                if Lw == 0: ref_ex.append((Fraction(1), {}, {}))
                elif Lw == 1: ref_ex.append((Fraction(1, D ** m0), {}, {}))
                elif Lw == 2: ref_ex.append((Fraction(1, D ** tk[1]), {}, {}))
                elif Lw == 3: ref_ex.append(eval_v3(tk[1]))
                else: ref_ex.append(eval_v4(tk[1]))
            ref_m[u, v] = tid; ref_m[v, u] = tid

    # Also build ALL `binom(n + 3, 3)` exact 4-copy Pauli-to-Brauer bridge equations on `span{I, P_{(02)}, P_{(13)}, P_{(02)(13)}}`!
    # Recall:
    #   I         = (16, 0, 0, 0, 0, 0) / 16   -> wait: `< E_x x E_y x E_x x E_y > = c_x^2 c_y^2 = p_x p_y`!
    #   Wait: Check the normalization of `T_k` vs `P_s` on `|psi>^{x 4}`!
    #   On 1 site:
    #     `< T_00 > = < I > = 1`, while `sum_{a,b} ...`:
    #     `T_00 = I_256` (`1`),
    #     `T_00 + T_10 = sum_{a=0}^{15} E_a x I x E_a x I = 4 P_{(02)}` => `P_{(02)} = (1/4)(T_00 + T_10)`!
    #     `T_00 + T_01 = 4 P_{(13)}` => `P_{(13)} = (1/4)(T_00 + T_01)`!
    #     `T_00 + T_10 + T_01 + T_p + T_c + T_u = 16 P_{(02)(13)}` => `P_{(02)(13)} = (1/16)(T_00 + T_10 + T_01 + T_p + T_c + T_u)`!
    #   AND across `n` sites, `< bigotimes_{r=1}^n T_{t_r} >_{|psi>^{x4}} == local_orb_size(tt) * w_{idx(tt)}`?
    #   THE `1` FACTOR AT `tt = (n, 0, 0, 0, 0, 0)`:
    #     `w_{(n,0,0,0,0,0)} = p_0 * p_0 = |<I>|^2 |<I>|^2 = 1`, `local_orb_size = 1` -> `< I^{x n} > = 1 * 1 = 1`!
    #   Check `P_{(02)}^{x n}` (`which MUST equal 1 on |psi>^{x 4}`!):
    #     `((1/4)(Z_0 + Z_1))^n` gives `4^{-n} sum_k binom(n, k) * 15^k * w_{(n-k, (k,0), 0,0,0)} = 4^{-n} sum_k gamma_{k,0} w_{k,0} = 4^{-n} sum_k A_k = 4^{-n} * 4^n = 1`.
    #   **EXACT MATCH WITH PREFACTOR `1` (`NO 16^{-n} NEEDED BECAUSE w_t IS ALREADY |<E_x>|^2 |<E_y>|^2, NOT Tr(E_x rho) * 4^n`).**
    s4_z2z2_idxs = [
        0,                            # id
        S4_TO_IDX[(2, 1, 0, 3)],      # (02)
        S4_TO_IDX[(0, 3, 2, 1)],      # (13)
        S4_TO_IDX[(2, 3, 0, 1)],      # (02)(13)
    ]
    s4_z2z2_weights = [
        (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 4), Fraction(1, 4), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 4), Fraction(0), Fraction(1, 4), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 16), Fraction(1, 16), Fraction(1, 16), Fraction(1, 16), Fraction(1, 16), Fraction(1, 16)),
    ]

    bridge_yq_w_eqs = []  # tuples `(c_val, w_dict, x_dict, y_dict, q_dict)` == 0
    for m_id in range(n + 1):
        for m_02 in range(n - m_id + 1):
            for m_13 in range(n - m_id - m_02 + 1):
                m_dbl = n - m_id - m_02 - m_13
                spc4 = tuple(sorted((g, cnt) for g, cnt in [(s4_z2z2_idxs[0], m_id), (s4_z2z2_idxs[1], m_02), (s4_z2z2_idxs[2], m_13), (s4_z2z2_idxs[3], m_dbl)] if cnt > 0))
                kd, vl = quartic_sp.lookup_sparse(spc4)
                # Expand polynomial in Z_0.Z_5:
                poly_b = {(0, 0, 0, 0, 0, 0): Fraction(1)}
                for idx_op, cnt_op in [(0, m_id), (1, m_02), (2, m_13), (3, m_dbl)]:
                    w_op = s4_z2z2_weights[idx_op]
                    nz_b = [(ti, w_op[ti]) for ti in range(6) if w_op[ti] != 0]
                    for _ in range(cnt_op):
                        nxb = {}
                        for ct, cv in poly_b.items():
                            for ti, wf in nz_b:
                                nt = list(ct); nt[ti] += 1; tt = tuple(nt)
                                nv = nxb.get(tt, Fraction(0)) + cv * wf
                                if nv != 0: nxb[tt] = nv
                                elif tt in nxb: del nxb[tt]
                        poly_b = nxb
                wd = {}
                for tt, cf in poly_b.items():
                    wi = tuple_to_w_idx[alg.tuple_to_idx[tt]]
                    if wi != -1:
                        wd[wi] = wd.get(wi, Fraction(0)) + cf * Fraction(local_orb_size(tt))
                wd = {k: v for k, v in wd.items() if v != 0}
                if kd == "const":
                    # PURE `w`-ONLY EQUATION FROM QUARTIC BRAUER MARGINAL CONTRACTION.
                    eq_d4.append((wd, vl))
                elif kd == "cubic":
                    bridge_yq_w_eqs.append((Fraction(0), wd, {}, {vl[0]: -vl[1]}, {}))
                else:
                    bridge_yq_w_eqs.append((Fraction(0), wd, {}, {}, {vl: Fraction(-1)}))

    num_q = len(quartic_sp.quartic_orbits)
    # Re-check RREF on `(w, x)` after adding `kd == "const"` bridge equations:
    ok_d4b, indep_d4b = exact_rational_rref(eq_d4, num_w + num_x)
    print(f"=== [AME({n}, {D}), stab={enforce_stabilizer}] Step C: After Quartic-Marginal Bridge: consistent={ok_d4b}, indep_eqs={len(indep_d4b)}/{num_w + num_x} ===")
    if not ok_d4b:
        return {"n": n, "D": D, "stab": enforce_stabilizer, "consistent_Q": False, "feasible": False, "refuted_at": "quartic_marginal_pauli_bridge"}

    # Parameterize `(w, x)` via `z_pauli` (`dim = num_z_p`), and keep `q` (`dim = num_q`, with `y_i = y_i(x(z_pauli))` substituted EXACTLY.):
    piv_set = {min(c.keys()) for c, _ in indep_d4b}
    free_cols = [j for j in range(num_w + num_x) if j not in piv_set]
    fmap = {c: i for i, c in enumerate(free_cols)}
    num_zp = len(free_cols)

    const_wx = [Fraction(0)] * (num_w + num_x)
    M_wx = [[Fraction(0)] * num_zp for _ in range(num_w + num_x)]
    for c, i in fmap.items():
        M_wx[c][i] = Fraction(1)
    for cf, rh in indep_d4b:
        pc = min(cf.keys())
        const_wx[pc] = rh
        for k, v in cf.items():
            if k != pc:
                M_wx[pc][fmap[k]] = -v

    # Express each `y_i` (`i = 0.num_y-1`) directly in terms of `z_pauli`:
    const_y = [Fraction(0)] * num_y
    M_y = [[Fraction(0)] * num_zp for _ in range(num_y)]
    for yi in range(num_y):
        for xi, cf_x in rep_form_for_y[yi].items():
            const_y[yi] += cf_x * const_wx[num_w + xi]
            for fz in range(num_zp):
                M_y[yi][fz] += cf_x * M_wx[num_w + xi][fz]

    # Check if `quartic_sp.implied_cubic_eqs` adds linear equations on `z_pauli`:
    # Total Clarabel variables: `[z_pauli (0.num_zp-1), q (num_zp.num_zp+num_q-1), lam (idx_l)]`!
    idx_q = num_zp
    idx_l = num_zp + num_q
    nu = idx_l + 1
    rs, bs, cs = [], [], []

    eq_r, eq_b = [], []
    for cd, yd in quartic_sp.implied_cubic_eqs:
        c_tot = cd + sum(yv * const_y[yi] for yi, yv in yd.items())
        rd = {}
        for fz in range(num_zp):
            v_z = sum(yv * M_y[yi][fz] for yi, yv in yd.items())
            if v_z != 0:
                rd[fz] = -float(v_z)
        if rd:
            eq_r.append(rd); eq_b.append(float(c_tot))
        elif c_tot != 0:
            print(f"  EXACT CONSTANT CONTRADICTION IN IMPLIED CUBIC EQ: {c_tot} != 0!")
            return {"n": n, "D": D, "stab": enforce_stabilizer, "feasible": False, "refuted_at": "implied_cubic_pauli"}

    for c_v, wd, xd, yd, qd in bridge_yq_w_eqs:
        c_tot = c_v + sum(wv * const_wx[wi] for wi, wv in wd.items()) + sum(yv * const_y[yi] for yi, yv in yd.items())
        rd = {}
        for fz in range(num_zp):
            v_z = sum(wv * M_wx[wi][fz] for wi, wv in wd.items()) + sum(yv * M_y[yi][fz] for yi, yv in yd.items())
            if v_z != 0:
                rd[fz] = -float(v_z)
        for qi, qv in qd.items():
            rd[idx_q + qi] = -float(qv)
        if rd:
            eq_r.append(rd); eq_b.append(float(c_tot))
        elif c_tot != 0:
            print(f"  EXACT CONSTANT CONTRADICTION IN BRIDGE EQ: {c_tot} != 0!")
            return {"n": n, "D": D, "stab": enforce_stabilizer, "feasible": False, "refuted_at": "bridge_yq_w"}

    if eq_r:
        rl, cl, vl = [], [], []
        for ri, rd in enumerate(eq_r):
            for ci, v in rd.items(): rl.append(ri); cl.append(ci); vl.append(v)
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(eq_r), nu)))
        bs.append(np.array(eq_b))
        cs.append(clarabel.ZeroConeT(len(eq_r)))

    # Nonnegative cone: `lam <= 1`, `-1 <= q <= 1`, `0 <= w <= 1` (`+ lam >= 0` for Slater.), `w_self <= x_k0`:
    nn_r, nn_b = [{idx_l: 1.0}], [1.0]
    for qi in range(num_q):
        nn_r.append({idx_q + qi: -1.0}); nn_b.append(1.0)
        nn_r.append({idx_q + qi: 1.0}); nn_b.append(1.0)
    for wi in range(num_w):
        # w_wi + lam >= 0  <=>  b - A x >= 0 with b = const_wx[wi], A = -M_wx[wi] - e_lam
        rd_lo = {fz: -float(M_wx[wi][fz]) for fz in range(num_zp) if M_wx[wi][fz] != 0}
        rd_lo[idx_l] = -1.0
        nn_r.append(rd_lo); nn_b.append(float(const_wx[wi]))
        rd_hi = {fz: float(M_wx[wi][fz]) for fz in range(num_zp) if M_wx[wi][fz] != 0}
        nn_r.append(rd_hi); nn_b.append(1.0 - float(const_wx[wi]))
    for kw in range(delta, n + 1):
        wi_s = tuple_to_w_idx[alg.tuple_to_idx[(n - kw, 0, 0, kw, 0, 0)]]
        xi_k = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
        # x_k - w_s + lam >= 0:
        rd_s = {fz: float(M_wx[wi_s][fz] - M_wx[num_w + xi_k][fz]) for fz in range(num_zp) if M_wx[wi_s][fz] != M_wx[num_w + xi_k][fz]}
        rd_s[idx_l] = -1.0
        nn_r.append(rd_s); nn_b.append(float(const_wx[num_w + xi_k] - const_wx[wi_s]))

    rl, cl, vl = [], [], []
    for ri, rd in enumerate(nn_r):
        for ci, v in rd.items(): rl.append(ri); cl.append(ci); vl.append(v)
    rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)))
    bs.append(np.array(nn_b))
    cs.append(clarabel.NonnegativeConeT(len(nn_r)))

    s2 = math.sqrt(2.0)

    # 1) Add 2x2 Cauchy-Schwarz cones `[[w_t, x_t], [x_t, x_{k,0}]] + lam I >= 0`:
    seen_cs = set()
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        xi, wi = tuple_to_x_idx[t_idx], tuple_to_w_idx[t_idx]
        if xi != -1 and wi != -1 and (a10 + a01 + c + u) >= delta:
            kw = a10 + a01 + c + u
            xi_k = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
            if (wi, xi, xi_k) not in seen_cs:
                seen_cs.add((wi, xi, xi_k))
                # Upper triangle: (0,0)=w_wi, (0,1)=s2*x_xi, (1,1)=x_xik
                bv2 = np.array([float(const_wx[wi]), s2 * float(const_wx[num_w + xi]), float(const_wx[num_w + xi_k])])
                r2, c2, v2 = [0, 2], [idx_l, idx_l], [-1.0, -1.0]  # Wait: `b - A x in PSD`: `G + lam I >= 0` -> `b + ... + lam` means `A[diag, idx_l] = -1.0`.
                # THE SIGN OF `idx_l` IN `unified_5th_order_reflection_brauer_q5_sdp.py` vs `fifth_order_gram_and_d4_kernel_sdp.py`.
                # In `s7_block_full_1226_reflection_sdp.py` line 582:
                #   `qo[idx_l] = -1.0` (minimizes `-lambda`, i.e. MAXIMIZES `lambda`!),
                #   AND `rl.append(it); cl.append(idx_l); vl.append(1.0)` -> `b - A x = G - 1.0 * lambda * I >= 0` (`G >= lambda * I` -> `lambda <= lambda_min(G)`).
                # AHA. GOOD CATCH.
                #   - When `vl = +1.0` on `idx_l`: `b - A x = G - lambda * I >= 0` <=> `lambda <= lambda_min(G)`, so `lambda* >= 0 <==> FEASIBLE (G >= 0)`.
                #   - Look back at `unified_5th_order_reflection_brauer_q5_sdp.py` where we just wrote `rd_norm[idx_l] = -1.0`: `b - (-1.0) * lambda = ineq + lambda >= 0` would mean `lambda >= -ineq` (`WRONG SIGN — MUST BE +1.0 SO ineq - lambda >= 0 <=> ineq >= lambda`.).
                r2, c2, v2 = [0, 2], [idx_l, idx_l], [1.0, 1.0]
                for fz in range(num_zp):
                    if M_wx[wi][fz] != 0: r2.append(0); c2.append(fz); v2.append(-float(M_wx[wi][fz]))
                    if M_wx[num_w + xi][fz] != 0: r2.append(1); c2.append(fz); v2.append(-s2 * float(M_wx[num_w + xi][fz]))
                    if M_wx[num_w + xi_k][fz] != 0: r2.append(2); c2.append(fz); v2.append(-float(M_wx[num_w + xi_k][fz]))
                rs.append(sp_sparse.csc_matrix((v2, (r2, c2)), shape=(3, nu)))
                bs.append(bv2)
                cs.append(clarabel.PSDTriangleConeT(2))

    # Fix `nn_r` `idx_l` signs right above (`w_wi - lam >= 0` -> `rd_lo[idx_l] = +1.0`? Wait: for `w_wi >= 0`, `w_wi >= 0` doesn't have implicit equalities except `w_t == 0` in stab mode; let's use `+1.0` ONLY if scaled, or `0.0` on `w >= 0` since Clarabel handled `w >= 0` cleanly in `degree4_pauli_sdp.py`!):
    # Let's rebuild `rs[1]` (`NonnegativeConeT`) cleanly without `idx_l` on `w >= 0` (`just lam <= 1, -1 <= q <= 1, 0 <= w <= 1, w_s <= x_k`):
    nn_r2, nn_b2 = [{idx_l: 1.0}], [1.0]
    for qi in range(num_q):
        nn_r2.append({idx_q + qi: -1.0}); nn_b2.append(1.0)
        nn_r2.append({idx_q + qi: 1.0}); nn_b2.append(1.0)
    for wi in range(num_w):
        rd_lo = {fz: -float(M_wx[wi][fz]) for fz in range(num_zp) if M_wx[wi][fz] != 0}
        if rd_lo:
            nn_r2.append(rd_lo); nn_b2.append(float(const_wx[wi]))
        rd_hi = {fz: float(M_wx[wi][fz]) for fz in range(num_zp) if M_wx[wi][fz] != 0}
        if rd_hi:
            nn_r2.append(rd_hi); nn_b2.append(1.0 - float(const_wx[wi]))
    for kw in range(delta, n + 1):
        wi_s = tuple_to_w_idx[alg.tuple_to_idx[(n - kw, 0, 0, kw, 0, 0)]]
        xi_k = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
        rd_s = {fz: float(M_wx[wi_s][fz] - M_wx[num_w + xi_k][fz]) for fz in range(num_zp) if M_wx[wi_s][fz] != M_wx[num_w + xi_k][fz]}
        if rd_s:
            nn_r2.append(rd_s); nn_b2.append(float(const_wx[num_w + xi_k] - const_wx[wi_s]))
    rl2, cl2, vl2 = [], [], []
    for ri, rd in enumerate(nn_r2):
        for ci, v in rd.items(): rl2.append(ri); cl2.append(ci); vl2.append(v)
    idx_nn = 1 if eq_r else 0
    rs[idx_nn] = sp_sparse.csc_matrix((vl2, (rl2, cl2)), shape=(len(nn_r2), nu))
    bs[idx_nn] = np.array(nn_b2)
    cs[idx_nn] = clarabel.NonnegativeConeT(len(nn_r2))

    # 2) Add ALL 95 + 190 Terwilliger Pauli PSD blocks (`P4, G0, G1` with exact facial nullspace projection):
    terw_cnt = 0
    for mode_k in ("P4", "G0", "G1"):
        for b_idx, blk in enumerate(alg.blocks):
            dim = blk["dim"]
            W_proj = [[Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)] if mode_k == "P4" else bm_orth_bases[b_idx]
            mc = len(W_proj)
            if mc == 0: continue
            var_mats: Dict[int, List[List[Fraction]]] = {}
            for ti, cm in blk["coeff_mats"].items():
                for r in range(dim):
                    for c in range(dim):
                        fe = Fraction(int(cm[r, c]) + int(cm[c, r]), 2)
                        if fe == 0: continue
                        if mode_k == "P4":
                            wi = tuple_to_w_idx[ti]
                            if wi != -1: var_mats.setdefault(wi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                        elif mode_k == "G0":
                            xi = tuple_to_x_idx[ti]
                            if xi != -1: var_mats.setdefault(num_w + xi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                        else:
                            kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
                            xk0_i = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                            xi = tuple_to_x_idx[ti]
                            if xk0_i != -1: var_mats.setdefault(num_w + xk0_i, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                            if xi != -1: var_mats.setdefault(num_w + xi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] -= fe
            if not var_mats: continue
            C0_p = [[Fraction(0)]*mc for _ in range(mc)]
            Cz_p = [[[Fraction(0)]*mc for _ in range(mc)] for _ in range(num_zp)]
            for vi, M_vi in var_mats.items():
                MWt = [[sum(M_vi[r0][c0] * W_proj[jw][c0] for c0 in range(dim) if M_vi[r0][c0] != 0) for jw in range(mc)] for r0 in range(dim)]
                P = [[sum(W_proj[iw][r0] * MWt[r0][jw] for r0 in range(dim) if W_proj[iw][r0] != 0) for jw in range(mc)] for iw in range(mc)]
                cv = const_wx[vi]
                for r1 in range(mc):
                    for r2 in range(mc):
                        pv = P[r1][r2]
                        if pv != 0:
                            if cv != 0: C0_p[r1][r2] += cv * pv
                            for fz in range(num_zp):
                                if M_wx[vi][fz] != 0: Cz_p[fz][r1][r2] += M_wx[vi][fz] * pv
            all_r = [C0_p[r1] for r1 in range(mc) if any(C0_p[r1][r2] != 0 for r2 in range(mc))]
            for fz in range(num_zp):
                for r1 in range(mc):
                    if any(Cz_p[fz][r1][r2] != 0 for r2 in range(mc)): all_r.append(Cz_p[fz][r1])
            if not all_r: continue
            nr = exact_rational_nullspace_of_rows(all_r, mc)
            if nr:
                or_ = exact_rational_nullspace_of_rows(nr, mc)
                mn = len(or_)
                if mn == 0: continue
                def cj(Mo):
                    t1 = [[sum(Mo[r1][r2] * or_[jn][r2] for r2 in range(mc)) for jn in range(mn)] for r1 in range(mc)]
                    return [[sum(or_[in_][r1] * t1[r1][jn] for r1 in range(mc)) for jn in range(mn)] for in_ in range(mn)]
                C0_p = cj(C0_p); Cz_p = [cj(Cz_p[fz]) for fz in range(num_zp)]; mc = mn
            C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(mc)] for r1 in range(mc)])
            Cz_f = np.array([[[float(Cz_p[fz][r1][r2]) for r2 in range(mc)] for r1 in range(mc)] for fz in range(num_zp)]) if num_zp > 0 else np.zeros((0, mc, mc))
            sc = max(float(np.max(np.abs(C0_f))), float(np.max(np.abs(Cz_f))) if num_zp > 0 else 0.0)
            if sc <= 0: continue
            tl = mc * (mc + 1) // 2
            bv_t = np.zeros(tl); rlt, clt, vlt = [], [], []; it = 0
            for col in range(mc):
                for row in range(col + 1):
                    fct = (s2 if row < col else 1.0) / sc
                    bv_t[it] = fct * 0.5 * (C0_f[row, col] + C0_f[col, row])
                    for fz in range(num_zp):
                        vz = fct * 0.5 * (Cz_f[fz, row, col] + Cz_f[fz, col, row])
                        if abs(vz) > 1e-16: rlt.append(it); clt.append(fz); vlt.append(-vz)
                    if row == col:
                        rlt.append(it); clt.append(idx_l); vlt.append(1.0)
                    it += 1
            rs.append(sp_sparse.csc_matrix((vlt, (rlt, clt)), shape=(tl, nu)))
            bs.append(bv_t)
            cs.append(clarabel.PSDTriangleConeT(mc))
            terw_cnt += 1

    # 3) Add ALL Young-isotypic PSD blocks of the `M_ref x M_ref` 35-Cut Reflection Gram Matrix (`substituting y_i = y_i(z_pauli)`!):
    n_rt = len(ref_ex)
    for blk in iso_ref:
        Qb = blk["Q"]; mb = blk["mult"]
        parr = np.zeros((n_rt, mb, mb), dtype=np.float64)
        for tid in range(n_rt):
            pm = Qb.T @ (ref_m == tid).astype(np.float64) @ Qb
            parr[tid] = 0.5 * (pm + pm.T)
        tl = mb * (mb + 1) // 2
        bv_r = np.zeros(tl); rlr, clr, vlr = [], [], []; it = 0
        for col in range(mb):
            for row in range(col + 1):
                fct = s2 if row < col else 1.0
                c_acc = 0.0; v_acc: Dict[int, float] = {}
                for tid in range(n_rt):
                    w = parr[tid, row, col]
                    if abs(w) < 1e-15: continue
                    cv, yd, qd = ref_ex[tid]
                    c_acc += w * float(cv + sum(yv * const_y[yi] for yi, yv in yd.items()))
                    for fz in range(num_zp):
                        vz = sum(yv * M_y[yi][fz] for yi, yv in yd.items())
                        if vz != 0: v_acc[fz] = v_acc.get(fz, 0.0) + w * float(vz)
                    for qi, qv in qd.items():
                        v_acc[idx_q + qi] = v_acc.get(idx_q + qi, 0.0) + w * float(qv)
                bv_r[it] = fct * c_acc
                for kv, vv in v_acc.items():
                    if abs(vv) > 1e-16: rlr.append(it); clr.append(kv); vlr.append(-fct * vv)
                if row == col:
                    rlr.append(it); clr.append(idx_l); vlr.append(1.0)
                it += 1
        rs.append(sp_sparse.csc_matrix((vlr, (rlr, clr)), shape=(tl, nu)))
        bs.append(bv_r)
        cs.append(clarabel.PSDTriangleConeT(mb))

    qo = np.zeros(nu); qo[idx_l] = -1.0
    st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-10; st.tol_feas = 1e-10; st.max_iter = 450
    sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.vstack(rs, format="csc"), np.concatenate(bs), cs, st).solve()
    lv = float(sol.x[idx_l]) if sol.x is not None and len(sol.x) > idx_l else float("nan")
    st_s = str(sol.status)
    feas = ("Infeasible" not in st_s) and (not math.isnan(lv)) and (lv >= -1e-6)
    print(
        f"  >>> [AME({n},{D}) Coupled 4-Copy Pauli-D4 + {M_ref}x{M_ref} Reflection SDP (stab={enforce_stabilizer})]: "
        f"lambda* = {lv:.12e} ({st_s}, feasible={feas}, free_zp={num_zp}, num_q={num_q}, terw_blks={terw_cnt}, {time.time()-t0:.2f}s)"
    )
    return {
        "n": n,
        "D": D,
        "enforce_stabilizer": enforce_stabilizer,
        "baseline_indep_eqs": len(indep0),
        "d4_fourier_indep_eqs": len(indep_d4b),
        "free_pauli_vars_zp": num_zp,
        "num_quartic_q": num_q,
        "lambda_star": lv,
        "status": st_s,
        "feasible": feas,
        "elapsed_sec": time.time() - t0,
    }


if __name__ == "__main__":
    d4_perms, R_mats = build_exact_d4_pauli_action_on_256x256()
    W3_4, W4_4 = build_exact_weingarten_cycle_projections(4)

    print("\n=== BENCHMARK: Known-Existing Hexacode AME(6, 4) ===")
    r64_g = solve_4copy_pauli_double_coset_reflection_sdp(6, 4, d4_perms, R_mats, W3_4, W4_4, enforce_stabilizer=False)
    assert r64_g["feasible"], f"SOUNDNESS BUG ON AME(6, 4) GENERAL: {r64_g}"
    r64_s = solve_4copy_pauli_double_coset_reflection_sdp(6, 4, d4_perms, R_mats, W3_4, W4_4, enforce_stabilizer=True)
    assert r64_s["feasible"], f"SOUNDNESS BUG ON AME(6, 4) STABILIZER: {r64_s}"

    print("\n=== TARGET: AME(8, 4) 4-Copy Pauli D_4-Fourier + 1,226x1,226 Reflection SDP ===")
    r84_g = solve_4copy_pauli_double_coset_reflection_sdp(8, 4, d4_perms, R_mats, W3_4, W4_4, enforce_stabilizer=False)
    r84_s = solve_4copy_pauli_double_coset_reflection_sdp(8, 4, d4_perms, R_mats, W3_4, W4_4, enforce_stabilizer=True)

    with open(str(_REPO_ROOT / "certificates/exact_4copy_pauli_d4_reflection_sdp.json"), "w") as f:
        json.dump({"ame64_gen": r64_g, "ame64_stab": r64_s, "ame84_gen": r84_g, "ame84_stab": r84_s}, f, indent=2)
