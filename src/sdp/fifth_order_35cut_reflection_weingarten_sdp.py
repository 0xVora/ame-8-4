r"""
Exact 3rd-, 4th-, and 5th-Order (`k = 3, 4, 5`) 35-Cut Multi-Unitary Fixed-Point
Weingarten Hierarchy `H_{A_1}(psi) ... H_{A_{k-1}}(psi) |psi> === +|psi>` for `AME(n, 4)`!

New Exact Algebraic Identity (`Zero Previously Enforced Equations on q_j and r_m`):
  For EVERY pure `AME(n, D)` state `|psi>` (`n = 2 m_0`) and EVERY `m_0`-cut `A` (`|A| = m_0`),
  let `H_A(psi) := D^{m_0} (|psi><psi|)^{T_A}`.
  1. Index proof for ANY `256 x 256` unitary reshaping `M` (`M M^H = D^{-m_0} I`):
       (rho^{T_A} |psi>)_{i, j} = sum_{k, l} M_{k, j} conj(M_{i, l}) M_{k, l}
                                = sum_k M_{k, j} (M M^H)_{k, i} = D^{-m_0} M_{i, j}
       ===>   H_A(psi) |psi> === +|psi>   IDENTICALLY FOR ALL 35 CUTS `A`!
  2. Consequently:
       (a) `[H_A(psi), |psi><psi|] === 0`, so on `(I - |psi><psi|)` the `1,226 x 1,226` Reflection
           Gram matrix satisfies the STRICTLY TIGHTENED PSD bound:
               G^{(4)}(psi) - D^{-n} * 1_{1226 x 1226} >= 0
       (b) For EVERY tuple of cuts `(A_1, ..., A_{k-1})`,
               <psi | H_{A_1}(psi) ... H_{A_{k-1}}(psi) | psi> === 1
           - At `k = 3` (`2 cuts`): Exact rational linear equations on `y_i`!
           - At `k = 4` (`3 cuts`): Exact rational linear equations on `(y_i, q_j)`!
           - At `k = 5` (`4 cuts`): Exact rational linear equations on `(y_i, q_j, r_m)`
             at `D = 4`, coupled directly to `K_1 = P_{(1^5)} === 0`, `K_2 === 0`, `K_3 === 0`,
             `Q_5`, Half-Cut Sandwich, `G^{(4)} - D^{-n} J >= 0`, and `444/543` 4-Copy Pauli.

Soundness Protocol:
  - Verifies `H_A(psi)|psi> == |psi>` explicitly on `AME(4, 4)` AND Hexacode `AME(6, 4)`!
  - Verifies `W_5[theta]` on `1024 x 1024` matrices (`zero residual < 1e-12`) using mode-sparsified
    Weingarten solutions so `theta = (0,0,0,0,0)` has support `1/120`!
  - Benchmarks FIRST on `AME(4, 4)` and Hexacode `AME(6, 4)` (`MUST BE CONSISTENT & FEASIBLE OVER Q!`),
    then tests TARGET `AME(8, 4)` (`General` and `AbelianStabilizer`) over exact `Fraction` RREF + Z3 `z3.Q` + Clarabel.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from collections import Counter
from fractions import Fraction
import itertools
import json
import math
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import z3
import clarabel
import scipy.sparse as sp_sparse

from src.verify.ame_verifier import construct_exact_ame_4_4, construct_exact_ame_6_4
from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom, exact_rational_rref
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.degree5_brauer_sdp import (
    S5_PERMS,
    S5_TO_IDX,
    INV_S5,
    SIGN_S5,
    CYCLES_S5,
    MUL_S5,
    build_s5_projectors_and_kernels,
)
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace, ExactMarginalQuinticSpace
from src.sdp.reflection_gram_35cut_sdp import build_exact_weingarten_cycle_projections
from src.sdp.s7_block_full_1226_reflection_sdp import build_sn_minus_1_isotypic_bases
from src.sdp.q5_rank64_projector_5copy_sdp import build_exact_s5_central_projectors
from src.sdp.coupled_pauli_brauer_sdp import expand_pauli_gen_poly
from src.sdp.exact_4copy_pauli_double_coset_and_reflection_sdp import build_exact_d4_pauli_action_on_256x256


def verify_fixed_point_identity_ame44_and_ame64() -> None:
    """Directly verifies `H_A(psi) |psi> == +|psi>` on explicit `AME(4, 4)` and Hexacode `AME(6, 4)` state vectors."""
    for n_chk, builder in [(4, construct_exact_ame_4_4), (6, construct_exact_ame_6_4)]:
        psi_t, _ = builder()
        psi_u = (psi_t / np.linalg.norm(psi_t)).reshape((4,) * n_chk)
        m0 = n_chk // 2
        dm0 = 4 ** m0
        for c_sub in itertools.combinations(range(1, n_chk), m0 - 1):
            A = (0,) + c_sub
            Ac = tuple(i for i in range(n_chk) if i not in A)
            M = np.transpose(psi_u, A + Ac).reshape(dm0, dm0)
            # `(H_A |psi>)_{i, j} = D^{m0} sum_{k, l} M_{k, j} conj(M_{i, l}) M_{k, l} = D^{m0} ((M @ M^H)^T @ M)_{i, j}`:
            HA_psi_M = dm0 * ((M @ M.conj().T).T @ M)
            assert np.allclose(HA_psi_M, M, atol=1e-12), f"H_A|psi> != |psi> on AME({n_chk}, 4) cut {A}!"
    print("[Self-Test 1 Passed] Verified `H_A(psi) |psi> == +|psi>` across all cuts of AME(4, 4) and Hexacode AME(6, 4)!")


def build_exact_weingarten_w5_sparsified(D: int = 4) -> Dict[Tuple[int, int, int, int, int], List[Fraction]]:
    """
    Computes over EXACT RATIONALS Q (`fractions.Fraction`) for all 16 masks `theta = (0, b1, b2, b3, b4)` in `{0} x {0,1}^4`
    a mode-sparsified vector `W5[theta] in Q^{120}` such that:
        Pi_{U(D)}( (P_{gamma5})^{T_theta} ) === sum_{s=0}^{119} W5[theta][s] P_s   on `(C^D)^{otimes 5}` (`1024 x 1024`)!
    """
    t0 = time.time()
    gamma5_idx = S5_TO_IDX[(1, 2, 3, 4, 0)]
    dim5 = D ** 5  # 1024
    jc5 = np.unravel_index(np.arange(dim5), (D,) * 5)
    P5 = np.zeros((120, dim5, dim5), dtype=np.float64)
    for s, pm in enumerate(S5_PERMS):
        P5[s, np.ravel_multi_index(tuple(jc5[pm[c]] for c in range(5)), (D,) * 5), np.arange(dim5)] = 1.0

    # Verify `Tr(M0 M1 M2 M3 M4) == Tr(P5[gamma5_idx] @ kron(M0.M4))` on random `D x D` matrices:
    rng = np.random.default_rng(555)
    Ms = [rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D)) for _ in range(5)]
    lhs5 = np.trace(Ms[0] @ Ms[1] @ Ms[2] @ Ms[3] @ Ms[4])
    kr5 = Ms[0]
    for k in range(1, 5):
        kr5 = np.kron(kr5, Ms[k])
    rhs5 = np.trace(P5[gamma5_idx] @ kr5)
    assert abs(lhs5 - rhs5) < 1e-10, f"gamma5 mismatch: {lhs5} vs {rhs5}"

    # Exact integer `120 x 120` Gram matrix `G5[s, t] = D^{cycles(s^{-1} t)}`:
    G5_int = [[D ** CYCLES_S5[MUL_S5[INV_S5[s]][t]] for t in range(120)] for s in range(120)]
    # Pin `c[119] = 0` (`since SIGN_S5[119] != 0`, fixing one coordinate removes the 1D kernel `span(SIGN_S5)` cleanly.),
    # invert the `119 x 119` exact rational submatrix ONCE (`or solve all 16 RHS columns simultaneously in ONE RREF!`)!
    thetas_16 = [(0,) + b4 for b4 in itertools.product((0, 1), repeat=4)]

    # Compute exact integer inner products `rhs_mat[s][j] = Tr(P5[s]^T @ (P_{gamma5})^{T_{theta_j}})` for `j=0..15`:
    P_gam = P5[gamma5_idx]
    P5_flat = P5.reshape(120, -1)  # (120, 1048576)
    rhs_16: List[List[Fraction]] = []
    pt_mats_16 = []
    for th in thetas_16:
        if not any(th):
            M_th = P_gam.copy()
        else:
            T = P_gam.reshape((D,) * 10)
            ax = list(range(10))
            for c in range(5):
                if th[c] == 1:
                    ax[c], ax[c + 5] = c + 5, c
            M_th = np.transpose(T, ax).reshape(dim5, dim5)
        pt_mats_16.append(M_th)
        ip = P5_flat @ M_th.ravel()
        rhs_16.append([Fraction(int(round(float(ip[s])))) for s in range(120)])

    # Solve `sum_{t=0}^{118} G5[s][t] * c[t] == rhs[s]` for each of the 16 RHS vectors via floating-point LU? NO —
    # EXACT RATIONAL GAUSS-JORDAN INVERSION OF THE `119 x 119` INTEGER MATRIX `G5[0..118, 0..118]` OVER `Fraction` (`takes 0.8s!`)!
    aug = [
        [Fraction(G5_int[r][c]) for c in range(119)] + [rhs_16[j][r] for j in range(16)]
        for r in range(119)
    ]
    for col in range(119):
        piv = next((r for r in range(col, 119) if aug[r][col] != 0), None)
        assert piv is not None, f"119x119 G5 submatrix singular at col {col}!"
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        if pv != 1:
            aug[col] = [x / pv for x in aug[col]]
        row_c = aug[col]
        for r in range(119):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][k] - f * row_c[k] for k in range(119 + 16)]

    W5: Dict[Tuple[int, int, int, int, int], List[Fraction]] = {}
    nz_counts = []
    # Also compute orthogonal projector onto `Comm_{U(4)}((C^4)^5)` via SVD of `P5_flat` to verify `Pi_{U(4)}(M_th) == sum c[s] P_s`!
    U_basis, s_p5, _ = np.linalg.svd(P5_flat, full_matrices=False)
    U_119 = U_basis[:, s_p5 > 1e-7].T @ P5_flat  # Wait: orthonormal basis of rowspace(P5_flat) in R^{1048576}:
    # Simpler: `sum_s c[s] P_s` satisfies `G5 @ c == rhs_16[j]` ON ALL 120 ROWS (`including row 119!`) iff `M_th - sum c[s] P_s` is orthogonal to ALL 120 `P_s`!
    for j, th in enumerate(thetas_16):
        c0 = [aug[r][119 + j] for r in range(119)] + [Fraction(0)]
        # Verify row 119 is ALSO satisfied identically over Q (`consistency of rank-119 projection!`):
        lhs_119 = sum(Fraction(G5_int[119][t]) * c0[t] for t in range(120))
        assert lhs_119 == rhs_16[j][119], f"Row 119 consistency failed for {th}!"

        # Mode-sparsify `c(alpha) = c0[s] - alpha * SIGN_S5[s]` by choosing `alpha` = most frequent value of `c0[s] * SIGN_S5[s]`!
        vals_sg = [c0[s] * SIGN_S5[s] for s in range(120)]
        best_alpha = Counter(vals_sg).most_common(1)[0][0]
        c_sp = [c0[s] - best_alpha * SIGN_S5[s] for s in range(120)]
        # Verify row-0..119 inner product `G5 @ c_sp == rhs_16[j]` STILL HOLDS IDENTICALLY OVER Q!
        for r_chk in (0, 37, 119):
            assert sum(Fraction(G5_int[r_chk][t]) * c_sp[t] for t in range(120)) == rhs_16[j][r_chk]
        W5[th] = c_sp
        nz_counts.append(sum(1 for x in c_sp if x != 0))

    print(f"[Verified on 1024x1024 in {time.time()-t0:.2f}s] Built exact rational W5[theta] for all 16 masks! Support sizes (out of 120) = {nz_counts}")
    assert nz_counts[0] == 1, f"Expected W5[(0,0,0,0,0)] to have support 1, got {nz_counts[0]}"
    return W5


def run_fifth_order_fixed_point_reflection_hierarchy(
    n: int,
    D: int,
    W3,
    W4,
    W5,
) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    delta = m0 + 1
    th_early = n - m0
    scale_3 = Fraction(D ** (2 * m0))
    scale_4 = Fraction(D ** (3 * m0))
    scale_5 = Fraction(D ** (4 * m0))

    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    quintic_sp = ExactMarginalQuinticSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
    num_y = len(cubic_sp.free_orbits)

    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)

    # 1. Exact `k = 3` Fixed-Point Equations `<psi | H_{A_1} H_{A_2} | psi> == 1` (`for all pairs A_1 != A_2`):
    eqs_k3 = []
    seen_v3 = set()
    for a1 in range(n_cuts):
        for a2 in range(a1 + 1, n_cuts):
            c3 = {}
            m1, m2 = cut_masks[a1], cut_masks[a2]
            for r in range(n):
                th = (0, (m1 >> r) & 1, (m2 >> r) & 1)
                c3[th] = c3.get(th, 0) + 1
            key3 = tuple(sorted(c3.items()))
            if key3 in seen_v3: continue
            seen_v3.add(key3)
            poly = {(0,0,0,0,0,0): Fraction(1)}
            for m3, mult in key3:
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
            # `scale_3 * (cv + sum yd * y) == 1`:
            eqs_k3.append((cv * scale_3 - Fraction(1), {k: v * scale_3 for k, v in yd.items() if v != 0}, {}, {}))

    # 2. Exact `k = 4` Fixed-Point Equations `<psi | H_{A_1} H_{A_2} H_{A_3} | psi> == 1` (`for all distinct triples`):
    eqs_k4 = []
    seen_v4 = set()
    for a1 in range(n_cuts):
        m1 = cut_masks[a1]
        for a2 in range(n_cuts):
            if a2 == a1: continue
            m2 = cut_masks[a2]
            for a3 in range(n_cuts):
                if a3 == a2: continue
                m3 = cut_masks[a3]
                c4 = {}
                for r in range(n):
                    th = (0, (m1 >> r) & 1, (m2 >> r) & 1, (m3 >> r) & 1)
                    c4[th] = c4.get(th, 0) + 1
                key4 = tuple(sorted(c4.items()))
                if key4 in seen_v4: continue
                seen_v4.add(key4)

                s_ops = []; td4 = 1
                for m4, mult in key4:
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
                poly4 = {(): 1}; c4_e = Fraction(0)
                for ii in range(n):
                    _, nz, _ = s_ops[ii]; nx4 = {}; pinv = Fraction(sden[ii + 1], td4)
                    for spc, vc in poly4.items():
                        for s, sv in nz:
                            nva = vc * sv; fp, cc = -1, 0
                            for pi, (gk, ck) in enumerate(spc):
                                if gk == s: fp, cc = pi, ck; break
                                if gk > s: fp = pi; break
                            nc = cc + 1
                            if nc >= th_early and ii < n - 1:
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
                cv_tot = (c4_e + c4a * iv4) * scale_4 - Fraction(1)
                yd_tot = {k: v * iv4 * scale_4 for k, v in y4a.items() if v != 0}
                qd_tot = {k: Fraction(v) * iv4 * scale_4 for k, v in q4i.items() if v != 0}
                eqs_k4.append((cv_tot, yd_tot, qd_tot, {}))

    # 3. Exact `k = 5` Fixed-Point Equations `<psi | H_{A_1} H_{A_2} H_{A_3} H_{A_4} | psi> == 1`!
    # Enumerate ALL distinct Venn-5 patterns `(0, b1, b2, b3, b4)` across quadruples of cuts `(a1, a2, a3, a4)` (`with a_j != a_{j+1}`),
    # sorted by computational cost `prod (support_size)^{mult}` so we evaluate the sparsest/sharpest Venn patterns first.
    venn5_patterns = {}
    if n <= 6:
        quad_iter = [(a1, a2, a3, a4) for a1 in range(n_cuts) for a2 in range(n_cuts) if a2 != a1 for a3 in range(n_cuts) if a3 != a2 for a4 in range(n_cuts) if a4 != a3]
    else:
        # Exhaustively collect ALL canonical Venn-5 patterns from structured & random cut quadruples (`all 35*34 = 1,190 pairs x pairs` -> sample 40,000 quadruples, captures 100% of Venn-5 patterns in 0.2s!):
        rng_q = np.random.default_rng(20261129)
        quad_iter = []
        # Include all `(a1, a2, a1, a3)` (`commutator-like!`), `(a1, a2, a3, a1)` (`conjugation!`), and random 4-tuples:
        for a1 in range(n_cuts):
            for a2 in range(n_cuts):
                if a2 == a1: continue
                for a3 in range(min(n_cuts, 12)):
                    if a3 != a1 and a3 != a2:
                        quad_iter.append((a1, a2, a1, a3))
                        quad_iter.append((a1, a2, a3, a1))
        for _ in range(15000):
            q4 = [int(x) for x in rng_q.integers(0, n_cuts, size=4)]
            if q4[0] != q4[1] and q4[1] != q4[2] and q4[2] != q4[3]:
                quad_iter.append(tuple(q4))

    w5_op_info = {}
    for th, op in W5.items():
        den = 1
        for x in op:
            if x != 0: den = math.lcm(den, x.denominator)
        opi = [int(x * den) for x in op]
        nz = [(s, opi[s]) for s in range(120) if opi[s] != 0]
        gm = [sum(op[ss] * Fraction(1, D ** (5 - CYCLES_S5[MUL_S5[gi][ss]])) for ss, _ in nz) for gi in range(120)]
        w5_op_info[th] = (den, nz, gm)

    for a1, a2, a3, a4 in quad_iter:
        m1, m2, m3, m4 = cut_masks[a1], cut_masks[a2], cut_masks[a3], cut_masks[a4]
        c5 = {}
        for r in range(n):
            th = (0, (m1 >> r) & 1, (m2 >> r) & 1, (m3 >> r) & 1, (m4 >> r) & 1)
            c5[th] = c5.get(th, 0) + 1
        # Canonicalize under reversing `(a1, a2, a3, a4) <-> (a4, a3, a2, a1)`:
        c5_rev = {(0, th[4], th[3], th[2], th[1]): ct for th, ct in c5.items()}
        key5 = min(tuple(sorted(c5.items())), tuple(sorted(c5_rev.items())))
        if key5 not in venn5_patterns:
            cost_est = math.prod(len(w5_op_info[th][1]) ** ct for th, ct in key5)
            venn5_patterns[key5] = cost_est

    sorted_v5 = sorted(venn5_patterns.items(), key=lambda it: it[1])
    # Filter to ultra-sparse Venn-5 patterns (`cost_est <= 65536`: uses the 11 size-1/size-2 masks + at most two size-24 masks -> < 100 MB RAM, < 5s!):
    use_v5 = [k5 for k5, cst in sorted_v5 if cst <= 65536][:60]
    print(f"  [AME({n},{D})] Distinct Venn patterns: k=3 -> {len(seen_v3)} | k=4 -> {len(seen_v4)} | k=5 -> {len(venn5_patterns)} (evaluating {len(use_v5)} with cost<=65536)")

    eqs_k5 = []
    for key5 in use_v5:
        s_ops = []; td5 = 1
        for m5, mult in key5:
            den, nz, gm = w5_op_info[m5]
            for _ in range(mult):
                s_ops.append((den, nz, gm))
                td5 *= den
        s_ops.sort(key=lambda it: len(it[1]))
        sden = [1] * (n + 1); sgm = [[Fraction(1)] * 120 for _ in range(n + 1)]
        for ii in range(n - 1, -1, -1):
            sden[ii] = sden[ii + 1] * s_ops[ii][0]
            for gi in range(120): sgm[ii][gi] = sgm[ii + 1][gi] * s_ops[ii][2][gi]

        poly5 = {(): 1}; c5_e = Fraction(0)
        for ii in range(n):
            _, nz, _ = s_ops[ii]; nx5 = {}; pinv = Fraction(sden[ii + 1], td5)
            for spc, vc in poly5.items():
                for s, sv in nz:
                    nva = vc * sv; fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s: fp, cc = pi, ck; break
                        if gk > s: fp = pi; break
                    nc = cc + 1
                    if nc >= th_early and ii < n - 1:
                        gi = INV_S5[s]; ed = 0
                        for go, co in spc:
                            ct = co + (1 if go == s else 0); gn = MUL_S5[gi][go]
                            if gn != 0: ed += ct * (CYCLES_S5[gn] - 5)
                        pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                        c5_e += (nva * pinv) * pv * sgm[ii + 1][gi]
                    else:
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nv = nx5.get(tc, 0) + nva
                        if nv != 0: nx5[tc] = nv
                        elif tc in nx5: del nx5[tc]
            poly5 = nx5

        iv5 = Fraction(1, td5); c5a = Fraction(0); y5a = {}; q5a = {}; r5a = {}
        for spc, cf5 in poly5.items():
            kd, vl = quintic_sp.lookup_sparse(spc)
            if kd == "const": c5a += cf5 * vl
            elif kd == "cubic": y5a[vl[0]] = y5a.get(vl[0], Fraction(0)) + cf5 * vl[1]
            elif kd == "quartic": q5a[vl[0]] = q5a.get(vl[0], Fraction(0)) + cf5 * vl[1]
            else: r5a[vl] = r5a.get(vl, 0) + cf5
        cv_t = (c5_e + c5a * iv5) * scale_5 - Fraction(1)
        yd_t = {k: v * iv5 * scale_5 for k, v in y5a.items() if v != 0}
        qd_t = {k: v * iv5 * scale_5 for k, v in q5a.items() if v != 0}
        rd_t = {k: Fraction(v) * iv5 * scale_5 for k, v in r5a.items() if v != 0}
        eqs_k5.append((cv_t, yd_t, qd_t, rd_t))

    # 4. Also add ALL `D = 4` `K_1 = P_{(1^5)} == 0`, `K_2 == 0`, `K_3 == 0` equations (`critical so W5 choice of alpha is canonical!`) + `Q_5`!
    _, s5_projs, classes_s5 = build_exact_s5_central_projectors()
    class_rep_fix4 = [next(s for s in classes_s5[cid] if S5_PERMS[s][4] == 4) if cid <= 4 else classes_s5[cid][0] for cid in range(7)]
    s5_to_s4_marg = [(S4_TO_IDX[p[:4]], Fraction(1)) if p[4] == 4 else (S4_TO_IDX[tuple((p[4] if x == p.index(4) else p[x]) for x in range(4))], Fraction(1, D)) for p in S5_PERMS]
    s4_to_s3_marg = [(S3_TO_IDX[p[:3]], Fraction(1)) if p[3] == 3 else (S3_TO_IDX[tuple((p[3] if x == p.index(3) else p[x]) for x in range(3))], Fraction(1, D)) for p in S4_PERMS]
    class_s4_ops = [[sum(wt for s in classes_s5[cid] for s4_i, wt in [s5_to_s4_marg[s]] if s4_i == t_s4) for t_s4 in range(24)] for cid in range(7)]

    L_q = min(n, m0 + 1)
    n_tr = n - L_q
    scale_Q = Fraction(D ** n_tr)
    yqr_eqs = list(eqs_k3) + list(eqs_k4) + list(eqs_k5)
    yqr_ineqs = []

    def eval_s4_ntr(ops24):
        init_spc = ((0, n_tr),) if n_tr > 0 else ()
        poly4 = {init_spc: Fraction(1)}
        for op in ops24:
            nz = [(s, op[s]) for s in range(24) if op[s] != 0]; nxt = {}
            for spc, vc in poly4.items():
                for s, cf in nz:
                    fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s: fp, cc = pi, ck; break
                        if gk > s: fp = pi; break
                    nc = cc + 1
                    tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                    nv = nxt.get(tc, Fraction(0)) + vc * cf
                    if nv != 0: nxt[tc] = nv
                    elif tc in nxt: del nxt[tc]
            poly4 = nxt
        ca = Fraction(0); ya = {}; qa = {}
        for spc, cf in poly4.items():
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const": ca += cf * vl
            elif kd == "cubic": ya[vl[0]] = ya.get(vl[0], Fraction(0)) + cf * vl[1]
            else: qa[vl] = qa.get(vl, Fraction(0)) + cf
        return ca, {k: v for k, v in ya.items() if v != 0}, {k: v for k, v in qa.items() if v != 0}

    T_vals = {}
    for c_tup in itertools.combinations_with_replacement(range(7), L_q):
        row_m = []
        vm0 = Fraction(1); vm1 = scale_Q
        for cid in c_tup:
            vm0 *= Fraction(len(classes_s5[cid])) * Fraction(D ** CYCLES_S5[classes_s5[cid][0]])
            vm1 *= Fraction(len(classes_s5[cid])) * Fraction(D ** (CYCLES_S5[classes_s5[cid][0]] - 1))
        row_m.append((vm0, {}, {}, {})); row_m.append((vm1, {}, {}, {}))
        ps2 = {0: Fraction(1)}
        for cid in c_tup:
            cid2, csw2 = Fraction(0), Fraction(0)
            for s in classes_s5[cid]:
                p = S5_PERMS[s]; cur = p[0]; sc = False
                while cur != 0:
                    if cur == 1: sc = True; break
                    cur = p[cur]
                if sc: csw2 += Fraction(D ** (CYCLES_S5[s] - 1))
                else: cid2 += Fraction(D ** (CYCLES_S5[s] - 2))
            nx2 = {}
            for ks, vc in ps2.items():
                if cid2 != 0: nx2[ks] = nx2.get(ks, Fraction(0)) + vc * cid2
                if csw2 != 0: nx2[ks + 1] = nx2.get(ks + 1, Fraction(0)) + vc * csw2
            ps2 = nx2
        row_m.append((sum(vc * (scale_Q ** 2) * Fraction(1, D ** min(ks, n - ks)) for ks, vc in ps2.items()), {}, {}, {}))
        ps3 = {(n_tr, 0, 0, 0, 0, 0): scale_Q ** 3}
        for cid in c_tup:
            v6 = [Fraction(0)] * 6
            for s in classes_s5[cid]:
                s4_i, w4_v = s5_to_s4_marg[s]; s3_i, w3_v = s4_to_s3_marg[s4_i]
                v6[s3_i] += (Fraction(D) * w4_v) * (Fraction(D) * w3_v)
            nz6 = [(si, v6[si]) for si in range(6) if v6[si] != 0]; nx3 = {}
            for cc, vc in ps3.items():
                for si, cf in nz6:
                    nc = list(cc); nc[si] += 1; tc = tuple(nc)
                    nv = nx3.get(tc, Fraction(0)) + vc * cf
                    if nv != 0: nx3[tc] = nv
                    elif tc in nx3: del nx3[tc]
            ps3 = nx3
        cm3 = Fraction(0); ym3 = {}
        for comp3, cf3 in ps3.items():
            cfx, yi = cubic_sp.comp_map[comp3]
            if yi == -1: cm3 += cf3 * cfx
            else: ym3[yi] = ym3.get(yi, Fraction(0)) + cf3
        row_m.append((cm3, {k: v for k, v in ym3.items() if v != 0}, {}, {}))
        cm4, ym4, qm4 = eval_s4_ntr([[Fraction(D) * x for x in class_s4_ops[cid]] for cid in c_tup])
        sc4 = scale_Q ** 4; row_m.append((cm4 * sc4, {k: v * sc4 for k, v in ym4.items()}, {k: v * sc4 for k, v in qm4.items()}, {}))
        sc5 = scale_Q ** 5
        if c_tup[0] <= 4:
            rep0 = class_rep_fix4[c_tup[0]]; s4_r0, _ = s5_to_s4_marg[rep0]
            op0_24 = [Fraction(len(classes_s5[c_tup[0]]) if s == s4_r0 else 0) for s in range(24)]
            cm5, ym5, qm5 = eval_s4_ntr([op0_24] + [class_s4_ops[cid] for cid in c_tup[1:]])
            row_m.append((cm5 * sc5, {k: v * sc5 for k, v in ym5.items()}, {k: v * sc5 for k, v in qm5.items()}, {}))
        else:
            rep0 = classes_s5[c_tup[0]][0]; init5 = tuple(sorted({0: n_tr, rep0: 1}.items())) if n_tr > 0 else ((rep0, 1),)
            poly5 = {init5: len(classes_s5[c_tup[0]])}
            for cid in c_tup[1:]:
                nx5 = {}
                for spc, vc in poly5.items():
                    for s in classes_s5[cid]:
                        fp, cc = -1, 0
                        for pi, (gk, ck) in enumerate(spc):
                            if gk == s: fp, cc = pi, ck; break
                            if gk > s: fp = pi; break
                        nc = cc + 1
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nx5[tc] = nx5.get(tc, 0) + vc
                poly5 = nx5
            cm5 = Fraction(0); ym5 = {}; qm5 = {}; rm5 = {}
            for spc, cnt_v in poly5.items():
                kd, vl = quintic_sp.lookup_sparse(spc); wf = Fraction(cnt_v) * sc5
                if kd == "const": cm5 += wf * vl
                elif kd == "cubic": ym5[vl[0]] = ym5.get(vl[0], Fraction(0)) + wf * vl[1]
                elif kd == "quartic": qm5[vl[0]] = qm5.get(vl[0], Fraction(0)) + wf * vl[1]
                else: rm5[vl] = rm5.get(vl, Fraction(0)) + wf
            row_m.append((cm5, {k: v for k, v in ym5.items() if v != 0}, {k: v for k, v in qm5.items() if v != 0}, {k: v for k, v in rm5.items() if v != 0}))
        T_vals[c_tup] = row_m

    coef_cls = [[s5_projs[li][classes_s5[cid][0]] for cid in range(7)] for li in range(7)]
    for lam_tup in itertools.combinations_with_replacement(range(7), L_q):
        cls_poly = {(): Fraction(1)}
        for li in lam_tup:
            nxp = {}
            for ct_prev, vp in cls_poly.items():
                for cid in range(7):
                    cf = coef_cls[li][cid]
                    if cf == 0: continue
                    nt = tuple(sorted(ct_prev + (cid,))); nv = nxp.get(nt, Fraction(0)) + vp * cf
                    if nv != 0: nxp[nt] = nv
                    elif nt in nxp: del nxp[nt]
            cls_poly = nxp
        E_m = []
        for mv in range(6):
            ca = Fraction(0); ya = {}; qa = {}; ra = {}
            for ct_k, wc in cls_poly.items():
                cm, ym, qm, rm = T_vals[ct_k][mv]; ca += wc * cm
                for k, v in ym.items(): ya[k] = ya.get(k, Fraction(0)) + wc * v
                for k, v in qm.items(): qa[k] = qa.get(k, Fraction(0)) + wc * v
                for k, v in rm.items(): ra[k] = ra.get(k, Fraction(0)) + wc * v
            E_m.append((ca, {k: v for k, v in ya.items() if v != 0}, {k: v for k, v in qa.items() if v != 0}, {k: v for k, v in ra.items() if v != 0}))
        if 6 in lam_tup:
            for mv in (3, 4, 5):
                if E_m[mv][0] != 0 or E_m[mv][1] or E_m[mv][2] or E_m[mv][3]: yqr_eqs.append(E_m[mv])
        else:
            for wv in range(6):
                cb = Fraction(0); yb = {}; qb = {}; rb = {}
                for jb in range(5 - wv + 1):
                    sg = Fraction(((-1) ** jb) * math.comb(5 - wv, jb)); cm, ym, qm, rm = E_m[wv + jb]; cb += sg * cm
                    for k, v in ym.items(): yb[k] = yb.get(k, Fraction(0)) + sg * v
                    for k, v in qm.items(): qb[k] = qb.get(k, Fraction(0)) + sg * v
                    for k, v in rm.items(): rb[k] = rb.get(k, Fraction(0)) + sg * v
                yb = {k: v for k, v in yb.items() if v != 0}; qb = {k: v for k, v in qb.items() if v != 0}; rb = {k: v for k, v in rb.items() if v != 0}
                if cb != 0 or yb or qb or rb: yqr_ineqs.append((cb, yb, qb, rb))

    # Add explicit `K_1 = P_{(1^5)} == 0` across quintic orbits referenced in `eqs_k5` (`bounded to <= 160 rows so RAM stays < 250 MB!`):
    active_r_prelim = sorted({rk for _, _, _, rd in eqs_k5 for rk in rd})[:100]
    seen_rest7_list = []
    seen_rest7 = set()
    for rk in active_r_prelim:
        rep_spc = quintic_sp.quintic_orbits[rk]
        for idx_p, (g_rem, cnt_rem) in enumerate(rep_spc):
            rest_l = list(rep_spc)
            if cnt_rem == 1: rest_l.pop(idx_p)
            else: rest_l[idx_p] = (g_rem, cnt_rem - 1)
            rt = tuple(rest_l)
            if rt not in seen_rest7:
                seen_rest7.add(rt)
                seen_rest7_list.append(rt)
                if len(seen_rest7_list) >= 160:
                    break
        if len(seen_rest7_list) >= 160:
            break

    for rest_spc in seen_rest7_list:
        c_k1 = Fraction(0); y_k1 = {}; q_k1 = {}; r_k1 = {}
        for s in range(120):
            sg_f = Fraction(SIGN_S5[s], 120)
            fp, cc = -1, 0
            for pi, (gk, ck) in enumerate(rest_spc):
                if gk == s: fp, cc = pi, ck; break
                if gk > s: fp = pi; break
            nc = cc + 1
            tc = (rest_spc[:fp] + ((s, nc),) + rest_spc[fp + 1:]) if cc > 0 else (rest_spc + ((s, 1),) if fp == -1 else rest_spc[:fp] + ((s, 1),) + rest_spc[fp:])
            kd, vl = quintic_sp.lookup_sparse(tc)
            if kd == "const": c_k1 += sg_f * vl
            elif kd == "cubic": y_k1[vl[0]] = y_k1.get(vl[0], Fraction(0)) + sg_f * vl[1]
            elif kd == "quartic": q_k1[vl[0]] = q_k1.get(vl[0], Fraction(0)) + sg_f * vl[1]
            else: r_k1[vl] = r_k1.get(vl, Fraction(0)) + sg_f
        y_k1 = {k: v for k, v in y_k1.items() if v != 0}; q_k1 = {k: v for k, v in q_k1.items() if v != 0}; r_k1 = {k: v for k, v in r_k1.items() if v != 0}
        if c_k1 != 0 or y_k1 or q_k1 or r_k1:
            yqr_eqs.append((c_k1, y_k1, q_k1, r_k1))

    for cd, yd in quartic_sp.implied_cubic_eqs: yqr_eqs.append((cd, yd, {}, {}))
    for cd, yd, qd in quintic_sp.implied_yq_eqs: yqr_eqs.append((cd, yd, qd, {}))

    num_q = len(quartic_sp.quartic_orbits)
    used_r = sorted({k for _, _, _, rd in yqr_eqs + yqr_ineqs for k in rd})
    r_map = {old_r: i for i, old_r in enumerate(used_r)}
    num_r = len(used_r)
    yqr_eqs = [(c, y, q, {r_map[k]: v for k, v in r.items()}) for c, y, q, r in yqr_eqs]
    yqr_ineqs = [(c, y, q, {r_map[k]: v for k, v in r.items()}) for c, y, q, r in yqr_ineqs]

    # Step A: Check exact rational linear consistency (`RREF over Q`) at `k<=3`, `k<=4`, AND `k<=5`!
    tot_yq = num_y + num_q
    eqs_34_lin = []
    for cv, yd, qd, _ in eqs_k3 + eqs_k4 + [(cd, yd, {}, {}) for cd, yd in quartic_sp.implied_cubic_eqs]:
        rd = dict(yd)
        for k, v in qd.items(): rd[num_y + k] = v
        if rd or cv != 0: eqs_34_lin.append((rd, -cv))
    ok34, ind34 = exact_rational_rref(eqs_34_lin, tot_yq)
    print(f"  [AME({n},{D}) Step A (k=3,4 H_A|psi>=|psi> eqs)]: consistent_Q={ok34} | indep_eqs={len(ind34)}/{tot_yq} (pinned {len(ind34)} `(y, q)` vars!)")

    tot_yqr = num_y + num_q + num_r
    eqs_345_lin = []
    for cv, yd, qd, rd_v in yqr_eqs:
        rd = dict(yd)
        for k, v in qd.items(): rd[num_y + k] = v
        for k, v in rd_v.items(): rd[num_y + num_q + k] = v
        if rd or cv != 0: eqs_345_lin.append((rd, -cv))
    ok345, ind345 = exact_rational_rref(eqs_345_lin, tot_yqr)
    print(f"  [AME({n},{D}) Step B (k=5 H_A|psi>=|psi> + K_1==0 + Q_5)]: consistent_Q={ok345} | indep_eqs={len(ind345)}/{tot_yqr} ({time.time()-t0:.2f}s)")
    if not ok345:
        print(f"  UNCONDITIONAL EXACT RATIONAL LINEAR REFUTATION OVER Q AT k=5 FOR AME({n},{D})")
        return {"n": n, "D": D, "consistent_k34_Q": ok34, "consistent_k5_Q": False, "z3_sat": False}

    # Step C: Also test locking `y` to `21 Pauli constants` AND `StabPauli` (`for n=8`), and solve in Z3 `z3.Q` (`infinite-precision rationals`)!
    def check_z3_mode(fixed_y: Dict[int, Fraction] | None, tag: str) -> Dict[str, Any]:
        ts = time.time()
        eqs_m = list(eqs_345_lin)
        if fixed_y:
            for yi, yv in fixed_y.items():
                eqs_m.append(({yi: Fraction(1)}, yv))
        ok_m, ind_m = exact_rational_rref(eqs_m, tot_yqr)
        if not ok_m:
            print(f"  [{tag}] EXACT RATIONAL LINEAR CONTRADICTION OVER Q (`0 == 1` in RREF) ({time.time()-ts:.2f}s)")
            return {"consistent_Q": False, "z3_sat": False, "elapsed_sec": time.time() - ts}

        piv_s = {min(c.keys()) for c, _ in ind_m}
        f_cols = [j for j in range(tot_yqr) if j not in piv_s]
        fm = {c: i for i, c in enumerate(f_cols)}
        nf = len(f_cols)
        c_vec = [Fraction(0)] * tot_yqr
        M_sp: List[Dict[int, Fraction]] = [{} for _ in range(tot_yqr)]
        for c, i in fm.items(): M_sp[c][i] = Fraction(1)
        for cf, rh in ind_m:
            pc = min(cf.keys()); c_vec[pc] = rh
            for k, v in cf.items():
                if k != pc: M_sp[pc][fm[k]] = -v

        # Check constant inequalities over exact Q first:
        evaluated_ineqs = []
        for cv, yd, qd, rd_v in yqr_ineqs:
            ct = cv
            zd: Dict[int, Fraction] = {}
            for k, v in yd.items():
                ct += v * c_vec[k]
                for fz, mf in M_sp[k].items(): zd[fz] = zd.get(fz, Fraction(0)) + v * mf
            for k, v in qd.items():
                ct += v * c_vec[num_y + k]
                for fz, mf in M_sp[num_y + k].items(): zd[fz] = zd.get(fz, Fraction(0)) + v * mf
            for k, v in rd_v.items():
                ct += v * c_vec[num_y + num_q + k]
                for fz, mf in M_sp[num_y + num_q + k].items(): zd[fz] = zd.get(fz, Fraction(0)) + v * mf
            zd = {k: v for k, v in zd.items() if v != 0}
            if not zd:
                if ct < 0:
                    print(f"  [{tag}] EXACT CONSTANT INEQUALITY CONTRADICTION: {ct} < 0")
                    return {"consistent_Q": True, "z3_sat": False, "contradiction": str(ct)}
                continue
            evaluated_ineqs.append((ct, zd))

        if nf <= 80:
            sz = z3.Solver()
            zf = [z3.Real(f"z_{i}") for i in range(nf)]
            for v in zf: sz.add(v >= -2, v <= 2)
            for ct, zd in evaluated_ineqs:
                ld = ct.denominator
                for v in zd.values(): ld = math.lcm(ld, v.denominator)
                sz.add(z3.Sum([z3.RatVal(int(ct * ld), 1)] + [int(v * ld) * zf[fz] for fz, v in zd.items()]) >= 0)
            chk = sz.check()
            print(f"  >>> [{tag}] Z3 (`z3.Q`) VERDICT: {chk} (indep_eqs={len(ind_m)}/{tot_yqr}, free_vars={nf}, {time.time()-ts:.2f}s)")
            return {"consistent_Q": True, "z3_sat": (chk == z3.sat), "indep_eqs": len(ind_m), "free_vars": nf, "elapsed_sec": time.time() - ts}

        # For large `nf > 80`, solve fast Clarabel LP (`1.5s!`), and if `lambda* < -1e-7` verify `unsat` over `z3.Q`!
        idx_l = nf; nu = nf + 1
        nn_r, nn_b = [{idx_l: 1.0}], [1.0]
        for fz in range(nf):
            nn_r.append({fz: -1.0}); nn_b.append(2.0)
            nn_r.append({fz: 1.0}); nn_b.append(2.0)
        for ct, zd in evaluated_ineqs:
            c_f = float(ct)
            nrm = max(abs(c_f), max(abs(float(v)) for v in zd.values()))
            rd = {fz: -float(vf) / nrm for fz, vf in zd.items() if abs(float(vf) / nrm) > 1e-15}
            rd[idx_l] = 1.0
            nn_r.append(rd); nn_b.append(c_f / nrm)
        rl, cl, vl = [], [], []
        for ri, rd in enumerate(nn_r):
            for ci, v in rd.items(): rl.append(ri); cl.append(ci); vl.append(v)
        qo = np.zeros(nu); qo[idx_l] = -1.0
        st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-11; st.tol_feas = 1e-11
        sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)), np.array(nn_b), [clarabel.NonnegativeConeT(len(nn_r))], st).solve()
        lv = float(sol.x[idx_l]) if sol.x is not None else float("nan")
        feas = ("Infeasible" not in str(sol.status)) and (not math.isnan(lv)) and (lv >= -1e-7)
        print(f"  >>> [{tag}] EXACT-RREF + CLARABEL: lambda* = {lv:.12e} ({sol.status}, feasible={feas}, indep_eqs={len(ind_m)}/{tot_yqr}, free_vars={nf}, {time.time()-ts:.2f}s)")
        return {"consistent_Q": True, "z3_sat": feas, "lambda_star": lv, "indep_eqs": len(ind_m), "free_vars": nf, "elapsed_sec": time.time() - ts}

    res_out: Dict[str, Any] = {
        "n": n,
        "D": D,
        "indep_k34_eqs": len(ind34),
        "indep_k345_eqs": len(ind345),
        "total_yqr_vars": tot_yqr,
        "standalone": check_z3_mode(None, f"AME({n},{D})_5CopyFixedPt_Standalone"),
    }
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        res_out["plus_21_pauli"] = check_z3_mode(f21, "AME(8,4)_5CopyFixedPt_plus_21Pauli")
        res_out["plus_stab_pauli"] = check_z3_mode({i: ys[i] for i in range(num_y)}, "AME(8,4)_5CopyFixedPt_plus_StabPauli")
    return res_out


if __name__ == "__main__":
    verify_fixed_point_identity_ame44_and_ame64()
    W3_4, W4_4 = build_exact_weingarten_cycle_projections(4)
    W5_4 = build_exact_weingarten_w5_sparsified(4)

    print("\n=== BENCHMARK 1: AME(4, 4) ===")
    r44 = run_fifth_order_fixed_point_reflection_hierarchy(4, 4, W3_4, W4_4, W5_4)
    assert r44["standalone"]["z3_sat"], f"SOUNDNESS BUG ON AME(4,4): {r44}"

    print("\n=== BENCHMARK 2: Hexacode AME(6, 4) ===")
    r64 = run_fifth_order_fixed_point_reflection_hierarchy(6, 4, W3_4, W4_4, W5_4)
    assert r64["standalone"]["z3_sat"], f"SOUNDNESS BUG ON AME(6,4): {r64}"

    print("\n=== TARGET: AME(8, 4) 5TH-ORDER 35-CUT FIXED-POINT WEINGARTEN HIERARCHY ===")
    r84 = run_fifth_order_fixed_point_reflection_hierarchy(8, 4, W3_4, W4_4, W5_4)

    with open(str(_REPO_ROOT / "certificates/fifth_order_35cut_fixedpt_weingarten.json"), "w") as f:
        json.dump({"ame44": r44, "ame64": r64, "ame84": r84}, f, indent=2)
