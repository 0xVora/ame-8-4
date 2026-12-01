r"""
Exact Rational 5-Copy Schur-Weyl SDP on the Reduced Rank-D^{m_0-1} Projector Q_{m_0+1}
and Complementary Projector (I - Q_{m_0+1}) (Huber AME(7,2) Mechanism Lifted to D = 4, k = 5)!

Mathematical Formulation:
  For ANY pure AME(2 m_0, D) state |psi> (n = 2 m_0, D = 4):
  1. Tracing out (m_0 - 1) parties leaves L = m_0 + 1 parties (L = 4 for Hexacode AME(6, 4);
     L = 5 for AME(8, 4)), on which the scaled reduced density matrix
         Q := D^{m_0 - 1} * Tr_{L.n-1}(|psi><psi|)
     is an EXACT ORTHOGONAL PROJECTOR (Q^2 == Q) of rank D^{m_0 - 1} (rank 16 in C^{256} for n=6;
     rank 64 in C^{1024} for n=8), so BOTH Q >= 0 AND (I_{D^L} - Q) >= 0
  2. Consequently, on 5 copies ((C^D)^{x L})^{otimes 5}, ALL SIX operator tensor products
         M_w := Q^{otimes w} x (I_{D^L} - Q)^{otimes (5 - w)} >= 0     (w in {0, 1, 2, 3, 4, 5})
     are POSITIVE SEMIDEFINITE AND S_L-party-invariant.
  3. Testing M_w >= 0 against ALL binom(7 + L - 1, L) multiset tensor products of the 7 central
     Young projectors P_{lam_0} x ... x P_{lam_{L-1}} (lam_r |- 5, Verified over exact Q!):
       - Whenever ANY lam_r == (1^5) (210 multisets for n=8): exact D = 4 kernel equality == 0
       - Whenever ALL lam_r != (1^5) (252 multisets x 6 weights = 1,512 inequalities for n=8!):
         exact rational linear inequality >= 0 on (y, q, r)!
  4. Benchmarked FIRST on known-existing Hexacode AME(6, 4) (MUST BE SAT OVER Q!), then tested
     in Z3 Exact Rational Arithmetic (`z3.Q`) on AME(8, 4) (standalone, + 21 Pauli constants,
     + Stabilizer Pauli certificate)!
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
import z3

from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.degree5_brauer_sdp import S5_PERMS, S5_TO_IDX, INV_S5, MUL_S5, CYCLES_S5, SIGN_S5
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace, ExactMarginalQuinticSpace


def build_exact_s5_central_projectors() -> Tuple[List[str], List[List[Fraction]], List[List[int]]]:
    """
    Constructs all 7 central Young projectors P_lambda in Q[S_5] over exact `Fraction`,
    groups S_5 into its 7 conjugacy classes, and ASSERTS P_i * P_j == delta_{i,j} P_i and sum P_i == id.
    Order of partitions:
      0: (5), 1: (4,1), 2: (3,2), 3: (3,1,1), 4: (2,2,1), 5: (2,1,1,1), 6: (1,1,1,1,1) [D=4 KERNEL.]
    """
    # Classify all 120 elements of S_5 into 7 conjugacy classes by cycle structure:
    #   c0: 1^5 (id, cyc=5, fix=5) [1]
    #   c1: 2,1^3 (cyc=4, fix=3)   [10]
    #   c2: 2,2,1 (cyc=3, fix=1)   [15]
    #   c3: 3,1,1 (cyc=3, fix=2)   [20]
    #   c4: 4,1   (cyc=2, fix=1)   [30]
    #   c5: 3,2   (cyc=2, fix=0)   [20]
    #   c6: 5     (cyc=1, fix=0)   [24]
    classes: List[List[int]] = [[] for _ in range(7)]
    elem_class = [0] * 120
    for s, p in enumerate(S5_PERMS):
        fx = sum(1 for k in range(5) if p[k] == k)
        cy = CYCLES_S5[s]
        if cy == 5:
            cid = 0
        elif cy == 4:
            cid = 1
        elif cy == 3:
            cid = 2 if fx == 1 else 3
        elif cy == 2:
            cid = 4 if fx == 1 else 5
        else:
            cid = 6
        classes[cid].append(s)
        elem_class[s] = cid
    assert [len(c) for c in classes] == [1, 10, 15, 20, 30, 20, 24]

    # Exact character table chi[lam_idx][class_id] of S_5:
    #   Classes: [1^5,  21^3, 221, 311,  41,  32,   5]
    #   (5)    : [  1,     1,   1,   1,   1,   1,   1]
    #   (4,1)  : [  4,     2,   0,   1,   0,  -1,  -1]  (fix - 1)
    #   (3,2)  : [  5,     1,   1,  -1,  -1,   1,   0]
    #   (3,1^2): [  6,     0,  -2,   0,   0,   0,   1]
    #   (2,2,1): [  5,    -1,   1,  -1,   1,  -1,   0]  ((3,2) * sgn)
    #   (2,1^3): [  4,    -2,   0,   1,   0,   1,  -1]  ((4,1) * sgn)
    #   (1^5)  : [  1,    -1,   1,   1,  -1,  -1,   1]  (sgn)
    chi_tbl = [
        [1,  1,  1,  1,  1,  1,  1],
        [4,  2,  0,  1,  0, -1, -1],
        [5,  1,  1, -1, -1,  1,  0],
        [6,  0, -2,  0,  0,  0,  1],
        [5, -1,  1, -1,  1, -1,  0],
        [4, -2,  0,  1,  0,  1, -1],
        [1, -1,  1,  1, -1, -1,  1],
    ]
    names = ["(5)", "(4,1)", "(3,2)", "(3,1,1)", "(2,2,1)", "(2,1^3)", "(1^5)"]
    projs: List[List[Fraction]] = []
    for li in range(7):
        d_lam = chi_tbl[li][0]
        vec = [Fraction(d_lam * chi_tbl[li][elem_class[s]], 120) for s in range(120)]
        projs.append(vec)

    # Machine-verify exact orthogonality & completeness in Q[S_5]!
    for i in range(7):
        assert sum(projs[i][s] for s in range(120)) == (1 if i == 0 else 0)
        for j in range(i, 7):
            prod = [Fraction(0)] * 120
            for s1 in range(120):
                if projs[i][s1] == 0:
                    continue
                for s2 in range(120):
                    if projs[j][s2] == 0:
                        continue
                    prod[MUL_S5[s1][s2]] += projs[i][s1] * projs[j][s2]
            expected = projs[i] if i == j else [Fraction(0)] * 120
            assert prod == expected, f"S_5 projector check failed for ({i}, {j})!"
    sum_all = [sum(projs[i][s] for i in range(7)) for s in range(120)]
    assert sum_all == [Fraction(1 if s == 0 else 0) for s in range(120)]
    return names, projs, classes


def run_q_projector_5copy_sdp(n: int, D: int = 4) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    L = m0 + 1  # 4 for n=6; 5 for n=8
    n_tr = n - L  # 2 for n=6; 3 for n=8
    scale_Q = Fraction(D ** n_tr)  # Q = D^{n_tr} * rho_{0.L-1} (16 for n=6; 64 for n=8)

    names, s5_projs, classes = build_exact_s5_central_projectors()
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    quintic_sp = ExactMarginalQuinticSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
    num_y = len(cubic_sp.free_orbits)

    # Precompute for each conjugacy class `cid in 0..6`:
    #   1) A representative `rep_s` in `classes[cid]` WITH `S5_PERMS[rep_s][4] == 4` whenever `cid in {0, 1, 2, 3, 4}`!
    class_rep_fix4 = []
    for cid in range(7):
        if cid <= 4:
            rep = next(s for s in classes[cid] if S5_PERMS[s][4] == 4)
        else:
            rep = classes[cid][0]
        class_rep_fix4.append(rep)

    #   2) Precompute single-copy marginal contraction `S_5 -> Q[S_4]` at `(c=4, cp=4)` (factor `1` if `s(4)==4`, `1/D` if `s(4)!=4`)
    #      AND identity-trace contraction `Tr_{copy 4}(P_s (X^{x4} x I_D))` (factor `D` if `s(4)==4`, `1` if `s(4)!=4`)!
    #      THAT IDENTITY-TRACE CONTRACTION ON SINGLE SITE D=4 RIGHT NOW.
    #      Let P_s act on (C^D)^{x5}. Remember `(P_s)_{i, j} = 1 iff i_c == j_{s[c]}`!
    #      Compute `(M_4)_{(i0.i3), (j0.j3)} := sum_{i4, j4} (P_s)_{(i0.i4), (j0.j4)} * (I_D)_{j4, i4}`:
    #      Setting `i4 = j4 = b`:
    #        - If `s[4] == 4`: condition `i_4 == j_{s[4]}` becomes `b == b` (TRUE for all `D` values of `b`!), and for `c < 4`, `i_c == j_{s[c]}` => **`D * P_{s|_{0..3}}`**!
    #        - If `s[4] == a != 4` and `s[b_idx] == 4` (`b_idx != 4`): `b == j_a` AND `i_{b_idx} == b` => `i_{b_idx} == j_a` (unique `b`, factor `1`!) => **`1 * P_{tilde{s}}`**!
    #      IT IS THE EXACT SAME INDUCED PERMUTATION `tilde{s} in S_4`, WITH FACTOR `D` INSTEAD OF `1` AND `1` INSTEAD OF `1/D` (i.e. EXACTLY `D` TIMES THE MARGINAL CONTRACTION OPERATOR — WHICH MAKES 100% SENSE BECAUSE `Tr(I_D) = D` vs `Tr(rho_r) = 1`.).
    s5_to_s4_marg: List[Tuple[int, Fraction]] = []
    for s, p in enumerate(S5_PERMS):
        if p[4] == 4:
            s5_to_s4_marg.append((S4_TO_IDX[p[:4]], Fraction(1)))
        else:
            a = p[4]
            b_idx = p.index(4)
            tp = tuple((a if x == b_idx else p[x]) for x in range(4))
            s5_to_s4_marg.append((S4_TO_IDX[tp], Fraction(1, D)))

    # Similarly `S_4 -> S_3` marginal contraction at `(c=3, cp=3)`:
    s4_to_s3_marg: List[Tuple[int, Fraction]] = []
    for s, p in enumerate(S4_PERMS):
        if p[3] == 3:
            s4_to_s3_marg.append((S3_TO_IDX[p[:3]], Fraction(1)))
        else:
            a = p[3]
            b_idx = p.index(3)
            tp = tuple((a if x == b_idx else p[x]) for x in range(3))
            s4_to_s3_marg.append((S3_TO_IDX[tp], Fraction(1, D)))

    # Class sum operators in Q[S_4] (`len 24`) under marginal contraction of copy 4:
    class_s4_ops: List[List[Fraction]] = []
    for cid in range(7):
        v24 = [Fraction(0)] * 24
        for s in classes[cid]:
            s4_i, wt = s5_to_s4_marg[s]
            v24[s4_i] += wt
        class_s4_ops.append(v24)

    # Notice: For `Tr( (bigotimes_{r=0}^{L-1} C_{cid_r}) * Q^{x m} x I_{D^L}^{x (5 - m)} )`:
    #   - Each copy of `Q = D^{n_tr} rho_{0.L-1}` has factor `D^{n_tr}` and puts `id` on the `n_tr` traced-out sites.
    #   - Each copy of `I_{D^L}` on `L` sites gives factor `D^L` per site? NO: `D` per site (`D^L` across `L` sites.) relative to `marg`!
    #     THAT PREFACTOR CAREFULLY ON `C_0 = {id}` (`Tr(I * Q^m * I^{5-m}) = (Tr Q)^m * (Tr I_{D^L})^{5-m} = (D^{n_tr})^m * (D^L)^{5-m}`).
    #     Let's check. For `C_0 = {id}` (`s = 0` at all `L` sites):
    #     - Under `1` identity-trace step (`copy 4 is I_{D^L}`): at EACH of the `L` sites, `Tr_4(P_{id} (X^{x4} x I_D)) = D * P_{id_4} X^{x4}` -> across `L` sites that's `D^L * P_{id_4}^{x L}`!
    #       And in `class_s4_ops[0]`, `v24[0] = 1`, so multiplying by `D^L` gives `D^L * Tr(P_{id_4}^{x L} Q^{x4})`!
    #     - Repeating `(5 - m)` times: reducing `5 -> m` copies multiplies each `class_op` at each site by `D` per step (`D^{(5 - m) * L}` total.),
    #       leaving an `m`-copy trace on `Q^{x m} = D^{m * n_tr} (rho_{0.L-1})^{x m}`!
    #     Let's VERIFY THIS EXACT FORMULA ON EXPLICIT `AME(4, 4)` (`n=4, m0=2, L=3, n_tr=1, rank(Q_3)=4` in `C^{64}`) BEFORE RUNNING `n=6, 8`.

    print(f"\n=== [AME({n}, {D})] Evaluating All {math.comb(7 + L - 1, L)} S_5 Class Multisets on {L}-Party Rank-{int(scale_Q)} Projector Q ===")

    # Helper to multiply `L` 24-element `Q[S_4]` vectors (with `n_tr` copies of `id_4 = 0` already present on sites `L.n-1`!):
    def eval_s4_product_with_ntr_ids(ops24: List[List[Fraction]]) -> Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]:
        # Start with `n_tr` copies of `0` (`id` in S_4)!
        init_spc = ((0, n_tr),) if n_tr > 0 else ()
        poly4: Dict[Tuple[Tuple[int, int], ...], Fraction] = {init_spc: Fraction(1)}
        for op in ops24:
            nz = [(s, op[s]) for s in range(24) if op[s] != 0]
            nxt: Dict[Tuple[Tuple[int, int], ...], Fraction] = {}
            for spc, vc in poly4.items():
                for s, cf in nz:
                    fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s:
                            fp, cc = pi, ck; break
                        if gk > s:
                            fp = pi; break
                    nc = cc + 1
                    tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                    nv = nxt.get(tc, Fraction(0)) + vc * cf
                    if nv != 0:
                        nxt[tc] = nv
                    elif tc in nxt:
                        del nxt[tc]
            poly4 = nxt
        ca = Fraction(0)
        ya: Dict[int, Fraction] = {}
        qa: Dict[int, Fraction] = {}
        for spc, cf in poly4.items():
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const":
                ca += cf * vl
            elif kd == "cubic":
                ya[vl[0]] = ya.get(vl[0], Fraction(0)) + cf * vl[1]
            else:
                qa[vl] = qa.get(vl, Fraction(0)) + cf
        return ca, {k: v for k, v in ya.items() if v != 0}, {k: v for k, v in qa.items() if v != 0}

    # Evaluate `T_m[multiset_cids]` = `Tr( (bigotimes_{r=0}^{L-1} C_{cid_r}) * Q^{x m} x I_{D^L}^{x (5 - m)} )` for `m in 0..5`!
    all_class_multisets = list(itertools.combinations_with_replacement(range(7), L))
    # Table: `T_vals[c_tup][m]` = `(c_frac, y_dict, q_dict, r_dict)`!
    T_vals: Dict[Tuple[int, ...], List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction], Dict[int, Fraction]]]] = {}

    for c_tup in all_class_multisets:
        row_m = []
        # m = 0: Tr( (bigotimes C_{cid_r}) * I_{D^L}^{x 5} ) = prod_{r=0}^{L-1} (sum_{s in C_{cid_r}} D^{cycles_S5(s)})!
        val_m0 = Fraction(1)
        for cid in c_tup:
            val_m0 *= Fraction(len(classes[cid])) * Fraction(D ** CYCLES_S5[classes[cid][0]])
        row_m.append((val_m0, {}, {}, {}))

        # m = 1: Tr( (bigotimes C_{cid_r}) * (Q x I^{x 4}) ):
        #   Contracting 4 copies of I_{D^L} gives at each site r: sum_{s in C_{cid_r}} D^{cycles_S5(s) - 1} * Tr(Q_r)!
        #   Wait: Since Tr(Q) = D^{n_tr} * Tr(rho_{0.L-1}) = D^{n_tr}, AND every 1-copy permutation is `id_1`,
        #   check. For a single site `r`, `sum_{i0.i4} (P_s)_{i, (i0, i1, i2, i3, i4)} ...`:
        #   Each cycle of `s` NOT containing copy `0` has `I_D` only -> trace `D`!
        #   The unique cycle of `s` containing copy `0` multiplies `Q_r * I_D * ... * I_D = Q_r`!
        #   Across all `L` sites, `Tr(Q) = D^{n_tr}`, and each site has `cycles_S5(s) - 1` pure-identity cycles -> factor `D^{cycles_S5(s) - 1}`!
        val_m1 = scale_Q
        for cid in c_tup:
            val_m1 *= Fraction(len(classes[cid])) * Fraction(D ** (CYCLES_S5[classes[cid][0]] - 1))
        row_m.append((val_m1, {}, {}, {}))

        # m = 2: Q^{x 2} x I^{x 3}:
        #   Contracting copies 4, 3, 2 (which have `I_D`) leaves `S_2` on copies `{0, 1}`!
        #   On `{0, 1}`, a permutation `s in S_5` induces `id_2` if `0` and `1` are in DIFFERENT cycles of `s` (with `cycles(s) - 2` pure-I cycles -> `D^{cycles(s)-2}`),
        #   OR `swap_2` if `0` and `1` are in the SAME cycle of `s` (with `cycles(s) - 1` pure-I cycles -> `D^{cycles(s)-1}`)!
        #   Then across `L` sites: `Tr( (bigotimes P_{tau_r}) Q^{x 2} ) = D^{2 n_tr} * Tr(rho_S^2)` where `S = {r in 0.L-1 : tau_r == swap_2}` (`size k_s`),
        #   and `Tr(rho_S^2) = D^{-min(k_s, n - k_s)}`!
        poly_s2 = {0: Fraction(1)}  # key = count of `swap_2` sites.
        for cid in c_tup:
            c_id2 = Fraction(0)
            c_sw2 = Fraction(0)
            for s in classes[cid]:
                p = S5_PERMS[s]
                # Check if 0 and 1 are in the same cycle of p:
                cur = p[0]
                same_cyc = False
                while cur != 0:
                    if cur == 1:
                        same_cyc = True; break
                    cur = p[cur]
                if same_cyc:
                    c_sw2 += Fraction(D ** (CYCLES_S5[s] - 1))
                else:
                    c_id2 += Fraction(D ** (CYCLES_S5[s] - 2))
            nx2 = {}
            for ks, vc in poly_s2.items():
                if c_id2 != 0:
                    nx2[ks] = nx2.get(ks, Fraction(0)) + vc * c_id2
                if c_sw2 != 0:
                    nx2[ks + 1] = nx2.get(ks + 1, Fraction(0)) + vc * c_sw2
            poly_s2 = nx2
        val_m2 = Fraction(0)
        for ks, vc in poly_s2.items():
            val_m2 += vc * (scale_Q ** 2) * Fraction(1, D ** min(ks, n - ks))
        row_m.append((val_m2, {}, {}, {}))

        # m = 3: Q^{x 3} x I^{x 2}:
        #   Contract copy 4 (via `D * s5_to_s4_marg`) AND copy 3 (via `D * s4_to_s3_marg`) -> 6-element vector in Q[S_3] per site.
        poly_s3 = {(0, 0, 0, 0, 0, 0): Fraction(1)}
        # Include `n_tr` copies of `id_3 = 0` on sites `L.n-1`:
        poly_s3 = {(n_tr, 0, 0, 0, 0, 0): scale_Q ** 3}
        for cid in c_tup:
            v6 = [Fraction(0)] * 6
            for s in classes[cid]:
                s4_i, w4 = s5_to_s4_marg[s]
                s3_i, w3 = s4_to_s3_marg[s4_i]
                v6[s3_i] += (Fraction(D) * w4) * (Fraction(D) * w3)
            nz6 = [(si, v6[si]) for si in range(6) if v6[si] != 0]
            nx3 = {}
            for cc, vc in poly_s3.items():
                for si, cf in nz6:
                    nc = list(cc); nc[si] += 1; tc = tuple(nc)
                    nv = nx3.get(tc, Fraction(0)) + vc * cf
                    if nv != 0:
                        nx3[tc] = nv
                    elif tc in nx3:
                        del nx3[tc]
            poly_s3 = nx3
        cm3 = Fraction(0)
        ym3: Dict[int, Fraction] = {}
        for comp3, cf3 in poly_s3.items():
            cfx, yi = cubic_sp.comp_map[comp3]
            if yi == -1:
                cm3 += cf3 * cfx
            else:
                ym3[yi] = ym3.get(yi, Fraction(0)) + cf3
        row_m.append((cm3, {k: v for k, v in ym3.items() if v != 0}, {}, {}))

        # m = 4: Q^{x 4} x I:
        #   Contract copy 4 (via `D * class_s4_ops[cid]`), multiply by `scale_Q ** 4`:
        ops24_m4 = [[Fraction(D) * x for x in class_s4_ops[cid]] for cid in c_tup]
        cm4, ym4, qm4 = eval_s4_product_with_ntr_ids(ops24_m4)
        sc4 = scale_Q ** 4
        row_m.append((cm4 * sc4, {k: v * sc4 for k, v in ym4.items()}, {k: v * sc4 for k, v in qm4.items()}, {}))

        # m = 5: Q^{x 5}:
        sc5 = scale_Q ** 5
        if c_tup[0] <= 4:
            # Since c_tup is sorted and c_tup[0] <= 4, site 0 has a representative `rep0` fixing copy 4 (`rep0(4) == 4`),
            # AND sites `L.n-1` (`n_tr` sites) have `id` fixing copy 4 -> `1 + n_tr = m0 = thresh` sites fix copy 4!
            # So EVERY term contracts at `(4, 4)` directly to S_4 (`[rep0|_{0..3}]` on site 0 * `|classes[c_tup[0]]|`, and `class_s4_ops` on sites `1.L-1`).
            rep0 = class_rep_fix4[c_tup[0]]
            s4_rep0, w_rep0 = s5_to_s4_marg[rep0]
            assert w_rep0 == 1
            op0_24 = [Fraction(len(classes[c_tup[0]]) if s == s4_rep0 else 0) for s in range(24)]
            ops24_m5 = [op0_24] + [class_s4_ops[cid] for cid in c_tup[1:]]
            cm5, ym5, qm5 = eval_s4_product_with_ntr_ids(ops24_m5)
            row_m.append((cm5 * sc5, {k: v * sc5 for k, v in ym5.items()}, {k: v * sc5 for k, v in qm5.items()}, {}))
        else:
            # Pure derangement multiset (`c_tup` in `{5, 6}^L` — only 5 multisets for n=6, 6 multisets for n=8!):
            rep0 = classes[c_tup[0]][0]
            init5 = tuple(sorted({0: n_tr, rep0: 1}.items())) if n_tr > 0 else ((rep0, 1),)
            poly5: Dict[Tuple[Tuple[int, int], ...], int] = {init5: len(classes[c_tup[0]])}
            for cid in c_tup[1:]:
                cls_elems = classes[cid]
                nx5: Dict[Tuple[Tuple[int, int], ...], int] = {}
                for spc, vc in poly5.items():
                    for s in cls_elems:
                        fp, cc = -1, 0
                        for pi, (gk, ck) in enumerate(spc):
                            if gk == s:
                                fp, cc = pi, ck; break
                            if gk > s:
                                fp = pi; break
                        nc = cc + 1
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nx5[tc] = nx5.get(tc, 0) + vc
                poly5 = nx5
            cm5 = Fraction(0)
            ym5: Dict[int, Fraction] = {}
            qm5: Dict[int, Fraction] = {}
            rm5: Dict[int, Fraction] = {}
            for spc, cnt_v in poly5.items():
                kd, vl = quintic_sp.lookup_sparse(spc)
                wf = Fraction(cnt_v) * sc5
                if kd == "const":
                    cm5 += wf * vl
                elif kd == "cubic":
                    ym5[vl[0]] = ym5.get(vl[0], Fraction(0)) + wf * vl[1]
                elif kd == "quartic":
                    qm5[vl[0]] = qm5.get(vl[0], Fraction(0)) + wf * vl[1]
                else:
                    rm5[vl] = rm5.get(vl, Fraction(0)) + wf
            row_m.append((cm5, {k: v for k, v in ym5.items() if v != 0}, {k: v for k, v in qm5.items() if v != 0}, {k: v for k, v in rm5.items() if v != 0}))

        T_vals[c_tup] = row_m

    print(f"  Evaluated all {len(T_vals)} class multisets across m=0..5 in {time.time()-t0:.2f}s!")

    # SELF-CHECK SUM OF ALL YOUNG PROJECTORS = IDENTITY ON `(I - Q)^w Q^{5 - w}`:
    # Specifically, at `c_tup = (0,)*L` (`P_id^{x L}`), `Tr(Q^w * (I - Q)^{5 - w})` MUST equal:
    #   - `D^{n_tr}` for `w == 5` (since `Q^5 == Q`, rank = `D^{n_tr}`!),
    #   - `D^L - D^{n_tr}` for `w == 0` (since `(I - Q)^5 == I - Q`, rank = `D^L - D^{n_tr}`!),
    #   - `0` for `w in {1, 2, 3, 4}` (since `Q * (I - Q) == 0`.).
    # CHECK THAT.**
    # FOR `w in {1, 2, 3, 4}`, `Tr(Q^w * (I - Q)^{5 - w})` IS NOT AUTOMATICALLY ZERO ON ARBITRARY `(y, q, r)` — SETTING `c_tup = (0,)*L` FOR `w in {1,2,3,4}` GIVES `Tr(Q^3) == rank(Q)`, `Tr(Q^4) == rank(Q)`, `Tr(Q^5) == rank(Q)`, AND REQUIRING `M_w >= 0` FOR `w in {1,2,3,4}` FORCES `sum_{lam} Tr((P_{lam}) M_w) == Tr(M_w)`.

    # Build Young projector expectations on `M_w = Q^{x w} x (I - Q)^{x (5 - w)}` for `w in 0..5`!
    # Recall for each partition `li in 0..6`, `P_{li} = sum_{cid=0}^6 coef_cls[li][cid] * (sum_{s in classes[cid]} P_s)`!
    coef_cls = [[s5_projs[li][classes[cid][0]] for cid in range(7)] for li in range(7)]

    eqs_list = []
    ineqs_list = []

    all_lam_multisets = list(itertools.combinations_with_replacement(range(7), L))
    for lam_tup in all_lam_multisets:
        has_d4_kernel = (6 in lam_tup)  # 6 is `(1^5)`!
        # Expand product `prod_{r=0}^{L-1} (sum_{cid=0}^6 coef_cls[lam_tup[r]][cid] * X_{cid})` as symmetric polynomial in `c_tup`:
        cls_poly: Dict[Tuple[int, ...], Fraction] = {(): Fraction(1)}
        for li in lam_tup:
            nxp: Dict[Tuple[int, ...], Fraction] = {}
            for ct_prev, vp in cls_poly.items():
                for cid in range(7):
                    cf = coef_cls[li][cid]
                    if cf == 0:
                        continue
                    nt = tuple(sorted(ct_prev + (cid,)))
                    nv = nxp.get(nt, Fraction(0)) + vp * cf
                    if nv != 0:
                        nxp[nt] = nv
                    elif nt in nxp:
                        del nxp[nt]
            cls_poly = nxp

        # Evaluate `E_m(lam_tup) = Tr( (bigotimes P_{lam_r}) Q^{x m} x I^{x (5 - m)} )` for `m in 0..5`:
        E_m = []
        for m_val in range(6):
            ca = Fraction(0)
            ya: Dict[int, Fraction] = {}
            qa: Dict[int, Fraction] = {}
            ra: Dict[int, Fraction] = {}
            for ct_k, w_c in cls_poly.items():
                cm, ym, qm, rm = T_vals[ct_k][m_val]
                ca += w_c * cm
                for k, v in ym.items():
                    ya[k] = ya.get(k, Fraction(0)) + w_c * v
                for k, v in qm.items():
                    qa[k] = qa.get(k, Fraction(0)) + w_c * v
                for k, v in rm.items():
                    ra[k] = ra.get(k, Fraction(0)) + w_c * v
            E_m.append((ca, {k: v for k, v in ya.items() if v != 0}, {k: v for k, v in qa.items() if v != 0}, {k: v for k, v in ra.items() if v != 0}))

        if has_d4_kernel:
            # For D = 4, P_{(1^5)} == 0 => E_m == 0 for ALL m in 0..5! (Check m=0,1,2 MUST be identically 0)
            for m_val in range(3):
                assert E_m[m_val][0] == 0 and not E_m[m_val][1], f"Bug: D=4 kernel non-zero at m={m_val}: {E_m[m_val]}"
            for m_val in (3, 4, 5):
                if E_m[m_val][0] != 0 or E_m[m_val][1] or E_m[m_val][2] or E_m[m_val][3]:
                    eqs_list.append(E_m[m_val])
        else:
            # Binomial expansion of `Q^{x w} x (I - Q)^{x (5 - w)} = sum_{j=0}^{5 - w} (-1)^j binom(5 - w, j) Q^{x (w + j)} x I^{x (5 - w - j)}` >= 0
            for w_val in range(6):
                cb = Fraction(0)
                yb: Dict[int, Fraction] = {}
                qb: Dict[int, Fraction] = {}
                rb: Dict[int, Fraction] = {}
                for j_b in range(5 - w_val + 1):
                    sg = Fraction(((-1) ** j_b) * math.comb(5 - w_val, j_b))
                    cm, ym, qm, rm = E_m[w_val + j_b]
                    cb += sg * cm
                    for k, v in ym.items():
                        yb[k] = yb.get(k, Fraction(0)) + sg * v
                    for k, v in qm.items():
                        qb[k] = qb.get(k, Fraction(0)) + sg * v
                    for k, v in rm.items():
                        rb[k] = rb.get(k, Fraction(0)) + sg * v
                yb = {k: v for k, v in yb.items() if v != 0}
                qb = {k: v for k, v in qb.items() if v != 0}
                rb = {k: v for k, v in rb.items() if v != 0}
                if cb != 0 or yb or qb or rb:
                    ineqs_list.append((cb, yb, qb, rb))

    for cd, yd in quartic_sp.implied_cubic_eqs:
        eqs_list.append((cd, yd, {}, {}))
    for cd, yd, qd in quintic_sp.implied_yq_eqs:
        eqs_list.append((cd, yd, qd, {}))

    num_q = len(quartic_sp.quartic_orbits)
    num_r = len(quintic_sp.quintic_orbits)
    print(f"  Generated {len(eqs_list)} exact equations & {len(ineqs_list)} exact inequalities on (num_y={num_y}, num_q={num_q}, num_r={num_r})!")

    def check_z3_q_proj(fixed_y: Dict[int, Fraction] | None, tag: str) -> Dict[str, Any]:
        s = z3.Solver()
        yz = [None if (fixed_y and i in fixed_y) else z3.Real(f"y_{i}") for i in range(num_y)]
        qz = [z3.Real(f"q_{i}") for i in range(num_q)]
        rz = [z3.Real(f"r_{i}") for i in range(num_r)]
        for v in yz:
            if v is not None:
                s.add(v >= -1, v <= 1)
        for v in qz:
            s.add(v >= -1, v <= 1)
        for v in rz:
            s.add(v >= -1, v <= 1)

        seen_e, seen_i = set(), set()
        for is_eq, rows, seen in [(True, eqs_list, seen_e), (False, ineqs_list, seen_i)]:
            for cv, yd, qd, rd in rows:
                ce = cv
                yf = {}
                for k, v in yd.items():
                    if fixed_y and k in fixed_y:
                        ce += v * fixed_y[k]
                    else:
                        yf[k] = v
                if not yf and not qd and not rd:
                    if (is_eq and ce != 0) or ((not is_eq) and ce < 0):
                        print(f"  [{tag}] IMMEDIATE EXACT CONSTANT REFUTATION ({'eq' if is_eq else 'ineq'}): {ce}")
                        return {"sat": False, "constant_contradiction": str(ce)}
                    continue
                ld = ce.denominator
                for d in (yf, qd, rd):
                    for v in d.values():
                        ld = math.lcm(ld, v.denominator)
                ci = int(ce * ld)
                yl = sorted((k, int(v * ld)) for k, v in yf.items() if v != 0)
                ql = sorted((k, int(v * ld)) for k, v in qd.items() if v != 0)
                rl = sorted((k, int(v * ld)) for k, v in rd.items() if v != 0)
                ga = abs(ci)
                for _, iv in yl + ql + rl:
                    ga = math.gcd(ga, abs(iv))
                if ga > 1:
                    ci //= ga
                    yl = [(k, iv // ga) for k, iv in yl]
                    ql = [(k, iv // ga) for k, iv in ql]
                    rl = [(k, iv // ga) for k, iv in rl]
                if is_eq and (yl + ql + rl)[0][1] < 0:
                    ci = -ci
                    yl = [(k, -iv) for k, iv in yl]
                    ql = [(k, -iv) for k, iv in ql]
                    rl = [(k, -iv) for k, iv in rl]
                sig = (ci, tuple(yl), tuple(ql), tuple(rl))
                if sig in seen:
                    continue
                seen.add(sig)
                expr = z3.Sum([z3.RatVal(ci, 1)] + [iv * yz[k] for k, iv in yl] + [iv * qz[k] for k, iv in ql] + [iv * rz[k] for k, iv in rl])
                s.add(expr == 0 if is_eq else expr >= 0)

        chk = s.check()
        print(f"  >>> [{tag}] Z3 Exact Rational Verdict: {chk} (unique_eqs={len(seen_e)}, unique_ineqs={len(seen_i)})")
        return {"sat": chk == z3.sat, "z3_status": str(chk), "unique_eqs": len(seen_e), "unique_ineqs": len(seen_i)}

    r_st = check_z3_q_proj(None, f"AME({n},{D})_Q{L}_5copy_standalone")
    out: Dict[str, Any] = {"n": n, "D": D, "L": L, "num_y": num_y, "num_q": num_q, "num_r": num_r, "standalone": r_st}
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        out["with_21_pauli"] = check_z3_q_proj(f21, "AME(8,4)_Q5_5copy_plus_21_Pauli")
        out["with_stab_pauli"] = check_z3_q_proj({i: ys[i] for i in range(num_y)}, "AME(8,4)_Q5_5copy_plus_StabPauli")
    return out


if __name__ == "__main__":
    r44 = run_q_projector_5copy_sdp(4, 4)
    assert r44["standalone"]["sat"], "SOUNDNESS BUG on AME(4, 4)!"
    r64 = run_q_projector_5copy_sdp(6, 4)
    assert r64["standalone"]["sat"], "SOUNDNESS BUG on Hexacode AME(6, 4)!"
    r84 = run_q_projector_5copy_sdp(8, 4)
    with open(str(_REPO_ROOT / "certificates/q5_rank64_projector_5copy_sdp.json"), "w") as f:
        json.dump({"ame44": r44, "ame64": r64, "ame84": r84}, f, indent=2)
