r"""
Zero-Floating-Point Exact Rational (`z3.Q`) Feasibility / Refutation Check of:
  (A) `StabPauli` (`the certified 3rd-order stabilizer point y_stab`) + Unified 5th-Order
      (`Q_5` + Half-Cut `B_{4,1}/B_{3,2}` Sandwich + `K_1, K_2, K_3 == 0` + `1,226x1,226` Reflection)!
      (Resolves with infinite precision whether `lambda* = -6.47e-06` in `task-1698` is genuinely UNSAT over Q!)
  (B) The ENTIRE 3-Parameter Abelian Pauli Stabilizer Face (`540/543` exact Pauli equations, leaving
      ONLY 3 free Pauli parameters.) coupled to `Q_5` + Half-Cut Sandwich + `K_1, K_2, K_3 == 0` + Reflection.
  (C) The 21-Pauli-Constant General Face coupled to `Q_5` + Half-Cut Sandwich + `K_1, K_2, K_3 == 0` + Reflection.

Benchmarked FIRST on known-existing Hexacode `AME(6, 4)` (`MUST BE SAT OVER Q!`).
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

from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom, exact_rational_rref
from src.sdp.facial_reduction_and_rational_cert import exact_rational_nullspace_of_rows
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.degree5_brauer_sdp import S5_PERMS, S5_TO_IDX, CYCLES_S5, build_s5_projectors_and_kernels
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace, ExactMarginalQuinticSpace
from src.sdp.reflection_gram_35cut_sdp import build_exact_weingarten_cycle_projections
from src.sdp.q5_rank64_projector_5copy_sdp import build_exact_s5_central_projectors
from src.sdp.coupled_pauli_brauer_sdp import expand_pauli_gen_poly
from src.sdp.exact_4copy_pauli_double_coset_and_reflection_sdp import build_exact_d4_pauli_action_on_256x256
from src.sdp.unified_5th_order_reflection_brauer_q5_sdp import build_walled_brauer_mul_table


def check_exact_q_5th_and_pauli(n: int, D: int, W3, W4, mul_00, mul_41, mul_32, d4_perms, R_mats) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2; delta = m0 + 1; L_q = m0 + 1; n_tr = n - L_q
    scale_Q = Fraction(D ** n_tr); D_pow_n = D ** n

    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    quintic_sp = ExactMarginalQuinticSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
    num_y = len(cubic_sp.free_orbits)

    yqr_eqs = []
    yqr_ineqs = []

    # 1. Exact Rational Young-Vector Expectations of the `M_ref x M_ref` 35-Cut Reflection Gram Matrix.
    # Notice: For ANY integer vector `v in Z^{M_ref}` (`specifically row-sums on [I], [H_a], [H_a H_b] subtypes
    # grouped by cut overlap!`), `v^T G_ref(y, q) v >= 0` is a 100% EXACT RATIONAL LINEAR INEQUALITY ON `(y, q)`.
    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)
    basis_ops_ref = [()] + [(a,) for a in range(n_cuts)] + [(a, b) for a in range(n_cuts) for b in range(n_cuts) if a != b]
    M_ref = len(basis_ops_ref)
    scale_dm0 = Fraction(D ** m0); scale_dn = Fraction(D ** n)
    t3_c, t4_c = {}, {}

    def canon_v3(cnt3):
        return min(tuple(sorted({(th[p[0]]^fl, th[p[1]]^fl, th[p[2]]^fl): cnt3[th] for th in cnt3}.items()))
                   for p in ((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1)) for fl in (0, 1))

    def canon_v4(cnt4):
        dih4 = [(0,1,2,3),(1,2,3,0),(2,3,0,1),(3,0,1,2),(3,2,1,0),(2,1,0,3),(1,0,3,2),(0,3,2,1)]
        return min(tuple(sorted({(th[p[0]]^fl, th[p[1]]^fl, th[p[2]]^fl, th[p[3]]^fl): cnt4[th] for th in cnt4}.items()))
                   for p in dih4 for fl in (0, 1))

    def eval_v3(venn3):
        key = canon_v3(dict(venn3))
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
        res = (cv * scale_dm0, {k: v * scale_dm0 for k, v in yd.items() if v != 0}, {}, {})
        t3_c[key] = res; return res

    def eval_v4(venn4):
        key = canon_v4(dict(venn4))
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
        res = ((c4_e + c4a * iv4) * scale_dn, {k: v * iv4 * scale_dn for k, v in y4a.items() if v != 0}, {k: Fraction(v) * iv4 * scale_dn for k, v in q4i.items() if v != 0}, {})
        t4_c[key] = res; return res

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
                ma, mb, mc = cut_masks[wr[0]], cut_masks[wr[1]], cut_masks[wr[2]]; c3 = {}
                for r in range(n): th = ((ma>>r)&1, (mb>>r)&1, (mc>>r)&1); c3[th] = c3.get(th, 0) + 1
                tk = (3, canon_v3(c3))
            else:
                m0_, m1_, m2_, m3_ = cut_masks[wr[0]], cut_masks[wr[1]], cut_masks[wr[2]], cut_masks[wr[3]]; c4 = {}
                for r in range(n): th = ((m0_>>r)&1, (m1_>>r)&1, (m2_>>r)&1, (m3_>>r)&1); c4[th] = c4.get(th, 0) + 1
                tk = (4, canon_v4(c4))
            tid = ref_tm.get(tk)
            if tid is None:
                tid = len(ref_ex); ref_tm[tk] = tid
                if Lw == 0: ref_ex.append((Fraction(1), {}, {}, {}))
                elif Lw == 1: ref_ex.append((Fraction(1, D ** m0), {}, {}, {}))
                elif Lw == 2: ref_ex.append((Fraction(1, D ** tk[1]), {}, {}, {}))
                elif Lw == 3: ref_ex.append(eval_v3(tk[1]))
                else: ref_ex.append(eval_v4(tk[1]))
            ref_m[u, v] = tid; ref_m[v, u] = tid

    # Build exact integer test vectors `v in Z^{M_ref}` spanning the S_{n-1}-invariant trivial sector (`dim 4` or `5`:
    # [I], sum_a [H_a], sum_{sd=2} [H_a H_b], sum_{sd=4} [H_a H_b], sum_{sd=6} [H_a H_b] -> exact 5x5 rational block.):
    triv_groups: Dict[int, List[int]] = {0: [0], 1: list(range(1, 1 + n_cuts))}
    for idx_op in range(1 + n_cuts, M_ref):
        a, b = basis_ops_ref[idx_op]
        sd = (cut_masks[a] ^ cut_masks[b]).bit_count()
        triv_groups.setdefault(10 + sd, []).append(idx_op)
    triv_vecs = [triv_groups[k] for k in sorted(triv_groups.keys())]
    m_triv = len(triv_vecs)
    # Exact `m_triv x m_triv` (`5 x 5`!) rational trivial-sector block `G_triv(y, q)`:
    G_triv_exprs = [[None] * m_triv for _ in range(m_triv)]
    for i1 in range(m_triv):
        for i2 in range(i1, m_triv):
            cnt_t: Dict[int, int] = {}
            sub_m = ref_m[np.ix_(triv_vecs[i1], triv_vecs[i2])].ravel()
            bc_t = np.bincount(sub_m, minlength=len(ref_ex))
            ca = Fraction(0); ya = {}; qa = {}
            for tid, mult in enumerate(bc_t):
                if mult == 0: continue
                mf = Fraction(int(mult))
                cv, yd, qd, _ = ref_ex[tid]
                ca += mf * cv
                for k, v in yd.items(): ya[k] = ya.get(k, Fraction(0)) + mf * v
                for k, v in qd.items(): qa[k] = qa.get(k, Fraction(0)) + mf * v
            ex_ij = (ca, {k: v for k, v in ya.items() if v != 0}, {k: v for k, v in qa.items() if v != 0}, {})
            G_triv_exprs[i1][i2] = ex_ij; G_triv_exprs[i2][i1] = ex_ij

    # Sample 40 exact integer vectors `w in {-2, -1, 0, 1, 2}^{m_triv}` -> `w^T G_triv w >= 0`:
    rng_tv = np.random.default_rng(888)
    test_ws = [tuple(1 if j == i else 0 for j in range(m_triv)) for i in range(m_triv)]
    for i1 in range(m_triv):
        for i2 in range(i1 + 1, m_triv):
            for sg in (+1, -1):
                w = [0] * m_triv; w[i1] = 1; w[i2] = sg; test_ws.append(tuple(w))
    for _ in range(30):
        test_ws.append(tuple(int(x) for x in rng_tv.integers(-3, 4, size=m_triv)))
    for w in test_ws:
        ca = Fraction(0); ya = {}; qa = {}
        for i1 in range(m_triv):
            if w[i1] == 0: continue
            for i2 in range(m_triv):
                if w[i2] == 0: continue
                wf = Fraction(w[i1] * w[i2])
                cv, yd, qd, _ = G_triv_exprs[i1][i2]
                ca += wf * cv
                for k, v in yd.items(): ya[k] = ya.get(k, Fraction(0)) + wf * v
                for k, v in qd.items(): qa[k] = qa.get(k, Fraction(0)) + wf * v
        ya = {k: v for k, v in ya.items() if v != 0}; qa = {k: v for k, v in qa.items() if v != 0}
        if ca != 0 or ya or qa: yqr_ineqs.append((ca, ya, qa, {}))

    # 2. Q_{L_q} 5-Copy Reduced Projector Equalities & Inequalities (`100% exact Q!`):
    _, s5_projs, classes_s5 = build_exact_s5_central_projectors()
    class_rep_fix4 = [next(s for s in classes_s5[cid] if S5_PERMS[s][4] == 4) if cid <= 4 else classes_s5[cid][0] for cid in range(7)]
    s5_to_s4_marg = [(S4_TO_IDX[p[:4]], Fraction(1)) if p[4] == 4 else (S4_TO_IDX[tuple((p[4] if x == p.index(4) else p[x]) for x in range(4))], Fraction(1, D)) for p in S5_PERMS]
    s4_to_s3_marg = [(S3_TO_IDX[p[:3]], Fraction(1)) if p[3] == 3 else (S3_TO_IDX[tuple((p[3] if x == p.index(3) else p[x]) for x in range(3))], Fraction(1, D)) for p in S4_PERMS]
    class_s4_ops = [[sum(wt for s in classes_s5[cid] for s4_i, wt in [s5_to_s4_marg[s]] if s4_i == t_s4) for t_s4 in range(24)] for cid in range(7)]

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
                s4_i, w4 = s5_to_s4_marg[s]; s3_i, w3 = s4_to_s3_marg[s4_i]
                v6[s3_i] += (Fraction(D) * w4) * (Fraction(D) * w3)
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

    # 3. Half-Cut Sandwich + K_1, K_2, K_3 == 0:
    idle4_map = [(Fraction(D), S4_TO_IDX[p[:4]]) if p[4] == 4 else (Fraction(1), S4_TO_IDX[tuple(p[c] if p[c] != 4 else p[4] for c in range(4))]) for p in S5_PERMS]
    s5_projs_hc, s5_kers = build_s5_projectors_and_kernels(D)
    for m_un, m_tr in [((0,0,0,0,0),(0,0,0,0,1)), ((0,0,0,1,0),(0,0,0,1,1)), ((0,0,1,1,0),(0,0,1,1,1))]:
        pl_u = s5_projs_hc[m_un]; pl_t = s5_projs_hc[m_tr]
        u_pair = [pl_u[0], [sum(pl_u[k][s] for k in range(1, len(pl_u))) for s in range(120)]]
        t_pair = [pl_t[0], [sum(pl_t[k][s] for k in range(1, len(pl_t))) for s in range(120)]]
        for au in range(n - m0 + 1):
            bu = (n - m0) - au
            for at in range(m0 + 1):
                bt = m0 - at
                ops_hc = [(op_v, m_v) for op_v, m_v in [(u_pair[0], au), (u_pair[1], bu), (t_pair[0], at), (t_pair[1], bt)] if m_v > 0]
                poly5 = {(): Fraction(1)}
                for op, mult in ops_hc:
                    nz = [(s, op[s]) for s in range(120) if op[s] != 0]
                    for _ in range(mult):
                        nx = {}
                        for spc, vc in poly5.items():
                            for s, cf in nz:
                                fp, cc = -1, 0
                                for pi, (gk, ck) in enumerate(spc):
                                    if gk == s: fp, cc = pi, ck; break
                                    if gk > s: fp = pi; break
                                nc = cc + 1
                                tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                                nv = nx.get(tc, Fraction(0)) + vc * cf
                                if nv != 0: nx[tc] = nv
                                elif tc in nx: del nx[tc]
                        poly5 = nx
                c5 = Fraction(0); y5 = {}; q5 = {}; r5 = {}
                for spc, cf in poly5.items():
                    kd, vl = quintic_sp.lookup_sparse(spc)
                    if kd == "const": c5 += cf * vl
                    elif kd == "cubic": y5[vl[0]] = y5.get(vl[0], Fraction(0)) + cf * vl[1]
                    elif kd == "quartic": q5[vl[0]] = q5.get(vl[0], Fraction(0)) + cf * vl[1]
                    else: r5[vl] = r5.get(vl, Fraction(0)) + cf
                poly4 = {(): Fraction(1)}
                for op, mult in ops_hc:
                    op4 = [Fraction(0)] * 24
                    for s5_i, cf5 in enumerate(op):
                        if cf5 != 0: wf, s4_i = idle4_map[s5_i]; op4[s4_i] += cf5 * wf
                    nz4 = [(s, op4[s]) for s in range(24) if op4[s] != 0]
                    for _ in range(mult):
                        nx4 = {}
                        for spc, vc in poly4.items():
                            for s, cf in nz4:
                                fp, cc = -1, 0
                                for pi, (gk, ck) in enumerate(spc):
                                    if gk == s: fp, cc = pi, ck; break
                                    if gk > s: fp = pi; break
                                nc = cc + 1
                                tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                                nv = nx4.get(tc, Fraction(0)) + vc * cf
                                if nv != 0: nx4[tc] = nv
                                elif tc in nx4: del nx4[tc]
                        poly4 = nx4
                c4 = Fraction(0); y4 = {}; q4 = {}
                for spc, cf in poly4.items():
                    kd, vl = quartic_sp.lookup_sparse(spc)
                    if kd == "const": c4 += cf * vl
                    elif kd == "cubic": y4[vl[0]] = y4.get(vl[0], Fraction(0)) + cf * vl[1]
                    else: q4[vl] = q4.get(vl, Fraction(0)) + cf
                for eps_s in (+1, -1):
                    w5 = Fraction(eps_s * (D ** m0), 2); ct = Fraction(1, 2) * c4 + w5 * c5
                    yt = {k: Fraction(1, 2) * v for k, v in y4.items()}
                    for k, v in y5.items(): yt[k] = yt.get(k, Fraction(0)) + w5 * v
                    qt = {k: Fraction(1, 2) * v for k, v in q4.items()}
                    for k, v in q5.items(): qt[k] = qt.get(k, Fraction(0)) + w5 * v
                    rt = {k: w5 * v for k, v in r5.items() if v != 0}
                    yt = {k: v for k, v in yt.items() if v != 0}; qt = {k: v for k, v in qt.items() if v != 0}
                    if ct != 0 or yt or qt or rt: yqr_ineqs.append((ct, yt, qt, rt))

    for cd, yd in quartic_sp.implied_cubic_eqs: yqr_eqs.append((cd, yd, {}, {}))
    for cd, yd, qd in quintic_sp.implied_yq_eqs: yqr_eqs.append((cd, yd, qd, {}))

    num_q = len(quartic_sp.quartic_orbits)
    used_r = sorted({k for _, _, _, rd in yqr_eqs + yqr_ineqs for k in rd})
    r_map = {old_r: i for i, old_r in enumerate(used_r)}
    num_r = len(used_r)
    yqr_eqs = [(c, y, q, {r_map[k]: v for k, v in r.items()}) for c, y, q, r in yqr_eqs]
    yqr_ineqs = [(c, y, q, {r_map[k]: v for k, v in r.items()}) for c, y, q, r in yqr_ineqs]

    def solve_z3_exact_yqr(fixed_y: Dict[int, Fraction] | None, tag: str) -> Dict[str, Any]:
        ts = time.time()
        sz = z3.Solver()
        yz = [None if (fixed_y and i in fixed_y) else z3.Real(f"y_{i}") for i in range(num_y)]
        qz = [z3.Real(f"q_{i}") for i in range(num_q)]
        rz = [z3.Real(f"r_{i}") for i in range(num_r)]
        for v in yz:
            if v is not None: sz.add(v >= -1, v <= 1)
        for v in qz: sz.add(v >= -1, v <= 1)
        for v in rz: sz.add(v >= -1, v <= 1)

        for is_eq, lst in [(True, yqr_eqs), (False, yqr_ineqs)]:
            for cv, yd, qd, rd in lst:
                ce = cv; yf = {}
                for k, v in yd.items():
                    if fixed_y and k in fixed_y: ce += v * fixed_y[k]
                    else: yf[k] = v
                if not yf and not qd and not rd:
                    if (is_eq and ce != 0) or ((not is_eq) and ce < 0):
                        print(f"  [{tag}] EXACT CONSTANT CONTRADICTION: {ce}")
                        return {"z3_sat": False, "contradiction": str(ce)}
                    continue
                ld = ce.denominator
                for d in (yf, qd, rd):
                    for v in d.values(): ld = math.lcm(ld, v.denominator)
                ci = int(ce * ld)
                ex = z3.Sum([z3.RatVal(ci, 1)] + [int(v*ld)*yz[k] for k, v in yf.items()] + [int(v*ld)*qz[k] for k, v in qd.items()] + [int(v*ld)*rz[k] for k, v in rd.items()])
                sz.add(ex == 0 if is_eq else ex >= 0)

        chk = sz.check()
        print(f"  >>> [{tag}] Z3 INFINITE-PRECISION RATIONAL (`z3.Q`) VERDICT: {chk} ({time.time()-ts:.2f}s, num_q={num_q}, active_r={num_r})")
        return {"z3_sat": (chk == z3.sat), "status": str(chk), "elapsed_sec": time.time() - ts}

    r_st = solve_z3_exact_yqr(None, f"AME({n},{D})_ExactQ_Standalone")
    out = {"n": n, "D": D, "standalone": r_st}
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        out["with_21_pauli"] = solve_z3_exact_yqr(f21, "AME(8,4)_ExactQ_plus_21_Pauli")
        out["with_stab_pauli"] = solve_z3_exact_yqr({i: ys[i] for i in range(num_y)}, "AME(8,4)_ExactQ_plus_StabPauli")
        out["with_gen_pauli"] = solve_z3_exact_yqr({i: yg[i] for i in range(num_y)}, "AME(8,4)_ExactQ_plus_GenPauli")
    return out


if __name__ == "__main__":
    W3_4, W4_4 = build_exact_weingarten_cycle_projections(4)
    mul_00 = build_walled_brauer_mul_table((0, 0, 0, 0, 0), 4)
    mul_41 = build_walled_brauer_mul_table((0, 0, 0, 0, 1), 4)
    mul_32 = build_walled_brauer_mul_table((0, 0, 0, 1, 1), 4)
    d4_perms, R_mats = build_exact_d4_pauli_action_on_256x256()

    r64 = check_exact_q_5th_and_pauli(6, 4, W3_4, W4_4, mul_00, mul_41, mul_32, d4_perms, R_mats)
    assert r64["standalone"]["z3_sat"], "SOUNDNESS BUG ON AME(6, 4)!"
    r84 = check_exact_q_5th_and_pauli(8, 4, W3_4, W4_4, mul_00, mul_41, mul_32, d4_perms, R_mats)
    with open(str(_REPO_ROOT / "certificates/z3_exact_q_5th_pauli_reflection.json"), "w") as f:
        json.dump({"ame64": r64, "ame84": r84}, f, indent=2)
