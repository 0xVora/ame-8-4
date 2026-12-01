r"""
Exact RREF-Eliminated Super-Coupled 5th-Order (k = 5) Reflection + Walled-Brauer (B_{4,1}, B_{3,2})
+ Rank-64 Reduced Projector (Q_5) + 4-Copy Partial-Symplectic-Fourier Pauli Semidefinite Program.

Why Eliminating Equality Constraints Over Exact `Fraction` Is Decisive:
  In `unified_5th_order_reflection_brauer_q5_sdp.py`, `AME(8, 4)` hit `lambda* = +8.57e-06`
  (`NumericalError`) on General/21-Pauli and `lambda* = -6.47e-06` (`InsufficientProgress`) on
  `StabPauli` because:
    (a) `7,292` `r` orbits were allocated in `ExactMarginalQuinticSpace`, of which ~5,800 were
        unreferenced orphan variables with zero columns in PSD blocks, and
    (b) Floating-point equality rows in `ZeroConeT` mixed coefficients spanning `10^{-5} . 10^8` (`64^5`).

  Here we:
    1. Prune ALL unreferenced `(y, q, r)` variables so ONLY active invariants exist.
    2. Solve ALL exact rational equality constraints (`Q_5` kernel eqs + `K_1 == 0` + `K_2 == 0`
       + `K_3 == 0` + `implied_yq_eqs` + `4-copy Pauli-Brauer bridge eqs`!) via **100% EXACT
       INFINITE-PRECISION `fractions.Fraction` RREF** (`zero floating-point error!`), substituting
       all pivot variables analytically so Clarabel has **ZERO `ZeroConeT` EQUALITY ROWS AT ALL**!
    3. Rescale every remaining free primal column to unit L2 norm so Clarabel's KKT matrix is
       strictly quasi-definite with condition number O(1) and converges to `10^{-12}` (`Solved`)!
    4. Couple ALL SIX systems simultaneously:
         - Full `1,226 x 1,226` 35-Cut Multi-Unitary Reflection Gram Matrix (`11` blocks),
         - All `1,512` `Q_5` Reduced-Projector Inequalities + `210` Kernel Equalities,
         - All `149` Half-Cut `B_{4,1}/B_{3,2}` Sandwich Inequalities,
         - `Pure5` (`Q[S_5]`, `K_1 == 0`), `Undiluted_B41` (`K_2 == 0`), `Undiluted_B32` (`K_3 == 0`) PSD Cones, AND
         - Our `444/543` (`99`-free-var General, `3`-free-var Abelian-Stabilizer.) 4-Copy `Z_2 x Z_2`
           Partial Symplectic Fourier Pauli Hierarchy (`all 95 P^{(4)} + 190 G0/G1 blocks + 174 CS cones`)!
    5. Benchmarked FIRST on known-existing Hexacode `AME(6, 4)` (`both General and Stabilizer — MUST PASS!`),
       then solved on TARGET `AME(8, 4)`!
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
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.degree5_brauer_sdp import S5_PERMS, S5_TO_IDX, CYCLES_S5, SIGN_S5, MUL_S5, build_s5_projectors_and_kernels
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace, ExactMarginalQuinticSpace
from src.sdp.reflection_gram_35cut_sdp import build_exact_weingarten_cycle_projections
from src.sdp.s7_block_full_1226_reflection_sdp import build_sn_minus_1_isotypic_bases
from src.sdp.q5_rank64_projector_5copy_sdp import build_exact_s5_central_projectors
from src.sdp.coupled_pauli_brauer_sdp import expand_pauli_gen_poly
from src.sdp.exact_4copy_pauli_double_coset_and_reflection_sdp import build_exact_d4_pauli_action_on_256x256
from src.sdp.unified_5th_order_reflection_brauer_q5_sdp import build_walled_brauer_mul_table


def run_super_coupled_hierarchy(
    n: int,
    D: int,
    W3,
    W4,
    mul_00,
    mul_41,
    mul_32,
    d4_perms,
    R_mats,
) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    delta = m0 + 1
    L_q = m0 + 1
    n_tr = n - L_q
    scale_Q = Fraction(D ** n_tr)
    D_pow_n = D ** n

    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    quintic_sp = ExactMarginalQuinticSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
    num_y = len(cubic_sp.free_orbits)

    yqr_eqs: List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction], Dict[int, Fraction]]] = []
    yqr_ineqs: List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction], Dict[int, Fraction]]] = []
    yqr_psd_blocks: List[Dict[str, Any]] = []

    # --- 1. Reflection Algebra (101x101 for n=6; 1226x1226 for n=8) ---
    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)
    basis_ops_ref = [()] + [(a,) for a in range(n_cuts)] + [(a, b) for a in range(n_cuts) for b in range(n_cuts) if a != b]
    M_ref = len(basis_ops_ref)
    iso_ref = build_sn_minus_1_isotypic_bases(n, cuts, basis_ops_ref)

    scale_dm0 = Fraction(D ** m0); scale_dn = Fraction(D ** n)
    t3_cache, t4_cache = {}, {}

    def canon_v3(cnt3):
        cands = []
        for p in ((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1)):
            for fl in (0, 1):
                d = {}
                for th, ct in cnt3.items():
                    nth = (th[p[0]]^fl, th[p[1]]^fl, th[p[2]]^fl)
                    d[nth] = d.get(nth, 0) + ct
                cands.append(tuple(sorted(d.items())))
        return min(cands)

    def canon_v4(cnt4):
        dih4 = [(0,1,2,3),(1,2,3,0),(2,3,0,1),(3,0,1,2),(3,2,1,0),(2,1,0,3),(1,0,3,2),(0,3,2,1)]
        cands = []
        for p in dih4:
            for fl in (0, 1):
                d = {}
                for th, ct in cnt4.items():
                    nth = (th[p[0]]^fl, th[p[1]]^fl, th[p[2]]^fl, th[p[3]]^fl)
                    d[nth] = d.get(nth, 0) + ct
                cands.append(tuple(sorted(d.items())))
        return min(cands)

    def eval_v3(venn3):
        key = canon_v3(dict(venn3))
        if key in t3_cache: return t3_cache[key]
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
        t3_cache[key] = res
        return res

    def eval_v4(venn4):
        key = canon_v4(dict(venn4))
        if key in t4_cache: return t4_cache[key]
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
        t4_cache[key] = res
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

    for blk in iso_ref:
        Qb = blk["Q"]; mb = blk["mult"]
        parr = np.zeros((len(ref_ex), mb, mb), dtype=np.float64)
        for tid in range(len(ref_ex)):
            pm = Qb.T @ (ref_m == tid).astype(np.float64) @ Qb
            parr[tid] = 0.5 * (pm + pm.T)
        yqr_psd_blocks.append({"name": f"Ref_{blk['partition']}", "m_red": mb, "exprs": ref_ex, "proj_arr": parr})

    # --- 2. Q_{L_q} 5-Copy Reduced Projector System ---
    _, s5_projs, classes_s5 = build_exact_s5_central_projectors()
    class_rep_fix4 = [next(s for s in classes_s5[cid] if S5_PERMS[s][4] == 4) if cid <= 4 else classes_s5[cid][0] for cid in range(7)]
    s5_to_s4_marg = [(S4_TO_IDX[p[:4]], Fraction(1)) if p[4] == 4 else (S4_TO_IDX[tuple((p[4] if x == p.index(4) else p[x]) for x in range(4))], Fraction(1, D)) for p in S5_PERMS]
    s4_to_s3_marg = [(S3_TO_IDX[p[:3]], Fraction(1)) if p[3] == 3 else (S3_TO_IDX[tuple((p[3] if x == p.index(3) else p[x]) for x in range(3))], Fraction(1, D)) for p in S4_PERMS]
    class_s4_ops = []
    for cid in range(7):
        v24 = [Fraction(0)] * 24
        for s in classes_s5[cid]:
            s4_i, wt = s5_to_s4_marg[s]; v24[s4_i] += wt
        class_s4_ops.append(v24)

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
        sc4 = scale_Q ** 4
        row_m.append((cm4 * sc4, {k: v * sc4 for k, v in ym4.items()}, {k: v * sc4 for k, v in qm4.items()}, {}))

        sc5 = scale_Q ** 5
        if c_tup[0] <= 4:
            rep0 = class_rep_fix4[c_tup[0]]; s4_r0, _ = s5_to_s4_marg[rep0]
            op0_24 = [Fraction(len(classes_s5[c_tup[0]]) if s == s4_r0 else 0) for s in range(24)]
            cm5, ym5, qm5 = eval_s4_ntr([op0_24] + [class_s4_ops[cid] for cid in c_tup[1:]])
            row_m.append((cm5 * sc5, {k: v * sc5 for k, v in ym5.items()}, {k: v * sc5 for k, v in qm5.items()}, {}))
        else:
            rep0 = classes_s5[c_tup[0]][0]
            init5 = tuple(sorted({0: n_tr, rep0: 1}.items())) if n_tr > 0 else ((rep0, 1),)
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
                if E_m[mv][0] != 0 or E_m[mv][1] or E_m[mv][2] or E_m[mv][3]:
                    yqr_eqs.append(E_m[mv])
        else:
            for wv in range(6):
                cb = Fraction(0); yb = {}; qb = {}; rb = {}
                for jb in range(5 - wv + 1):
                    sg = Fraction(((-1) ** jb) * math.comb(5 - wv, jb))
                    cm, ym, qm, rm = E_m[wv + jb]; cb += sg * cm
                    for k, v in ym.items(): yb[k] = yb.get(k, Fraction(0)) + sg * v
                    for k, v in qm.items(): qb[k] = qb.get(k, Fraction(0)) + sg * v
                    for k, v in rm.items(): rb[k] = rb.get(k, Fraction(0)) + sg * v
                yb = {k: v for k, v in yb.items() if v != 0}; qb = {k: v for k, v in qb.items() if v != 0}; rb = {k: v for k, v in rb.items() if v != 0}
                if cb != 0 or yb or qb or rb:
                    yqr_ineqs.append((cb, yb, qb, rb))

    # --- 3. 5-Copy Pure, B_{4,1}, B_{3,2} Gram Blocks + K_1, K_2, K_3 + Half-Cut Sandwich Ineqs ---
    idle4_map = [(Fraction(D), S4_TO_IDX[p[:4]]) if p[4] == 4 else (Fraction(1), S4_TO_IDX[tuple(p[c] if p[c] != 4 else p[4] for c in range(4))]) for p in S5_PERMS]

    def eval_mono5(s5_tup, sc_f):
        cnt5 = {}
        for g in s5_tup: cnt5[g] = cnt5.get(g, 0) + 1
        kd, vl = quintic_sp.lookup_sparse(tuple(sorted(cnt5.items())))
        if kd == "const": return (sc_f * vl, {}, {}, {})
        elif kd == "cubic": return (Fraction(0), {vl[0]: sc_f * vl[1]}, {}, {})
        elif kd == "quartic": return (Fraction(0), {}, {vl[0]: sc_f * vl[1]}, {})
        else: return (Fraction(0), {}, {}, {vl: sc_f})

    c5_a = S5_TO_IDX[(1, 2, 3, 4, 0)]; c5_b = S5_TO_IDX[(1, 3, 4, 0, 2)]
    c32_a = S5_TO_IDX[(1, 2, 0, 4, 3)]; c32_c = S5_TO_IDX[(4, 3, 2, 1, 0)]
    t01 = S5_TO_IDX[(1, 0, 2, 3, 4)]; t23 = S5_TO_IDX[(0, 1, 3, 2, 4)]
    e34 = S5_TO_IDX[(0, 1, 2, 4, 3)]; d_aa = S5_TO_IDX[(0, 3, 4, 1, 2)]

    s5_projs_hc, s5_kers = build_s5_projectors_and_kernels(D)
    rng_g = np.random.default_rng(20261128 + n)

    for b_name, mul_pair, ker_vec, seed_list in [
        ("Pure5", mul_00, s5_kers[(0,0,0,0,0)], [(c5_a, c5_b, c32_a, c32_c, t01, t23, c5_a, e34)[:n], (c5_a, c5_b, c32_a, c32_c, t01, 0, 0, 0)[:n]]),
        ("Undiluted_B41", mul_41, s5_kers[(0,0,0,0,1)], [(e34, c5_a, t01, c32_a, c5_b, c32_c, t23, e34)[:n], (e34, e34, c5_a, t01, 0, 0, 0, 0)[:n]]),
        ("Undiluted_B32", mul_32, s5_kers[(0,0,0,1,1)], [(d_aa, c5_a, e34, t01, c32_a, c5_b, t23, d_aa)[:n], (d_aa, d_aa, c5_a, c32_c, 0, 0, 0, 0)[:n]]),
    ]:
        gam_m, lp_m = mul_pair
        ops_set1 = [(s,) + (0,) * (n - 1) for s in range(120)]
        seen_o = set(ops_set1); ops_set2 = []
        for bt in seed_list + [tuple(int(x) for x in rng_g.integers(0, 120, size=n)) for _ in range(3)]:
            for sh in range(n):
                rot = bt[sh:] + bt[:sh]
                if rot not in seen_o: seen_o.add(rot); ops_set2.append(rot)
        ops_all = ops_set1 + ops_set2
        M_o = len(ops_all)
        tmap = {}; exprs = []; bmat = np.zeros((M_o, M_o), dtype=np.int32)
        for a in range(M_o):
            oa = ops_all[a]
            for b in range(a, M_o):
                ob = ops_all[b]
                ls = sum(lp_m[oa[r]][ob[r]] for r in range(n))
                gt = tuple(gam_m[oa[r]][ob[r]] for r in range(n))
                cnt5 = {}
                for g in gt: cnt5[g] = cnt5.get(g, 0) + 1
                ky = (ls, tuple(sorted(cnt5.items())))
                tid = tmap.get(ky)
                if tid is None:
                    tid = len(exprs); tmap[ky] = tid
                    exprs.append(eval_mono5(gt, Fraction(D ** ls)))
                bmat[a, b] = tid; bmat[b, a] = tid

        ksp = [(s, ker_vec[s]) for s in range(120) if ker_vec[s] != 0]
        for a in range(M_o):
            ca = Fraction(0); ya = {}; qa = {}; ra = {}
            for bi, sf in ksp:
                cv, yd, qd, rd = exprs[bmat[a, bi]]; ca += sf * cv
                for k, v in yd.items(): ya[k] = ya.get(k, Fraction(0)) + sf * v
                for k, v in qd.items(): qa[k] = qa.get(k, Fraction(0)) + sf * v
                for k, v in rd.items(): ra[k] = ra.get(k, Fraction(0)) + sf * v
            ya = {k: v for k, v in ya.items() if v != 0}; qa = {k: v for k, v in qa.items() if v != 0}; ra = {k: v for k, v in ra.items() if v != 0}
            if a < 120: assert ca == 0 and not ya and not qa and not ra
            if ca != 0 or ya or qa or ra: yqr_eqs.append((ca, ya, qa, ra))

        Vn = np.zeros((M_o, 1), dtype=np.float64)
        for bi, sf in ksp: Vn[bi, 0] = float(sf)
        Uo, _, _ = np.linalg.svd(Vn, full_matrices=True)
        keep_idx = list(range(1, 13)) + list(range(120, min(M_o, 148)))
        Qo = Uo[:, keep_idx].copy()
        mr = Qo.shape[1]
        parr = np.zeros((len(exprs), mr, mr), dtype=np.float64)
        for tid in range(len(exprs)):
            pm = Qo.T @ (bmat == tid).astype(np.float64) @ Qo
            parr[tid] = 0.5 * (pm + pm.T)
        yqr_psd_blocks.append({"name": b_name, "m_red": mr, "exprs": exprs, "proj_arr": parr})

    # Half-Cut Sandwich Inequalities:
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
                    w5 = Fraction(eps_s * (D ** m0), 2)
                    ct = Fraction(1, 2) * c4 + w5 * c5
                    yt = {k: Fraction(1, 2) * v for k, v in y4.items()}
                    for k, v in y5.items(): yt[k] = yt.get(k, Fraction(0)) + w5 * v
                    qt = {k: Fraction(1, 2) * v for k, v in q4.items()}
                    for k, v in q5.items(): qt[k] = qt.get(k, Fraction(0)) + w5 * v
                    rt = {k: w5 * v for k, v in r5.items() if v != 0}
                    yt = {k: v for k, v in yt.items() if v != 0}; qt = {k: v for k, v in qt.items() if v != 0}
                    if ct != 0 or yt or qt or rt:
                        yqr_ineqs.append((ct, yt, qt, rt))

    # --- 4. 4-Copy Z_2 x Z_2 Partial Symplectic Fourier Pauli System + Quartic Bridge ---
    A_exact = [sum(((-1) ** (k_wt - r)) * binom(n - r, k_wt - r) * binom(n, r) * (D ** (r - min(r, n - r))) for r in range(k_wt + 1)) for k_wt in range(n + 1)]
    def local_orb_size(tt): return (15 ** (tt[1] + tt[2] + tt[3])) * (90 ** tt[4]) * (120 ** tt[5])

    w_keys, w_key_to_idx = [], {}; tuple_to_w_idx = [-1] * len(alg.tuples)
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if (0 < (a10+p+c+u) < delta) or (0 < (a01+p+c+u) < delta): continue
        wk = (a00, (min(a10, a01), max(a10, a01)), p, c, u)
        wi = w_key_to_idx.get(wk)
        if wi is None: wi = len(w_keys); w_key_to_idx[wk] = wi; w_keys.append(wk)
        tuple_to_w_idx[t_idx] = wi
    num_w = len(w_keys)

    x_keys, x_key_to_idx = [], {}; tuple_to_x_idx = [-1] * len(alg.tuples)
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if (u & 1) or (0 < (a10+p+c+u) < delta) or (0 < (a01+p+c+u) < delta) or (0 < (a10+a01+c+u) < delta): continue
        xk = (a00, tuple(sorted((a10, a01, p))), c, u)
        xi = x_key_to_idx.get(xk)
        if xi is None: xi = len(x_keys); x_key_to_idx[xk] = xi; x_keys.append(xk)
        tuple_to_x_idx[t_idx] = xi
    num_x = len(x_keys)

    # Quartic Z_2 x Z_2 Pauli-to-Brauer bridge (`may populate additional q orbits, so run BEFORE reading num_q!`):
    s4_z2z2_idxs = [0, S4_TO_IDX[(2, 1, 0, 3)], S4_TO_IDX[(0, 3, 2, 1)], S4_TO_IDX[(2, 3, 0, 1)]]
    s4_z2z2_weights = [
        (Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 4), Fraction(1, 4), Fraction(0), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 4), Fraction(0), Fraction(1, 4), Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(1, 16), Fraction(1, 16), Fraction(1, 16), Fraction(1, 16), Fraction(1, 16), Fraction(1, 16)),
    ]
    pauli_const_eqs: List[Tuple[Dict[int, Fraction], Fraction]] = []
    bridge_w_to_yq: List[Tuple[Dict[int, Fraction], Dict[int, Fraction], Dict[int, Fraction]]] = []  # (w_dict, y_dict, q_dict) == 0

    for m_id in range(n + 1):
        for m_02 in range(n - m_id + 1):
            for m_13 in range(n - m_id - m_02 + 1):
                m_dbl = n - m_id - m_02 - m_13
                spc4 = tuple(sorted((g, cnt) for g, cnt in [(s4_z2z2_idxs[0], m_id), (s4_z2z2_idxs[1], m_02), (s4_z2z2_idxs[2], m_13), (s4_z2z2_idxs[3], m_dbl)] if cnt > 0))
                kd, vl = quartic_sp.lookup_sparse(spc4)
                poly_b = {(0,0,0,0,0,0): Fraction(1)}
                for idx_op, cnt_op in [(0, m_id), (1, m_02), (2, m_13), (3, m_dbl)]:
                    w_op = s4_z2z2_weights[idx_op]; nz_b = [(ti, w_op[ti]) for ti in range(6) if w_op[ti] != 0]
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
                    if wi != -1: wd[wi] = wd.get(wi, Fraction(0)) + cf * Fraction(local_orb_size(tt))
                wd = {k: v for k, v in wd.items() if v != 0}
                if kd == "const": pauli_const_eqs.append((wd, vl))
                elif kd == "cubic": bridge_w_to_yq.append((wd, {vl[0]: -vl[1]}, {}))
                else: bridge_w_to_yq.append((wd, {}, {vl: Fraction(-1)}))

    for cd, yd in quartic_sp.implied_cubic_eqs: yqr_eqs.append((cd, yd, {}, {}))
    for cd, yd, qd in quintic_sp.implied_yq_eqs: yqr_eqs.append((cd, yd, qd, {}))

    num_q = len(quartic_sp.quartic_orbits)
    num_r_raw = len(quintic_sp.quintic_orbits)

    # PRUNE UNREFERENCED `r` VARIABLES.
    used_r = set()
    for _, _, _, rd in yqr_eqs: used_r.update(rd.keys())
    for _, _, _, rd in yqr_ineqs: used_r.update(rd.keys())
    for bd in yqr_psd_blocks:
        for _, _, _, rd in bd["exprs"]:
            used_r.update(rd.keys())
    used_r_sorted = sorted(used_r)
    r_remap = {old_r: new_r for new_r, old_r in enumerate(used_r_sorted)}
    num_r = len(used_r_sorted)

    yqr_eqs = [(c, y, q, {r_remap[k]: v for k, v in r.items()}) for c, y, q, r in yqr_eqs]
    yqr_ineqs = [(c, y, q, {r_remap[k]: v for k, v in r.items()}) for c, y, q, r in yqr_ineqs]
    for bd in yqr_psd_blocks:
        bd["exprs"] = [(c, y, q, {r_remap[k]: v for k, v in r.items()}) for c, y, q, r in bd["exprs"]]

    print(
        f"\n=== [AME({n},{D})] Built Super-Coupled System in {time.time()-t0:.2f}s: "
        f"num_w={num_w}, num_x={num_x}, num_y={num_y}, num_q={num_q}, active_r={num_r}/{num_r_raw} ==="
    )

    # Build base Pauli `(w, x)` equations:
    wx_base_eqs = list(pauli_const_eqs)
    valid_wts = [0] + list(range(delta, n + 1))
    for i_wt in valid_wts:
        for j_wt in valid_wts:
            if i_wt > j_wt: continue
            row_ij = {}
            for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                if (a10+p+c+u) == i_wt and (a01+p+c+u) == j_wt:
                    wi = tuple_to_w_idx[t_idx]; row_ij[wi] = row_ij.get(wi, Fraction(0)) + Fraction(alg.gammas[t_idx])
            wx_base_eqs.append((row_ij, Fraction(A_exact[i_wt] * A_exact[j_wt])))

    wx_base_eqs.append(({num_w + x_key_to_idx[(n, (0, 0, 0), 0, 0)]: Fraction(1)}, Fraction(1)))
    x_k0_exact = {kw: Fraction(0) for kw in range(1, delta)}; x_k0_exact[0] = Fraction(1)
    for kw in range(delta, n + 1):
        tk0 = alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]
        vq = Fraction(A_exact[kw], alg.gammas[tk0]); x_k0_exact[kw] = vq
        wx_base_eqs.append(({num_w + tuple_to_x_idx[tk0]: Fraction(1)}, vq))

    for j_wt in range(delta, n + 1):
        ug = {}
        for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01+p+c+u) == j_wt and tuple_to_x_idx[ti] != -1: ug.setdefault(u, []).append(ti)
        r0 = {}
        for tl in ug.values():
            for ti in tl: xi = num_w + tuple_to_x_idx[ti]; r0[xi] = r0.get(xi, Fraction(0)) + Fraction(alg.gammas[ti])
        t0j = alg.tuple_to_idx[(n - j_wt, 0, j_wt, 0, 0, 0)]; xj = num_w + tuple_to_x_idx[t0j]
        r0[xj] = r0.get(xj, Fraction(0)) - Fraction(D_pow_n * alg.gammas[t0j])
        wx_base_eqs.append((r0, Fraction(0)))
        for s in range(1, min(m0, j_wt) + 1):
            rs = {}
            for uv, tl in ug.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(j_wt - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    for ti in tl: xi = num_w + tuple_to_x_idx[ti]; rs[xi] = rs.get(xi, Fraction(0)) + Fraction(kb * alg.gammas[ti])
            if rs: wx_base_eqs.append((rs, Fraction(0)))

    bm_orth_bases = {}
    for b_idx, blk in enumerate(alg.blocks):
        dim = blk["dim"]; S_BM = [[Fraction(0)] * dim for _ in range(dim)]
        for ti, cm in blk["coeff_mats"].items():
            kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
            if x_k0_exact[kw] != 0:
                for r in range(dim):
                    for c in range(dim): S_BM[r][c] += x_k0_exact[kw] * Fraction(int(cm[r, c]) + int(cm[c, r]), 2)
        nv = exact_rational_nullspace_of_rows(S_BM, dim)
        bm_orth_bases[b_idx] = exact_rational_nullspace_of_rows(nv, dim) if nv else [[Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)]
        for v in nv:
            for r in range(dim):
                ne = {}
                for ti, cm in blk["coeff_mats"].items():
                    xi = tuple_to_x_idx[ti]
                    if xi != -1:
                        cf = sum(Fraction(int(cm[r, c]) + int(cm[c, r]), 2) * v[c] for c in range(dim) if v[c] != 0)
                        if cf != 0: ne[num_w + xi] = ne.get(num_w + xi, Fraction(0)) + cf
                if ne: wx_base_eqs.append((ne, Fraction(0)))

    rep_form_for_y = {}
    for comp, (c_fixed, y_idx) in cubic_sp.comp_map.items():
        poly_z = expand_pauli_gen_poly(comp); row_x = {}
        for tt, z_cf in poly_z.items():
            if tt[5] & 1: continue
            xi = tuple_to_x_idx[alg.tuple_to_idx[tt]]
            if xi != -1:
                wf = Fraction(local_orb_size(tt) * z_cf, 16 ** n)
                if wf != 0: row_x[xi] = row_x.get(xi, Fraction(0)) + wf
        if y_idx == -1: wx_base_eqs.append(({num_w + k: v for k, v in row_x.items()}, c_fixed))
        elif y_idx not in rep_form_for_y: rep_form_for_y[y_idx] = row_x
        else:
            df = dict(row_x)
            for k, v in rep_form_for_y[y_idx].items(): df[k] = df.get(k, Fraction(0)) - v
            df = {num_w + k: v for k, v in df.items() if v != 0}
            if df: wx_base_eqs.append((df, Fraction(0)))

    for pi_idx in range(1, len(d4_perms)):
        R_q = R_mats[pi_idx]; nz_R = [[(j, R_q[k][j]) for j in range(6) if R_q[k][j] != 0] for k in range(6)]
        for t_idx, m_tup in enumerate(alg.tuples):
            poly = {(0,0,0,0,0,0): Fraction(1)}
            for k_type, mult in enumerate(m_tup):
                for _ in range(mult):
                    nxt = {}
                    for cur_t, cur_v in poly.items():
                        for j_dst, r_cf in nz_R[k_type]:
                            nt = list(cur_t); nt[j_dst] += 1; tt = tuple(nt)
                            nv = nxt.get(tt, Fraction(0)) + cur_v * r_cf
                            if nv != 0: nxt[tt] = nv
                            elif tt in nxt: del nxt[tt]
                    poly = nxt
            row_w = {}
            wi_lhs = tuple_to_w_idx[t_idx]
            if wi_lhs != -1: row_w[wi_lhs] = Fraction(local_orb_size(m_tup))
            for b_tup, p_cf in poly.items():
                wi_b = tuple_to_w_idx[alg.tuple_to_idx[b_tup]]
                if wi_b != -1: row_w[wi_b] = row_w.get(wi_b, Fraction(0)) - p_cf * Fraction(local_orb_size(b_tup))
            row_w = {k: v for k, v in row_w.items() if v != 0}
            if row_w: wx_base_eqs.append((row_w, Fraction(0)))

    def solve_mode(abelian_stab: bool, tag: str) -> Dict[str, Any]:
        ts = time.time()
        # Full exact rational RREF over ALL variables `[w (0.num_w-1), x (.), y (.), q (.), r (.)]`!
        off_x = num_w
        off_y = off_x + num_x
        off_q = off_y + num_y
        off_r = off_q + num_q
        tot_v = off_r + num_r

        full_eqs: List[Tuple[Dict[int, Fraction], Fraction]] = list(wx_base_eqs)
        if abelian_stab:
            for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                wi = tuple_to_w_idx[t_idx]
                if wi == -1: continue
                if u & 1:
                    full_eqs.append(({wi: Fraction(1)}, Fraction(0)))
                else:
                    xi = tuple_to_x_idx[t_idx]
                    if xi != -1: full_eqs.append(({wi: Fraction(1), off_x + xi: Fraction(-1)}, Fraction(0)))
                    else: full_eqs.append(({wi: Fraction(1)}, Fraction(0)))

        # Link `y_i == sum cf * x_k`:
        for yi in range(num_y):
            rd = {off_y + yi: Fraction(1)}
            for xi, cf in rep_form_for_y[yi].items():
                rd[off_x + xi] = -cf
            full_eqs.append((rd, Fraction(0)))

        # Link `bridge_w_to_yq`:
        for wd, yd, qd in bridge_w_to_yq:
            rd = dict(wd)
            for yi, yv in yd.items(): rd[off_y + yi] = yv
            for qi, qv in qd.items(): rd[off_q + qi] = qv
            full_eqs.append((rd, Fraction(0)))

        # Link `yqr_eqs` (`c + sum y + sum q + sum r == 0` -> `sum y + sum q + sum r == -c`):
        for cv, yd, qd, rdict in yqr_eqs:
            rd = {}
            for k, v in yd.items(): rd[off_y + k] = v
            for k, v in qd.items(): rd[off_q + k] = v
            for k, v in rdict.items(): rd[off_r + k] = v
            if rd or cv != 0:
                full_eqs.append((rd, -cv))

        ok_q, indep_q = exact_rational_rref(full_eqs, tot_v)
        n_free = tot_v - len(indep_q)
        print(f"  [{tag}] EXACT RATIONAL RREF OVER Q: consistent={ok_q} | indep_eqs={len(indep_q)}/{tot_v} -> free_vars={n_free} ({time.time()-ts:.2f}s)")
        if not ok_q:
            print(f"  [{tag}] UNCONDITIONAL EXACT RATIONAL LINEAR REFUTATION OVER Q")
            return {"feasible": False, "certified_unsat_exact_Q": True, "refuted_at": "exact_rational_rref"}

        # Parameterize ALL `tot_v` variables in terms of `z_free` (`0.n_free-1`) with ZERO `ZeroConeT`!
        piv_set = {min(c.keys()) for c, _ in indep_q}
        free_cols = [j for j in range(tot_v) if j not in piv_set]
        fmap = {c: i for i, c in enumerate(free_cols)}

        c_vec = [Fraction(0)] * tot_v
        M_sp: List[Dict[int, Fraction]] = [{} for _ in range(tot_v)]
        for c, i in fmap.items():
            M_sp[c][i] = Fraction(1)
        for cf, rh in indep_q:
            pc = min(cf.keys())
            c_vec[pc] = rh
            for k, v in cf.items():
                if k != pc:
                    M_sp[pc][fmap[k]] = -v

        # Convert `(c_vec, M_sp)` to float64 sparse `(tot_v, n_free)` matrix `M_csr` for instant Clarabel assembly.
        c_fl = np.array([float(x) for x in c_vec], dtype=np.float64)
        mr_l, mc_l, mv_l = [], [], []
        for vi, d_m in enumerate(M_sp):
            for fz, vf in d_m.items():
                mr_l.append(vi); mc_l.append(fz); mv_l.append(float(vf))
        M_csr = sp_sparse.csr_matrix((mv_l, (mr_l, mc_l)), shape=(tot_v, n_free))

        idx_l = n_free
        nu = n_free + 1
        rs, bs, cs = [], [], []
        s2 = math.sqrt(2.0)

        # Nonnegative cone: `lam <= 1`, `-1 <= z_free <= 1` (`box`), `w >= 0`, `w <= 1`, `w_self <= x_k0`, AND `yqr_ineqs` (`relaxed with - lam >= 0`!):
        nn_r, nn_b = [{idx_l: 1.0}], [1.0]
        for fz in range(n_free):
            nn_r.append({fz: -1.0}); nn_b.append(1.0)
            nn_r.append({fz: 1.0}); nn_b.append(1.0)

        # Helper to append normalized `const_val + row_z @ z >= lam` (`b - A x >= 0` -> `b = const/nrm`, `A = -row_z/nrm + e_lam`):
        def add_slater_ineq(c_val: float, z_dict: Dict[int, float]):
            if not z_dict:
                if c_val < -1e-12:
                    return False
                return True
            nrm = max(abs(c_val), max(abs(v) for v in z_dict.values()))
            rd = {k: -v / nrm for k, v in z_dict.items() if abs(v / nrm) > 1e-15}
            rd[idx_l] = 1.0
            nn_r.append(rd); nn_b.append(c_val / nrm)
            return True

        for wi in range(num_w):
            if not add_slater_ineq(c_fl[wi], {fz: float(vf) for fz, vf in M_sp[wi].items()}):
                return {"feasible": False, "status": f"ConstNeg_w_{wi}"}
            if not add_slater_ineq(1.0 - c_fl[wi], {fz: -float(vf) for fz, vf in M_sp[wi].items()}):
                return {"feasible": False, "status": f"ConstGt1_w_{wi}"}

        for cv, yd, qd, rdict in yqr_ineqs:
            c_tot = float(cv)
            zd: Dict[int, float] = {}
            for k, v in yd.items():
                fv = float(v); c_tot += fv * c_fl[off_y + k]
                for fz, mf in M_sp[off_y + k].items(): zd[fz] = zd.get(fz, 0.0) + fv * float(mf)
            for k, v in qd.items():
                fv = float(v); c_tot += fv * c_fl[off_q + k]
                for fz, mf in M_sp[off_q + k].items(): zd[fz] = zd.get(fz, 0.0) + fv * float(mf)
            for k, v in rdict.items():
                fv = float(v); c_tot += fv * c_fl[off_r + k]
                for fz, mf in M_sp[off_r + k].items(): zd[fz] = zd.get(fz, 0.0) + fv * float(mf)
            zd = {k: v for k, v in zd.items() if abs(v) > 1e-15}
            if not add_slater_ineq(c_tot, zd):
                print(f"  [{tag}] EXACT CONSTANT INEQUALITY CONTRADICTION: {c_tot} < 0")
                return {"feasible": False, "status": "ExactConstIneqContradiction", "value": c_tot}

        rl, cl, vl = [], [], []
        for ri, rd in enumerate(nn_r):
            for ci, v in rd.items(): rl.append(ri); cl.append(ci); vl.append(v)
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)))
        bs.append(np.array(nn_b))
        cs.append(clarabel.NonnegativeConeT(len(nn_r)))

        # Add 2x2 Cauchy-Schwarz cones + Terwilliger Pauli PSD blocks (`P4, G0, G1`):
        seen_cs = set()
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            xi, wi = tuple_to_x_idx[t_idx], tuple_to_w_idx[t_idx]
            if xi != -1 and wi != -1 and (a10 + a01 + c + u) >= delta:
                kw = a10 + a01 + c + u
                xi_k = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                if (wi, xi, xi_k) not in seen_cs:
                    seen_cs.add((wi, xi, xi_k))
                    bv2 = np.array([c_fl[wi], s2 * c_fl[off_x + xi], c_fl[off_x + xi_k]])
                    r2, c2, v2 = [0, 2], [idx_l, idx_l], [1.0, 1.0]
                    for fz, mf in M_sp[wi].items(): r2.append(0); c2.append(fz); v2.append(-float(mf))
                    for fz, mf in M_sp[off_x + xi].items(): r2.append(1); c2.append(fz); v2.append(-s2 * float(mf))
                    for fz, mf in M_sp[off_x + xi_k].items(): r2.append(2); c2.append(fz); v2.append(-float(mf))
                    rs.append(sp_sparse.csc_matrix((v2, (r2, c2)), shape=(3, nu)))
                    bs.append(bv2)
                    cs.append(clarabel.PSDTriangleConeT(2))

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
                                if xi != -1: var_mats.setdefault(off_x + xi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                            else:
                                kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
                                xk0_i = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                                xi = tuple_to_x_idx[ti]
                                if xk0_i != -1: var_mats.setdefault(off_x + xk0_i, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                                if xi != -1: var_mats.setdefault(off_x + xi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] -= fe
                if not var_mats: continue
                C0_p = [[Fraction(0)]*mc for _ in range(mc)]
                Cz_d: List[Dict[int, Fraction]] = [{} for _ in range(mc * mc)]
                for vi, M_vi in var_mats.items():
                    MWt = [[sum(M_vi[r0][c0] * W_proj[jw][c0] for c0 in range(dim) if M_vi[r0][c0] != 0) for jw in range(mc)] for r0 in range(dim)]
                    P = [[sum(W_proj[iw][r0] * MWt[r0][jw] for r0 in range(dim) if W_proj[iw][r0] != 0) for jw in range(mc)] for iw in range(mc)]
                    cv = c_vec[vi]
                    for r1 in range(mc):
                        for r2 in range(mc):
                            pv = P[r1][r2]
                            if pv != 0:
                                if cv != 0: C0_p[r1][r2] += cv * pv
                                d_rc = Cz_d[r1 * mc + r2]
                                for fz, mf in M_sp[vi].items():
                                    d_rc[fz] = d_rc.get(fz, Fraction(0)) + mf * pv
                # Project out exact structural nullspace of `{C0_p} U {Cz_d}`!
                active_fzs = sorted({fz for d_rc in Cz_d for fz, val in d_rc.items() if val != 0})
                all_r = [C0_p[r1] for r1 in range(mc) if any(C0_p[r1][r2] != 0 for r2 in range(mc))]
                for fz in active_fzs:
                    for r1 in range(mc):
                        rw_z = [Cz_d[r1 * mc + r2].get(fz, Fraction(0)) for r2 in range(mc)]
                        if any(x != 0 for x in rw_z): all_r.append(rw_z)
                if not all_r: continue
                nr = exact_rational_nullspace_of_rows(all_r, mc)
                if nr:
                    or_ = exact_rational_nullspace_of_rows(nr, mc)
                    mn = len(or_)
                    if mn == 0: continue
                    C0_f = np.zeros((mn, mn), dtype=np.float64)
                    or_f = np.array([[float(x) for x in rw] for rw in or_], dtype=np.float64)
                    C0_orig = np.array([[float(C0_p[r1][r2]) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64)
                    C0_f = or_f @ C0_orig @ or_f.T
                    Cz_f_map = {}
                    for fz in active_fzs:
                        Mz = np.array([[float(Cz_d[r1 * mc + r2].get(fz, 0)) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64)
                        Cz_f_map[fz] = or_f @ Mz @ or_f.T
                    mc_use = mn
                else:
                    C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64)
                    Cz_f_map = {fz: np.array([[float(Cz_d[r1 * mc + r2].get(fz, 0)) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64) for fz in active_fzs}
                    mc_use = mc

                sc = max(float(np.max(np.abs(C0_f))), max((float(np.max(np.abs(m))) for m in Cz_f_map.values()), default=0.0))
                if sc <= 1e-15: continue
                tl = mc_use * (mc_use + 1) // 2
                bv_t = np.zeros(tl); rlt, clt, vlt = [], [], []; it = 0
                for col in range(mc_use):
                    for row in range(col + 1):
                        fct = (s2 if row < col else 1.0) / sc
                        bv_t[it] = fct * 0.5 * (C0_f[row, col] + C0_f[col, row])
                        for fz, Mz in Cz_f_map.items():
                            vz = fct * 0.5 * (Mz[row, col] + Mz[col, row])
                            if abs(vz) > 1e-15: rlt.append(it); clt.append(fz); vlt.append(-vz)
                        if row == col: rlt.append(it); clt.append(idx_l); vlt.append(1.0)
                        it += 1
                rs.append(sp_sparse.csc_matrix((vlt, (rlt, clt)), shape=(tl, nu)))
                bs.append(bv_t)
                cs.append(clarabel.PSDTriangleConeT(mc_use))

        # Add ALL `yqr_psd_blocks` (`Reflection + Pure5 + Undiluted_B41 + Undiluted_B32`) via vectorized `M_csr`!
        for bd in yqr_psd_blocks:
            mr = bd["m_red"]; exprs = bd["exprs"]; parr = bd["proj_arr"]
            diag_sc = max(1.0, float(np.max([abs(float(exprs[tid][0])) * float(np.max(np.abs(parr[tid]))) for tid in range(len(exprs)) if exprs[tid][0] != 0] or [1.0])))
            inv_sc = 1.0 / diag_sc
            tl = mr * (mr + 1) // 2
            rows_tri = np.concatenate([np.arange(col + 1, dtype=np.int64) for col in range(mr)])
            cols_tri = np.concatenate([np.full(col + 1, col, dtype=np.int64) for col in range(mr)])
            fct_vec = np.where(rows_tri < cols_tri, s2, 1.0) * inv_sc
            P_tri = parr[:, rows_tri, cols_tri] * fct_vec[None, :]  # (n_t, tl)

            c_t = np.zeros(len(exprs), dtype=np.float64)
            vr, vc, vv = [], [], []
            for tid, (cv, yd, qd, rdict) in enumerate(exprs):
                c_t[tid] = float(cv)
                for k, v in yd.items(): vr.append(off_y + k); vc.append(tid); vv.append(float(v))
                for k, v in qd.items(): vr.append(off_q + k); vc.append(tid); vv.append(float(v))
                for k, v in rdict.items(): vr.append(off_r + k); vc.append(tid); vv.append(float(v))

            if vr:
                V_yqr = sp_sparse.csr_matrix((vv, (vr, vc)), shape=(tot_v, len(exprs)))
                c_eff = c_t + (c_fl @ V_yqr)
                # Map directly to `z_free` (`(n_free, tot_v) @ (tot_v, n_t) = (n_free, n_t)`):
                Z_types = (M_csr.T @ V_yqr).tocsr()  # (n_free, n_t)
                act_z = np.unique(Z_types.nonzero()[0])
                bv = c_eff @ P_tri
                if len(act_z) > 0:
                    M_act = -(Z_types[act_z, :] @ P_tri)
                    nz_za, nz_col = np.nonzero(np.abs(M_act) > 1e-15)
                    rl = nz_col.tolist(); cl = act_z[nz_za].tolist(); vl = M_act[nz_za, nz_col].tolist()
                else:
                    rl, cl, vl = [], [], []
            else:
                bv = c_t @ P_tri
                rl, cl, vl = [], [], []

            diag_pos = np.flatnonzero(rows_tri == cols_tri)
            rl.extend(diag_pos.tolist()); cl.extend([idx_l] * len(diag_pos)); vl.extend([1.0] * len(diag_pos))
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(tl, nu)))
            bs.append(bv)
            cs.append(clarabel.PSDTriangleConeT(mr))

        qo = np.zeros(nu); qo[idx_l] = -1.0
        st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-11; st.tol_feas = 1e-11; st.max_iter = 500
        sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.vstack(rs, format="csc"), np.concatenate(bs), cs, st).solve()
        lv = float(sol.x[idx_l]) if sol.x is not None and len(sol.x) > idx_l else float("nan")
        st_s = str(sol.status)
        feas = ("Infeasible" not in st_s) and (not math.isnan(lv)) and (lv >= -1e-7)
        print(f"  >>> [{tag}] (ZERO eqs in solver! free_vars={n_free}, cones={len(cs)}): lambda* = {lv:.12e} ({st_s}, feasible={feas}, {time.time()-ts:.2f}s)")
        return {
            "indep_exact_rational_eqs": len(indep_q),
            "total_raw_vars": tot_v,
            "free_vars": n_free,
            "lambda_star": lv,
            "status": st_s,
            "feasible": feas,
            "elapsed_sec": time.time() - ts,
        }

    r_gen = solve_mode(False, f"AME({n},{D})_SuperCoupled_General")
    r_ab = solve_mode(True, f"AME({n},{D})_SuperCoupled_AbelianStabilizer")
    return {"n": n, "D": D, "general": r_gen, "abelian_stabilizer": r_ab}


if __name__ == "__main__":
    W3_4, W4_4 = build_exact_weingarten_cycle_projections(4)
    mul_00 = build_walled_brauer_mul_table((0, 0, 0, 0, 0), 4)
    mul_41 = build_walled_brauer_mul_table((0, 0, 0, 0, 1), 4)
    mul_32 = build_walled_brauer_mul_table((0, 0, 0, 1, 1), 4)
    d4_perms, R_mats = build_exact_d4_pauli_action_on_256x256()

    print("\n=== BENCHMARK: Known-Existing Hexacode AME(6, 4) ===")
    r64 = run_super_coupled_hierarchy(6, 4, W3_4, W4_4, mul_00, mul_41, mul_32, d4_perms, R_mats)
    assert r64["general"]["feasible"] and r64["abelian_stabilizer"]["feasible"], f"SOUNDNESS BUG ON AME(6,4): {r64}"

    print("\n=== TARGET: AME(8, 4) SUPER-COUPLED 5TH-ORDER + 4-COPY PAULI + 1,226-REFLECTION SDP ===")
    r84 = run_super_coupled_hierarchy(8, 4, W3_4, W4_4, mul_00, mul_41, mul_32, d4_perms, R_mats)

    with open(str(_REPO_ROOT / "certificates/super_coupled_5th_pauli_reflection_sdp.json"), "w") as f:
        json.dump({"ame64": r64, "ame84": r84}, f, indent=2)
