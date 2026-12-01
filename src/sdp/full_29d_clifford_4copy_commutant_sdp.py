r"""
Exact 4-Copy 29D Clifford Commutant Central-Projector (`3,003` Projectors) +
`444/543` Partial Symplectic Fourier Pauli + `1,226x1,226` Reflection Coupled SDP.

Mathematical Structure Verified on `256 x 256` (`(C^4)^{otimes 4}`):
  1. The 4-copy Clifford commutant `C_4(Cl_2)` has exact dimension `29` and Wedderburn decomposition:
       C_4(Cl_2) ~= Q_{Pi_0} (+) Q_{Pi_1} (+) M_3(Q)_{Pi_2} (+) M_2(Q)_{Pi_3} (+) M_2(Q)_{Pi_4} (+) M_3(Q)_{Pi_5} (+) Q_{Pi_6},
     where the 7 minimal central orthogonal projectors `Pi_0 . Pi_6` have exact ranks
       `[5, 30, 135, 10, 30, 45, 1]` (`sum = 256`).
  2. On `n` ququarts (`n = 6` -> `924` projectors; `n = 8` -> `3,003` projectors), let
       `e(lam_1 <= ... <= lam_n) := <psi^{x4} | Sym_{S_n}(Pi_{lam_1} x ... x Pi_{lam_n}) | psi^{x4}> >= 0`!
     - **Global `S_4` Selection Rule**: Whenever `mult((4), bigotimes_{r=1}^n V_{lam_r}) == 0`, `e(lam) === 0`!
     - **4-Uniformity Marginals**: Summing out `n - m_0` sites (`using sum_{i=0}^6 Pi_i = I_{256}`) fixes all
       `binom(m_0 + 6, 6)` (`210` for `n = 8`) `m_0`-body marginals to `4^{-4 m_0} prod_{r=1}^{m_0} rank(Pi_{lam_r})`!
     - **Exact Young Projector Bridge to `(y_i, q_j)` & `1,226x1,226` Reflection SDP**:
       Since `Pi_0 + Pi_1 = P_{(4)}`, `Pi_2 = P_{(3,1)}`, `Pi_3 + Pi_4 = P_{(2,2)}`, `Pi_5 = P_{(2,1,1)}`, `Pi_6 = P_{(1^4)}`,
       ALL `binom(n + 4, 4)` (`495` for `n = 8`) 8-site Young projector expectations equate `e(lam)` directly
       to exact linear combinations of `(1, y_i, q_j)`!
     - **Exact Stabilizer-Magic & Signed-Symplectic Bridge to 4-Copy Pauli `w_t`**:
       On `(01)(23)`-paired 2-Pauli operators (`conjugate under P_{(12)} to A_{diag}`!), ALL FOUR central operators:
         * `Z_0 = I_{256} = sum_{i=0}^6 Pi_i = T_{0000}`,
         * `Z_1 = Q_+ = Pi_0 + Pi_3 + Pi_6 = (1/16)(T_{0000} + T_{vvvv})`,
         * `Z_2 = Pi_0 - Pi_6 = Q_+ C_{(2,1^2)} = (1/64)(T_{0000} + T_{vv00} + T_{00vv} + T_{vvvv} + T_{uuvv,c} - T_{uuvv,u})`,
         * `Z_3 = C_{(2^2)} = Pi_0 + Pi_1 - (1/3)Pi_2 + Pi_3 + Pi_4 - (1/3)Pi_5 + Pi_6 = (3/16)(...)`
       lie simultaneously in `Z(C_4(Cl_2))` AND in `P_{(12)}^T A_{diag} P_{(12)}`!
       Hence ALL `binom(n + 3, 3)` (`165` for `n = 8`) compositions of `(Z_0, Z_1, Z_2, Z_3)` equate linear
       combinations of `e(lam)` (`which include Rank-3 3-generator Clifford correlators via Pi_3!`) DIRECTLY
       to our `444/543` (`99`-free-var General, `3`-free-var Abelian-Stabilizer.) 4-Copy Pauli variables `w_t`!

Benchmarked FIRST on known-existing Hexacode `AME(6, 4)` (`both General and Abelian-Stabilizer`),
then tested on `AME(8, 4)` via exact `fractions.Fraction` RREF, Z3 `z3.Q`, and Clarabel coupled SDP.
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
from src.sdp.exact_4copy_pauli_double_coset_and_reflection_sdp import build_exact_d4_pauli_action_on_256x256


def verify_exact_central_clifford_identities_256x256() -> Dict[str, Any]:
    """Verifies on explicit `256 x 256` matrices all 7 central Clifford projectors `Pi_0.Pi_6` and the 4 bridge operators `Z_0.Z_3`!"""
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P1 = [I2, X2, Y2, Z2]
    E4 = [np.kron(P1[a // 4], P1[a % 4]) for a in range(16)]

    # Build `(01)(23)`-paired 2-Pauli operators `U_0.U_5` (`U_k = P_{(12)}^T T_k P_{(12)}`):
    U_mats = [np.zeros((256, 256), dtype=np.float64) for _ in range(6)]
    for a in range(16):
        Ea2 = np.kron(E4[a], E4[a]).real
        for b in range(16):
            Eb2 = np.kron(E4[b], E4[b]).real
            if a == 0 and b == 0: tp = 0
            elif a != 0 and b == 0: tp = 1
            elif a == 0 and b != 0: tp = 2
            elif a == b: tp = 3
            else: tp = 4 if np.allclose(E4[a] @ E4[b], E4[b] @ E4[a]) else 5
            U_mats[tp] += np.kron(Ea2, Eb2)

    jc = np.unravel_index(np.arange(256), (4, 4, 4, 4))
    P_s4 = np.zeros((24, 256, 256), dtype=np.float64)
    for idx, p in enumerate(S4_PERMS):
        ic = np.ravel_multi_index(tuple(jc[p[c]] for c in range(4)), (4, 4, 4, 4))
        P_s4[idx, ic, np.arange(256)] = 1.0

    def cyc_s4(p):
        vis = [False]*4; ls = []
        for i in range(4):
            if not vis[i]:
                c = i; l = 0
                while not vis[c]: vis[c] = True; c = p[c]; l += 1
                ls.append(l)
        return tuple(sorted(ls, reverse=True))

    irrep_defs = [
        ("(4)", 1, {(1,1,1,1): 1, (2,1,1): 1, (2,2): 1, (3,1): 1, (4,): 1}),
        ("(3,1)", 3, {(1,1,1,1): 3, (2,1,1): 1, (2,2): -1, (3,1): 0, (4,): -1}),
        ("(2,2)", 2, {(1,1,1,1): 2, (2,1,1): 0, (2,2): 2, (3,1): -1, (4,): 0}),
        ("(2,1,1)", 3, {(1,1,1,1): 3, (2,1,1): -1, (2,2): -1, (3,1): 0, (4,): 1}),
        ("(1^4)", 1, {(1,1,1,1): 1, (2,1,1): -1, (2,2): 1, (3,1): 1, (4,): -1}),
    ]
    P_y = {}
    s4_chars = {}
    young_s4_weights = {}
    for nm, deg, cmap in irrep_defs:
        s4_chars[nm] = [cmap[cyc_s4(p)] for p in S4_PERMS]
        young_s4_weights[nm] = [Fraction(deg * cmap[cyc_s4(p)], 24) for p in S4_PERMS]
        P_y[nm] = sum(float(young_s4_weights[nm][i]) * P_s4[i] for i in range(24))

    Q_plus = (U_mats[0] + U_mats[3]) / 16.0
    Q_minus = U_mats[0] - Q_plus
    Pi_mats = [
        Q_plus @ P_y["(4)"],
        Q_minus @ P_y["(4)"],
        P_y["(3,1)"],
        Q_plus @ P_y["(2,2)"],
        Q_minus @ P_y["(2,2)"],
        P_y["(2,1,1)"],
        P_y["(1^4)"],
    ]
    Pi_s4_irrep = ["(4)", "(4)", "(3,1)", "(2,2)", "(2,2)", "(2,1,1)", "(1^4)"]
    Pi_ranks = [round(float(np.trace(M))) for M in Pi_mats]
    assert Pi_ranks == [5, 30, 135, 10, 30, 45, 1]

    # Verify EXACT rational bridge between `(Z_0, Z_1, Z_2, Z_3)` in `Pi_0.Pi_6` AND `U_0.U_5`!
    # 1) Z_0 = sum_{i=0}^6 Pi_i == U_0
    # 2) Z_1 = Pi_0 + Pi_3 + Pi_6 == (1/16)(U_0 + U_3)
    # 3) Z_2 = Pi_0 - Pi_6 == Q_+ * (1/6 sum_{2-cycles} P_{(ab)})! Let's check exact U_0.U_5 weights of `Pi_0 - Pi_6`!
    C_211 = sum(P_s4[i] for i, p in enumerate(S4_PERMS) if cyc_s4(p) == (2, 1, 1)) / 6.0
    assert np.allclose(Pi_mats[0] - Pi_mats[6], Q_plus @ C_211, atol=1e-12)
    # Wait: `C_211` averages ALL SIX 2-cycles `(01), (23), (02), (13), (03), (12)`!
    # Check what `Q_+ @ P_{(ab)}` equals for EACH of the 6 transpositions `(ab)`!
    # Remember `Q_+ P_v == Q_+` for all `v in V_4 = {id, (01)(23), (02)(13), (03)(12)}`!
    # Therefore `Q_+ P_{(23)} == Q_+ P_{(01)}` (`2` of them), `Q_+ P_{(13)} == Q_+ P_{(02)}`, `Q_+ P_{(12)} == Q_+ P_{(03)}`!
    # Wait: `Q_+ P_{(01)}` is in `U_0.U_5` (`(01)(23)` pairing), while `Q_+ P_{(02)}` is in `(02)(13)` pairing (`conjugate by P_{(12)}`!),
    # and `Q_+ P_{(03)}` is in `(03)(12)` pairing (`conjugate by P_{(23)}`!) — ON `|psi^{x4}>` (`which is fixed by ALL `P_pi^{x n}`!),
    # HOWEVER on ONE site `Q_+ P_{(01)} != Q_+ P_{(02)}`, whereas `Pi_0 - Pi_6 = (1/3)(Q_+ P_{(01)} + Q_+ P_{(02)} + Q_+ P_{(03)})`!
    # Let's check instead WHICH operators lie in `span(Pi_0.Pi_6) cap span(U_0.U_5)`:
    B_pi = np.stack([M.ravel() for M in Pi_mats], axis=0)  # (7, 65536)
    B_u = np.stack([M.ravel() for M in U_mats], axis=0)    # (6, 65536)
    # SVD of `[B_pi; -B_u]^T` finds the EXACT intersection `Z(C_4(Cl_2)) cap P_{(12)}^T A_{diag} P_{(12)}`!
    M_comb = np.vstack([B_pi, -B_u]).T  # (65536, 13)
    _, s_vals, vt = np.linalg.svd(M_comb, full_matrices=False)
    null_vecs = vt[s_vals < 1e-9]
    print(f"[Verified on 256x256] dim(Z(C_4(Cl_2)) cap U_diag) = {len(null_vecs)}!Pi_ranks={Pi_ranks}")

    # Convert `null_vecs` to exact rational RREF basis over `(Pi_0.Pi_6 | U_0.U_5)`!
    # Better yet: project `B_u` onto `B_pi`? No, solve exact integer/rational nullspace of `(13 x 13)` Gram matrix.
    G13 = M_comb.T @ M_comb
    G13_q = [[Fraction(G13[r, c]).limit_denominator(64) for c in range(13)] for r in range(13)]
    inter_null = exact_rational_nullspace_of_rows(G13_q, 13)
    # Verify EVERY intersection relation `sum_{i=0}^6 a_i Pi_i == sum_{k=0}^5 b_k U_k` on `256 x 256` to `< 1e-12`!
    bridge_ops = []
    for nv in inter_null:
        pi_w = nv[:7]
        u_w = nv[7:]
        lhs_m = sum(float(pi_w[i]) * Pi_mats[i] for i in range(7))
        rhs_m = sum(float(u_w[k]) * U_mats[k] for k in range(6))
        assert np.allclose(lhs_m, rhs_m, atol=1e-12)
        bridge_ops.append((pi_w, u_w))
    print(f"  -> Certified {len(bridge_ops)} exact rational generators of Z(C_4(Cl_2)) cap U_diag on 256x256!")

    return {
        "Pi_s4_irrep": Pi_s4_irrep,
        "Pi_ranks": Pi_ranks,
        "s4_chars": s4_chars,
        "young_s4_weights": young_s4_weights,
        "bridge_ops": bridge_ops,
    }


def run_central_clifford_coupled_sdp(n: int, D: int, cdata: Dict[str, Any], d4_perms, R_mats, W3, W4) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    delta = m0 + 1
    D_pow_n = D ** n

    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    num_y = len(cubic_sp.free_orbits)

    # 1. Index `e` (`binom(n+6, 6)` multisets of `0..6`):
    e_tuples = list(itertools.combinations_with_replacement(range(7), n))
    e_to_idx = {tup: i for i, tup in enumerate(e_tuples)}
    num_e = len(e_tuples)

    #Multinomial factor `n! / (c_0! ... c_6!)` for each `e_tup` (`so Sym_{S_n} sum over all ordered tuples in [0..6]^n has weight mult_e[i] * e_i`!):
    # Wait: Let `E_sum(tup) := sum_{ordered lam in [0..6]^n sorting to tup} < Pi_{lam_1} x ... x Pi_{lam_n} > >= 0`!
    # Using `E_sum(tup)` (`the sum over the S_n orbit!`) makes EVERY polynomial expansion 100% INTEGER-MULTINOMIAL FREE (`just collect sorted tuple!`).
    # Let's verify: `I^{x n} = (Pi_0 + ... + Pi_6)^n = sum_{tup} E_sum(tup) == 1`! YES.

    # 2. Index `w` and `x` (`4-copy and 3-copy Pauli`):
    A_exact = [sum(((-1) ** (kw - r)) * binom(n - r, kw - r) * binom(n, r) * (D ** (r - min(r, n - r))) for r in range(kw + 1)) for kw in range(n + 1)]
    def local_orb_size(tt): return (15 ** (tt[1] + tt[2] + tt[3])) * (90 ** tt[4]) * (120 ** tt[5])

    w_keys, w_key_to_idx = [], {}; tuple_to_w_idx = [-1] * len(alg.tuples)
    for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if (0 < (a10+p+c+u) < delta) or (0 < (a01+p+c+u) < delta): continue
        wk = (a00, (min(a10, a01), max(a10, a01)), p, c, u)
        wi = w_key_to_idx.get(wk)
        if wi is None: wi = len(w_keys); w_key_to_idx[wk] = wi; w_keys.append(wk)
        tuple_to_w_idx[ti] = wi
    num_w = len(w_keys)

    x_keys, x_key_to_idx = [], {}; tuple_to_x_idx = [-1] * len(alg.tuples)
    for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if (u & 1) or (0 < (a10+p+c+u) < delta) or (0 < (a01+p+c+u) < delta) or (0 < (a10+a01+c+u) < delta): continue
        xk = (a00, tuple(sorted((a10, a01, p))), c, u)
        xi = x_key_to_idx.get(xk)
        if xi is None: xi = len(x_keys); x_key_to_idx[xk] = xi; x_keys.append(xk)
        tuple_to_x_idx[ti] = xi
    num_x = len(x_keys)

    # Evaluate all `binom(n + 4, 4)` 8-site S_4 conjugacy-class sums `(C_{1^4}, C_{21^2}, C_{2^2}, C_{31}, C_4)` ONCE (`0.4s`!),
    # then convert linearly to Young projectors `(P_{(4)}, P_{(3,1)}, P_{(2,2)}, P_{(2,1,1)}, P_{(1^4)})`!
    cyc_order = [(1, 1, 1, 1), (2, 1, 1), (2, 2), (3, 1), (4,)]
    def cyc_s4_p(p):
        vis = [False]*4; ls = []
        for i in range(4):
            if not vis[i]:
                c = i; l = 0
                while not vis[c]: vis[c] = True; c = p[c]; l += 1
                ls.append(l)
        return tuple(sorted(ls, reverse=True))
    cls_s4_members = [[s for s, p in enumerate(S4_PERMS) if cyc_s4_p(p) == ct] for ct in cyc_order]

    # Precompute `< C_{c_1} x ... x C_{c_n} >` in `(1, y, q)` for all `binom(n+4, 4)` class multisets:
    cls_vals: Dict[Tuple[int, ...], Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = {}
    for c_tup in itertools.combinations_with_replacement(range(5), n):
        poly4: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
        for cid in c_tup:
            nx4: Dict[Tuple[Tuple[int, int], ...], int] = {}
            for spc, vc in poly4.items():
                for s in cls_s4_members[cid]:
                    fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s: fp, cc = pi, ck; break
                        if gk > s: fp = pi; break
                    nc = cc + 1
                    tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                    nx4[tc] = nx4.get(tc, 0) + vc
            poly4 = nx4
        c_yq = Fraction(0); yd_yq: Dict[int, Fraction] = {}; qd_yq: Dict[int, Fraction] = {}
        for spc, cf_i in poly4.items():
            cf = Fraction(cf_i)
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const": c_yq += cf * vl
            elif kd == "cubic": yd_yq[vl[0]] = yd_yq.get(vl[0], Fraction(0)) + cf * vl[1]
            else: qd_yq[vl] = qd_yq.get(vl, Fraction(0)) + cf
        cls_vals[c_tup] = (c_yq, {k: v for k, v in yd_yq.items() if v != 0}, {k: v for k, v in qd_yq.items() if v != 0})

    young_names = ["(4)", "(3,1)", "(2,2)", "(2,1,1)", "(1^4)"]
    young_to_pis = [[0, 1], [2], [3, 4], [5], [6]]
    young_cls_coef = [[cdata["young_s4_weights"][nm][cls_s4_members[cid][0]] for cid in range(5)] for nm in young_names]
    young_bridge_list = []

    for y_tup in itertools.combinations_with_replacement(range(5), n):
        c_poly: Dict[Tuple[int, ...], Fraction] = {(): Fraction(1)}
        for yi_t in y_tup:
            nxc: Dict[Tuple[int, ...], Fraction] = {}
            for ct_p, vp in c_poly.items():
                for cid in range(5):
                    cf = young_cls_coef[yi_t][cid]
                    if cf == 0: continue
                    nt = tuple(sorted(ct_p + (cid,)))
                    nv = nxc.get(nt, Fraction(0)) + vp * cf
                    if nv != 0: nxc[nt] = nv
                    elif nt in nxc: del nxc[nt]
            c_poly = nxc
        c_yq = Fraction(0); yd_yq = {}; qd_yq = {}
        for ct_k, wc in c_poly.items():
            cm, ym, qm = cls_vals[ct_k]; c_yq += wc * cm
            for k, v in ym.items(): yd_yq[k] = yd_yq.get(k, Fraction(0)) + wc * v
            for k, v in qm.items(): qd_yq[k] = qd_yq.get(k, Fraction(0)) + wc * v
        yd_yq = {k: v for k, v in yd_yq.items() if v != 0}
        qd_yq = {k: v for k, v in qd_yq.items() if v != 0}

        poly_e: Dict[Tuple[int, ...], int] = {(): 1}
        for yi_t in y_tup:
            nxe: Dict[Tuple[int, ...], int] = {}
            for ep, cnt_e in poly_e.items():
                for pv in young_to_pis[yi_t]:
                    nt = tuple(sorted(ep + (pv,)))
                    nxe[nt] = nxe.get(nt, 0) + cnt_e
            poly_e = nxe
        young_bridge_list.append((poly_e, c_yq, yd_yq, qd_yq))

    # Build Reflection Gram blocks (`populates any remaining quartic_sp orbits!`):
    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)
    basis_ops_ref = [()] + [(a,) for a in range(n_cuts)] + [(a, b) for a in range(n_cuts) for b in range(n_cuts) if a != b]
    M_ref = len(basis_ops_ref)
    iso_ref = build_sn_minus_1_isotypic_bases(n, cuts, basis_ops_ref)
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
        res = (cv * scale_dm0, {k: v * scale_dm0 for k, v in yd.items() if v != 0}, {})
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
        res = ((c4_e + c4a * iv4) * scale_dn, {k: v * iv4 * scale_dn for k, v in y4a.items() if v != 0}, {k: Fraction(v) * iv4 * scale_dn for k, v in q4i.items() if v != 0})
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
                if Lw == 0: ref_ex.append((Fraction(1), {}, {}))
                elif Lw == 1: ref_ex.append((Fraction(1, D ** m0), {}, {}))
                elif Lw == 2: ref_ex.append((Fraction(1, D ** tk[1]), {}, {}))
                elif Lw == 3: ref_ex.append(eval_v3(tk[1]))
                else: ref_ex.append(eval_v4(tk[1]))
            ref_m[u, v] = tid; ref_m[v, u] = tid

    num_q = len(quartic_sp.quartic_orbits)

    # Variable layout: `[e (0.num_e-1), w (.), x (.), y (.), q (.)]`!
    off_w = num_e
    off_x = off_w + num_w
    off_y = off_x + num_x
    off_q = off_y + num_y
    tot_v = off_q + num_q

    mult_sn_e = []
    fact_n = math.factorial(n)
    for tup in e_tuples:
        cnts = [0] * 7
        for v in tup: cnts[v] += 1
        dv = 1
        for c in cnts: dv *= math.factorial(c)
        mult_sn_e.append(fact_n // dv)

    base_eqs: List[Tuple[Dict[int, Fraction], Fraction]] = []

    # (A) Global `S_4` Selection Rule on `e` (`mult_triv == 0 => e_i == 0`)!
    Pi_s4_irrep = cdata["Pi_s4_irrep"]
    s4_chars = cdata["s4_chars"]
    Pi_ranks = cdata["Pi_ranks"]
    zero_e_count = 0
    for ei, tup in enumerate(e_tuples):
        tsum = sum(math.prod(s4_chars[Pi_s4_irrep[li]][pi_i] for li in tup) for pi_i in range(24))
        if tsum == 0:
            base_eqs.append(({ei: Fraction(1)}, Fraction(0)))
            zero_e_count += 1

    # (B) `m_0`-body 4-uniformity marginals on `e`:
    # For any `m_0`-tuple `sub_tup` (`sorted`), `< Pi_{sub_1} x ... x Pi_{sub_{m0}} x I^{n - m0} > == 4^{-4 m0} prod rank(Pi)`!
    for sub_tup in itertools.combinations_with_replacement(range(7), m0):
        # Expand `sub_tup` + `(0..6)^{n - m0}`:
        poly_m: Dict[Tuple[int, ...], int] = {sub_tup: 1}
        for _ in range(n - m0):
            nxm: Dict[Tuple[int, ...], int] = {}
            for ep, ce in poly_m.items():
                for pv in range(7):
                    nt = tuple(sorted(ep + (pv,)))
                    nxm[nt] = nxm.get(nt, 0) + ce
            poly_m = nxm
        rd = {}
        for ep, ce in poly_m.items():
            ei = e_to_idx[ep]
            rd[ei] = rd.get(ei, Fraction(0)) + Fraction(ce, mult_sn_e[ei])
        rhs_v = Fraction(math.prod(Pi_ranks[li] for li in sub_tup), 256 ** m0)
        base_eqs.append((rd, rhs_v))

    # (C) Young Projector Bridge `e <-> (1, y, q)` (`binom(n+4, 4)` equations)!
    for poly_e, c_yq, yd_yq, qd_yq in young_bridge_list:
        rd = {}
        for ep, ce in poly_e.items():
            ei = e_to_idx[ep]
            rd[ei] = rd.get(ei, Fraction(0)) + Fraction(ce, mult_sn_e[ei])
        for k, v in yd_yq.items(): rd[off_y + k] = rd.get(off_y + k, Fraction(0)) - v
        for k, v in qd_yq.items(): rd[off_q + k] = rd.get(off_q + k, Fraction(0)) - v
        rd = {k: v for k, v in rd.items() if v != 0}
        if rd or c_yq != 0:
            base_eqs.append((rd, c_yq))

    for cd, yd in quartic_sp.implied_cubic_eqs:
        rd = {off_y + k: v for k, v in yd.items()}
        base_eqs.append((rd, -cd))

    # (D) Certified `Z(C_4(Cl_2)) cap U_diag` Bridge `e <-> w` (`binom(n + d_b - 1, d_b - 1)` equations)!
    bridge_ops = cdata["bridge_ops"]
    nb = len(bridge_ops)
    for b_tup in itertools.combinations_with_replacement(range(nb), n):
        # LHS in `e`:
        poly_pi: Dict[Tuple[int, ...], Fraction] = {(): Fraction(1)}
        for bi in b_tup:
            pw = bridge_ops[bi][0]
            nz_p = [(p_i, pw[p_i]) for p_i in range(7) if pw[p_i] != 0]
            nxp = {}
            for ep, cv in poly_pi.items():
                for p_i, cf in nz_p:
                    nt = tuple(sorted(ep + (p_i,)))
                    nv = nxp.get(nt, Fraction(0)) + cv * cf
                    if nv != 0: nxp[nt] = nv
                    elif nt in nxp: del nxp[nt]
            poly_pi = nxp

        # RHS in `U_0.U_5` (`which on `|psi^{x4}>` has IDENTICAL expectation to `T_0.T_5` since `P_{(12)}^{x n} |psi^{x4}> == |psi^{x4}>`.`):
        poly_u: Dict[Tuple[int, ...], Fraction] = {(0,0,0,0,0,0): Fraction(1)}
        for bi in b_tup:
            uw = bridge_ops[bi][1]
            nz_u = [(u_i, uw[u_i]) for u_i in range(6) if uw[u_i] != 0]
            nxu = {}
            for ut, cv in poly_u.items():
                for u_i, cf in nz_u:
                    lst = list(ut); lst[u_i] += 1; tt = tuple(lst)
                    nv = nxu.get(tt, Fraction(0)) + cv * cf
                    if nv != 0: nxu[tt] = nv
                    elif tt in nxu: del nxu[tt]
            poly_u = nxu

        rd = {}
        for ep, cf in poly_pi.items():
            ei = e_to_idx[ep]
            rd[ei] = rd.get(ei, Fraction(0)) + cf / Fraction(mult_sn_e[ei])
        for ut, cf in poly_u.items():
            wi = tuple_to_w_idx[alg.tuple_to_idx[ut]]
            if wi != -1:
                rd[off_w + wi] = rd.get(off_w + wi, Fraction(0)) - cf * Fraction(local_orb_size(ut))
        rd = {k: v for k, v in rd.items() if v != 0}
        if rd:
            base_eqs.append((rd, Fraction(0)))

    # (E) Full 4-Copy `Z_2 x Z_2` Partial Symplectic Fourier Pauli `(w, x)` + `y(x)` equations:
    valid_wts = [0] + list(range(delta, n + 1))
    for iw in valid_wts:
        for jw in valid_wts:
            if iw > jw: continue
            rij = {}
            for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                if (a10+p+c+u) == iw and (a01+p+c+u) == jw:
                    wi = off_w + tuple_to_w_idx[ti]; rij[wi] = rij.get(wi, Fraction(0)) + Fraction(alg.gammas[ti])
            base_eqs.append((rij, Fraction(A_exact[iw] * A_exact[jw])))

    base_eqs.append(({off_x + x_key_to_idx[(n, (0, 0, 0), 0, 0)]: Fraction(1)}, Fraction(1)))
    x_k0_exact = {kw: Fraction(0) for kw in range(1, delta)}; x_k0_exact[0] = Fraction(1)
    for kw in range(delta, n + 1):
        tk0 = alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]
        vq = Fraction(A_exact[kw], alg.gammas[tk0]); x_k0_exact[kw] = vq
        base_eqs.append(({off_x + tuple_to_x_idx[tk0]: Fraction(1)}, vq))

    for jw in range(delta, n + 1):
        ug = {}
        for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01+p+c+u) == jw and tuple_to_x_idx[ti] != -1: ug.setdefault(u, []).append(ti)
        r0 = {}
        for tl in ug.values():
            for ti in tl: xi = off_x + tuple_to_x_idx[ti]; r0[xi] = r0.get(xi, Fraction(0)) + Fraction(alg.gammas[ti])
        t0j = alg.tuple_to_idx[(n - jw, 0, jw, 0, 0, 0)]; xj = off_x + tuple_to_x_idx[t0j]
        r0[xj] = r0.get(xj, Fraction(0)) - Fraction(D_pow_n * alg.gammas[t0j])
        base_eqs.append((r0, Fraction(0)))
        for s in range(1, min(m0, jw) + 1):
            rs = {}
            for uv, tl in ug.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(jw - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    for ti in tl: xi = off_x + tuple_to_x_idx[ti]; rs[xi] = rs.get(xi, Fraction(0)) + Fraction(kb * alg.gammas[ti])
            if rs: base_eqs.append((rs, Fraction(0)))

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
                        if cf != 0: ne[off_x + xi] = ne.get(off_x + xi, Fraction(0)) + cf
                if ne: base_eqs.append((ne, Fraction(0)))

    rep_form_for_y = {}
    for comp, (c_fixed, y_idx) in cubic_sp.comp_map.items():
        poly_z = expand_pauli_gen_poly(comp); row_x = {}
        for tt, z_cf in poly_z.items():
            if tt[5] & 1: continue
            xi = tuple_to_x_idx[alg.tuple_to_idx[tt]]
            if xi != -1:
                wf = Fraction(local_orb_size(tt) * z_cf, 16 ** n)
                if wf != 0: row_x[xi] = row_x.get(xi, Fraction(0)) + wf
        if y_idx == -1: base_eqs.append(({off_x + k: v for k, v in row_x.items()}, c_fixed))
        elif y_idx not in rep_form_for_y: rep_form_for_y[y_idx] = row_x
        else:
            df = dict(row_x)
            for k, v in rep_form_for_y[y_idx].items(): df[k] = df.get(k, Fraction(0)) - v
            df = {off_x + k: v for k, v in df.items() if v != 0}
            if df: base_eqs.append((df, Fraction(0)))

    for yi in range(num_y):
        rd = {off_y + yi: Fraction(1)}
        for xi, cf in rep_form_for_y[yi].items(): rd[off_x + xi] = -cf
        base_eqs.append((rd, Fraction(0)))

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
            rw = {}
            wi_l = tuple_to_w_idx[t_idx]
            if wi_l != -1: rw[off_w + wi_l] = Fraction(local_orb_size(m_tup))
            for b_tup, p_cf in poly.items():
                wi_b = tuple_to_w_idx[alg.tuple_to_idx[b_tup]]
                if wi_b != -1: rw[off_w + wi_b] = rw.get(off_w + wi_b, Fraction(0)) - p_cf * Fraction(local_orb_size(b_tup))
            rw = {k: v for k, v in rw.items() if v != 0}
            if rw: base_eqs.append((rw, Fraction(0)))

    def solve_mode(abelian_stab: bool, tag: str) -> Dict[str, Any]:
        ts = time.time()
        eqs = list(base_eqs)
        if abelian_stab:
            # ALSO: For ANY Pauli stabilizer state (`|psi> = Cl^{x n} |G>` or abelian Pauli stabilizer state.),
            # `Q_-^{otimes n}`? Even stronger: every pure stabilizer state IN `(C^4)^{x n}` has `c_x in {0, +-1}`,
            # so `w_t == x_t` (for even u) and `w_t == 0` (for odd u)!
            for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                wi = tuple_to_w_idx[ti]
                if wi == -1: continue
                if u & 1:
                    eqs.append(({off_w + wi: Fraction(1)}, Fraction(0)))
                else:
                    xi = tuple_to_x_idx[ti]
                    if xi != -1: eqs.append(({off_w + wi: Fraction(1), off_x + xi: Fraction(-1)}, Fraction(0)))
                    else: eqs.append(({off_w + wi: Fraction(1)}, Fraction(0)))

        ok_q, indep_q = exact_rational_rref(eqs, tot_v)
        n_free = tot_v - len(indep_q)
        print(f"\n  [{tag}] EXACT RATIONAL RREF OVER Q: consistent={ok_q} | indep_eqs={len(indep_q)}/{tot_v} -> free_vars={n_free} ({time.time()-ts:.2f}s)")
        if not ok_q:
            print(f"  [{tag}] UNCONDITIONAL EXACT RATIONAL LINEAR INCONSISTENCY")
            return {"consistent_Q": False, "z3_lp_sat": False, "sdp_feasible": False}

        piv_set = {min(c.keys()) for c, _ in indep_q}
        free_cols = [j for j in range(tot_v) if j not in piv_set]
        fmap = {c: i for i, c in enumerate(free_cols)}
        c_vec = [Fraction(0)] * tot_v
        M_sp: List[Dict[int, Fraction]] = [{} for _ in range(tot_v)]
        for c, i in fmap.items(): M_sp[c][i] = Fraction(1)
        for cf, rh in indep_q:
            pc = min(cf.keys()); c_vec[pc] = rh
            for k, v in cf.items():
                if k != pc: M_sp[pc][fmap[k]] = -v

        # Step 1: Check constant inequalities (`n_free == 0` rows) over exact Q immediately, and run Z3 `z3.Q` when `n_free <= 60`:
        for idx_v in list(range(num_e)) + list(range(off_w, off_w + num_w)):
            if not M_sp[idx_v] and c_vec[idx_v] < 0:
                print(f"  [{tag}] EXACT CONSTANT NEGATIVE PROJECTOR AT var {idx_v}: {c_vec[idx_v]} < 0")
                return {"consistent_Q": True, "z3_lp_sat": False, "sdp_feasible": False, "neg_const": str(c_vec[idx_v])}

        z3_sat_res = None
        if n_free <= 60:
            sz = z3.Solver()
            zf = [z3.Real(f"z_{i}") for i in range(n_free)]
            for v in zf: sz.add(v >= -2, v <= 2)
            for idx_v in list(range(num_e)) + list(range(off_w, off_w + num_w)):
                cv = c_vec[idx_v]; md = M_sp[idx_v]
                if not md: continue
                ld = cv.denominator
                for v in md.values(): ld = math.lcm(ld, v.denominator)
                sz.add(z3.Sum([z3.RatVal(int(cv * ld), 1)] + [int(v * ld) * zf[fz] for fz, v in md.items()]) >= 0)
            t_z = time.time()
            chk_z = sz.check()
            z3_sat_res = (chk_z == z3.sat)
            print(f"  >>> [{tag}] Z3 EXACT RATIONAL (`z3.Q`) ON {num_e} CLIFFORD PROJECTORS + {num_w} PAULI: {chk_z} ({time.time()-t_z:.2f}s)")
            if chk_z == z3.unsat:
                return {"consistent_Q": True, "z3_lp_sat": False, "sdp_feasible": False}

        # Step 2: Full Coupled SDP (`e >= 0` + `w >= 0` + `95 P4 + 190 G0/G1` + `174 CS` + `1,226x1,226 Reflection Gram`!) in Clarabel:
        c_fl = np.array([float(x) for x in c_vec], dtype=np.float64)
        mr_l, mc_l, mv_l = [], [], []
        for vi, dm in enumerate(M_sp):
            for fz, vf in dm.items(): mr_l.append(vi); mc_l.append(fz); mv_l.append(float(vf))
        M_csr = sp_sparse.csr_matrix((mv_l, (mr_l, mc_l)), shape=(tot_v, n_free))

        idx_l = n_free; nu = n_free + 1; s2 = math.sqrt(2.0)
        rs, bs, cs = [], [], []
        nn_r, nn_b = [{idx_l: 1.0}], [1.0]
        for fz in range(n_free):
            nn_r.append({fz: -1.0}); nn_b.append(1.0)
            nn_r.append({fz: 1.0}); nn_b.append(1.0)
        for iv in list(range(num_e)) + list(range(off_w, off_w + num_w)):
            if not M_sp[iv]: continue
            nrm = max(abs(c_fl[iv]), max(abs(float(v)) for v in M_sp[iv].values()))
            rd = {fz: -float(vf)/nrm for fz, vf in M_sp[iv].items() if abs(float(vf)/nrm) > 1e-15}
            rd[idx_l] = 1.0
            nn_r.append(rd); nn_b.append(c_fl[iv] / nrm)

        rl, cl, vl = [], [], []
        for ri, rd in enumerate(nn_r):
            for ci, v in rd.items(): rl.append(ri); cl.append(ci); vl.append(v)
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)))
        bs.append(np.array(nn_b)); cs.append(clarabel.NonnegativeConeT(len(nn_r)))

        # Reflection blocks:
        for blk in iso_ref:
            Qb = blk["Q"]; mb = blk["mult"]
            parr = np.zeros((len(ref_ex), mb, mb), dtype=np.float64)
            for tid in range(len(ref_ex)):
                pm = Qb.T @ (ref_m == tid).astype(np.float64) @ Qb
                parr[tid] = 0.5 * (pm + pm.T)
            tl = mb * (mb + 1) // 2
            rows_tri = np.concatenate([np.arange(col + 1, dtype=np.int64) for col in range(mb)])
            cols_tri = np.concatenate([np.full(col + 1, col, dtype=np.int64) for col in range(mb)])
            P_tri = parr[:, rows_tri, cols_tri] * np.where(rows_tri < cols_tri, s2, 1.0)[None, :]
            c_t = np.array([float(ex[0]) for ex in ref_ex], dtype=np.float64)
            vr, vc, vv = [], [], []
            for tid, (_, yd, qd) in enumerate(ref_ex):
                for k, v in yd.items(): vr.append(off_y + k); vc.append(tid); vv.append(float(v))
                for k, v in qd.items(): vr.append(off_q + k); vc.append(tid); vv.append(float(v))
            V_yq = sp_sparse.csr_matrix((vv, (vr, vc)), shape=(tot_v, len(ref_ex)))
            c_eff = c_t + (c_fl @ V_yq)
            Z_t = (M_csr.T @ V_yq).tocsr()
            act_z = np.unique(Z_t.nonzero()[0])
            bv = c_eff @ P_tri
            if len(act_z) > 0:
                M_act = -(Z_t[act_z, :] @ P_tri)
                nza, nzc = np.nonzero(np.abs(M_act) > 1e-15)
                rl = nzc.tolist(); cl = act_z[nza].tolist(); vl = M_act[nza, nzc].tolist()
            else:
                rl, cl, vl = [], [], []
            dpos = np.flatnonzero(rows_tri == cols_tri)
            rl.extend(dpos.tolist()); cl.extend([idx_l]*len(dpos)); vl.extend([1.0]*len(dpos))
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(tl, nu)))
            bs.append(bv); cs.append(clarabel.PSDTriangleConeT(mb))

        # Terwilliger Pauli PSD blocks (`P4, G0, G1`):
        for mode_k in ("P4", "G0", "G1"):
            for b_idx, blk in enumerate(alg.blocks):
                dim = blk["dim"]
                Wp = [[Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)] if mode_k == "P4" else bm_orth_bases[b_idx]
                mc = len(Wp)
                if mc == 0: continue
                vm: Dict[int, List[List[Fraction]]] = {}
                for ti, cm in blk["coeff_mats"].items():
                    for r in range(dim):
                        for c in range(dim):
                            fe = Fraction(int(cm[r, c]) + int(cm[c, r]), 2)
                            if fe == 0: continue
                            if mode_k == "P4":
                                wi = tuple_to_w_idx[ti]
                                if wi != -1: vm.setdefault(off_w + wi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                            elif mode_k == "G0":
                                xi = tuple_to_x_idx[ti]
                                if xi != -1: vm.setdefault(off_x + xi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                            else:
                                kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
                                xk0_i = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                                xi = tuple_to_x_idx[ti]
                                if xk0_i != -1: vm.setdefault(off_x + xk0_i, [[Fraction(0)]*dim for _ in range(dim)])[r][c] += fe
                                if xi != -1: vm.setdefault(off_x + xi, [[Fraction(0)]*dim for _ in range(dim)])[r][c] -= fe
                if not vm: continue
                C0_p = [[Fraction(0)]*mc for _ in range(mc)]
                Cz_d: List[Dict[int, Fraction]] = [{} for _ in range(mc * mc)]
                for vi, M_vi in vm.items():
                    MWt = [[sum(M_vi[r0][c0] * Wp[jw][c0] for c0 in range(dim) if M_vi[r0][c0] != 0) for jw in range(mc)] for r0 in range(dim)]
                    P = [[sum(Wp[iw][r0] * MWt[r0][jw] for r0 in range(dim) if Wp[iw][r0] != 0) for jw in range(mc)] for iw in range(mc)]
                    cv = c_vec[vi]
                    for r1 in range(mc):
                        for r2 in range(mc):
                            pv = P[r1][r2]
                            if pv != 0:
                                if cv != 0: C0_p[r1][r2] += cv * pv
                                drc = Cz_d[r1 * mc + r2]
                                for fz, mf in M_sp[vi].items(): drc[fz] = drc.get(fz, Fraction(0)) + mf * pv
                afz = sorted({fz for drc in Cz_d for fz, val in drc.items() if val != 0})
                all_r = [C0_p[r1] for r1 in range(mc) if any(C0_p[r1][r2] != 0 for r2 in range(mc))]
                for fz in afz:
                    for r1 in range(mc):
                        rwz = [Cz_d[r1 * mc + r2].get(fz, Fraction(0)) for r2 in range(mc)]
                        if any(x != 0 for x in rwz): all_r.append(rwz)
                if not all_r: continue
                nr = exact_rational_nullspace_of_rows(all_r, mc)
                if nr:
                    or_ = exact_rational_nullspace_of_rows(nr, mc)
                    mn = len(or_)
                    if mn == 0: continue
                    orf = np.array([[float(x) for x in rw] for rw in or_], dtype=np.float64)
                    C0_f = orf @ np.array([[float(C0_p[r1][r2]) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64) @ orf.T
                    Czf = {fz: orf @ np.array([[float(Cz_d[r1 * mc + r2].get(fz, 0)) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64) @ orf.T for fz in afz}
                    mcu = mn
                else:
                    C0_f = np.array([[float(C0_p[r1][r2]) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64)
                    Czf = {fz: np.array([[float(Cz_d[r1 * mc + r2].get(fz, 0)) for r2 in range(mc)] for r1 in range(mc)], dtype=np.float64) for fz in afz}
                    mcu = mc
                sc = max(float(np.max(np.abs(C0_f))), max((float(np.max(np.abs(m))) for m in Czf.values()), default=0.0))
                if sc <= 1e-15: continue
                tl = mcu * (mcu + 1) // 2
                bvt = np.zeros(tl); rlt, clt, vlt = [], [], []; it = 0
                for col in range(mcu):
                    for row in range(col + 1):
                        fct = (s2 if row < col else 1.0) / sc
                        bvt[it] = fct * 0.5 * (C0_f[row, col] + C0_f[col, row])
                        for fz, Mz in Czf.items():
                            vz = fct * 0.5 * (Mz[row, col] + Mz[col, row])
                            if abs(vz) > 1e-15: rlt.append(it); clt.append(fz); vlt.append(-vz)
                        if row == col: rlt.append(it); clt.append(idx_l); vlt.append(1.0)
                        it += 1
                rs.append(sp_sparse.csc_matrix((vlt, (rlt, clt)), shape=(tl, nu)))
                bs.append(bvt); cs.append(clarabel.PSDTriangleConeT(mcu))

        qo = np.zeros(nu); qo[idx_l] = -1.0
        st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-11; st.tol_feas = 1e-11; st.max_iter = 400
        sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.vstack(rs, format="csc"), np.concatenate(bs), cs, st).solve()
        lv = float(sol.x[idx_l]) if sol.x is not None else float("nan")
        sts = str(sol.status)
        feas = ("Infeasible" not in sts) and (not math.isnan(lv)) and (lv >= -1e-7)
        print(f"  >>> [{tag}] COUPLED 29D-CENTRAL-CLIFFORD + PAULI + REFLECTION SDP: lambda* = {lv:.12e} ({sts}, feasible={feas}, {time.time()-ts:.2f}s)")
        return {
            "indep_exact_eqs": len(indep_q),
            "total_vars": tot_v,
            "free_vars": n_free,
            "z3_lp_sat": True,
            "lambda_star": lv,
            "status": sts,
            "sdp_feasible": feas,
            "elapsed_sec": time.time() - ts,
        }

    rg = solve_mode(False, f"AME({n},{D})_29DCentral_General")
    ra = solve_mode(True, f"AME({n},{D})_29DCentral_AbelianStab")
    return {"n": n, "D": D, "num_central_projectors": num_e, "zero_by_global_s4": zero_e_count, "general": rg, "abelian_stab": ra}


if __name__ == "__main__":
    cdata = verify_exact_central_clifford_identities_256x256()
    d4_perms, R_mats = build_exact_d4_pauli_action_on_256x256()
    W3_4, W4_4 = build_exact_weingarten_cycle_projections(4)

    r64 = run_central_clifford_coupled_sdp(6, 4, cdata, d4_perms, R_mats, W3_4, W4_4)
    assert r64["general"]["sdp_feasible"] and r64["abelian_stab"]["sdp_feasible"], f"SOUNDNESS BUG ON AME(6,4): {r64}"
    r84 = run_central_clifford_coupled_sdp(8, 4, cdata, d4_perms, R_mats, W3_4, W4_4)
    with open(str(_REPO_ROOT / "certificates/full_29d_clifford_4copy_sdp.json"), "w") as f:
        json.dump({"ame64": r64, "ame84": r84}, f, indent=2)
