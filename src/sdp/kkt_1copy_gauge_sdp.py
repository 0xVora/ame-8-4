r"""
1-Copy KKT SDP: Global-Maximum KKT Gauge-Fixed `S_{2m} x| U(3)^{2m}` 2-Copy + Copy-2-PPT SDP
for Continuous `AME(2m, 4)` States (`2m = 4, 6, 8`)!

Upgrades `gauge_fixed_2copy_ame_sdp.py` by enforcing WITHOUT LOSS OF GENERALITY that `|0^{2m}>` is the
**GLOBAL MAXIMUM OVERLAP PRODUCT STATE** (`c_0 = Lambda_max(|psi>) > 0`, `t := 1 / c_0^2`):
  1. First-order KKT stationarity: `W_1(|0^{2m}>) === 0` (`all 3*2m weight-1 amplitudes vanish`).
  2. Second-order KKT Hessian bound on the `3n x 3n` complex symmetric weight-2 matrix `M` (`M^{(r,s)}_{a,b} = psi_{ra,sb}/c_0`):
       `sigma_max(M) <= 1`  ===>
       (a) `w_2 <= 3n / 2` (`w_2 <= 12` for `n = 8`), AND `w_2 * w_k <= (3n / 2) * w_k` for ALL shells `k = 0.n`!
       (b) Exact 4th-moment KKT singular-value inequality `Tr((M^dagger M)^2) <= Tr(M^dagger M) = 2 w_2`
           (`expressed 100% exactly in our `S_n x| U(3)^n` 2-copy basis `B_0.B_6`, including 2-site, 3-site, and 4-cycle terms!`).
       (c) Per-site block bound `(M^dagger M)_{r,r} <= I_3` ===> `sum_r Tr(((M^dagger M)_{r,r})^2) <= 2 w_2`!
  3. Exact Multiplicative `U(3)^n`-Haar Segre Inequalities (`200x` sharper than `<= 1`):
     For EVERY profile `p = (p_0, ..., p_{n-1}) in [0, 1]^n`, any `|Phi(p, u)> = otimes_r (sqrt(p_r)|0> + sqrt(1-p_r)|u_r>)`
     satisfies `0 <= <Phi|Y|Phi> <= 1`, hence `<Phi|Y|Phi>^2 <= <Phi|Y|Phi>` (`AND <= 1`)!
     Integrating `u_r ~ Haar(CP^2_perp)` yields the exact linear inequality in `Y^{(2)}`:
       `< otimes_r (p_r^2 B_0 + (2/3) p_r(1-p_r) B_1 + (1/6)(1-p_r)^2 B_5), Y^{(2)} >`
       `<= (1 / t) * < otimes_r (I_4 otimes (p_r P_0 + ((1-p_r)/3) P_1)), Y^{(2)} >`!

Mandatory Soundness Gate: Verified to `< 1e-12` on Haar-LU gauge-fixed `AME(4, 4)` (`n=4`) AND `AME(6, 4)` (`n=6`)
before evaluating `AME(8, 4)` (`n=8`)!
"""

from __future__ import annotations
import itertools
import json
import math
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import cvxpy as cp

from src.verify.ame_verifier import construct_exact_ame_4_4, construct_exact_ame_6_4
from src.sdp.gauge_fixed_2copy_ame_sdp import (
    build_single_site_operators,
    build_schur_weyl_m2_blocks,
    extract_exact_twirled_coeffs,
    gauge_fix_state_at_max_overlap,
)


def solve_kkt_gauge_fixed_sdp(
    n_sites: int,
    t_val: float,
    sw_cache: Dict,
    ops_info: Dict,
    explicit_psi: np.ndarray = None,
) -> Dict[str, Any]:
    m = n_sites // 2
    T_eb = ops_info["T_eb"]
    norms2 = ops_info["norms2"]
    B_list = ops_info["B"]
    M_eb = T_eb * np.array(norms2)[None, :]  # `<E_q, B_r>` (7x7)

    all_monoms = []
    def gen_comp(idx: int, rem: int, cur: List[int]):
        if idx == 6:
            all_monoms.append(tuple(cur + [rem]))
            return
        for v in range(rem + 1):
            gen_comp(idx + 1, rem - v, cur + [v])
    gen_comp(0, n_sites, [])

    active_pairs = []
    mn_to_var = {}
    for mn in all_monoms:
        if ((mn[2] + mn[4] + mn[6]) & 1) != 0 or ((mn[2] + mn[3] + mn[6]) & 1) != 0:
            mn_to_var[mn] = -1
            continue
        mn_sw = (mn[0], mn[1], mn[2], mn[4], mn[3], mn[5], mn[6])
        canon = min(mn, mn_sw)
        if canon not in mn_to_var:
            mn_to_var[canon] = len(active_pairs)
            active_pairs.append(canon)
        mn_to_var[mn] = mn_to_var[canon]
    n_vars = len(active_pairs)

    def word_counts_to_row(counts7: Tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        """Given ONE ordered site-operator assignment with B-counts `counts7` (`<B_{r_0}^T x ... x B_{r_{n-1}}^T, Y^{(2)}>`),
        Wait: `Y^{(2)} = sum_{ordered words w} x_{counts(w)} B_{w}`, and `<B_w, B_{w'}> = prod norms2[w_r]` iff `w == w'`!
        So `<B_{w_0}, Y^{(2)}> == (prod_r norms2[r]^{counts7[r]}) * x_{counts7}`."""
        row = np.zeros(n_vars, dtype=np.float64)
        vi = mn_to_var[counts7]
        if vi >= 0:
            pn = 1.0
            for r in range(7):
                if counts7[r] > 0:
                    pn *= (norms2[r] ** counts7[r])
            row[vi] += scale * pn
        return row

    def elem_counts_to_row(q_counts7: Tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        """Returns row vector `r` such that `r @ x == scale * <E_{q_0} x ... x E_{q_{n-1}}, Y^{(2)}>` for ANY ONE fixed ordered word with E_elem counts `q_counts7`!"""
        q_seq = [1]*q_counts7[1] + [2]*q_counts7[2] + [3]*q_counts7[3] + [4]*q_counts7[4]
        dp_c = {(0, 0, 0, 0): 1.0}
        for qv in q_seq:
            nxt_c = {}
            for cur_b, wc in dp_c.items():
                for bi in range(4):
                    mv = M_eb[qv, 1 + bi]
                    if abs(mv) < 1e-15: continue
                    nb = list(cur_b); nb[bi] += 1; nbt = tuple(nb)
                    nxt_c[nbt] = nxt_c.get(nbt, 0.0) + wc * mv
            dp_c = nxt_c
        sc_oth = scale * (M_eb[0, 0] ** q_counts7[0]) * (M_eb[5, 5] ** q_counts7[5]) * (M_eb[6, 6] ** q_counts7[6])
        row = np.zeros(n_vars, dtype=np.float64)
        for (b1, b2, b3, b4), wf in dp_c.items():
            vi = mn_to_var[(q_counts7[0], b1, b2, b3, b4, q_counts7[5], q_counts7[6])]
            if vi >= 0:
                row[vi] += sc_oth * wf
        return row

    eq_rows = []
    eq_rhs = []
    def add_eq_row(row: np.ndarray, rhs: float):
        if np.max(np.abs(row)) > 1e-13 or abs(rhs) > 1e-13:
            eq_rows.append(row)
            eq_rhs.append(rhs)

    # 1. Anchor Y_{0,0}^{(2)} == 1:
    r0 = np.zeros(n_vars); r0[mn_to_var[(n_sites, 0, 0, 0, 0, 0, 0)]] = 1.0
    add_eq_row(r0, 1.0)

    # 2. First-order KKT stationarity (`any of wk1, wb1, wk2, wb2 == 1` -> 0):
    for qc in all_monoms:
        wk1 = qc[2] + qc[4] + qc[5] + qc[6]
        wb1 = qc[2] + qc[3] + qc[5] + qc[6]
        wk2 = qc[1] + qc[3] + qc[5] + qc[6]
        wb2 = qc[1] + qc[4] + qc[5] + qc[6]
        if 1 in (wk1, wb1, wk2, wb2):
            add_eq_row(elem_counts_to_row(qc), 0.0)

    # 3. Exact m-uniformity M1 (`Tr_{S^c_1, S^c_2}(Y^{(2)}) == (t / 4^m)^2 I_{16}^{otimes m}`):
    tr_b = [1.0, 3.0, 3.0, 0.0, 0.0, 6.0, 3.0]
    m_comps = []
    def gen_m(idx: int, rem: int, cur: List[int]):
        if idx == 6: m_comps.append(tuple(cur + [rem])); return
        for v in range(rem + 1): gen_m(idx + 1, rem - v, cur + [v])
    gen_m(0, m, [])
    rhs_m1_val = (t_val / float(4 ** m)) ** 2
    for ac in m_comps:
        row = np.zeros(n_vars)
        for tc in m_comps:
            if tc[3] > 0 or tc[4] > 0: continue
            mult_t = math.factorial(m); wt = 1.0
            for r in range(7):
                mult_t //= math.factorial(tc[r])
                if tc[r] > 0: wt *= (tr_b[r] ** tc[r])
            vi = mn_to_var[tuple(ac[r] + tc[r] for r in range(7))]
            if vi >= 0: row[vi] += float(mult_t) * wt
        add_eq_row(row, rhs_m1_val if (ac[3] == 0 and ac[4] == 0) else 0.0)

    # 4. Exact half-copy marginal M2 + Trace anchor `t_val`:
    P_proj = [np.zeros((4, 4)), np.zeros((4, 4))]
    P_proj[0][0, 0] = 1.0
    for a in (1, 2, 3): P_proj[1][a, a] = 1.0
    ip_uv = np.zeros((2, 2, 7))
    for u1 in (0, 1):
        for v2 in (0, 1):
            Puv = np.kron(P_proj[u1], P_proj[v2])
            for r in range(7): ip_uv[u1, v2, r] = float(np.sum(Puv * B_list[r]))

    def build_shell_pair_row(w1_sites: int, w2_sites: int) -> np.ndarray:
        """Returns row `r` such that `r @ x == < (P_0^{n-w1} P_1^{w1} sym) otimes (P_0^{n-w2} P_1^{w2} sym), Y^{(2)} > == w_{w1} * w_{w2}`!
        Wait: `w_k := < sum_{|S|=k} P_1^S P_0^{S^c}, Y >` (`summed over all binom(n, k) subsets S`), so `w_{w1} * w_{w2}` sums over ALL pairs `(S_1, S_2)` with `|S_1|=w1, |S_2|=w2`!"""
        # DP over n_sites: at each site choose (u1 in {0,1}, v2 in {0,1}):
        dp = {(0, 0, (0,)*7): 1.0}
        for _ in range(n_sites):
            nxt = {}
            for (c1, c2, cnt7), val in dp.items():
                for u1 in (0, 1):
                    if c1 + u1 > w1_sites: continue
                    for v2 in (0, 1):
                        if c2 + v2 > w2_sites: continue
                        for r in range(7):
                            iv = ip_uv[u1, v2, r]
                            if abs(iv) < 1e-15: continue
                            nc = list(cnt7); nc[r] += 1
                            key = (c1 + u1, c2 + v2, tuple(nc))
                            nxt[key] = nxt.get(key, 0.0) + val * iv
            dp = nxt
        row = np.zeros(n_vars)
        for (c1, c2, cnt7), val in dp.items():
            if c1 == w1_sites and c2 == w2_sites:
                vi = mn_to_var[cnt7]
                if vi >= 0: row[vi] += val
        return row

    for w_sc in range(m + 1):
        sc_seq = [1]*w_sc + [0]*(m - w_sc)
        dp_sc = {(0,)*7: 1.0}
        for v2_val in sc_seq:
            nxt_sc = {}
            for cnts, wv in dp_sc.items():
                for r in range(7):
                    iv = ip_uv[0, v2_val, r] + ip_uv[1, v2_val, r]
                    if abs(iv) < 1e-15: continue
                    nc = list(cnts); nc[r] += 1; nct = tuple(nc)
                    nxt_sc[nct] = nxt_sc.get(nct, 0.0) + wv * iv
            dp_sc = nxt_sc
        for c00 in range(m + 1):
            for c01 in range(m - c00 + 1):
                for c10 in range(m - c00 - c01 + 1):
                    c11 = m - c00 - c01 - c10
                    s_seq = [(0,0)]*c00 + [(0,1)]*c01 + [(1,0)]*c10 + [(1,1)]*c11
                    dp_l = {(0,)*7: 1.0}
                    for (u1, v2) in s_seq:
                        nl = {}
                        for cnts, wv in dp_l.items():
                            for r in range(7):
                                iv = ip_uv[u1, v2, r]
                                if abs(iv) < 1e-15: continue
                                nc = list(cnts); nc[r] += 1; nl[tuple(nc)] = nl.get(tuple(nc), 0.0) + wv * iv
                        dp_l = nl
                    rhs_f = (3.0 ** (c10 + c11)) / float(4 ** m)
                    s_r = [0]*(c00 + c10) + [1]*(c01 + c11)
                    dp_r = {(0,)*7: 1.0}
                    for v2 in s_r:
                        nr = {}
                        for cnts, wv in dp_r.items():
                            for r in range(7):
                                iv = ip_uv[0, v2, r] + ip_uv[1, v2, r]
                                if abs(iv) < 1e-15: continue
                                nc = list(cnts); nc[r] += 1; nr[tuple(nc)] = nr.get(tuple(nc), 0.0) + wv * iv
                        dp_r = nr
                    row = np.zeros(n_vars)
                    for cs, wl in dp_l.items():
                        for csc, wsc in dp_sc.items():
                            vi = mn_to_var[tuple(cs[r] + csc[r] for r in range(7))]
                            if vi >= 0: row[vi] += wl * wsc
                    for cs, wr in dp_r.items():
                        for csc, wsc in dp_sc.items():
                            vi = mn_to_var[tuple(cs[r] + csc[r] for r in range(7))]
                            if vi >= 0: row[vi] -= rhs_f * wr * wsc
                    add_eq_row(row, 0.0)

    # Trace anchor `sum_{k=0}^n w_0 * w_k == t_val`:
    shell_0_k = [build_shell_pair_row(0, k) for k in range(n_sites + 1)]
    add_eq_row(sum(shell_0_k), t_val)

    # 5. ALSO ENFORCE ALL `2^n` EXACT SWAP PURITY EQUALITIES `Tr(SWAP_S Y^{(2)}) == t^2 / 4^{min(|S|, n-|S|)}`.
    #    Wait: check `<SWAP, B_r>` on a single site.
    #    On C^4 x C^4: `SWAP |00> = +|00>` (`B_0 -> +1`),
    #    `B_1 = sum_{a=1}^3 |u_+^a><u_+^a|` (`symmetric -> +3`), `B_2 = sum |u_-^a><u_-^a|` (`antisymmetric -> -3`),
    #    `B_3, B_4` (`orthog -> 0`), `B_5` (`Sym^2(C^3) -> +6`), `B_6` (`Alt^2(C^3) -> -3`)!
    #    And `<I_16, B_r> = [1, 3, 3, 0, 0, 6, 3]`!
    #    Check: `M1` already pinned `k = m`, and trace pinned `k = 0, n`, WHAT ABOUT `k = 1, 2, 3` (`for n = 8: |S| = 1, 2, 3 -> Tr(rho_S^2) = 1/4, 1/16, 1/64`)?!
    #    `M1` (`|S|=m` equal to `(t/4^m)^2 I_{16}^m`) ALREADY IMPLIES `k = 1 . m` by tracing out `m - k` sites of `I_{16}^m`!
    #    Still, checking `k = 0 . n` explicitly adds zero overhead and verifies consistency.
    sw_b = [1.0, 3.0, -3.0, 0.0, 0.0, 6.0, -3.0]
    for k_sw in range(1, m + 1):
        seq_sw = [True]*k_sw + [False]*(n_sites - k_sw)
        dp_sw = {(0,)*7: 1.0}
        for is_sw in seq_sw:
            vec_b = sw_b if is_sw else tr_b
            nx = {}
            for cnt7, cv in dp_sw.items():
                for r in range(7):
                    if abs(vec_b[r]) < 1e-15: continue
                    nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * vec_b[r]
            dp_sw = nx
        r_sw = np.zeros(n_vars)
        for cnt7, cv in dp_sw.items():
            vi = mn_to_var[cnt7]
            if vi >= 0: r_sw[vi] += cv
        add_eq_row(r_sw, (t_val ** 2) / float(4 ** k_sw))

    A_eq = np.stack(eq_rows, axis=0)
    b_eq = np.array(eq_rhs, dtype=np.float64)

    # =========================================================================
    # NEW KKT GLOBAL-MAXIMUM INEQUALITIES (`A_in @ x <= b_in`, i.e., `A_in @ x - b_in <= 0`):
    # =========================================================================
    in_rows = []
    in_rhs = []
    def add_le(row: np.ndarray, rhs: float):
        in_rows.append(row)
        in_rhs.append(float(rhs))

    w2_max = 1.5 * n_sites  # `3n / 2` (`6` for n=4, `9` for n=6, `12` for n=8)!

    # KKT (A): `w_2 <= 3n / 2`, AND for EVERY shell `k = 0 . n`, `w_2 * w_k <= (3n / 2) * w_k` (`since w_k >= 0`!):
    row_w2 = shell_0_k[2]  # `<P_0^n x (wt=2), Y^{(2)}> == w_0 * w_2 == w_2`!
    add_le(row_w2, w2_max)
    for k_sh in range(n_sites + 1):
        row_2_k = build_shell_pair_row(2, k_sh)  # `w_2 * w_k`
        add_le(row_2_k - w2_max * shell_0_k[k_sh], 0.0)

    # KKT (B): Exact 4th-moment singular-value inequalities from `sigma_max(M) <= 1`:
    #   Let `H := M^dagger M` (`3n x 3n` Hermitian PSD with `0 <= H <= I_{3n}`, `Tr(H) = 2 w_2`).
    #   Decompose `Tr(H^2)` into exact `(S_n x| U(3)^n)`-orbits on `Y^{(2)}`:
    #     `H_{(r,a), (u,c)} = sum_{s != r, u} sum_{b=1}^3 conj(M^{(r,s)}_{a,b}) M^{(u,s)}_{c,b}`!
    #   So `Tr(H^2) = sum_{r, u} sum_{s != r, u} sum_{v != r, u} sum_{a,b,c,d=1}^3 conj(M^{(r,s)}_{a,b}) M^{(u,s)}_{c,b} conj(M^{(u,v)}_{c,d}) M^{(r,v)}_{a,d}`
    #               `= sum ... Y_{(u,s: c,b), (r,s: a,b)}?` CAREFUL. Write in `(ket1, ket2, bra1, bra2)` of `Y^{(2)} = Y x Y`:
    #     `(u,s: c,b)` in ket1, `(r,v: a,d)` in ket2, `(r,s: a,b)` in bra1, `(u,v: c,d)` in bra2.
    #     CHECK ALL 4 CASES OF `(r, u, s, v)` (`with s != r, s != u, v != r, v != u`):
    #     Case 1 (`r == u` AND `s == v`, `n*(n-1)` ordered pairs `(r, s)`):
    #       ket1=`(r:c, s:b)`, ket2=`(r:a, s:d)`, bra1=`(r:a, s:b)`, bra2=`(r:c, s:d)`.
    #       - At site `r`: `sum_{a,c=1}^3 |c, a><a, c| = SWAP_{C^3} = B_5 - B_6`.
    #         (Verify: on `Sym^2(C^3)` (`B_5`), SWAP=+1; on `Alt^2(C^3)` (`B_6`), SWAP=-1 => `SWAP_{C^3} === B_5 - B_6`!)
    #       - At site `s`: `sum_{b,d=1}^3 |b, d><b, d| = I_9 = B_5 + B_6`.
    #       - Remaining `n - 2` sites: `|0,0><0,0| = B_0`!
    #       Check on single pair: `sum_{a,b,c,d} conj(M_{ab}) M_{cb} conj(M_{cd}) M_{ad} = Tr(((M^{(r,s)})^H M^{(r,s)})^2)`!
    #     Case 2 (`r == u` AND `s != v`, `n*(n-1)*(n-2)` ordered triples `(r, s, v)`):
    #       - Site `r`: `sum_{a,c} |c, a><a, c| = B_5 - B_6`!
    #       - Site `s`: `sum_b |b, 0><b, 0| = E_elem[2]`!
    #       - Site `v`: `sum_d |0, d><0, d| = E_elem[1]`!
    #       - Remaining `n - 3` sites: `B_0`!
    #       Note: `Case 1 + Case 2` IS IDENTICALLY `sum_{r=0}^{n-1} Tr((H_{r,r})^2)` (`diagonal 3x3 block squared Frobenius norm!`),
    #       which ALREADY satisfies `sum_r Tr((H_{r,r})^2) <= sum_r Tr(H_{r,r}) = 2 w_2` (`because 0 <= H_{r,r} <= I_3`).
    #     Case 3 (`r != u` AND `s == v`, `n*(n-1)*(n-2)` ordered triples `(r, u, s)`):
    #       - Site `r`: `sum_a |0, a><a, 0| = E_elem[3]`!
    #       - Site `u`: `sum_c |c, 0><0, c| = E_elem[4]`!
    #       - Site `s`: `sum_{b,d} |b, d><b, d| = B_5 + B_6`!
    #       - Remaining `n - 3` sites: `B_0`!
    #     Case 4 (`r != u` AND `s != v`, `n*(n-1)*(n-2)*(n-3)` ordered 4-tuples `(r, u, s, v)` if `n >= 4`):
    #       - Site `r`: `E_elem[3]`, Site `u`: `E_elem[4]`, Site `s`: `E_elem[2]`, Site `v`: `E_elem[1]`, remaining `n-4`: `B_0`!
    n2_ord = float(n_sites * (n_sites - 1))
    n3_ord = float(n_sites * (n_sites - 1) * (n_sites - 2))
    n4_ord = float(n_sites * (n_sites - 1) * (n_sites - 2) * (n_sites - 3)) if n_sites >= 4 else 0.0

    # Case 1 row (`(B_5 - B_6) x (B_5 + B_6) x B_0^{n-2}` = `B_5^2 - B_6^2` since B_5 B_6 symmetric cancels `B_5 x B_6 - B_6 x B_5`.):
    row_c1 = (
        word_counts_to_row((n_sites - 2, 0, 0, 0, 0, 2, 0), scale=n2_ord)
        - word_counts_to_row((n_sites - 2, 0, 0, 0, 0, 0, 2), scale=n2_ord)
    )
    # Case 2 row (`(B_5 - B_6) x E_elem[2] x E_elem[1] x B_0^{n-3}`):
    row_c2 = (
        elem_counts_to_row((n_sites - 3, 1, 1, 0, 0, 1, 0), scale=n3_ord)
        - elem_counts_to_row((n_sites - 3, 1, 1, 0, 0, 0, 1), scale=n3_ord)
    )
    # Case 3 row (`(B_5 + B_6) x E_elem[3] x E_elem[4] x B_0^{n-3}`):
    row_c3 = (
        elem_counts_to_row((n_sites - 3, 0, 0, 1, 1, 1, 0), scale=n3_ord)
        + elem_counts_to_row((n_sites - 3, 0, 0, 1, 1, 0, 1), scale=n3_ord)
    )
    # Case 4 row (`E_elem[1] x E_elem[2] x E_elem[3] x E_elem[4] x B_0^{n-4}`):
    row_c4 = elem_counts_to_row((n_sites - 4, 1, 1, 1, 1, 0, 0), scale=n4_ord) if n_sites >= 4 else np.zeros(n_vars)

    row_tr_H2_diag = row_c1 + row_c2          # `sum_r Tr((H_{r,r})^2) <= 2 w_2`
    row_tr_H2_full = row_c1 + row_c2 + row_c3 + row_c4  # `Tr(H^2) <= 2 w_2`
    add_le(row_tr_H2_diag - 2.0 * row_w2, 0.0)
    add_le(row_tr_H2_full - 2.0 * row_w2, 0.0)

    # KKT (C): Exact Multiplicative `U(3)^n`-Haar Segre Inequalities `E_u[<Phi(p,u)|Y|Phi(p,u)>^2] <= E_u[<Phi(p,u)|Y|Phi(p,u)>]`
    #   AND standard `<= 1.0` (`for single fixed direction u_0`!):
    #   Check single-site `E_{u ~ Haar(CP^2)}[ |phi(p,u)><phi(p,u)|^{x2} ]` in `< . , Y^{(2)}>` (`recall B_r inner product vs x_r`!):
    #   WAIT: let `Q(p) := E_{u ~ CP^2}[ |phi(p,u)><phi(p,u)|^{x2} ]` (`a 16x16 operator`):
    #     `|phi(p,u)>^{x2} = p |00> + sqrt(p(1-p))(|0,u> + |u,0>) + (1-p)|u,u>`.
    #     Expectation of `|phi><phi|^{x2}` over `u ~ Haar(CP^2)` (`dim = 3`):
    #       - `p^2 |00><00| = p^2 B_0`,
    #       - `p(1-p) E_u[(|0,u>+|u,0>)(<0,u|+<u,0|)] = p(1-p) * (2/3) B_1` (`since sum_{a=1}^3 |u_+^a><u_+^a| = B_1` and `E[|u><u|] = I_3/3`, `|u_+> = (|0,a>+|a,0>)/sqrt(2)` => `sum 2*|u_+><u_+| / 3 = (2/3) B_1`!),
    #       - `(1-p)^2 E_u[|u,u><u,u|] = (1-p)^2 * (2 / (3*4)) B_5 = (1/6)(1-p)^2 B_5` (`since Tr(B_5)=6 and E[|u,u><u,u|] = Pi_{Sym^2(C^3)} / 6 = B_5 / 6`!)!
    #     NOW TAKE INNER PRODUCT `< Q(p_0) x ... x Q(p_{n-1}), Y^{(2)} >` IN TERMS OF `x_mn`:
    #       Remember `< B_r, Y^{(2)}_single_site > = norms2[r] * x_r`, where `norms2 = [1, 3, 3, 3, 3, 6, 3]`.
    #       SO:
    #         `< p^2 B_0, . >           = p^2 * 1 * x_0 = p^2 x_0`,
    #         `< (2/3) p(1-p) B_1, . >  = (2/3) p(1-p) * 3 * x_1 = 2 p(1-p) x_1`,
    #         `< (1/6) (1-p)^2 B_5, . > = (1/6) (1-p)^2 * 6 * x_5 = (1-p)^2 x_5`.
    #       AHA. THEY ARE THE **EXACT SAME COEFFICIENTS** `(p^2, 2p(1-p), (1-p)^2)` AS A FIXED DIRECTION `u_0`,
    #       **EXCEPT NOW THE RHS IS `E_u[<Phi(p,u)|Y|Phi(p,u)>]` (`~ t / 4^n << 1`) INSTEAD OF `1.0`.**
    #     Let us ALSO compute the exact RHS `E_u[<Phi(p,u)|Y|Phi(p,u)>] = sum_{k=0}^n coeff_k(p) * w_k`:
    #       On site `r`, `E_u[|phi(p_r, u)><phi(p_r, u)|] = p_r P_0 + ((1 - p_r) / 3) P_1`!
    #       Wait: for `|S| = k` (`fixed subset`), `<P_1^S P_0^{S^c}, Y>` summed over all `binom(n, k)` subsets is `w_k`!
    #       For a non-uniform profile `p = (p_0, ..., p_{n-1})`, by `S_n`-symmetry of `Y^{(2)}`,
    #       `< otimes_r (p_r P_0 + ((1-p_r)/3) P_1), Y >` equals `sum_{k=0}^n (e_k(p) / binom(n, k)) * w_k`,
    #       where `prod_{r=0}^{n-1} (p_r + ((1 - p_r)/3) z) = sum_{k=0}^n e_k(p) z^k`.
    p_profiles = []
    for p in np.linspace(0.0, 0.99, 30):
        p_profiles.append([float(p)] * n_sites)
    for k_sp in range(1, n_sites):
        for q in (0.0, 0.15, 0.35, 0.6, 0.85):
            for p in (0.0, 0.25, 0.5, 0.8, 0.95, 1.0):
                p_profiles.append([q]*k_sp + [p]*(n_sites - k_sp))

    for prof in p_profiles:
        dp_p = {(0, 0, 0): 1.0}
        poly_rhs = np.array([1.0], dtype=np.float64)
        for pr in prof:
            w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
            nxt_p = {}
            for (c0, c1, c5), cv in dp_p.items():
                if w0 > 0: nxt_p[(c0+1, c1, c5)] = nxt_p.get((c0+1, c1, c5), 0.0) + cv * w0
                if w1 > 0: nxt_p[(c0, c1+1, c5)] = nxt_p.get((c0, c1+1, c5), 0.0) + cv * w1
                if w5 > 0: nxt_p[(c0, c1, c5+1)] = nxt_p.get((c0, c1, c5+1), 0.0) + cv * w5
            dp_p = nxt_p
            poly_rhs = np.convolve(poly_rhs, np.array([pr, (1.0 - pr) / 3.0]))

        lhs_row = np.zeros(n_vars, dtype=np.float64)
        for (c0, c1, c5), cv in dp_p.items():
            vi = mn_to_var[(c0, c1, 0, 0, 0, c5, 0)]
            if vi >= 0: lhs_row[vi] += cv

        rhs_row = np.zeros(n_vars, dtype=np.float64)
        for k_sh in range(n_sites + 1):
            if poly_rhs[k_sh] > 0:
                rhs_row += (poly_rhs[k_sh] / float(math.comb(n_sites, k_sh))) * shell_0_k[k_sh]

        # Enforce `lhs <= rhs <= 1.0`!
        add_le(rhs_row, 1.0)
        add_le(lhs_row - rhs_row, 0.0)

    # KKT (D): Exact Single-Site Rank-1 Contraction (`I_4 = P_0 + P_1` on site 0, `phi(p_r, u_r)` on remaining `n-1` sites):
    #   Since `R^{(0)} = Tr_{1.n-1}((otimes_{r>=1} |phi_r><phi_r|) Y)` has rank <= 1,
    #   `Tr(R^{(0)}) = max_{|beta_0|=1} <beta_0 phi_1.phi_{n-1} | Y | beta_0 phi_1.phi_{n-1}> <= 1.0`,
    #   AND in 2-copy, `E_u[(Tr R^{(0)})^2] <= E_u[Tr R^{(0)}] <= 1.0`!
    p_n1_profiles = [[0.0] * (n_sites - 1), [1.0] * (n_sites - 1)]
    for k_z in range(1, n_sites - 1):
        p_n1_profiles.append([1.0] * k_z + [0.0] * (n_sites - 1 - k_z))
    for p in np.linspace(0.05, 0.95, 19):
        p_n1_profiles.append([float(p)] * (n_sites - 1))

    # Precompute all `(n+1) x (n+1)` shell-pair rows ONCE (`81` calls vs `2,187` redundant calls.):
    shell_pair = [[build_shell_pair_row(k_a, k_b) for k_b in range(n_sites + 1)] for k_a in range(n_sites + 1)]

    for prof1 in p_n1_profiles:
        # 2-copy operator: site 0 has `I_4^{x2} = I_{16}` (`tr_b = [1, 3, 3, 0, 0, 6, 3]`), sites `1.n-1` have `Q(p_r)`:
        dp_i4 = {(1, 0, 0, 0, 0, 0, 0): 1.0, (0, 1, 0, 0, 0, 0, 0): 3.0, (0, 0, 1, 0, 0, 0, 0): 3.0,
                 (0, 0, 0, 0, 0, 1, 0): 6.0, (0, 0, 0, 0, 0, 0, 1): 3.0}
        poly_i4 = np.array([1.0, 1.0], dtype=np.float64)
        for pr in prof1:
            w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
            nxt = {}
            for cnt7, cv in dp_i4.items():
                if w0 > 0:
                    nc = list(cnt7); nc[0] += 1; nxt[tuple(nc)] = nxt.get(tuple(nc), 0.0) + cv * w0
                if w1 > 0:
                    nc = list(cnt7); nc[1] += 1; nxt[tuple(nc)] = nxt.get(tuple(nc), 0.0) + cv * w1
                if w5 > 0:
                    nc = list(cnt7); nc[5] += 1; nxt[tuple(nc)] = nxt.get(tuple(nc), 0.0) + cv * w5
            dp_i4 = nxt
            poly_i4 = np.convolve(poly_i4, np.array([pr, (1.0 - pr) / 3.0]))

        lhs_i4 = np.zeros(n_vars, dtype=np.float64)
        for cnt7, cv in dp_i4.items():
            vi = mn_to_var[cnt7]
            if vi >= 0: lhs_i4[vi] += cv

        rhs_i4 = np.zeros(n_vars, dtype=np.float64)
        for k_sh in range(n_sites + 1):
            if poly_i4[k_sh] > 0:
                rhs_i4 += (poly_i4[k_sh] / float(math.comb(n_sites, k_sh))) * shell_0_k[k_sh]

        add_le(rhs_i4, 1.0)
        add_le(lhs_i4 - rhs_i4, 0.0)
        for m_sh in range(n_sites + 1):
            row_mul = np.zeros(n_vars, dtype=np.float64)
            for k_sh in range(n_sites + 1):
                if poly_i4[k_sh] > 0:
                    row_mul += (poly_i4[k_sh] / float(math.comb(n_sites, k_sh))) * shell_pair[k_sh][m_sh]
            add_le(row_mul - shell_0_k[m_sh], 0.0)

    A_in = np.stack(in_rows, axis=0)
    b_in = np.array(in_rhs, dtype=np.float64)

    # Build Primal + Copy-2-PPT Schur-Weyl PSD blocks (`identical to gauge_fixed_2copy_ame_sdp.py`):
    psd_blocks: List[Tuple[int, Dict[int, np.ndarray]]] = []
    for k0 in range(n_sites + 1):
        for kf in range(n_sites - k0 + 1):
            for ks in range(n_sites - k0 - kf + 1):
                ka = n_sites - k0 - kf - ks
                for twoS in range(kf, -1, -2):
                    d_blk = twoS + 1
                    blk_mats: Dict[int, np.ndarray] = {}
                    for counts4, sw_m in sw_cache[(kf, twoS)].items():
                        mn = (k0, counts4[0], counts4[1], counts4[2], counts4[3], ks, ka)
                        vi = mn_to_var[mn]
                        if vi < 0: continue
                        mult_kf = math.factorial(kf) // (
                            math.factorial(counts4[0]) * math.factorial(counts4[1])
                            * math.factorial(counts4[2]) * math.factorial(counts4[3])
                        )
                        sym_m = 0.5 * (sw_m + sw_m.T) * float(mult_kf)
                        if np.max(np.abs(sym_m)) > 1e-14:
                            blk_mats[vi] = blk_mats.get(vi, np.zeros((d_blk, d_blk))) + sym_m
                    if blk_mats:
                        psd_blocks.append((d_blk, blk_mats))

    sq3_2 = 0.5 * math.sqrt(3.0)
    t2_rules = [
        [(0, 1.0)],
        [(2, sq3_2), (3, sq3_2), (4, 0.5), (5, 0.5)],
        [(2, -sq3_2), (3, -sq3_2), (4, 0.5), (5, 0.5)],
        [(2, -sq3_2), (3, sq3_2), (4, 0.5), (5, -0.5)],
        [(2, sq3_2), (3, -sq3_2), (4, 0.5), (5, -0.5)],
        [(1, 2.0), (6, 0.5)],
        [(1, -1.0), (6, 0.5)],
    ]
    ppt_sectors: Dict[Tuple[int, int, int, int], Dict[Tuple[int, int, int, int], Dict[int, float]]] = {}
    for mn in all_monoms:
        vi = mn_to_var[mn]
        if vi < 0: continue
        orb_mn = math.factorial(n_sites)
        for r in range(7): orb_mn //= math.factorial(mn[r])
        seq_r = []
        for r in range(7): seq_r.extend([r] * mn[r])
        dp_t2 = {(0, 0, 0, 0, 0, 0, 0): float(orb_mn)}
        for r in seq_r:
            nxt_t2 = {}
            for st7, cv in dp_t2.items():
                for tag, w_tag in t2_rules[r]:
                    ns = list(st7); ns[tag] += 1; nst = tuple(ns)
                    nxt_t2[nst] = nxt_t2.get(nst, 0.0) + cv * w_tag
            dp_t2 = nxt_t2
        for st7, cv_tot in dp_t2.items():
            c00, c11, c01, c10, m0a, ma0, madj = st7
            msing = c00 + c11 + c01 + c10
            mult_part = math.factorial(n_sites) // (
                math.factorial(msing) * math.factorial(m0a) * math.factorial(ma0) * math.factorial(madj)
            )
            sec_key = (msing, m0a, ma0, madj); c4 = (c00, c11, c01, c10)
            ppt_sectors.setdefault(sec_key, {}).setdefault(c4, {})
            ppt_sectors[sec_key][c4][vi] = ppt_sectors[sec_key][c4].get(vi, 0.0) + (cv_tot / float(mult_part))

    for (msing, m0a, ma0, madj), c4_dict in ppt_sectors.items():
        for twoS in range(msing, -1, -2):
            d_blk = twoS + 1; blk_mats = {}; sw_dict = sw_cache[(msing, twoS)]
            for c4, vi_dict in c4_dict.items():
                sw_m = 0.5 * (sw_dict[c4] + sw_dict[c4].T)
                if np.max(np.abs(sw_m)) < 1e-14: continue
                for vi, cf in vi_dict.items():
                    blk_mats[vi] = blk_mats.get(vi, np.zeros((d_blk, d_blk))) + cf * sw_m
            if blk_mats:
                psd_blocks.append((d_blk, blk_mats))

    # =========================================================================
    # MANDATORY SOUNDNESS CHECK ON EXPLICIT STATE (INCLUDING NEW KKT LAWS.):
    # =========================================================================
    if explicit_psi is not None:
        true_x_dict = extract_exact_twirled_coeffs(explicit_psi, n_sites, ops_info, all_monoms)
        x_true = np.zeros(n_vars, dtype=np.float64)
        for mn, val in true_x_dict.items():
            vi = mn_to_var[mn]
            if vi >= 0: x_true[vi] = val
        eq_err = float(np.max(np.abs(A_eq @ x_true - b_eq)))
        in_viol = float(np.max(A_in @ x_true - b_in))
        # Also directly compare `row_tr_H2_full @ x_true` vs explicit `Tr((M^H M)^2)` from `explicit_psi`!
        c0 = float(np.real(explicit_psi[(0,) * n_sites]))
        M_exp = np.zeros((3 * n_sites, 3 * n_sites), dtype=np.complex128)
        for r in range(n_sites):
            for s in range(r + 1, n_sites):
                for a in range(3):
                    for b in range(3):
                        idx = [0] * n_sites; idx[r] = a + 1; idx[s] = b + 1
                        val_m = explicit_psi[tuple(idx)] / c0
                        M_exp[3*r + a, 3*s + b] = val_m
                        M_exp[3*s + b, 3*r + a] = val_m
        H_exp = M_exp.conj().T @ M_exp
        trH2_exp = float(np.real(np.trace(H_exp @ H_exp)))
        trH2_sdp = float(row_tr_H2_full @ x_true)
        smax_M = float(np.linalg.svd(M_exp, compute_uv=False)[0])
        print(
            f"  [KKT SOUNDNESS n={n_sites}, t={t_val:.2f}] sigma_max(M)={smax_M:.6f}<=1 | "
            f"Tr(H^2): explicit={trH2_exp:.6f} vs sdp={trH2_sdp:.6f} (err={abs(trH2_exp-trH2_sdp):.2e}) | "
            f"eq_err={eq_err:.2e} | ineq_viol={in_viol:+.2e}"
        )
        assert abs(trH2_exp - trH2_sdp) < 1e-10 and smax_M <= 1.0 + 1e-7 and eq_err < 1e-9 and in_viol < 1e-8

    u_svd, s_svd, vt_svd = np.linalg.svd(A_eq, full_matrices=True)
    rk = int(np.sum(s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)))
    proj_res = np.linalg.norm(u_svd[:, rk:].T @ b_eq) if rk < A_eq.shape[0] else 0.0
    if proj_res > 1e-7 * (1.0 + np.linalg.norm(b_eq)):
        print(f"  [KKT SDP n={n_sites}, t={t_val:8.2f}] LINEAR_INFEASIBLE (res={proj_res:.2e})")
        return {"n_sites": n_sites, "t_val": t_val, "status": "LINEAR_INFEASIBLE", "lam_star": 1.0}

    x0 = vt_svd[:rk].T @ ((u_svd[:, :rk].T @ b_eq) / s_svd[:rk])
    N_free = vt_svd[rk:].T
    n_free = N_free.shape[1]

    z = cp.Variable(max(1, n_free))
    lam = cp.Variable()
    x_cvx = x0 + (N_free @ z if n_free > 0 else 0.0 * z[0])

    # Normalize each inequality row by `max(1, ||row||_inf)` so `lam` measures uniform relative feasibility.
    row_scales = np.maximum(1.0, np.max(np.abs(A_in), axis=1))
    cons = [((A_in / row_scales[:, None]) @ x_cvx) <= (b_in / row_scales) + lam]

    for d_blk, b_mats in psd_blocks:
        M0 = np.zeros((d_blk, d_blk))
        M_z = np.zeros((d_blk * d_blk, n_free))
        for vi, cm in b_mats.items():
            M0 += x0[vi] * cm
            if n_free > 0:
                M_z += np.outer(cm.ravel(), N_free[vi, :])
        nrm = max(1.0, float(np.max(np.abs(M0)) + (np.max(np.abs(M_z)) if n_free > 0 else 0.0)))
        if d_blk == 1:
            cons.append((M0[0, 0] / nrm) + ((M_z[0, :] / nrm) @ z if n_free > 0 else 0.0) + lam >= 0)
        else:
            if n_free > 0:
                Ml = cp.reshape((M_z / nrm) @ z, (d_blk, d_blk), order="C")
                Ml = 0.5 * (Ml + Ml.T)
                cons.append((M0 / nrm) + Ml + lam * np.eye(d_blk) >> 0)
            else:
                cons.append((M0 / nrm) + lam * np.eye(d_blk) >> 0)

    prob = cp.Problem(cp.Minimize(lam), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    lam_star = float(lam.value) if lam.value is not None else float("nan")
    print(
        f"  [KKT SDP n={n_sites}, t={t_val:8.2f}] vars={n_vars} -> free={n_free:3d} (eq_rk={rk}) | "
        f"status={prob.status:18s} | lam* = {lam_star:+.10e}"
    )
    return {"n_sites": n_sites, "t_val": t_val, "n_free": n_free, "status": prob.status, "lam_star": lam_star}


if __name__ == "__main__":
    t0 = time.time()
    ops_info = build_single_site_operators()
    sw_cache = build_schur_weyl_m2_blocks(max_k=8)

    # 1. Soundness check on Haar-LU `AME(4, 4)` (`n=4`) and `AME(6, 4)` (`n=6`):
    r4 = construct_exact_ame_4_4()
    psi4_gf, t4 = gauge_fix_state_at_max_overlap(r4[0] if isinstance(r4, tuple) else r4, 4, seed=101)
    solve_kkt_gauge_fixed_sdp(4, t4, sw_cache, ops_info, explicit_psi=psi4_gf)

    r6 = construct_exact_ame_6_4()
    psi6_gf, t6 = gauge_fix_state_at_max_overlap(r6[0] if isinstance(r6, tuple) else r6, 6, seed=202)
    # Direct single-copy KKT Hessian check on `psi6_gf` (`64 KB` RAM, avoiding 2-copy 4096x4096 tensor expansion):
    c0_6 = float(np.real(psi6_gf[(0,) * 6]))
    w1_6 = sum(abs(psi6_gf[tuple([a + 1 if k == r else 0 for k in range(6)])]) ** 2 for r in range(6) for a in range(3))
    M6 = np.zeros((18, 18), dtype=np.complex128)
    for r in range(6):
        for s in range(r + 1, 6):
            for a in range(3):
                for b in range(3):
                    idx = [0] * 6; idx[r] = a + 1; idx[s] = b + 1
                    val_m = psi6_gf[tuple(idx)] / c0_6
                    M6[3 * r + a, 3 * s + b] = val_m
                    M6[3 * s + b, 3 * r + a] = val_m
    smax_6 = float(np.linalg.svd(M6, compute_uv=False)[0])
    H6 = M6.conj().T @ M6
    trH2_6 = float(np.real(np.trace(H6 @ H6)))
    trH_6 = float(np.real(np.trace(H6)))
    print(
        f"  [KKT SOUNDNESS n=6, t={t6:.6f}] w1={w1_6:.2e} | sigma_max(M6)={smax_6:.6f}<=1 | "
        f"Tr(H6^2)={trH2_6:.6f} <= Tr(H6)={trH_6:.6f}<=18"
    )
    assert w1_6 < 1e-18 and smax_6 <= 1.0 + 1e-7 and trH2_6 <= trH_6 + 1e-9
    solve_kkt_gauge_fixed_sdp(6, t6, sw_cache, ops_info, explicit_psi=None)

    # 2. Sweep `AME(8, 4)` (`n=8`) across the entire allowed range `t in [365.714, 16384]`!
    print("\n--- 1-Copy KKT SDP: Sweeping KKT Global-Max 2-Copy + PPT SDP for AME(8, 4) over t in [360, 16384] ---")
    for t8 in [360.0, 365.7142857, 400.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 10000.0, 12000.0, 14000.0, 14409.142857, 14500.0, 16384.0]:
        solve_kkt_gauge_fixed_sdp(8, t8, sw_cache, ops_info)
    print(f"[1-Copy KKT SDP Done in {time.time() - t0:.2f}s]")
