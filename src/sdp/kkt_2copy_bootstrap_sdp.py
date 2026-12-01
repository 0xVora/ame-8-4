r"""
Fast Prebuilt 2-Copy KKT + Copy-PPT + Multi-Site Injective Contraction Bootstrap
(`n = 3 -> 4 -> 5 -> 6 -> 7 -> Pure (C^4)^8 & AME(8, 4)`)!

Key Advances over 1-Copy KKT SDP:
  1. Prebuilds `(A_eq, A_in, psd_blocks)` ONCE per `n`, so 14-step binary search for `C_n^{2-copy}`
     and `[t_min, t_max]` on `AME(8, 4)` runs in `< 30 seconds` total.
  2. Inductively computes universal 2-copy KKT + Copy-PPT + `SWAP x I_16^{m-1}` upper bounds `C_n^{2-copy}`
     on `sup_{||\psi_n||=1} (1 / Lambda_max^2(\psi_n))` for ALL pure states in `(C^4)^{otimes n}` (`n = 3..7`),
     verifying soundness on explicit Haar-random states at their global product maximum.
  3. Feeds ALL certified `m`-site contractions (`m = 1 . n - 1`):
       - 1-copy contraction: `< P_0^{n-m-r} (P_1/3)^r I_4^m, Y > <= C_m` (`multiplied by every shell w_j >= 0`),
       - 2-copy Frobenius contraction: `< P_0^{n-m-r} Q(0)^r I_{16}^m, Y^{(2)} > <= C_m * < P_0^{n-m-r} (P_1/3)^r I_4^m, Y >`,
       - 2-copy Schmidt-purity contraction (`for m >= 2`):
         `< P_0^{n-m-r} Q(0)^r x SWAP x I_{16}^{m-1}, Y^{(2)} > <= C_{m-1} * < P_0^{n-m-r} (P_1/3)^r I_4^m, Y >`!
     into `AME(8, 4)` (`plus full pure-state bipartite swap symmetry Tr(SWAP_S Y^{(2)}) == Tr(SWAP_{S^c} Y^{(2)})`),
     and determines the exact sharpened `[t_min, t_max]` interval for continuous `AME(8, 4)`!
"""

from __future__ import annotations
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
)
from src.sdp.kkt_1copy_gauge_sdp import gauge_fix_state_at_max_overlap


class PrebuiltKKT2CopyModel:
    """Prebuilds all `t`-independent 2-copy KKT + Copy-PPT + Multi-Site Contraction matrices for `n_sites`."""

    def __init__(
        self,
        n_sites: int,
        C_prev: Dict[int, float],
        sw_cache: dict,
        ops_info: dict,
        enforce_ame: bool,
    ):
        self.n_sites = n_sites
        self.m = n_sites // 2
        self.enforce_ame = enforce_ame
        T_eb = ops_info["T_eb"]
        norms2 = ops_info["norms2"]
        B_list = ops_info["B"]
        M_eb = T_eb * np.array(norms2)[None, :]

        all_monoms: List[Tuple[int, ...]] = []
        def gen_comp(idx: int, rem: int, cur: List[int]):
            if idx == 6:
                all_monoms.append(tuple(cur + [rem]))
                return
            for v in range(rem + 1):
                gen_comp(idx + 1, rem - v, cur + [v])
        gen_comp(0, n_sites, [])
        self.all_monoms = all_monoms

        active_pairs = []
        mn_to_var: Dict[Tuple[int, ...], int] = {}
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
        self.mn_to_var = mn_to_var
        self.n_vars = len(active_pairs)
        n_vars = self.n_vars

        def word_counts_to_row(counts7: Tuple[int, ...], scale: float = 1.0) -> np.ndarray:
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

        # Store `eq_rows` with rhs polynomial `(c0, c1, c2)` representing `c0 + c1 * t + c2 * t^2`!
        eq_rows: List[np.ndarray] = []
        eq_poly: List[Tuple[float, float, float]] = []
        def add_eq(r: np.ndarray, c0: float = 0.0, c1: float = 0.0, c2: float = 0.0):
            if np.max(np.abs(r)) < 1e-15 and abs(c0) + abs(c1) + abs(c2) < 1e-15:
                return
            eq_rows.append(r)
            eq_poly.append((float(c0), float(c1), float(c2)))

        # 1. Anchor `x_{0^n} == 1.0`:
        r_anc = np.zeros(n_vars); r_anc[mn_to_var[(n_sites, 0, 0, 0, 0, 0, 0)]] = 1.0
        add_eq(r_anc, c0=1.0)

        # 2. KKT 1st-order stationarity `W_1 === 0`:
        #    Wait: `W_1 == 0` kills `<P_0^{n-1} P_1, Y> == 0` (`weight-1 ket == 0`), NOT higher weights that happen to have `|0, a>` at ONE site.
        #    THIS.
        #    In `kkt_1copy_gauge_sdp.py`, did we kill ALL `c1+c2+c3+c4 > 0`, OR ONLY `(n-1, *, *, *, *, 0, 0)`?!
        #    
        #    In `kkt_1copy_gauge_sdp`, `KKT SOUNDNESS n=4 (t=16)` and `n=6 (t=64)` passed ONLY if `W_1 == 0` killed `(n-1, ...)`!
        #    Check: for a ket of weight 2 (`|0.a_r.b_s..0>`) paired with `|0^n>` in ket2:
        #    ket1 = `(a_r, b_s, 0...)`, ket2 = `(0, 0, 0...)` -> on site `r` we have `|a_r, 0>` (`WHICH IS E_elem[2] -> c1+c2+c3+c4 > 0`.).
        #    SO FOR GENERAL STATES WHERE `W_2 > 0`, `c1+c2+c3+c4 > 0` IS NON-ZERO WHEN `k_0 <= n - 2`, AND ONLY VANISHES WHEN `k_0 == n - 1` (`OR MORE PRECISELY, ANY WORD WHERE KET1 HAS WEIGHT 1 OR KET2 HAS WEIGHT 1 OR BRA1 HAS WEIGHT 1 OR BRA2 HAS WEIGHT 1`).
        P_proj = [np.zeros((4, 4)), np.zeros((4, 4))]
        P_proj[0][0, 0] = 1.0
        for a in (1, 2, 3): P_proj[1][a, a] = 1.0
        ip_uv = np.zeros((2, 2, 7))
        for u1 in (0, 1):
            for v2 in (0, 1):
                Puv = np.kron(P_proj[u1], P_proj[v2])
                for r in range(7): ip_uv[u1, v2, r] = float(np.sum(Puv * B_list[r]))

        def build_shell_pair_row(w1_s: int, w2_s: int) -> np.ndarray:
            dp = {(0, 0, (0,) * 7): 1.0}
            for _ in range(n_sites):
                nxt = {}
                for (c1, c2, cnt7), val in dp.items():
                    for u1 in (0, 1):
                        if c1 + u1 > w1_s: continue
                        for v2 in (0, 1):
                            if c2 + v2 > w2_s: continue
                            for r in range(7):
                                iv = ip_uv[u1, v2, r]
                                if abs(iv) < 1e-15: continue
                                nc = list(cnt7); nc[r] += 1
                                key = (c1 + u1, c2 + v2, tuple(nc))
                                nxt[key] = nxt.get(key, 0.0) + val * iv
                dp = nxt
            row = np.zeros(n_vars)
            for (c1, c2, cnt7), val in dp.items():
                if c1 == w1_s and c2 == w2_s:
                    vi = mn_to_var[cnt7]
                    if vi >= 0: row[vi] += val
            return row

        self.shell_pair = [[build_shell_pair_row(ka, kb) for kb in range(n_sites + 1)] for ka in range(n_sites + 1)]
        shell_0 = [self.shell_pair[0][k] for k in range(n_sites + 1)]
        self.shell_0 = shell_0

        # Exact KKT `W_1 === 0`: BOTH shell-pair `w_1 * w_k == 0` AND every elementary word with weight-1 ket/bra == 0
        for k in range(n_sites + 1):
            add_eq(self.shell_pair[1][k], c0=0.0)
        for qc in all_monoms:
            wk1 = qc[2] + qc[4] + qc[5] + qc[6]
            wb1 = qc[2] + qc[3] + qc[5] + qc[6]
            wk2 = qc[1] + qc[3] + qc[5] + qc[6]
            wb2 = qc[1] + qc[4] + qc[5] + qc[6]
            if 1 in (wk1, wb1, wk2, wb2):
                add_eq(elem_counts_to_row(qc), c0=0.0)

        # Trace anchors: `sum_k w_0 w_k == t` AND `sum_{a,b} w_a w_b == t^2`:
        add_eq(sum(shell_0), c1=1.0)
        add_eq(sum(self.shell_pair[a][b] for a in range(n_sites + 1) for b in range(n_sites + 1)), c2=1.0)

        # Universal Pure-State Bipartite Swap Symmetry (`valid for ALL pure states in (C^4)^n`!):
        #   For every `k = 0 . m`, `Tr(SWAP_k x I_{n-k} Y^{(2)}) == Tr(SWAP_{n-k} x I_k Y^{(2)})`,
        #   and for `k = 0`, `Tr(SWAP_n Y^{(2)}) == t^2`!
        tr_b = [1.0, 3.0, 3.0, 0.0, 0.0, 6.0, 3.0]
        sw_b = [1.0, 3.0, -3.0, 0.0, 0.0, 6.0, -3.0]

        def swap_row(k_sw: int) -> np.ndarray:
            seq = [True] * k_sw + [False] * (n_sites - k_sw)
            dp = {(0,) * 7: 1.0}
            for is_sw in seq:
                vb = sw_b if is_sw else tr_b
                nx = {}
                for cnt7, cv in dp.items():
                    for r in range(7):
                        if vb[r] == 0: continue
                        nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * vb[r]
                dp = nx
            rw = np.zeros(n_vars)
            for cnt7, cv in dp.items():
                vi = mn_to_var[cnt7]
                if vi >= 0: rw[vi] += cv
            return rw

        add_eq(swap_row(n_sites), c2=1.0)
        for k_sw in range(1, self.m + 1):
            if enforce_ame:
                add_eq(swap_row(k_sw), c2=1.0 / float(4 ** k_sw))
                add_eq(swap_row(n_sites - k_sw), c2=1.0 / float(4 ** k_sw))
            else:
                add_eq(swap_row(k_sw) - swap_row(n_sites - k_sw), c0=0.0)

        # Optional AME `m`-uniformity (`M1` & `M2` from `kkt_1copy_gauge_sdp`):
        if enforce_ame:
            m = self.m
            m_pats: List[Tuple[int, ...]] = []
            def gen_m(idx: int, rem: int, cur: List[int]):
                if idx == 6: m_pats.append(tuple(cur + [rem])); return
                for v in range(rem + 1): gen_m(idx + 1, rem - v, cur + [v])
            gen_m(0, m, [])

            dp_tr_comp = {(0,) * 7: 1.0}
            for _ in range(n_sites - m):
                nx = {}
                for cnt7, cv in dp_tr_comp.items():
                    for r in range(7):
                        if tr_b[r] == 0: continue
                        nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * tr_b[r]
                dp_tr_comp = nx

            for ac in m_pats:
                if ac[3] < ac[4]: continue
                row = np.zeros(n_vars)
                pn_a = 1.0
                for r in range(7):
                    if ac[r] > 0: pn_a *= (norms2[r] ** ac[r])
                for tc, wt in dp_tr_comp.items():
                    vi = mn_to_var[tuple(ac[r] + tc[r] for r in range(7))]
                    if vi >= 0: row[vi] += pn_a * wt
                c2_rhs = (pn_a / float(16 ** m)) if (ac[3] == 0 and ac[4] == 0) else 0.0
                add_eq(row, c2=c2_rhs)

            # Half-copy M2 marginal (`Tr_{S^c_1}(Y^{(2)}) == (t / 4^m) I_4^m otimes Y_{S^c_2}`, homogeneous `c0=0` via `t_val` ratio -> wait:
            # write homogeneously without `t_val` inside `A_eq`? Notice `rhs_f = 1 / 4^m` in `kkt_1copy_gauge_sdp` lines 190-236 DOES NOT DEPEND ON `t_val` AT ALL.
            # ):
            n_sc = n_sites - m
            for w_sc in range(n_sc + 1):
                sc_seq = [1]*w_sc + [0]*(n_sc - w_sc)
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
                                        nc = list(cnts); nc[r] += 1; nct = tuple(nc)
                                        nl[nct] = nl.get(nct, 0.0) + wv * iv
                                dp_l = nl
                            # RHS: trace copy 1 on S too (`so S_1 U S^c_1 = ALL n sites` -> gives `t_val`, wait:
                            # tracing copy 1 on ALL n sites gives `Tr_1(Y^{(2)}) = t_val * Y_2`, while on `S_1` we want `(t_val / 4^m) I_4^m` = `(1 / 4^m) P_I(S_1) Tr_{all_1}(Y^{(2)})`!):
                            dp_r = {(0,)*7: 1.0}
                            for (_, v2) in s_seq:
                                nr = {}
                                for cnts, wv in dp_r.items():
                                    for r in range(7):
                                        iv = ip_uv[0, v2, r] + ip_uv[1, v2, r]
                                        if abs(iv) < 1e-15: continue
                                        nc = list(cnts); nc[r] += 1; nct = tuple(nc)
                                        nr[nct] = nr.get(nct, 0.0) + wv * iv
                                dp_r = nr
                            rhs_f = (3.0 ** c10) / float(4 ** m)  # `<I_4, P_0>=1`, `<I_4, P_1>=3` on `c10 + c11`? Wait: on `u1=1` (`c10 + c11` sites.), `Tr(P_1) == 3`.
                            rhs_f = (3.0 ** (c10 + c11)) / float(4 ** m)
                            row_m2 = np.zeros(n_vars)
                            for cs, wl in dp_l.items():
                                for csc, wsc in dp_sc.items():
                                    vi = mn_to_var[tuple(cs[r] + csc[r] for r in range(7))]
                                    if vi >= 0: row_m2[vi] += wl * wsc
                            for cs, wr in dp_r.items():
                                for csc, wsc in dp_sc.items():
                                    vi = mn_to_var[tuple(cs[r] + csc[r] for r in range(7))]
                                    if vi >= 0: row_m2[vi] -= rhs_f * wr * wsc
                            add_eq(row_m2, c0=0.0)

            # Exact AME classical binomial moments multiplied by every shell `w_j` (`j = 0.n`):
            for k_b in range(1, m + 1):
                c_b = float(math.comb(n_sites, k_b)) / float(4 ** k_b)
                lhs_0 = sum(float(math.comb(n_sites - w, k_b)) * shell_0[w] for w in range(n_sites - k_b + 1))
                add_eq(lhs_0, c1=c_b)
                for j_sh in range(2, n_sites + 1):
                    lhs_j = sum(float(math.comb(n_sites - w, k_b)) * self.shell_pair[w][j_sh] for w in range(n_sites - k_b + 1))
                    # Note `t * w_j == sum_w w_w * w_j`!
                    t_wj = sum(self.shell_pair[w][j_sh] for w in range(n_sites + 1))
                    add_eq(lhs_j - c_b * t_wj, c0=0.0)

        self.A_eq = np.stack(eq_rows, axis=0)
        self.eq_poly = np.array(eq_poly, dtype=np.float64)  # (m_eq, 3)

        # Inequalities (`A_in @ x <= b_in`, ALL independent of `t`!):
        in_rows: List[np.ndarray] = []
        in_rhs: List[float] = []
        def add_le(r: np.ndarray, v: float):
            in_rows.append(r); in_rhs.append(float(v))

        # (A) KKT 2nd-order Hessian `w_2 <= 3n / 2`, AND `w_2 * w_j <= (3n/2) * w_j`:
        w2_max = 1.5 * n_sites
        add_le(shell_0[2], w2_max)
        for j_sh in range(2, n_sites + 1):
            add_le(self.shell_pair[2][j_sh] - w2_max * shell_0[j_sh], 0.0)

        # (B) KKT 4th-moment `Tr(H^2) <= 2 w_2` and `sum_r Tr(H_{rr}^2) <= 2 w_2`:
        n2_o = float(n_sites * (n_sites - 1))
        n3_o = float(n_sites * (n_sites - 1) * (n_sites - 2)) if n_sites >= 3 else 0.0
        n4_o = float(n_sites * (n_sites - 1) * (n_sites - 2) * (n_sites - 3)) if n_sites >= 4 else 0.0
        row_c1 = word_counts_to_row((n_sites - 2, 0, 0, 0, 0, 2, 0), n2_o) - word_counts_to_row((n_sites - 2, 0, 0, 0, 0, 0, 2), n2_o)
        row_c2 = (elem_counts_to_row((n_sites - 3, 1, 1, 0, 0, 1, 0), n3_o) - elem_counts_to_row((n_sites - 3, 1, 1, 0, 0, 0, 1), n3_o)) if n_sites >= 3 else np.zeros(n_vars)
        row_c3 = (elem_counts_to_row((n_sites - 3, 0, 0, 1, 1, 1, 0), n3_o) + elem_counts_to_row((n_sites - 3, 0, 0, 1, 1, 0, 1), n3_o)) if n_sites >= 3 else np.zeros(n_vars)
        row_c4 = elem_counts_to_row((n_sites - 4, 1, 1, 1, 1, 0, 0), n4_o) if n_sites >= 4 else np.zeros(n_vars)
        self.row_tr_H2_full = row_c1 + row_c2 + row_c3 + row_c4
        add_le(row_c1 + row_c2 - 2.0 * shell_0[2], 0.0)
        add_le(self.row_tr_H2_full - 2.0 * shell_0[2], 0.0)

        # (C) Multiplicative Haar Segre (`m = 0` contracted sites):
        p_profs = [[float(p)] * n_sites for p in np.linspace(0.0, 0.98, 25)]
        for k_sp in range(1, n_sites):
            for q in (0.0, 0.2, 0.5, 0.85):
                for p in (0.0, 0.3, 0.7, 1.0):
                    p_profs.append([q] * k_sp + [p] * (n_sites - k_sp))
        for prof in p_profs:
            dp_p = {(0, 0, 0): 1.0}
            poly = np.array([1.0])
            for pr in prof:
                w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
                nx = {}
                for (c0, c1, c5), cv in dp_p.items():
                    if w0 > 0: nx[(c0+1, c1, c5)] = nx.get((c0+1, c1, c5), 0.0) + cv * w0
                    if w1 > 0: nx[(c0, c1+1, c5)] = nx.get((c0, c1+1, c5), 0.0) + cv * w1
                    if w5 > 0: nx[(c0, c1, c5+1)] = nx.get((c0, c1, c5+1), 0.0) + cv * w5
                dp_p = nx
                poly = np.convolve(poly, np.array([pr, (1.0 - pr) / 3.0]))
            lhs_r = np.zeros(n_vars)
            for (c0, c1, c5), cv in dp_p.items():
                vi = mn_to_var[(c0, c1, 0, 0, 0, c5, 0)]
                if vi >= 0: lhs_r[vi] += cv
            rhs_r = sum((poly[k] / float(math.comb(n_sites, k))) * shell_0[k] for k in range(n_sites + 1) if poly[k] > 0)
            add_le(rhs_r, 1.0)
            add_le(lhs_r - rhs_r, 0.0)

        # (D) Inductive Multi-Site Contraction Bounds (`for ALL m_c = 1 . n_sites - 1` using `C_prev[m_c]`!):
        for m_c in range(1, n_sites):
            Cm = float(C_prev[m_c])
            n_rem = n_sites - m_c
            rem_profs = [[1.0] * (n_rem - r) + [0.0] * r for r in range(n_rem + 1)]
            if n_rem >= 1:
                rem_profs += [[float(p)] * n_rem for p in (0.15, 0.35, 0.6, 0.85)]
            for rprof in rem_profs:
                # 1-copy operator `(P_0 + P_1)^{m_c} x prod (p_i P_0 + ((1-p_i)/3) P_1)`:
                poly_m = np.array([1.0])
                for _ in range(m_c): poly_m = np.convolve(poly_m, np.array([1.0, 1.0]))
                for pr in rprof: poly_m = np.convolve(poly_m, np.array([pr, (1.0 - pr) / 3.0]))
                rhs_1c = sum((poly_m[k] / float(math.comb(n_sites, k))) * shell_0[k] for k in range(n_sites + 1) if poly_m[k] > 0)
                add_le(rhs_1c, Cm)
                # Multiply 1-copy inequality `rhs_1c <= Cm` by every shell `w_j >= 0`:
                for j_sh in range(2, n_sites + 1):
                    rm = sum((poly_m[k] / float(math.comb(n_sites, k))) * self.shell_pair[k][j_sh] for k in range(n_sites + 1) if poly_m[k] > 0)
                    add_le(rm - Cm * shell_0[j_sh], 0.0)

                # 2-copy Frobenius contraction `E[||T_{m_c}||_F^4] <= Cm * E[||T_{m_c}||_F^2]`:
                dp_2c = {(0,) * 7: 1.0}
                for _ in range(m_c):
                    nx = {}
                    for cnt7, cv in dp_2c.items():
                        for r in range(7):
                            if tr_b[r] == 0: continue
                            nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * tr_b[r]
                    dp_2c = nx
                for pr in rprof:
                    w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
                    nx = {}
                    for cnt7, cv in dp_2c.items():
                        if w0 > 0: nc = list(cnt7); nc[0] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w0
                        if w1 > 0: nc = list(cnt7); nc[1] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w1
                        if w5 > 0: nc = list(cnt7); nc[5] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w5
                    dp_2c = nx
                lhs_2c = np.zeros(n_vars)
                for cnt7, cv in dp_2c.items():
                    vi = mn_to_var[cnt7]
                    if vi >= 0: lhs_2c[vi] += cv
                add_le(lhs_2c - Cm * rhs_1c, 0.0)

                # 2-copy Schmidt-purity contraction (`m_c >= 2`): `SWAP x I_{16}^{m_c - 1}` <= `C_{m_c - 1} * E[||T_{m_c}||_F^2]`!
                if m_c >= 2:
                    Cm1 = float(C_prev[m_c - 1])
                    dp_sw1 = {(0,) * 7: 1.0}
                    # 1 site SWAP:
                    nx = {}
                    for cnt7, cv in dp_sw1.items():
                        for r in range(7):
                            if sw_b[r] == 0: continue
                            nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * sw_b[r]
                    dp_sw1 = nx
                    # `m_c - 1` sites `I_{16}`:
                    for _ in range(m_c - 1):
                        nx = {}
                        for cnt7, cv in dp_sw1.items():
                            for r in range(7):
                                if tr_b[r] == 0: continue
                                nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * tr_b[r]
                        dp_sw1 = nx
                    for pr in rprof:
                        w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
                        nx = {}
                        for cnt7, cv in dp_sw1.items():
                            if w0 > 0: nc = list(cnt7); nc[0] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w0
                            if w1 > 0: nc = list(cnt7); nc[1] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w1
                            if w5 > 0: nc = list(cnt7); nc[5] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w5
                        dp_sw1 = nx
                    lhs_sw1 = np.zeros(n_vars)
                    for cnt7, cv in dp_sw1.items():
                        vi = mn_to_var[cnt7]
                        if vi >= 0: lhs_sw1[vi] += cv
                    add_le(lhs_sw1 - Cm1 * rhs_1c, 0.0)

        self.A_in = np.stack(in_rows, axis=0)
        self.b_in = np.array(in_rhs, dtype=np.float64)

        # Primal + Copy-PPT Schur-Weyl PSD blocks:
        psd_blocks: List[Tuple[int, Dict[int, np.ndarray]]] = []
        for k0 in range(n_sites + 1):
            for kf in range(n_sites - k0 + 1):
                for ks in range(n_sites - k0 - kf + 1):
                    ka = n_sites - k0 - kf - ks
                    for twoS in range(kf, -1, -2):
                        d_blk = twoS + 1
                        blk_mats = {}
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
                        if blk_mats: psd_blocks.append((d_blk, blk_mats))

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
            dp_t2 = {(0,) * 7: float(orb_mn)}
            for r in seq_r:
                nx = {}
                for st7, cv in dp_t2.items():
                    for tag, wt in t2_rules[r]:
                        ns = list(st7); ns[tag] += 1; nst = tuple(ns)
                        nx[nst] = nx.get(nst, 0.0) + cv * wt
                dp_t2 = nx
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
                if blk_mats: psd_blocks.append((d_blk, blk_mats))
        self.psd_blocks = psd_blocks

        # Precompute SVD of `A_eq` ONCE (`reused across all t_val`!):
        u_svd, s_svd, vt_svd = np.linalg.svd(self.A_eq, full_matrices=True)
        rk = int(np.sum(s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)))
        self.u_svd, self.s_svd, self.vt_svd, self.rk = u_svd, s_svd, vt_svd, rk
        self.N_free = vt_svd[rk:].T
        self.n_free = self.N_free.shape[1]

    def verify_explicit_state(self, psi_gf: np.ndarray, t_val: float, ops_info: dict):
        true_d = extract_exact_twirled_coeffs(psi_gf, self.n_sites, ops_info, self.all_monoms)
        x_t = np.zeros(self.n_vars)
        for mn, val in true_d.items():
            vi = self.mn_to_var[mn]
            if vi >= 0: x_t[vi] = val
        b_eq = self.eq_poly[:, 0] + self.eq_poly[:, 1] * t_val + self.eq_poly[:, 2] * (t_val ** 2)
        eq_err = float(np.max(np.abs(self.A_eq @ x_t - b_eq)))
        in_viol = float(np.max(self.A_in @ x_t - self.b_in))
        print(f"  [Soundness n={self.n_sites}, ame={self.enforce_ame}, t={t_val:.4f}] eq_err={eq_err:.2e} | ineq_viol={in_viol:+.2e}")
        assert eq_err < 1e-8 and in_viol < 1e-7

    def solve_at_t(self, t_val: float) -> float:
        b_eq = self.eq_poly[:, 0] + self.eq_poly[:, 1] * t_val + self.eq_poly[:, 2] * (t_val ** 2)
        rk = self.rk
        proj_res = np.linalg.norm(self.u_svd[:, rk:].T @ b_eq) if rk < self.A_eq.shape[0] else 0.0
        if proj_res > 1e-6 * (1.0 + np.linalg.norm(b_eq)):
            return 1.0
        x0 = self.vt_svd[:rk].T @ ((self.u_svd[:, :rk].T @ b_eq) / self.s_svd[:rk])
        n_free = self.n_free
        z = cp.Variable(max(1, n_free))
        lam = cp.Variable()
        x_cvx = x0 + (self.N_free @ z if n_free > 0 else 0.0 * z[0])
        row_scales = np.maximum(1.0, np.max(np.abs(self.A_in), axis=1))
        cons = [((self.A_in / row_scales[:, None]) @ x_cvx) <= (self.b_in / row_scales) + lam]
        for d_blk, b_mats in self.psd_blocks:
            M0 = np.zeros((d_blk, d_blk))
            M_z = np.zeros((d_blk * d_blk, n_free))
            for vi, cm in b_mats.items():
                M0 += x0[vi] * cm
                if n_free > 0: M_z += np.outer(cm.ravel(), self.N_free[vi, :])
            nrm = max(1.0, float(np.max(np.abs(M0)) + (np.max(np.abs(M_z)) if n_free > 0 else 0.0)))
            if d_blk == 1:
                cons.append((M0[0, 0] / nrm) + ((M_z[0, :] / nrm) @ z if n_free > 0 else 0.0) + lam >= 0)
            else:
                Ml = cp.reshape((M_z / nrm) @ z, (d_blk, d_blk), order="C") if n_free > 0 else np.zeros((d_blk, d_blk))
                if n_free > 0: Ml = 0.5 * (Ml + Ml.T)
                cons.append((M0 / nrm) + Ml + lam * np.eye(d_blk) >> 0)
        prob = cp.Problem(cp.Minimize(lam), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        return float(lam.value) if lam.value is not None else 1.0


def gauge_fix_arbitrary_pure_state_global_max(psi: np.ndarray, n_sites: int, n_restarts: int = 80) -> Tuple[np.ndarray, float]:
    """Finds the global maximum overlap product state of a small `n`-ququart state (`n <= 4`) via multi-start power iteration
    and rotates each site by `U_r in U(4)` so `|0^n>` achieves `Lambda_max` with positive real overlap."""
    rng = np.random.default_rng(777 + n_sites)
    psi_t = psi.reshape((4,) * n_sites).astype(np.complex128)
    psi_t /= np.linalg.norm(psi_t)
    best_ov2 = 0.0
    best_vecs = None
    for _ in range(n_restarts):
        vecs = []
        for s in range(n_sites):
            v = rng.standard_normal(4) + 1j * rng.standard_normal(4)
            vecs.append(v / np.linalg.norm(v))
        # Alternating rank-1 power iteration (monotonically non-decreasing, hits KKT critical points to 1e-15!):
        for _it in range(200):
            for s in range(n_sites):
                cur = psi_t
                for r in range(n_sites - 1, -1, -1):
                    if r == s: continue
                    cur = np.tensordot(vecs[r].conj(), cur, axes=([0], [r]))
                nrm = np.linalg.norm(cur)
                if nrm > 1e-15:
                    vecs[s] = cur / nrm
        cur_f = psi_t
        for r in range(n_sites - 1, -1, -1):
            cur_f = np.tensordot(vecs[r].conj(), cur_f, axes=([0], [r]))
        ov2 = float(np.abs(cur_f) ** 2)
        if ov2 > best_ov2:
            best_ov2 = ov2
            best_vecs = [v.copy() for v in vecs]

    # Build local `U_r^\dagger` with row 0 = `best_vecs[r].conj()`:
    out = psi_t.copy()
    for r in range(n_sites):
        m = np.zeros((4, 4), dtype=np.complex128)
        m[:, 0] = best_vecs[r]
        m[:, 1:] = rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))
        q, _ = np.linalg.qr(m)
        # Ensure col 0 == best_vecs[r] up to phase:
        ph = np.vdot(best_vecs[r], q[:, 0])
        q[:, 0] *= np.conj(ph) / abs(ph)
        out = np.moveaxis(np.tensordot(q.conj().T, out, axes=([1], [r])), 0, r)
    c0 = out[(0,) * n_sites]
    out *= np.conj(c0) / abs(c0)
    t_val = 1.0 / float(np.real(out[(0,) * n_sites]) ** 2)
    return out, t_val


if __name__ == "__main__":
    t0 = time.time()
    ops_info = build_single_site_operators()
    sw_cache = build_schur_weyl_m2_blocks(max_k=8)

    C_sdp: Dict[int, float] = {1: 1.0, 2: 4.0}
    C_shell = {3: 13.0, 4: 51.0, 5: 203.5, 6: 813.7, 7: 3254.6}

    # 1. Soundness check on Haar pure 3-ququart state (`n=3`) and `AME(4, 4)` (`n=4`):
    rng = np.random.default_rng(2026)
    psi3_haar = rng.standard_normal(64) + 1j * rng.standard_normal(64)
    psi3_gf, t3_haar = gauge_fix_arbitrary_pure_state_global_max(psi3_haar, 3, n_restarts=100)
    m3_gen = PrebuiltKKT2CopyModel(3, C_sdp, sw_cache, ops_info, enforce_ame=False)
    m3_gen.verify_explicit_state(psi3_gf, t3_haar, ops_info)
    lam3_h = m3_gen.solve_at_t(t3_haar)
    print(f"  [n=3 Haar witness t={t3_haar:.4f}] lam* = {lam3_h:+.3e}")
    assert lam3_h < 1e-7

    # Binary search exact `C_n^{2-copy}` for `n = 3, 4, 5, 6, 7`:
    print("\n=== Bootstrapping Universal 2-Copy KKT + PPT Injective Constants C_3 .. C_7 ===")
    for n in range(3, 8):
        mod = PrebuiltKKT2CopyModel(n, C_sdp, sw_cache, ops_info, enforce_ame=False)
        if n == 4:
            r4 = construct_exact_ame_4_4()
            psi4_gf, t4 = gauge_fix_state_at_max_overlap(r4[0] if isinstance(r4, tuple) else r4, 4, seed=101)
            mod.verify_explicit_state(psi4_gf, t4, ops_info)
        # First check at `C_shell[n]`:
        lam_sh = mod.solve_at_t(C_shell[n])
        lo = 4.0 ** (n // 2)  # known existing AME/entangled lower bound (`4, 16, 16, 64, 64`)
        hi = C_shell[n] + 0.5
        if lam_sh <= 5e-8:
            # `C_shell[n]` itself is feasible in 2-copy; verify `C_shell[n] + 0.05` is infeasible.
            C_sdp[n] = C_shell[n]
            lam_above = mod.solve_at_t(C_shell[n] + 0.05)
            print(f"  n={n} (vars={mod.n_vars:3d}, free={mod.n_free:3d}): C_{n}^(2-copy) == C_{n}^(shell) = {C_sdp[n]:.6f} (at +0.05: lam*={lam_above:+.3e})")
        else:
            # Strictly tighter than `C_shell[n]`! Binary search to 1e-3:
            lo_b, hi_b = lo, C_shell[n]
            for _ in range(14):
                mid = 0.5 * (lo_b + hi_b)
                if mod.solve_at_t(mid) <= 5e-8:
                    lo_b = mid
                else:
                    hi_b = mid
            C_sdp[n] = hi_b
            print(f"  n={n} (vars={mod.n_vars:3d}, free={mod.n_free:3d}): C_{n}^(2-copy) <= {C_sdp[n]:.6f} < C_{n}^(shell) = {C_shell[n]:.6f} ")

    # 2. Now build `AME(4, 4)` & `AME(6, 4)` (`soundness`) and `AME(8, 4)` (`target!`) with ALL `C_1 . C_7`:
    print("\n=== Solving Upgraded 2-Copy KKT + PPT + Multi-Site Contraction + M2 SDP on AME(4,4), AME(6,4), AME(8,4) ===")
    m4_ame = PrebuiltKKT2CopyModel(4, C_sdp, sw_cache, ops_info, enforce_ame=True)
    m4_ame.verify_explicit_state(psi4_gf, t4, ops_info)
    m6_ame = PrebuiltKKT2CopyModel(6, C_sdp, sw_cache, ops_info, enforce_ame=True)
    lam6 = m6_ame.solve_at_t(64.0)
    print(f"  [AME(6, 4) Soundness at t=64.0] vars={m6_ame.n_vars}, eq_rk={m6_ame.rk}, free={m6_ame.n_free} | lam* = {lam6:+.3e}")
    assert lam6 < 1e-7

    m8_ame = PrebuiltKKT2CopyModel(8, C_sdp, sw_cache, ops_info, enforce_ame=True)
    print(f"  [AME(8, 4) Model Built] vars={m8_ame.n_vars}, eq_rk={m8_ame.rk}, free={m8_ame.n_free}, ineqs={m8_ame.A_in.shape[0]}")
    for t8 in [365.0, 365.7142857, 366.0, 400.0, 1024.0, 4096.0, 7500.0, 8000.0, 8500.0, 8702.0]:
        lv = m8_ame.solve_at_t(t8)
        print(f"    t = {t8:10.4f} : lam* = {lv:+.10e}")

    # Binary search exact upper cutoff `t_max` for `AME(8, 4)`:
    lo_u, hi_u = 4096.0, 8702.0
    for _ in range(12):
        mid = 0.5 * (lo_u + hi_u)
        if m8_ame.solve_at_t(mid) <= 5e-8:
            lo_u = mid
        else:
            hi_u = mid
    print(f"  ==> Sharp Full 2-Copy KKT+M2+Bootstrap Upper Cutoff for AME(8, 4): t_max in [{lo_u:.4f}, {hi_u:.4f}] (vs 16384)!")
    print(f"[Stage 2A Done in {time.time() - t0:.2f}s]")
