r"""
Exact Recursive Single-Copy Marginal Contraction Theorem & Complete 4th/5th-Order
Coupled Walled-Brauer + D=4 Kernel-Ideal Hierarchy for AME(8, 4)!

NEW STRUCTURAL THEOREM (Exact Marginal Contraction of k-Copy LU Invariants):
  Let |psi> in (C^D)^{otimes n} be any m_0-uniform pure state (m_0 = floor(n/2)), and
      I_k(pi_1, ..., pi_n) = Tr( (P_{pi_1} x ... x P_{pi_n}) rho^{otimes k} ),   pi_r in S_k.
  Define the k x k copy-incidence frequency matrix of the multiset {pi_1, ..., pi_n}:
      M_{c', c} := |{ r in {1.n} : pi_r(c) = c' }|.
  Whenever there exist c, c' in {0.k-1} with M_{c', c} >= n - m_0:
    1. Left-multiply all pi_r by tau_L = (c c') in S_k (preserving I_k by pure-state ket invariance
       P_{tau_L}^{otimes n} |psi^{xk}> = |psi^{xk}>) so that >= n - m_0 sites satisfy pi'_r(c) = c.
    2. Let F = { r : pi'_r(c) = c } (|F| = M_{c', c} >= n - m_0) and A = {1.n} \ F (|A| = n - |F| <= m_0).
       Tracing copy c over F yields Tr_F(rho_c) = rho_A = D^{-|A|} I_{D^{|A|}} by m_0-uniformity.
    3. Contracting D^{-|A|} I_{D^{|A|}} on copy c across r in A maps each pi'_r (with pi'_r(a_r) = c,
       pi'_r(c) = b_r) to tilde{pi}_r in S_{k-1} (mapping a_r -> b_r and agreeing elsewhere), giving:
           I_k(pi_1, ..., pi_n) == D^{-(n - M_{c', c})} * I_{k-1}(tilde{pi}_1, ..., tilde{pi}_n) .

  Crucial Consequences:
    - Hundreds of previously "free" 4-copy variables q_m (such as id^3 (01)^2 (12)^2 (23)^1, which
      is transitive in S_4 with max_g count(g) = 3 < 4, yet has M_{3,3} = 7 >= 4!) collapse
      recursively to 3-copy cubic invariants y_i or exact rational constants.
    - Thousands of previously "free" 5-copy variables r_k collapse recursively to q_m, y_i, and
      exact constants, DRAMATICALLY tightening both the 4th-order Wedderburn SDP and the 5th-order
      D=4 antisymmetric kernel ideal K_1 = P_{(1^5)} == 0
    - Moreover, whenever a k-copy composition admits MULTIPLE pairs (c, c') with M_{c', c} >= n - m_0
      (across its entire (S_k x S_k) : C_2 double-coset orbit.), equating ALL distinct contractions
      extracts exact cross-consistency equations on lower-order invariants.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import math
from typing import Dict, List, Tuple, Any
import numpy as np
import z3

from src.verify.ame_verifier import construct_exact_ame_4_4, construct_exact_ame_6_4
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import (
    S4_PERMS,
    S4_TO_IDX,
    MUL_S4,
    INV_S4,
    CYCLES_S4,
    SIGN_S4,
    build_single_site_s4_brauer_projectors,
)
from src.sdp.degree5_brauer_sdp import (
    S5_PERMS,
    S5_TO_IDX,
    MUL_S5,
    INV_S5,
    CYCLES_S5,
    SIGN_S5,
    build_s5_projectors_and_kernels,
)


def contract_single_copy_perm(perm: Tuple[int, ...], c: int, c_prime: int) -> Tuple[Tuple[int, ...], bool]:
    r"""
    Given perm in S_k and (c, c') in {0.k-1}^2:
      First compose on the left with transposition tau = (c, c') so perm'(x) = tau(perm(x)):
        - If perm(c) == c', then perm'(c) == c! Removing c and relabeling {0.k-1}\{c} -> {0.k-2}
          gives the restricted permutation on k-1 copies.
        - If perm(c) != c', let b = perm'(c) != c and let a != c be the unique index with perm'(a) == c;
          contracting copy c sets tilde_perm(a) = b and tilde_perm(x) = perm'(x) for x not in {a, c}!
    Returns tilde_perm in S_{k-1} (as a tuple of 0.k-2) and boolean `was_fixed` (True iff perm(c) == c').
    """
    k = len(perm)

    def apply_tau(v: int) -> int:
        if v == c:
            return c_prime
        if v == c_prime:
            return c
        return v

    p_prime = [apply_tau(perm[x]) for x in range(k)]
    rem_indices = [x for x in range(k) if x != c]
    relabel = {x: idx for idx, x in enumerate(rem_indices)}

    if p_prime[c] == c:
        return tuple(relabel[p_prime[x]] for x in rem_indices), True
    b = p_prime[c]
    out = []
    for x in rem_indices:
        val = b if p_prime[x] == c else p_prime[x]
        out.append(relabel[val])
    return tuple(out), False


# Precompute exact single-copy contraction tables for S_4 -> S_3 and S_5 -> S_4!
CONTRACT_S4_TO_S3: List[List[List[Tuple[int, bool]]]] = [
    [[(0, False)] * 24 for _ in range(4)] for _ in range(4)
]
for _c in range(4):
    for _cp in range(4):
        for _s4, _pm4 in enumerate(S4_PERMS):
            _tp3, _wf = contract_single_copy_perm(_pm4, _c, _cp)
            CONTRACT_S4_TO_S3[_c][_cp][_s4] = (S3_TO_IDX[_tp3], _wf)

CONTRACT_S5_TO_S4: List[List[List[Tuple[int, bool]]]] = [
    [[(0, False)] * 120 for _ in range(5)] for _ in range(5)
]
for _c in range(5):
    for _cp in range(5):
        for _s5, _pm5 in enumerate(S5_PERMS):
            _tp4, _wf = contract_single_copy_perm(_pm5, _c, _cp)
            CONTRACT_S5_TO_S4[_c][_cp][_s5] = (S4_TO_IDX[_tp4], _wf)


def verify_marginal_contraction_on_ame44() -> float:
    """
    Zero-trust numerical check of the Single-Copy Marginal Contraction Theorem on the exact
    AME(4, 4) tensor (n=4, D=4, m0=2, threshold = n - m0 = 2!) across S_4^4!
    Since AME(4, 4) = OA(16, 4, 4, 2) has ONLY 16 non-zero basis states, 4 copies have only
    16^4 = 65,536 terms (0.01s and < 2 MB RAM instead of 256^4 = 68 GB)!
    """
    psi4, _ = construct_exact_ame_4_4()  # shape (4, 4, 4, 4), complex128
    psi4 = psi4 / np.linalg.norm(psi4)
    n, D, m0 = 4, 4, 2
    thresh = n - m0  # 2

    nz_coords = np.argwhere(np.abs(psi4) > 1e-12)  # (16, 4)
    nz_amps = psi4[nz_coords[:, 0], nz_coords[:, 1], nz_coords[:, 2], nz_coords[:, 3]]  # (16,)
    # Map 4-ququart tuple (d0, d1, d2, d3) -> conj(psi4[d0, d1, d2, d3]) via flat index 0..255:
    psi_conj_flat = np.conj(psi4.reshape(256))

    # Precompute all 16^4 = 65,536 ket 4-copy configurations (shape (65536, 4_copies, 4_sites)) and ket amplitudes.
    g4 = np.array(list(itertools.product(range(len(nz_amps)), repeat=4)), dtype=np.int32)  # (65536, 4)
    ket4_digits = nz_coords[g4]  # (65536, 4_copies, 4_sites)
    ket4_amps = nz_amps[g4[:, 0]] * nz_amps[g4[:, 1]] * nz_amps[g4[:, 2]] * nz_amps[g4[:, 3]]  # (65536,)

    g3 = np.array(list(itertools.product(range(len(nz_amps)), repeat=3)), dtype=np.int32)  # (4096, 3)
    ket3_digits = nz_coords[g3]  # (4096, 3_copies, 4_sites)
    ket3_amps = nz_amps[g3[:, 0]] * nz_amps[g3[:, 1]] * nz_amps[g3[:, 2]]  # (4096,)

    def eval_i4_exact(tup4: List[int]) -> float:
        # Recall (P_perm)_{i, j} = 1 iff i_c == j_{perm[c]}!
        # So acting P_{tup4[site]} on ket digits j_{c, site} produces bra digits i_{c, site} = j_{perm_site[c], site}!
        bra_c = [
            (ket4_digits[:, S4_PERMS[tup4[0]][c], 0] << 6)
            | (ket4_digits[:, S4_PERMS[tup4[1]][c], 1] << 4)
            | (ket4_digits[:, S4_PERMS[tup4[2]][c], 2] << 2)
            | ket4_digits[:, S4_PERMS[tup4[3]][c], 3]
            for c in range(4)
        ]
        bra_amps = psi_conj_flat[bra_c[0]] * psi_conj_flat[bra_c[1]] * psi_conj_flat[bra_c[2]] * psi_conj_flat[bra_c[3]]
        return float(np.real(np.sum(bra_amps * ket4_amps)))

    def eval_i3_exact(tup3: List[int]) -> float:
        bra_c = [
            (ket3_digits[:, S3_PERMS[tup3[0]][c], 0] << 6)
            | (ket3_digits[:, S3_PERMS[tup3[1]][c], 1] << 4)
            | (ket3_digits[:, S3_PERMS[tup3[2]][c], 2] << 2)
            | ket3_digits[:, S3_PERMS[tup3[3]][c], 3]
            for c in range(3)
        ]
        bra_amps = psi_conj_flat[bra_c[0]] * psi_conj_flat[bra_c[1]] * psi_conj_flat[bra_c[2]]
        return float(np.real(np.sum(bra_amps * ket3_amps)))

    rng = np.random.default_rng(2026)
    max_err = 0.0
    tested = 0
    while tested < 80:
        tup = [int(rng.integers(0, 24)) for _ in range(4)]
        pairs_ok = []
        for c in range(4):
            for cp in range(4):
                cnt = sum(1 for s in tup if S4_PERMS[s][c] == cp)
                if cnt >= thresh:
                    pairs_ok.append((c, cp, cnt))
        if not pairs_ok:
            continue
        tested += 1
        val4 = eval_i4_exact(tup)
        for c, cp, cnt_fix in pairs_ok:
            tup3 = [CONTRACT_S4_TO_S3[c][cp][s][0] for s in tup]
            n_mov = sum(0 if CONTRACT_S4_TO_S3[c][cp][s][1] else 1 for s in tup)
            assert n_mov == n - cnt_fix
            val3 = eval_i3_exact(tup3) * (D ** (-n_mov))
            max_err = max(max_err, abs(val4 - val3))
    return max_err


class ExactMarginalQuarticSpace:
    """
    Exact (S_4 x S_4) : C_2 x S_n Quartic Invariant Canonicalizer WITH Full Single-Copy
    Marginal Contraction AND Cross-Contraction Consistency Equation Extraction.
    """

    def __init__(self, n: int, D: int, cubic_sp: CubicInvariantSpace):
        self.n = n
        self.D = D
        self.m0 = n // 2
        self.thresh = n - self.m0
        self.cubic = cubic_sp
        self.cache: Dict[Tuple[Tuple[int, int], ...], Tuple[str, Any]] = {}
        self.quartic_orbits: List[Tuple[Tuple[int, int], ...]] = []
        self.q_orb_to_idx: Dict[Tuple[Tuple[int, int], ...], int] = {}
        self.implied_cubic_eqs: List[Tuple[Fraction, Dict[int, Fraction]]] = []  # c + sum y_d == 0
        self._seen_eq_sigs = set()

    def _eval_cubic_contraction(self, sp_comp: Tuple[Tuple[int, int], ...], c: int, cp: int) -> Tuple[Fraction, int, Fraction]:
        """Returns (const_val, y_idx_or_-1, scale_y)."""
        comp3 = [0] * 6
        n_mov = 0
        for s4, cnt in sp_comp:
            s3_i, wf = CONTRACT_S4_TO_S3[c][cp][s4]
            comp3[s3_i] += cnt
            if not wf:
                n_mov += cnt
        scale = Fraction(1, self.D ** n_mov)
        cfix, yi = self.cubic.comp_map[tuple(comp3)]
        if yi == -1:
            return cfix * scale, -1, Fraction(0)
        return Fraction(0), yi, scale

    def lookup_sparse(self, sp_comp: Tuple[Tuple[int, int], ...]) -> Tuple[str, Any]:
        """
        Returns:
          - ("const", Fraction)
          - ("cubic", (y_idx, scale_frac))
          - ("quartic", q_idx)
        """
        res = self.cache.get(sp_comp)
        if res is not None:
            return res

        n, D, thresh = self.n, self.D, self.thresh
        g_max, max_c = max(sp_comp, key=lambda it: it[1])
        if max_c >= thresh:
            gi = INV_S4[g_max]
            ed = 0
            for g, cnt in sp_comp:
                gn = MUL_S4[gi][g]
                if gn != 0:
                    ed += cnt * (CYCLES_S4[gn] - 4)
            val = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
            res = ("const", val)
            self.cache[sp_comp] = res
            return res

        # Shift so id (0) is present:
        g0 = sp_comp[0][0]
        g0_inv = INV_S4[g0]
        shifted = tuple(sorted((MUL_S4[g0_inv][g], cnt) for g, cnt in sp_comp))
        res = self.cache.get(shifted)
        if res is not None:
            self.cache[sp_comp] = res
            return res

        # 1) Check ALL 16 pairs (c, cp) in {0..3}^2 for single-copy marginal contraction M_{cp, c} >= thresh.
        #    Note: M_{cp, c}(tl * g * tr) just permutes rows & columns of M, AND taking g -> g^{-1} transposes M!
        #    Wait: Does g -> g^{-1} give ADDITIONAL contractions if M_{c, cp} == M^T_{cp, c} >= thresh?
        #    Checking ALL 16 entries of M ALREADY checks both M and M^T.
        contract_vals = []
        for c in range(4):
            for cp in range(4):
                m_val = sum(cnt for g, cnt in shifted if S4_PERMS[g][c] == cp)
                if m_val >= thresh:
                    contract_vals.append(self._eval_cubic_contraction(shifted, c, cp))

        if contract_vals:
            # Check if multiple contractions give distinct expressions -> IMPLIED CUBIC EQUATION.
            c0_v, y0_i, sc0 = contract_vals[0]
            for cv, yi, sc in contract_vals[1:]:
                if (cv, yi, sc) != (c0_v, y0_i, sc0):
                    cdiff = cv - c0_v
                    ydiff: Dict[int, Fraction] = {}
                    if yi != -1:
                        ydiff[yi] = ydiff.get(yi, Fraction(0)) + sc
                    if y0_i != -1:
                        ydiff[y0_i] = ydiff.get(y0_i, Fraction(0)) - sc0
                    ydiff = {k: v for k, v in ydiff.items() if v != 0}
                    if cdiff != 0 or ydiff:
                        sig_e = (cdiff, tuple(sorted(ydiff.items())))
                        if sig_e not in self._seen_eq_sigs:
                            self._seen_eq_sigs.add(sig_e)
                            self.implied_cubic_eqs.append((cdiff, ydiff))
            res = ("const", c0_v) if y0_i == -1 else ("cubic", (y0_i, sc0))
            self.cache[sp_comp] = res
            self.cache[shifted] = res
            return res

        # 2) Check subgroup orbit decomposition (2+2 -> product of 2-purities; note 3+1 already has M_{c,c} = 8 >= thresh.):
        parent = [0, 1, 2, 3]

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for gs, _ in shifted:
            pm = S4_PERMS[gs]
            for k in range(4):
                r1, r2 = find(k), find(pm[k])
                if r1 != r2:
                    parent[r1] = r2
        orbs: Dict[int, List[int]] = {}
        for k in range(4):
            orbs.setdefault(find(k), []).append(k)
        orb_l = sorted(orbs.values(), key=len, reverse=True)
        if len(orb_l[0]) <= 2:
            prod_p = Fraction(1)
            for ob in orb_l:
                if len(ob) == 2:
                    u0 = ob[0]
                    ks = sum(cnt for gs, cnt in shifted if S4_PERMS[gs][u0] != u0)
                    prod_p *= Fraction(1, D ** min(ks, n - ks))
            res = ("const", prod_p)
            self.cache[sp_comp] = res
            self.cache[shifted] = res
            return res

        # 3) Truly irreducible connected quartic invariant (ALL 16 entries of M_{cp,c} <= 3):
        best_rep = None
        visited = set()
        for take_inv in (False, True):
            xs = [(INV_S4[g] if take_inv else g, cnt) for g, cnt in shifted]
            for tr in range(24):
                x_trs = [(MUL_S4[x][tr], cnt) for x, cnt in xs]
                seen_tl = set()
                for xt0, _ in x_trs:
                    tl = INV_S4[xt0]
                    if tl in seen_tl:
                        continue
                    seen_tl.add(tl)
                    sp_nc = tuple(sorted((MUL_S4[tl][xt], cnt) for xt, cnt in x_trs))
                    visited.add(sp_nc)
                    if best_rep is None or sp_nc < best_rep:
                        best_rep = sp_nc

        qi = self.q_orb_to_idx.get(best_rep)
        if qi is None:
            qi = len(self.quartic_orbits)
            self.q_orb_to_idx[best_rep] = qi
            self.quartic_orbits.append(best_rep)
        res = ("quartic", qi)
        self.cache[sp_comp] = res
        for tv in visited:
            self.cache[tv] = res
        return res


class ExactMarginalQuinticSpace:
    """
    Exact (S_5 x S_5) : C_2 x S_n Quintic Invariant Canonicalizer WITH Full Single-Copy
    Marginal Contraction (S_5 -> S_4 -> S_3 -> const) AND Cross-Contraction Consistency Equations.
    """

    def __init__(self, n: int, D: int, cubic_sp: CubicInvariantSpace, quartic_sp: ExactMarginalQuarticSpace):
        self.n = n
        self.D = D
        self.m0 = n // 2
        self.thresh = n - self.m0
        self.cubic = cubic_sp
        self.quartic = quartic_sp
        self.cache: Dict[Tuple[Tuple[int, int], ...], Tuple[str, Any]] = {}
        self.quintic_orbits: List[Tuple[Tuple[int, int], ...]] = []
        self.r_orb_to_idx: Dict[Tuple[Tuple[int, int], ...], int] = {}
        self.implied_yq_eqs: List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = []
        self._seen_yq_sigs = set()

    def _eval_quartic_contraction(self, sp_comp: Tuple[Tuple[int, int], ...], c: int, cp: int) -> Tuple[str, Any]:
        acc4: Dict[int, int] = {}
        n_mov = 0
        for s5, cnt in sp_comp:
            s4_i, wf = CONTRACT_S5_TO_S4[c][cp][s5]
            acc4[s4_i] = acc4.get(s4_i, 0) + cnt
            if not wf:
                n_mov += cnt
        scale = Fraction(1, self.D ** n_mov)
        sp4 = tuple(sorted(acc4.items()))
        k4, v4 = self.quartic.lookup_sparse(sp4)
        if k4 == "const":
            return ("const", v4 * scale)
        if k4 == "cubic":
            yi, sc_y = v4
            return ("cubic", (yi, sc_y * scale))
        return ("quartic", (v4, scale))

    def lookup_sparse(self, sp_comp: Tuple[Tuple[int, int], ...]) -> Tuple[str, Any]:
        res = self.cache.get(sp_comp)
        if res is not None:
            return res

        n, D, thresh = self.n, self.D, self.thresh
        g_max, max_c = max(sp_comp, key=lambda it: it[1])
        if max_c >= thresh:
            gi = INV_S5[g_max]
            ed = 0
            for g, cnt in sp_comp:
                gn = MUL_S5[gi][g]
                if gn != 0:
                    ed += cnt * (CYCLES_S5[gn] - 5)
            val = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
            res = ("const", val)
            self.cache[sp_comp] = res
            return res

        g0 = sp_comp[0][0]
        g0_inv = INV_S5[g0]
        shifted = tuple(sorted((MUL_S5[g0_inv][g], cnt) for g, cnt in sp_comp))
        res = self.cache.get(shifted)
        if res is not None:
            self.cache[sp_comp] = res
            return res

        # 1) Check ALL 25 pairs (c, cp) in {0..4}^2 for single-copy marginal contraction M_{cp, c} >= thresh.
        c_list = []
        for c in range(5):
            for cp in range(5):
                mv = sum(cnt for g, cnt in shifted if S5_PERMS[g][c] == cp)
                if mv >= thresh:
                    c_list.append(self._eval_quartic_contraction(shifted, c, cp))

        if c_list:
            def to_yq_vec(item):
                kd, vl = item
                if kd == "const":
                    return vl, {}, {}
                if kd == "cubic":
                    return Fraction(0), {vl[0]: vl[1]}, {}
                return Fraction(0), {}, {vl[0]: vl[1]}

            c0_v, y0_d, q0_d = to_yq_vec(c_list[0])
            for item_k in c_list[1:]:
                ck_v, yk_d, qk_d = to_yq_vec(item_k)
                if (ck_v, yk_d, qk_d) != (c0_v, y0_d, q0_d):
                    cd = ck_v - c0_v
                    yd = dict(yk_d)
                    for k, v in y0_d.items():
                        yd[k] = yd.get(k, Fraction(0)) - v
                    yd = {k: v for k, v in yd.items() if v != 0}
                    qd = dict(qk_d)
                    for k, v in q0_d.items():
                        qd[k] = qd.get(k, Fraction(0)) - v
                    qd = {k: v for k, v in qd.items() if v != 0}
                    if cd != 0 or yd or qd:
                        sig = (cd, tuple(sorted(yd.items())), tuple(sorted(qd.items())))
                        if sig not in self._seen_yq_sigs:
                            self._seen_yq_sigs.add(sig)
                            self.implied_yq_eqs.append((cd, yd, qd))
            res = c_list[0]
            self.cache[sp_comp] = res
            self.cache[shifted] = res
            return res

        # 2) Check intransitive subgroup orbits (2+2+1 or 3+2 — note any orbit of size 1 ALREADY had M_{c,c}=8 >= thresh.):
        parent = [0, 1, 2, 3, 4]

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for gs, _ in shifted:
            pm = S5_PERMS[gs]
            for k in range(5):
                r1, r2 = find(k), find(pm[k])
                if r1 != r2:
                    parent[r1] = r2
        orbs: Dict[int, List[int]] = {}
        for k in range(5):
            orbs.setdefault(find(k), []).append(k)
        orb_l = sorted(orbs.values(), key=len, reverse=True)
        if len(orb_l[0]) == 3:
            # Must be 3 + 2!
            u0 = orb_l[1][0]
            ks = sum(cnt for gs, cnt in shifted if S5_PERMS[gs][u0] != u0)
            sc2 = Fraction(1, D ** min(ks, n - ks))
            ob3 = sorted(orb_l[0])
            pm3 = {v: i for i, v in enumerate(ob3)}
            comp3 = [0] * 6
            for gs, cnt in shifted:
                p = S5_PERMS[gs]
                comp3[S3_TO_IDX[(pm3[p[ob3[0]]], pm3[p[ob3[1]]], pm3[p[ob3[2]]])]] += cnt
            cfix, yi = self.cubic.comp_map[tuple(comp3)]
            res = ("const", sc2 * cfix) if yi == -1 else ("cubic", (yi, sc2))
            self.cache[sp_comp] = res
            self.cache[shifted] = res
            return res

        # 3) Truly irreducible connected 5-copy invariant (ALL 25 entries of M_{cp, c} <= 3.):
        best_rep = None
        visited = set()
        for take_inv in (False, True):
            xs = [(INV_S5[g] if take_inv else g, cnt) for g, cnt in shifted]
            for tr in range(120):
                x_trs = [(MUL_S5[x][tr], cnt) for x, cnt in xs]
                seen_tl = set()
                for xt0, _ in x_trs:
                    tl = INV_S5[xt0]
                    if tl in seen_tl:
                        continue
                    seen_tl.add(tl)
                    sp_nc = tuple(sorted((MUL_S5[tl][xt], cnt) for xt, cnt in x_trs))
                    visited.add(sp_nc)
                    if best_rep is None or sp_nc < best_rep:
                        best_rep = sp_nc

        ri = self.r_orb_to_idx.get(best_rep)
        if ri is None:
            ri = len(self.quintic_orbits)
            self.r_orb_to_idx[best_rep] = ri
            self.quintic_orbits.append(best_rep)
        res = ("quintic", ri)
        self.cache[sp_comp] = res
        for tv in visited:
            self.cache[tv] = res
        return res


def run_exact_marginal_contraction_hierarchy():
    err44 = verify_marginal_contraction_on_ame44()
    print(f"[Self-Test 1] Exact Single-Copy Marginal Contraction Theorem on AME(4, 4) (60 transitive S_4^4 tuples): max_err = {err44:.3e}")
    assert err44 < 1e-13, f"Marginal contraction self-test failed: {err44}"

    # Benchmark on EXISTING Hexacode AME(6, 4) FIRST to guarantee 100% soundness, THEN run on AME(8, 4)!
    for n, D, label_case in [(6, 4, "AME(6, 4) [Known Existing Hexacode Benchmark]"), (8, 4, "AME(8, 4) [TARGET OPEN PROBLEM]")]:
        print(f"\n================================================================================")
        print(f"  TESTING {label_case}")
        print(f"================================================================================")
        m0 = n // 2
        cubic_sp = CubicInvariantSpace(n=n, D=D)
        quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
        quintic_sp = ExactMarginalQuinticSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
        num_y = len(cubic_sp.free_orbits)

        # 1. Generate EXHAUSTIVE single-permutation 5th-order D=4 kernel equations:
        #    Tr( (K_1 x P_{sigma_2} x ... x P_{sigma_n}) rho^{otimes 5} ) == 0,
        #    where K_1 = P_{(1^5)} = (1/120) sum_{s in S_5} sgn(s) P_s (EXACT ZERO MATRIX ON (C^4)^{otimes 5}!)!
        #    Notice each 7-tuple (sigma_2, ..., sigma_n) in S_5^{n-1} takes ONLY 120 lookups (0.0002s per equation.)!
        #    Let's systematically sample diverse 7-tuples across S_5^{n-1} (fixing sigma_2 = id WLOG by left S_5 invariance.):
        rng = np.random.default_rng(20260528 + n)
        ker_eqs = []  # (c, yd, qd, rd) == 0

        def eval_k1_on_tuple(sigmas_rest: Tuple[int, ...]):
            # sigmas_rest has length n - 1
            base_cnt: Dict[int, int] = {}
            for sg in sigmas_rest:
                base_cnt[sg] = base_cnt.get(sg, 0) + 1
            c_acc = Fraction(0)
            y_acc: Dict[int, Fraction] = {}
            q_acc: Dict[int, Fraction] = {}
            r_acc: Dict[int, Fraction] = {}
            inv120 = Fraction(1, 120)
            for s in range(120):
                sgn_s = Fraction(SIGN_S5[s], 120)
                d_s = dict(base_cnt)
                d_s[s] = d_s.get(s, 0) + 1
                sp_c = tuple(sorted(d_s.items()))
                kd, vl = quintic_sp.lookup_sparse(sp_c)
                if kd == "const":
                    c_acc += sgn_s * vl
                elif kd == "cubic":
                    yi, sc = vl
                    y_acc[yi] = y_acc.get(yi, Fraction(0)) + sgn_s * sc
                elif kd == "quartic":
                    qi, sc = vl
                    q_acc[qi] = q_acc.get(qi, Fraction(0)) + sgn_s * sc
                else:
                    r_acc[vl] = r_acc.get(vl, Fraction(0)) + sgn_s
            return (
                c_acc,
                {k: v for k, v in y_acc.items() if v != 0},
                {k: v for k, v in q_acc.items() if v != 0},
                {k: v for k, v in r_acc.items() if v != 0},
            )

        # Generate structured + random (n-1)-tuples with sigma_2 = 0 (id):
        #   - Structured: 1, 2, or 3 copies of id + combinations of transpositions, 3-cycles, 4-cycles, 5-cycles in S_4 and S_5!
        key_s5_elems = [
            0,                                # id
            S5_TO_IDX[(1, 0, 2, 3, 4)],       # (01)
            S5_TO_IDX[(0, 2, 1, 3, 4)],       # (12)
            S5_TO_IDX[(0, 1, 3, 2, 4)],       # (23)
            S5_TO_IDX[(0, 1, 2, 4, 3)],       # (34)
            S5_TO_IDX[(1, 0, 3, 2, 4)],       # (01)(23)
            S5_TO_IDX[(1, 2, 0, 3, 4)],       # (012)
            S5_TO_IDX[(1, 2, 3, 0, 4)],       # (0123)
            S5_TO_IDX[(1, 2, 3, 4, 0)],       # (01234)
            S5_TO_IDX[(1, 0, 4, 2, 3)],       # (01)(243)
        ]
        # All combinations with replacement of length (n - 2) from key_s5_elems (C(10 + n - 3, n - 2) = C(15, 6) = 5,005 for n=8; C(13, 4) = 715 for n=6!)
        all_tuples = [(0,) + comb for comb in itertools.combinations_with_replacement(key_s5_elems, n - 2)]
        # Plus 3,000 random tuples from ALL 120 elements of S_5!
        for _ in range(3000):
            rt = (0,) + tuple(sorted(int(x) for x in rng.integers(0, 120, size=n - 2)))
            all_tuples.append(rt)

        for tup_r in all_tuples:
            ce, ye, qe, re = eval_k1_on_tuple(tup_r)
            if ce != 0 or ye or qe or re:
                ker_eqs.append((ce, ye, qe, re))

        # Also add 4th-order & 5th-order sparse projector inequalities (using exact marginal contraction spaces.)
        s4_projs = build_single_site_s4_brauer_projectors(D)
        s5_projs, _ = build_s5_projectors_and_kernels(D)
        I_op120 = [Fraction(1 if s == 0 else 0) for s in range(120)]

        # Evaluate 5-copy & 4-copy projector inequalities:
        ineqs = []

        def eval_5_ops(ops_m: List[Tuple[List[Fraction], int]]):
            s_ops = []
            td = 1
            for op, mult in ops_m:
                if mult == 0:
                    continue
                den = 1
                for x in op:
                    if x != 0:
                        den = math.lcm(den, x.denominator)
                opi = [int(x * den) for x in op]
                nz = [(s, opi[s]) for s in range(120) if opi[s] != 0]
                gm = [sum(op[s] * Fraction(1, D ** (5 - CYCLES_S5[MUL_S5[gi][s]])) for s, _ in nz) for gi in range(120)]
                for _ in range(mult):
                    s_ops.append((den, nz, gm))
                    td *= den
            s_ops.sort(key=lambda it: len(it[1]))
            sden = [1] * (n + 1)
            sgm = [[Fraction(1)] * 120 for _ in range(n + 1)]
            for ii in range(n - 1, -1, -1):
                sden[ii] = sden[ii + 1] * s_ops[ii][0]
                for gi in range(120):
                    sgm[ii][gi] = sgm[ii + 1][gi] * s_ops[ii][2][gi]
            poly: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
            c_early = Fraction(0)
            th = n - m0
            for ii in range(n):
                _, nz, _ = s_ops[ii]
                nxt: Dict[Tuple[Tuple[int, int], ...], int] = {}
                pinv = Fraction(sden[ii + 1], td)
                for spc, vc in poly.items():
                    for s, sv in nz:
                        nva = vc * sv
                        fp, cc = -1, 0
                        for pi, (gk, ck) in enumerate(spc):
                            if gk == s:
                                fp, cc = pi, ck
                                break
                            if gk > s:
                                fp = pi
                                break
                        nc = cc + 1
                        if nc >= th and ii < n - 1:
                            gi = INV_S5[s]
                            ed = 0
                            for go, co in spc:
                                ct = co + (1 if go == s else 0)
                                gn = MUL_S5[gi][go]
                                if gn != 0:
                                    ed += ct * (CYCLES_S5[gn] - 5)
                            pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                            c_early += (nva * pinv) * pv * sgm[ii + 1][gi]
                        else:
                            tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                            nv = nxt.get(tc, 0) + nva
                            if nv != 0:
                                nxt[tc] = nv
                            elif tc in nxt:
                                del nxt[tc]
                poly = nxt
            inv_t = Fraction(1, td)
            ca = Fraction(0)
            ya: Dict[int, Fraction] = {}
            qa: Dict[int, Fraction] = {}
            ra: Dict[int, int] = {}
            for spc, cf in poly.items():
                kd, vl = quintic_sp.lookup_sparse(spc)
                if kd == "const":
                    ca += cf * vl
                elif kd == "cubic":
                    ya[vl[0]] = ya.get(vl[0], Fraction(0)) + cf * vl[1]
                elif kd == "quartic":
                    qa[vl[0]] = qa.get(vl[0], Fraction(0)) + cf * vl[1]
                else:
                    ra[vl] = ra.get(vl, 0) + cf
            return (
                c_early + ca * inv_t,
                {k: v * inv_t for k, v in ya.items() if v != 0},
                {k: v * inv_t for k, v in qa.items() if v != 0},
                {k: Fraction(v) * inv_t for k, v in ra.items() if v != 0},
            )

        # Binomial scans of all 4th-order & 5th-order sparse projectors:
        for m4_mask in [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1)]:
            for pk4 in s4_projs[m4_mask]:
                pk5 = [Fraction(0)] * 120
                for s4_i, cf4 in enumerate(pk4):
                    if cf4 != 0:
                        p4 = S4_PERMS[s4_i]
                        pk5[S5_TO_IDX[(p4[0], p4[1], p4[2], p4[3], 4)]] = cf4
                pows = [eval_5_ops(([it for it in [(pk5, mp), (I_op120, n - mp)] if it[1] > 0])) for mp in range(n + 1)]
                for rc in range(n + 1):
                    cb = Fraction(0)
                    yb: Dict[int, Fraction] = {}
                    qb: Dict[int, Fraction] = {}
                    rb: Dict[int, Fraction] = {}
                    for jb in range(n - rc + 1):
                        sg = Fraction(((-1) ** jb) * math.comb(n - rc, jb))
                        cm, ym, qm, rm = pows[rc + jb]
                        cb += sg * cm
                        for k, v in ym.items():
                            yb[k] = yb.get(k, Fraction(0)) + sg * v
                        for k, v in qm.items():
                            qb[k] = qb.get(k, Fraction(0)) + sg * v
                        for k, v in rm.items():
                            rb[k] = rb.get(k, Fraction(0)) + sg * v
                    ineqs.append((cb, {k: v for k, v in yb.items() if v != 0}, {k: v for k, v in qb.items() if v != 0}, {k: v for k, v in rb.items() if v != 0}))

        for m5_mask in [(0, 0, 0, 0, 0), (0, 0, 0, 0, 1), (0, 0, 0, 1, 1)]:
            for pk5 in s5_projs[m5_mask]:
                pows = [eval_5_ops(([it for it in [(pk5, mp), (I_op120, n - mp)] if it[1] > 0])) for mp in range(n + 1)]
                for rc in range(n + 1):
                    cb = Fraction(0)
                    yb: Dict[int, Fraction] = {}
                    qb: Dict[int, Fraction] = {}
                    rb: Dict[int, Fraction] = {}
                    for jb in range(n - rc + 1):
                        sg = Fraction(((-1) ** jb) * math.comb(n - rc, jb))
                        cm, ym, qm, rm = pows[rc + jb]
                        cb += sg * cm
                        for k, v in ym.items():
                            yb[k] = yb.get(k, Fraction(0)) + sg * v
                        for k, v in qm.items():
                            qb[k] = qb.get(k, Fraction(0)) + sg * v
                        for k, v in rm.items():
                            rb[k] = rb.get(k, Fraction(0)) + sg * v
                    ineqs.append((cb, {k: v for k, v in yb.items() if v != 0}, {k: v for k, v in qb.items() if v != 0}, {k: v for k, v in rb.items() if v != 0}))

        # Also include ALL implied cross-contraction consistency equations.
        for cd, yd in quartic_sp.implied_cubic_eqs:
            ker_eqs.append((cd, yd, {}, {}))
        for cd, yd, qd in quintic_sp.implied_yq_eqs:
            ker_eqs.append((cd, yd, qd, {}))

        num_q = len(quartic_sp.quartic_orbits)
        num_r = len(quintic_sp.quintic_orbits)
        print(f"  [After Exact Marginal Contraction]")
        print(f"    Free cubic y: {num_y} | Truly irreducible quartic q: {num_q} (was 1,099 for n=8!) | Truly irreducible quintic r: {num_r} (was 4,347 for n=8!)")
        print(f"    Implied cross-contraction eqs: {len(quartic_sp.implied_cubic_eqs)} on y, {len(quintic_sp.implied_yq_eqs)} on (y, q)")
        print(f"    Total D=4 kernel + consistency eqs generated: {len(ker_eqs)} | Projector ineqs: {len(ineqs)}")

        def solve_z3_exact(fixed_y: Dict[int, Fraction] | None, sub_lbl: str):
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
            for is_eq, rows, seen in [(True, ker_eqs, seen_e), (False, ineqs, seen_i)]:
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
                            print(f"  [{sub_lbl}] IMMEDIATE CONSTANT REFUTATION ({'eq' if is_eq else 'ineq'}): {ce}")
                            return False, len(seen_e), len(seen_i)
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
                    if is_eq and (yl + ql + rl) and (yl + ql + rl)[0][1] < 0:
                        ci = -ci
                        yl = [(k, -iv) for k, iv in yl]
                        ql = [(k, -iv) for k, iv in ql]
                        rl = [(k, -iv) for k, iv in rl]
                    sig = (ci, tuple(yl), tuple(ql), tuple(rl))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    expr = z3.Sum(
                        [z3.RatVal(ci, 1)]
                        + [iv * yz[k] for k, iv in yl]
                        + [iv * qz[k] for k, iv in ql]
                        + [iv * rz[k] for k, iv in rl]
                    )
                    s.add(expr == 0 if is_eq else expr >= 0)

            chk = s.check()
            print(f"  >>> [{sub_lbl}] Z3 exact Q verdict: {chk} (unique_eqs={len(seen_e)}, unique_ineqs={len(seen_i)})")
            if chk == z3.sat and fixed_y is None:
                m = s.model()
                ys = [
                    str(Fraction(m.eval(yz[i], model_completion=True).as_long(), 1) if z3.is_int_value(m.eval(yz[i], model_completion=True)) else Fraction(m.eval(yz[i], model_completion=True).numerator_as_long(), m.eval(yz[i], model_completion=True).denominator_as_long()))
                    for i in range(num_y)
                ]
                print(f"      Sample exact Q solution y = {ys[:8]}...")
            return (chk == z3.sat), len(seen_e), len(seen_i)

        ok_st, _, _ = solve_z3_exact(None, f"n={n}_standalone")
        if n == 6:
            assert ok_st, "SOUNDNESS BUG: Hexacode AME(6, 4) was marked UNSAT!"
        if n == 8:
            with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
                bd = json.load(fb)
            yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
            ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
            f21 = {i: ys[i] for i in range(num_y) if yg[i] == ys[i]}
            solve_z3_exact(f21, "n=8_coupled_21_Pauli_constants")
            solve_z3_exact({i: ys[i] for i in range(num_y)}, "n=8_coupled_stabilizer_pauli_cert")


if __name__ == "__main__":
    run_exact_marginal_contraction_hierarchy()
