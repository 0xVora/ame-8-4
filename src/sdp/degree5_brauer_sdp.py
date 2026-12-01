r"""
Exact 5th-Order (5-Copy rho^{otimes 5}) Walled-Brauer Shadow & D=4 Kernel-Ideal Semidefinite
Program for AME(n, D) States (n in {6, 8}, D in {3, 4}), Unified with 3rd-Order & 4th-Order
Walled-Brauer and Symplectic-Terwilliger Pauli Hierarchies over Exact Rationals Q (`z3.Q`).

Why 5th Order (k = 5 = delta) Is Qualitatively Critical for AME(8, 4):
  1. For k <= 4 copies, every Young diagram of size <= 4 has height <= 4 = D, so Q[S_k] and
     B_{p, q}(D) (p + q <= 4) have ZERO dimension-obstruction kernel ideals at D = 4 (their
     representation ring is identical to D -> infinity, where AME(8, 7), AME(8, 8), AME(8, 9)
     DO exist.).
  2. At k = 5 copies (matching minimum distance delta = 5!), D = 4 hits THREE exact Schur-Weyl
     and Walled-Brauer kernel ideals that vanish IDENTICALLY on (C^4)^{otimes 5} (1024 x 1024
     zero matrices.) while remaining strictly non-zero for all D >= 5:
       - Kernel K_1 in Q[S_5] (mask 00000): Lambda^5(C^4) == 0  =>  P_{(1^5)} == 0
       - Kernel K_2 in B_{4,1}(4) (mask 00001): W_{(1,1,1,1,-1)}(U(4)) == 0
             => P_{(1^4)}^{(0123)} - 4 * P_{(1^4)}^{(0123)} E_{34} P_{(1^4)}^{(0123)} == 0
       - Kernel K_3 in B_{3,2}(4) (mask 00011): W_{(1,1,1,-1,-1)}(U(4)) == 0
             => P_{sec} - P_{dbl} - 6 * (P_{sec} - P_{dbl}) E_{23} (P_{sec} - P_{dbl}) == 0
  3. Simultaneously enforces over exact infinite-precision rationals Q (`z3.Solver` + `fractions.Fraction`):
       - All D <= 4 exact kernel equations Tr( (K_a x W_2 x ... x W_8) M(rho^{otimes 5}) ) == 0,
       - Undiluted 5-copy shadows:
           * rho^{otimes 5} >= 0                          (Q[S_5]^{otimes n})
           * rho^{otimes 4} x rho^T >= 0                  (B_{4,1}(D)^{otimes n})
           * rho^{otimes 3} x (rho^T)^{otimes 2} >= 0     (B_{3,2}(D)^{otimes n})
       - Half-cut 5-copy partial-transpose products:
           * rho^{otimes 4} x Pi_{+-}^{(B)} >= 0
           * rho^{otimes 3} x rho^T x Pi_{+-}^{(B)} >= 0
           * rho^{otimes 2} x (rho^T)^{otimes 2} x Pi_{+-}^{(B)} >= 0
       - Direct exact coupling of all 5-copy invariants r_k to:
           * the 483 connected 4th-order Walled-Brauer invariants q_m (via 4+1 orbit reductions),
           * the 24 3rd-order Walled-Brauer invariants y_i (via 3+1+1 and 3+2 orbit reductions.), AND
           * the 3-dimensional Pauli-Bose-Mesner-(S_3xS_3) face and certified point `stabilizer_pauli_cert`!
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

from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import (
    QuarticAndCubicInvariantSpace,
    S4_PERMS,
    S4_TO_IDX,
    build_single_site_s4_brauer_projectors,
)


S5_PERMS = list(itertools.permutations(range(5)))  # 120 elements, index 0 is (0,1,2,3,4) = id
S5_TO_IDX = {p: i for i, p in enumerate(S5_PERMS)}

MUL_S5 = [[S5_TO_IDX[tuple(S5_PERMS[a][S5_PERMS[b][k]] for k in range(5))] for b in range(120)] for a in range(120)]
INV_S5 = [0] * 120
CYCLES_S5 = [0] * 120
SIGN_S5 = [1] * 120

for _idx, _p in enumerate(S5_PERMS):
    _inv = [0] * 5
    for _k, _v in enumerate(_p):
        _inv[_v] = _k
    INV_S5[_idx] = S5_TO_IDX[tuple(_inv)]
    _vis = [False] * 5
    _cyc = 0
    for _k in range(5):
        if not _vis[_k]:
            _cyc += 1
            _cur = _k
            while not _vis[_cur]:
                _vis[_cur] = True
                _cur = _p[_cur]
    CYCLES_S5[_idx] = _cyc
    SIGN_S5[_idx] = 1 if ((5 - _cyc) % 2 == 0) else -1


def build_s5_projectors_and_kernels(D: int) -> Tuple[Dict[Tuple[int, ...], List[List[Fraction]]], Dict[Tuple[int, ...], List[Fraction]]]:
    """
    Constructs and machine-verifies on D^5 x D^5 matrices (1024 x 1024 for D = 4, 243 x 243 for D = 3):
      1. Ultra-sparse (nz <= 8) exact orthogonal projector resolutions summing to I_{D^5} for:
           - (0, 0, 0, 0, 0) [Q[S_5]]
           - (0, 0, 0, 0, 1) [B_{4, 1}(D)]
           - (0, 0, 0, 1, 1) [B_{3, 2}(D)]
           - (0, 0, 0, 1, 0), (0, 0, 1, 1, 0), (0, 0, 1, 1, 1) [via copy permutation.]
      2. Exact D <= 4 vanishing kernel operators K_1 (in 00000), K_2 (in 00001), K_3 (in 00011),
         verified to equal the EXACT ZERO MATRIX on (C^D)^{otimes 5} before being enforced as equations.
    """
    dim5 = D ** 5
    jc_unrav = np.unravel_index(np.arange(dim5), (D,) * 5)

    def make_bmat(s_idx: int, mask: Tuple[int, int, int, int, int]) -> np.ndarray:
        perm = S5_PERMS[s_idx]
        ic_tup = tuple(jc_unrav[perm[c]] for c in range(5))
        ic_flat = np.ravel_multi_index(ic_tup, (D,) * 5)
        M = np.zeros((dim5, dim5), dtype=np.int8)
        M[ic_flat, np.arange(dim5)] = 1
        if any(mask):
            T = M.reshape((D,) * 10)
            ax = list(range(10))
            for c in range(5):
                if mask[c] == 1:
                    ax[c], ax[c + 5] = c + 5, c
            M = np.transpose(T, ax).reshape(dim5, dim5)
        return M

    def eval_vec(vec: List[Fraction], mask: Tuple[int, int, int, int, int]) -> np.ndarray:
        res = np.zeros((dim5, dim5), dtype=np.float64)
        for s_i, cf in enumerate(vec):
            if cf != 0:
                res += float(cf) * make_bmat(s_i, mask)
        return res

    base_projs: Dict[Tuple[int, ...], List[List[Fraction]]] = {}
    exact_kernels: Dict[Tuple[int, ...], List[Fraction]] = {}

    # 1) mask = (0, 0, 0, 0, 0): D_4 on {0,1,2,3} fixing copy 4 (nz <= 8)
    m00 = (0, 0, 0, 0, 0)
    i0 = 0
    s01 = S5_TO_IDX[(1, 0, 2, 3, 4)]
    s23 = S5_TO_IDX[(0, 1, 3, 2, 4)]
    s01_23 = S5_TO_IDX[(1, 0, 3, 2, 4)]
    f0 = S5_TO_IDX[(2, 3, 0, 1, 4)]
    f_s01 = MUL_S5[s01][f0]
    f_s23 = MUL_S5[s23][f0]
    f_both = MUL_S5[s01_23][f0]

    p_m00: List[List[Fraction]] = []
    for sg_p in (+1, -1):
        for sg_f in (+1, -1):
            v = [Fraction(0)] * 120
            v[i0] = Fraction(1, 8)
            v[s01] = Fraction(sg_p, 8)
            v[s23] = Fraction(sg_p, 8)
            v[s01_23] = Fraction(1, 8)
            v[f0] = Fraction(sg_f, 8)
            v[f_s01] = Fraction(sg_p * sg_f, 8)
            v[f_s23] = Fraction(sg_p * sg_f, 8)
            v[f_both] = Fraction(sg_f, 8)
            if np.linalg.norm(eval_vec(v, m00)) > 1e-8:
                p_m00.append(v)
    for sg1, sg2 in [(+1, -1), (-1, +1)]:
        v = [Fraction(0)] * 120
        v[i0] = Fraction(1, 4)
        v[s01] = Fraction(sg1, 4)
        v[s23] = Fraction(sg2, 4)
        v[s01_23] = Fraction(-1, 4)
        p_m00.append(v)
    base_projs[m00] = p_m00

    # Kernel K_1 = P_{(1^5)} (vanishes iff D <= 4!)
    if D <= 4:
        k1 = [Fraction(SIGN_S5[s], 120) for s in range(120)]
        assert np.allclose(eval_vec(k1, m00), 0.0, atol=1e-12), "K_1 != 0!"
        exact_kernels[m00] = k1

    # 2) mask = (0, 0, 0, 0, 1) [B_{4, 1}(D)]: commuting S01 and Phi34 = E34 / D (nz <= 4)
    m41 = (0, 0, 0, 0, 1)
    e34 = S5_TO_IDX[(0, 1, 2, 4, 3)]
    s01_e34 = S5_TO_IDX[(1, 0, 2, 4, 3)]
    p_m41: List[List[Fraction]] = []
    for sg in (+1, -1):
        vc = [Fraction(0)] * 120
        vc[e34] = Fraction(1, 2 * D)
        vc[s01_e34] = Fraction(sg, 2 * D)
        p_m41.append(vc)
        vt = [Fraction(0)] * 120
        vt[i0] = Fraction(1, 2)
        vt[s01] = Fraction(sg, 2)
        vt[e34] = Fraction(-1, 2 * D)
        vt[s01_e34] = Fraction(-sg, 2 * D)
        p_m41.append(vt)
    base_projs[m41] = p_m41

    # Kernel K_2 in B_{4,1}(D): P_{(1^4)}^{(0123)} - (4 / (D - 3)) * P_{(1^4)}^{(0123)} E34 P_{(1^4)}^{(0123)}
    # For D = 3, P_{(1^4)}^{(0123)} ALREADY vanishes identically (nz = 24)!
    # For D = 4, P_{(1^4)}^{(0123)} - 4 * P_{(1^4)}^{(0123)} E34 P_{(1^4)}^{(0123)} == 0
    s4_fix4 = [s for s in range(120) if S5_PERMS[s][4] == 4]
    if D == 3:
        k2 = [Fraction(SIGN_S5[s], 24) if s in s4_fix4 else Fraction(0) for s in range(120)]
        assert np.allclose(eval_vec(k2, m41), 0.0, atol=1e-12)
        exact_kernels[m41] = k2
    elif D == 4:
        # Since alpha, beta in s4_fix4 ONLY permute untransposed copies {0,1,2,3},
        # P_alpha * B_{e34} * P_beta == (P_alpha P_{e34} P_beta)^{T_4} == B_{MUL_S5[alpha][MUL_S5[e34][beta]]}?
        # CHECK MATRIX MULTIPLICATION ORDER IN OUR CONVENTION.
        # Recall (P_a)_{i, j} = 1 iff i_c == j_{a(c)}, so (P_a @ P_b)_{i, k}: i_c = j_{a(c)} = k_{b(a(c))} = (P_{MUL_S5[b][a]})_{i, k}!
        # Verify order on 1 test pair.
        k2 = [Fraction(SIGN_S5[s], 24) if s in s4_fix4 else Fraction(0) for s in range(120)]
        for a in s4_fix4:
            for b in s4_fix4:
                # P_a @ P_{e34} @ P_b = P_{MUL_S5[b][MUL_S5[e34][a]]}!
                prod_idx = MUL_S5[b][MUL_S5[e34][a]]
                k2[prod_idx] -= Fraction(4 * SIGN_S5[a] * SIGN_S5[b], 576)
        assert np.allclose(eval_vec(k2, m41), 0.0, atol=1e-12), "K_2 != 0 on 1024x1024!"
        exact_kernels[m41] = k2

    # 3) mask = (0, 0, 0, 1, 1) [B_{3, 2}(D)]: copies {0,1,2} untransposed, {3,4} transposed.
    # Use (S12 = +/-1, S34 = +/-1) + double-Bell on {1,2}<->{3,4} (leaving copy 0 free, nz <= 8!)
    m32 = (0, 0, 0, 1, 1)
    s12 = S5_TO_IDX[(0, 2, 1, 3, 4)]
    s34 = S5_TO_IDX[(0, 1, 2, 4, 3)]
    s12_34 = S5_TO_IDX[(0, 2, 1, 4, 3)]
    d_aa = S5_TO_IDX[(0, 3, 4, 1, 2)]
    d_bb = S5_TO_IDX[(0, 4, 3, 2, 1)]
    d_ab = S5_TO_IDX[(0, 3, 4, 2, 1)]
    d_ba = S5_TO_IDX[(0, 4, 3, 1, 2)]

    p_m32: List[List[Fraction]] = []
    for sg in (+1, -1):
        p_sec = [Fraction(0)] * 120
        p_sec[i0] = Fraction(1, 4)
        p_sec[s12] = Fraction(sg, 4)
        p_sec[s34] = Fraction(sg, 4)
        p_sec[s12_34] = Fraction(1, 4)

        den_d = 2 * D * (D + sg)
        p_dbl = [Fraction(0)] * 120
        p_dbl[d_aa] = Fraction(1, den_d)
        p_dbl[d_bb] = Fraction(1, den_d)
        p_dbl[d_ab] = Fraction(sg, den_d)
        p_dbl[d_ba] = Fraction(sg, den_d)
        p_m32.append(p_dbl)

        rem = [p_sec[s] - p_dbl[s] for s in range(120)]
        if np.linalg.norm(eval_vec(rem, m32)) > 1e-8:
            p_m32.append(rem)
    for sg1, sg2 in [(+1, -1), (-1, +1)]:
        pm = [Fraction(0)] * 120
        pm[i0] = Fraction(1, 4)
        pm[s12] = Fraction(sg1, 4)
        pm[s34] = Fraction(sg2, 4)
        pm[s12_34] = Fraction(-1, 4)
        p_m32.append(pm)
    base_projs[m32] = p_m32

    # Kernel K_3 in B_{3,2}(4): W_{(1,1,1,-1,-1)}(U(4)) == 0 on Lambda^3(0,1,2) x Lambda^2(3,4)^*!
    if D == 4:
        s32_sub = [s for s in range(120) if S5_PERMS[s][3] in (3, 4) and S5_PERMS[s][4] in (3, 4)]
        # Notice for alpha in s32_sub: alpha = alpha_{012} x alpha_{34}, where alpha_{34} in {id, (34)} is self-inverse.
        # So P_alpha @ (P_sigma)^{T_{34}} @ P_beta == (P_{alpha_{012} * beta_{34}} P_sigma P_{beta_{012} * alpha_{34}})^{T_{34}}!
        def split_32(s_i: int) -> Tuple[int, int]:
            p = S5_PERMS[s_i]
            a012 = S5_TO_IDX[(p[0], p[1], p[2], 3, 4)]
            a34 = S5_TO_IDX[(0, 1, 2, p[3], p[4])]
            return a012, a34

        def mul_b32_basis(left_v: List[Fraction], mid_idx: int, right_v: List[Fraction]) -> List[Fraction]:
            # Computes left_v @ B_{mid_idx} @ right_v when left_v, right_v are supported on s32_sub.
            out_v = [Fraction(0)] * 120
            nz_l = [(s, left_v[s]) for s in s32_sub if left_v[s] != 0]
            nz_r = [(s, right_v[s]) for s in s32_sub if right_v[s] != 0]
            for sl, cl in nz_l:
                al_012, al_34 = split_32(sl)
                for sr, cr in nz_r:
                    be_012, be_34 = split_32(sr)
                    eff_left = MUL_S5[al_012][be_34]
                    eff_right = MUL_S5[be_012][al_34]
                    # P_{eff_left} @ P_{mid} @ P_{eff_right} = P_{MUL_S5[eff_right][MUL_S5[mid][eff_left]]}
                    p_idx = MUL_S5[eff_right][MUL_S5[mid_idx][eff_left]]
                    out_v[p_idx] += cl * cr
            return out_v

        p_sec32 = [Fraction(SIGN_S5[s], 12) if s in s32_sub else Fraction(0) for s in range(120)]
        edbl_32 = S5_TO_IDX[(0, 4, 3, 2, 1)]
        e23_32 = S5_TO_IDX[(0, 1, 3, 2, 4)]
        p_dbl32 = mul_b32_basis(p_sec32, edbl_32, p_sec32)  # eigenvalue 1 -> already projector.
        p_rem32 = [p_sec32[s] - p_dbl32[s] for s in range(120)]
        # Wait: p_dbl32 has non-zeros OUTSIDE s32_sub. Instead of mul_b32_basis on p_rem32,
        # notice (P_sec - P_dbl) E23 (P_sec - P_dbl) == P_sec E23 P_sec - P_dbl E23 P_sec - P_sec E23 P_dbl + P_dbl E23 P_dbl,
        # AND on Lambda^1(0,1,2;3,4), what is P_sec E23 P_sec?!
        # Let's check eigenvalues of K_e23 = P_sec @ E23 @ P_sec directly on 1024x1024!
        # On P_dbl (rank 4, Lambda^1): E23 has eigenvalue +1/3? Let's compute exact rational linear combo of
        # {p_sec32, p_dbl32, mul_b32_basis(p_sec32, e23_32, p_sec32)} that equals 0 on 1024 x 1024!
        q_e23 = mul_b32_basis(p_sec32, e23_32, p_sec32)
        M_sec = eval_vec(p_sec32, m32)
        M_dbl = eval_vec(p_dbl32, m32)
        M_qe = eval_vec(q_e23, m32)
        # On M_dbl (rank 4), M_qe = c_d * M_dbl; on M_sng (rank 20), M_qe = (1/6) * M_sng.
        c_d_float = np.trace(M_qe @ M_dbl) / np.trace(M_dbl)
        c_d = Fraction(c_d_float).limit_denominator(1000)
        # Then M_qe = c_d * M_dbl + (1/6) * M_sng => M_sng = 6 * M_qe - 6 * c_d * M_dbl.
        # So K_3 = P_sec - P_dbl - 6 * (Q_e23 - c_d * P_dbl) = P_sec + (6*c_d - 1) * P_dbl - 6 * Q_e23!
        k3 = [p_sec32[s] + (6 * c_d - 1) * p_dbl32[s] - 6 * q_e23[s] for s in range(120)]
        assert np.allclose(eval_vec(k3, m32), 0.0, atol=1e-12), "K_3 != 0 on 1024x1024!"
        exact_kernels[m32] = k3

    # Verify all projectors in base_projs sum to I and are idempotent.
    for bmask, plist in base_projs.items():
        sM = np.zeros((dim5, dim5), dtype=np.float64)
        for pv in plist:
            Mp = eval_vec(pv, bmask)
            assert np.allclose(Mp, Mp.T, atol=1e-10) and np.allclose(Mp @ Mp, Mp, atol=1e-10)
            sM += Mp
        assert np.allclose(sM, np.eye(dim5), atol=1e-10)

    # Also build shifted masks (0,0,0,1,0) [for rho^3 x rho^T x Pi] and (0,0,1,1,0), (0,0,1,1,1) [for rho^2 x (rho^T)^2 x Pi]!
    extra_masks = [(0, 0, 0, 1, 0), (0, 0, 1, 1, 0), (0, 0, 1, 1, 1)]
    for mask in extra_masks:
        wt = sum(mask)
        take_T = (wt > 2)
        eff_m = tuple(1 - b for b in mask) if take_T else mask
        target_b = m00 if sum(eff_m) == 0 else (m41 if sum(eff_m) == 1 else m32)
        tau_i = next(t for t in range(120) if all(eff_m[c] == target_b[S5_PERMS[t][c]] for c in range(5)))
        tau_inv = INV_S5[tau_i]
        mapped = []
        for pv in base_projs[target_b]:
            nv = [Fraction(0)] * 120
            for s, cf in enumerate(pv):
                if cf != 0:
                    sc = MUL_S5[tau_inv][MUL_S5[s][tau_i]]
                    sf = INV_S5[sc] if take_T else sc
                    nv[sf] += cf
            mapped.append(nv)
        base_projs[mask] = mapped

    return base_projs, exact_kernels


class QuinticCoupledInvariantSpace:
    """
    Lazy canonicalizer mapping any 120-tuple composition `comp` in S_5^n on rho^{otimes 5} to:
      - ("const", Fraction)
      - ("cubic", (y_idx, scale_frac))     [covers BOTH 3+1+1 (scale=1) and 3+2 (scale=D^{-min(k2, n-k2)})!]
      - ("quartic", q_idx)                 [covers 4+1 orbit reductions.]
      - ("quintic", r_idx)                 [connected 5-copy invariant.]
    """

    def __init__(self, n: int, D: int, cubic_sp: CubicInvariantSpace, quartic_sp: QuarticAndCubicInvariantSpace):
        self.n = n
        self.D = D
        self.m0 = n // 2
        self.cubic = cubic_sp
        self.quartic = quartic_sp
        self.cache: Dict[Tuple[int, ...], Tuple[str, Any]] = {}
        self.quintic_orbits: List[Tuple[int, ...]] = []
        self.r_orb_to_idx: Dict[Tuple[int, ...], int] = {}

    def lookup_sparse(self, sp_comp: Tuple[Tuple[int, int], ...]) -> Tuple[str, Any]:
        res = self.cache.get(sp_comp)
        if res is not None:
            return res

        n, D, m0 = self.n, self.D, self.m0
        g_max, max_c = max(sp_comp, key=lambda item: item[1])
        if n - max_c <= m0:
            gi = INV_S5[g_max]
            exp_d = 0
            for g, cnt in sp_comp:
                gn = MUL_S5[gi][g]
                if gn != 0:
                    exp_d += cnt * (CYCLES_S5[gn] - 5)
            val = Fraction(1, D ** (-exp_d)) if exp_d < 0 else Fraction(D ** exp_d, 1)
            res = ("const", val)
            self.cache[sp_comp] = res
            return res

        g0 = sp_comp[0][0]
        g0_inv = INV_S5[g0]
        shifted = sorted((MUL_S5[g0_inv][g], cnt) for g, cnt in sp_comp)
        shifted_key = tuple(shifted)
        res = self.cache.get(shifted_key)
        if res is not None:
            self.cache[sp_comp] = res
            return res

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
        orb_list = sorted(orbs.values(), key=len, reverse=True)
        max_orb = len(orb_list[0])

        if max_orb <= 2:
            prod_p = Fraction(1)
            for ob in orb_list:
                if len(ob) == 2:
                    u0 = ob[0]
                    k_sw = sum(cnt for gs, cnt in shifted if S5_PERMS[gs][u0] != u0)
                    prod_p *= Fraction(1, D ** min(k_sw, n - k_sw))
            res = ("const", prod_p)
            self.cache[sp_comp] = res
            self.cache[shifted_key] = res
            return res

        if max_orb == 3:
            scale2 = Fraction(1)
            if len(orb_list[1]) == 2:
                u0 = orb_list[1][0]
                k_sw = sum(cnt for gs, cnt in shifted if S5_PERMS[gs][u0] != u0)
                scale2 = Fraction(1, D ** min(k_sw, n - k_sw))
            ob3 = sorted(orb_list[0])
            pm3 = {v: i for i, v in enumerate(ob3)}
            comp3 = [0] * 6
            for gs, cnt in shifted:
                p = S5_PERMS[gs]
                comp3[S3_TO_IDX[(pm3[p[ob3[0]]], pm3[p[ob3[1]]], pm3[p[ob3[2]]])]] += cnt
            cfix, yi = self.cubic.comp_map[tuple(comp3)]
            res = ("const", scale2 * cfix) if yi == -1 else ("cubic", (yi, scale2))
            self.cache[sp_comp] = res
            self.cache[shifted_key] = res
            return res

        if max_orb == 4:
            ob4 = sorted(orb_list[0])
            pm4 = {v: i for i, v in enumerate(ob4)}
            comp4 = [0] * 24
            for gs, cnt in shifted:
                p = S5_PERMS[gs]
                comp4[S4_TO_IDX[(pm4[p[ob4[0]]], pm4[p[ob4[1]]], pm4[p[ob4[2]]], pm4[p[ob4[3]]])]] += cnt
            k4, v4 = self.quartic.lookup(tuple(comp4))
            if k4 == "const":
                res = ("const", v4)
            elif k4 == "cubic":
                res = ("cubic", (v4, Fraction(1)))
            else:
                res = ("quartic", v4)
            self.cache[sp_comp] = res
            self.cache[shifted_key] = res
            return res

        # Transitive 5-copy connected invariant with max <= n - m0 - 1
        # Every shifted_key has 0 = id present. Cache ALL orbit members containing id as sparse tuples (len <= 8)!
        best_rep = None
        visited = set()
        for take_inv in (False, True):
            xs = [(INV_S5[g] if take_inv else g, cnt) for g, cnt in shifted]
            for tr in range(120):
                x_trs = [(MUL_S5[x][tr], cnt) for x, cnt in xs]
                seen_tl = set()
                for x_tr0, _ in x_trs:
                    tl = INV_S5[x_tr0]
                    if tl in seen_tl:
                        continue
                    seen_tl.add(tl)
                    sp_nc = tuple(sorted((MUL_S5[tl][xt], cnt) for xt, cnt in x_trs))
                    visited.add(sp_nc)
                    if best_rep is None or sp_nc < best_rep:
                        best_rep = sp_nc

        r_idx = self.r_orb_to_idx.get(best_rep)
        if r_idx is None:
            r_idx = len(self.quintic_orbits)
            self.r_orb_to_idx[best_rep] = r_idx
            self.quintic_orbits.append(best_rep)
        res = ("quintic", r_idx)
        self.cache[sp_comp] = res
        for t_v in visited:
            self.cache[t_v] = res
        return res


def solve_degree5_brauer_sdp(n: int = 8, D: int = 4) -> Dict[str, Any]:
    m0 = n // 2
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = QuarticAndCubicInvariantSpace(n=n, D=D, cubic_space=cubic_sp)
    quintic_sp = QuinticCoupledInvariantSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
    num_y = len(cubic_sp.free_orbits)

    s5_projs, s5_kernels = build_s5_projectors_and_kernels(D)

    # Precompute partial trace of copy 4 (when copy 4 carries I_D in Pi_{+-}^{(B)} = (I +- D^{m0} rho^{T_B})/2):
    # For sigma in S_5:
    #   - If sigma(4) == 4: Tr_{copy 4}(P_sigma) = D * P_{sigma|_{0..3}}!
    #   - If sigma(4) != 4: let a = sigma^{-1}(4), b = sigma(4); contracting copy 4 maps ket_a = j_4 = bra_4 -> ket_a = j_b,
    #     so pi_4(c) = sigma(c) for c != a, and pi_4(a) = sigma(4)! Verify on small D=2^5 matrix.
    trace_idle4_to_s4: List[Tuple[int, int]] = []  # (scalar_int, s4_idx)
    for s_idx, p in enumerate(S5_PERMS):
        if p[4] == 4:
            trace_idle4_to_s4.append((D, S4_TO_IDX[(p[0], p[1], p[2], p[3])]))
        else:
            #Recall (P_p)_{i, j} = 1 iff i_c == j_{p[c]}. Setting i_4 == j_4 gives j_4 == j_{p[4]},
            # and for the unique c0 in 0..3 with p[c0] == 4, i_{c0} == j_4 == j_{p[4]}!
            p4 = [p[c] if p[c] != 4 else p[4] for c in range(4)]
            trace_idle4_to_s4.append((1, S4_TO_IDX[tuple(p4)]))

    raw5_cache: Dict[Any, Any] = {}

    def eval_5copy_pure(ops_with_mults: List[Tuple[List[Fraction], int]]):
        """Evaluates Tr( (op_1^{m_1} x ...) rho^{otimes 5} ) -> (const_q, y_dict, q_dict, r_dict)."""
        scaled = []
        for op, mult in ops_with_mults:
            if mult == 0:
                continue
            den = 1
            for x in op:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            op_i = tuple(int(x * den) for x in op)
            nz = [(s, op_i[s]) for s in range(120) if op_i[s] != 0]
            scaled.append((den, nz, op, mult))
        sig = tuple(sorted((den, tuple(nz), mult) for den, nz, _, mult in scaled))
        if sig in raw5_cache:
            return raw5_cache[sig]

        site_ops = []
        tot_den5 = 1
        for den, nz, op, mult in scaled:
            g_means = [
                sum(op[s] * Fraction(1, D ** (5 - CYCLES_S5[MUL_S5[gi][s]])) for s, _ in nz)
                for gi in range(120)
            ]
            for _ in range(mult):
                site_ops.append((den, nz, g_means))
                tot_den5 *= den

        # Put sparsest operators FIRST (and dense kernel operator LAST at idx_s = n - 1) so early m0-uniformity
        # pruning triggers BEFORE touching any 120-term kernel operator.
        site_ops.sort(key=lambda item: len(item[1]))

        suf_den = [1] * (n + 1)
        suf_gm = [[Fraction(1)] * 120 for _ in range(n + 1)]
        for idx_s in range(n - 1, -1, -1):
            suf_den[idx_s] = suf_den[idx_s + 1] * site_ops[idx_s][0]
            gm = site_ops[idx_s][2]
            for gi in range(120):
                suf_gm[idx_s][gi] = suf_gm[idx_s + 1][gi] * gm[gi]

        # Sparse tuple representation: each key in poly5 is a sorted tuple ((g1, c1), (g2, c2), ...) of length <= n!
        poly5: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
        c5_early = Fraction(0)
        thresh = n - m0

        for idx_s in range(n):
            _, nz, _ = site_ops[idx_s]
            nxt5: Dict[Tuple[Tuple[int, int], ...], int] = {}
            pref_den_inv = Fraction(suf_den[idx_s + 1], tot_den5)
            for sp_cc, vc in poly5.items():
                for s, sv in nz:
                    nv_add = vc * sv
                    # Find s in sp_cc (len <= 7):
                    found_pos = -1
                    cur_cnt = 0
                    for pos_i, (g_k, c_k) in enumerate(sp_cc):
                        if g_k == s:
                            found_pos = pos_i
                            cur_cnt = c_k
                            break
                        if g_k > s:
                            found_pos = pos_i
                            break
                    new_cnt = cur_cnt + 1
                    if new_cnt >= thresh and idx_s < n - 1:
                        gi = INV_S5[s]
                        exp_d = 0
                        for g_old, cnt_old in sp_cc:
                            c_tot = cnt_old + (1 if g_old == s else 0)
                            gn = MUL_S5[gi][g_old]
                            if gn != 0:
                                exp_d += c_tot * (CYCLES_S5[gn] - 5)
                        pref_val = Fraction(1, D ** (-exp_d)) if exp_d < 0 else Fraction(D ** exp_d, 1)
                        c5_early += (nv_add * pref_den_inv) * pref_val * suf_gm[idx_s + 1][gi]
                    else:
                        if cur_cnt > 0:
                            tc = sp_cc[:found_pos] + ((s, new_cnt),) + sp_cc[found_pos + 1:]
                        elif found_pos == -1:
                            tc = sp_cc + ((s, 1),)
                        else:
                            tc = sp_cc[:found_pos] + ((s, 1),) + sp_cc[found_pos:]
                        nv = nxt5.get(tc, 0) + nv_add
                        if nv != 0:
                            nxt5[tc] = nv
                        elif tc in nxt5:
                            del nxt5[tc]
            poly5 = nxt5

        inv5 = Fraction(1, tot_den5)
        c_acc = Fraction(0)
        y_acc: Dict[int, Fraction] = {}
        q_int: Dict[int, int] = {}
        r_int: Dict[int, int] = {}
        for comp5, cf5 in poly5.items():
            kind, val = quintic_sp.lookup_sparse(comp5)
            if kind == "const":
                c_acc += cf5 * val
            elif kind == "cubic":
                yi, sc_y = val
                y_acc[yi] = y_acc.get(yi, Fraction(0)) + cf5 * sc_y
            elif kind == "quartic":
                q_int[val] = q_int.get(val, 0) + cf5
            else:
                r_int[val] = r_int.get(val, 0) + cf5

        out = (
            c5_early + c_acc * inv5,
            {k: v * inv5 for k, v in y_acc.items() if v != 0},
            {k: Fraction(v) * inv5 for k, v in q_int.items() if v != 0},
            {k: Fraction(v) * inv5 for k, v in r_int.items() if v != 0},
        )
        raw5_cache[sig] = out
        return out

    def eval_idle4_to_4copy(ops_with_mults: List[Tuple[List[Fraction], int]]):
        """Evaluates Tr( (op_1^{m_1} x ...) (rho^{x4} x I_{D^n}) ) by reducing each site op to Q[S_4]!"""
        site_ops4 = []
        tot_d4 = 1
        for op, mult in ops_with_mults:
            if mult == 0:
                continue
            op4 = [Fraction(0)] * 24
            for s5, cf in enumerate(op):
                if cf != 0:
                    sc_i, s4_i = trace_idle4_to_s4[s5]
                    op4[s4_i] += cf * sc_i
            den = 1
            for x in op4:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            op4_i = [int(x * den) for x in op4]
            nz4 = [(s, op4_i[s]) for s in range(24) if op4_i[s] != 0]
            gm4 = [
                sum(op4[s] * Fraction(1, D ** (4 - (4 if MUL_S5[0][0] == -1 else sum(0 for _ in ())))) for _ in ())
            ]
            for _ in range(mult):
                site_ops4.append((den, nz4, op4))
                tot_d4 *= den

        poly4: Dict[Tuple[int, ...], int] = {(0,) * 24: 1}
        for _, nz4, _ in site_ops4:
            nxt4: Dict[Tuple[int, ...], int] = {}
            for cc, vc in poly4.items():
                for s, sv in nz4:
                    nc = list(cc)
                    nc[s] += 1
                    tc = tuple(nc)
                    nv = nxt4.get(tc, 0) + vc * sv
                    if nv != 0:
                        nxt4[tc] = nv
                    elif tc in nxt4:
                        del nxt4[tc]
            poly4 = nxt4

        inv4 = Fraction(1, tot_d4)
        c4 = Fraction(0)
        y4: Dict[int, int] = {}
        q4: Dict[int, int] = {}
        for comp4, cf4 in poly4.items():
            kind, val = quartic_sp.lookup(comp4)
            if kind == "const":
                c4 += cf4 * val
            elif kind == "cubic":
                y4[val] = y4.get(val, 0) + cf4
            else:
                q4[val] = q4.get(val, 0) + cf4
        return (
            c4 * inv4,
            {k: Fraction(v) * inv4 for k, v in y4.items() if v != 0},
            {k: Fraction(v) * inv4 for k, v in q4.items() if v != 0},
        )

    lin_eqs_5 = []    # Exact D<=4 kernel equations: (tag, c, y_d, q_d, r_d) == 0
    lin_ineqs_5 = []  # Exact 5th-order projector inequalities: (tag, c, y_d, q_d, r_d) >= 0

    I_op120 = [Fraction(1 if s == 0 else 0) for s in range(120)]

    # PART 1: EXACT D <= 4 SCHUR-WEYL & WALLED-BRAUER KERNEL IDEAL EQUATIONS (K_1, K_2, K_3 == 0)!
    # Place K_mask on 1 site, and partition the remaining (n - 1) sites across [I_op120, plist[0], plist[1]]
    # AND across 2-projector splits [plist[0], p_rest] (all nz <= 8, with K_mask sorted LAST so early factoring fires.)
    for k_mask, k_vec in s5_kernels.items():
        plist = s5_projs[k_mask]
        p_rest = [sum(plist[k][s] for k in range(1, len(plist))) for s in range(120)]
        # (a) Binomial scan K_mask x plist[j]^a x p_comp^{n - 1 - a} via I_op120 expansion:
        for p_idx, pk in enumerate(plist):
            for m_pow in range(n):
                ops_k = [(k_vec, 1)]
                if m_pow > 0:
                    ops_k.append((pk, m_pow))
                if (n - 1 - m_pow) > 0:
                    ops_k.append((I_op120, n - 1 - m_pow))
                ck, yk, qk, rk = eval_5copy_pure(ops_k)
                lin_eqs_5.append((f"Ker_{k_mask}_p{p_idx}_m{m_pow}", ck, yk, qk, rk))
        # (b) Two-projector pair combinations K_mask x plist[0]^a x plist[1]^b x I^{n-1-a-b}:
        if len(plist) >= 2:
            for a0 in range(1, n):
                for a1 in range(1, n - a0):
                    ops_k = [(k_vec, 1), (plist[0], a0), (plist[1], a1)]
                    if n - 1 - a0 - a1 > 0:
                        ops_k.append((I_op120, n - 1 - a0 - a1))
                    ck, yk, qk, rk = eval_5copy_pure(ops_k)
                    lin_eqs_5.append((f"KerPair_{k_mask}_{a0}_{a1}", ck, yk, qk, rk))

    # PART 2: UNDILUTED 5-COPY SHADOW INEQUALITIES (rho^5, rho^4 x rho^T, rho^3 x (rho^T)^2 >= 0)!
    for sh_tag, sh_mask in [
        ("Sh5_rho5", (0, 0, 0, 0, 0)),
        ("Sh5_41", (0, 0, 0, 0, 1)),
        ("Sh5_32", (0, 0, 0, 1, 1)),
    ]:
        plist = s5_projs[sh_mask]
        # 1) Every single projector pk vs (I - pk) across all n sites via binomial expansion on I_op120:
        for p_idx, pk in enumerate(plist):
            pow_evs = []
            for m_pow in range(n + 1):
                ops_m = []
                if m_pow > 0:
                    ops_m.append((pk, m_pow))
                if n - m_pow > 0:
                    ops_m.append((I_op120, n - m_pow))
                pow_evs.append(eval_5copy_pure(ops_m))
            for r_cnt in range(n + 1):
                cb = Fraction(0)
                yb: Dict[int, Fraction] = {}
                qb: Dict[int, Fraction] = {}
                rb: Dict[int, Fraction] = {}
                for jb in range(n - r_cnt + 1):
                    sg_b = Fraction(((-1) ** jb) * math.comb(n - r_cnt, jb))
                    cm, ym, qm, rm = pow_evs[r_cnt + jb]
                    cb += sg_b * cm
                    for yi, yv in ym.items():
                        yb[yi] = yb.get(yi, Fraction(0)) + sg_b * yv
                    for qi, qv in qm.items():
                        qb[qi] = qb.get(qi, Fraction(0)) + sg_b * qv
                    for ri, rv in rm.items():
                        rb[ri] = rb.get(ri, Fraction(0)) + sg_b * rv
                lin_ineqs_5.append((
                    f"{sh_tag}_bin_p{p_idx}_r{r_cnt}",
                    cb,
                    {k: v for k, v in yb.items() if v != 0},
                    {k: v for k, v in qb.items() if v != 0},
                    {k: v for k, v in rb.items() if v != 0},
                ))
        # 2) Three-projector partitions [plist[0], plist[1], p_rest]:
        p_rest = [sum(plist[k][s] for k in range(2, len(plist))) for s in range(120)]
        for a0 in range(n + 1):
            for a1 in range(n - a0 + 1):
                a2 = n - a0 - a1
                ops_m = []
                if a0 > 0:
                    ops_m.append((plist[0], a0))
                if a1 > 0:
                    ops_m.append((plist[1], a1))
                if a2 > 0:
                    ops_m.append((p_rest, a2))
                cm, ym, qm, rm = eval_5copy_pure(ops_m)
                lin_ineqs_5.append((f"{sh_tag}_tri_{a0}_{a1}", cm, ym, qm, rm))

    # PART 3: HALF-CUT 5-COPY PARTIAL-TRANSPOSE PRODUCTS (copy 4 carries Pi_{eps}^{(B)} = (I + eps D^{m0} rho^{T_B})/2)!
    for hc_tag, m_un, m_tr in [
        ("HC5_rho4_Pi", (0, 0, 0, 0, 0), (0, 0, 0, 0, 1)),
        ("HC5_sh41_Pi", (0, 0, 0, 1, 0), (0, 0, 0, 1, 1)),
        ("HC5_sh32_Pi", (0, 0, 1, 1, 0), (0, 0, 1, 1, 1)),
    ]:
        pl_u = s5_projs[m_un]
        pl_t = s5_projs[m_tr]
        u_pair = [pl_u[0], [sum(pl_u[k][s] for k in range(1, len(pl_u))) for s in range(120)]]
        t_pair = [pl_t[0], [sum(pl_t[k][s] for k in range(1, len(pl_t))) for s in range(120)]]
        for au in range(n - m0 + 1):
            bu = (n - m0) - au
            for at in range(m0 + 1):
                bt = m0 - at
                ops_hc = []
                if au > 0:
                    ops_hc.append((u_pair[0], au))
                if bu > 0:
                    ops_hc.append((u_pair[1], bu))
                if at > 0:
                    ops_hc.append((t_pair[0], at))
                if bt > 0:
                    ops_hc.append((t_pair[1], bt))
                c_id4, y_id4, q_id4 = eval_idle4_to_4copy(ops_hc)
                c_5, y_5, q_5, r_5 = eval_5copy_pure(ops_hc)
                for eps in (+1, -1):
                    w5 = Fraction(eps * (D ** m0), 2)
                    c_tot = Fraction(1, 2) * c_id4 + w5 * c_5
                    y_tot = dict(y_id4)
                    for k, v in y_tot.items():
                        y_tot[k] = Fraction(1, 2) * v
                    for k, v in y_5.items():
                        y_tot[k] = y_tot.get(k, Fraction(0)) + w5 * v
                    q_tot = {k: Fraction(1, 2) * v for k, v in q_id4.items()}
                    for k, v in q_5.items():
                        q_tot[k] = q_tot.get(k, Fraction(0)) + w5 * v
                    r_tot = {k: w5 * v for k, v in r_5.items() if v != 0}
                    lin_ineqs_5.append((
                        f"{hc_tag}_e{eps}_{au}_{at}",
                        c_tot,
                        {k: v for k, v in y_tot.items() if v != 0},
                        {k: v for k, v in q_tot.items() if v != 0},
                        r_tot,
                    ))

    # ALSO include 4th-order Walled-Brauer inequalities directly so `(y, q, r)` satisfies 4th AND 5th order simultaneously.
    s4_projs = build_single_site_s4_brauer_projectors(D)
    I_op24 = [Fraction(1 if s == 0 else 0) for s in range(24)]
    for m4_tag, m4_mask in [("Deg4_S4", (0, 0, 0, 0)), ("Deg4_B31", (0, 0, 0, 1)), ("Deg4_B22", (0, 0, 1, 1))]:
        for pk_i, pk4 in enumerate(s4_projs[m4_mask]):
            # Embed pk4 into S_5 fixing copy 4 -> Tr_{copy 4 == rho}(P_{sigma x {4}} rho^{x5}) == Tr(P_sigma rho^{x4})!
            pk5 = [Fraction(0)] * 120
            for s4_i, cf4 in enumerate(pk4):
                if cf4 != 0:
                    p4 = S4_PERMS[s4_i]
                    pk5[S5_TO_IDX[(p4[0], p4[1], p4[2], p4[3], 4)]] = cf4
            pow4 = []
            for mp in range(n + 1):
                om = []
                if mp > 0:
                    om.append((pk5, mp))
                if n - mp > 0:
                    om.append((I_op120, n - mp))
                pow4.append(eval_5copy_pure(om))
            for rc in range(n + 1):
                cb = Fraction(0)
                yb: Dict[int, Fraction] = {}
                qb: Dict[int, Fraction] = {}
                for jb in range(n - rc + 1):
                    sgb = Fraction(((-1) ** jb) * math.comb(n - rc, jb))
                    cm, ym, qm, rm = pow4[rc + jb]
                    assert not rm, "Embedded S_4 operator produced connected 5-copy term!"
                    cb += sgb * cm
                    for yi, yv in ym.items():
                        yb[yi] = yb.get(yi, Fraction(0)) + sgb * yv
                    for qi, qv in qm.items():
                        qb[qi] = qb.get(qi, Fraction(0)) + sgb * qv
                lin_ineqs_5.append((
                    f"{m4_tag}_p{pk_i}_r{rc}",
                    cb,
                    {k: v for k, v in yb.items() if v != 0},
                    {k: v for k, v in qb.items() if v != 0},
                    {},
                ))

    num_q = len(quartic_sp.quartic_orbits)
    num_r = len(quintic_sp.quintic_orbits)
    print(f"=== Degree-5 Walled-Brauer + D<=4 Kernel-Ideal SDP for AME({n}, {D}) ===")
    print(
        f"  Coupled invariants: {num_y} cubic (y) + {num_q} quartic (q) + {num_r} connected quintic (r) | "
        f"Kernel Eqs: {len(lin_eqs_5)} | Projector Ineqs: {len(lin_ineqs_5)}"
    )

    for tag, cv, yd, qd, rd in lin_eqs_5:
        if not yd and not qd and not rd and cv != 0:
            print(f"  EXACT RATIONAL KERNEL EQUATION REFUTATION AT {tag}: {cv} != 0!")
            return {"n": n, "D": D, "feasible": False, "certified_unsat_exact_Q": True, "refuted_by_kernel_eq": tag, "value": str(cv)}

    for tag, cv, yd, qd, rd in lin_ineqs_5:
        if not yd and not qd and not rd and cv < 0:
            print(f"  EXACT RATIONAL CONSTANT REFUTATION AT {tag}: {cv} < 0!")
            return {"n": n, "D": D, "feasible": False, "certified_unsat_exact_Q": True, "refuted_by_ineq": tag, "value": str(cv)}

    def solve_z3_deg5(fixed_y_map: Dict[int, Fraction] | None, label: str) -> Dict[str, Any]:
        s = z3.Solver()
        yz = [None if (fixed_y_map and yi in fixed_y_map) else z3.Real(f"y_{yi}") for yi in range(num_y)]
        qz = [z3.Real(f"q_{qi}") for qi in range(num_q)]
        rz = [z3.Real(f"r_{ri}") for ri in range(num_r)]

        for yi in range(num_y):
            if yz[yi] is not None:
                s.add(yz[yi] >= -1, yz[yi] <= 1)
        for qi in range(num_q):
            s.add(qz[qi] >= -1, qz[qi] <= 1)
        for ri in range(num_r):
            s.add(rz[ri] >= -1, rz[ri] <= 1)

        def add_row(cv: Fraction, yd: Dict[int, Fraction], qd: Dict[int, Fraction], rd: Dict[int, Fraction], is_eq: bool, seen: set) -> str | None:
            ce = cv
            y_free = {}
            for yi, yv in yd.items():
                if fixed_y_map and yi in fixed_y_map:
                    ce += yv * fixed_y_map[yi]
                else:
                    y_free[yi] = yv
            if not y_free and not qd and not rd:
                if (is_eq and ce != 0) or ((not is_eq) and ce < 0):
                    return str(ce)
                return None

            ld = ce.denominator
            for v in y_free.values():
                ld = math.lcm(ld, v.denominator)
            for v in qd.values():
                ld = math.lcm(ld, v.denominator)
            for v in rd.values():
                ld = math.lcm(ld, v.denominator)
            ci = int(ce * ld)
            yl = sorted((k, int(v * ld)) for k, v in y_free.items() if v != 0)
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
                return None
            seen.add(sig)
            terms = [z3.RatVal(ci, 1)]
            for k, iv in yl:
                terms.append(iv * yz[k])
            for k, iv in ql:
                terms.append(iv * qz[k])
            for k, iv in rl:
                terms.append(iv * rz[k])
            expr = z3.Sum(terms)
            s.add(expr == 0 if is_eq else expr >= 0)
            return None

        seen_eq, seen_in = set(), set()
        for tag_e, cv, yd, qd, rd in lin_eqs_5:
            bad = add_row(cv, yd, qd, rd, True, seen_eq)
            if bad is not None:
                print(f"  [{label}] CONSTANT KERNEL REFUTATION AT {tag_e}: {bad} != 0!")
                return {"feasible_exact_Q": False, "certified_unsat_exact_Q": True, "refuted_by": tag_e, "value": bad}
        for tag_i, cv, yd, qd, rd in lin_ineqs_5:
            bad = add_row(cv, yd, qd, rd, False, seen_in)
            if bad is not None:
                print(f"  [{label}] CONSTANT INEQ REFUTATION AT {tag_i}: {bad} < 0!")
                return {"feasible_exact_Q": False, "certified_unsat_exact_Q": True, "refuted_by": tag_i, "value": bad}

        chk = s.check()
        if chk == z3.unsat:
            print(f"  [{label}] PROVED UNSATISFIABLE OVER EXACT RATIONALS Q BY Z3 ({len(seen_eq)} eqs, {len(seen_in)} ineqs)!")
            return {"feasible_exact_Q": False, "certified_unsat_exact_Q": True, "unique_eqs": len(seen_eq), "unique_ineqs": len(seen_in)}

        assert chk == z3.sat, f"Unexpected Z3 status: {chk}"
        m = s.model()

        def z2f(v) -> Fraction:
            ev = m.eval(v, model_completion=True)
            if z3.is_int_value(ev):
                return Fraction(ev.as_long(), 1)
            return Fraction(ev.numerator_as_long(), ev.denominator_as_long())

        ysol = [fixed_y_map[yi] if (fixed_y_map and yi in fixed_y_map) else z2f(yz[yi]) for yi in range(num_y)]
        qsol = [z2f(qz[qi]) for qi in range(num_q)]
        rsol = [z2f(rz[ri]) for ri in range(num_r)]

        # Independent zero-tolerance verification in `fractions.Fraction`!
        for tag_e, cv, yd, qd, rd in lin_eqs_5:
            val_e = cv + sum(yv * ysol[yi] for yi, yv in yd.items()) + sum(qv * qsol[qi] for qi, qv in qd.items()) + sum(rv * rsol[ri] for ri, rv in rd.items())
            assert val_e == 0, f"Kernel eq {tag_e} failed Q check: {val_e}"
        for tag_i, cv, yd, qd, rd in lin_ineqs_5:
            val_i = cv + sum(yv * ysol[yi] for yi, yv in yd.items()) + sum(qv * qsol[qi] for qi, qv in qd.items()) + sum(rv * rsol[ri] for ri, rv in rd.items())
            assert val_i >= 0, f"Projector ineq {tag_i} failed Q check: {val_i}"

        print(f"  [{label}] CERTIFIED 100% FEASIBLE OVER EXACT RATIONALS Q ({len(seen_eq)} kernel eqs, {len(seen_in)} ineqs)!")
        return {
            "feasible_exact_Q": True,
            "certified_exact_Q": True,
            "unique_kernel_eqs": len(seen_eq),
            "unique_ineqs": len(seen_in),
            "y_rational_exact": [f"{x.numerator}/{x.denominator}" for x in ysol],
            "q_nonzero_count": sum(1 for x in qsol if x != 0),
            "r_nonzero_count": sum(1 for x in rsol if x != 0),
            "r_rational_sample": [f"{x.numerator}/{x.denominator}" for x in rsol[:10]],
        }

    standalone_5 = solve_z3_deg5(None, f"AME({n},{D})_standalone_deg5_brauer_kernel")

    pauli_coupled_5 = None
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        f21 = {yi: ys[yi] for yi in range(num_y) if yg[yi] == ys[yi]}
        pauli_coupled_5 = {
            "pauli_3d_face_21_constants": solve_z3_deg5(f21, "AME(8,4)_deg5_coupled_3D_Pauli_face"),
            "stabilizer_pauli_cert_point": solve_z3_deg5({yi: ys[yi] for yi in range(num_y)}, "AME(8,4)_deg5_coupled_stabilizer_pauli_cert"),
        }

    return {
        "n": n,
        "D": D,
        "num_cubic_y": num_y,
        "num_quartic_q": num_q,
        "num_quintic_r": num_r,
        "num_kernel_equations": len(lin_eqs_5),
        "num_inequalities": len(lin_ineqs_5),
        "feasible": standalone_5["feasible_exact_Q"],
        "certified_exact_Q": standalone_5.get("certified_exact_Q", False),
        "standalone_z3_exact_Q": standalone_5,
        "pauli_coupled_checks": pauli_coupled_5,
    }


if __name__ == "__main__":
    print("=== Benchmark 1: AME(8, 3) (Known Non-Existent) ===")
    r83 = solve_degree5_brauer_sdp(8, 3)

    print("\n=== Benchmark 2: AME(6, 4) (Known Existing Hexacode, Must Pass D=4 Kernel Equations!) ===")
    r64 = solve_degree5_brauer_sdp(6, 4)

    print("\n=== TARGET: AME(8, 4) Degree-5 Walled-Brauer + D=4 Kernel-Ideal SDP ===")
    r84 = solve_degree5_brauer_sdp(8, 4)

    with open(str(_REPO_ROOT / "certificates/degree5_brauer_sdp_ame84.json"), "w") as f:
        json.dump({"ame83": r83, "ame64": r64, "ame84": r84}, f, indent=2)
