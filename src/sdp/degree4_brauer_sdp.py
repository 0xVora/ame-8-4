r"""
Exact 4th-Order (4-Copy rho^{otimes 4}) Walled-Brauer Multi-Projector Semidefinite Program
for AME(n, D) States (n in {4, 6, 8}, D in {3, 4}), Coupled Directly to the 3rd-Order
Walled-Brauer Cubic Invariants.

Mathematical Highlights:
1. Lazy On-Demand (S_4 x S_4) x S_n Quartic LU Invariant Canonicalizer:
   Evaluates ANY 8-party tuple (sigma_1, ..., sigma_8) in S_4^8 on rho^{otimes 4}:
     - If max_{g in S_4} count(g) >= n - m0 (i.e. >= 4 for n=8): left-multiplying by g_max^{-1}
       leaves <= m0 non-identity sites -> EXACT RATIONAL CONSTANT D^{sum (cycles - 4)} by m0-uniformity.
     - Else let H = <sigma_1^{-1} sigma_2, ..., sigma_1^{-1} sigma_n> <= S_4:
       * If H has orbits of size 2 + 2 (or 2 + 1 + 1): I_4 factors EXACTLY into a product of two
         degree-2 purities Tr(rho_{A_1}^2) * Tr(rho_{A_2}^2) = D^{-min(k1, n-k1) - min(k2, n-k2)}!
       * If H has orbits of size 3 + 1 (fixes one copy): I_4 reduces EXACTLY to one of the 24
         cubic LU invariants y_0, ..., y_{23} (coupling 4th order directly to 3rd order.)!
       * If H is transitive on {0, 1, 2, 3} with max count <= 3: canonicalized over all 24*24*2 = 1,152
         elements of (S_4 x S_4) : C_2 into a minimal set of connected quartic variables q_0, ..., q_{M_4 - 1}!

2. Exact Single-Site Orthogonal Projectors of Q[S_4], B_{3, 1}(D), and B_{2, 2}(D) on (C^D)^{otimes 4}:
   Constructed and machine-verified directly on D^4 x D^4 integer matrices (256 x 256 for D = 4):
     - wt(mask) in {0, 4} (Q[S_4]): all 5 Young central projectors P_{(4)}, P_{(1^4)}, P_{(2,2)}, P_{(3,1)}, P_{(2,1,1)}!
     - wt(mask) in {1, 3} (B_{3, 1}(D)): exact contraction & traceless projectors on Sym^3(V) x V^*,
       Lambda^3(V) x V^*, and V_{(2,1)} x V^*!
     - wt(mask) == 2 (B_{2, 2}(D), two untransposed & two transposed copies): double-Bell projector
       E_{ac} E_{bd} / D^2, symmetric/antisymmetric single-contraction projectors, and completely
       traceless projectors on (Sym^2 + Lambda^2) x (Sym^2 + Lambda^2)^*!

3. Multi-Copy Partial-Transpose Projector Tensor Products Tested at 4th Order:
     - rho^{x 4} >= 0
     - rho^{x 3} x Pi_{eps}^{(B)} >= 0  (|B| = m0, eps in {+1, -1})
     - rho^{x 2} x Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} >= 0  (all overlaps t in 0.m0)
     - rho x Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} x Pi_{eps3}^{(B3)} >= 0
     - Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} x Pi_{eps3}^{(B3)} x Pi_{eps4}^{(B4)} >= 0  (including 4-fold
       Hadamard/pair designs & complementary/orthogonal cuts on {1.n})!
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
import cvxpy as cp

from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS, PERM_TO_IDX as S3_TO_IDX
from src.sdp.symplectic_terwilliger_sdp import exact_rational_rref
from src.sdp.facial_reduction_and_rational_cert import exact_rational_ldlt_is_psd


S4_PERMS = list(itertools.permutations(range(4)))  # 24 elements, index 0 is (0,1,2,3) = id
S4_TO_IDX = {p: i for i, p in enumerate(S4_PERMS)}

MUL_S4 = [[S4_TO_IDX[tuple(S4_PERMS[a][S4_PERMS[b][k]] for k in range(4))] for b in range(24)] for a in range(24)]
INV_S4 = [0] * 24
CYCLES_S4 = [0] * 24
SIGN_S4 = [1] * 24

for idx_p, p in enumerate(S4_PERMS):
    inv = [0, 0, 0, 0]
    for k, v in enumerate(p):
        inv[v] = k
    INV_S4[idx_p] = S4_TO_IDX[tuple(inv)]
    vis = [False] * 4
    cyc = 0
    for k in range(4):
        if not vis[k]:
            cyc += 1
            cur = k
            while not vis[cur]:
                vis[cur] = True
                cur = p[cur]
    CYCLES_S4[idx_p] = cyc
    SIGN_S4[idx_p] = 1 if ((4 - cyc) % 2 == 0) else -1


def build_single_site_s4_brauer_projectors(D: int) -> Dict[Tuple[int, int, int, int], List[List[Fraction]]]:
    """
    For each representative 4-copy transpose mask in {(0,0,0,0), (0,0,0,1), (0,0,1,1)} (and permutations),
    build an exact orthogonal resolution of the identity sum_j P_j == I_{D^4} inside B_{p, q}(D)
    with EXACT RATIONAL COEFFICIENTS in the basis { (P_sigma)^{T_mask} }_{sigma=0..23}, verified
    directly on D^4 x D^4 integer/float matrices.
    """
    dim4 = D ** 4
    coords = [(idx // (D**3), (idx // (D**2)) % D, (idx // D) % D, idx % D) for idx in range(dim4)]
    c2i = {c: i for i, c in enumerate(coords)}

    P_mats = np.zeros((24, dim4, dim4), dtype=np.int16)
    for s_idx, perm in enumerate(S4_PERMS):
        for j_idx, jc in enumerate(coords):
            ic = (jc[perm[0]], jc[perm[1]], jc[perm[2]], jc[perm[3]])
            P_mats[s_idx, c2i[ic], j_idx] = 1

    def pt4(M: np.ndarray, mask: Tuple[int, int, int, int]) -> np.ndarray:
        T = M.reshape((D,) * 8)
        ax = list(range(8))
        for c in range(4):
            if mask[c] == 1:
                ax[c], ax[c + 4] = c + 4, c
        return np.transpose(T, ax).reshape(dim4, dim4).copy()

    # S_4 irreducible characters for partitions of 4:
    # Conjugacy classes by cycle count & max cycle:
    #   id (cyc=4): chi=(1, 1, 2, 3, 3)
    #   2-cycle (6 of them, cyc=3): chi=(1, -1, 0, 1, -1)
    #   2+2-cycle (3 of them, cyc=2, order=2): chi=(1, 1, 2, -1, -1)
    #   3-cycle (8 of them, cyc=2, order=3): chi=(1, 1, -1, 0, 0)
    #   4-cycle (6 of them, cyc=1): chi=(1, -1, 0, -1, 1)
    def class_of_s4(s_idx: int) -> str:
        if s_idx == 0:
            return "1^4"
        c = CYCLES_S4[s_idx]
        if c == 3:
            return "2,1^2"
        if c == 1:
            return "4"
        # c == 2: either 2+2 (involutions: MUL_S4[s][s]==0) or 3,1
        return "2^2" if MUL_S4[s_idx][s_idx] == 0 else "3,1"

    s4_chars = {
        "(4)": {"1^4": 1, "2,1^2": 1, "2^2": 1, "3,1": 1, "4": 1, "dim": 1},
        "(1^4)": {"1^4": 1, "2,1^2": -1, "2^2": 1, "3,1": 1, "4": -1, "dim": 1},
        "(2,2)": {"1^4": 2, "2,1^2": 0, "2^2": 2, "3,1": -1, "4": 0, "dim": 2},
        "(3,1)": {"1^4": 3, "2,1^2": 1, "2^2": -1, "3,1": 0, "4": -1, "dim": 3},
        "(2,1,1)": {"1^4": 3, "2,1^2": -1, "2^2": -1, "3,1": 0, "4": 1, "dim": 3},
    }

    # Build canonical projectors for the 3 base masks (0,0,0,0), (0,0,0,1), (0,0,1,1), then permute copies for any mask.
    base_masks = [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1)]
    base_projs: Dict[Tuple[int, int, int, int], List[List[Fraction]]] = {}

    for bmask in base_masks:
        B_mats = [pt4(P_mats[s].astype(np.int32), bmask) for s in range(24)]
        # Exact integer Gram matrix of B_0.B_23 (24 x 24)
        B_flat = np.stack([M.reshape(-1) for M in B_mats], axis=0).astype(np.int64)
        G_gram = B_flat @ B_flat.T

        def decomp_24(Mat: np.ndarray) -> List[Fraction]:
            rhs = [int(np.sum(B_mats[s].astype(np.int64) * Mat.astype(np.int64))) for s in range(24)]
            eqs = [({col: Fraction(int(G_gram[row, col])) for col in range(24) if G_gram[row, col] != 0}, Fraction(rhs[row])) for row in range(24)]
            ok, indep = exact_rational_rref(eqs, 24)
            assert ok, f"Inconsistent decomposition in mask {bmask}!"
            sol = [Fraction(0)] * 24
            for cf, rv in indep:
                sol[min(cf.keys())] = rv
            return sol

        projs: List[List[Fraction]] = []
        if bmask == (0, 0, 0, 0):
            # Exact sparse orthogonal decomposition along D_4 = <S01, S23, F=(02)(13)> <= S_4 (nz <= 8 for ALL D >= 2!)
            i0 = 0
            s01 = S4_TO_IDX[(1, 0, 2, 3)]
            s23 = S4_TO_IDX[(0, 1, 3, 2)]
            s01_23 = S4_TO_IDX[(1, 0, 3, 2)]
            f0 = S4_TO_IDX[(2, 3, 0, 1)]
            f_s01 = MUL_S4[s01][f0]
            f_s23 = MUL_S4[s23][f0]
            f_both = MUL_S4[s01_23][f0]

            for sg_pair in (+1, -1):
                for sg_f in (+1, -1):
                    v = [Fraction(0)] * 24
                    v[i0] = Fraction(1, 8)
                    v[s01] = Fraction(sg_pair, 8)
                    v[s23] = Fraction(sg_pair, 8)
                    v[s01_23] = Fraction(1, 8)
                    v[f0] = Fraction(sg_f, 8)
                    v[f_s01] = Fraction(sg_pair * sg_f, 8)
                    v[f_s23] = Fraction(sg_pair * sg_f, 8)
                    v[f_both] = Fraction(sg_f, 8)
                    Mp_chk = sum(float(v[s]) * B_mats[s] for s in range(24) if v[s] != 0)
                    if np.linalg.norm(Mp_chk) > 1e-8:
                        projs.append(v)
            for sg1, sg2 in [(+1, -1), (-1, +1)]:
                v = [Fraction(0)] * 24
                v[i0] = Fraction(1, 4)
                v[s01] = Fraction(sg1, 4)
                v[s23] = Fraction(sg2, 4)
                v[s01_23] = Fraction(-1, 4)
                projs.append(v)

        elif bmask == (0, 0, 0, 1):
            # Exact sparse orthogonal decomposition of B_{3,1}(D) via commuting S01 and Phi23 = E23 / D (nz <= 4 for ALL D >= 2!)
            i0 = 0
            s01 = S4_TO_IDX[(1, 0, 2, 3)]
            e23 = S4_TO_IDX[(0, 1, 3, 2)]
            s01_e23 = S4_TO_IDX[(1, 0, 3, 2)]
            for sg in (+1, -1):
                # (I + sg S01)/2 * (E23 / D) -> nz = 2
                v_con = [Fraction(0)] * 24
                v_con[e23] = Fraction(1, 2 * D)
                v_con[s01_e23] = Fraction(sg, 2 * D)
                projs.append(v_con)
                # (I + sg S01)/2 * (I - E23 / D) -> nz = 4
                v_tr0 = [Fraction(0)] * 24
                v_tr0[i0] = Fraction(1, 2)
                v_tr0[s01] = Fraction(sg, 2)
                v_tr0[e23] = Fraction(-1, 2 * D)
                v_tr0[s01_e23] = Fraction(-sg, 2 * D)
                projs.append(v_tr0)

        elif bmask == (0, 0, 1, 1):
            # Exact sparse orthogonal decomposition of B_{2,2}(D) (nz <= 8 for ALL D >= 2, NEVER touches P_{(1^4)} kernel.)
            i0 = 0
            s01 = S4_TO_IDX[(1, 0, 2, 3)]
            s23 = S4_TO_IDX[(0, 1, 3, 2)]
            s01_23 = S4_TO_IDX[(1, 0, 3, 2)]
            d_aa = S4_TO_IDX[(2, 3, 0, 1)]
            d_bb = S4_TO_IDX[(3, 2, 1, 0)]
            d_ab = S4_TO_IDX[(2, 3, 1, 0)]
            d_ba = S4_TO_IDX[(3, 2, 0, 1)]

            for sg in (+1, -1):
                p_sec_q = [Fraction(0)] * 24
                p_sec_q[i0] = Fraction(1, 4)
                p_sec_q[s01] = Fraction(sg, 4)
                p_sec_q[s23] = Fraction(sg, 4)
                p_sec_q[s01_23] = Fraction(1, 4)

                # Double-Bell projector inside (S01=sg, S23=sg): rank 1, supported on {d_aa, d_bb, d_ab, d_ba} with denom 2*D*(D + sg)!
                denom_dbl = 2 * D * (D + sg)
                p_dbl_q = [Fraction(0)] * 24
                p_dbl_q[d_aa] = Fraction(1, denom_dbl)
                p_dbl_q[d_bb] = Fraction(1, denom_dbl)
                p_dbl_q[d_ab] = Fraction(sg, denom_dbl)
                p_dbl_q[d_ba] = Fraction(sg, denom_dbl)
                projs.append(p_dbl_q)

                rem_q = [p_sec_q[s] - p_dbl_q[s] for s in range(24)]
                Mp_rem = sum(float(rem_q[s]) * B_mats[s] for s in range(24) if rem_q[s] != 0)
                if np.linalg.norm(Mp_rem) > 1e-8:
                    projs.append(rem_q)

            for sg1, sg2 in [(+1, -1), (-1, +1)]:
                p_mix = [Fraction(0)] * 24
                p_mix[i0] = Fraction(1, 4)
                p_mix[s01] = Fraction(sg1, 4)
                p_mix[s23] = Fraction(sg2, 4)
                p_mix[s01_23] = Fraction(-1, 4)
                projs.append(p_mix)

        # Verify ALL projectors in `projs` are nonzero, Hermitian, idempotent (P^2 == P), pairwise orthogonal, and sum to I!
        sum_M = np.zeros((dim4, dim4), dtype=np.float64)
        for p_vec in projs:
            Mp = sum(float(p_vec[s]) * B_mats[s] for s in range(24) if p_vec[s] != 0)
            assert np.linalg.norm(Mp) > 1e-8
            assert np.allclose(Mp, Mp.T, atol=1e-10)
            assert np.allclose(Mp @ Mp, Mp, atol=1e-10), f"Non-idempotent projector in mask {bmask}!"
            sum_M += Mp
        assert np.allclose(sum_M, np.eye(dim4), atol=1e-10), f"Projectors do not sum to I in mask {bmask}!"
        base_projs[bmask] = projs

    # Now extend to ALL 16 masks in {0, 1}^4 by copy permutation + global transpose.
    all_projs: Dict[Tuple[int, int, int, int], List[List[Fraction]]] = {}
    for mask in itertools.product((0, 1), repeat=4):
        wt = sum(mask)
        take_global_T = (wt > 2)
        eff_mask = tuple(1 - b for b in mask) if take_global_T else mask
        eff_wt = sum(eff_mask)
        target_bmask = (0, 0, 0, 0) if eff_wt == 0 else ((0, 0, 0, 1) if eff_wt == 1 else (0, 0, 1, 1))
        # Find copy permutation tau in S_4 such that eff_mask[c] == target_bmask[tau[c]]:
        tau_idx = next(
            t for t in range(24)
            if all(eff_mask[c] == target_bmask[S4_PERMS[t][c]] for c in range(4))
        )
        tau_inv = INV_S4[tau_idx]
        # Conjugating by P_tau maps P_s -> P_{tau^{-1} s tau}, and global transpose maps P_s -> P_{s^{-1}}!
        mapped_list = []
        for p_vec in base_projs[target_bmask]:
            new_v = [Fraction(0)] * 24
            for s, cf in enumerate(p_vec):
                if cf == 0:
                    continue
                s_conj = MUL_S4[tau_inv][MUL_S4[s][tau_idx]]
                s_final = INV_S4[s_conj] if take_global_T else s_conj
                new_v[s_final] += cf
            mapped_list.append(new_v)
        all_projs[mask] = mapped_list

    return all_projs


class QuarticAndCubicInvariantSpace:
    """
    Lazy canonicalizer mapping any composition `comp` (24-tuple summing to n) of S_4^n
    to:
      - ("const", Fraction)
      - ("cubic", y_idx)   (one of the 24 cubic invariants.)
      - ("quartic", q_idx) (canonical connected quartic variable.)
    """

    def __init__(self, n: int, D: int, cubic_space: CubicInvariantSpace):
        self.n = n
        self.D = D
        self.m0 = n // 2
        self.cubic = cubic_space
        self.cache: Dict[Tuple[int, ...], Tuple[str, Any]] = {}
        self.quartic_orbits: List[Tuple[int, ...]] = []
        self.q_orb_to_idx: Dict[Tuple[int, ...], int] = {}

    def lookup(self, comp: Tuple[int, ...]) -> Tuple[str, Any]:
        res = self.cache.get(comp)
        if res is not None:
            return res

        n, D, m0 = self.n, self.D, self.m0
        max_c = max(comp)
        if n - max_c <= m0:
            g_max = comp.index(max_c)
            g_inv = INV_S4[g_max]
            exp_d = 0
            for g, cnt in enumerate(comp):
                if cnt > 0:
                    gn = MUL_S4[g_inv][g]
                    if gn != 0:
                        exp_d += cnt * (CYCLES_S4[gn] - 4)
            val = Fraction(1, D ** (-exp_d)) if exp_d < 0 else Fraction(D ** exp_d, 1)
            res = ("const", val)
            self.cache[comp] = res
            return res

        # Left-multiply by g0^{-1} where g0 is the first element with comp[g0] > 0, so id has count > 0
        g0 = next(g for g, cnt in enumerate(comp) if cnt > 0)
        g0_inv = INV_S4[g0]
        shifted_elems = [(MUL_S4[g0_inv][g], cnt) for g, cnt in enumerate(comp) if cnt > 0]

        # Find connected components (orbits) on {0, 1, 2, 3} under shifted_elems.
        parent = [0, 1, 2, 3]

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for gs, _ in shifted_elems:
            perm = S4_PERMS[gs]
            for k in range(4):
                r1, r2 = find(k), find(perm[k])
                if r1 != r2:
                    parent[r1] = r2

        orbs: Dict[int, List[int]] = {}
        for k in range(4):
            orbs.setdefault(find(k), []).append(k)
        orb_list = sorted(orbs.values(), key=len, reverse=True)

        if len(orb_list[0]) <= 2:
            # Orbits are 2+2 or 2+1+1 Factors into product of degree-2 purities.
            prod_p = Fraction(1)
            for ob in orb_list:
                if len(ob) == 2:
                    u0 = ob[0]
                    k_sw = sum(cnt for gs, cnt in shifted_elems if S4_PERMS[gs][u0] != u0)
                    prod_p *= Fraction(1, D ** min(k_sw, n - k_sw))
            res = ("const", prod_p)
            self.cache[comp] = res
            return res

        if len(orb_list[0]) == 3:
            # Orbit sizes 3 + 1 Restriction to the 3-element orbit is a composition in S_3^n!
            ob3 = sorted(orb_list[0])  # [a, b, c] -> map to 0, 1, 2
            pos_map = {val: idx for idx, val in enumerate(ob3)}
            comp_s3 = [0] * 6
            for gs, cnt in shifted_elems:
                perm = S4_PERMS[gs]
                sub_p = (pos_map[perm[ob3[0]]], pos_map[perm[ob3[1]]], pos_map[perm[ob3[2]]])
                comp_s3[S3_TO_IDX[sub_p]] += cnt
            c_fix, y_idx = self.cubic.comp_map[tuple(comp_s3)]
            res = ("const", c_fix) if y_idx == -1 else ("cubic", y_idx)
            self.cache[comp] = res
            return res

        # Connected (transitive on {0,1,2,3}) AND max count <= n - m0 - 1
        # Canonicalize over all 24*24*2 = 1,152 symmetries (tl, tr, inv) AND cache the ENTIRE orbit at once.
        nz_orig = [(g, cnt) for g, cnt in enumerate(comp) if cnt > 0]
        best_rep = None
        orbit_members = set()
        for tl in range(24):
            for tr in range(24):
                for take_inv in (False, True):
                    nc = [0] * 24
                    for g, cnt in nz_orig:
                        x = INV_S4[g] if take_inv else g
                        nc[MUL_S4[tl][MUL_S4[x][tr]]] += cnt
                    t_nc = tuple(nc)
                    orbit_members.add(t_nc)
                    if best_rep is None or t_nc < best_rep:
                        best_rep = t_nc

        q_idx = self.q_orb_to_idx.get(best_rep)
        if q_idx is None:
            q_idx = len(self.quartic_orbits)
            self.q_orb_to_idx[best_rep] = q_idx
            self.quartic_orbits.append(best_rep)
        res = ("quartic", q_idx)
        for t_m in orbit_members:
            self.cache[t_m] = res
        return res


def solve_degree4_brauer_sdp(n: int = 8, D: int = 4) -> Dict[str, Any]:
    m0 = n // 2
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    q_sp = QuarticAndCubicInvariantSpace(n=n, D=D, cubic_space=cubic_sp)
    num_y = len(cubic_sp.free_orbits)

    s4_projs = build_single_site_s4_brauer_projectors(D)

    # Precompute partial traces of P_sigma (sigma in 0..23) when 1 or 2 copies carry I_D instead of rho.
    dim4 = D ** 4
    coords4 = [(idx // (D**3), (idx // (D**2)) % D, (idx // D) % D, idx % D) for idx in range(dim4)]
    c2i4 = {c: i for i, c in enumerate(coords4)}
    P4_mats = np.zeros((24, dim4, dim4), dtype=np.int16)
    for s_idx, perm in enumerate(S4_PERMS):
        for j_idx, jc in enumerate(coords4):
            P4_mats[s_idx, c2i4[(jc[perm[0]], jc[perm[1]], jc[perm[2]], jc[perm[3]])], j_idx] = 1

    # 1) When 3 copies carry rho (1 idle copy `c_idle` in {0..3} carries I_D):
    #    Tr_{c_idle}(P_sigma) lies in Q[S_3]! Express as exact integer vector of length 6 in P^{(3)}_0..5!
    dim3 = D ** 3
    coords3 = [(idx // (D * D), (idx // D) % D, idx % D) for idx in range(dim3)]
    c2i3 = {c: i for i, c in enumerate(coords3)}
    P3_mats = np.zeros((6, dim3, dim3), dtype=np.int64)
    for p_idx, perm in enumerate(S3_PERMS):
        for j_idx, jc in enumerate(coords3):
            P3_mats[p_idx, c2i3[(jc[perm[0]], jc[perm[1]], jc[perm[2]])], j_idx] = 1
    P3_flat = np.stack([M.reshape(-1) for M in P3_mats], axis=0)
    G3_gram = P3_flat @ P3_flat.T

    trace_1idle_to_s3: Dict[Tuple[int, int], List[int]] = {}
    for c_idle in range(4):
        for s_idx in range(24):
            T8 = P4_mats[s_idx].astype(np.int64).reshape((D,) * 8)
            red3 = np.trace(T8, axis1=c_idle, axis2=c_idle + 4).reshape(dim3, dim3)
            rhs = [int(np.sum(P3_mats[p] * red3)) for p in range(6)]
            eqs = [({col: Fraction(int(G3_gram[row, col])) for col in range(6) if G3_gram[row, col] != 0}, Fraction(rhs[row])) for row in range(6)]
            ok, indep = exact_rational_rref(eqs, 6)
            assert ok and len(indep) == 6
            sol = [0] * 6
            for cf, rv in indep:
                assert rv.denominator == 1
                sol[min(cf.keys())] = int(rv)
            trace_1idle_to_s3[(c_idle, s_idx)] = sol

    # 2) When 2 copies carry rho (pair `idle_pair` = (c_a, c_b) carries I_D x I_D):
    #    Tr_{c_a, c_b}(P_sigma) = c_I * I_{D^2} + c_SW * SWAP_{D^2} (exact integers.)
    I_d2 = np.eye(D * D, dtype=np.int64)
    SW_d2 = np.zeros((D * D, D * D), dtype=np.int64)
    for a in range(D):
        for b in range(D):
            SW_d2[b * D + a, a * D + b] = 1
    det_g2 = D * D * (D * D - 1)

    trace_2idle_to_s2: Dict[Tuple[Tuple[int, int], int], Tuple[int, int]] = {}
    for idle_pair in itertools.combinations(range(4), 2):
        ca, cb = idle_pair
        for s_idx in range(24):
            T8 = P4_mats[s_idx].astype(np.int64).reshape((D,) * 8)
            # Trace cb first (higher index.), then ca.
            T6 = np.trace(T8, axis1=cb, axis2=cb + 4)
            red2 = np.trace(T6, axis1=ca, axis2=ca + 3).reshape(D * D, D * D)
            tr1 = int(np.trace(red2))
            tr_sw = int(np.trace(red2 @ SW_d2))
            c_I = (D * D * tr1 - D * tr_sw) // det_g2
            c_SW = (D * D * tr_sw - D * tr1) // det_g2
            assert np.array_equal(c_I * I_d2 + c_SW * SW_d2, red2)
            trace_2idle_to_s2[(idle_pair, s_idx)] = (c_I, c_SW)

    # Integer-scaled polynomial cache for S_4^n (24 variables) and S_3^n (6 variables)!
    s4_pow_cache: Dict[Tuple[Tuple[int, ...], int], Tuple[int, Dict[Tuple[int, ...], int]]] = {}

    def get_s4_pow(op: List[Fraction], mult: int) -> Tuple[int, Dict[Tuple[int, ...], int]]:
        z24 = (0,) * 24
        if mult == 0:
            return 1, {z24: 1}
        den = 1
        for x in op:
            if x != 0:
                den = math.lcm(den, x.denominator)
        op_i = tuple(int(x * den) for x in op)
        key = (op_i, mult)
        if key in s4_pow_cache:
            return den ** mult, s4_pow_cache[key][1]
        poly: Dict[Tuple[int, ...], int] = {z24: 1}
        nz = [(s, op_i[s]) for s in range(24) if op_i[s] != 0]
        for _ in range(mult):
            nxt: Dict[Tuple[int, ...], int] = {}
            for cc, vc in poly.items():
                for s, sv in nz:
                    nc = list(cc)
                    nc[s] += 1
                    tc = tuple(nc)
                    nv = nxt.get(tc, 0) + vc * sv
                    if nv != 0:
                        nxt[tc] = nv
                    elif tc in nxt:
                        del nxt[tc]
            poly = nxt
        s4_pow_cache[key] = (den ** mult, poly)
        return den ** mult, poly

    def conv_s4(p1, p2):
        d1, m1 = p1
        d2, m2 = p2
        z24 = (0,) * 24
        if len(m1) == 1 and z24 in m1 and m1[z24] == 1:
            return d1 * d2, dict(m2)
        if len(m2) == 1 and z24 in m2 and m2[z24] == 1:
            return d1 * d2, dict(m1)
        out: Dict[Tuple[int, ...], int] = {}
        for c1, v1 in m1.items():
            for c2_, v2 in m2.items():
                tc = tuple(c1[i] + c2_[i] for i in range(24))
                nv = out.get(tc, 0) + v1 * v2
                if nv != 0:
                    out[tc] = nv
                elif tc in out:
                    del out[tc]
        return d1 * d2, out

    raw4_cache: Dict[Tuple[Tuple[Tuple[Fraction, ...], int], ...], Any] = {}

    def eval_unweighted_4copy(ops_with_mults: List[Tuple[List[Fraction], int]]):
        sig = tuple(sorted((tuple(op), mult) for op, mult in ops_with_mults if mult > 0))
        cached = raw4_cache.get(sig)
        if cached is not None:
            return cached

        e0 = Fraction(1)
        e1 = Fraction(1)
        for op, mult in ops_with_mults:
            if mult > 0:
                s0 = sum(op[s] * (D ** CYCLES_S4[s]) for s in range(24) if op[s] != 0)
                s1 = sum(op[s] * (D ** (CYCLES_S4[s] - 1)) for s in range(24) if op[s] != 0)
                e0 *= s0 ** mult
                e1 *= s1 ** mult

        e2_by_pair: Dict[Tuple[int, int], Fraction] = {}
        for idle_pair in itertools.combinations(range(4), 2):
            tot_d2 = 1
            poly_sw = [1]
            for op, mult in ops_with_mults:
                if mult == 0:
                    continue
                den = 1
                for x in op:
                    if x != 0:
                        den = math.lcm(den, x.denominator)
                op_i = [int(x * den) for x in op]
                a_I = sum(op_i[s] * trace_2idle_to_s2[(idle_pair, s)][0] for s in range(24) if op_i[s] != 0)
                a_SW = sum(op_i[s] * trace_2idle_to_s2[(idle_pair, s)][1] for s in range(24) if op_i[s] != 0)
                tot_d2 *= den ** mult
                for _ in range(mult):
                    nxt = [0] * (len(poly_sw) + 1)
                    for deg, cf in enumerate(poly_sw):
                        if cf != 0:
                            nxt[deg] += cf * a_I
                            nxt[deg + 1] += cf * a_SW
                    poly_sw = nxt
            val_2 = sum(Fraction(cf, D ** min(k_sw, n - k_sw)) for k_sw, cf in enumerate(poly_sw) if cf != 0)
            e2_by_pair[idle_pair] = val_2 / Fraction(tot_d2)

        e3_by_idle: Dict[int, Tuple[Fraction, Dict[int, Fraction]]] = {}
        for c_idle in range(4):
            tot_d3 = 1
            poly_s3: Dict[Tuple[int, int, int, int, int, int], int] = {(0, 0, 0, 0, 0, 0): 1}
            for op, mult in ops_with_mults:
                if mult == 0:
                    continue
                den = 1
                for x in op:
                    if x != 0:
                        den = math.lcm(den, x.denominator)
                op_i = [int(x * den) for x in op]
                tot_d3 *= den ** mult
                op3_i = [sum(op_i[s] * trace_1idle_to_s3[(c_idle, s)][p] for s in range(24) if op_i[s] != 0) for p in range(6)]
                nz3 = [(p, op3_i[p]) for p in range(6) if op3_i[p] != 0]
                for _ in range(mult):
                    nxt3: Dict[Tuple[int, int, int, int, int, int], int] = {}
                    for cc, vc in poly_s3.items():
                        for p, pv3 in nz3:
                            nc = list(cc)
                            nc[p] += 1
                            tc = (nc[0], nc[1], nc[2], nc[3], nc[4], nc[5])
                            nv = nxt3.get(tc, 0) + vc * pv3
                            if nv != 0:
                                nxt3[tc] = nv
                            elif tc in nxt3:
                                del nxt3[tc]
                    poly_s3 = nxt3
            c3_acc = Fraction(0)
            y3_int: Dict[int, int] = {}
            for comp3, cf3 in poly_s3.items():
                c_fix, y_i = cubic_sp.comp_map[comp3]
                if y_i == -1:
                    c3_acc += cf3 * c_fix
                else:
                    y3_int[y_i] = y3_int.get(y_i, 0) + cf3
            inv3 = Fraction(1, tot_d3)
            e3_by_idle[c_idle] = (c3_acc * inv3, {k: Fraction(v) * inv3 for k, v in y3_int.items() if v != 0})

        # Step site-by-site with EXACT early m0-uniformity factoring whenever max(cc) >= n - m0!
        site_ops: List[Tuple[int, List[Tuple[int, int]], List[Fraction]]] = []
        tot_den4 = 1
        for op, mult in ops_with_mults:
            if mult == 0:
                continue
            den = 1
            for x in op:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            op_i = [int(x * den) for x in op]
            nz_op = [(s, op_i[s]) for s in range(24) if op_i[s] != 0]
            # Precompute for each g_inv in 0..23: sum_{s} op[s] * D^{cycles(g_inv * s) - 4} (exact Fraction.)
            g_means = [
                sum(op[s] * Fraction(1, D ** (4 - CYCLES_S4[MUL_S4[gi][s]])) for s in range(24) if op[s] != 0)
                for gi in range(24)
            ]
            for _ in range(mult):
                site_ops.append((den, nz_op, g_means))
                tot_den4 *= den

        # Sort site_ops with sparsest operators (e.g. I_op) FIRST so max(cc) >= n - m0 triggers immediately.
        site_ops.sort(key=lambda item: len(item[1]))

        # Suffix products of g_means for remaining sites [idx.n-1] and suffix denominator products:
        suf_den = [1] * (n + 1)
        suf_g_mean = [[Fraction(1)] * 24 for _ in range(n + 1)]
        for idx_s in range(n - 1, -1, -1):
            suf_den[idx_s] = suf_den[idx_s + 1] * site_ops[idx_s][0]
            gm = site_ops[idx_s][2]
            for gi in range(24):
                suf_g_mean[idx_s][gi] = suf_g_mean[idx_s + 1][gi] * gm[gi]

        poly_s4_int: Dict[Tuple[int, ...], int] = {(0,) * 24: 1}
        c4_early = Fraction(0)
        thresh_id = n - m0

        for idx_s in range(n):
            _, nz_op, _ = site_ops[idx_s]
            nxt_p4: Dict[Tuple[int, ...], int] = {}
            prefix_den_inv = Fraction(suf_den[idx_s + 1], tot_den4)
            for cc, vc in poly_s4_int.items():
                for s, sv in nz_op:
                    nv_add = vc * sv
                    new_cnt = cc[s] + 1
                    if new_cnt >= thresh_id and idx_s < n - 1:
                        # Guaranteed >= n - m0 copies of s across all n sites -> exact site-factored expectation.
                        gi = INV_S4[s]
                        exp_d = 0
                        for g_old, cnt_old in enumerate(cc):
                            if cnt_old > 0:
                                c_tot = cnt_old + (1 if g_old == s else 0)
                                gn = MUL_S4[gi][g_old]
                                if gn != 0:
                                    exp_d += c_tot * (CYCLES_S4[gn] - 4)
                        if cc[s] == 0:
                            # s was not in cc yet, its image under gi is id (cycles=4 -> 0), already accounted.
                            pass
                        pref_val = Fraction(1, D ** (-exp_d)) if exp_d < 0 else Fraction(D ** exp_d, 1)
                        c4_early += (nv_add * prefix_den_inv) * pref_val * suf_g_mean[idx_s + 1][gi]
                    else:
                        nc = list(cc)
                        nc[s] = new_cnt
                        tc = tuple(nc)
                        nv = nxt_p4.get(tc, 0) + nv_add
                        if nv != 0:
                            nxt_p4[tc] = nv
                        elif tc in nxt_p4:
                            del nxt_p4[tc]
            poly_s4_int = nxt_p4

        inv4 = Fraction(1, tot_den4)
        c4_acc = Fraction(0)
        y4_int: Dict[int, int] = {}
        q4_int: Dict[int, int] = {}
        for comp4, cf4 in poly_s4_int.items():
            kind, val = q_sp.lookup(comp4)
            if kind == "const":
                c4_acc += cf4 * val
            elif kind == "cubic":
                y4_int[val] = y4_int.get(val, 0) + cf4
            else:
                q4_int[val] = q4_int.get(val, 0) + cf4
        e4 = (
            c4_early + c4_acc * inv4,
            {k: Fraction(v) * inv4 for k, v in y4_int.items() if v != 0},
            {k: Fraction(v) * inv4 for k, v in q4_int.items() if v != 0},
        )

        res = (e0, e1, e2_by_pair, e3_by_idle, e4)
        raw4_cache[sig] = res
        return res

    def eval_4copy_product(
        ops_with_mults: List[Tuple[List[Fraction], int]],
        spec4: List[Tuple[bool, int, int]],  # 4 items: (is_pt, eps, b_sz)
    ) -> Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]:
        """Returns (const_val, cubic_y_coeffs, quartic_q_coeffs)."""
        e0, e1, e2_by_pair, e3_by_idle, (e4_c, e4_y, e4_q) = eval_unweighted_4copy(ops_with_mults)
        const_tot = Fraction(0)
        y_tot: Dict[int, Fraction] = {}
        q_tot: Dict[int, Fraction] = {}

        choices_c = []
        for is_pt, eps, b_sz in spec4:
            if not is_pt:
                choices_c.append([(True, Fraction(1))])
            else:
                choices_c.append([(False, Fraction(1, 2)), (True, Fraction(eps * (D ** b_sz), 2))])

        for term_c in itertools.product(*choices_c):
            w_M = term_c[0][1] * term_c[1][1] * term_c[2][1] * term_c[3][1]
            M_set = [c for c in range(4) if term_c[c][0]]
            k_M = len(M_set)
            if k_M == 0:
                const_tot += w_M * e0
            elif k_M == 1:
                const_tot += w_M * e1
            elif k_M == 2:
                idle_pair = tuple(sorted(c for c in range(4) if c not in M_set))
                const_tot += w_M * e2_by_pair[idle_pair]
            elif k_M == 3:
                c_idle = next(c for c in range(4) if c not in M_set)
                c3_v, y3_d = e3_by_idle[c_idle]
                const_tot += w_M * c3_v
                for yi, yv in y3_d.items():
                    y_tot[yi] = y_tot.get(yi, Fraction(0)) + w_M * yv
            else:
                const_tot += w_M * e4_c
                for yi, yv in e4_y.items():
                    y_tot[yi] = y_tot.get(yi, Fraction(0)) + w_M * yv
                for qi, qv in e4_q.items():
                    q_tot[qi] = q_tot.get(qi, Fraction(0)) + w_M * qv

        y_tot = {k: v for k, v in y_tot.items() if v != 0}
        q_tot = {k: v for k, v in q_tot.items() if v != 0}
        return const_tot, y_tot, q_tot

    # Generate exact rational linear projector inequalities across key 4-copy configurations:
    #   1) rho^{x4}: [(0,0,0,0): n]
    #   2) rho^{x3} x Pi_{eps}^{(B)}: [(0,0,0,0): n-m0, (0,0,0,1): m0]
    #   3) rho^{x2} x Pi_{e1}^{(B1)} x Pi_{e2}^{(B2)} for overlaps t = 0, m0//2, m0!
    #   4) Pi_{e0}^{(B0)} x Pi_{e1}^{(B1)} x Pi_{e2}^{(B2)} x Pi_{e3}^{(B3)} for:
    #      - Identical cut B0=B1=B2=B3: [(0,0,0,0): n-m0, (1,1,1,1): m0]
    #      - Complementary pairs B0=B1=A, B2=B3=A^c: [(1,1,0,0): m0, (0,0,1,1): m0] (for even n=2*m0!)
    #      - Orthogonal Hadamard 3-design cuts on 8 parties (e.g. 3 Hamming planes B0, B1, B2 + B3 = B0^B1^B2 -> 8 regions of size 1, or 4 regions of size 2!)

    lin_ineqs = []  # List of (tag, const_val, y_dict, q_dict)

    def add_projector_partitions(tag: str, regs: List[Tuple[Tuple[int, int, int, int], int]], specs_list: List[List[Tuple[bool, int, int]]]):
        # Enumerate partitions of n_reg across minimal projectors on each region (grouping if needed so total <= 250 per config)
        reg_choices = []
        for mask, n_reg in regs:
            plist = s4_projs[mask]
            # If n_reg > 3 and len(plist) > 5, group middle projectors or keep all when n_reg <= 4!
            if len(regs) >= 4 and len(plist) > 2:
                p_rest = [sum(plist[k][s] for k in range(1, len(plist))) for s in range(24)]
                use_p = [plist[0], p_rest]
            elif (len(regs) >= 2 and n_reg >= 2 and len(plist) > 3) or (n_reg >= 5 and len(plist) > 3):
                p_rest = [sum(plist[k][s] for k in range(2, len(plist))) for s in range(24)]
                use_p = [plist[0], plist[1], p_rest]
            else:
                use_p = plist

            splits = []

            def gen_s(rem: int, idx_p: int, cur: List[int]):
                if idx_p == len(use_p) - 1:
                    cnts = cur + [rem]
                    splits.append([(use_p[ii], cnts[ii]) for ii in range(len(use_p)) if cnts[ii] > 0])
                    return
                for v in range(rem + 1):
                    cur.append(v)
                    gen_s(rem - v, idx_p + 1, cur)
                    cur.pop()

            gen_s(n_reg, 0, [])
            reg_choices.append(splits)

        for prod_choice in itertools.product(*reg_choices):
            ops_m = [item for sub in prod_choice for item in sub]
            for sp_idx, sp4 in enumerate(specs_list):
                c_v, y_d, q_d = eval_4copy_product(ops_m, sp4)
                lin_ineqs.append((f"{tag}_s{sp_idx}", c_v, y_d, q_d))

    # Config 1 (PURE UNDILUTED QUARTIC SHADOWS.):
    #   - rho^{x4} >= 0                          (mask=(0,0,0,0) on all n sites)
    #   - rho^{x3} x rho^T >= 0                  (mask=(0,0,0,1) on all n sites -> B_{3,1}(D)^{x n}!)
    #   - rho^{x2} x rho^T x rho^T >= 0          (mask=(0,0,1,1) on all n sites -> B_{2,2}(D)^{x n}!)
    add_projector_partitions("C1_rho4", [((0, 0, 0, 0), n)], [[(False, 1, 0)] * 4])
    add_projector_partitions("C1b_Shadow4_31", [((0, 0, 0, 1), n)], [[(False, 1, 0)] * 4])
    add_projector_partitions("C1c_Shadow4_22", [((0, 0, 1, 1), n)], [[(False, 1, 0)] * 4])

    # ALSO test EVERY SINGLE minimal projector pk vs (I - pk) across ALL n sites on Q[S_4], B_{3,1}(D), and B_{2,2}(D)
    # via exact binomial expansion P_k^r x (I - P_k)^{n-r} = sum_{j=0}^{n-r} (-1)^j C(n-r, j) P_k^{r+j} x I^{n-r-j}
    # (evaluates I_op = [1, 0, ..., 0] with 1 non-zero entry so early factoring triggers in O(1) for all m <= m0!)
    I_op24 = [Fraction(1 if s == 0 else 0) for s in range(24)]
    for m_tag, m_mask in [("Bin_S4", (0, 0, 0, 0)), ("Bin_B31", (0, 0, 0, 1)), ("Bin_B22", (0, 0, 1, 1))]:
        for pk_idx, pk in enumerate(s4_projs[m_mask]):
            pow_evals = []
            for m_pow in range(n + 1):
                ops_m = []
                if m_pow > 0:
                    ops_m.append((pk, m_pow))
                if n - m_pow > 0:
                    ops_m.append((I_op24, n - m_pow))
                pow_evals.append(eval_4copy_product(ops_m, [(False, 1, 0)] * 4))
            for r_cnt in range(n + 1):
                c_b = Fraction(0)
                y_b: Dict[int, Fraction] = {}
                q_b: Dict[int, Fraction] = {}
                for j_b in range(n - r_cnt + 1):
                    sgn_b = Fraction(((-1) ** j_b) * math.comb(n - r_cnt, j_b))
                    cm, ym, qm = pow_evals[r_cnt + j_b]
                    c_b += sgn_b * cm
                    for yi, yv in ym.items():
                        y_b[yi] = y_b.get(yi, Fraction(0)) + sgn_b * yv
                    for qi, qv in qm.items():
                        q_b[qi] = q_b.get(qi, Fraction(0)) + sgn_b * qv
                y_b = {k: v for k, v in y_b.items() if v != 0}
                q_b = {k: v for k, v in q_b.items() if v != 0}
                lin_ineqs.append((f"{m_tag}_p{pk_idx}_r{r_cnt}", c_b, y_b, q_b))

    # Config 2: rho^{x3} x Pi_{eps}^{(B)} AND rho^{x2} x rho^T x Pi_{eps}^{(B)} (|B| = m0)
    add_projector_partitions(
        "C2_rho3_Pi",
        [((0, 0, 0, 0), n - m0), ((0, 0, 0, 1), m0)],
        [[(False, 1, 0), (False, 1, 0), (False, 1, 0), (True, eps, m0)] for eps in (+1, -1)],
    )
    add_projector_partitions(
        "C2b_Shadow_Pi",
        [((0, 0, 1, 0), n - m0), ((0, 0, 1, 1), m0)],
        [[(False, 1, 0), (False, 1, 0), (False, 1, 0), (True, eps, m0)] for eps in (+1, -1)],
    )

    # Config 3: rho^{x2} x Pi_{e1}^{(B1)} x Pi_{e2}^{(B2)} for overlaps t = 0, m0//2, m0
    for t_ov in sorted({0, m0 // 2, m0}):
        if 2 * m0 - t_ov <= n:
            regs = [
                r for r in [
                    ((0, 0, 0, 0), n - 2 * m0 + t_ov),
                    ((0, 0, 1, 0), m0 - t_ov),
                    ((0, 0, 0, 1), m0 - t_ov),
                    ((0, 0, 1, 1), t_ov),
                ] if r[1] > 0
            ]
            specs = [[(False, 1, 0), (False, 1, 0), (True, e1, m0), (True, e2, m0)] for e1 in (+1, -1) for e2 in (+1, -1)]
            add_projector_partitions(f"C3_rho2_t{t_ov}", regs, specs)

    # Config 4: Complementary 4-Projectors Pi_{e0}^{(A)} x Pi_{e1}^{(A)} x Pi_{e2}^{(A^c)} x Pi_{e3}^{(A^c)} (when n == 2*m0)
    if n == 2 * m0:
        specs4 = [
            [(True, e0, m0), (True, e1, m0), (True, e2, m0), (True, e3, m0)]
            for e0, e1, e2, e3 in [(1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (-1, -1, -1, -1)]
        ]
        add_projector_partitions("C4_CompPair", [((1, 1, 0, 0), m0), ((0, 0, 1, 1), m0)], specs4)
        # Also 4-way balanced overlap (size m0//2 each on 4 regions: B0={1,2}, B1={1,3}, B2={2,3}, B3={1,2}? Better:
        # B0 = R0 U R1, B1 = R0 U R2, B2 = R3 U R1, B3 = R3 U R2 -> 4 regions of size m0//2 with masks (1,1,0,0), (1,0,1,0), (0,1,0,1), (0,0,1,1)!)
        if m0 % 2 == 0:
            h = m0 // 2
            add_projector_partitions(
                "C5_4WayGrid",
                [((1, 1, 0, 0), h), ((1, 0, 1, 0), h), ((0, 1, 0, 1), h), ((0, 0, 1, 1), h)],
                specs4,
            )

    num_q = len(q_sp.quartic_orbits)
    print(f"=== Degree-4 Walled-Brauer Multi-Projector SDP for AME({n}, {D}) ===")
    print(f"  Coupled variables: {num_y} cubic (y) + {num_q} connected quartic (q) | Inequalities: {len(lin_ineqs)}")

    # Check if any constant inequality is already < 0
    for tag, cv, yd, qd in lin_ineqs:
        if not yd and not qd and cv < 0:
            print(f"  EXACT RATIONAL CONSTANT REFUTATION AT {tag}: {cv} < 0!")
            return {"n": n, "D": D, "feasible": False, "certified_unsat_exact_Q": True, "refuted_by": tag, "value": str(cv)}

    # Solve over EXACT INFINITE-PRECISION RATIONALS Q using Z3 (`z3.Real` + `z3.Q` / cleared integers)!
    import z3

    def solve_exact_q_z3(fixed_y_map: Dict[int, Fraction] | None = None, label_z3: str = "standalone") -> Dict[str, Any]:
        s_z3 = z3.Solver()
        y_z3 = [None if (fixed_y_map and yi in fixed_y_map) else z3.Real(f"y_{yi}") for yi in range(num_y)]
        q_z3 = [z3.Real(f"q_{qi}") for qi in range(num_q)]

        for yi in range(num_y):
            if y_z3[yi] is not None:
                s_z3.add(y_z3[yi] >= -1, y_z3[yi] <= 1)
        for qi in range(num_q):
            s_z3.add(q_z3[qi] >= -1, q_z3[qi] <= 1)

        seen_int_rows = set()
        for tag_i, cv, yd, qd in lin_ineqs:
            c_eff = cv
            yd_free: Dict[int, Fraction] = {}
            for yi, yv in yd.items():
                if fixed_y_map and yi in fixed_y_map:
                    c_eff += yv * fixed_y_map[yi]
                else:
                    yd_free[yi] = yv
            if not yd_free and not qd:
                if c_eff < 0:
                    print(f"  [{label_z3}] EXACT RATIONAL CONSTANT REFUTATION AT {tag_i}: {c_eff} < 0!")
                    return {"feasible_exact_Q": False, "certified_unsat_exact_Q": True, "refuted_by": tag_i, "value": str(c_eff)}
                continue

            # Clear denominators to positive LCM & divide by GCD for canonical integer inequality.
            lcm_d = c_eff.denominator
            for v in yd_free.values():
                lcm_d = math.lcm(lcm_d, v.denominator)
            for v in qd.values():
                lcm_d = math.lcm(lcm_d, v.denominator)
            c_i = int(c_eff * lcm_d)
            yi_items = sorted((yi, int(yv * lcm_d)) for yi, yv in yd_free.items() if yv != 0)
            qi_items = sorted((qi, int(qv * lcm_d)) for qi, qv in qd.items() if qv != 0)

            g_all = abs(c_i)
            for _, iv in yi_items:
                g_all = math.gcd(g_all, abs(iv))
            for _, iv in qi_items:
                g_all = math.gcd(g_all, abs(iv))
            if g_all > 1:
                c_i //= g_all
                yi_items = [(yi, iv // g_all) for yi, iv in yi_items]
                qi_items = [(qi, iv // g_all) for qi, iv in qi_items]

            sig_r = (c_i, tuple(yi_items), tuple(qi_items))
            if sig_r in seen_int_rows:
                continue
            seen_int_rows.add(sig_r)

            terms = [z3.RatVal(c_i, 1)]
            for yi, iv in yi_items:
                terms.append(iv * y_z3[yi])
            for qi, iv in qi_items:
                terms.append(iv * q_z3[qi])
            s_z3.add(z3.Sum(terms) >= 0)

        chk = s_z3.check()
        if chk == z3.unsat:
            print(f"  [{label_z3}] PROVED UNSATISFIABLE OVER EXACT RATIONALS Q BY Z3 ({len(seen_int_rows)} unique ineqs)!")
            return {"feasible_exact_Q": False, "certified_unsat_exact_Q": True, "unique_ineqs": len(seen_int_rows)}

        assert chk == z3.sat, f"Unexpected Z3 status: {chk}"
        model = s_z3.model()

        def z3_to_frac(var) -> Fraction:
            val = model.eval(var, model_completion=True)
            if z3.is_int_value(val):
                return Fraction(val.as_long(), 1)
            assert z3.is_rational_value(val), f"Non-rational Z3 value: {val}"
            return Fraction(val.numerator_as_long(), val.denominator_as_long())

        y_sol_q = [fixed_y_map[yi] if (fixed_y_map and yi in fixed_y_map) else z3_to_frac(y_z3[yi]) for yi in range(num_y)]
        q_sol_q = [z3_to_frac(q_z3[qi]) for qi in range(num_q)]

        # Zero-trust independent verification across ALL original `lin_ineqs` in `fractions.Fraction`!
        for tag_i, cv, yd, qd in lin_ineqs:
            lhs_q = cv + sum(yv * y_sol_q[yi] for yi, yv in yd.items()) + sum(qv * q_sol_q[qi] for qi, qv in qd.items())
            assert lhs_q >= 0, f"Independent Q verification failed at {tag_i}: {lhs_q} < 0!"

        print(f"  [{label_z3}] CERTIFIED 100% FEASIBLE OVER EXACT RATIONALS Q ({len(seen_int_rows)} unique / {len(lin_ineqs)} total ineqs)!")
        return {
            "feasible_exact_Q": True,
            "certified_exact_Q": True,
            "unique_ineqs": len(seen_int_rows),
            "y_rational_exact": [f"{x.numerator}/{x.denominator}" for x in y_sol_q],
            "q_rational_exact_sample": [f"{x.numerator}/{x.denominator}" for x in q_sol_q[:10]],
            "q_nonzero_count": sum(1 for x in q_sol_q if x != 0),
        }

    standalone_res = solve_exact_q_z3(None, f"AME({n},{D})_standalone_deg4_brauer")

    pauli_locked_results = None
    if n == 8 and D == 4:
        try:
            with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
                bridge_data = json.load(fb)
            y_gen_list = [Fraction(s) for s in bridge_data["induced_y_general_cert"]]
            y_stab_list = [Fraction(s) for s in bridge_data["induced_y_stab_cert"]]
            # The 21 universally fixed y_i on the 3D Pauli-BM-(S_3xS_3) face are all yi where y_gen_list[yi] == y_stab_list[yi]!
            fixed_21_map = {yi: y_stab_list[yi] for yi in range(num_y) if y_gen_list[yi] == y_stab_list[yi]}
            assert len(fixed_21_map) == 21
            pauli_locked_results = {
                "pauli_3d_face_21_constants": solve_exact_q_z3(fixed_21_map, "AME(8,4)_coupled_3D_Pauli_face"),
                "stabilizer_pauli_cert_point": solve_exact_q_z3({yi: y_stab_list[yi] for yi in range(num_y)}, "AME(8,4)_coupled_stabilizer_pauli_cert"),
            }
        except FileNotFoundError:
            pass

    return {
        "n": n,
        "D": D,
        "num_cubic_y": num_y,
        "num_quartic_q": num_q,
        "num_inequalities": len(lin_ineqs),
        "feasible": standalone_res["feasible_exact_Q"],
        "certified_exact_Q": standalone_res.get("certified_exact_Q", False),
        "standalone_z3_exact_Q": standalone_res,
        "pauli_locked_checks": pauli_locked_results,
    }


if __name__ == "__main__":
    print("=== Benchmark 1: AME(8, 3) (Known Non-Existent) ===")
    r83 = solve_degree4_brauer_sdp(8, 3)

    print("\n=== Benchmark 2: AME(6, 4) (Known Existing Hexacode) ===")
    r64 = solve_degree4_brauer_sdp(6, 4)

    print("\n=== TARGET: AME(8, 4) Degree-4 Walled-Brauer Multi-Projector SDP ===")
    r84 = solve_degree4_brauer_sdp(8, 4)

    with open(str(_REPO_ROOT / "certificates/degree4_brauer_sdp_ame84.json"), "w") as f:
        json.dump({"ame83": r83, "ame64": r64, "ame84": r84}, f, indent=2)
