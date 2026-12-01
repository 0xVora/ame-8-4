r"""
Gauge-Fixed `S_{2m} x| U(3)^{2m}` 2-Copy + Copy-2-PPT Semidefinite Programming Hierarchy
for Pure `AME(2m, 4)` States (`2m = 4, 6, 8`)!

Mathematical Foundation (Zero Loss of Generality across ALL Continuous States in `(C^4)^{otimes 2m}`):
  1. By compactness of `(CP^3)^{2m}`, every unit pure state `|psi> in (C^4)^{otimes 2m}` attains its global
     maximum product-state overlap `c_0^2 := max_{|Phi_prod>} |<Phi_prod | psi>|^2 in [4^{-(2m-1)}, 4^{-m}]`.
     Rotating `|Phi_prod^*> -> |0^{2m}>` by `U(4)^{otimes 2m}` fixes `c_0 = psi_{0^{2m}} > 0` and forces
     all `3 * 2m` Hamming-weight-1 amplitudes `psi_x (wt_H(x) == 1)` to vanish identically.
  2. Define `Y := (1 / c_0^2) |psi><psi|` (`so Y_{0,0} = 1, Tr(Y) = t := 1 / c_0^2 in [4^m, 4^{2m-1}]`),
     and twirl `Y^{(2)} := Y otimes Y` (together with global conjugation `(Y otimes Y + conj(Y otimes Y))/2`)
     over the residual stabilizer `G_res = S_{2m} x| U(3)^{2m}` fixing `|0^{2m}>` identically.
  3. Both `Y^{(2)} >= 0` (`in End_{G_res}`) AND its Copy-2 Partial Transpose `(Y^{(2)})^{T_2} >= 0`
     (`separability between Copy 1 and Copy 2, invariant under S_{2m} x| (U(3) x conj(U(3)))^{2m}`)
     block-diagonalize via exact Schur-Weyl duality into matrices of size at most `(2m + 1) x (2m + 1) <= 9 x 9`!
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


def build_single_site_operators() -> Dict[str, Any]:
    """Builds the 7 orthogonal basis operators B_0.B_6 of End_{U(3)}((C^4)^{otimes 2}) and their exact maps."""
    B = [np.zeros((16, 16), dtype=np.float64) for _ in range(7)]
    e00 = np.zeros(16); e00[0] = 1.0
    B[0] = np.outer(e00, e00)
    for a in (1, 2, 3):
        up = np.zeros(16); up[a] = 1.0 / np.sqrt(2.0); up[4 * a] = 1.0 / np.sqrt(2.0)
        um = np.zeros(16); um[a] = 1.0 / np.sqrt(2.0); um[4 * a] = -1.0 / np.sqrt(2.0)
        B[1] += np.outer(up, up)
        B[2] += np.outer(um, um)
        B[3] += np.outer(up, um)
        B[4] += np.outer(um, up)
        saa = np.zeros(16); saa[4 * a + a] = 1.0
        B[5] += np.outer(saa, saa)
    for a in (1, 2, 3):
        for b in range(a + 1, 4):
            sab = np.zeros(16); sab[4 * a + b] = 1.0 / np.sqrt(2.0); sab[4 * b + a] = 1.0 / np.sqrt(2.0)
            aab = np.zeros(16); aab[4 * a + b] = 1.0 / np.sqrt(2.0); aab[4 * b + a] = -1.0 / np.sqrt(2.0)
            B[5] += np.outer(sab, sab)
            B[6] += np.outer(aab, aab)

    norms2_raw = [float(np.sum(b * b)) for b in B]
    norms2 = [1.0, 3.0, 3.0, 3.0, 3.0, 6.0, 3.0]
    assert np.allclose(norms2_raw, norms2)

    # Elementary ket-bra operators E_0.E_6 with definite (w_k1, w_b1, w_k2, w_b2) in {0, 1}^4:
    E_elem = [np.zeros((16, 16), dtype=np.float64) for _ in range(7)]
    E_elem[0] = B[0]
    for a in (1, 2, 3):
        v0a = np.zeros(16); v0a[a] = 1.0
        va0 = np.zeros(16); va0[4 * a] = 1.0
        E_elem[1] += np.outer(v0a, v0a)  # (0, 0, 1, 1)
        E_elem[2] += np.outer(va0, va0)  # (1, 1, 0, 0)
        E_elem[3] += np.outer(v0a, va0)  # (0, 1, 1, 0)
        E_elem[4] += np.outer(va0, v0a)  # (1, 0, 0, 1)
    E_elem[5] = B[5]  # (1, 1, 1, 1)
    E_elem[6] = B[6]  # (1, 1, 1, 1)

    # Express E_elem[q] = sum_r T_eb[q, r] * B[r] (4x4 orthogonal change on indices 1..4):
    T_eb = np.zeros((7, 7), dtype=np.float64)
    for q in range(7):
        for r in range(7):
            T_eb[q, r] = float(np.sum(E_elem[q] * B[r])) / norms2[r]

    return {"B": B, "norms2": norms2, "E_elem": E_elem, "T_eb": T_eb}


def build_schur_weyl_m2_blocks(max_k: int) -> Dict[Tuple[int, int], Dict[Tuple[int, int, int, int], np.ndarray]]:
    """
    For each k in 0.max_k and spin S in {k/2, k/2 - 1, ..., (k%2)/2}, returns exact (2S+1)x(2S+1) matrices
    representing the normalized S_k-symmetrized sum `(1 / |Orb|) sum_{perm} M_{i_1} otimes ... otimes M_{i_k}`
    where `M_0=E00, M_1=E11, M_2=E01, M_3=E10` in `M_2(C)`, indexed by counts `(c00, c11, c01, c10)` summing to `k`!
    """
    m2_units = [
        np.array([[1.0, 0.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, 1.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [1.0, 0.0]]),
    ]
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    sp = np.array([[0.0, 1.0], [0.0, 0.0]])
    sm = np.array([[0.0, 0.0], [1.0, 0.0]])

    out = {}
    for k in range(max_k + 1):
        if k == 0:
            out[(0, 0)] = {(0, 0, 0, 0): np.array([[1.0]])}
            continue
        dim2k = 1 << k
        # Build J_z, J_+, J_- on (C^2)^k:
        Jz = np.zeros(dim2k, dtype=np.float64)
        Jp = np.zeros((dim2k, dim2k), dtype=np.float64)
        Jm = np.zeros((dim2k, dim2k), dtype=np.float64)
        for bit in range(k):
            sh = k - 1 - bit
            for z in range(dim2k):
                Jz[z] += 0.5 if ((z >> sh) & 1) == 0 else -0.5
                if ((z >> sh) & 1) == 1:  # |1> -> |0> under J_+
                    Jp[z ^ (1 << sh), z] += 1.0
                else:  # |0> -> |1> under J_-
                    Jm[z ^ (1 << sh), z] += 1.0

        # Group computational kets by (c0, c1) for fast S_k-average action, OR build S_k-symmetric operators directly.
        # Wait: for each (c00, c11, c01, c10) summing to k, how does `(1 / multinom) sum M_{...}` act on `z in 0..2^k-1`?!
        # In `z`, let `z` have `w1` ones (`|1>`) and `k - w1` zeros (`|0>`). Even simpler: for `k <= 8`, `dim2k <= 256`!
        # First extract ONE highest-weight ladder basis `V_{k, twoS}` (`shape (2^k, twoS + 1)`, REAL.) for each `twoS = k, k-2, ...`:
        ladders = {}
        for twoS in range(k, -1, -2):
            S_val = 0.5 * twoS
            idx_mS = np.where(np.abs(Jz - S_val) < 1e-9)[0]
            # Restrict Jp to idx_mS columns:
            Jp_sub = Jp[:, idx_mS]
            # Nullspace of Jp_sub:
            _, svals, vh = np.linalg.svd(Jp_sub, full_matrices=True)
            rank = int(np.sum(svals > 1e-9))
            assert rank < len(idx_mS)
            hw = np.zeros(dim2k, dtype=np.float64)
            hw[idx_mS] = vh[-1]  # one unit highest-weight vector.
            hw /= np.linalg.norm(hw)
            cols = [hw]
            cur = hw
            for _ in range(twoS):
                nxt = Jm @ cur
                nxt /= np.linalg.norm(nxt)
                cols.append(nxt)
                cur = nxt
            V_lad = np.stack(cols, axis=1)  # (2^k, twoS + 1), orthonormal.
            assert np.allclose(V_lad.T @ V_lad, np.eye(twoS + 1))
            ladders[twoS] = V_lad

        # Now compute exact `(1 / |Orb|) sum M_{i_1} otimes ... otimes M_{i_k}` projected onto each `V_lad`!
        # Notice `V_lad` only depends on Hamming weights if we group? No, `V_lad` is NOT S_k-invariant when `twoS < k`,
        # EXCEPT the operator `O_sym = (1/|Orb|) sum_{perm} M_{...}` IS S_k-invariant, so `V_lad^T O_sym V_lad` IS exact.
        # How to apply `O_sym` to `V_lad` in `O(2^k)` without enumerating `k!` permutations?!
        # EASY DP over sites `0 . k-1`! Maintain DP state `(rem00, rem11, rem01, rem10) -> matrix of shape (2^k, total_cols)`!
        # Even simpler: total compositions `(c00, c11, c01, c10)` summing to `k <= 8` is `binom(11, 3) = 165`,
        # and distinct multiset permutations of length `<= 8` summed across ALL 165 compositions IS LITERALLY `4^k <= 65,536`!
        # Wait: `4^8 = 65,536`! Can we compute `V_all^T O_tuple V_all` by 1-site Kronecker DP in **0.005s** instead of `65,536`?!
        # YES. Stack ALL `V_lad` horizontally into `V_tot` (`2^k x sum(twoS+1)`).
        # Do a k-step DP: at step `r` (`0 . k-1`), we have a dict `(c00, c11, c01, c10) -> M_cur` (`shape (2^r, n_cols_tot)`)?
        # Wait: at step `r`, the operator acts on `(C^2)^k`, so apply site `r` (`2x2`) in-place on `V_tot` reshaped to `(2^r, 2, 2^{k-1-r}, n_cols)`!
        V_tot = np.concatenate([ladders[twoS] for twoS in range(k, -1, -2)], axis=1)
        tot_cols = V_tot.shape[1]
        dp = {(0, 0, 0, 0): V_tot.copy()}  # sum over ALL ordered words with counts (c00, c11, c01, c10) applied to V_tot.
        for r in range(k):
            nxt_dp = {}
            left_d = 1 << r
            right_d = 1 << (k - 1 - r)
            for counts, arr in dp.items():
                arr_v = arr.reshape(left_d, 2, right_d, tot_cols)
                for ui, u_mat in enumerate(m2_units):
                    nc = list(counts)
                    nc[ui] += 1
                    nc_t = tuple(nc)
                    # Apply 2x2 u_mat on axis 1:
                    applied = np.einsum("ab,lbrj->larj", u_mat, arr_v).reshape(dim2k, tot_cols)
                    if nc_t in nxt_dp:
                        nxt_dp[nc_t] += applied
                    else:
                        nxt_dp[nc_t] = applied
            dp = nxt_dp

        for twoS in range(k, -1, -2):
            out[(k, twoS)] = {}
        for counts, sum_applied in dp.items():
            multinom = math.factorial(k) // (
                math.factorial(counts[0]) * math.factorial(counts[1]) * math.factorial(counts[2]) * math.factorial(counts[3])
            )
            avg_applied = sum_applied / float(multinom)
            col_off = 0
            for twoS in range(k, -1, -2):
                d_blk = twoS + 1
                V_lad = ladders[twoS]
                blk_mat = V_lad.T @ avg_applied[:, col_off:col_off + d_blk]
                out[(k, twoS)][counts] = blk_mat
                col_off += d_blk
    return out


def extract_exact_twirled_coeffs(psi_gauge: np.ndarray, n_sites: int, ops_info: Dict[str, Any], monoms: List[Tuple[int, ...]]) -> Dict[Tuple[int, ...], float]:
    """
    Given an explicit gauge-fixed state `psi_gauge` (`shape (4,)*n_sites` with `c0 = psi[0..0] > 0`),
    computes exact `<B_{i_1}^T x ... x B_{i_n}^T, Y x Y> / norm^2` for testing 100% SDP soundness.
    Uses 1-site DP contraction on `psi_2copy = kron(psi, psi)` (`for n_sites=4: 65,536; for n_sites=6: 16,777,216`!).
    """
    c0 = float(np.real(psi_gauge[(0,) * n_sites]))
    B = ops_info["B"]
    norms2 = ops_info["norms2"]
    # Reshape psi x psi into (16,)*n_sites where site index is 4*i + j!
    psi_conj = np.conj(psi_gauge)
    # Use real part of (Y x Y + conj(Y x Y))/2 -> compute `<psi x psi | B_{...}^T | psi x psi>.real / c0^4`!
    # Wait: for n_sites=6, 16^6 = 16,777,216 complex128 = 268 MB — instead of keeping a dict of 924 arrays of 268 MB,
    # contract `rho_ket = |psi_1> |psi_2>` at `n_sites=4` (`65,536` floats = 0.5 MB * 210 = 100 MB, instant.),
    # and at `n_sites=6`, split `6 = 3 + 3` (`16^3 = 4,096` floats.) and take inner products across the middle cut.
    half = n_sites // 2
    rem = n_sites - half
    # Build two-copy state `Phi` of shape `(16^half, 16^rem)`:
    # On each site r, single-copy is 4, two-copy is 4*i + j:
    # `Phi[(4*i0+j0, ...)] = psi[i0, ...] * psi[j0, ...]`!
    p_mat = psi_gauge.reshape(4**half, 4**rem)
    Phi = np.einsum("ac,bd->abcd", p_mat, p_mat)  # (4^half, 4^half, 4^rem, 4^rem)
    sh_l = (4,) * half + (4,) * half
    perm_l = []
    for r in range(half): perm_l.extend([r, half + r])
    sh_r = (4,) * rem + (4,) * rem
    perm_r = []
    for r in range(rem): perm_r.extend([r, rem + r])
    Phi = Phi.reshape(sh_l + sh_r)
    tot_perm = perm_l + [2 * half + p for p in perm_r]
    Phi = np.transpose(Phi, tot_perm).reshape(16**half, 16**rem)

    def dp_half(m_sites: int, mat_in: np.ndarray, apply_left: bool) -> Dict[Tuple[int, ...], np.ndarray]:
        # Applies sum of all ordered words with counts `c` of length `m_sites` to `mat_in` (`16^m_sites` on axis 0 if apply_left else axis 1)
        dp = {(0,) * 7: mat_in}
        tot_d = 16 ** m_sites
        other_d = mat_in.shape[1] if apply_left else mat_in.shape[0]
        for r in range(m_sites):
            nxt = {}
            ld = 16 ** r
            rd = 16 ** (m_sites - 1 - r)
            for cnts, arr in dp.items():
                if apply_left:
                    av = arr.reshape(ld, 16, rd, other_d)
                else:
                    av = arr.reshape(other_d, ld, 16, rd)
                for bi in range(7):
                    bt = B[bi].T  # B_bi^dagger
                    nc = list(cnts); nc[bi] += 1; nct = tuple(nc)
                    if apply_left:
                        ap = np.einsum("pq,lqrk->lprk", bt, av).reshape(tot_d, other_d)
                    else:
                        ap = np.einsum("pq,klqr->klpr", bt, av).reshape(other_d, tot_d)
                    if nct in nxt: nxt[nct] += ap
                    else: nxt[nct] = ap
            dp = nxt
        return dp

    # Wait: `<Phi | (O_L otimes O_R) | Phi> = sum conj(O_L^H Phi) * (O_R Phi)`.
    # Specifically, `<Phi | (B_L^T otimes B_R^T) | Phi> = sum conj(B_L Phi) * (B_R^T Phi)`!
    # Let's apply `B[bi]` (`not transpose!`) on left of `Phi` (`so conj(B_L Phi) gives <Phi| B_L^T`) and `B[bi].T` on right of `Phi`!
    def dp_left_B(m_sites: int, mat_in: np.ndarray) -> Dict[Tuple[int, ...], np.ndarray]:
        dp = {(0,) * 7: mat_in}
        tot_d = 16 ** m_sites; other_d = mat_in.shape[1]
        for r in range(m_sites):
            nxt = {}
            ld = 16 ** r; rd = 16 ** (m_sites - 1 - r)
            for cnts, arr in dp.items():
                av = arr.reshape(ld, 16, rd, other_d)
                for bi in range(7):
                    nc = list(cnts); nc[bi] += 1; nct = tuple(nc)
                    ap = np.einsum("pq,lqrk->lprk", B[bi], av).reshape(tot_d, other_d)
                    if nct in nxt: nxt[nct] += ap
                    else: nxt[nct] = ap
            dp = nxt
        return dp

    dpL = dp_left_B(half, Phi)
    dpR = dp_half(rem, Phi, apply_left=False)

    raw_sums = {mn: 0.0 for mn in monoms}
    monom_set = set(monoms)
    # Vectorize inner products by flattening `4096 x 4096` into `(n_L, D)` and `(n_R, D)` real+imag BLAS GEMM (`0.05s` instead of `7056` Python dot products.):
    keysL = list(dpL.keys())
    keysR = list(dpR.keys())
    matL_r = np.stack([np.real(dpL[k]).ravel() for k in keysL], axis=0)
    matL_i = np.stack([np.imag(dpL[k]).ravel() for k in keysL], axis=0)
    matR_r = np.stack([np.real(dpR[k]).ravel() for k in keysR], axis=0)
    matR_i = np.stack([np.imag(dpR[k]).ravel() for k in keysR], axis=0)
    # `real(sum(conj(L) * R)) = L_r @ R_r^T + L_i @ R_i^T` via single BLAS GEMM.
    G_lr = (matL_r @ matR_r.T) + (matL_i @ matR_i.T)
    for iL, cL in enumerate(keysL):
        for iR, cR in enumerate(keysR):
            tot_c = tuple(cL[i] + cR[i] for i in range(7))
            if tot_c in monom_set:
                raw_sums[tot_c] += float(G_lr[iL, iR])

    out_x = {}
    scale = c0 ** 4
    for mn in monoms:
        orb_sz = math.factorial(n_sites)
        prod_nrm = 1.0
        for i in range(7):
            orb_sz //= math.factorial(mn[i])
            prod_nrm *= (norms2[i] ** mn[i])
        out_x[mn] = raw_sums[mn] / (scale * float(orb_sz) * prod_nrm)
    return out_x


def build_and_solve_gauge_fixed_sdp(n_sites: int, t_val: float, sw_cache: Dict, ops_info: Dict, explicit_psi: np.ndarray = None) -> Dict[str, Any]:
    """
    Builds and solves the exact Gauge-Fixed `S_{2m} x| U(3)^{2m}` 2-Copy + Copy-2-PPT SDP at `t = 1/c_0^2 = t_val`.
    Minimizes `lam` (`max constraint/eigenvalue violation`): feasible iff `lam* <= 0`!
    """
    m = n_sites // 2
    T_eb = ops_info["T_eb"]

    # Enumerate all compositions `mn = (n0, n1, n2, n3, n4, n5, n6)` of `n_sites`:
    all_monoms = []
    def gen_comp(idx: int, rem: int, cur: List[int]):
        if idx == 6:
            all_monoms.append(tuple(cur + [rem]))
            return
        for v in range(rem + 1):
            gen_comp(idx + 1, rem - v, cur + [v])
    gen_comp(0, n_sites, [])

    # Apply exact Bosonic SWAP symmetry `F_tot Y^{(2)} == +Y^{(2)} == Y^{(2)} F_tot`
    # AND real-conjugation symmetry `x(n0,n1,n2,n3,n4,n5,n6) == x(n0,n1,n2,n4,n3,n5,n6)`!
    # Wait: check `n2 + n4 + n6` even AND `n2 + n3 + n6` even.
    active_pairs = []  # each active variable represents `{mn, swap34(mn)}`!
    mn_to_var = {}
    for mn in all_monoms:
        if ((mn[2] + mn[4] + mn[6]) & 1) != 0 or ((mn[2] + mn[3] + mn[6]) & 1) != 0:
            mn_to_var[mn] = -1  # identically ZERO.
            continue
        mn_sw = (mn[0], mn[1], mn[2], mn[4], mn[3], mn[5], mn[6])
        canon = min(mn, mn_sw)
        if canon not in mn_to_var:
            mn_to_var[canon] = len(active_pairs)
            active_pairs.append(canon)
        mn_to_var[mn] = mn_to_var[canon]

    n_vars = len(active_pairs)

    # Build linear equality matrix `A_eq @ x == b_eq`:
    eq_rows = []
    eq_rhs = []

    def add_eq(coeff_dict: Dict[int, float], rhs: float):
        row = np.zeros(n_vars, dtype=np.float64)
        for vi, cf in coeff_dict.items():
            if vi >= 0:
                row[vi] += cf
        if np.max(np.abs(row)) > 1e-13 or abs(rhs) > 1e-13:
            eq_rows.append(row)
            eq_rhs.append(rhs)

    # 1. Anchor `Y_{0, 0}^{(2)} == 1` (`monomial (n_sites, 0, 0, 0, 0, 0, 0)`):
    v00 = mn_to_var[(n_sites, 0, 0, 0, 0, 0, 0)]
    add_eq({v00: 1.0}, 1.0)

    # 2. Exact Weight-1 Stationarity Zeros (`any of w_k1, w_b1, w_k2, w_b2 == 1` in elementary basis E_elem.):
    # Express `<E_{q_1} x ... x E_{q_n}, Y^{(2)}>` in terms of `x_mn`!
    # Remember `Y^{(2)} = sum_{i_1.i_n} x_{(counts of i)} B_{i_1} x ... x B_{i_n}`, and `<E_q, B_r> = T_eb[q, r] * norms2[r]`!
    norms2 = ops_info["norms2"]
    M_eb = T_eb * np.array(norms2)[None, :]  # `<E_q, B_r>` (`7 x 7`)!
    # Generate compositions `qc = (q0, q1, q2, q3, q4, q5, q6)` of `n_sites` where AT LEAST ONE leg has weight 1:
    for qc in all_monoms:
        wk1 = qc[2] + qc[4] + qc[5] + qc[6]
        wb1 = qc[2] + qc[3] + qc[5] + qc[6]
        wk2 = qc[1] + qc[3] + qc[5] + qc[6]
        wb2 = qc[1] + qc[4] + qc[5] + qc[6]
        if 1 not in (wk1, wb1, wk2, wb2):
            continue
        # Notice `M_eb` is block-diagonal: `0->0`, `{1,2,3,4}->{1,2,3,4}`, `5->5`, `6->6`!
        # So ONLY `{1,2,3,4}` mixes (`kf = qc[1]+qc[2]+qc[3]+qc[4] <= 8` -> small 4-way multinomial expansion)!
        kf = qc[1] + qc[2] + qc[3] + qc[4]
        # DP over the `kf` positions (`q=1` repeated `qc[1]` times, ..., `q=4` repeated `qc[4]` times):
        q_seq = [1]*qc[1] + [2]*qc[2] + [3]*qc[3] + [4]*qc[4]
        dp_c = {(0, 0, 0, 0): 1.0}
        for q_val in q_seq:
            nxt_c = {}
            for cur_b, w_cur in dp_c.items():
                for b_idx in range(4):  # corresponds to B[1 + b_idx]
                    mv = M_eb[q_val, 1 + b_idx]
                    if abs(mv) < 1e-15: continue
                    nb = list(cur_b); nb[b_idx] += 1; nbt = tuple(nb)
                    nxt_c[nbt] = nxt_c.get(nbt, 0.0) + w_cur * mv
            dp_c = nxt_c
        scale_other = (M_eb[0, 0] ** qc[0]) * (M_eb[5, 5] ** qc[5]) * (M_eb[6, 6] ** qc[6])
        cf_map: Dict[int, float] = {}
        for (b1, b2, b3, b4), w_f in dp_c.items():
            mn_b = (qc[0], b1, b2, b3, b4, qc[5], qc[6])
            vi = mn_to_var[mn_b]
            if vi >= 0:
                cf_map[vi] = cf_map.get(vi, 0.0) + scale_other * w_f
        add_eq(cf_map, 0.0)

    # 3. Exact `m`-Uniformity Marginal `M1`: `Tr_{S^c_1, S^c_2}(Y^{(2)}) == (t / 4^m)^2 * I_{16}^{otimes m}`!
    # On `S` (`m` sites), each site has basis `B_0.B_6`. Matching the coefficient of `B_{a}` (`composition ac of m`) on `S`:
    # When we trace out `m` sites of `B_{i}`, `Tr(B_r) = [1, 3, 3, 0, 0, 6, 3]`!
    # So for EVERY composition `ac = (a0.a6)` of `m`, summing over all compositions `tc = (t0.t6)` of `m` (`with t3=t4=0`):
    # `sum_{tc} multinom(m; tc) * prod_r Tr(B_r)^{tc_r} * x_{ac + tc} == (t / 4^m)^2` if `(a3==0 and a4==0)` else `0`!
    tr_b = [1.0, 3.0, 3.0, 0.0, 0.0, 6.0, 3.0]
    m_comps = []
    def gen_m(idx: int, rem: int, cur: List[int]):
        if idx == 6: m_comps.append(tuple(cur + [rem])); return
        for v in range(rem + 1): gen_m(idx + 1, rem - v, cur + [v])
    gen_m(0, m, [])

    rhs_m1_val = (t_val / float(4 ** m)) ** 2
    for ac in m_comps:
        cf_map = {}
        for tc in m_comps:
            if tc[3] > 0 or tc[4] > 0: continue
            mult_t = math.factorial(m)
            w_t = 1.0
            for r in range(7):
                mult_t //= math.factorial(tc[r])
                if tc[r] > 0: w_t *= (tr_b[r] ** tc[r])
            mn_tot = tuple(ac[r] + tc[r] for r in range(7))
            vi = mn_to_var[mn_tot]
            if vi >= 0:
                cf_map[vi] = cf_map.get(vi, 0.0) + float(mult_t) * w_t
        rhs = rhs_m1_val if (ac[3] == 0 and ac[4] == 0) else 0.0
        add_eq(cf_map, rhs)

    # 4. Exact Half-Copy Marginal `M2`: `Tr_{S^c, copy 1}(Y^{(2)}) == (1 / 4^m) I_{4^m, S_1} otimes Tr_{all copy 1}(Y^{(2)})`!
    # Even simpler and stronger: `Tr_{all copy 1}(Y^{(2)}) == t * Y_{copy 2}`!
    # Check what `Tr_{copy 1}(B_r)` is in `span{P_0, P_1}` on Copy 2:
    #   `B_0 -> (1, 0)`, `B_1 -> (3/2, 1/2)`, `B_2 -> (3/2, 1/2)`, `B_3 -> (-3/2, 1/2)`, `B_4 -> (-3/2, 1/2)`, `B_5 -> (0, 2)`, `B_6 -> (0, 1)`!
    # And what is `(I_4, copy 1) otimes P_q`? In `Tr_{S^c_1}(Y^{(2)})` restricted to `I_{S_1}`? Wait: on the `m` sites of `S`,
    # `Y^{(2)}` on `S_1 x S_2` can be projected onto ANY `(P_a^{(copy 1)} otimes P_b^{(copy 2)})` (`4 diagonal shells per site on S`,
    # while `S^c` has Copy 1 traced out (`sum of P_0 + P_1` on Copy 1) and Copy 2 projected onto `P_c^{(copy 2)}`)!
    # Specifically, on `S` (`m` sites), for Copy 1 we MUST get `(1 / 4^m) I_{4^m, S_1} = (1 / 4^m) (P_0 + P_1)^{otimes m}` —
    # i.e., EVERY coefficient of `(P_0, P_1)` on `S_1` MUST BE INDEPENDENT OF WHICH SHELL (`P_0` vs `P_1`) WE PICK ON `S_1`.
    # Let's compute `<P_{u_1} otimes P_{v_2}, B_r>` (`for u_1 in {0, 1}, v_2 in {0, 1}`) on ONE site:
    P_proj = [np.zeros((4, 4)), np.zeros((4, 4))]
    P_proj[0][0, 0] = 1.0
    for a in (1, 2, 3): P_proj[1][a, a] = 1.0
    B_list = ops_info["B"]
    ip_uv = np.zeros((2, 2, 7))  # ip_uv[u1, v2, r] = Tr((P_{u1} x P_{v2}) B_r)
    for u1 in (0, 1):
        for v2 in (0, 1):
            Puv = np.kron(P_proj[u1], P_proj[v2])
            for r in range(7):
                ip_uv[u1, v2, r] = float(np.sum(Puv * B_list[r]))

    # Note: `<I_4 x P_{v2}, B_r> = ip_uv[0, v2, r] + ip_uv[1, v2, r]`, and `Tr(P_0) = 1, Tr(P_1) = 3`!
    # If `Tr_{S^c_1}(Y^{(2)}) == (1 / 4^m) I_{4^m, S_1} otimes Z_{copy 2}`, then for ANY numbers of `(u1, v2)` on `S` (`m` sites:
    # `c00, c01, c10, c11` summing to `m`) and `w2 in {0.m}` (`number of P_1's on S^c_2`):
    # `< otimes_S (P_{u1} x P_{v2}) otimes_{S^c} (I_4 x P_{w}), Y^{(2)} >` MUST EQUAL `(1^#{u1=0} * 3^#{u1=1} / 4^m) * < otimes_S (I_4 x P_{v2}) otimes_{S^c} (I_4 x P_w), Y^{(2)} >`!
    for w_sc in range(m + 1):  # number of P_1's on S^c (Copy 2)
        # Precompute S^c contribution for each m-composition `tc` of `B_0.B_6`:
        # On S^c (`m` sites), `w_sc` sites get `I x P_1` and `m - w_sc` sites get `I x P_0` (symmetrized, or fixed assignment since Y^{(2)} is S_n-symmetric.):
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
                    # Fixed assignment on S: c00 of (0,0), c01 of (0,1), c10 of (1,0), c11 of (1,1):
                    s_seq = [(0,0)]*c00 + [(0,1)]*c01 + [(1,0)]*c10 + [(1,1)]*c11
                    dp_s_lhs = {(0,)*7: 1.0}
                    for (u1, v2) in s_seq:
                        nxt_l = {}
                        for cnts, wv in dp_s_lhs.items():
                            for r in range(7):
                                iv = ip_uv[u1, v2, r]
                                if abs(iv) < 1e-15: continue
                                nc = list(cnts); nc[r] += 1; nct = tuple(nc)
                                nxt_l[nct] = nxt_l.get(nct, 0.0) + wv * iv
                        dp_s_lhs = nxt_l

                    # RHS on S: `(3^{c10 + c11} / 4^m)` times `(I_4 x P_{v2})` (`c00+c10` of v2=0, `c01+c11` of v2=1):
                    rhs_factor = (3.0 ** (c10 + c11)) / float(4 ** m)
                    s_rhs_seq = [0]*(c00 + c10) + [1]*(c01 + c11)
                    dp_s_rhs = {(0,)*7: 1.0}
                    for v2 in s_rhs_seq:
                        nxt_r = {}
                        for cnts, wv in dp_s_rhs.items():
                            for r in range(7):
                                iv = ip_uv[0, v2, r] + ip_uv[1, v2, r]
                                if abs(iv) < 1e-15: continue
                                nc = list(cnts); nc[r] += 1; nct = tuple(nc)
                                nxt_r[nct] = nxt_r.get(nct, 0.0) + wv * iv
                        dp_s_rhs = nxt_r

                    cf_map = {}
                    for cs, wl in dp_s_lhs.items():
                        for csc, wsc in dp_sc.items():
                            mn_t = tuple(cs[r] + csc[r] for r in range(7))
                            vi = mn_to_var[mn_t]
                            if vi >= 0: cf_map[vi] = cf_map.get(vi, 0.0) + wl * wsc
                    for cs, wr in dp_s_rhs.items():
                        for csc, wsc in dp_sc.items():
                            mn_t = tuple(cs[r] + csc[r] for r in range(7))
                            vi = mn_to_var[mn_t]
                            if vi >= 0: cf_map[vi] = cf_map.get(vi, 0.0) - rhs_factor * wr * wsc
                    add_eq(cf_map, 0.0)

    # Also anchor `Tr_{all copy 1}(Y^{(2)})_{0^{2m}, 0^{2m}} == t_val` (`Copy 1 = I_4^{otimes 2m}, Copy 2 = P_0^{otimes 2m}`)!
    dp_t = {(0,)*7: 1.0}
    for _ in range(n_sites):
        nxt_t = {}
        for cnts, wv in dp_t.items():
            for r in range(7):
                iv = ip_uv[0, 0, r] + ip_uv[1, 0, r]
                if abs(iv) < 1e-15: continue
                nc = list(cnts); nc[r] += 1; nct = tuple(nc)
                nxt_t[nct] = nxt_t.get(nct, 0.0) + wv * iv
        dp_t = nxt_t
    cf_t = {}
    for mn_t, wv in dp_t.items():
        vi = mn_to_var[mn_t]
        if vi >= 0: cf_t[vi] = cf_t.get(vi, 0.0) + wv
    add_eq(cf_t, t_val)

    A_eq = np.stack(eq_rows, axis=0)
    b_eq = np.array(eq_rhs, dtype=np.float64)

    # Build Product-State Upper-Bound Inequalities `A_ub @ x <= 1.0`:
    # Product-state Segre bounds: for `p = (p_0, ..., p_{n-1}) in [0, 1]^n`, `<Phi(p)^{x2} | Y^{(2)} | Phi(p)^{x2}> <= 1`.
    # Single-site projections: `<Phi_1^{x2}, B_0> = p^2`, `<Phi_1^{x2}, B_1> = 2p(1-p)`, `<Phi_1^{x2}, B_5> = (1-p)^2`.
    ub_rows = []
    p_profiles = []
    # 1. Uniform profiles `p_0 = ... = p_{n-1} = p`:
    for p in np.linspace(0.0, 0.98, 25):
        p_profiles.append([float(p)] * n_sites)
    # 2. Split profiles (`k` sites at `q`, `n-k` sites at `p`):
    for k_sp in range(1, n_sites):
        for q in (0.0, 0.25, 0.5, 0.75):
            for p in (0.0, 0.5, 0.85, 0.95, 1.0):
                if k_sp == 1 and q == 0.0 and p == 1.0: continue  # already 0 by wt-1
                p_profiles.append([q]*k_sp + [p]*(n_sites - k_sp))

    for prof in p_profiles:
        dp_p = {(0, 0, 0): 1.0}  # counts of (B_0, B_1, B_5)
        for pr in prof:
            w0 = pr * pr
            w1 = 2.0 * pr * (1.0 - pr)
            w5 = (1.0 - pr) * (1.0 - pr)
            nxt_p = {}
            for (c0, c1, c5), cv in dp_p.items():
                if w0 > 0: nxt_p[(c0+1, c1, c5)] = nxt_p.get((c0+1, c1, c5), 0.0) + cv * w0
                if w1 > 0: nxt_p[(c0, c1+1, c5)] = nxt_p.get((c0, c1+1, c5), 0.0) + cv * w1
                if w5 > 0: nxt_p[(c0, c1, c5+1)] = nxt_p.get((c0, c1, c5+1), 0.0) + cv * w5
            dp_p = nxt_p
        row = np.zeros(n_vars, dtype=np.float64)
        for (c0, c1, c5), cv in dp_p.items():
            vi = mn_to_var[(c0, c1, 0, 0, 0, c5, 0)]
            if vi >= 0: row[vi] += cv
        ub_rows.append(row)
    A_ub = np.stack(ub_rows, axis=0)

    # Build Primal PSD blocks (`Y^{(2)} >= 0`) AND Copy-2-PPT PSD blocks (`(Y^{(2)})^{T_2} >= 0`)!
    psd_blocks: List[Tuple[int, Dict[int, np.ndarray]]] = []

    # CONE 1: Primal `Y^{(2)} >= 0`!
    # Partition `n_sites = k0 + kf + ks + ka`. For fixed `(k0, kf, ks, ka)`, `mn = (k0, c00, c11, c01, c10, ks, ka)`.
    # Notice `Y^{(2)} = sum_{ordered} x_{counts(word)} B_{word} = sum_{mn} x_mn * |Orb(mn)| * avg(B)`!
    # Wait: across fixed `(k0, kf, ks, ka)`, the choice of WHICH `k0, kf, ks, ka` sites are in each sector factors out
    # symmetrically (`multinomial(n_sites; k0, kf, ks, ka)`), and WITHIN the `kf` sites, `|Orb_kf(c00,c11,c01,c10)| * avg_kf`
    # equals `multinom(kf; c00, c11, c01, c10) * sw_cache[(kf, twoS)][(c00, c11, c01, c10)]`.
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

    # CONE 2: Copy-2 Partial Transpose `(Y^{(2)})^{T_2} >= 0`!
    # Recall single-site `B_r^{T_2}` on the 4 sectors `(M_sing [2x2], s_0a [1x1], s_a0 [1x1], s_adj [1x1])`:
    #   `M_sing(B_0) = E00`
    #   `M_sing(B_1) = +(sqrt(3)/2)(E01 + E10)`, `M_sing(B_2) = -(sqrt(3)/2)(E01 + E10)`
    #   `M_sing(B_3) = -(sqrt(3)/2)(E01 - E10)`, `M_sing(B_4) = +(sqrt(3)/2)(E01 - E10)`
    #   `M_sing(B_5) = +2 E11`,                  `M_sing(B_6) = -1 E11`!
    #   `s_0a`: `0.5` on `B_1, B_2, B_3, B_4` (`0` elsewhere)
    #   `s_a0`: `+0.5` on `B_1, B_2`, `-0.5` on `B_3, B_4` (`0` elsewhere)
    #   `s_adj`: `+0.5` on `B_5, B_6` (`0` elsewhere)!
    # Notice `B_0` ONLY goes to `M_sing` (`E00`); `B_1.B_4` go to `M_sing`, `s_0a`, `s_a0`; `B_5, B_6` go to `M_sing` (`E11`), `s_adj`!
    # For each partition `n_sites = m_sing + m_0a + m_a0 + m_adj`, compute exact map from `x_vi` to `M_2^{otimes m_sing}` (`via 1-site DP over m_sing.m_adj -> counts of (E00, E11, E01, E10) + B_0.B_6`? EVEN FASTER:
    # For each active variable `vi` (`corresponding to mn` + `swap34(mn)`), expand `(B_0^{T2})^{n0} ... (B_6^{T2})^{n6}` into `(m_sing: (c00,c11,c01,c10), m_0a, m_a0, m_adj)` ONCE.)!
    sq3_2 = 0.5 * math.sqrt(3.0)
    # Single-site transitions for `r in 0..6`: list of `(sector_tag, coeff)` where `sector_tag` is:
    #   `0`: M_sing E00, `1`: M_sing E11, `2`: M_sing E01, `3`: M_sing E10, `4`: s_0a, `5`: s_a0, `6`: s_adj.
    t2_rules = [
        [(0, 1.0)],  # B_0
        [(2, sq3_2), (3, sq3_2), (4, 0.5), (5, 0.5)],     # B_1
        [(2, -sq3_2), (3, -sq3_2), (4, 0.5), (5, 0.5)],   # B_2
        [(2, -sq3_2), (3, sq3_2), (4, 0.5), (5, -0.5)],   # B_3
        [(2, sq3_2), (3, -sq3_2), (4, 0.5), (5, -0.5)],   # B_4
        [(1, 2.0), (6, 0.5)],                             # B_5
        [(1, -1.0), (6, 0.5)],                            # B_6
    ]
    # Group contributions by `(m_sing, m_0a, m_a0, m_adj) -> dict of (c00,c11,c01,c10) -> dict of vi -> coeff`!
    ppt_sectors: Dict[Tuple[int, int, int, int], Dict[Tuple[int, int, int, int], Dict[int, float]]] = {}
    for mn in all_monoms:
        vi = mn_to_var[mn]
        if vi < 0: continue
        orb_mn = math.factorial(n_sites)
        for r in range(7): orb_mn //= math.factorial(mn[r])
        # Expand product over r=0..6 (`mn[r]` copies of `t2_rules[r]`):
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
        # Normalize by `multinom(n_sites; m_sing, m_0a, m_a0, m_adj)`? Wait: in `(Y^{(2)})^{T_2}` restricted to a fixed assignment
        # of `m_sing` sites to `M_sing`, `m_0a` to `s_0a`, `m_a0` to `s_a0`, `m_adj` to `s_adj`, out of `n_sites!` site orderings,
        # a split with counts `(c00,c11,c01,c10, m_0a, m_a0, m_adj)` puts the right number of items on the fixed block with probability
        # `1 / multinom(n_sites; m_sing, m_0a, m_a0, m_adj)`, and WITHIN `m_sing` has `multinom(m_sing; c00.c10)` orderings.
        # Since a positive scalar factor `> 0` (`multinom(n_sites; m_sing, m_0a, m_a0, m_adj)`) preserves PSDness identically,
        # we don't even need to divide by `multinom(n_sites; ...)` — ONLY divide `dp_t2` (`which summed over ORDERED placements on fixed sites!`):
        # WAIT: CHECK `dp_t2` CAREFULLY.
        # Take ONE ordered word `B_{r_0} otimes ... otimes B_{r_{n-1}}` (`multiplied by orb_mn`? NO.):
        # Look. `seq_r` was ONE canonical representative word of `Orb(mn)`!
        # When we inspect the diagonal block where sites `0.m_sing-1` are in `M_sing`, sites `m_sing.+m_0a` are in `s_0a`, etc.,
        # we MUST sum over ALL `orb_mn` words in `Orb(mn)` — NOT multiply ONE word `seq_r` by `orb_mn`, BECAUSE DIFFERENT PERMUTATIONS OF `seq_r` LAND DIFFERENT OPERATORS ON SITES `0.m_sing-1`.
        # **WHAT A CATCH.** Let's check the EXACT combinatorics in 2 lines:
        # Summing over ALL `n_sites!` permutations `pi` of `seq_r` (`divided by prod mn[r]!`, so `1 / prod mn[r]! * sum_{pi in S_n}`):
        # In `dp_t2` (`with initial weight 1.0`, NO `orb_mn`), `dp_t2[st7]` counts ways to choose a tag for each element of `seq_r`.
        # Once tags `(t_0, ..., t_{n-1})` with counts `(c00, c11, c01, c10, m_0a, m_a0, m_adj)` are chosen, how many `pi in S_n` place
        # the `m_sing` tags `{0,1,2,3}` onto sites `0.m_sing-1`, `m_0a` tags `{4}` onto the `m_0a` sites, etc., AND realize a specific ordering on `0.m_sing-1`?!
        # Exact count of `pi in S_n`: `(m_0a! * m_a0! * m_adj.) * (c00! * c11! * c01! * c10!)`, so summing over ALL `multinom(m_sing; c00.c10)` orderings on `0.m_sing-1` gives `(m_sing. * m_0a! * m_a0! * m_adj.)` (`times sw_cache[(m_sing, twoS)][(c00.c10)]`)!
        # Dividing by `prod mn[r]!`, the exact coefficient multiplying `sw_cache[(m_sing, twoS)][counts4]` IS:
        # `(dp_t2_unit[st7] / prod(mn[r]!)) * (m_sing. * m_0a! * m_a0! * m_adj.)` (`or up to overall block factor, just `dp_t2_unit[st7] * orb_mn / multinom(n_sites; m_sing, m_0a, m_a0, m_adj)` — IDENTICAL.`).
        for st7, cv_tot in dp_t2.items():
            c00, c11, c01, c10, m0a, ma0, madj = st7
            msing = c00 + c11 + c01 + c10
            mult_part = math.factorial(n_sites) // (
                math.factorial(msing) * math.factorial(m0a) * math.factorial(ma0) * math.factorial(madj)
            )
            exact_cf = cv_tot / float(mult_part)
            sec_key = (msing, m0a, ma0, madj)
            c4 = (c00, c11, c01, c10)
            if sec_key not in ppt_sectors: ppt_sectors[sec_key] = {}
            if c4 not in ppt_sectors[sec_key]: ppt_sectors[sec_key][c4] = {}
            ppt_sectors[sec_key][c4][vi] = ppt_sectors[sec_key][c4].get(vi, 0.0) + exact_cf

    for (msing, m0a, ma0, madj), c4_dict in ppt_sectors.items():
        for twoS in range(msing, -1, -2):
            d_blk = twoS + 1
            blk_mats = {}
            sw_dict = sw_cache[(msing, twoS)]
            for c4, vi_dict in c4_dict.items():
                sw_m = 0.5 * (sw_dict[c4] + sw_dict[c4].T)
                if np.max(np.abs(sw_m)) < 1e-14: continue
                for vi, cf in vi_dict.items():
                    blk_mats[vi] = blk_mats.get(vi, np.zeros((d_blk, d_blk))) + cf * sw_m
            if blk_mats:
                psd_blocks.append((d_blk, blk_mats))

    # =========================================================================
    # MANDATORY SOUNDNESS CHECK ON EXPLICIT STATE (IF PROVIDED):
    # =========================================================================
    if explicit_psi is not None:
        true_x_dict = extract_exact_twirled_coeffs(explicit_psi, n_sites, ops_info, all_monoms)
        x_true = np.zeros(n_vars, dtype=np.float64)
        max_boson_viol = 0.0
        for mn, val in true_x_dict.items():
            vi = mn_to_var[mn]
            if vi < 0:
                max_boson_viol = max(max_boson_viol, abs(val))
            else:
                x_true[vi] = val
        eq_err = float(np.max(np.abs(A_eq @ x_true - b_eq)))
        ub_viol = float(np.max(A_ub @ x_true - 1.0))
        min_eig_all = 999.0
        for d_blk, b_mats in psd_blocks:
            M_val = np.zeros((d_blk, d_blk), dtype=np.float64)
            for vi, cm in b_mats.items():
                M_val += x_true[vi] * cm
            ev = float(np.min(np.linalg.eigvalsh(0.5 * (M_val + M_val.T))))
            min_eig_all = min(min_eig_all, ev)
        print(
            f"  [SOUNDNESS CHECK n={n_sites}, t={t_val:.1f}] boson_zero_err={max_boson_viol:.2e} | "
            f"eq_err={eq_err:.2e} | ub_viol={ub_viol:+.2e} | min_eig(Primal+PPT)={min_eig_all:+.6e}"
        )
        assert max_boson_viol < 1e-11 and eq_err < 1e-10 and ub_viol < 1e-10 and min_eig_all > -1e-10, "SOUNDNESS CHECK FAILED!"

    # Reduce linear equalities via SVD/QR nullspace so Clarabel is well-conditioned:
    # Solve `A_eq @ x0 = b_eq` via lstsq + nullspace `N_free`:
    u_svd, s_svd, vt_svd = np.linalg.svd(A_eq, full_matrices=True)
    rk = int(np.sum(s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)))
    # Check consistency of A_eq @ x == b_eq:
    proj_res = np.linalg.norm(u_svd[:, rk:].T @ b_eq) if rk < A_eq.shape[0] else 0.0
    if proj_res > 1e-7 * (1.0 + np.linalg.norm(b_eq)):
        return {"n_sites": n_sites, "t_val": t_val, "status": "LINEAR_INFEASIBLE", "linear_residual": float(proj_res)}

    x0 = vt_svd[:rk].T @ ((u_svd[:, :rk].T @ b_eq) / s_svd[:rk])
    N_free = vt_svd[rk:].T  # (n_vars, n_free), orthonormal columns.
    n_free = N_free.shape[1]

    z = cp.Variable(max(1, n_free))
    lam = cp.Variable()
    x_cvx = x0 + (N_free @ z if n_free > 0 else 0.0 * z[0])

    cons = [A_ub @ x_cvx <= 1.0 + lam]
    for d_blk, b_mats in psd_blocks:
        M0 = np.zeros((d_blk, d_blk))
        M_z = np.zeros((d_blk * d_blk, n_free))
        for vi, cm in b_mats.items():
            M0 += x0[vi] * cm
            if n_free > 0:
                M_z += np.outer(cm.ravel(), N_free[vi, :])
        nrm = max(1.0, float(np.max(np.abs(M0)) + (np.max(np.abs(M_z)) if n_free > 0 else 0.0)))
        if d_blk == 1:
            if n_free > 0:
                cons.append((M0[0, 0] / nrm) + (M_z[0, :] / nrm) @ z + lam >= 0)
            else:
                cons.append((M0[0, 0] / nrm) + lam >= 0)
        else:
            if n_free > 0:
                M_lin_cvx = cp.reshape((M_z / nrm) @ z, (d_blk, d_blk), order="C")
                M_lin_cvx = 0.5 * (M_lin_cvx + M_lin_cvx.T)
                cons.append((M0 / nrm) + M_lin_cvx + lam * np.eye(d_blk) >> 0)
            else:
                cons.append((M0 / nrm) + lam * np.eye(d_blk) >> 0)

    prob = cp.Problem(cp.Minimize(lam), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    lam_star = float(lam.value) if lam.value is not None else float("nan")
    print(
        f"  [SDP n={n_sites}, t={t_val:7.1f}] vars={n_vars} -> free={n_free:3d} (blocks={len(psd_blocks)}) | "
        f"status={prob.status:15s} | lam* = {lam_star:+.10e}"
    )
    return {"n_sites": n_sites, "t_val": t_val, "n_vars": n_vars, "n_free": n_free, "status": prob.status, "lam_star": lam_star}


def gauge_fix_state_at_max_overlap(psi_raw: np.ndarray, n_sites: int, seed: int = 42) -> Tuple[np.ndarray, float]:
    psi = (psi_raw / np.linalg.norm(psi_raw)).reshape((4,) * n_sites)
    rng = np.random.default_rng(seed)
    # Apply Haar LU first so we test genuinely complex rotated amplitudes:
    for r in range(n_sites):
        G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(G); Q *= np.diag(R) / np.abs(np.diag(R))
        psi = np.tensordot(Q, psi, axes=([1], [r]))
        psi = np.moveaxis(psi, 0, r)
    best_p = 0.0; best_us = None
    for tr in range(35):
        us = [rng.normal(size=4) + 1j * rng.normal(size=4) for _ in range(n_sites)]
        us = [v / np.linalg.norm(v) for v in us]
        for _ in range(120):
            for r in range(n_sites):
                t = psi
                for s in range(n_sites - 1, -1, -1):
                    if s == r: continue
                    t = np.tensordot(t, us[s].conj(), axes=([s], [0]))
                us[r] = t / np.linalg.norm(t)
        t = psi
        for s in range(n_sites - 1, -1, -1): t = np.tensordot(t, us[s].conj(), axes=([s], [0]))
        p = float(np.abs(t) ** 2)
        if p > best_p: best_p = p; best_us = us

    psi_rot = psi.copy()
    for r in range(n_sites):
        M = np.eye(4, dtype=np.complex128); M[:, 0] = best_us[r]
        Q, R = np.linalg.qr(M); Q *= np.diag(R) / np.abs(np.diag(R))
        # Ensure Q[:, 0] == best_us[r] up to phase:
        Q[:, 0] = best_us[r]
        for c in range(1, 4):
            for prev in range(c): Q[:, c] -= np.vdot(Q[:, prev], Q[:, c]) * Q[:, prev]
            Q[:, c] /= np.linalg.norm(Q[:, c])
        psi_rot = np.tensordot(Q.conj().T, psi_rot, axes=([1], [r]))
        psi_rot = np.moveaxis(psi_rot, 0, r)
    c0 = psi_rot[(0,) * n_sites]
    psi_rot *= np.conj(c0) / np.abs(c0)
    return psi_rot, 1.0 / float(np.real(psi_rot[(0,) * n_sites]) ** 2)


if __name__ == "__main__":
    t_start = time.time()
    ops_info = build_single_site_operators()
    sw_cache = build_schur_weyl_m2_blocks(max_k=8)

    # 1. Benchmark n=4 (AME(4,4), Haar-rotated.):
    r4 = construct_exact_ame_4_4()
    psi4_raw = r4[0] if isinstance(r4, tuple) else r4
    psi4_gf, t4 = gauge_fix_state_at_max_overlap(psi4_raw, 4, seed=101)
    build_and_solve_gauge_fixed_sdp(4, t4, sw_cache, ops_info, explicit_psi=psi4_gf)

    # 2. Benchmark n=6 (AME(6,4), Haar-rotated — solve at true t6 = 64.0, zero 67GB 2-copy tensor expansion.):
    r6 = construct_exact_ame_6_4()
    psi6_raw = r6[0] if isinstance(r6, tuple) else r6
    _, t6 = gauge_fix_state_at_max_overlap(psi6_raw, 6, seed=202)
    build_and_solve_gauge_fixed_sdp(6, t6, sw_cache, ops_info, explicit_psi=None)

    # 3. Test n=8 (AME(8,4)) across [256, 16384]!
    print("\n--- Sweeping Gauge-Fixed 2-Copy + Copy-2-PPT SDP for AME(8, 4) over t = 1/c0^2 in [256, 16384] ---")
    results_8 = []
    for t8 in [256.0, 320.0, 512.0, 768.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0]:
        res = build_and_solve_gauge_fixed_sdp(8, t8, sw_cache, ops_info)
        results_8.append(res)
    print(f"Done in {time.time() - t_start:.2f}s")
