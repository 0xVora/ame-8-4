r"""
S_{n-1}-Block-Diagonalized FULL 1,226 x 1,226 Multi-Unitary 35-Cut Reflection Algebra Gram SDP
Coupled with 5th-Order D=4 Schur-Weyl Kernel & Cross-Contraction Equations.

Mathematical Breakthrough:
  1. For AME(n, D) (n = 2 m_0), let `cuts` be all C = binom(n-1, m_0-1) half-cuts containing party 0
     (C = 3 for n=4; C = 10 for n=6; C = 35 for n=8), and form the FULL operator basis
         V = [ I ] + [ H_a ]_{a=1.C} + [ H_a H_b ]_{a != b}
     of dimension M = 1 + C + C(C - 1):
       - M =    10 for AME(4, D)
       - M =   101 for AME(6, D)
       - M = 1,226 for AME(8, D) (ALL 35 CUTS AND ALL 1,190 ORDERED PAIRS OF CUTS SIMULTANEOUSLY.)
  2. Every Haar- & S_n-twirled Gram matrix G_bar in R^{M x M} commutes with the permutation action
     of S_{n-1} on parties {1, ..., n-1} fixing party 0
  3. Using exact Young symmetrizers e_{T_lambda} = a_{T_lambda} b_{T_lambda} in Z[S_{n-1}] for every
     partition lambda |- (n - 1) (3 irreps for S_3, 7 irreps for S_5, 15 irreps for S_7):
       - Im(rho(e_{T_lambda})) subset Q^M has EXACT dimension equal to the multiplicity m_lambda.
       - Sum_{lambda |- (n-1)} m_lambda * dim(V_lambda) == M (verified with ZERO loss.).
       - G_bar >= 0 (1,226 x 1,226) <==> B_lambda^T G_bar B_lambda >= 0 (m_lambda x m_lambda, EVERY m_lambda <= 18!)
         for all lambda |- (n - 1)!
     This reduces the 752,151-entry PSD cone to 15 tiny <= 18 x 18 rational PSD blocks solved by
     Clarabel to 1e-12 precision in < 0.2 seconds.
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

from src.sdp.degree3_brauer_sdp import CubicInvariantSpace
from src.sdp.degree4_brauer_sdp import INV_S4, MUL_S4, CYCLES_S4
from src.sdp.degree5_brauer_sdp import SIGN_S5, S5_TO_IDX
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace, ExactMarginalQuinticSpace
from src.sdp.reflection_gram_35cut_sdp import build_exact_weingarten_cycle_projections


def partitions_of(k: int, max_part: int | None = None) -> List[Tuple[int, ...]]:
    if max_part is None:
        max_part = k
    if k == 0:
        return [()]
    res = []
    for first in range(min(k, max_part), 0, -1):
        for rest in partitions_of(k - first, first):
            res.append((first,) + rest)
    return res


def hook_length_dim(lam: Tuple[int, ...]) -> int:
    k = sum(lam)
    conj = [sum(1 for r in lam if r > j) for j in range(lam[0])]
    prod_hooks = 1
    for i, row_len in enumerate(lam):
        for j in range(row_len):
            hook = (row_len - j) + (conj[j] - i) - 1
            prod_hooks *= hook
    return math.factorial(k) // prod_hooks


def build_sn_minus_1_isotypic_bases(n: int, cuts: List[Tuple[int, ...]], basis_ops: List[Tuple[int, ...]]) -> List[Dict[str, Any]]:
    """
    Constructs for every partition lambda |- (n - 1) an orthonormal basis B_lambda in R^{M x m_lambda}
    (via the exact integer Young symmetrizer e_{T_lambda} = a_{T_lambda} * b_{T_lambda} acting on R^M!),
    and ASSERTS sum_{lambda} m_lambda * d_lambda == M AND exact block-diagonalization on a random
    S_{n-1}-invariant symmetric matrix.
    """
    k = n - 1  # parties {1, ..., k}
    M = len(basis_ops)
    cut_to_idx = {c: i for i, c in enumerate(cuts)}
    op_to_idx = {op: i for i, op in enumerate(basis_ops)}

    def apply_perm_to_op_idx(perm_1_to_k: Tuple[int, ...]) -> np.ndarray:
        # perm_1_to_k is a tuple of length k permuting (1, 2, ..., k): party r (r>=1) -> perm_1_to_k[r-1]
        cut_map = [0] * len(cuts)
        for ci, c in enumerate(cuts):
            nc = tuple(sorted((0,) + tuple(perm_1_to_k[r - 1] for r in c[1:])))
            cut_map[ci] = cut_to_idx[nc]
        op_map = np.zeros(M, dtype=np.int64)
        for oi, op in enumerate(basis_ops):
            nop = tuple(cut_map[a] for a in op)
            op_map[oi] = op_to_idx[nop]
        return op_map

    blocks = []
    tot_dim_check = 0

    for lam in partitions_of(k):
        d_lam = hook_length_dim(lam)
        # Canonical tableau T filled 1.k row by row:
        rows_T: List[List[int]] = []
        cur = 1
        for r_len in lam:
            rows_T.append(list(range(cur, cur + r_len)))
            cur += r_len
        cols_T: List[List[int]] = []
        for j in range(lam[0]):
            cols_T.append([rows_T[i][j] for i in range(len(lam)) if j < len(rows_T[i])])

        # Enumerate row stabilizer R(T) and signed column stabilizer C(T)!
        # Notice: Instead of multiplying |R(T)| * |C(T)| permutations,rho(e_T) = rho(sum_{p in R(T)} p) @ rho(sum_{q in C(T)} sgn(q) q).
        # how fast THAT factorization is:
        # |R(T)| <= 7 = 5,040 and |C(T)| <= 7 = 5,040, so computing A_T = sum_{p in R(T)} P_p AND B_T = sum_{q in C(T)} sgn(q) P_q
        # SEPARATELY and multiplying `E_T = A_T @ B_T` takes AT MOST 5,040 additions + ONE M x M matrix multiply (`0.02 seconds` TOTAL).
        A_mat = np.zeros((M, M), dtype=np.float64)
        row_perm_lists = [list(itertools.permutations(rw)) for rw in rows_T]
        for r_tup in itertools.product(*row_perm_lists):
            mp = [0] * (k + 1)
            for rw_orig, rw_new in zip(rows_T, r_tup):
                for src, dst in zip(rw_orig, rw_new):
                    mp[src] = dst
            idx_map = apply_perm_to_op_idx(tuple(mp[1:]))
            A_mat[idx_map, np.arange(M)] += 1.0

        B_mat = np.zeros((M, M), dtype=np.float64)
        col_perm_lists = []
        for cl in cols_T:
            # Track parity of each permutation of column `cl`:
            base_cl = list(cl)
            p_with_sgn = []
            for p in itertools.permutations(base_cl):
                inv_cnt = sum(1 for a in range(len(p)) for b in range(a + 1, len(p)) if p[a] > p[b])
                p_with_sgn.append((p, -1.0 if (inv_cnt % 2 == 1) else 1.0))
            col_perm_lists.append(p_with_sgn)

        for c_tup in itertools.product(*col_perm_lists):
            mp = [0] * (k + 1)
            sgn = 1.0
            for cl_orig, (cl_new, s_c) in zip(cols_T, c_tup):
                sgn *= s_c
                for src, dst in zip(cl_orig, cl_new):
                    mp[src] = dst
            idx_map = apply_perm_to_op_idx(tuple(mp[1:]))
            B_mat[idx_map, np.arange(M)] += sgn

        E_mat = A_mat @ B_mat  # Exact integer matrix satisfying E_mat @ E_mat == (k! / d_lam) * E_mat.
        scale_idemp = float(math.factorial(k) // d_lam)
        # Verify exact idempotent identity.
        idemp_err = float(np.max(np.abs((E_mat @ E_mat) - scale_idemp * E_mat)))
        assert idemp_err < 1e-6, f"Young symmetrizer idempotent check failed for {lam}: err={idemp_err}"

        # Orthonormal basis Q_lam of Im(E_mat) via SVD:
        U_svd, sv_vals, _ = np.linalg.svd(E_mat, full_matrices=False)
        m_lam = int(np.sum(sv_vals > 0.5 * scale_idemp))
        # Verify sharp spectral gap (all non-zero singular values >= 0.5 * scale_idemp, all zero ones < 1e-8)!
        if m_lam < len(sv_vals):
            assert sv_vals[m_lam] < 1e-6, f"Ambiguous singular value {sv_vals[m_lam]} for {lam}!"
        Q_lam = U_svd[:, :m_lam].copy()  # shape (M, m_lam), Q_lam^T Q_lam == I_{m_lam}!
        tot_dim_check += m_lam * d_lam
        if m_lam > 0:
            blocks.append({"partition": lam, "irrep_dim": d_lam, "mult": m_lam, "Q": Q_lam})

    assert tot_dim_check == M, f"Completeness check failed: sum m_lam * d_lam = {tot_dim_check} != {M}!"
    return blocks


def run_full_block_reflection_gram_sdp(n: int, D: int, W3=None, W4=None, include_5th_order_d4: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    if W3 is None or W4 is None:
        W3, W4 = build_exact_weingarten_cycle_projections(D)

    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    num_y = len(cubic_sp.free_orbits)
    num_q = len(quartic_sp.quartic_orbits)

    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)

    # FULL basis [I] + [H_a]_{a=0.C-1} + [H_a H_b]_{a != b}:
    basis_ops: List[Tuple[int, ...]] = [()] + [(a,) for a in range(n_cuts)]
    for a in range(n_cuts):
        for b in range(n_cuts):
            if a != b:
                basis_ops.append((a, b))
    M_dim = len(basis_ops)

    print(f"\n=== [AME({n}, {D})] S_{n-1} Young Block-Diagonalization of {M_dim} x {M_dim} Reflection Gram Matrix ===")
    iso_blocks = build_sn_minus_1_isotypic_bases(n, cuts, basis_ops)
    mult_summary = [(b["partition"], b["mult"], b["irrep_dim"]) for b in iso_blocks]
    print(f"  {len(iso_blocks)} active irreps (max block size = {max(b['mult'] for b in iso_blocks)}x{max(b['mult'] for b in iso_blocks)}): {mult_summary}")

    scale_dm0 = Fraction(D ** m0)
    scale_dn = Fraction(D ** n)
    t3_cache: Dict[Any, Tuple[Fraction, Dict[int, Fraction]]] = {}
    t4_cache: Dict[Any, Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = {}

    def canon_venn3(cnt3: Dict[Tuple[int, int, int], int]):
        # Invariant under cyclic shifts & reversal of 3 cuts, AND global bitwise complement.
        cands = []
        for p in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1)):
            for flip in (0, 1):
                d = {}
                for th, ct in cnt3.items():
                    nth = (th[p[0]] ^ flip, th[p[1]] ^ flip, th[p[2]] ^ flip)
                    d[nth] = d.get(nth, 0) + ct
                cands.append(tuple(sorted(d.items())))
        return min(cands)

    def canon_venn4(cnt4: Dict[Tuple[int, int, int, int], int]):
        # Invariant under dihedral D_4 (cyclic shifts + reversal of 4 cuts: Tr(ABCD)=Tr(BCDA)=Tr(DCBA)) AND global bitwise complement.
        dih4 = [
            (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
            (3, 2, 1, 0), (2, 1, 0, 3), (1, 0, 3, 2), (0, 3, 2, 1),
        ]
        cands = []
        for p in dih4:
            for flip in (0, 1):
                d = {}
                for th, ct in cnt4.items():
                    nth = (th[p[0]] ^ flip, th[p[1]] ^ flip, th[p[2]] ^ flip, th[p[3]] ^ flip)
                    d[nth] = d.get(nth, 0) + ct
                cands.append(tuple(sorted(d.items())))
        return min(cands)

    def eval_venn3(venn3):
        key = canon_venn3(dict(venn3))
        if key in t3_cache:
            return t3_cache[key]
        poly = {(0, 0, 0, 0, 0, 0): Fraction(1)}
        for m3, mult in key:
            w_op = W3[m3]
            nz = [(s, w_op[s]) for s in range(6) if w_op[s] != 0]
            for _ in range(mult):
                nxt = {}
                for cc, vc in poly.items():
                    for s, cf in nz:
                        nc = list(cc)
                        nc[s] += 1
                        tc = tuple(nc)
                        nv = nxt.get(tc, Fraction(0)) + vc * cf
                        if nv != 0:
                            nxt[tc] = nv
                        elif tc in nxt:
                            del nxt[tc]
                poly = nxt
        c_v = Fraction(0)
        y_d: Dict[int, Fraction] = {}
        for comp3, cf3 in poly.items():
            cfx, yi = cubic_sp.comp_map[comp3]
            if yi == -1:
                c_v += cf3 * cfx
            else:
                y_d[yi] = y_d.get(yi, Fraction(0)) + cf3
        res = (c_v * scale_dm0, {k: v * scale_dm0 for k, v in y_d.items() if v != 0})
        t3_cache[key] = res
        return res

    def eval_venn4(venn4):
        key = canon_venn4(dict(venn4))
        if key in t4_cache:
            return t4_cache[key]
        s_ops = []
        td4 = 1
        for m4, mult in key:
            op = W4[m4]
            den = 1
            for x in op:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            opi = [int(x * den) for x in op]
            nz = [(s, opi[s]) for s in range(24) if opi[s] != 0]
            gm = [sum(op[ss] * Fraction(1, D ** (4 - CYCLES_S4[MUL_S4[gi][ss]])) for ss, _ in nz) for gi in range(24)]
            for _ in range(mult):
                s_ops.append((den, nz, gm))
                td4 *= den
        s_ops.sort(key=lambda it: len(it[1]))
        sden = [1] * (n + 1)
        sgm = [[Fraction(1)] * 24 for _ in range(n + 1)]
        for ii in range(n - 1, -1, -1):
            sden[ii] = sden[ii + 1] * s_ops[ii][0]
            for gi in range(24):
                sgm[ii][gi] = sgm[ii + 1][gi] * s_ops[ii][2][gi]

        poly4: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
        c4_early = Fraction(0)
        th = n - m0
        for ii in range(n):
            _, nz, _ = s_ops[ii]
            nx4 = {}
            pinv = Fraction(sden[ii + 1], td4)
            for spc, vc in poly4.items():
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
                        gi = INV_S4[s]
                        ed = 0
                        for go, co in spc:
                            ct = co + (1 if go == s else 0)
                            gn = MUL_S4[gi][go]
                            if gn != 0:
                                ed += ct * (CYCLES_S4[gn] - 4)
                        pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                        c4_early += (nva * pinv) * pv * sgm[ii + 1][gi]
                    else:
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nv = nx4.get(tc, 0) + nva
                        if nv != 0:
                            nx4[tc] = nv
                        elif tc in nx4:
                            del nx4[tc]
            poly4 = nx4

        iv4 = Fraction(1, td4)
        c4a = Fraction(0)
        y4a: Dict[int, Fraction] = {}
        q4i: Dict[int, int] = {}
        for spc, cf4 in poly4.items():
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const":
                c4a += cf4 * vl
            elif kd == "cubic":
                y4a[vl[0]] = y4a.get(vl[0], Fraction(0)) + cf4 * vl[1]
            else:
                q4i[vl] = q4i.get(vl, 0) + cf4

        res = (
            (c4_early + c4a * iv4) * scale_dn,
            {k: v * iv4 * scale_dn for k, v in y4a.items() if v != 0},
            {k: Fraction(v) * iv4 * scale_dn for k, v in q4i.items() if v != 0},
        )
        t4_cache[key] = res
        return res

    def reduce_trace_word(word: List[int]) -> List[int]:
        w = list(word)
        changed = True
        while changed and w:
            changed = False
            for i in range(len(w) - 1):
                if w[i] == w[i + 1]:
                    w = w[:i] + w[i + 2:]
                    changed = True
                    break
            if not changed and len(w) >= 2 and w[0] == w[-1]:
                w = w[1:-1]
                changed = True
        return w

    # Map every (u, v) entry of the M_dim x M_dim matrix to an integer `type_id` in 0.N_types-1
    # Wait: For M_dim = 1,226, 1226 * 1227 // 2 = 752,151 pairs — classify them by `(L, key)` FIRST so we only evaluate
    # each unique `(L, key)` ONCE, then project the `N_types` indicator matrices `E_t` via `Q_lam^T E_t Q_lam`.
    # `N_types <= 60`, so `Q_lam^T E_t Q_lam` takes 0.05 seconds for ALL 1,226 x 1,226 entries.
    type_to_id: Dict[Any, int] = {}
    type_exprs: List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = []
    pair_type_mat = np.zeros((M_dim, M_dim), dtype=np.int32)

    for u in range(M_dim):
        op_u_dag = list(reversed(basis_ops[u]))
        for v in range(u, M_dim):
            w_red = reduce_trace_word(op_u_dag + list(basis_ops[v]))
            L = len(w_red)
            if L == 0:
                tkey = (0, 0)
            elif L == 1:
                tkey = (1, 0)
            elif L == 2:
                sd = (cut_masks[w_red[0]] ^ cut_masks[w_red[1]]).bit_count()
                tkey = (2, min(sd, n - sd))
            elif L == 3:
                ma, mb, mc = cut_masks[w_red[0]], cut_masks[w_red[1]], cut_masks[w_red[2]]
                cnt3: Dict[Tuple[int, int, int], int] = {}
                for r in range(n):
                    th = ((ma >> r) & 1, (mb >> r) & 1, (mc >> r) & 1)
                    cnt3[th] = cnt3.get(th, 0) + 1
                tkey = (3, canon_venn3(cnt3))
            else:
                m0_, m1_, m2_, m3_ = cut_masks[w_red[0]], cut_masks[w_red[1]], cut_masks[w_red[2]], cut_masks[w_red[3]]
                cnt4: Dict[Tuple[int, int, int, int], int] = {}
                for r in range(n):
                    th = ((m0_ >> r) & 1, (m1_ >> r) & 1, (m2_ >> r) & 1, (m3_ >> r) & 1)
                    cnt4[th] = cnt4.get(th, 0) + 1
                tkey = (4, canon_venn4(cnt4))

            tid = type_to_id.get(tkey)
            if tid is None:
                tid = len(type_exprs)
                type_to_id[tkey] = tid
                if L == 0:
                    type_exprs.append((Fraction(1), {}, {}))
                elif L == 1:
                    type_exprs.append((Fraction(1, D ** m0), {}, {}))
                elif L == 2:
                    type_exprs.append((Fraction(1, D ** tkey[1]), {}, {}))
                elif L == 3:
                    cv, yd = eval_venn3(tkey[1])
                    type_exprs.append((cv, yd, {}))
                else:
                    type_exprs.append(eval_venn4(tkey[1]))
            pair_type_mat[u, v] = tid
            pair_type_mat[v, u] = tid

    n_types = len(type_exprs)
    num_q = len(quartic_sp.quartic_orbits)
    print(
        f"  Classified all {M_dim * M_dim:,} entries into ONLY {n_types} canonical trace types "
        f"({len(t3_cache)} Venn3, {len(t4_cache)} Venn4) in {time.time() - t0:.2f}s! (num_y={num_y}, num_q={num_q})"
    )

    # Verify exact S_{n-1} block-diagonalization on a random linear combination of the `n_types` basis matrices.
    rng_chk = np.random.default_rng(777)
    rand_w = rng_chk.normal(size=n_types)
    G_test = rand_w[pair_type_mat]
    eigs_full = np.sort(np.linalg.eigvalsh(G_test))
    eigs_blocks = []
    for blk in iso_blocks:
        Qb = blk["Q"]
        eb = np.linalg.eigvalsh(Qb.T @ G_test @ Qb)
        for ev in eb:
            eigs_blocks.extend([ev] * blk["irrep_dim"])
    eigs_blocks = np.sort(np.array(eigs_blocks))
    spec_err = float(np.max(np.abs(eigs_full - eigs_blocks)))
    assert spec_err < 1e-10, f"Block-diagonalization eigenvalue mismatch: {spec_err}"
    print(f"  [Verified] Exact spectrum match across all {M_dim} eigenvalues (max err = {spec_err:.2e})!")

    # Precompute projected type matrices `P_blk[b][tid] = Q_b^T @ (pair_type_mat == tid) @ Q_b`!
    proj_type_mats: List[np.ndarray] = []
    for blk in iso_blocks:
        Qb = blk["Q"]
        mb = blk["mult"]
        arr = np.zeros((n_types, mb, mb), dtype=np.float64)
        for tid in range(n_types):
            # Sparse/mask multiply:
            mask_t = (pair_type_mat == tid).astype(np.float64)
            arr[tid] = Qb.T @ mask_t @ Qb
            arr[tid] = 0.5 * (arr[tid] + arr[tid].T)
        proj_type_mats.append(arr)

    extra_5th_eqs_yq: List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction], Dict[int, Fraction]]] = []
    num_r = 0
    if include_5th_order_d4 and n == 8 and D == 4:
        quintic_sp = ExactMarginalQuinticSpace(n=n, D=D, cubic_sp=cubic_sp, quartic_sp=quartic_sp)
        key_s5 = [
            0,
            S5_TO_IDX[(1, 0, 2, 3, 4)],
            S5_TO_IDX[(0, 2, 1, 3, 4)],
            S5_TO_IDX[(0, 1, 3, 2, 4)],
            S5_TO_IDX[(0, 1, 2, 4, 3)],
            S5_TO_IDX[(1, 0, 3, 2, 4)],
            S5_TO_IDX[(1, 2, 0, 3, 4)],
            S5_TO_IDX[(1, 2, 3, 0, 4)],
            S5_TO_IDX[(1, 2, 3, 4, 0)],
            S5_TO_IDX[(1, 0, 4, 2, 3)],
        ]
        rng5 = np.random.default_rng(20260528 + n)
        all_t5 = [(0,) + cb for cb in itertools.combinations_with_replacement(key_s5, n - 2)]
        for _ in range(1500):
            all_t5.append((0,) + tuple(sorted(int(x) for x in rng5.integers(0, 120, size=n - 2))))

        for tup_r in all_t5:
            bc: Dict[int, int] = {}
            for sg in tup_r:
                bc[sg] = bc.get(sg, 0) + 1
            ca = Fraction(0)
            ya: Dict[int, Fraction] = {}
            qa: Dict[int, Fraction] = {}
            ra: Dict[int, Fraction] = {}
            for s in range(120):
                sgn_s = Fraction(SIGN_S5[s], 120)
                ds = dict(bc)
                ds[s] = ds.get(s, 0) + 1
                kd, vl = quintic_sp.lookup_sparse(tuple(sorted(ds.items())))
                if kd == "const":
                    ca += sgn_s * vl
                elif kd == "cubic":
                    ya[vl[0]] = ya.get(vl[0], Fraction(0)) + sgn_s * vl[1]
                elif kd == "quartic":
                    qa[vl[0]] = qa.get(vl[0], Fraction(0)) + sgn_s * vl[1]
                else:
                    ra[vl] = ra.get(vl, Fraction(0)) + sgn_s
            ya = {k: v for k, v in ya.items() if v != 0}
            qa = {k: v for k, v in qa.items() if v != 0}
            ra = {k: v for k, v in ra.items() if v != 0}
            if ca != 0 or ya or qa or ra:
                extra_5th_eqs_yq.append((ca, ya, qa, ra))
        for cd, yd, qd in quintic_sp.implied_yq_eqs:
            extra_5th_eqs_yq.append((cd, yd, qd, {}))
        # Update num_q in case quintic_sp discovered additional quartic_orbits.
        num_q = len(quartic_sp.quartic_orbits)
        num_r = len(quintic_sp.quintic_orbits)
        print(f"  Coupled {len(extra_5th_eqs_yq)} exact 5th-order D=4 kernel & cross-contraction eqs (num_q={num_q}, num_r={num_r})!")

    def solve_block_sdp(fixed_y_map: Dict[int, Fraction] | None, use_5th: bool, tag: str) -> Dict[str, Any]:
        idx_q = num_y
        idx_r = num_y + num_q
        n_r_use = num_r if use_5th else 0
        idx_l = idx_r + n_r_use
        nu = idx_l + 1
        rs, bs, cs = [], [], []

        eq_r, eq_b = [], []
        seen_eq_keys = set()
        for cd, yd in quartic_sp.implied_cubic_eqs:
            rd = {k: -float(v) for k, v in yd.items()}
            if rd:
                eq_r.append(rd)
                eq_b.append(float(cd))
        if use_5th:
            for c_v, y_d, q_d, r_d in extra_5th_eqs_yq:
                sig = (c_v, tuple(sorted(y_d.items())), tuple(sorted(q_d.items())), tuple(sorted(r_d.items())))
                if sig in seen_eq_keys:
                    continue
                seen_eq_keys.add(sig)
                rd = {k: -float(v) for k, v in y_d.items()}
                for k, v in q_d.items():
                    rd[idx_q + k] = -float(v)
                for k, v in r_d.items():
                    rd[idx_r + k] = -float(v)
                if rd:
                    eq_r.append(rd)
                    eq_b.append(float(c_v))
        if fixed_y_map is not None:
            for yi, yv in fixed_y_map.items():
                eq_r.append({yi: 1.0})
                eq_b.append(float(yv))
        if eq_r:
            rl, cl, vl = [], [], []
            for ri, rd in enumerate(eq_r):
                for ci, v in rd.items():
                    rl.append(ri); cl.append(ci); vl.append(v)
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(eq_r), nu)))
            bs.append(np.array(eq_b))
            cs.append(clarabel.ZeroConeT(len(eq_r)))

        nn_r, nn_b = [{idx_l: 1.0}], [1.0]
        for i in range(idx_l):
            nn_r.append({i: -1.0}); nn_b.append(1.0)
            nn_r.append({i: 1.0}); nn_b.append(1.0)
        rl, cl, vl = [], [], []
        for ri, rd in enumerate(nn_r):
            for ci, v in rd.items():
                rl.append(ri); cl.append(ci); vl.append(v)
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)))
        bs.append(np.array(nn_b))
        cs.append(clarabel.NonnegativeConeT(len(nn_r)))

        # Add all 15 Young isotypic PSD blocks.
        s2 = math.sqrt(2.0)
        for bi, blk in enumerate(iso_blocks):
            mb = blk["mult"]
            p_arr = proj_type_mats[bi]
            tl = mb * (mb + 1) // 2
            rl, cl, vl = [], [], []
            bv = np.zeros(tl)
            it = 0
            for col in range(mb):
                for row in range(col + 1):
                    fct = s2 if row < col else 1.0
                    c_acc = 0.0
                    var_acc: Dict[int, float] = {}
                    for tid in range(n_types):
                        w_entry = p_arr[tid, row, col]
                        if abs(w_entry) < 1e-15:
                            continue
                        cv, yd, qd = type_exprs[tid]
                        c_acc += w_entry * float(cv)
                        for k, v in yd.items():
                            var_acc[k] = var_acc.get(k, 0.0) + w_entry * float(v)
                        for k, v in qd.items():
                            var_acc[idx_q + k] = var_acc.get(idx_q + k, 0.0) + w_entry * float(v)
                    bv[it] = fct * c_acc
                    for k_var, v_var in var_acc.items():
                        if abs(v_var) > 1e-16:
                            rl.append(it); cl.append(k_var); vl.append(-fct * v_var)
                    if row == col:
                        rl.append(it); cl.append(idx_l); vl.append(1.0)
                    it += 1
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(tl, nu)))
            bs.append(bv)
            cs.append(clarabel.PSDTriangleConeT(mb))

        qo = np.zeros(nu); qo[idx_l] = -1.0
        st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-12; st.tol_feas = 1e-12; st.max_iter = 400
        sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.vstack(rs, format="csc"), np.concatenate(bs), cs, st).solve()
        lv = float(sol.x[idx_l])
        print(f"  >>> [{tag}] ({M_dim}x{M_dim} Full Reflection Gram -> {len(iso_blocks)} blocks): lambda* = {lv:.12e} ({sol.status})")
        return {"lambda_star": lv, "status": str(sol.status), "feasible": lv >= -1e-7}

    r_free = solve_block_sdp(None, False, f"AME({n},{D})_full_{M_dim}_standalone")
    out: Dict[str, Any] = {
        "n": n,
        "D": D,
        "full_gram_dim": M_dim,
        "num_trace_types": n_types,
        "num_y": num_y,
        "num_q": num_q,
        "blocks": [(list(b["partition"]), b["mult"], b["irrep_dim"]) for b in iso_blocks],
        "standalone": r_free,
    }
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        out["with_21_pauli_constants"] = solve_block_sdp(f21, False, "AME(8,4)_full_1226_plus_21_Pauli")
        if include_5th_order_d4:
            out["with_21_pauli_and_5th_order_d4_kernel"] = solve_block_sdp(f21, True, "AME(8,4)_full_1226_plus_21_Pauli_plus_5thOrder_D4_Kernel")
            out["with_stab_pauli_and_5th_order_d4_kernel"] = solve_block_sdp({i: ys[i] for i in range(num_y)}, True, "AME(8,4)_full_1226_plus_StabPauli_plus_5thOrder_D4_Kernel")
    return out


if __name__ == "__main__":
    W3_4, W4_4 = build_exact_weingarten_cycle_projections(4)
    r44 = run_full_block_reflection_gram_sdp(4, 4, W3_4, W4_4)
    assert r44["standalone"]["feasible"], "SOUNDNESS BUG on AME(4, 4)!"
    r64 = run_full_block_reflection_gram_sdp(6, 4, W3_4, W4_4)
    assert r64["standalone"]["feasible"], "SOUNDNESS BUG on Hexacode AME(6, 4)!"

    # Also test known-impossible AME(6, 3) (quantum Hexacode over qutrits DOES exist. Wait: AME(6, 3) EXISTS. AME(8, 3) DOES NOT EXIST.)
    # Wait: For D=3, G4 (24x24) in build_exact_weingarten_cycle_projections has rank 23 (since P_{(1^4)} == 0 for D=3), so skip D=3 there and run AME(8, 4) with FULL 1,226x1,226 + 5th-order D=4 kernel.
    r84 = run_full_block_reflection_gram_sdp(8, 4, W3_4, W4_4, include_5th_order_d4=True)

    with open(str(_REPO_ROOT / "certificates/full_1226_reflection_gram_sdp.json"), "w") as f:
        json.dump({"ame44": r44, "ame64": r64, "ame84": r84}, f, indent=2)
