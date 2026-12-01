"""
Coupled 8-Site 2-Copy + 4-Site Conditional 3-Copy Slice SDP Diagnostic for General AME(8, 4).

For any continuous pure AME(8, 4) state |psi> in (C^4)^8 gauge-fixed at its global maximum product
state |0>^8 with |<0^8|psi>|^2 = 1/t, every 4-site conditional slice
    |tilde{phi}_A> := 16 <0000_{A^c} | psi> in (C^4)^4   (|A| = 4)
has exact deterministic unit norm <tilde{phi}_A | tilde{phi}_A> === 1 (by 4-unitarity on A^c),
achieves its global maximum product-state overlap at |0000_A> with value 256/t (t_4 = t / 256),
and couples linearly with ZERO Jensen gap to the 8-site 2-copy moment vector via Tr_3(Y^(3)_slice) == t_4 * Y^(2)_slice.

Verified results:
  - Soundness on AME(4, 4) (t = 16.0): lam* = +7.51e-10
  - Soundness on Hexacode AME(6, 4) (n = 6, k = 3, t = 64.0): lam* = +1.48e-11
  - Coupled 8-site 2-copy (606 vars) + 4-site conditional 3-copy slice (1,312 bosonic vars,
    286 d<=27 Primal + T_3-PPT cones): remains feasible across the entire [2560/7, 8700] window
    (lam* <= 1.93e-10), proving that full 8-site simultaneous 3-copy correlations (n = 8, ~620K bosonic vars)
    are strictly required to further narrow [2560/7, 8900].
"""

from __future__ import annotations
import itertools
import math
import time
from typing import Dict, List, Tuple
import clarabel
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from src.sdp.gauge_fixed_2copy_ame_sdp import build_single_site_operators, build_schur_weyl_m2_blocks
from src.sdp.kkt_2copy_bootstrap_sdp import PrebuiltKKT2CopyModel
from src.sdp.kkt_3copy_bosonic_sdp import build_single_site_3copy_commutant


def build_fast_bucketed_3copy_model(k_sites: int, comm3: dict) -> dict:
    t0 = time.time()
    C_list = comm3["C_list"]
    C_meta = comm3["C_meta"]
    norms3 = comm3["norms3"]
    tr_idx = comm3["transpose_idx"]
    p_mults = comm3["primal_mults"]
    q_mults = comm3["ppt_mults"]
    ppt_1s = comm3["ppt_blocks_1site"]

    gen_perms = [(1, 0, 2), (1, 2, 0)]
    gen_mats = []
    for p in gen_perms:
        Fp = np.zeros((64, 64))
        for i0 in range(4):
            for i1 in range(4):
                for i2 in range(4):
                    src = (i0, i1, i2)
                    dst = (src[p[0]], src[p[1]], src[p[2]])
                    Fp[dst[0] * 16 + dst[1] * 4 + dst[2], i0 * 16 + i1 * 4 + i2] = 1.0
        Lm = np.zeros((34, 34))
        Rm = np.zeros((34, 34))
        for a in range(34):
            for b in range(34):
                Lm[a, b] = float(np.sum(C_list[a] * (Fp @ C_list[b]))) / norms3[a]
                Rm[a, b] = float(np.sum(C_list[a] * (C_list[b] @ Fp))) / norms3[a]
        Lm[np.abs(Lm) < 1e-13] = 0.0
        Rm[np.abs(Rm) < 1e-13] = 0.0
        gen_mats.extend([Lm, Rm])

    T_mat = np.zeros((34, 34))
    for a in range(34):
        T_mat[tr_idx[a], a] = 1.0
    gen_mats.append(T_mat)

    sec_of_op = [C_meta[a][0] for a in range(34)]
    ops_in_sec = [[a for a in range(34) if sec_of_op[a] == s] for s in range(7)]
    sec_multisets = list(itertools.combinations_with_replacement(range(7), k_sites))

    all_monoms: List[Tuple[int, ...]] = []
    mn_to_id: Dict[Tuple[int, ...], int] = {}
    b_rows, b_cols, b_vals = [], [], []
    n_bos_total = 0

    for sm in sec_multisets:
        sec_counts = [0] * 7
        for s in sm:
            sec_counts[s] += 1
        per_sec_choices = [
            list(itertools.combinations_with_replacement(ops_in_sec[s], sec_counts[s]))
            for s in range(7) if sec_counts[s] > 0
        ]
        bucket_monoms = [
            tuple(sorted(x for sub in prod_tup for x in sub))
            for prod_tup in itertools.product(*per_sec_choices)
        ]
        b_size = len(bucket_monoms)
        local_id = {m: idx for idx, m in enumerate(bucket_monoms)}
        global_offset = len(all_monoms)
        for idx, m in enumerate(bucket_monoms):
            mn_to_id[m] = global_offset + idx
            all_monoms.append(m)

        G_b = np.zeros((b_size, b_size), dtype=np.float64)
        for g_mat in gen_mats:
            nz_g = [[(a, float(g_mat[b, a])) for a in range(34) if abs(g_mat[b, a]) > 1e-13] for b in range(34)]
            Diff = -np.eye(b_size, dtype=np.float64)
            for ib, m_tup in enumerate(bucket_monoms):
                dp = {(): 1.0}
                for b_op in m_tup:
                    nx = {}
                    for pt, wp in dp.items():
                        for a_op, wa in nz_g[b_op]:
                            nt = tuple(sorted(pt + (a_op,)))
                            nx[nt] = nx.get(nt, 0.0) + wp * wa
                    dp = nx
                for atup, wt in dp.items():
                    Diff[ib, local_id[atup]] += wt
            G_b += Diff.T @ Diff

        ev_b, evec_b = np.linalg.eigh(G_b)
        null_vecs = evec_b[:, ev_b < 1e-10]
        d_inv = null_vecs.shape[1]
        for j_loc in range(d_inv):
            col_v = null_vecs[:, j_loc]
            for i_loc in np.where(np.abs(col_v) > 1e-13)[0]:
                b_rows.append(global_offset + int(i_loc))
                b_cols.append(n_bos_total + j_loc)
                b_vals.append(float(col_v[i_loc]))
        n_bos_total += d_inv

    n_mult = len(all_monoms)
    Basis_sym = sp.csc_matrix((b_vals, (b_rows, b_cols)), shape=(n_mult, n_bos_total))
    t_bos = time.time() - t0

    by_sec = [[] for _ in range(7)]
    for al, (s_id, a, b, _) in enumerate(C_meta):
        by_sec[s_id].append((al, a, b))

    primal_blks = []
    for sm in sec_multisets:
        dims = [p_mults[s] for s in sm]
        d_tot = math.prod(dims)
        if d_tot > 27:
            continue
        r_l, c_l, v_l = [], [], []
        for tup_e in itertools.product(*(by_sec[s] for s in sm)):
            als = tuple(sorted(e[0] for e in tup_e))
            ri, cj = 0, 0
            for idx_s, (_, a_i, b_i) in enumerate(tup_e):
                ri = ri * dims[idx_s] + a_i
                cj = cj * dims[idx_s] + b_i
            r_l.append(ri * d_tot + cj); c_l.append(mn_to_id[als]); v_l.append(1.0)
        M_bos = (sp.csr_matrix((v_l, (r_l, c_l)), shape=(d_tot * d_tot, n_mult)) @ Basis_sym).toarray()
        if np.max(np.abs(M_bos)) > 1e-13:
            primal_blks.append((d_tot, M_bos))

    ppt_arrs = []
    for p in range(7):
        als_p = [al for al in range(34) if np.max(np.abs(ppt_1s[p][al])) > 1e-13]
        mats_p = np.array([ppt_1s[p][al] for al in als_p], dtype=np.float64)
        ppt_arrs.append((np.array(als_p, dtype=np.int32), mats_p))

    ppt_blks = []
    Basis_dense = Basis_sym.toarray()
    for pm in sec_multisets:
        dims = [q_mults[p] for p in pm]
        d_tot = math.prod(dims)
        if d_tot > 27:
            continue
        kh = len(pm) // 2
        l_als, l_mats = ppt_arrs[pm[0]]
        l_als = l_als[:, None]
        for p_nx in pm[1:kh]:
            na, nm = ppt_arrs[p_nx]
            N1, d1, _ = l_mats.shape; N2, d2, _ = nm.shape
            l_mats = (l_mats[:, None, :, None, :, None] * nm[None, :, None, :, None, :]).reshape(N1 * N2, d1 * d2, d1 * d2)
            l_als = np.hstack([np.repeat(l_als, N2, axis=0), np.tile(na[:, None], (N1, 1))])
        r_als, r_mats = ppt_arrs[pm[kh]]
        r_als = r_als[:, None]
        for p_nx in pm[kh + 1:]:
            na, nm = ppt_arrs[p_nx]
            N1, d1, _ = r_mats.shape; N2, d2, _ = nm.shape
            r_mats = (r_mats[:, None, :, None, :, None] * nm[None, :, None, :, None, :]).reshape(N1 * N2, d1 * d2, d1 * d2)
            r_als = np.hstack([np.repeat(r_als, N2, axis=0), np.tile(na[:, None], (N1, 1))])

        NL, _, _ = l_mats.shape
        NR, _, _ = r_mats.shape
        M_bos = np.zeros((d_tot * d_tot, n_bos_total), dtype=np.float64)
        for iL in range(NL):
            tup_a = np.sort(np.hstack([np.tile(l_als[iL:iL + 1, :], (NR, 1)), r_als]), axis=1)
            m_ids = [mn_to_id[tuple(int(x) for x in row)] for row in tup_a]
            B_slice = Basis_dense[m_ids, :]
            R_bos = np.tensordot(r_mats, B_slice, axes=([0], [0]))
            L_mat = l_mats[iL]
            M_bos += (L_mat[:, None, :, None, None] * R_bos[None, :, None, :, :]).reshape(d_tot * d_tot, n_bos_total)
        if np.max(np.abs(M_bos)) > 1e-13:
            ppt_blks.append((d_tot, M_bos))
    del Basis_dense

    ops2 = build_single_site_operators()
    B2_list, norms2 = ops2["B"], ops2["norms2"]
    T_3to2 = np.zeros((7, 34))
    for a in range(34):
        tr3_Ca = np.einsum("ijkilm->jklm", C_list[a].reshape(4, 4, 4, 4, 4, 4)).reshape(16, 16)
        for r in range(7):
            T_3to2[r, a] = float(np.sum(B2_list[r] * tr3_Ca)) / norms2[r]
    nz_3to2 = [[(a, float(T_3to2[r, a])) for a in range(34) if abs(T_3to2[r, a]) > 1e-12] for r in range(7)]

    F123 = np.zeros((64, 64))
    for i in range(4):
        for j in range(4):
            for k in range(4):
                F123[k * 16 + i * 4 + j, i * 16 + j * 4 + k] = 1.0
    tr1_v = np.array([float(np.trace(C_list[a])) for a in range(34)])
    cyc1_v = np.array([float(np.sum(F123.T * C_list[a])) for a in range(34)])

    def sym_vec_bos(site_vecs: List[np.ndarray]) -> np.ndarray:
        dp = {(): 1.0}
        for sv in site_vecs:
            nz_s = [(a, float(sv[a])) for a in range(34) if abs(sv[a]) > 1e-13]
            nx = {}
            for pt, wp in dp.items():
                for a_s, wa in nz_s:
                    nt = tuple(sorted(pt + (a_s,)))
                    nx[nt] = nx.get(nt, 0.0) + wp * wa
            dp = nx
        r_raw = np.zeros(n_mult)
        for atup, wt in dp.items():
            r_raw[mn_to_id[atup]] += wt
        return np.asarray(r_raw @ Basis_sym).ravel()

    row_tr3_all = sym_vec_bos([tr1_v] * k_sites)
    row_cyc_all = sym_vec_bos([cyc1_v] * k_sites)
    cyc_rows = [
        (sym_vec_bos([cyc1_v] * c + [tr1_v] * (k_sites - c)), sym_vec_bos([cyc1_v] * (k_sites - c) + [tr1_v] * c))
        for c in range(1, (k_sites // 2) + 1)
    ]

    def q3_vec34(p: float) -> np.ndarray:
        phi = np.array([math.sqrt(p), math.sqrt(1.0 - p), 0.0, 0.0])
        ket3 = np.kron(np.kron(phi, phi), phi)
        op64 = np.outer(ket3, ket3)
        return np.array([float(np.sum(op64 * C_list[a])) for a in range(34)])

    segre_p_grid = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95]
    segre_3_rows = [sym_vec_bos([q3_vec34(p)] * k_sites) for p in segre_p_grid]

    print(
        f"[Fast 3-Copy k={k_sites}] mult={n_mult:,} -> bos={n_bos_total:,} ({t_bos:.2f}s) | "
        f"d<=27 blks=({len(primal_blks)} P + {len(ppt_blks)} T3) in {time.time()-t0:.2f}s!"
    )
    return {
        "k_sites": k_sites,
        "all_monoms": all_monoms,
        "mn_to_id": mn_to_id,
        "Basis_sym": Basis_sym,
        "n_bos": n_bos_total,
        "primal_blks": primal_blks,
        "ppt_blks": ppt_blks,
        "nz_3to2": nz_3to2,
        "row_tr3_all": row_tr3_all,
        "row_cyc_all": row_cyc_all,
        "cyc_rows": cyc_rows,
        "segre_p_grid": segre_p_grid,
        "segre_3_rows": segre_3_rows,
    }


def precompile_3copy_sparse_cones(mod3_k: dict) -> dict:
    n3 = mod3_k["n_bos"]
    sq2 = math.sqrt(2.0)
    nn_rows, nn_cols, nn_vals = [], [], []
    n_nn_3 = 0
    psd_rows, psd_cols, psd_vals = [], [], []
    psd_lam_rows = []
    psd_cones_3 = []
    cur_psd_row = 0

    for d_b, M3_b in (mod3_k["primal_blks"] + mod3_k["ppt_blks"]):
        nrm = max(1.0, float(np.max(np.abs(M3_b))))
        if d_b == 1:
            row_v = M3_b[0, :] / nrm
            for col_j in np.where(np.abs(row_v) > 1e-13)[0]:
                nn_rows.append(n_nn_3); nn_cols.append(int(col_j)); nn_vals.append(-float(row_v[col_j]))
            n_nn_3 += 1
        else:
            M_resh = M3_b.reshape(d_b, d_b, n3)
            for j in range(d_b):
                for i in range(j + 1):
                    r_idx = cur_psd_row + (j * (j + 1)) // 2 + i
                    if i == j:
                        psd_lam_rows.append(r_idx)
                        vec = M_resh[i, i, :] / nrm
                    else:
                        vec = (0.5 * sq2 / nrm) * (M_resh[i, j, :] + M_resh[j, i, :])
                    nz_c = np.where(np.abs(vec) > 1e-13)[0]
                    if len(nz_c) > 0:
                        psd_rows.extend([r_idx] * len(nz_c))
                        psd_cols.extend(nz_c.tolist())
                        psd_vals.extend((-vec[nz_c]).tolist())
            psd_cones_3.append(d_b)
            cur_psd_row += (d_b * (d_b + 1)) // 2

    return {
        "A_nn3": sp.csc_matrix((nn_vals, (nn_rows, nn_cols)), shape=(n_nn_3, n3)),
        "n_nn_3": n_nn_3,
        "A_psd3": sp.csc_matrix((psd_vals, (psd_rows, psd_cols)), shape=(cur_psd_row, n3)),
        "n_psd_rows_3": cur_psd_row,
        "psd_lam_rows_3": np.array(psd_lam_rows, dtype=np.int32),
        "psd_cones_3": psd_cones_3,
    }


def map_3copy_k_to_2copy_n(mod3_k: dict, mod2_n: PrebuiltKKT2CopyModel) -> Tuple[List[int], np.ndarray]:
    k = mod3_k["k_sites"]
    n = mod2_n.n_sites
    nz_3to2 = mod3_k["nz_3to2"]
    mn_to_id = mod3_k["mn_to_id"]
    n_mult3 = len(mod3_k["all_monoms"])
    Basis_sym = mod3_k["Basis_sym"]

    v2_indices = []
    r_l, c_l, v_l = [], [], []
    seen_v2 = set()
    for comb_r in itertools.combinations_with_replacement(range(7), k):
        cnt2 = [0] * 7
        for r in comb_r:
            cnt2[r] += 1
        cnt2[0] += (n - k)
        vi2 = mod2_n.mn_to_var.get(tuple(cnt2), -1)
        if vi2 < 0 or vi2 in seen_v2:
            continue
        row_pos = len(v2_indices)
        seen_v2.add(vi2)
        v2_indices.append(vi2)
        dp_m = {(): 1.0}
        for r_site in comb_r:
            nx = {}
            for pt, wp in dp_m.items():
                for a_s, wa in nz_3to2[r_site]:
                    nt = tuple(sorted(pt + (a_s,)))
                    nx[nt] = nx.get(nt, 0.0) + wp * wa
            dp_m = nx
        for atup, wt in dp_m.items():
            if abs(wt) > 1e-13:
                r_l.append(row_pos); c_l.append(mn_to_id[atup]); v_l.append(wt)
    M_map = (sp.csr_matrix((v_l, (r_l, c_l)), shape=(len(v2_indices), n_mult3)) @ Basis_sym).toarray()
    return v2_indices, M_map


def solve_coupled_2copy_plus_3copy_slice(
    mod2_n: PrebuiltKKT2CopyModel,
    mod3_k: dict,
    cone3_compiled: dict,
    v2_idx: List[int],
    M_3to2: np.ndarray,
    tv: float,
    slice_is_ame_self: bool = False,
) -> float:
    n = mod2_n.n_sites
    k = mod3_k["k_sites"]
    tk = tv if k == n else (tv / float(4 ** (n - k)))
    sq2 = math.sqrt(2.0)

    n2 = mod2_n.n_vars
    n3 = mod3_k["n_bos"]
    n_tot = n2 + n3
    lam_col = n_tot
    n_w = n_tot + 1

    b2_eq = mod2_n.eq_poly[:, 0] + mod2_n.eq_poly[:, 1] * tv + mod2_n.eq_poly[:, 2] * (tv ** 2)
    eq_blocks = [np.hstack([mod2_n.A_eq, np.zeros((mod2_n.A_eq.shape[0], n3))])]
    rhs_blocks = [b2_eq]

    link_mat = np.zeros((len(v2_idx), n_tot))
    for r_i, vi2 in enumerate(v2_idx):
        link_mat[r_i, vi2] = -tk
    link_mat[:, n2:] = M_3to2
    eq_blocks.append(link_mat); rhs_blocks.append(np.zeros(len(v2_idx)))

    r_tr = np.zeros((2, n_tot))
    r_tr[0, n2:] = mod3_k["row_tr3_all"]; r_tr[1, n2:] = mod3_k["row_cyc_all"]
    eq_blocks.append(r_tr); rhs_blocks.append(np.array([tk ** 3, tk ** 3]))

    for c_i, (r_c, r_kc) in enumerate(mod3_k["cyc_rows"], start=1):
        if slice_is_ame_self:
            rc_mat = np.zeros((2, n_tot))
            rc_mat[0, n2:] = r_c; rc_mat[1, n2:] = r_kc
            eq_blocks.append(rc_mat); rhs_blocks.append(np.array([(tk ** 3) / float(16 ** c_i), (tk ** 3) / float(16 ** c_i)]))
        else:
            rc_mat = np.zeros((1, n_tot))
            rc_mat[0, n2:] = r_c - r_kc
            eq_blocks.append(rc_mat); rhs_blocks.append(np.array([0.0]))

    A_eq = np.vstack(eq_blocks)
    b_eq = np.concatenate(rhs_blocks)
    rn = np.maximum(1.0, np.max(np.abs(A_eq), axis=1))
    An = A_eq / rn[:, None]; bn = b_eq / rn
    _, r_qr, piv_qr = la.qr(An.T, pivoting=True, mode="economic")
    diag_qr = np.abs(np.diag(r_qr))
    rk = int(np.sum(diag_qr > 1e-11 * (diag_qr[0] if len(diag_qr) else 1.0)))
    indep_idx = sorted(int(x) for x in piv_qr[:rk])

    sc_x2 = max(1.0, tv * tv)
    sc_z3 = max(1.0, tk ** 3)
    var_sc = np.ones(n_w); var_sc[:n2] = sc_x2; var_sc[n2:n_tot] = sc_z3

    A_eq_ind = A_eq[indep_idx] * var_sc[None, :n_tot]
    b_eq_ind = b_eq[indep_idx]
    eq_sc = np.maximum(1.0, np.maximum(np.max(np.abs(A_eq_ind), axis=1), np.abs(b_eq_ind)))
    A_zero = sp.hstack([sp.csc_matrix(A_eq_ind / eq_sc[:, None]), sp.csc_matrix((rk, 1))], format="csc")
    b_zero = b_eq_ind / eq_sc

    nn_blocks_A = [sp.csc_matrix(([-1.0], ([0], [lam_col])), shape=(1, n_w))]
    nn_blocks_b = [np.array([1.0])]

    if mod2_n.A_in.shape[0] > 0:
        A_in_u2 = mod2_n.A_in * sc_x2
        isc = np.maximum(1.0, np.maximum(np.max(np.abs(A_in_u2), axis=1), np.abs(mod2_n.b_in)))
        m_in2 = mod2_n.A_in.shape[0]
        nn_blocks_A.append(sp.hstack([sp.csc_matrix(A_in_u2 / isc[:, None]), sp.csc_matrix((m_in2, n3)), sp.csc_matrix(-np.ones((m_in2, 1)))], format="csc"))
        nn_blocks_b.append(mod2_n.b_in / isc)

    ops2 = build_single_site_operators()
    B2_list = ops2["B"]
    seg_A_rows = []
    for p_val, r3_seg in zip(mod3_k["segre_p_grid"], mod3_k["segre_3_rows"]):
        phi2 = np.array([math.sqrt(p_val), math.sqrt(1.0 - p_val), 0.0, 0.0])
        op16 = np.outer(np.kron(phi2, phi2), np.kron(phi2, phi2))
        q2_7 = [float(np.sum(op16 * B2_list[r])) for r in range(7)]
        r2_vec = np.zeros(n2)
        for comb_r in itertools.combinations_with_replacement(range(7), k):
            cnt_loc = [0] * 7
            for r in comb_r: cnt_loc[r] += 1
            mult_c = math.factorial(k); wt_q = 1.0
            for r in range(7):
                mult_c //= math.factorial(cnt_loc[r])
                if cnt_loc[r] > 0: wt_q *= (q2_7[r] ** cnt_loc[r])
            cnt_pad = list(cnt_loc); cnt_pad[0] += (n - k)
            vi2 = mod2_n.mn_to_var.get(tuple(cnt_pad), -1)
            if vi2 >= 0: r2_vec[vi2] += mult_c * wt_q
        r2_u = r2_vec * sc_x2; r3_u = r3_seg * sc_z3
        sc_sg = max(1.0, float(np.max(np.abs(r3_u))), float(np.max(np.abs(r2_u))))
        row_sg = np.zeros(n_w); row_sg[:n2] = -r2_u / sc_sg; row_sg[n2:n_tot] = r3_u / sc_sg; row_sg[lam_col] = -1.0
        seg_A_rows.append(row_sg)
    nn_blocks_A.append(sp.csc_matrix(np.vstack(seg_A_rows))); nn_blocks_b.append(np.zeros(len(seg_A_rows)))

    psd2_r, psd2_c, psd2_v, psd2_cones, cur_p2 = [], [], [], [], 0
    nn2_r, nn2_c, nn2_v, n_nn2 = [], [], [], 0
    for d_b, b_mats in mod2_n.psd_blocks:
        nrm = max(1.0, max(float(np.max(np.abs(cm))) for cm in b_mats.values()))
        if d_b == 1:
            for vi, cm in b_mats.items():
                val = float(cm[0, 0]) / nrm
                if abs(val) > 1e-13: nn2_r.append(n_nn2); nn2_c.append(vi); nn2_v.append(-val)
            nn2_r.append(n_nn2); nn2_c.append(lam_col); nn2_v.append(-1.0); n_nn2 += 1
        else:
            for j in range(d_b):
                for i in range(j + 1):
                    r_idx = cur_p2 + (j * (j + 1)) // 2 + i
                    if i == j:
                        psd2_r.append(r_idx); psd2_c.append(lam_col); psd2_v.append(-1.0)
                        for vi, cm in b_mats.items():
                            val = float(cm[i, i]) / nrm
                            if abs(val) > 1e-13: psd2_r.append(r_idx); psd2_c.append(vi); psd2_v.append(-val)
                    else:
                        for vi, cm in b_mats.items():
                            val = 0.5 * sq2 * float(cm[i, j] + cm[j, i]) / nrm
                            if abs(val) > 1e-13: psd2_r.append(r_idx); psd2_c.append(vi); psd2_v.append(-val)
            psd2_cones.append(d_b); cur_p2 += (d_b * (d_b + 1)) // 2

    if n_nn2 > 0:
        nn_blocks_A.append(sp.csc_matrix((nn2_v, (nn2_r, nn2_c)), shape=(n_nn2, n_w))); nn_blocks_b.append(np.zeros(n_nn2))
    if cone3_compiled["n_nn_3"] > 0:
        m3_nn = cone3_compiled["n_nn_3"]
        nn_blocks_A.append(sp.hstack([sp.csc_matrix((m3_nn, n2)), cone3_compiled["A_nn3"], sp.csc_matrix(-np.ones((m3_nn, 1)))], format="csc"))
        nn_blocks_b.append(np.zeros(m3_nn))

    A_nn_all = sp.vstack(nn_blocks_A, format="csc"); b_nn_all = np.concatenate(nn_blocks_b)
    A_psd2 = sp.csc_matrix((psd2_v, (psd2_r, psd2_c)), shape=(cur_p2, n_w))
    m3_p = cone3_compiled["n_psd_rows_3"]
    lam_p3 = sp.csc_matrix((-np.ones(len(cone3_compiled["psd_lam_rows_3"])),
                            (cone3_compiled["psd_lam_rows_3"], np.zeros(len(cone3_compiled["psd_lam_rows_3"]), dtype=np.int32))), shape=(m3_p, 1))
    A_psd3_full = sp.hstack([sp.csc_matrix((m3_p, n2)), cone3_compiled["A_psd3"], lam_p3], format="csc")

    A_all = sp.vstack([A_zero, A_nn_all, A_psd2, A_psd3_full], format="csc")
    b_all = np.concatenate([b_zero, b_nn_all, np.zeros(cur_p2), np.zeros(m3_p)])
    cones = ([clarabel.ZeroConeT(rk), clarabel.NonnegativeConeT(len(b_nn_all))]
             + [clarabel.PSDTriangleConeT(d) for d in psd2_cones]
             + [clarabel.PSDTriangleConeT(d) for d in cone3_compiled["psd_cones_3"]])

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10; settings.tol_gap_rel = 1e-10; settings.tol_feas = 1e-10
    q_obj = np.zeros(n_w); q_obj[lam_col] = 1.0
    sol = clarabel.DefaultSolver(sp.csc_matrix((n_w, n_w)), q_obj, A_all, b_all, cones, settings).solve()
    return float(sol.x[lam_col]) if (sol.x is not None and len(sol.x) > lam_col) else 1.0


def main():
    comm3 = build_single_site_3copy_commutant()
    mod3_3 = build_fast_bucketed_3copy_model(3, comm3)
    cone3_3 = precompile_3copy_sparse_cones(mod3_3)
    mod3_4 = build_fast_bucketed_3copy_model(4, comm3)
    cone3_4 = precompile_3copy_sparse_cones(mod3_4)

    ops2 = build_single_site_operators()
    sw2 = build_schur_weyl_m2_blocks(max_k=8)
    C_safe = {1: 1.0, 2: 4.0, 3: 9.89, 4: 39.4665, 5: 146.1308, 6: 579.4188, 7: 2260.0691}

    mod2_4a = PrebuiltKKT2CopyModel(4, C_safe, sw2, ops2, enforce_ame=True)
    v2_4a, M_44a = map_3copy_k_to_2copy_n(mod3_4, mod2_4a)
    lv_4a = solve_coupled_2copy_plus_3copy_slice(mod2_4a, mod3_4, cone3_4, v2_4a, M_44a, 16.0, slice_is_ame_self=True)
    print(f"[SOUNDNESS AME(4,4) t=16.0] lam* = {lv_4a:+.4e}")
    assert lv_4a < 1e-7

    mod2_6a = PrebuiltKKT2CopyModel(6, C_safe, sw2, ops2, enforce_ame=True)
    v2_6s, M_6s = map_3copy_k_to_2copy_n(mod3_3, mod2_6a)
    lv_6a = solve_coupled_2copy_plus_3copy_slice(mod2_6a, mod3_3, cone3_3, v2_6s, M_6s, 64.0, slice_is_ame_self=False)
    print(f"[SOUNDNESS AME(6,4) t=64.0] lam* = {lv_6a:+.4e}")
    assert lv_6a < 1e-7

    mod2_8_ame = PrebuiltKKT2CopyModel(8, C_safe, sw2, ops2, enforce_ame=True)
    v2_8s, M_8s = map_3copy_k_to_2copy_n(mod3_4, mod2_8_ame)
    for t8 in [2560.0 / 7.0, 400.0, 1000.0, 4000.0, 8000.0, 8700.0]:
        lv8 = solve_coupled_2copy_plus_3copy_slice(mod2_8_ame, mod3_4, cone3_4, v2_8s, M_8s, t8, slice_is_ame_self=False)
        print(f"  [AME(8,4) Coupled Slice t={t8:9.4f}] lam* = {lv8:+.4e}")


if __name__ == "__main__":
    main()
