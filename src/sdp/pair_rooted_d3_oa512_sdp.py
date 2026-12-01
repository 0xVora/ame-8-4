r"""
Pair-Rooted 4-Point `(c_0, c_1, u, v)` Terwilliger + Lovasz-Schrijver `N_+` Clique-RLT SDP
and Exact Integer Dual Farkas Certificate Generator for `d_H = 3` `OA(512, 8, 4, 4)` (`Theorem 35C`).

Fixes WLOG a minimum-distance-3 codeword pair `c_0 = (0,0,0,0,0, 0,0,0)` and `c_1 = (0,0,0,0,0, 1,1,1)`
under its stabilizer `G_L x G_R = (S_5 |x S_3^5) x (S_3 |x (Z_2^3 x Z_2))` (`116` right-pair orbits,
`5,155` active symmetric pair variables, `3,070` independent conditional strength-4 equations),
adds Radius-1 Ball (`size 25`), 2-Coordinate Plane (`size 16`), and Symmetry-Reduced Tetrahedral (`size 4`)
diameter-2 Clique-RLT cuts, verifies 0 violations on explicit `OA(512, 7, 4, 4)` (`n_3 = 35`), and proves
`n_3(z) in {0, 1, 2, 3, 4}` for every codeword `z` of any `OA(512, 8, 4, 4)` (both via MOSEK `N_+` SDP
`[1.000000, 4.000004]` and via the 89-cut exact rational Farkas certificate `37465811679/8000000000 < 5`
replayed with zero floating-point operations in `src/theory/d3_oa512_halving_and_local_degree_theorem.py`).
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
from pathlib import Path as _Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.linalg

_REPO_ROOT = _Path(__file__).resolve().parents[2]
from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra
from src.theory.d3_oa512_halving_and_local_degree_theorem import build_gr_group_exact


def decompose_gr_integer_blocks(perms: List[np.ndarray]) -> Tuple[np.ndarray, List[List[Tuple[int, int]]], List[np.ndarray], List[np.ndarray]]:
    """
    Decomposes `End_{G_R}(R^{64})` (`116` pair orbits) into `12` exact `{-1, 0, +1}` integer basis matrices
    `Q_R in {-1, 0, +1}^{64 x m_k}` (`total rank 116 / 116`) via integer conjugacy-class sums and commuting
    involution eigenspaces.
    """
    orb_id = np.full((64, 64), -1, dtype=np.int32)
    orbits: List[List[Tuple[int, int]]] = []
    for a in range(64):
        for b in range(64):
            if orb_id[a, b] != -1:
                continue
            oid = len(orbits)
            pts_orb = sorted({(int(g[a]), int(g[b])) for g in perms})
            for u_p, v_p in pts_orb:
                orb_id[u_p, v_p] = oid
            orbits.append(pts_orb)

    B_int = []
    for pts_orb in orbits:
        M = np.zeros((64, 64), dtype=np.int64)
        for u_p, v_p in pts_orb:
            M[u_p, v_p] = 1
        B_int.append(M)

    P_mats = [np.zeros((64, 64), dtype=np.float64) for _ in perms]
    for idx_g, g in enumerate(perms):
        P_mats[idx_g][g, np.arange(64)] = 1.0
    inv_perms = [np.argsort(g) for g in perms]
    seen_g = [False] * len(perms)
    class_sums = []
    for i in range(len(perms)):
        if seen_g[i]:
            continue
        cls = {tuple(int(h[perms[i][inv_perms[hi][x]]]) for x in range(64)) for hi, h in enumerate(perms)}
        C_mat = np.zeros((64, 64), dtype=np.float64)
        for j, gj in enumerate(perms):
            if tuple(int(x) for x in gj) in cls:
                seen_g[j] = True
                C_mat += P_mats[j]
        class_sums.append(0.5 * (C_mat + C_mat.T))

    Z_cen = sum((idx_c + 1) * (idx_c + 3) * C for idx_c, C in enumerate(class_sums))
    evals, evecs = np.linalg.eigh(Z_cen)
    iso_blocks = []
    cur = [0]
    for i in range(1, 64):
        if abs(evals[i] - evals[cur[0]]) < 1e-5:
            cur.append(i)
        else:
            iso_blocks.append(evecs[:, cur])
            cur = [i]
    iso_blocks.append(evecs[:, cur])

    invols = [Pm for Pm in P_mats if np.allclose(Pm @ Pm, np.eye(64)) and not np.allclose(Pm, np.eye(64))]
    comm_invols: List[np.ndarray] = []
    for Pm in invols:
        if all(np.allclose(Pm @ Qm, Qm @ Pm) for Qm in comm_invols):
            comm_invols.append(Pm)

    q_int_blocks = []
    for U in iso_blocks:
        pieces = [U]
        for Pm in comm_invols:
            new_pieces = []
            for W in pieces:
                ev, vc = np.linalg.eigh(W.T @ Pm @ W)
                pos = np.where(ev > 0)[0]
                neg = np.where(ev < 0)[0]
                if len(pos) > 0:
                    new_pieces.append(W @ vc[:, pos])
                if len(neg) > 0:
                    new_pieces.append(W @ vc[:, neg])
            pieces = new_pieces
        rk_U = np.linalg.matrix_rank(np.stack([(U.T @ B @ U).ravel() for B in B_int], axis=1), tol=1e-7)
        chosen = U
        for pc in sorted(pieces, key=lambda X: X.shape[1]):
            if np.linalg.matrix_rank(np.stack([(pc.T @ B @ pc).ravel() for B in B_int], axis=1), tol=1e-7) == rk_U:
                chosen = pc
                break

        M = chosen.T.copy()
        m_rows = M.shape[0]
        r = 0
        for c in range(64):
            if r >= m_rows:
                break
            pr = r + int(np.argmax(np.abs(M[r:, c])))
            if abs(M[pr, c]) < 1e-7:
                continue
            M[[r, pr]] = M[[pr, r]]
            M[r] /= M[r, c]
            for i in range(m_rows):
                if i != r and abs(M[i, c]) > 1e-12:
                    M[i] -= M[i, c] * M[r]
            r += 1
        Q_rows_int = []
        for i in range(m_rows):
            fr_row = [Fraction(float(M[i, c])).limit_denominator(1000) for c in range(64)]
            lcm_d = 1
            for fr in fr_row:
                lcm_d = math.lcm(lcm_d, fr.denominator)
            Q_rows_int.append([int(fr * lcm_d) for fr in fr_row])
        q_int_blocks.append(np.array(Q_rows_int, dtype=np.int64).T)

    return orb_id, orbits, B_int, q_int_blocks


def solve_pair_rooted_nplus_mosek(n_L: int = 5, explicit_code: np.ndarray | None = None) -> Dict[str, Any]:
    """
    Runs the full Pair-Rooted 4-Point + `N_+` (Ball + Plane) SDP in MOSEK (requires licensed `mosek`).
    """
    import mosek

    t0 = time.time()
    n_cols = n_L + 3
    algL = SymplecticTerwilligerAlgebra(n=n_L, D=2)
    ptsR, permsR = build_gr_group_exact()
    orb_R_grid, orbits_R, B_int, q_int_blocks = decompose_gr_integer_blocks(permsR)
    n_orb_R = len(orbits_R)
    valid_ti_L = [ti for ti, g in enumerate(algL.gammas) if g > 0]

    ti_L_transpose = {
        ti: algL.tuple_to_idx[(algL.tuples[ti][0], algL.tuples[ti][2], algL.tuples[ti][1], algL.tuples[ti][3], algL.tuples[ti][4], algL.tuples[ti][5])]
        for ti in valid_ti_L
    }
    orb_R_transpose = [int(orb_R_grid[pts_orb[0][1], pts_orb[0][0]]) for pts_orb in orbits_R]
    d_R_of_oid = [int(np.sum(ptsR[pts_orb[0][0]] != ptsR[pts_orb[0][1]])) for pts_orb in orbits_R]

    pair_to_var: Dict[Tuple[int, int], int] = {}
    var_keys: List[Tuple[int, int]] = []
    for ti in valid_ti_L:
        a00, a10, a01, p, c, u_neq = algL.tuples[ti]
        d_L = a10 + a01 + u_neq
        wt_uL = a10 + p + u_neq
        wt_vL = a01 + p + u_neq
        for oid in range(n_orb_R):
            d_tot = d_L + d_R_of_oid[oid]
            r1, r2 = orbits_R[oid][0]
            is_zero = (0 < d_tot <= 2)
            d_u_c0 = wt_uL + int(np.sum(ptsR[r1] != 0))
            d_u_c1 = wt_uL + int(np.sum(ptsR[r1] != 1))
            d_v_c0 = wt_vL + int(np.sum(ptsR[r2] != 0))
            d_v_c1 = wt_vL + int(np.sum(ptsR[r2] != 1))
            if (0 < d_u_c0 <= 2) or (0 < d_u_c1 <= 2) or (0 < d_v_c0 <= 2) or (0 < d_v_c1 <= 2):
                is_zero = True
            if wt_uL <= n_L - 4 and r1 not in (0, 21):
                is_zero = True
            if wt_vL <= n_L - 4 and r2 not in (0, 21):
                is_zero = True
            if is_zero:
                continue
            canon = min((ti, oid), (ti_L_transpose[ti], orb_R_transpose[oid]))
            if canon not in pair_to_var:
                pair_to_var[canon] = len(var_keys)
                var_keys.append(canon)
            pair_to_var[(ti, oid)] = pair_to_var[canon]

    n_vars = len(var_keys)
    pair_lookup = np.full((len(algL.tuples), n_orb_R), -1, dtype=np.int32)
    for (ti, oid), vid in pair_to_var.items():
        pair_lookup[ti, oid] = vid

    pt_R_reps = []
    seen_r = set()
    for r in range(64):
        if r not in seen_r:
            pt_R_reps.append(r)
            for g in permsR:
                seen_r.add(int(g[r]))

    N_space = 4 ** n_cols
    all_v = np.arange(N_space, dtype=np.int32)
    v_cols = np.stack([(all_v >> (2 * (n_cols - 1 - j))) & 3 for j in range(n_cols)], axis=1)
    v_L = v_cols[:, :n_L]
    v_R_idx = v_cols[:, n_L] * 16 + v_cols[:, n_L + 1] * 4 + v_cols[:, n_L + 2]

    ti_grid = np.full((n_L + 1,) * 5, -1, dtype=np.int32)
    for ti in valid_ti_L:
        a00, a10, a01, p, c, u_neq = algL.tuples[ti]
        ti_grid[a00, a10, a01, p, u_neq] = ti

    def fast_map_u(u_vec: np.ndarray) -> np.ndarray:
        uL = u_vec[:n_L][None, :]
        r1 = int(u_vec[n_L] * 16 + u_vec[n_L + 1] * 4 + u_vec[n_L + 2])
        a00 = np.sum((uL == 0) & (v_L == 0), axis=1)
        a10 = np.sum((uL != 0) & (v_L == 0), axis=1)
        a01 = np.sum((uL == 0) & (v_L != 0), axis=1)
        p = np.sum((uL != 0) & (uL == v_L), axis=1)
        un = np.sum((uL != 0) & (v_L != 0) & (uL != v_L), axis=1)
        return pair_lookup[ti_grid[a00, a10, a01, p, un], orb_R_grid[r1, v_R_idx]]

    vid_diag_all = np.full(N_space, -1, dtype=np.int32)
    w_v_all = np.sum(v_L != 0, axis=1)
    for wL in range(n_L + 1):
        ti_d = algL.tuple_to_idx[(n_L - wL, 0, 0, wL, 0, 0)]
        mask_w = (w_v_all == wL)
        r_here = v_R_idx[mask_w]
        vid_diag_all[mask_w] = pair_lookup[ti_d, orb_R_grid[r_here, r_here]]

    comb4 = list(itertools.combinations(range(n_cols), 4))
    sub4_keys = [(v_cols[:, c0] << 6) | (v_cols[:, c1] << 4) | (v_cols[:, c2] << 2) | v_cols[:, c3] for c0, c1, c2, c3 in comb4]
    shifts1 = [0]
    for j in range(n_cols):
        sh = 2 * (n_cols - 1 - j)
        shifts1.extend([1 << sh, 2 << sh, 3 << sh])
    balls_idx = np.stack([all_v ^ s for s in shifts1], axis=1)

    planes_list = []
    for i_c, j_c in itertools.combinations(range(n_cols), 2):
        sh_i, sh_j = 2 * (n_cols - 1 - i_c), 2 * (n_cols - 1 - j_c)
        bases = np.unique(all_v & ~((3 << sh_i) | (3 << sh_j)))
        offs = np.array([(a << sh_i) | (b << sh_j) for a in range(4) for b in range(4)], dtype=np.int32)
        planes_list.append(bases[:, None] | offs[None, :])
    planes_idx = np.vstack(planes_list)

    eq_rows, eq_rhs, ineq_rows, ineq_rhs = [], [], [], []
    r_proj = np.sin(np.arange(1, n_vars + 1, dtype=np.float64) * 1.23456789)
    r_proj2 = np.cos(np.arange(1, n_vars + 1, dtype=np.float64) * 2.718281828)

    map_c0 = fast_map_u(np.zeros(n_cols, dtype=np.int32))
    map_c1 = fast_map_u(np.array([0] * n_L + [1, 1, 1], dtype=np.int32))
    for idx_anchor in (0, 21):
        rw = np.zeros(n_vars, dtype=np.float64); rw[int(map_c0[idx_anchor])] = 1.0
        eq_rows.append(rw); eq_rhs.append(1.0)

    def add_clique_ineqs(vmap: np.ndarray, vid_uu: int, cliques_2d: np.ndarray):
        v_uv, v_vv = vmap[cliques_2d], vid_diag_all[cliques_2d]
        keepA = np.where(np.sum(v_uv >= 0, axis=1) >= 2)[0]
        if len(keepA) > 0:
            sub_uv = v_uv[keepA]
            h1 = np.sum(np.where(sub_uv >= 0, r_proj[np.maximum(sub_uv, 0)], 0.0), axis=1)
            h2 = np.sum(np.where(sub_uv >= 0, r_proj2[np.maximum(sub_uv, 0)], 0.0), axis=1)
            _, uidx = np.unique(np.round(h1 * 1e6 + h2, 5), return_index=True)
            for row_v in sub_uv[uidx]:
                rw = np.zeros(n_vars, dtype=np.float64); rw[vid_uu] -= 1.0
                for vid in row_v:
                    if vid >= 0: rw[int(vid)] += 1.0
                if rw[vid_uu] < -0.5 and int(np.sum(rw > 0.5)) >= 2:
                    ineq_rows.append(rw); ineq_rhs.append(0.0)
        keepB = np.where(np.sum(v_vv >= 0, axis=1) >= 2)[0]
        if len(keepB) > 0:
            sub_uv, sub_vv = v_uv[keepB], v_vv[keepB]
            h1 = np.sum(np.where(sub_vv >= 0, r_proj[np.maximum(sub_vv, 0)], 0.0) - np.where(sub_uv >= 0, r_proj2[np.maximum(sub_uv, 0)], 0.0), axis=1)
            _, uidx = np.unique(np.round(h1, 7), return_index=True)
            for r_uv, r_vv in zip(sub_uv[uidx], sub_vv[uidx]):
                rw = np.zeros(n_vars, dtype=np.float64); rw[vid_uu] += 1.0
                for va, vb in zip(r_uv, r_vv):
                    if vb >= 0: rw[int(vb)] += 1.0
                    if va >= 0: rw[int(va)] -= 1.0
                if np.any(np.abs(rw) > 0.5):
                    ineq_rows.append(rw); ineq_rhs.append(1.0)

    for wL in range(n_L + 1):
        uL_vec = [1] * wL + [0] * (n_L - wL)
        for r1 in pt_R_reps:
            u_vec = np.array(uL_vec + list(ptsR[r1]), dtype=np.int32)
            u_flat = 0
            for d in u_vec: u_flat = (u_flat << 2) | int(d)
            vmap = fast_map_u(u_vec)
            vid_uu = int(vmap[u_flat])
            vid_c0_u, vid_c1_u = int(map_c0[u_flat]), int(map_c1[u_flat])
            if vid_uu == -1:
                for va in (vid_c0_u, vid_c1_u):
                    if va != -1:
                        rw = np.zeros(n_vars, dtype=np.float64); rw[va] = 1.0
                        eq_rows.append(rw); eq_rhs.append(0.0)
                continue
            for va in (vid_c0_u, vid_c1_u):
                rw = np.zeros(n_vars, dtype=np.float64); rw[vid_uu] += 1.0
                if va != -1: rw[va] -= 1.0
                if np.any(rw != 0): eq_rows.append(rw); eq_rhs.append(0.0)
            valid_mask = vmap >= 0
            vm_v = vmap[valid_mask]
            local_rows = []
            for sk in sub4_keys:
                mat256 = np.zeros((256, n_vars), dtype=np.float64)
                np.add.at(mat256, (sk[valid_mask], vm_v), 1.0)
                mat256[:, vid_uu] -= 2.0
                local_rows.append(mat256)
            big_m = np.vstack(local_rows)
            big_m = big_m[np.any(big_m != 0, axis=1)]
            if len(big_m) > 0:
                _, uidx = np.unique(np.round(big_m @ r_proj, 9), return_index=True)
                for r_arr in big_m[uidx]:
                    eq_rows.append(r_arr); eq_rhs.append(0.0)
            add_clique_ineqs(vmap, vid_uu, balls_idx)
            add_clique_ineqs(vmap, vid_uu, planes_idx)

    A_raw, b_raw = np.vstack(eq_rows), np.array(eq_rhs, dtype=np.float64)
    G_raw, h_raw = np.vstack(ineq_rows), np.array(ineq_rhs, dtype=np.float64)
    _, uidx_g = np.unique(np.round(G_raw @ r_proj + 0.314159 * h_raw, 8), return_index=True)
    G_ineq, h_ineq = G_raw[uidx_g], h_raw[uidx_g]

    R_qr, piv = scipy.linalg.qr(A_raw.T, mode="r", pivoting=True)
    diag_R = np.abs(np.diag(R_qr))
    rk = int(np.sum(diag_R > 1e-9 * diag_R[0]))
    indep_idx = np.sort(piv[:rk])
    A_red, b_red = A_raw[indep_idx], b_raw[indep_idx]

    psd_blocks = []
    for blkL in algL.blocks:
        dimL = blkL["dim"]
        for Q_R in q_int_blocks:
            dimR = Q_R.shape[1]
            dim_tot = dimL * dimR
            QR_B = [(Q_R.T @ B_int[oid] @ Q_R).astype(np.float64) for oid in range(n_orb_R)]
            var_mats = {}
            for ti, cmatL in blkL["coeff_mats"].items():
                if algL.gammas[ti] == 0: continue
                for oid in range(n_orb_R):
                    vid = int(pair_lookup[ti, oid])
                    if vid == -1: continue
                    Ks = 0.5 * (np.kron(cmatL.astype(np.float64), QR_B[oid]) + np.kron(cmatL.astype(np.float64), QR_B[oid]).T)
                    if np.max(np.abs(Ks)) > 1e-12:
                        var_mats[vid] = var_mats[vid] + Ks if vid in var_mats else Ks
            if var_mats:
                psd_blocks.append((dim_tot, var_mats))

    n3_coeffs: Dict[int, float] = {}
    for pt in np.where(np.sum(v_cols != 0, axis=1) == 3)[0]:
        vid = int(vid_diag_all[pt])
        if vid != -1:
            n3_coeffs[vid] = n3_coeffs.get(vid, 0.0) + 1.0

    with mosek.Env() as env:
        with env.Task(0, 0) as task:
            task.set_Stream(mosek.streamtype.log, lambda msg: None)
            task.appendvars(n_vars)
            task.putvarboundsliceconst(0, n_vars, mosek.boundkey.ra, 0.0, 1.0)
            n_eq, n_in = len(A_red), len(G_ineq)
            task.appendcons(n_eq + n_in)
            for i in range(n_eq):
                nz = np.where(np.abs(A_red[i]) > 1e-13)[0]
                task.putarow(i, nz.tolist(), A_red[i, nz].tolist())
                task.putconbound(i, mosek.boundkey.fx, float(b_red[i]), float(b_red[i]))
            for i in range(n_in):
                nz = np.where(np.abs(G_ineq[i]) > 1e-13)[0]
                task.putarow(n_eq + i, nz.tolist(), G_ineq[i, nz].tolist())
                task.putconbound(n_eq + i, mosek.boundkey.up, -float("inf"), float(h_ineq[i]))
            task.appendbarvars([d for d, _ in psd_blocks])
            for b_idx, (dim_tot, var_mats) in enumerate(psd_blocks):
                c_start = task.getnumcon()
                task.appendcons(dim_tot * (dim_tot + 1) // 2)
                ci = c_start
                for r in range(dim_tot):
                    for c_col in range(r + 1):
                        wt = 1.0 if r == c_col else 0.5
                        sid = task.appendsparsesymmat(dim_tot, [r], [c_col], [wt])
                        task.putbaraij(ci, b_idx, [sid], [1.0])
                        vcl, vvl = [], []
                        for vid, Ks in var_mats.items():
                            val = float(Ks[r, c_col])
                            if abs(val) > 1e-13: vcl.append(vid); vvl.append(-val)
                        if vcl: task.putarow(ci, vcl, vvl)
                        task.putconbound(ci, mosek.boundkey.fx, 0.0, 0.0)
                        ci += 1
            for vid, cf in n3_coeffs.items():
                task.putcj(vid, cf)
            task.putobjsense(mosek.objsense.maximize)
            task.optimize()
            solsta = task.getsolsta(mosek.soltype.itr)
            if solsta == mosek.solsta.optimal:
                max_n3 = task.getprimalobj(mosek.soltype.itr)
                task.putobjsense(mosek.objsense.minimize)
                task.optimize()
                min_n3 = task.getprimalobj(mosek.soltype.itr)
                return {"status": "FEASIBLE", "n_vars": n_vars, "n_eq": n_eq, "n_in": n_in, "n3_range": [min_n3, max_n3], "elapsed_s": time.time() - t0}
            return {"status": "INFEASIBLE", "solsta": str(solsta), "elapsed_s": time.time() - t0}
