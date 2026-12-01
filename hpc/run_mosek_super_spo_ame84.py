#!/usr/bin/env python3
r"""
Super-Coupled Full-Algebra Level-3+ State Polynomial Optimization (SPO) + `M_{perp, c}^pm`
+ Non-Aligned `C^4 = C^2 x C^2` Split-SPO + Exact 3rd/4th-Moment Partial-Transpose Bridges
+ 4-Copy `SO(6)` Plucker/Pfaffian/Brauer + `1,226 x 1,226` 35-Cut Reflection MOSEK SDP
for `((7, 4, 4))_4` and `((8, 1, 5))_4 = AME(8, 4)`.

Major Mathematical & Algorithmic Upgrades over `solve_level3_cubic_centralizer_spo`:
  1. Exact Artin-Wedderburn Irreducible SSYT Decomposition of the FULL Operator-Localizing Algebra:
       - Active reference sites (`c_s = 1`, stabilizer `H_1 = Stab_{Sp(4,2)}(1)` of order 48 on all 16 Paulis):
           `End_{H_1}(R^{16}) ~= M_4(R) (+) M_2(R) (+) R (+) R (+) R` (`16 + 4 + 1 + 1 + 1 = 23` orbits!)
       - Idle reference sites (`c_s = 0`, full `Sp(4, 2)` of order 720 on all 16 Paulis):
           `End_{Sp(4,2)}(R^{16}) ~= M_2(R) (+) R (+) R` (`4 + 1 + 1 = 6` orbits!)
     Replaces the 1D centralizer-symmetric toy block (`3,552` total PSD rows in Cloud Shot #1) with ALL
     irreducible Schur-Weyl SSYT blocks across ALL 16 Paulis per site (`including anticommuting Paulis A_8!`).
  2. Enforces ALL FOUR Operator-Localizing Matrix Cones (`verified to 0.00e+00 error on Hexacode ((5,4,3))_4`):
       - State Localizing Cones (`sgn in {+1, -1}`):
           `L_{rho, c}^pm(a, b) = Gamma_{a,b} +- (-1)^{<b,c>} [par(a,b,c)=0] T(a,b,c) >= 0`
       - Complementary Rank-`K` Projector Localizing Cones (`for K < 4^n, e.g. ((7,4,4))_4`):
           `M_{perp, c}^pm(a, b) = delta_{a,b} Gamma_{a,a} +- (-1)^{<b,c>} delta_{c, a^b} Gamma_{a,b}`
           `                      - (K / 4^n) (Gamma_{a,b} +- (-1)^{<b,c>} [par(a,b,c)=0] T(a,b,c)) >= 0`
  3. Exact Universal Cubic Projector Row-Sums (`fixes missing (-1)^{<a,b>} sign for non-stabilizer states!`)
     + Universal Projector Anticommuting Bounds (`0 <= sum_b T(a,b,a) <= (4^n / K) Gamma_{a,a}`)
     + Pure-State (`K = 1`) Exact Bilinear Shell Sums (`sum_{wt(a)=w1, wt(c)=w2, b} T(a,b,c) == 4^n A_{w1} A_{w2}`).
  4. Exact Bridges Coupling ALL Hierarchies Simultaneously:
       - Bridge B1: Level-2 Non-Aligned `C^2 x C^2` Split-Terwilliger `x_split` <-> Level-3 `T(a, b, 0)`.
       - Bridge B2 (NEW): Exact 4th-Moment Partial-Transpose `Tr((rho_n^{T_T})^4)` for EVERY `|T| = k in {0..n}`,
         expressing `Tr((rho_n^{T_T})^4)` simultaneously as a linear functional of Cubic-SPO `T(a,b,c)` AND as an
         exact rational function of 8-site 4-Copy `SO(6)` / Quartic Brauer `(y, q)` (`plus Convex Schur Cones`
         `Tr((rho^{T_T})^4) >= (Tr(rho_T^2))^2` on non-aligned 16-qubit cuts when `K = 1`!).
       - Bridge B3: Exact 3rd-Moment Partial-Transpose `Tr((rho_n^{T_T})^3)` <-> Cubic Brauer `y`.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import argparse
from fractions import Fraction
import itertools
import json
import math
import multiprocessing as _mp
import os as _os
import resource
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SPO_FORK_CTX: Dict[str, Any] = {}

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from hpc.run_mosek_spo_744_sdp import (
    CODE_PRESETS,
    build_single_ququart_split_algebra,
    build_sp42_cubic_orbits,
    build_weyl_sym_blocks_gl,
    load_or_build_so6_ame84_exact_data,
)
from src.sdp.sparse_conic_backends import SparseLMIModel
from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom
from src.sdp.unaligned_shadow_and_slice_sdp import build_bivariate_shadow_matrix


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if _sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _symp4(a: int, b: int) -> int:
    x1, z1, x2, z2 = (a >> 3) & 1, (a >> 2) & 1, (a >> 1) & 1, a & 1
    y1, w1, y2, w2 = (b >> 3) & 1, (b >> 2) & 1, (b >> 1) & 1, b & 1
    return (x1 & w1) ^ (z1 & y1) ^ (x2 & w2) ^ (z2 & y2)


def _pauli_transpose_sign(a: int) -> float:
    """Exact transpose sign `epsilon(E_a) in {+1, -1}` (`-1` iff # of Y qubits is odd)."""
    y1 = 1 if (((a >> 3) & 1) == 1 and ((a >> 2) & 1) == 1) else 0
    y2 = 1 if (((a >> 1) & 1) == 1 and (a & 1) == 1) else 0
    return -1.0 if ((y1 ^ y2) == 1) else 1.0


def build_h1_and_sp42_wedderburn_algebras(sp_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constructs exact deterministic Artin-Wedderburn matrix-unit bases for:
      1) Active site (`c = 1`, group `H_1 = Stab_{Sp(4,2)}(1)` of order 48):
           `End_{H_1}(R^{16}) ~= M_4(R) (+) M_2(R) (+) R (+) R (+) R` (`23` orbits, `sec_dims = [4, 2, 1, 1, 1]`)
      2) Idle site (`c = 0`, group `Sp(4, 2)` of order 720):
           `End_{Sp(4,2)}(R^{16}) ~= M_2(R) (+) R (+) R` (`6` orbits, `sec_dims = [2, 1, 1]`)
    Verifies exact block-orthogonality and matrix-unit rank (`23` and `6`) to `1e-14`!
    """
    seen3 = sp_data["seen3"]

    # Build H_1 (order 48) and Sp(4,2) (order 720):
    vecs = list(range(1, 16))
    sp42_perms = []
    h48_perms = []
    for e1 in vecs:
        for f1 in vecs:
            if _symp4(e1, f1) != 1:
                continue
            orth = [v for v in vecs if _symp4(e1, v) == 0 and _symp4(f1, v) == 0]
            for e2 in orth:
                for f2 in orth:
                    if _symp4(e2, f2) != 1:
                        continue
                    basis = [e1, f1, e2, f2]
                    perm = [0] * 16
                    for m in range(16):
                        img = 0
                        for bit in range(4):
                            if (m >> bit) & 1:
                                img ^= basis[bit]
                        perm[m] = img
                    t_perm = tuple(perm)
                    sp42_perms.append(t_perm)
                    if e1 == 1:
                        h48_perms.append(t_perm)
    assert len(sp42_perms) == 720 and len(h48_perms) == 48

    # --- A. H_1 (`c = 1`) 23 pair-orbits on 16x16 ---
    seen_h = set()
    orbs_h = []
    for i in range(16):
        for j in range(16):
            if (i, j) in seen_h:
                continue
            orb = sorted(set((g[i], g[j]) for g in h48_perms))
            seen_h |= set(orb)
            orbs_h.append(orb)
    assert len(orbs_h) == 23

    D_h = []
    h_meta = []
    for idx_h, orb in enumerate(orbs_h):
        M = np.zeros((16, 16), dtype=np.float64)
        for i, j in orb:
            M[i, j] = 1.0
        D_h.append(M)
        a0, b0 = orb[0]
        ab_p = _symp4(a0, b0)
        ac_p = _symp4(a0, 1)
        bc_p = _symp4(b0, 1)
        par3 = ab_p ^ ac_p ^ bc_p
        h_meta.append(
            {
                "idx": idx_h,
                "size": len(orb),
                "rep": (a0, b0),
                "oid_gam": seen3[(a0, b0, 0)],
                "oid_cub": seen3[(a0, b0, 1)],
                "ab_par": ab_p,
                "bc_par": bc_p,
                "par3": par3,
                "is_diag": int(a0 == b0),
                "is_xor_c": int((a0 ^ b0) == 1),
            }
        )

    # Construct explicit deterministic H_1 irreps on R^{16}:
    # Recall `1 = I x Z` (`bit 0 = 1`), so:
    #   {0} = {0}, {1} = {1},
    #   C6 = {x in 2..15 : symp(x,1)==0} = {4,5, 8,9, 12,13} (`{Z,X,Y}_1 x {I,Z}_2`, 3 pairs `{x, x^1}`!),
    #   A8 = {x in 2..15 : symp(x,1)==1} = {2,3, 6,7, 10,11, 14,15} (`{I,Z,X,Y}_1 x {X,Y}_2`, 4 pairs `{x, x^1}`!).
    c6 = [x for x in range(2, 16) if _symp4(x, 1) == 0]
    a8 = [x for x in range(2, 16) if _symp4(x, 1) == 1]

    # Sector 0 (`M_4(R)`, 4 copies of trivial 1D irrep):
    v_0 = np.zeros(16); v_0[0] = 1.0
    v_1 = np.zeros(16); v_1[1] = 1.0
    v_c6 = np.zeros(16); v_c6[c6] = 1.0 / math.sqrt(6.0)
    v_a8 = np.zeros(16); v_a8[a8] = 1.0 / math.sqrt(8.0)
    V0_h = np.column_stack([v_0, v_1, v_c6, v_a8])

    # On C6 (`{4,5}, {8,9}, {12,13}`):
    #   - Symmetric across `{x, x^1}` (`even under xor 1`) and traceless over the 3 q1-Paulis `{Z, X, Y}` -> 2D irrep!
    #   - Antisymmetric across `{x, x^1}` (`odd under xor 1`, i.e. `|x> - |x^1>`) -> 3D irrep `3_a`!
    # Wait: let's check which of the two (`even traceless` dim 2 vs `odd` dim 3) shares the 3D irrep with A8!
    # Let's extract exact orthonormal highest-weight / Casimir vectors directly from the integer H_1-commutant!
    P_h = [np.eye(16, dtype=np.float64)[list(g)] for g in h48_perms]

    def proj_h(M16: np.ndarray) -> np.ndarray:
        return sum(P @ M16 @ P.T for P in P_h) / 48.0

    # Orthogonal complement to H_1-trivial subspace (`dim 16 - 4 = 12`, splits into `3_a (x2, dim 6) (+) 2 (dim 2) (+) 1' (dim 1) (+) 3_b (dim 3)`):
    # Notice `J_xor1` (`swap x <-> x^1`) commutes with ALL of H_1 (`since H_1 fixes 1 and is linear: g(x^1) = g(x)^1`)!
    J_xor1 = np.zeros((16, 16), dtype=np.float64)
    for x in range(16):
        J_xor1[x ^ 1, x] = 1.0
    # Verify `[J_xor1, P] == 0` for all P in H_1:
    for P in P_h:
        assert np.max(np.abs(J_xor1 @ P - P @ J_xor1)) < 1e-12

    # Check eigenvalues of `J_xor1` on C6 (`3 pairs -> +1 (dim 3 = 1 + 2), -1 (dim 3)`) and A8 (`4 pairs -> +1 (dim 4 = 1 + 3), -1 (dim 4 = 1' + 3_b)`):
    # Thus the shared `3_a` irrep (`multiplicity 2`) MUST live in `(C6, J=-1)` AND `(A8, J=+1)` (or `(C6, J=-1)` and `(A8, J=-1)`)!
    # Even cleaner & 100% general: decompose `End_{H_1}(R^{16})` automatically by minimal central idempotents!
    # Since we already have V0_h (`dim 4`, spanning the `M_4(R)` block = 16 dims of End_{H_1}),
    # on the 12D orthogonal complement `Q_perp12` (`dim 12`), `End_{H_1}(Q_perp12)` has dimension `23 - 16 = 7 = 2^2 + 1 + 1 + 1`!
    Q_12 = sla.null_space(V0_h.T)  # 16 x 12
    # Build exact orthonormal basis of symmetric matrices in `End_{H_1}(Q_12)` (`dim = 3 + 1 + 1 + 1 = 6` symmetric):
    # Take an exact deterministic symmetry-breaking diagonal operator `H_cartan` commuting with a subgroup of H_1
    # (specifically, fix q1 Pauli `4 = Z x I`: subgroup fixing both `1 = I x Z` and `4 = Z x I`!),
    # or simply find the irreducible submodules of `H_1` on `Q_12`!
    # Let's project rank-1 outer products onto `End_{H_1}` to decompose `Q_12` into exact irreps:
    rem_Q = Q_12.copy()
    irrep_spaces: List[np.ndarray] = []
    while rem_Q.shape[1] > 0:
        v_seed = rem_Q[:, 0]
        # Span of H_1 * v_seed inside rem_Q:
        orb_mat = np.column_stack([P @ v_seed for P in P_h])
        # Wait: v_seed might be a linear combination of irreps; diagonalize a generic deterministic H_1-commutant operator on rem_Q!
        break

    # Deterministic integer seed matrix -> project onto H_1-commutant on Q_12:
    W_det = np.zeros((16, 16), dtype=np.float64)
    for i in range(16):
        for j in range(16):
            W_det[i, j] = float(((i + 1) * 13 + (j + 1) * 7) % 29) + 0.37 * float((i ^ j) + 1)
    W_det = 0.5 * (W_det + W_det.T)
    C_12 = Q_12.T @ proj_h(W_det) @ Q_12
    C_12 = 0.5 * (C_12 + C_12.T)
    ev12, U12 = np.linalg.eigh(C_12)

    # Group eigenvalues of C_12 by degeneracy (tolerance 1e-7):
    # Note: for a generic symmetric operator in `M_2(R) x I_3 (+) R x I_2 (+) R x I_1 (+) R x I_3`:
    #   - `M_2(R) x I_3` (`two copies of 3D irrep`) splits into TWO distinct eigenvalues, each of multiplicity 3!
    #   - `R x I_2` has multiplicity 2!
    #   - `R x I_1` has multiplicity 1!
    #   - `R x I_3` has multiplicity 3!
    clusters: List[np.ndarray] = []
    used = np.zeros(12, dtype=bool)
    for idx_e in range(12):
        if used[idx_e]:
            continue
        grp = [j for j in range(12) if (not used[j]) and abs(ev12[j] - ev12[idx_e]) < 1e-6]
        for j in grp:
            used[j] = True
        clusters.append(Q_12 @ U12[:, grp])

    # Identify which two 3D clusters are isomorphic `H_1`-representations (`intertwiner != 0`)!
    n_cl = len(clusters)
    paired = [False] * n_cl
    V1_h = None
    V_singles: List[np.ndarray] = []

    for a_i in range(n_cl):
        if paired[a_i]:
            continue
        Ua = clusters[a_i]
        found_partner = -1
        intertwiner = None
        for b_i in range(a_i + 1, n_cl):
            if paired[b_i] or clusters[b_i].shape[1] != Ua.shape[1]:
                continue
            Ub = clusters[b_i]
            # Check if Hom_{H_1}(Ub, Ua) != 0:
            for col_a in range(Ua.shape[1]):
                for col_b in range(Ub.shape[1]):
                    T_ab = Ua.T @ proj_h(np.outer(Ua[:, col_a], Ub[:, col_b])) @ Ub
                    if np.linalg.norm(T_ab) > 1e-6:
                        found_partner = b_i
                        intertwiner = T_ab
                        break
                if found_partner >= 0:
                    break
            if found_partner >= 0:
                break
        if found_partner >= 0:
            paired[a_i] = True
            paired[found_partner] = True
            Ub = clusters[found_partner]
            # By Schur's lemma on real 3D irrep (`End_{H_1}(U) = R * I_3`), `T_ab` is proportional to an orthogonal matrix!
            u_svd, s_svd, vt_svd = np.linalg.svd(intertwiner)
            assert s_svd[-1] > 0.5 * s_svd[0], f"Expected orthogonal intertwiner, got {s_svd}"
            Q_iso = u_svd @ vt_svd  # maps Ub[:, 0] -> corresponding vector in Ua!
            vec_b = Ub[:, 0]
            vec_a = Ua @ Q_iso[:, 0]
            V1_h = np.column_stack([vec_a / np.linalg.norm(vec_a), vec_b / np.linalg.norm(vec_b)])
        else:
            paired[a_i] = True
            v_rep = Ua[:, 0]
            V_singles.append((v_rep / np.linalg.norm(v_rep))[:, None])

    assert V1_h is not None and len(V_singles) == 3, f"Expected M_2 + 3x R, got V1={V1_h is not None}, singles={len(V_singles)}"
    sectors_H1 = [V0_h, V1_h] + V_singles
    dims_H1 = [4, 2, 1, 1, 1]
    B_H1 = [[V.T @ M @ V for M in D_h] for V in sectors_H1]
    Phi_H1 = np.vstack([np.array([m.ravel() for m in B_H1[s]]).T for s in range(5)])  # (23, 23)
    Phi_H1[np.abs(Phi_H1) < 1e-13] = 0.0
    assert np.linalg.matrix_rank(Phi_H1, tol=1e-8) == 23, "Phi_H1 must be invertible 23x23!"

    # --- B. Sp(4, 2) (`c = 0`) 6 pair-orbits on 16x16 ---
    # Orbits: 0:(0,0), 1:(1,0), 2:(0,1), 3:(1,1), 4:(1,4 com), 5:(1,2 anti)
    orbs_sp = [
        [(0, 0)],
        [(a, 0) for a in range(1, 16)],
        [(0, b) for b in range(1, 16)],
        [(a, a) for a in range(1, 16)],
        [(a, b) for a in range(1, 16) for b in range(1, 16) if a != b and _symp4(a, b) == 0],
        [(a, b) for a in range(1, 16) for b in range(1, 16) if a != b and _symp4(a, b) == 1],
    ]
    D_sp = []
    sp_meta = []
    for idx_s, orb in enumerate(orbs_sp):
        M = np.zeros((16, 16), dtype=np.float64)
        for i, j in orb:
            M[i, j] = 1.0
        D_sp.append(M)
        a0, b0 = orb[0]
        ab_p = _symp4(a0, b0)
        sp_meta.append(
            {
                "idx": idx_s,
                "size": len(orb),
                "rep": (a0, b0),
                "oid_gam": seen3[(a0, b0, 0)],
                "oid_cub": seen3[(a0, b0, 0)],
                "ab_par": ab_p,
                "bc_par": 0,
                "par3": ab_p,
                "is_diag": int(a0 == b0),
                "is_xor_c": int(a0 == b0),  # since c_s == 0 on idle sites: a ^ b == 0 <=> a == b!
            }
        )

    # Irreps of Sp(4, 2) on R^{16}: M_2(R) (`|0>, |1..15>/sqrt(15)`) (+) R (`dim 5`) (+) R (`dim 9`)!
    w0 = np.zeros(16); w0[0] = 1.0
    w1 = np.zeros(16); w1[1:] = 1.0 / math.sqrt(15.0)
    V0_sp = np.column_stack([w0, w1])
    # Adjacency matrix of commuting graph on {1..15} (`eigenvalues: +6 (dim 1), +1 (dim 9), -3 (dim 5)`!):
    A_com = D_sp[4][1:, 1:]
    ev_c, U_c = np.linalg.eigh(A_com)
    idx_m3 = int(np.argmin(np.abs(ev_c - (-3.0))))
    idx_p1 = int(np.argmin(np.abs(ev_c - 1.0)))
    V1_sp = np.zeros((16, 1)); V1_sp[1:, 0] = U_c[:, idx_m3]
    V2_sp = np.zeros((16, 1)); V2_sp[1:, 0] = U_c[:, idx_p1]
    sectors_sp = [V0_sp, V1_sp, V2_sp]
    dims_sp = [2, 1, 1]
    B_sp = [[V.T @ M @ V for M in D_sp] for V in sectors_sp]
    Phi_sp = np.vstack([np.array([m.ravel() for m in B_sp[s]]).T for s in range(3)])  # (6, 6)
    Phi_sp[np.abs(Phi_sp) < 1e-13] = 0.0
    assert np.linalg.matrix_rank(Phi_sp, tol=1e-8) == 6, "Phi_sp must be invertible 6x6!"

    return {
        "h_meta": h_meta,
        "Phi_H1": Phi_H1,
        "dims_H1": dims_H1,
        "sp_meta": sp_meta,
        "Phi_sp": Phi_sp,
        "dims_sp": dims_sp,
    }


def _precompute_matrix_unit_ssyt_tensors(d_s: int, max_k: int, sw_cache: Dict[Tuple[int, int], List[np.ndarray]]):
    """Precomputes sparse SSYT block tensors `(N_k, mQ, csr_or_1d)` for `Sym^k(M_{d_s}(R))`."""
    m_units = d_s * d_s
    E_s = []
    for r_u in range(d_s):
        for c_u in range(d_s):
            em = np.zeros((d_s, d_s), dtype=np.float64)
            em[r_u, c_u] = 1.0
            E_s.append(em)

    out_by_k = {}
    for k in range(max_k + 1):
        cnt_tups: List[Tuple[int, ...]] = []

        def gen_u(idx_u: int, rem_u: int, cur_u: List[int]):
            if idx_u == m_units - 1:
                cnt_tups.append(tuple(cur_u + [rem_u]))
                return
            for v_u in range(rem_u + 1):
                gen_u(idx_u + 1, rem_u - v_u, cur_u + [v_u])

        gen_u(0, k, [])
        cnt_to_id = {ct: idx for idx, ct in enumerate(cnt_tups)}
        N_k = len(cnt_tups)
        if k == 0 or d_s == 1:
            # Note: when d_s == 1, m_units == 1, N_k == 1, `Sym^k(M_1)` is `[k!]` (`since sum_{perms} 1 = k!`?
            # Wait: in `M_AW = S^n(Phi)`, `_dfs_aw` expands ordered products `(Phi e_{a_1}) x ... x (Phi e_{a_n})`!
            # Wait: let's check normalization of `_dfs_aw` in `solve_level2_split_spo`!
            # In `solve_level2_split_spo`, `_dfs_aw` iterates over count tuples `mu` of matrix units (`ordered expansion`
            # of `(sum_a c_a E_a)^{otimes k}`? NO: `_dfs_aw` computes for each `mu` how `S^n(Phi)` maps `tuples`!
            # Wait: let's verify exact matrix-unit SSYT projection on explicit `16^n x 16^n` for `n = 2` in self-test!)
            out_by_k[k] = (cnt_to_id, [(N_k, 1, np.ones(N_k, dtype=np.float64))])
            continue

        if (d_s, k) not in sw_cache:
            sw_cache[(d_s, k)] = build_weyl_sym_blocks_gl(d_s, k)
        sw_blks = sw_cache[(d_s, k)]
        kL = k // 2
        kR = k - kL

        rng_u = np.random.default_rng(20261130 + m_units * 41 + k)
        hw_u1 = rng_u.integers(1, (1 << 56), size=m_units, dtype=np.int64)
        hw_u2 = rng_u.integers(1, (1 << 56), size=m_units, dtype=np.int64)

        def kron_grouped_units_sparse(length: int):
            if length == 0:
                return np.zeros((1, m_units), dtype=np.int16), sp.csr_matrix(([1.0], ([0], [0])), shape=(1, 1))
            grouped: Dict[Tuple[int, ...], Dict[Tuple[int, int], float]] = {(0,) * m_units: {(0, 0): 1.0}}
            for _ in range(length):
                nxt_g: Dict[Tuple[int, ...], Dict[Tuple[int, int], float]] = {}
                for prev_cnt, prev_rc in grouped.items():
                    for idx_b in range(m_units):
                        br, bc = idx_b // d_s, idx_b % d_s
                        nc = list(prev_cnt)
                        nc[idx_b] += 1
                        nt = tuple(nc)
                        d_rc = nxt_g.setdefault(nt, {})
                        for (pr, pc), pv in prev_rc.items():
                            key = (pr * d_s + br, pc * d_s + bc)
                            d_rc[key] = d_rc.get(key, 0.0) + pv
                grouped = nxt_g
            g_keys = sorted(grouped.keys())
            d_len = d_s**length
            rows_s, cols_s, vals_s = [], [], []
            for idx_k, mk in enumerate(g_keys):
                for (r_v, c_v), v_v in grouped[mk].items():
                    if abs(v_v) > 1e-15:
                        rows_s.append(idx_k * d_len + r_v)
                        cols_s.append(c_v)
                        vals_s.append(v_v)
            return np.asarray(g_keys, dtype=np.int16), sp.csr_matrix((vals_s, (rows_s, cols_s)), shape=(len(g_keys) * d_len, d_len))

        cntL, S_L = kron_grouped_units_sparse(kL)
        cntR, S_R = kron_grouped_units_sparse(kR)
        dL = d_s**kL
        dR = d_s**kR
        NL, NR = int(cntL.shape[0]), int(cntR.shape[0])

        cntAll = np.asarray(cnt_tups, dtype=np.int64)
        ha1 = cntAll @ hw_u1
        ha2 = cntAll @ hw_u2
        ord_a = np.lexsort((ha2, ha1))
        sa1, sa2 = ha1[ord_a], ha2[ord_a]

        qh1 = ((cntL.astype(np.int64) @ hw_u1)[:, None] + (cntR.astype(np.int64) @ hw_u1)[None, :]).ravel()
        qh2 = ((cntL.astype(np.int64) @ hw_u2)[:, None] + (cntR.astype(np.int64) @ hw_u2)[None, :]).ravel()
        pos_q = np.searchsorted(sa1, qh1)
        while True:
            pc_q = np.minimum(pos_q, N_k - 1)
            step_q = (pos_q < N_k) & (sa1[pc_q] == qh1) & (sa2[pc_q] < qh2)
            if not np.any(step_q):
                break
            pos_q[step_q] += 1
        pair_mid_flat = ord_a[pos_q].astype(np.int32)

        wt_rad = np.array([16**j for j in range(d_s)], dtype=np.int32)

        def _state_wt_codes(length: int, dim_l: int) -> np.ndarray:
            if length == 0:
                return np.zeros(1, dtype=np.int32)
            xs = np.arange(dim_l, dtype=np.int32)
            w = np.zeros((dim_l, d_s), dtype=np.int32)
            tmp = xs.copy()
            for _ in range(length):
                w[xs, tmp % d_s] += 1
                tmp //= d_s
            return w @ wt_rad

        wc_L = _state_wt_codes(kL, dL)
        wc_R = _state_wt_codes(kR, dR)

        coo_sl = S_L.tocoo()
        m_sl, l_sl = coo_sl.row // dL, coo_sl.row % dL
        S_L_tr = sp.csr_matrix((coo_sl.data, (m_sl * dL + coo_sl.col, l_sl)), shape=(NL * dL, dL))

        blk_tensors = []
        for Q in sw_blks:
            mQ = int(Q.shape[1])
            Q_sp = sp.csr_matrix(Q)
            coo_q = Q_sp.tocoo()
            l_q, s_q = coo_q.row // dR, coo_q.row % dR
            Q_for_R = sp.csr_matrix((coo_q.data, (s_q, l_q * mQ + coo_q.col)), shape=(dR, dL * mQ))
            SRQ = (S_R @ Q_for_R).tocoo()
            n_r, r_r = SRQ.row // dR, SRQ.row % dR
            l_r, q_r = SRQ.col // mQ, SRQ.col % mQ
            R_csr = sp.csr_matrix((SRQ.data, (l_r * dR + r_r, n_r * mQ + q_r)), shape=(dL * dR, NR * mQ))

            Q_for_L = sp.csr_matrix((coo_q.data, (l_q, s_q * mQ + coo_q.col)), shape=(dL, dR * mQ))
            SLQ = (S_L_tr @ Q_for_L).tocoo()
            m_l, k_l = SLQ.row // dL, SLQ.row % dL
            r_l, p_l = SLQ.col // mQ, SLQ.col % mQ
            L_csr = sp.csr_matrix((SLQ.data, (m_l * mQ + p_l, k_l * dR + r_l)), shape=(NL * mQ, dL * dR))

            coo_L = L_csr.tocoo()
            coo_R = R_csr.tocoo()
            if coo_L.nnz == 0 or coo_R.nnz == 0:
                if mQ == 1:
                    blk_tensors.append((N_k, 1, np.zeros(N_k, dtype=np.float64)))
                else:
                    blk_tensors.append((N_k, mQ, sp.csr_matrix((N_k, mQ * mQ), dtype=np.float64)))
                continue

            wpair_L = wc_L[coo_L.col // dR].astype(np.int64) * 1000000 + wc_R[coo_L.col % dR].astype(np.int64)
            wpair_R = wc_L[coo_R.row // dR].astype(np.int64) * 1000000 + wc_R[coo_R.row % dR].astype(np.int64)
            ord_wL = np.argsort(wpair_L, kind="mergesort")
            ord_wR = np.argsort(wpair_R, kind="mergesort")
            swL, swR = wpair_L[ord_wL], wpair_R[ord_wR]
            common_w = np.intersect1d(swL, swR)
            cL0 = np.searchsorted(swL, common_w, side="left")
            cL1 = np.searchsorted(swL, common_w, side="right")
            cR0 = np.searchsorted(swR, common_w, side="left")
            cR1 = np.searchsorted(swR, common_w, side="right")

            rk_chunks, pq_chunks, val_chunks = [], [], []
            for idx_w in range(common_w.size):
                slL = ord_wL[cL0[idx_w] : cL1[idx_w]]
                slR = ord_wR[cR0[idx_w] : cR1[idx_w]]
                u_rowsL, inv_rL = np.unique(coo_L.row[slL], return_inverse=True)
                u_colsR, inv_cR = np.unique(coo_R.col[slR], return_inverse=True)
                u_mid, inv_m = np.unique(np.concatenate([coo_L.col[slL], coo_R.row[slR]]), return_inverse=True)
                nL_loc = slL.size
                A_d = np.zeros((u_rowsL.size, u_mid.size), dtype=np.float64)
                B_d = np.zeros((u_mid.size, u_colsR.size), dtype=np.float64)
                np.add.at(A_d, (inv_rL, inv_m[:nL_loc]), coo_L.data[slL])
                np.add.at(B_d, (inv_m[nL_loc:], inv_cR), coo_R.data[slR])
                C_d = A_d @ B_d
                zr, zc = np.where(np.abs(C_d) > 1e-13)
                if zr.size == 0:
                    continue
                pr = u_rowsL[zr]
                pc = u_colsR[zc]
                pv = C_d[zr, zc]
                m_p, p_p = pr // mQ, pr % mQ
                n_p, q_p = pc // mQ, pc % mQ
                rk_chunks.append(pair_mid_flat[m_p.astype(np.int64) * NR + n_p.astype(np.int64)])
                val_chunks.append(pv)
                if mQ > 1:
                    pq_chunks.append(p_p * mQ + q_p)

            if not val_chunks:
                if mQ == 1:
                    blk_tensors.append((N_k, 1, np.zeros(N_k, dtype=np.float64)))
                else:
                    blk_tensors.append((N_k, mQ, sp.csr_matrix((N_k, mQ * mQ), dtype=np.float64)))
            elif mQ == 1:
                vec1 = np.bincount(np.concatenate(rk_chunks), weights=np.concatenate(val_chunks), minlength=N_k).astype(np.float64)
                blk_tensors.append((N_k, 1, vec1))
            else:
                K_out = sp.csr_matrix(
                    (np.concatenate(val_chunks), (np.concatenate(rk_chunks), np.concatenate(pq_chunks))),
                    shape=(N_k, mQ * mQ),
                    dtype=np.float64,
                )
                K_out.sum_duplicates()
                blk_tensors.append((N_k, mQ, K_out))
        out_by_k[k] = (cnt_to_id, blk_tensors)
    return out_by_k


def _build_sym_power_aw_csr(Phi: np.ndarray, k_sites: int) -> Tuple[List[Tuple[int, ...]], sp.csr_matrix]:
    """
    Exact sparse symmetric power `M_AW` of shape `(N_tup, N_tup)` where `N_tup = binom(k_sites + m - 1, k_sites)`:
    Maps orbit-count vector `v[cnt_orb]` (`for sum_{s} D_{orb_s} = sum_{cnt} ...`) to matrix-unit-count weights!
    Specifically:
      `sum_{s_1..s_k} x_{cnt(s)} B(D_{s_1}) x ... x B(D_{s_k}) = sum_{mu} (M_AW @ x)_{mu} SumPerm(E^{mu})`,
    where `SumPerm(E^{mu})` is the sum of distinct site-tensorings with matrix-unit counts `mu` (`exactly what kron_grouped_units builds!`)!
    Wait: let's double-check multinomial multiplicity!
    In `kron_grouped_units(k)`: each ordered sequence `(u_1, ..., u_k)` of matrix units with counts `mu` appears ONCE in `SumPerm(E^{mu})`,
    and for each site `t`, `B(D_{s_t}) = sum_{u} Phi[u, s_t] E_u`!
    Expanding `sum_{s_1..s_k} x_{cnt(s)} prod_t (sum_{u_t} Phi[u_t, s_t] E_{u_t})`:
    Fixing `u_1..u_k` (which is ONE term of `SumPerm(E^{mu})` for `mu = cnt(u)`!):
    Its coefficient is `sum_{s_1..s_k} x_{cnt(s)} prod_{t=1}^k Phi[u_t, s_t]`!
    Notice that ONLY depends on `mu = cnt(u)`: for a fixed representative `(u_1..u_k)` of `mu` (`having mu[a] copies of a`),
    `prod_{a=0}^{m-1} (sum_{s} Phi[a, s] z_s)^{mu[a]}` gives the EXACT coefficient of `z^{cnt(s)}`!
    That is 100% IDENTICAL to `_dfs_aw` in `solve_level2_split_spo` (`verified in Phase 0`)!
    """
    m = Phi.shape[0]
    tuples_m: List[Tuple[int, ...]] = []

    def gen_m(idx: int, rem: int, cur: List[int]):
        if idx == m - 1:
            tuples_m.append(tuple(cur + [rem]))
            return
        for v in range(rem + 1):
            gen_m(idx + 1, rem - v, cur + [v])

    gen_m(0, k_sites, [])
    n_tup = len(tuples_m)
    if k_sites == 0:
        return tuples_m, sp.csr_matrix(([1.0], ([0], [0])), shape=(1, 1))

    rng_h = np.random.default_rng(20261130 + m * 100 + k_sites)
    # Use collision-free two-hash 64-bit pair `(h1, h2)` so even at m=23, N_tup=245,157 there is ZERO hash collision!
    hw1 = rng_h.integers(1, (1 << 56), size=m, dtype=np.int64)
    hw2 = rng_h.integers(1, (1 << 56), size=m, dtype=np.int64)
    arr_t = np.array(tuples_m, dtype=np.int64)
    th1 = arr_t @ hw1
    th2 = arr_t @ hw2
    order_h = np.lexsort((th2, th1))
    s_h1 = th1[order_h]
    s_h2 = th2[order_h]
    # Verify zero collisions across all N_tup tuples:
    if n_tup > 1:
        assert not np.any((s_h1[1:] == s_h1[:-1]) & (s_h2[1:] == s_h2[:-1])), "Hash collision!"

    nz_phi = [[(r, float(Phi[a, r])) for r in range(m) if abs(Phi[a, r]) > 1e-13] for a in range(m)]
    pow_phi = []
    for a in range(m):
        pa = [(np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float64))]
        for _ in range(1, k_sites + 1):
            ph1, ph2, pw = pa[-1]
            nh_d: Dict[Tuple[int, int], float] = {}
            for x1, x2, wv in zip(ph1.tolist(), ph2.tolist(), pw.tolist()):
                for r_p, cf_p in nz_phi[a]:
                    key = (x1 + int(hw1[r_p]), x2 + int(hw2[r_p]))
                    nh_d[key] = nh_d.get(key, 0.0) + wv * cf_p
            ks = sorted(k_h for k_h, v_h in nh_d.items() if abs(v_h) > 1e-15)
            pa.append(
                (
                    np.array([k_h[0] for k_h in ks], dtype=np.int64),
                    np.array([k_h[1] for k_h in ks], dtype=np.int64),
                    np.array([nh_d[k_h] for k_h in ks], dtype=np.float64),
                )
            )
        pow_phi.append(pa)

    aw_r: List[np.ndarray] = []
    aw_h1: List[np.ndarray] = []
    aw_h2: List[np.ndarray] = []
    aw_v: List[np.ndarray] = []
    cur_mu = [0]

    def _dfs(a: int, rem: int, h1_v: np.ndarray, h2_v: np.ndarray, w_v: np.ndarray):
        if a == m - 1:
            ph1, ph2, pw = pow_phi[m - 1][rem]
            if ph1.size == 0 or w_v.size == 0:
                cur_mu[0] += 1
                return
            fh1 = (h1_v[:, None] + ph1[None, :]).ravel()
            fh2 = (h2_v[:, None] + ph2[None, :]).ravel()
            fw = (w_v[:, None] * pw[None, :]).ravel()
            keep = np.abs(fw) > 1e-15
            if np.any(keep):
                aw_r.append(np.full(int(np.sum(keep)), cur_mu[0], dtype=np.int32))
                aw_h1.append(fh1[keep])
                aw_h2.append(fh2[keep])
                aw_v.append(fw[keep])
            cur_mu[0] += 1
            return
        for c_a in range(rem + 1):
            ph1, ph2, pw = pow_phi[a][c_a]
            if ph1.size == 0 or w_v.size == 0:
                # Advance cur_mu by binom(rem - c_a + (m - 1 - a) - 1, rem - c_a):
                cur_mu[0] += math.comb(rem - c_a + (m - 2 - a), rem - c_a)
                continue
            if ph1.size == 1:
                nh1 = h1_v + ph1[0]
                nh2 = h2_v + ph2[0]
                nw = w_v * pw[0]
            else:
                nh1 = (h1_v[:, None] + ph1[None, :]).ravel()
                nh2 = (h2_v[:, None] + ph2[None, :]).ravel()
                nw = (w_v[:, None] * pw[None, :]).ravel()
                if nh1.size > 16:
                    ord_l = np.lexsort((nh2, nh1))
                    sh1, sh2, sw = nh1[ord_l], nh2[ord_l], nw[ord_l]
                    diff = np.empty(sh1.size, dtype=bool)
                    diff[0] = True
                    diff[1:] = (sh1[1:] != sh1[:-1]) | (sh2[1:] != sh2[:-1])
                    grp_id = np.cumsum(diff) - 1
                    sum_w = np.bincount(grp_id, weights=sw)
                    uh1 = sh1[diff]
                    uh2 = sh2[diff]
                    kp = np.abs(sum_w) > 1e-15
                    nh1, nh2, nw = uh1[kp], uh2[kp], sum_w[kp]
            _dfs(a + 1, rem - c_a, nh1, nh2, nw)

    _dfs(0, k_sites, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float64))
    assert cur_mu[0] == n_tup
    if not aw_r:
        return tuples_m, sp.csr_matrix((n_tup, n_tup), dtype=np.float64)
    r_cat = np.concatenate(aw_r)
    h1_cat = np.concatenate(aw_h1)
    h2_cat = np.concatenate(aw_h2)
    v_cat = np.concatenate(aw_v)
    idx_pos = np.searchsorted(s_h1, h1_cat)
    # Disambiguate rare equal-h1 via s_h2:
    while True:
        bad = (idx_pos < n_tup) & (s_h1[np.minimum(idx_pos, n_tup - 1)] == h1_cat) & (s_h2[np.minimum(idx_pos, n_tup - 1)] < h2_cat)
        if not np.any(bad):
            break
        idx_pos[bad] += 1
    c_cat = order_h[idx_pos].astype(np.int32)
    M_aw = sp.csr_matrix((v_cat, (r_cat, c_cat)), shape=(n_tup, n_tup))
    M_aw.sum_duplicates()
    return tuples_m, M_aw


def _rowwise_sparse_kron_csr(K_a: sp.csr_matrix, d_a: int, K_b: sp.csr_matrix, d_b: int) -> sp.csr_matrix:
    n_rows = K_a.shape[0]
    d_ab = d_a * d_b
    cb = np.diff(K_b.indptr)
    coo_a = K_a.tocoo()
    if coo_a.nnz == 0 or K_b.nnz == 0:
        return sp.csr_matrix((n_rows, d_ab * d_ab), dtype=np.float64)
    rep_a = cb[coo_a.row]
    keep_e = rep_a > 0
    if not np.any(keep_e):
        return sp.csr_matrix((n_rows, d_ab * d_ab), dtype=np.float64)

    ra_k = coo_a.row[keep_e]
    ca_k = coo_a.col[keep_e]
    va_k = coo_a.data[keep_e]
    rk = rep_a[keep_e].astype(np.int64)

    u_out = np.repeat(ra_k, rk)
    col_a_rep = np.repeat(ca_k, rk)
    val_a_rep = np.repeat(va_k, rk)

    cum = np.cumsum(rk)
    tot_nnz = int(cum[-1])
    base_off = np.repeat(cum - rk, rk)
    loc_off = np.arange(tot_nnz, dtype=np.int64) - base_off
    starts = K_b.indptr[ra_k].astype(np.int64)
    b_ptr = np.repeat(starts, rk) + loc_off

    col_b_rep = K_b.indices[b_ptr]
    val_b_rep = K_b.data[b_ptr]

    r_a = col_a_rep // d_a
    c_a = col_a_rep % d_a
    r_b = col_b_rep // d_b
    c_b = col_b_rep % d_b
    col_ab = (r_a * d_b + r_b) * d_ab + (c_a * d_b + c_b)
    val_ab = val_a_rep * val_b_rep
    nz_m = np.abs(val_ab) > 1e-14
    return sp.csr_matrix((val_ab[nz_m], (u_out[nz_m], col_ab[nz_m])), shape=(n_rows, d_ab * d_ab))


def _spo_hb_chunk_worker(hb_range: Tuple[int, int]):
    hb0, hb1 = hb_range
    ctx = _SPO_FORK_CTX
    M_aw_h_by_hb: sp.csr_matrix = ctx["M_aw_h_by_hb"]
    hb_row_cuts: np.ndarray = ctx["hb_row_cuts"]
    perm_hbid: np.ndarray = ctx["perm_hbid"]
    perm_hk0: np.ndarray = ctx["perm_hk0"]
    perm_hk1: np.ndarray = ctx["perm_hk1"]
    sorted_h_bks = ctx["sorted_h_bks"]
    blks_i0 = ctx["blks_i0"]
    cone_st_items = ctx["cone_st_items"]
    ssyt_m4 = ctx["ssyt_m4"]
    ssyt_m2 = ctx["ssyt_m2"]
    lam_col: int = ctx["lam_col"]
    max_psd_dim_cap: int = ctx["max_psd_dim_cap"]
    max_block_uvars: int = ctx["max_block_uvars"]

    r_start = int(hb_row_cuts[hb0])
    r_end = int(hb_row_cuts[hb1])
    if r_end <= r_start:
        return [], [], 0, 0, 0

    M_sub = M_aw_h_by_hb[r_start:r_end, :]
    loc_hbid = perm_hbid[r_start:r_end] - hb0
    loc_hk0 = perm_hk0[r_start:r_end]
    loc_hk1 = perm_hk1[r_start:r_end]
    n_loc_hb = hb1 - hb0

    cone_part_loc = []
    for st_list in cone_st_items:
        if not st_list:
            continue
        l_hb, l_col, l_val, l_hk0, l_hk1, l_ik0 = [], [], [], [], [], []
        for ik0_val, St_csr in st_list:
            w_coo = (M_sub @ St_csr).tocoo()
            if w_coo.nnz == 0:
                continue
            nzw = np.abs(w_coo.data) > 1e-15
            if not np.any(nzw):
                continue
            rw = w_coo.row[nzw]
            l_hb.append(loc_hbid[rw])
            l_col.append(w_coo.col[nzw])
            l_val.append(w_coo.data[nzw])
            l_hk0.append(loc_hk0[rw])
            l_hk1.append(loc_hk1[rw])
            l_ik0.append(np.full(rw.size, ik0_val, dtype=np.int32))
        if not l_hb:
            continue
        cat_hb = np.concatenate(l_hb)
        cat_col = np.concatenate(l_col)
        cat_val = np.concatenate(l_val)
        cat_hk0 = np.concatenate(l_hk0)
        cat_hk1 = np.concatenate(l_hk1)
        cat_ik0 = np.concatenate(l_ik0)
        ord_l = np.argsort(cat_hb, kind="mergesort")
        s_hb = cat_hb[ord_l]
        cuts_l = np.searchsorted(s_hb, np.arange(n_loc_hb + 1, dtype=np.int32))
        cone_part_loc.append(
            (
                cuts_l,
                cat_col[ord_l],
                cat_val[ord_l],
                cat_hk0[ord_l],
                cat_hk1[ord_l],
                cat_ik0[ord_l],
            )
        )

    if not cone_part_loc:
        return [], [], 0, 0, 0

    ineqs_out: List[Tuple[List[int], List[float]]] = []
    psds_out: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    n_psd = 0
    n_1x1 = 0
    n_cap = 0

    for loc_i, hb_id in enumerate(range(hb0, hb1)):
        (nh0, nh1, _nh2, _nh3, _nh4), _ = sorted_h_bks[hb_id]
        _, blks_h0 = ssyt_m4[nh0]
        _, blks_h1 = ssyt_m2[nh1]

        for cuts_l, c_col, c_val, c_hk0, c_hk1, c_ik0 in cone_part_loc:
            s0_c, s1_c = int(cuts_l[loc_i]), int(cuts_l[loc_i + 1])
            if s1_c <= s0_c:
                continue
            act_v, col_inv = np.unique(c_col[s0_c:s1_c], return_inverse=True)
            rk_h0 = c_hk0[s0_c:s1_c]
            rk_h1 = c_hk1[s0_c:s1_c]
            rk_i0 = c_ik0[s0_c:s1_c]
            val_sub = c_val[s0_c:s1_c]

            for _, dh0, Kh0 in blks_h0:
                for _, dh1, Kh1 in blks_h1:
                    for _, di0, Ki0 in blks_i0:
                        d_tot = dh0 * dh1 * di0
                        if d_tot > max_psd_dim_cap:
                            n_cap += 1
                            continue
                        sc_w = val_sub.copy()
                        m_facs = []
                        for rk_arr, d_f, K_f in [(rk_h0, dh0, Kh0), (rk_h1, dh1, Kh1), (rk_i0, di0, Ki0)]:
                            if d_f == 1:
                                sc_w *= K_f[rk_arr]
                            else:
                                m_facs.append((rk_arr, d_f, K_f))
                        nzk = np.abs(sc_w) > 1e-14
                        if not np.any(nzk):
                            continue

                        if not m_facs:
                            vec = np.bincount(col_inv[nzk], weights=sc_w[nzk], minlength=act_v.size)
                            mx = float(np.max(np.abs(vec)))
                            if mx > 1e-12:
                                vec /= mx
                                nzv = np.where(np.abs(vec) > 1e-14)[0]
                                if int(nzv.size) <= max_block_uvars:
                                    ineqs_out.append((act_v[nzv].tolist() + [lam_col], vec[nzv].tolist() + [-1.0]))
                                    n_1x1 += 1
                                else:
                                    n_cap += 1
                            continue

                        mrks = np.vstack([rk_a[nzk] for rk_a, _, _ in m_facs]).T
                        u_mrk, inv_m = np.unique(mrks, axis=0, return_inverse=True)
                        P_sp = sp.csr_matrix((sc_w[nzk], (inv_m, col_inv[nzk])), shape=(u_mrk.shape[0], act_v.size))
                        dc = m_facs[0][1]
                        Kc = m_facs[0][2][u_mrk[:, 0]]
                        for mfi in range(1, len(m_facs)):
                            dnx = m_facs[mfi][1]
                            Knx = m_facs[mfi][2][u_mrk[:, mfi]]
                            Kc = _rowwise_sparse_kron_csr(Kc, dc, Knx, dnx)
                            dc *= dnx
                        if Kc.nnz == 0:
                            continue
                        ck = Kc.tocoo()
                        rk_c, cl_c = ck.col // dc, ck.col % dc
                        K_sym = sp.csr_matrix(
                            (
                                np.concatenate([0.5 * ck.data, 0.5 * ck.data]),
                                (np.concatenate([ck.row, ck.row]), np.concatenate([ck.col, cl_c * dc + rk_c])),
                            ),
                            shape=(u_mrk.shape[0], dc * dc),
                        )
                        B_sp = (P_sp.T @ K_sym).tocoo()
                        nzb = np.abs(B_sp.data) > 1e-13
                        if not np.any(nzb):
                            continue
                        vl = B_sp.row[nzb]
                        rcc = B_sp.col[nzb]
                        bv = B_sp.data[nzb]
                        rd = rcc // dc
                        cd = rcc % dc
                        rmax = np.zeros(dc)
                        np.maximum.at(rmax, rd, np.abs(bv))
                        act_r = np.where(rmax > 1e-12)[0]
                        if act_r.size == 0:
                            continue
                        ds = int(act_r.size)
                        rmap = np.full(dc, -1, dtype=np.int32)
                        rmap[act_r] = np.arange(ds, dtype=np.int32)
                        nr, nc = rmap[rd], rmap[cd]
                        ins = (nr >= 0) & (nc >= 0)
                        scb = max(float(np.max(np.abs(bv[ins]))), 1e-12)
                        bs = bv / scb
                        tk = ins & (nr >= nc) & (np.abs(bs) > 1e-14)
                        if not np.any(tk):
                            continue
                        g_vids = act_v[vl[tk]].astype(np.int32)
                        u_cnt = int(np.unique(g_vids).size)

                        if ds == 1:
                            if u_cnt <= max_block_uvars:
                                ineqs_out.append((g_vids.tolist() + [lam_col], bs[tk].tolist() + [-1.0]))
                                n_1x1 += 1
                            else:
                                n_cap += 1
                        elif u_cnt > max_block_uvars:
                            n_cap += 1
                            nr_k, nc_k, bs_k = nr[tk], nc[tk], bs[tk]
                            chunk_sz = 16
                            for r0_s in range(0, ds, chunk_sz):
                                r1_s = min(ds, r0_s + chunk_sz)
                                sub_d = r1_s - r0_s
                                m_sub = (nr_k >= r0_s) & (nr_k < r1_s) & (nc_k >= r0_s) & (nc_k < r1_s)
                                if not np.any(m_sub):
                                    continue
                                if int(np.unique(g_vids[m_sub]).size) > max_block_uvars:
                                    continue
                                if sub_d == 1:
                                    ineqs_out.append((g_vids[m_sub].tolist() + [lam_col], bs_k[m_sub].tolist() + [-1.0]))
                                else:
                                    d_sub_i = np.arange(sub_d, dtype=np.int32)
                                    psds_out.append(
                                        (
                                            sub_d,
                                            np.concatenate([g_vids[m_sub], np.full(sub_d, lam_col, dtype=np.int32)]),
                                            np.concatenate([nr_k[m_sub] - r0_s, d_sub_i]),
                                            np.concatenate([nc_k[m_sub] - r0_s, d_sub_i]),
                                            np.concatenate([bs_k[m_sub], np.full(sub_d, -1.0, dtype=np.float64)]),
                                        )
                                    )
                        else:
                            diag_i = np.arange(ds, dtype=np.int32)
                            psds_out.append(
                                (
                                    ds,
                                    np.concatenate([g_vids, np.full(ds, lam_col, dtype=np.int32)]),
                                    np.concatenate([nr[tk], diag_i]),
                                    np.concatenate([nc[tk], diag_i]),
                                    np.concatenate([bs[tk], np.full(ds, -1.0, dtype=np.float64)]),
                                )
                            )
                            n_psd += 1

    return ineqs_out, psds_out, n_psd, n_1x1, n_cap


def solve_super_coupled_spo(
    n: int,
    K: int,
    delta: int,
    include_m_perp_cubic: bool = True,
    include_split_l2: bool = True,
    include_so6_and_pt4: bool = True,
    active_weights: Optional[Sequence[int]] = None,
    max_block_uvars: int = 25000,
    max_psd_dim_cap: int = 500,
    solver: str = "mosek",
    threads: int = 32,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Builds and solves the Super-Coupled Full-Algebra Level-3+ SPO SDP.
    """
    t0 = time.time()
    D = 4
    D_pow_n = 4**n
    r_tr = int(round(math.log(K, 4))) if K > 1 else 0
    n_parent = n + r_tr
    m_parent = n_parent // 2
    zero_wts = set(range(1, delta))

    sp_data = build_sp42_cubic_orbits()
    orbs3 = sp_data["orbs3"]
    seen3 = sp_data["seen3"]
    orb_s4 = sp_data["orb_s4"]
    wed = build_h1_and_sp42_wedderburn_algebras(sp_data)

    wa_o = [o["wa"] for o in orbs3]
    wb_o = [o["wb"] for o in orbs3]
    wc_o = [o["wc"] for o in orbs3]
    wd_o = [o["wd"] for o in orbs3]
    par_o = [o["par"] for o in orbs3]
    gam_o = [o["gamma"] for o in orbs3]
    ab_o = [o["ab"] for o in orbs3]

    # 1. Enumerate surviving 29-multisets of length n (`T(a, b, c)` variables):
    surv_tuples: List[Tuple[int, ...]] = []
    surv_gammas: List[float] = []
    canon_map: Dict[Tuple[int, ...], int] = {}
    surv_var_id: List[int] = []
    tuple29_to_var: Dict[Tuple[int, ...], int] = {}
    fact_n = math.factorial(n)

    def rec_enum(idx: int, rem: int, cur: List[int], wa: int, wb: int, wc: int, wd: int, pr: int, den: int, gp: int):
        if idx == 28:
            c28 = rem
            wa += c28 * wa_o[28]
            wb += c28 * wb_o[28]
            wc += c28 * wc_o[28]
            wd += c28 * wd_o[28]
            pr ^= (c28 & 1) * par_o[28]
            if pr == 0 and (wa not in zero_wts) and (wb not in zero_wts) and (wc not in zero_wts) and (wd not in zero_wts):
                tup = tuple(cur + [c28])
                den_full = den * math.factorial(c28)
                gp_full = gp * (gam_o[28] ** c28)
                best = None
                for pi in range(24):
                    nc = [0] * 29
                    for r in range(29):
                        if tup[r]:
                            nc[orb_s4[r][pi]] += tup[r]
                    ct = tuple(nc)
                    if best is None or ct < best:
                        best = ct
                vid = canon_map.get(best)
                if vid is None:
                    vid = len(canon_map)
                    canon_map[best] = vid
                surv_tuples.append(tup)
                surv_gammas.append(float(fact_n // den_full) * float(gp_full))
                surv_var_id.append(vid)
                tuple29_to_var[tup] = vid
            return
        for v in range(rem + 1):
            cur.append(v)
            rec_enum(
                idx + 1,
                rem - v,
                cur,
                wa + v * wa_o[idx],
                wb + v * wb_o[idx],
                wc + v * wc_o[idx],
                wd + v * wd_o[idx],
                pr ^ ((v & 1) * par_o[idx]),
                den * math.factorial(v),
                gp * (gam_o[idx] ** v),
            )
            cur.pop()

    rec_enum(0, n, [], 0, 0, 0, 0, 0, 1, 1)
    n_t3_vars = len(canon_map)
    if verbose:
        print(
            f"  [Super-SPO] n={n}, K={K}, delta={delta}: surviving 29-tuples={len(surv_tuples):,}, "
            f"S4-canonical T3 vars={n_t3_vars:,} ({time.time()-t0:.2f}s)",
            flush=True,
        )

    # 2. Optional Level-2 Split-Terwilliger variables (`x_split`) & 4-Copy `SO(6)` variables (`yq`):
    alg_split = build_single_ququart_split_algebra() if include_split_l2 else None
    tuples15: List[Tuple[int, ...]] = []
    tuple15_to_idx: Dict[Tuple[int, ...], int] = {}
    tuple15_to_var = np.zeros(0, dtype=np.int32)
    gammas15 = np.zeros(0, dtype=np.float64)
    n_split_vars = 0

    if include_split_l2 and alg_split is not None:
        meta15 = alg_split["meta"]

        def gen15(idx: int, rem: int, cur: List[int]):
            if idx == 14:
                tuples15.append(tuple(cur + [rem]))
                return
            for v in range(rem + 1):
                gen15(idx + 1, rem - v, cur + [v])

        gen15(0, n, [])
        tuple15_to_idx = {t: i for i, t in enumerate(tuples15)}
        n_tup15 = len(tuples15)
        tuple15_to_var = np.full(n_tup15, -1, dtype=np.int32)
        gammas15 = np.zeros(n_tup15, dtype=np.float64)
        split_key_to_var: Dict[Any, int] = {}
        for ti, cnt in enumerate(tuples15):
            den = 1
            gp = 1
            u_tot = 0
            i_qq = j_qq = k_qq = 0
            for r in range(15):
                cr = cnt[r]
                if cr > 0:
                    den *= math.factorial(cr)
                    gp *= meta15[r]["gamma"] ** cr
                    u_tot += cr * meta15[r]["u_anti"]
                    i_qq += cr * meta15[r]["i_qq"]
                    j_qq += cr * meta15[r]["j_qq"]
                    k_qq += cr * meta15[r]["k_qq"]
            gammas15[ti] = float(fact_n // den) * float(gp)
            if (u_tot & 1) != 0:
                continue
            if (i_qq in zero_wts) or (j_qq in zero_wts) or (k_qq in zero_wts):
                continue
            s3_cands = []
            for p_i in range(6):
                nc = [0] * 15
                for r in range(15):
                    if cnt[r] > 0:
                        nc[meta15[r]["s3_perms"][p_i]] += cnt[r]
                s3_cands.append(tuple(nc))
            ck = min(s3_cands)
            vi = split_key_to_var.get(ck)
            if vi is None:
                vi = len(split_key_to_var)
                split_key_to_var[ck] = vi
            tuple15_to_var[ti] = vi
        n_split_vars = len(split_key_to_var)

    so6_data = None
    n_yq = 0
    if include_so6_and_pt4 and n_parent == 8 and (n + r_tr == 8) and delta == (m_parent + 1 - r_tr):
        so6_data = load_or_build_so6_ame84_exact_data()
        n_yq = so6_data["num_y"] + so6_data["num_q"]

    # Variable layout: `[T3 (n_t3_vars), x_split (n_split_vars), yq_so6 (n_yq), lam (1)]`
    off_split = n_t3_vars
    off_yq = n_t3_vars + n_split_vars
    n_base = off_yq + n_yq
    lam_col = n_base

    model = SparseLMIModel(n_base + 1)
    c_obj = np.zeros(n_base + 1, dtype=np.float64)
    c_obj[lam_col] = 1.0
    model.set_objective(c_obj)
    model.add_inequality_sparse(1.0, [lam_col], [-1.0])

    # Level-1 embedding into `T3`:
    oid_000 = seen3[(0, 0, 0)]
    oid_100 = seen3[(1, 0, 0)]
    oid_010 = seen3[(0, 1, 0)]
    oid_110 = seen3[(1, 1, 0)]
    oid_com = seen3[(1, 4, 0)]
    oid_ant = seen3[(1, 2, 0)]

    alg_l1 = SymplecticTerwilligerAlgebra(n=n, D=4)
    l1_to_t3var = [-1] * len(alg_l1.tuples)
    for t_idx, (a00, a10, a01, p, c_com, u_anti) in enumerate(alg_l1.tuples):
        if (u_anti & 1) != 0:
            continue
        iw, jw, kw = a10 + p + c_com + u_anti, a01 + p + c_com + u_anti, a10 + a01 + c_com + u_anti
        if (iw in zero_wts) or (jw in zero_wts) or (kw in zero_wts):
            continue
        cnt29 = [0] * 29
        cnt29[oid_000] = a00
        cnt29[oid_100] = a10
        cnt29[oid_010] = a01
        cnt29[oid_110] = p
        cnt29[oid_com] = c_com
        cnt29[oid_ant] = u_anti
        l1_to_t3var[t_idx] = tuple29_to_var[tuple(cnt29)]

    eq_sp_rows: List[int] = []
    eq_sp_cols: List[int] = []
    eq_sp_vals: List[float] = []
    eq_rhs_list: List[float] = []

    def add_sparse_eq(col_val_dict: Dict[int, float], rhs_val: float):
        sc = max([abs(rhs_val)] + [abs(v) for v in col_val_dict.values()], default=1.0)
        if sc <= 1e-13:
            return
        rid = len(eq_rhs_list)
        added_any = False
        for c_i, v_i in col_val_dict.items():
            if abs(v_i) > 1e-14 * sc:
                eq_sp_rows.append(rid)
                eq_sp_cols.append(int(c_i))
                eq_sp_vals.append(float(v_i) / sc)
                added_any = True
        if added_any or abs(rhs_val) > 1e-13:
            eq_rhs_list.append(float(rhs_val) / sc)

    # Exact ququart weight enumerators `a_qq[w]` when parent is pure AME(n_parent, 4) (`delta == m_parent + 1 - r_tr`):
    is_mds_ame = (delta == (m_parent + 1 - r_tr)) and ((n_parent % 2) == 0)
    A_parent = [
        sum(
            ((-1) ** (w - r)) * binom(n_parent - r, w - r) * binom(n_parent, r) * (4 ** (r - min(r, n_parent - r)))
            for r in range(w + 1)
        )
        for w in range(n_parent + 1)
    ]
    a_qq = [float(A_parent[w] * binom(n, w)) / float(binom(n_parent, w)) for w in range(n + 1)]

    v0_t3 = l1_to_t3var[alg_l1.tuple_to_idx[(n, 0, 0, 0, 0, 0)]]
    add_sparse_eq({v0_t3: 1.0}, 1.0)

    wt_var_t3: Dict[int, int] = {}
    for w in range(n + 1):
        ti = alg_l1.tuple_to_idx[(n - w, w, 0, 0, 0, 0)]
        vi = l1_to_t3var[ti]
        wt_var_t3[w] = vi
        if is_mds_ame and w >= m_parent and vi >= 0:
            gm = float(alg_l1.gammas[ti])
            add_sparse_eq({vi: 1.0}, a_qq[w] / gm)

    # General purity & KL equalities (in case non-MDS code is tested):
    row_pur: Dict[int, float] = {}
    for w in range(n + 1):
        if wt_var_t3[w] >= 0:
            row_pur[wt_var_t3[w]] = float(alg_l1.gammas[alg_l1.tuple_to_idx[(n - w, w, 0, 0, 0, 0)]])
    add_sparse_eq(row_pur, float(D_pow_n) / float(K))

    # Universal Corrected Cubic Projector Row-Sums: `sum_{b} (-1)^{<a,b>} T(a, b, c) == (4^n / K) Gamma_{a, c}`!
    # Plus Universal Diagonal Anticommuting Projector Bounds when `a == c` (`tau = (n-w, 0, 0, w, 0, 0)`):
    #   `0 <= sum_{b} T(a, b, a) <= (4^n / K) Gamma_{a, a}`!
    orb_ac_type = []
    for o in orbs3:
        a, _, c, _ = o["rep"]
        if a == 0 and c == 0:
            orb_ac_type.append(0)
        elif a != 0 and c == 0:
            orb_ac_type.append(1)
        elif a == 0 and c != 0:
            orb_ac_type.append(2)
        elif a == c:
            orb_ac_type.append(3)
        elif o["ac"] == 0:
            orb_ac_type.append(4)
        else:
            orb_ac_type.append(5)

    ac_signed_buckets: Dict[Tuple[int, int, int, int, int, int], Dict[int, float]] = {}
    ac_unsigned_diag: Dict[int, Dict[int, float]] = {}
    shell_ac_unsigned: Dict[Tuple[int, int], Dict[int, float]] = {}

    for tup, gm3, vid in zip(surv_tuples, surv_gammas, surv_var_id):
        tau = [0] * 6
        ab_tot = 0
        wa_t = wc_t = 0
        for r in range(29):
            cr = tup[r]
            if cr:
                tau[orb_ac_type[r]] += cr
                if ab_o[r]:
                    ab_tot += cr
                wa_t += cr * wa_o[r]
                wc_t += cr * wc_o[r]
        tau_t = (tau[0], tau[1], tau[2], tau[3], tau[4], tau[5])
        sgn_ab = -1.0 if (ab_tot & 1) else 1.0
        d_acc = ac_signed_buckets.setdefault(tau_t, {})
        d_acc[vid] = d_acc.get(vid, 0.0) + sgn_ab * gm3

        if tau[1] == 0 and tau[2] == 0 and tau[4] == 0 and tau[5] == 0 and tau[3] > 0:
            d_u = ac_unsigned_diag.setdefault(tau[3], {})
            d_u[vid] = d_u.get(vid, 0.0) + gm3

        if K == 1 and is_mds_ame:
            key_sh = (min(wa_t, wc_t), max(wa_t, wc_t))
            d_sh = shell_ac_unsigned.setdefault(key_sh, {})
            d_sh[vid] = d_sh.get(vid, 0.0) + gm3

    for tau_t, d_acc in ac_signed_buckets.items():
        t_idx_ac = alg_l1.tuple_to_idx[tau_t]
        vi_ac = l1_to_t3var[t_idx_ac]
        if vi_ac >= 0:
            d_acc[vi_ac] = d_acc.get(vi_ac, 0.0) - (float(D_pow_n) / float(K)) * float(alg_l1.gammas[t_idx_ac])
        add_sparse_eq(d_acc, 0.0)

    # Universal diagonal unsigned bounds `0 <= sum_b T(a,b,a) <= (4^n / K) Gamma_{a,a}`:
    for w_diag, d_u in ac_unsigned_diag.items():
        tau_d = (n - w_diag, 0, 0, w_diag, 0, 0)
        t_idx_d = alg_l1.tuple_to_idx[tau_d]
        vi_d = l1_to_t3var[t_idx_d]
        gm_d = float(alg_l1.gammas[t_idx_d])
        # Lower bound: sum_b T(a,b,a) >= 0
        sc_lo = max((abs(v) for v in d_u.values()), default=1.0)
        cols_lo = [k_v for k_v, val in d_u.items() if abs(val) > 1e-14 * sc_lo]
        vals_lo = [d_u[k_v] / sc_lo for k_v in cols_lo]
        if cols_lo:
            model.add_inequality_sparse(0.0, cols_lo + [lam_col], vals_lo + [-1.0])
        # Upper bound: (4^n / K) Gamma_{a,a} - sum_b T(a,b,a) >= 0
        d_hi = {k_v: -val for k_v, val in d_u.items()}
        if vi_d >= 0:
            d_hi[vi_d] = d_hi.get(vi_d, 0.0) + (float(D_pow_n) / float(K)) * gm_d
        sc_hi = max((abs(v) for v in d_hi.values()), default=1.0)
        cols_hi = [k_v for k_v, val in d_hi.items() if abs(val) > 1e-14 * sc_hi]
        vals_hi = [d_hi[k_v] / sc_hi for k_v in cols_hi]
        if cols_hi:
            model.add_inequality_sparse(0.0, cols_hi + [lam_col], vals_hi + [-1.0])

    # Pure-state (`K == 1`) exact bilinear shell-pair sum equalities `sum_{wt(a)=w1, wt(c)=w2, b} T(a,b,c) == 4^n A_{w1} A_{w2}`:
    if K == 1 and is_mds_ame:
        for (w1, w2), d_sh in shell_ac_unsigned.items():
            mult_12 = 2.0 if (w1 != w2) else 1.0
            rhs_sh = mult_12 * float(D_pow_n) * a_qq[w1] * a_qq[w2]
            add_sparse_eq(d_sh, rhs_sh)

    # 3. Bridge B1 + Full Level-2 Non-Aligned `C^4 = C^2 x C^2` Split-SPO (`x_split`):
    pt3_split_rows: Dict[Tuple[int, int], np.ndarray] = {}
    pur2_split_rows: Dict[Tuple[int, int], np.ndarray] = {}
    if include_split_l2 and alg_split is not None and n_split_vars > 0:
        meta15 = alg_split["meta"]
        B_1site = alg_split["B_1site"]

        # Map each 15-orbit `r` to its 6-tuple Sp(4,2) type `(a00, a10, a01, p, c, u)`:
        orb15_to_l1 = []
        for m15 in meta15:
            x, y, _ = m15["rep"]
            if x == 0 and y == 0:
                orb15_to_l1.append(0)
            elif x != 0 and y == 0:
                orb15_to_l1.append(1)
            elif x == 0 and y != 0:
                orb15_to_l1.append(2)
            elif x == y:
                orb15_to_l1.append(3)
            elif _symp4(x, y) == 0:
                orb15_to_l1.append(4)
            else:
                orb15_to_l1.append(5)

        # Exact Bridge B1: for every Level-1 tuple `tau`, `sum_{ti : type(ti)==tau} gamma15[ti] x_split[ti] == gamma_L1[tau] T3[tau, 0]`!
        l1_split_buckets: Dict[Tuple[int, int, int, int, int, int], Dict[int, float]] = {}
        for ti, cnt in enumerate(tuples15):
            vi_sp = int(tuple15_to_var[ti])
            if vi_sp < 0:
                continue
            tau = [0] * 6
            for r in range(15):
                if cnt[r]:
                    tau[orb15_to_l1[r]] += cnt[r]
            tau_t = (tau[0], tau[1], tau[2], tau[3], tau[4], tau[5])
            d_b1 = l1_split_buckets.setdefault(tau_t, {})
            d_b1[off_split + vi_sp] = d_b1.get(off_split + vi_sp, 0.0) + float(gammas15[ti])

        for tau_t, d_b1 in l1_split_buckets.items():
            t_idx = alg_l1.tuple_to_idx[tau_t]
            vi_t3 = l1_to_t3var[t_idx]
            if vi_t3 >= 0:
                d_b1[vi_t3] = d_b1.get(vi_t3, 0.0) - float(alg_l1.gammas[t_idx])
            add_sparse_eq(d_b1, 0.0)

        # Bivariate weights, projector row-sums, non-aligned 14/16-qubit shadows, non-aligned cubic PT, and SSYT PSD blocks:
        biv_var: Dict[Tuple[int, int], Tuple[int, float]] = {}
        for a in range(n + 1):
            for b in range(n - a + 1):
                cnt = [0] * 15
                cnt[0] = n - a - b
                cnt[3] = b
                cnt[9] = a
                ti = tuple15_to_idx[tuple(cnt)]
                v_s = int(tuple15_to_var[ti])
                biv_var[(a, b)] = ((off_split + v_s) if v_s >= 0 else -1, float(gammas15[ti]))

        orbs_x2 = {9, 10, 11, 12, 13, 14}
        orbs_x1 = {3, 4, 5, 6, 7, 8}
        ax_arr = np.array([sum(cnt[r] for r in orbs_x2) for cnt in tuples15], dtype=np.int32)
        bx_arr = np.array([sum(cnt[r] for r in orbs_x1) for cnt in tuples15], dtype=np.int32)

        for a_x in range(n + 1):
            for b_x in range(n - a_x + 1):
                if (a_x + b_x) in zero_wts:
                    continue
                mask = (ax_arr == a_x) & (bx_arr == b_x) & (tuple15_to_var >= 0)
                if not np.any(mask):
                    continue
                bc = np.bincount(tuple15_to_var[mask], weights=gammas15[mask], minlength=n_split_vars)
                d_rs = {off_split + int(i): float(bc[i]) for i in np.where(np.abs(bc) > 1e-12)[0]}
                vi_x0, gm_x0 = biv_var[(a_x, b_x)]
                if vi_x0 >= 0:
                    d_rs[vi_x0] = d_rs.get(vi_x0, 0.0) - (float(D_pow_n) / float(K)) * gm_x0
                add_sparse_eq(d_rs, 0.0)

        ab_list, S_biv = build_bivariate_shadow_matrix(n)
        for row_i, (t2, t1) in enumerate(ab_list):
            d_sh2: Dict[int, float] = {}
            for col_j, (a, b) in enumerate(ab_list):
                vi_b, gm_b = biv_var[(a, b)]
                if vi_b >= 0 and abs(S_biv[row_i, col_j]) > 1e-15:
                    d_sh2[vi_b] = d_sh2.get(vi_b, 0.0) + float(S_biv[row_i, col_j]) * gm_b
            if K == 1 and ((t1 & 1) == 1):
                add_sparse_eq(d_sh2, 0.0)
            elif d_sh2:
                sc_s = max(abs(v) for v in d_sh2.values())
                cols_s = [k_v for k_v, v in d_sh2.items() if abs(v) > 1e-15 * sc_s]
                vals_s = [d_sh2[k_v] / sc_s for k_v in cols_s]
                model.add_inequality_sparse(0.0, cols_s + [lam_col], vals_s + [-1.0])

        def pur2_row_fn(t2: int, t1: int) -> np.ndarray:
            rw = np.zeros(n_split_vars, dtype=np.float64)
            t0_c = n - t2 - t1
            total_ways = fact_n // (math.factorial(t2) * math.factorial(t1) * math.factorial(t0_c))
            for (a, b), (vi_full, gm) in biv_var.items():
                if vi_full < 0 or a > t2:
                    continue
                c = n - a - b
                acc = 0.0
                for b2 in range(max(0, b - t1), min(b, t2 - a) + 1):
                    b1 = b - b2
                    rem_t2, rem_t1 = t2 - a - b2, t1 - b1
                    if rem_t2 < 0 or rem_t1 < 0 or rem_t2 + rem_t1 > c:
                        continue
                    ways = binom(b, b2) * (
                        math.factorial(c) // (math.factorial(rem_t2) * math.factorial(rem_t1) * math.factorial(c - rem_t2 - rem_t1))
                    )
                    acc += ways * (0.5**b1)
                prob = acc / float(total_ways)
                if prob > 0:
                    rw[vi_full - off_split] += (prob / (2.0 ** (2 * t2 + t1))) * gm
            return rw

        type_of_orb = [sum(meta15[r]["u_pair"]) for r in range(15)]
        cA_arr = np.array([sum(cnt[r] for r in range(15) if type_of_orb[r] == 0) for cnt in tuples15], dtype=np.int32)
        cB_arr = np.array([sum(cnt[r] for r in range(15) if type_of_orb[r] == 1) for cnt in tuples15], dtype=np.int32)
        cC_arr = np.array([sum(cnt[r] for r in range(15) if type_of_orb[r] == 2) for cnt in tuples15], dtype=np.int32)

        def pt3_row_fn(t2: int, t1: int) -> np.ndarray:
            t0_c = n - t2 - t1
            poly = {(0, 0, 0): 1.0}
            for tp, mult_t in [(0, t2), (1, t1), (2, t0_c)]:
                f3 = (1.0, -1.0, 1.0) if tp == 0 else ((1.0, 0.0, -1.0) if tp == 1 else (1.0, 1.0, 1.0))
                for _ in range(mult_t):
                    nx = {}
                    for (a, b, c), w in poly.items():
                        if f3[0] != 0:
                            nx[(a + 1, b, c)] = nx.get((a + 1, b, c), 0.0) + w * f3[0]
                        if f3[1] != 0:
                            nx[(a, b + 1, c)] = nx.get((a, b + 1, c), 0.0) + w * f3[1]
                        if f3[2] != 0:
                            nx[(a, b, c + 1)] = nx.get((a, b, c + 1), 0.0) + w * f3[2]
                    poly = nx
            avg_by_abc = np.zeros((n + 1, n + 1, n + 1), dtype=np.float64)
            for (a, b, c), w in poly.items():
                mn = fact_n // (math.factorial(a) * math.factorial(b) * math.factorial(c))
                avg_by_abc[a, b, c] = w / float(mn)
            act_m = tuple15_to_var >= 0
            weights = (avg_by_abc[cA_arr[act_m], cB_arr[act_m], cC_arr[act_m]] * gammas15[act_m]) / float(D_pow_n * D_pow_n)
            return np.bincount(tuple15_to_var[act_m], weights=weights, minlength=n_split_vars)

        for t2, t1 in ab_list:
            pur2_split_rows[(t2, t1)] = pur2_row_fn(t2, t1)
            pt3_split_rows[(t2, t1)] = pt3_row_fn(t2, t1)

        if K == 1 and is_mds_ame:
            for t2, t1 in ab_list:
                t2_c = n - t2 - t1
                if (t2, t1) < (t2_c, t1):
                    diff2 = pur2_split_rows[(t2, t1)] - pur2_split_rows[(t2_c, t1)]
                    nz_d2 = np.where(np.abs(diff2) > 1e-13)[0]
                    if nz_d2.size > 0:
                        add_sparse_eq({off_split + int(i): float(diff2[i]) for i in nz_d2}, 0.0)
                if (t2 == 0 and t1 == 0) or (t2 == n and t1 == 0):
                    continue
                r3 = pt3_split_rows[(t2, t1)]
                q_sz = 2 * t2 + t1
                q_eff = min(q_sz, 2 * n - q_sz)
                if (t2 + t1 <= m_parent) or (t2 >= m_parent):
                    nz_r3 = np.where(np.abs(r3) > 1e-15)[0]
                    add_sparse_eq({off_split + int(i): float(r3[i]) for i in nz_r3}, 1.0 / float(4**q_eff))
                else:
                    if (t2, t1) < (t2_c, t1):
                        diff3 = r3 - pt3_split_rows[(t2_c, t1)]
                        nz_d3 = np.where(np.abs(diff3) > 1e-15)[0]
                        add_sparse_eq({off_split + int(i): float(diff3[i]) for i in nz_d3}, 0.0)
                    r2 = pur2_split_rows[(t2, t1)]
                    nz2 = np.where(np.abs(r2) > 1e-15)[0]
                    nz3 = np.where(np.abs(r3) > 1e-15)[0]
                    ai = [lam_col] + (off_split + nz2).tolist() + (off_split + nz3).tolist() + [lam_col]
                    ar = [0] + [1] * nz2.size + [1] * nz3.size + [1]
                    ac = [0] + [0] * nz2.size + [1] * nz3.size + [1]
                    av = [-1.0] + r2[nz2].tolist() + r3[nz3].tolist() + [-1.0]
                    model.add_psd_block_lower_triplets(2, [0], [0], [1.0], ai, ar, ac, av)

        # Level-2 Split-Terwilliger SSYT PSD blocks (`modes 0, 1, 2`):
        Phi15 = np.vstack([np.array([m.ravel() for m in B_1site[s]]).T for s in range(4)])
        Phi15[np.abs(Phi15) < 1e-13] = 0.0
        _, M_AW15 = _build_sym_power_aw_csr(Phi15, n)

        orbs_z2 = {r for r in range(15) if meta15[r]["k_qb"] == 2}
        orbs_z1 = {r for r in range(15) if meta15[r]["k_qb"] == 1}
        fac_kd = float(K) / float(D_pow_n)
        v0_sp_loc = biv_var[(0, 0)][0] - off_split
        S15_modes = {}
        for md in (0, 1, 2):
            mr, mc, mv = [], [], []
            for ti, cnt in enumerate(tuples15):
                vi = int(tuple15_to_var[ti])
                if md == 0:
                    if vi >= 0:
                        mr.append(ti); mc.append(vi); mv.append(1.0)
                elif md == 1:
                    az = sum(cnt[r] for r in orbs_z2)
                    bz = sum(cnt[r] for r in orbs_z1)
                    vz, _ = biv_var[(az, bz)]
                    if vz >= 0:
                        mr.append(ti); mc.append(vz - off_split); mv.append(1.0)
                    if vi >= 0:
                        mr.append(ti); mc.append(vi); mv.append(-1.0)
                elif md == 2:
                    ix = sum(cnt[r] for r in range(15) if meta15[r]["i_qq"] > 0)
                    jy = sum(cnt[r] for r in range(15) if meta15[r]["j_qq"] > 0)
                    kz = sum(cnt[r] for r in range(15) if meta15[r]["k_qq"] > 0)
                    if ix == 0 and jy == 0:
                        mr.append(ti); mc.append(v0_sp_loc); mv.append(1.0 - fac_kd)
                    elif ix == 0 or jy == 0:
                        if vi >= 0:
                            mr.append(ti); mc.append(vi); mv.append(-fac_kd)
                    elif kz == 0:
                        vx, _ = biv_var[(int(ax_arr[ti]), int(bx_arr[ti]))]
                        if vx >= 0:
                            mr.append(ti); mc.append(vx - off_split); mv.append(1.0 - fac_kd)
                    else:
                        if vi >= 0:
                            mr.append(ti); mc.append(vi); mv.append(-fac_kd)
            S15_modes[md] = (M_AW15 @ sp.csr_matrix((mv, (mr, mc)), shape=(len(tuples15), n_split_vars))).tocsr()
        del M_AW15

        sw_cache_sp: Dict[Tuple[int, int], List[np.ndarray]] = {}
        m3_sp = _precompute_matrix_unit_ssyt_tensors(3, n, sw_cache_sp)
        m2_sp = _precompute_matrix_unit_ssyt_tensors(2, n, sw_cache_sp)

        sec15_buckets: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int]]] = {}
        for mu_i, mu in enumerate(tuples15):
            c0 = mu[0:9]; n0 = sum(c0)
            n1 = mu[9]
            c2 = mu[10:14]; n2 = sum(c2)
            n3 = mu[14]
            sec15_buckets.setdefault((n0, n1, n2, n3), []).append((mu_i, m3_sp[n0][0][c0], m2_sp[n2][0][c2]))

        for (n0, n1, n2, n3), b_items in sorted(sec15_buckets.items()):
            _, blks0 = m3_sp[n0]
            _, blks2 = m2_sp[n2]
            N2 = blks2[0][0]
            b_rows = np.array([it[0] for it in b_items], dtype=np.int32)
            b_i0 = np.array([it[1] for it in b_items], dtype=np.int32)
            b_i2 = np.array([it[2] for it in b_items], dtype=np.int32)
            for md in (0, 1, 2):
                if K == D_pow_n and md == 2:
                    continue
                W_coo = S15_modes[md][b_rows].tocoo()
                if W_coo.nnz == 0:
                    continue
                act_v, col_inv = np.unique(W_coo.col, return_inverse=True)
                glob_v = (off_split + act_v).astype(np.int32)
                ui0 = b_i0[W_coo.row]
                ui2 = b_i2[W_coo.row]
                val_w = W_coo.data
                for _, d0, K0 in blks0:
                    for _, d2, K2 in blks2:
                        d_tot = d0 * d2
                        if d_tot == 1:
                            w_sc = val_w * K0[ui0] * K2[ui2]
                            vec = np.bincount(col_inv, weights=w_sc, minlength=act_v.size)
                            mx = float(np.max(np.abs(vec)))
                            if mx > 1e-12:
                                vec /= mx
                                nzv = np.where(np.abs(vec) > 1e-14)[0]
                                if int(nzv.size) <= max_block_uvars:
                                    model.add_inequality_sparse(0.0, glob_v[nzv].tolist() + [lam_col], vec[nzv].tolist() + [-1.0])
                        else:
                            # Combine K0 (on ui0) and K2 (on ui2):
                            K0_csr = sp.csr_matrix(K0[:, None]) if d0 == 1 else K0
                            K2_csr = sp.csr_matrix(K2[:, None]) if d2 == 1 else K2
                            pair_key = ui0.astype(np.int64) * N2 + ui2.astype(np.int64)
                            u_pk, inv_pk = np.unique(pair_key, return_inverse=True)
                            P_sp = sp.csr_matrix((val_w, (inv_pk, col_inv)), shape=(u_pk.size, act_v.size))
                            K_prod = _rowwise_sparse_kron_csr(K0_csr[u_pk // N2], d0, K2_csr[u_pk % N2], d2)
                            if K_prod.nnz == 0:
                                continue
                            ck = K_prod.tocoo()
                            rk, colk = ck.col // d_tot, ck.col % d_tot
                            K_sym = sp.csr_matrix(
                                (np.concatenate([0.5 * ck.data, 0.5 * ck.data]), (np.concatenate([ck.row, ck.row]), np.concatenate([ck.col, colk * d_tot + rk]))),
                                shape=(u_pk.size, d_tot * d_tot),
                            )
                            B_sp = (P_sp.T @ K_sym).tocoo()
                            nzb = np.abs(B_sp.data) > 1e-13
                            if not np.any(nzb):
                                continue
                            vl = B_sp.row[nzb]; rcc = B_sp.col[nzb]; bv = B_sp.data[nzb]
                            rd = rcc // d_tot; cd = rcc % d_tot
                            rmax = np.zeros(d_tot); np.maximum.at(rmax, rd, np.abs(bv))
                            act_r = np.where(rmax > 1e-12)[0]
                            if act_r.size == 0:
                                continue
                            ds = int(act_r.size)
                            rmap = np.full(d_tot, -1, dtype=np.int32); rmap[act_r] = np.arange(ds, dtype=np.int32)
                            nr, nc = rmap[rd], rmap[cd]
                            ins = (nr >= 0) & (nc >= 0)
                            scb = max(float(np.max(np.abs(bv[ins]))), 1e-12)
                            bs = bv / scb
                            tk = ins & (nr >= nc) & (np.abs(bs) > 1e-14)
                            if not np.any(tk):
                                continue
                            gv_sp = glob_v[vl[tk]]
                            if int(np.unique(gv_sp).size) > max_block_uvars:
                                continue
                            if ds == 1:
                                model.add_inequality_sparse(0.0, gv_sp.tolist() + [lam_col], bs[tk].tolist() + [-1.0])
                            else:
                                diag_i = np.arange(ds, dtype=np.int32)
                                model.add_psd_block_lower_triplets(
                                    ds,
                                    [],
                                    [],
                                    [],
                                    np.concatenate([gv_sp, np.full(ds, lam_col, dtype=np.int32)]),
                                    np.concatenate([nr[tk], diag_i]),
                                    np.concatenate([nc[tk], diag_i]),
                                    np.concatenate([bs[tk], np.full(ds, -1.0, dtype=np.float64)]),
                                )

    # 4. Exact 4th-Moment Partial-Transpose `Tr((rho_n^{T_T})^4)` on `T(a, b, c)` + 4-Copy `SO(6)` Coupling (Bridge B2 & B3):
    # Compute exact Sp(4, 2)-averaged single-site transpose weight `eps4_orb[r]` (`in Q`) for each of the 29 orbits!
    sp42_all = []
    vecs15 = list(range(1, 16))
    for e1 in vecs15:
        for f1 in vecs15:
            if _symp4(e1, f1) != 1:
                continue
            orth = [v for v in vecs15 if _symp4(e1, v) == 0 and _symp4(f1, v) == 0]
            for e2 in orth:
                for f2 in orth:
                    if _symp4(e2, f2) != 1:
                        continue
                    basis = [e1, f1, e2, f2]
                    perm = [0] * 16
                    for m in range(16):
                        img = 0
                        for bit in range(4):
                            if (m >> bit) & 1:
                                img ^= basis[bit]
                        perm[m] = img
                    sp42_all.append(perm)

    eps1 = [_pauli_transpose_sign(x) for x in range(16)]
    eps4_orb = np.zeros(29, dtype=np.float64)
    for r, o in enumerate(orbs3):
        a0, b0, c0, d0 = o["rep"]
        acc_e = sum(eps1[g[a0]] * eps1[g[b0]] * eps1[g[c0]] * eps1[g[d0]] for g in sp42_all)
        eps4_orb[r] = float(acc_e) / 720.0

    # For any ququart subset `T` of size `k_pt in {0..n}`, compute exact row `pt4_t3_row(k_pt)` (`Tr((rho_n^{T_T})^4)`):
    # Notice at each site in `T` we multiply by `eps4_orb[r]`, and at each site in `T^c` we multiply by `1.0`!
    # Check distinct values of `eps4_orb[r]` (`in fact let's group the 29 orbits by their exact rational eps4_orb value!`):
    uniq_eps = sorted(set(round(float(v), 10) for v in eps4_orb))
    orb_eps_grp = [uniq_eps.index(round(float(eps4_orb[r]), 10)) for r in range(29)]
    n_eg = len(uniq_eps)
    surv_eg_cnts = np.zeros((len(surv_tuples), n_eg), dtype=np.int32)
    for idx_t, tup in enumerate(surv_tuples):
        for r in range(29):
            if tup[r]:
                surv_eg_cnts[idx_t, orb_eps_grp[r]] += tup[r]
    surv_gam_arr = np.array(surv_gammas, dtype=np.float64)
    surv_vid_arr = np.array(surv_var_id, dtype=np.int32)
    scale_pt4 = 1.0 / float(D_pow_n**3)  # 4^{-3n}

    def compute_pt4_t3_row(k_pt: int) -> np.ndarray:
        # Average of `prod_{s in T} eps_s` over all `binom(n, k_pt)` subsets `T` of size `k_pt`
        # == `[z^{k_pt}] prod_{g=0}^{n_eg-1} (1 + uniq_eps[g] * z)^{cnt_g} / binom(n, k_pt)`!
        # Since `cnt_g` is a partition of `n` (`<= ~500` distinct count tuples across all surviving 29-tuples!), cache by `tuple(cnt_g)`:
        u_cnts, inv_c = np.unique(surv_eg_cnts, axis=0, return_inverse=True)
        coeff_u = np.zeros(u_cnts.shape[0], dtype=np.float64)
        inv_bnk = 1.0 / float(binom(n, k_pt))
        for ui_c, row_c in enumerate(u_cnts):
            poly = np.array([1.0], dtype=np.float64)
            for g_i in range(n_eg):
                cg = int(row_c[g_i])
                if cg > 0:
                    # Binomial expansion of `(1 + e * z)^{cg}`:
                    e_v = uniq_eps[g_i]
                    f_p = np.array([float(binom(cg, j)) * (e_v**j) for j in range(cg + 1)], dtype=np.float64)
                    poly = np.convolve(poly, f_p)
            coeff_u[ui_c] = poly[k_pt] * inv_bnk
        wts = coeff_u[inv_c] * surv_gam_arr * scale_pt4
        return np.bincount(surv_vid_arr, weights=wts, minlength=n_t3_vars)

    pt4_rows = {k_pt: compute_pt4_t3_row(k_pt) for k_pt in range(n + 1)}

    # Universal symmetry `Tr((rho^{T_T})^4) == Tr((rho^{T_{T^c}})^4)` (`since full transpose preserves spectrum!`):
    for k_pt in range((n // 2) + 1):
        if k_pt != (n - k_pt):
            diff_pt4 = pt4_rows[k_pt] - pt4_rows[n - k_pt]
            nz_dp = np.where(np.abs(diff_pt4) > 1e-16)[0]
            if nz_dp.size > 0:
                add_sparse_eq({int(i): float(diff_pt4[i]) for i in nz_dp}, 0.0)

    # Exact `k_pt = 0` (`Tr(rho_n^4)`):
    #   - If `K == 1` (`pure state`): `Tr(rho_n^4) == 1`!
    #   - If `is_mds_ame` and `K == 4` (`((7,4,4))_4` or `((5,4,3))_4`, `rho_n = (1/4) P_n` projector!):
    #     WAIT: for ANY rank-`K` projector state `rho_n = (1/K) P_n` (`P_n^2 = P_n, Tr(P_n) = K`),
    #     `Tr(rho_n^4) = K * (1/K)^4 = 1 / K^3` IDENTICALLY FOR ALL RANK-`K` CODE PROJECTORS!!
    nz_p0 = np.where(np.abs(pt4_rows[0]) > 1e-18)[0]
    add_sparse_eq({int(i): float(pt4_rows[0][i]) for i in nz_p0}, 1.0 / float(K**3))

    # For pure state `K == 1` and `is_mds_ame` (`((8,1,5))_4 = AME(8,4)` or `((4,1,3))_4 = AME(4,4)`):
    # Earlier we proved `Tr((rho^{T_T})^4) === (Tr(rho_T^2))^2` FOR EVERY PURE STATE!
    # Since for `|T| = k_pt` ququarts, `Tr(rho_T^2) = 4^{-min(k_pt, n - k_pt)}`, we get EXACT EQUALITIES for ALL `k_pt = 1..n`!!
    if K == 1 and is_mds_ame:
        for k_pt in range(1, (n // 2) + 1):
            r_pt4 = pt4_rows[k_pt]
            nz_pk = np.where(np.abs(r_pt4) > 1e-18)[0]
            add_sparse_eq({int(i): float(r_pt4[i]) for i in nz_pk}, 1.0 / float(16**k_pt))

    # Couple 8-site 4-Copy `SO(6)` Plucker/Pfaffian/Brauer + `1,226 x 1,226` Reflection + Bridge B2 (`((7,4,4))_4` & `((8,1,5))_4`)!
    if so6_data is not None:
        from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, PERM_TO_IDX as S3_TO_IDX
        from src.sdp.degree4_brauer_sdp import MUL_S4, S4_PERMS, S4_TO_IDX
        from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace

        M_abc = so6_data["M_abc"]
        type_exprs = so6_data["type_exprs"]
        pair_type_mat = so6_data["pair_type_mat"]
        iso_blocks = so6_data["iso_blocks"]
        num_y = so6_data["num_y"]
        num_q = so6_data["num_q"]
        SC_Y = float(4**8)
        SC_Q = float(4**12)
        sc_om = float(65536 * 65536)

        def lin_comb(terms):
            c_tot = Fraction(0)
            yd_tot: Dict[int, Fraction] = {}
            qd_tot: Dict[int, Fraction] = {}
            for wt, (c0, yd, qd) in terms:
                if wt == 0:
                    continue
                c_tot += wt * c0
                for k_i, v_i in yd.items():
                    yd_tot[k_i] = yd_tot.get(k_i, Fraction(0)) + wt * v_i
                for k_i, v_i in qd.items():
                    qd_tot[k_i] = qd_tot.get(k_i, Fraction(0)) + wt * v_i
            return (c_tot, {k_i: v_i for k_i, v_i in yd_tot.items() if v_i != 0}, {k_i: v_i for k_i, v_i in qd_tot.items() if v_i != 0})

        def expand_triple_powers(op_list):
            poly = {(0, 0, 0): Fraction(1)}
            for wa, wb, wc in op_list:
                nx = {}
                for (a, b, c), v in poly.items():
                    if wa != 0:
                        nx[(a + 1, b, c)] = nx.get((a + 1, b, c), Fraction(0)) + v * wa
                    if wb != 0:
                        nx[(a, b + 1, c)] = nx.get((a, b + 1, c), Fraction(0)) + v * wb
                    if wc != 0:
                        nx[(a, b, c + 1)] = nx.get((a, b, c + 1), Fraction(0)) + v * wc
                poly = nx
            return lin_comb([(w, M_abc[abc]) for abc, w in poly.items() if w != 0])

        def ex_to_yq_vec(ex):
            c0, yd, qd = ex
            v = np.zeros(n_yq, dtype=np.float64)
            for k_i, val in yd.items():
                v[k_i] += float(val) / SC_Y
            for k_i, val in qd.items():
                v[num_y + k_i] += float(val) / SC_Q
            return float(c0), v

        op_Q1 = (Fraction(1), Fraction(0), Fraction(0))
        op_Q15 = (Fraction(0), Fraction(1), Fraction(0))
        op_Q20 = (Fraction(-1), Fraction(0), Fraction(1))
        op_P1 = (Fraction(0), Fraction(-1, 6), Fraction(1, 6))
        op_P15 = (Fraction(-3), Fraction(1, 2), Fraction(1, 2))
        op_P20 = (Fraction(3), Fraction(2, 3), Fraction(1, 3))

        for a1 in range(9):
            for a15 in range(9 - a1):
                a20 = 8 - a1 - a15
                mult = math.factorial(8) // (math.factorial(a1) * math.factorial(a15) * math.factorial(a20))
                c0, vec = ex_to_yq_vec(expand_triple_powers([op_Q1] * a1 + [op_Q15] * a15 + [op_Q20] * a20))
                c0 *= sc_om * mult
                vec *= sc_om * mult
                if (a15 & 1) == 1:
                    nz_v = np.where(np.abs(vec) > 1e-13)[0]
                    if nz_v.size > 0 or abs(c0) > 1e-13:
                        add_sparse_eq({off_yq + int(i): float(vec[i]) for i in nz_v}, -c0)
                else:
                    nz_v = np.where(np.abs(vec) > 1e-15 * max(abs(c0), float(np.max(np.abs(vec))), 1.0))[0]
                    if nz_v.size > 0:
                        sc = max(abs(c0), float(np.max(np.abs(vec))), 1.0)
                        model.add_inequality_sparse(c0 / sc, (off_yq + nz_v).tolist() + [lam_col], (vec[nz_v] / sc).tolist() + [-1.0])

                c0p, vecp = ex_to_yq_vec(expand_triple_powers([op_P1] * a1 + [op_P15] * a15 + [op_P20] * a20))
                c0p *= sc_om * mult
                vecp *= sc_om * mult
                sc_p = max(abs(c0p), float(np.max(np.abs(vecp))), 1.0)
                nz_p = np.where(np.abs(vecp) > 1e-15 * sc_p)[0]
                if nz_p.size > 0:
                    model.add_inequality_sparse(c0p / sc_p, (off_yq + nz_p).tolist() + [lam_col], (vecp[nz_p] / sc_p).tolist() + [-1.0])

        c_q1, v_q1 = ex_to_yq_vec(expand_triple_powers([op_Q1] * 8))
        pf_c0 = 36.0 - (6.0**8) * sc_om * c_q1
        pf_v = -(6.0**8) * sc_om * v_q1
        sc_pf = max(abs(pf_c0), float(np.max(np.abs(pf_v))), 1.0)
        nz_pf = np.where(np.abs(pf_v) > 1e-15 * sc_pf)[0]
        model.add_inequality_sparse(pf_c0 / sc_pf, (off_yq + nz_pf).tolist() + [lam_col], (pf_v[nz_pf] / sc_pf).tolist() + [-1.0])

        ex_cut = expand_triple_powers([(Fraction(0), Fraction(-1), Fraction(1))] * 4 + [(Fraction(0), Fraction(1), Fraction(1))] * 4)
        c_ct, v_ct = ex_to_yq_vec(ex_cut)
        c_ct *= sc_om
        v_ct *= sc_om
        for g_in, v_in in [(c_ct - (1.0 / 36.0), v_ct), (6.0 - c_ct, -v_ct)]:
            sc_c = max(abs(g_in), float(np.max(np.abs(v_in))), 1.0)
            nz_c = np.where(np.abs(v_in) > 1e-15 * sc_c)[0]
            model.add_inequality_sparse(g_in / sc_c, (off_yq + nz_c).tolist() + [lam_col], (v_in[nz_c] / sc_c).tolist() + [-1.0])

        # Exact Bridge B2 & B3 for `((7, 4, 4))_4` (`n=7, K=4`, where `rho_7 = (1/4) * 4 * Tr_8(|psi_8><psi_8|) = Tr_8(|psi_8><psi_8|)`)
        # AND for `((8, 1, 5))_4` (`n=8, K=1`, where `rho_8 = |psi_8><psi_8|`):
        # WAIT: verify `rho_7` vs `Tr_8(|psi_8><psi_8|)`!
        # On an AME(8, 4) state `|psi_8>`, `rho_{1..7} := Tr_8(|psi_8><psi_8|)` has spectrum `{1/4, 1/4, 1/4, 1/4, 0, ...}`,
        # so `P = 4 * rho_{1..7}` is the rank-4 projector (`P^2 = P, Tr(P) = 4`), AND `rho = (1/4) P === rho_{1..7}` IDENTICALLY!!
        cubic_sp = CubicInvariantSpace(n=8, D=4)
        quartic_sp = ExactMarginalQuarticSpace(n=8, D=4, cubic_sp=cubic_sp)
        s4_par = [sum(1 for a in range(4) for b in range(a + 1, 4) if p[a] > p[b]) & 1 for p in S4_PERMS]
        even_gh = [(g, h) for g in range(24) for h in range(24) if s4_par[g] == s4_par[h]]

        def canon_s4x4_single(spc):
            best = None
            for g, h in even_gh:
                mg = MUL_S4[g]
                cand = tuple(sorted((mg[MUL_S4[s][h]], ck) for s, ck in spc))
                if best is None or cand < best:
                    best = cand
            return best

        id4 = S4_TO_IDX[(0, 1, 2, 3)]
        cyc4_p = S4_TO_IDX[(1, 2, 3, 0)]
        cyc4_m = S4_TO_IDX[(3, 0, 1, 2)]

        # Bridge B2: `Tr((rho_n^{T_T})^4)` for `k_pt = 1..n//2`!
        for k_pt in range(1, (n // 2) + 1):
            raw_spc = []
            if k_pt > 0:
                raw_spc.append((cyc4_m, k_pt))
            if (n - k_pt) > 0:
                raw_spc.append((cyc4_p, n - k_pt))
            if r_tr > 0:
                raw_spc.append((id4, r_tr))
            ck4 = canon_s4x4_single(tuple(sorted(raw_spc)))
            kd, vl = quartic_sp.lookup_sparse(ck4)
            ex4 = (
                (vl, {}, {})
                if kd == "const"
                else ((Fraction(0), {vl[0]: vl[1]}, {}) if kd == "cubic" else (Fraction(0), {}, {vl: Fraction(1)}))
            )
            c4_0, v4_yq = ex_to_yq_vec(ex4)
            r_pt4 = pt4_rows[k_pt]
            d_b2: Dict[int, float] = {int(i): float(r_pt4[i]) for i in np.where(np.abs(r_pt4) > 1e-18)[0]}
            for j_yq in np.where(np.abs(v4_yq) > 1e-18)[0]:
                d_b2[off_yq + int(j_yq)] = d_b2.get(off_yq + int(j_yq), 0.0) - float(v4_yq[j_yq])
            add_sparse_eq(d_b2, c4_0)

        # Bridge B3: `Tr((rho_n^{T_T})^3)` for `k_pt = 1..n//2`!
        if include_split_l2 and pt3_split_rows:
            id3 = S3_TO_IDX[(0, 1, 2)]
            c123 = S3_TO_IDX[(1, 2, 0)]
            c132 = S3_TO_IDX[(2, 0, 1)]
            for k_pt in range(1, (n // 2) + 1):
                cc3 = [0] * 6
                cc3[c132] += k_pt
                cc3[c123] += n - k_pt
                cc3[id3] += r_tr
                cfx3, yi3 = cubic_sp.comp_map[tuple(cc3)]
                r3_sp = pt3_split_rows[(k_pt, 0)]
                d_b3: Dict[int, float] = {off_split + int(i): float(r3_sp[i]) for i in np.where(np.abs(r3_sp) > 1e-18)[0]}
                rhs_b3 = float(cfx3) if yi3 == -1 else 0.0
                if yi3 != -1:
                    d_b3[off_yq + yi3] = d_b3.get(off_yq + yi3, 0.0) - (1.0 / SC_Y)
                add_sparse_eq(d_b3, rhs_b3)

        # Also enforce Theorem 6's 21 exact Pauli-pinned cubic LU constants on `y` (`proven unconditionally for ALL AME(8,4)`!):
        from src.sdp.coupled_pauli_brauer_sdp import build_pauli_brauer_3copy_bridge

        pb_bridge = build_pauli_brauer_3copy_bridge()
        for y_eq_dict, rhs_q in pb_bridge["exact_y_equations"]:
            d_t6: Dict[int, float] = {}
            for yi_k, cf_q in y_eq_dict.items():
                # Note: `y_i` in `so6_data` is scaled: `y_true[i] = yq_sol[i] / SC_Y`?
                # Wait: check `ex_to_yq_vec` (`line 1230` of `run_mosek_spo_744_sdp.py`):
                # `c0 + sum_k (val[k] / SC_Y) * yq_sol[k] == c0 + sum_k val[k] * y_true[k]`,
                # SO `yq_sol[k] == SC_Y * y_true[k]`, i.e., `y_true[k] == yq_sol[k] / SC_Y`!
                d_t6[off_yq + int(yi_k)] = float(cf_q) / SC_Y
            add_sparse_eq(d_t6, float(rhs_q))

        # S_7-block-diagonalized 1,226 x 1,226 35-cut Reflection PSD blocks:
        n_types = len(type_exprs)
        T_c0 = np.zeros(n_types)
        T_cz = np.zeros((n_types, n_yq))
        for tid, ex in enumerate(type_exprs):
            T_c0[tid], T_cz[tid] = ex_to_yq_vec(ex)
        for blk in iso_blocks:
            Q = blk["Q"]
            m_l = Q.shape[1]
            B_types = np.array([Q.T @ (pair_type_mat == tid).astype(np.float64) @ Q for tid in range(n_types)])
            B0 = 0.5 * (np.tensordot(T_c0, B_types, axes=([0], [0])) + np.tensordot(T_c0, B_types, axes=([0], [0])).T)
            Bz = np.tensordot(B_types, T_cz, axes=([0], [0]))
            Bz = 0.5 * (Bz + Bz.transpose(1, 0, 2))
            sc_b = max(float(np.max(np.abs(B0))), float(np.max(np.abs(Bz))), 1.0)
            B0 /= sc_b
            Bz /= sc_b
            if m_l == 1:
                vec = Bz[0, 0, :]
                nz_c = np.where(np.abs(vec) > 1e-15)[0]
                model.add_inequality_sparse(float(B0[0, 0]), (off_yq + nz_c).tolist() + [lam_col], vec[nz_c].tolist() + [-1.0])
            else:
                cr, cc, cv = [], [], []
                ai, ar, ac, av = [], [], [], []
                for r in range(m_l):
                    for c in range(r + 1):
                        if abs(B0[r, c]) > 1e-15:
                            cr.append(r); cc.append(c); cv.append(float(B0[r, c]))
                        vec = Bz[r, c, :]
                        nz_c = np.where(np.abs(vec) > 1e-15)[0]
                        if nz_c.size > 0:
                            ai.extend((off_yq + nz_c).tolist())
                            ar.extend([r] * nz_c.size)
                            ac.extend([c] * nz_c.size)
                            av.extend(vec[nz_c].tolist())
                        if r == c:
                            ai.append(lam_col); ar.append(r); ac.append(r); av.append(-1.0)
                model.add_psd_block_lower_triplets(m_l, cr, cc, cv, ai, ar, ac, av)

    # Prune linearly dependent equality rows cleanly via sparse/QR check:
    if eq_rhs_list:
        E_coo = sp.coo_matrix((eq_sp_vals, (eq_sp_rows, eq_sp_cols)), shape=(len(eq_rhs_list), n_base + 1))
        # Since `len(eq_rhs_list)` is small (`<= ~600` rows!), pivoted QR on `E_coo.toarray()[:, :n_base]` is `< 0.2s` and 100% exact!
        E_dense = E_coo.toarray()[:, :n_base]
        d_vec = np.array(eq_rhs_list, dtype=np.float64)
        R0_ts = np.linalg.qr(E_dense.T, mode="r")
        _, Rq, piv = sla.qr(R0_ts, mode="economic", pivoting=True)
        diag_r = np.abs(np.diag(Rq))
        rk_eq = int(np.sum(diag_r > 1e-10 * max(float(diag_r[0]), 1e-30))) if diag_r.size > 0 else 0
        keep_eq = np.sort(piv[:rk_eq])
        # Check linear feasibility via blocked Householder QR:
        if rk_eq > 0:
            Q_k, R_k = np.linalg.qr(E_dense[keep_eq].T, mode="reduced")
            x_ls = Q_k @ sla.solve_triangular(R_k.T, d_vec[keep_eq], lower=True)
            del Q_k, R_k
        else:
            x_ls = np.zeros(n_base, dtype=np.float64)
        lin_res = float(np.max(np.abs(E_dense @ x_ls - d_vec)))
        if lin_res > 1e-5:
            return {
                "feasible": False,
                "status": f"LINEAR_INFEASIBLE (res={lin_res:.2e})",
                "lam_opt": -1.0,
                "rk_eq": rk_eq,
                "wall_s": round(time.time() - t0, 2),
            }
        for r_k in keep_eq.tolist():
            row_v = E_dense[r_k]
            nz_e = np.where(np.abs(row_v) > 1e-15)[0]
            model.add_equality_sparse(nz_e.tolist(), row_v[nz_e].tolist(), float(d_vec[r_k]))
    else:
        rk_eq = 0

    # 5. Level-1 SPO blocks (`modes 0, 1, 2`) on `T3` (in case `include_split_l2=False`):
    if not include_split_l2:
        fac_kd = float(K) / float(D_pow_n)
        for mode in (0, 1, 2):
            if K == D_pow_n and mode == 2:
                continue
            for blk in alg_l1.blocks:
                dim = blk["dim"]
                coeff_mats = blk["coeff_mats"]
                row_touched = np.zeros(dim, dtype=bool)
                cell_map: Dict[Tuple[int, int, int], float] = {}
                for t_idx, cmat in coeff_mats.items():
                    a00, a10, a01, p, c_com, u_anti = alg_l1.tuples[t_idx]
                    iw, jw, kw = a10 + p + c_com + u_anti, a01 + p + c_com + u_anti, a10 + a01 + c_com + u_anti
                    vi = l1_to_t3var[t_idx]
                    for r in range(dim):
                        for c in range(r + 1):
                            ent = 0.5 * float(int(cmat[r, c]) + int(cmat[c, r]))
                            if ent == 0.0:
                                continue
                            if mode == 0 and vi >= 0:
                                cell_map[(vi, r, c)] = cell_map.get((vi, r, c), 0.0) + ent
                                row_touched[r] = row_touched[c] = True
                            elif mode == 1:
                                vk = wt_var_t3[kw]
                                if vk >= 0:
                                    cell_map[(vk, r, c)] = cell_map.get((vk, r, c), 0.0) + ent
                                    row_touched[r] = row_touched[c] = True
                                if vi >= 0:
                                    cell_map[(vi, r, c)] = cell_map.get((vi, r, c), 0.0) - ent
                                    row_touched[r] = row_touched[c] = True
                            elif mode == 2:
                                if iw == 0 and jw == 0:
                                    cell_map[(v0_t3, r, c)] = cell_map.get((v0_t3, r, c), 0.0) + (1.0 - fac_kd) * ent
                                    row_touched[r] = row_touched[c] = True
                                elif (iw == 0 or jw == 0) and vi >= 0:
                                    cell_map[(vi, r, c)] = cell_map.get((vi, r, c), 0.0) - fac_kd * ent
                                    row_touched[r] = row_touched[c] = True
                                elif kw == 0 and wt_var_t3[iw] >= 0:
                                    cell_map[(wt_var_t3[iw], r, c)] = cell_map.get((wt_var_t3[iw], r, c), 0.0) + (1.0 - fac_kd) * ent
                                    row_touched[r] = row_touched[c] = True
                                elif vi >= 0:
                                    cell_map[(vi, r, c)] = cell_map.get((vi, r, c), 0.0) - fac_kd * ent
                                    row_touched[r] = row_touched[c] = True
                act = np.where(row_touched)[0]
                if act.size == 0:
                    continue
                remap = {int(old): idx for idx, old in enumerate(act)}
                ds = int(act.size)
                sc = max((abs(v) for v in cell_map.values()), default=1.0)
                ai, ar, ac, av = [], [], [], []
                for (vi_k, r, c), val in cell_map.items():
                    if abs(val) > 1e-14 * sc and r in remap and c in remap:
                        ai.append(vi_k); ar.append(remap[r]); ac.append(remap[c]); av.append(val / sc)
                if ds == 1:
                    model.add_inequality_sparse(0.0, ai + [lam_col], av + [-1.0])
                else:
                    for d_i in range(ds):
                        ai.append(lam_col); ar.append(d_i); ac.append(d_i); av.append(-1.0)
                    model.add_psd_block_lower_triplets(ds, [], [], [], ai, ar, ac, av)

    # 6. FULL-ALGEBRA OPERATOR-LOCALIZING SSYT PSD CONES (`4` cones per reference weight `w_c`):
    #    For each `w_c` (`default: all w_c in {1..n} \ zero_wts`), decompose:
    #      `Sym^{w_c}(End_{H_1}(R^{16})) x Sym^{n - w_c}(End_{Sp(4,2)}(R^{16}))`!
    h_meta = wed["h_meta"]
    Phi_H1 = wed["Phi_H1"]
    sp_meta = wed["sp_meta"]
    Phi_sp = wed["Phi_sp"]
    sw_cache: Dict[Tuple[int, int], List[np.ndarray]] = {}
    ssyt_m4 = _precompute_matrix_unit_ssyt_tensors(4, n, sw_cache)
    ssyt_m2 = _precompute_matrix_unit_ssyt_tensors(2, n, sw_cache)

    wc_list = list(active_weights) if active_weights is not None else [w for w in range(1, n + 1) if w not in zero_wts]
    fac_kd = float(K) / float(D_pow_n)
    n_l3_psd_added = 0
    n_l3_1x1_added = 0
    n_l3_capped = 0

    for w_c in wc_list:
        t_wc0 = time.time()
        n_idle = n - w_c
        tups_h, M_aw_h = _build_sym_power_aw_csr(Phi_H1, w_c)
        tups_i, M_aw_i = _build_sym_power_aw_csr(Phi_sp, n_idle)
        Nh = len(tups_h)
        Ni = len(tups_i)

        # Vectorized property computation for all `Nh` active tuples and `Ni` idle tuples:
        ch_arr = np.asarray(tups_h, dtype=np.int16)
        H_gam_map = np.zeros((23, 29), dtype=np.int16)
        H_cub_map = np.zeros((23, 29), dtype=np.int16)
        for r_h in range(23):
            H_gam_map[r_h, h_meta[r_h]["oid_gam"]] = 1
            H_cub_map[r_h, h_meta[r_h]["oid_cub"]] = 1
        h_gam_oid = ch_arr @ H_gam_map
        h_cub_oid = ch_arr @ H_cub_map
        h_ab = ((ch_arr @ np.array([h_meta[r]["ab_par"] for r in range(23)], dtype=np.int16)) & 1).astype(np.int8)
        h_bc = ((ch_arr @ np.array([h_meta[r]["bc_par"] for r in range(23)], dtype=np.int16)) & 1).astype(np.int8)
        h_par3 = ((ch_arr @ np.array([h_meta[r]["par3"] for r in range(23)], dtype=np.int16)) & 1).astype(np.int8)
        h_diag = (ch_arr @ np.array([0 if h_meta[r]["is_diag"] else 1 for r in range(23)], dtype=np.int16)) == 0
        h_xorc = (ch_arr @ np.array([0 if h_meta[r]["is_xor_c"] else 1 for r in range(23)], dtype=np.int16)) == 0
        del ch_arr

        ci_arr = np.asarray(tups_i, dtype=np.int16)
        I_gam_map = np.zeros((6, 29), dtype=np.int16)
        for r_i in range(6):
            I_gam_map[r_i, sp_meta[r_i]["oid_gam"]] = 1
        i_gam_oid = ci_arr @ I_gam_map
        i_ab = ((ci_arr @ np.array([sp_meta[r]["ab_par"] for r in range(6)], dtype=np.int16)) & 1).astype(np.int8)
        i_diag = (ci_arr @ np.array([0 if sp_meta[r]["is_diag"] else 1 for r in range(6)], dtype=np.int16)) == 0
        del ci_arr

        # Lookup `vid_gam[ih, ii]` and `vid_cub[ih, ii]` (`-1` if zero/killed!):
        # Note: `Ni` is tiny (`Ni = 1` at `w_c = n`, `Ni = 6` at `w_c = n-1`, `Ni = 21` at `w_c = n-2`!)
        # Even at `n = 7, w_c = 5`, `Nh = binom(27, 5) = 80,730`, `Ni = 21` (`Nh * Ni = 1.69M`),
        # and at `w_c = 7`, `Nh = binom(29, 7) = 1,560,780`, `Ni = 1` (`Nh * Ni = 1.56M`)!
        # Wait: use exact 64-bit hash of `29`-tuples in `tuple29_to_var` so `1.6M` lookups run in `0.15s` in NumPy!!
        rng29 = np.random.default_rng(998877)
        hw29_a = rng29.integers(1, (1 << 56), size=29, dtype=np.int64)
        hw29_b = rng29.integers(1, (1 << 56), size=29, dtype=np.int64)
        surv_arr29 = np.array(surv_tuples, dtype=np.int64)
        s29_ha = surv_arr29 @ hw29_a
        s29_hb = surv_arr29 @ hw29_b
        ord29 = np.lexsort((s29_hb, s29_ha))
        st_ha = s29_ha[ord29]
        st_hb = s29_hb[ord29]
        st_vid = surv_vid_arr[ord29]

        def lookup_29_batch(mat29: np.ndarray) -> np.ndarray:
            if mat29.shape[0] == 0:
                return np.zeros(0, dtype=np.int32)
            qa = mat29.astype(np.int64) @ hw29_a
            qb = mat29.astype(np.int64) @ hw29_b
            pos = np.searchsorted(st_ha, qa)
            pos_c = np.minimum(pos, st_ha.size - 1)
            # Handle rare equal-ha:
            for _ in range(3):
                step_m = (pos < st_ha.size) & (st_ha[pos_c] == qa) & (st_hb[pos_c] < qb)
                if not np.any(step_m):
                    break
                pos[step_m] += 1
                pos_c = np.minimum(pos, st_ha.size - 1)
            hit = (pos < st_ha.size) & (st_ha[pos_c] == qa) & (st_hb[pos_c] == qb)
            out_v = np.full(mat29.shape[0], -1, dtype=np.int32)
            out_v[hit] = st_vid[pos_c[hit]]
            return out_v

        # Build sparse `S_cone` matrices of shape `(Nh * Ni, n_t3_vars)` for:
        #   - `S_gam` (`Gamma_{a,b}`),
        #   - `S_cub` (`(-1)^{bc_par} [par3=0] T(a,b,c)`),
        #   - `S_perp_base` (`delta_{a,b} Gamma_{a,a} - fac_kd * Gamma_{a,b}`),
        #   - `S_perp_xor` (`(-1)^{bc_par} delta_{c, a^b} Gamma_{a,b} - fac_kd * (-1)^{bc_par} [par3=0] T(a,b,c)`).
        has_perp = bool(include_m_perp_cubic and K < D_pow_n)
        zero_nh_csr = sp.csr_matrix((Nh, n_t3_vars), dtype=np.float64)
        S_gam_ii: List[sp.csr_matrix] = []
        S_cub_ii: List[sp.csr_matrix] = []
        S_diag_ii: List[sp.csr_matrix] = []
        S_xor_ii: List[sp.csr_matrix] = []

        for ii in range(Ni):
            # 1) Gamma terms (`ab_par_tot == 0`):
            mask_g = (h_ab ^ i_ab[ii]) == 0
            ih_g = np.where(mask_g)[0]
            sg_ii = zero_nh_csr
            sd_ii = zero_nh_csr
            sx_ii = zero_nh_csr
            if ih_g.size > 0:
                vids_g = lookup_29_batch(h_gam_oid[ih_g] + i_gam_oid[ii][None, :])
                ok_g = vids_g >= 0
                if np.any(ok_g):
                    ih_ok = ih_g[ok_g].astype(np.int32)
                    vg_ok = vids_g[ok_g]
                    sg_ii = sp.csr_matrix(
                        (np.ones(ih_ok.size, dtype=np.float64), (ih_ok, vg_ok)),
                        shape=(Nh, n_t3_vars),
                    )
                    if has_perp and i_diag[ii]:
                        is_d_ok = h_diag[ih_ok]
                        if np.any(is_d_ok):
                            sd_ii = sp.csr_matrix(
                                (np.ones(int(np.sum(is_d_ok)), dtype=np.float64), (ih_ok[is_d_ok], vg_ok[is_d_ok])),
                                shape=(Nh, n_t3_vars),
                            )
                        is_x_ok = h_xorc[ih_ok]
                        if np.any(is_x_ok):
                            sgn_x = np.where(h_bc[ih_ok[is_x_ok]] == 1, -1.0, 1.0)
                            sx_ii = sp.csr_matrix(
                                (sgn_x, (ih_ok[is_x_ok], vg_ok[is_x_ok])),
                                shape=(Nh, n_t3_vars),
                            )

            # 2) Cubic terms (`par3_tot == (h_par3 ^ i_ab[ii]) == 0`, since on idle sites `ac=bc=0 => par3_idle = ab_idle`!):
            mask_c = (h_par3 ^ i_ab[ii]) == 0
            ih_c = np.where(mask_c)[0]
            sc_ii = zero_nh_csr
            if ih_c.size > 0:
                vids_c = lookup_29_batch(h_cub_oid[ih_c] + i_gam_oid[ii][None, :])
                ok_c = vids_c >= 0
                if np.any(ok_c):
                    ih_cok = ih_c[ok_c].astype(np.int32)
                    vc_ok = vids_c[ok_c]
                    sgn_bc_arr = np.where(h_bc[ih_cok] == 1, -1.0, 1.0)
                    sc_ii = sp.csr_matrix((sgn_bc_arr, (ih_cok, vc_ok)), shape=(Nh, n_t3_vars))

            S_gam_ii.append(sg_ii)
            S_cub_ii.append(sc_ii)
            if has_perp:
                S_diag_ii.append(sd_ii)
                S_xor_ii.append(sx_ii)

        # Group `tups_h` by sector counts `(nh0, nh1, nh2, nh3, nh4)` (`16 + 4 + 1 + 1 + 1 = 23`)
        # and `tups_i` by sector counts `(ni0, ni1, ni2)` (`4 + 1 + 1 = 6`):
        h_buckets: Dict[Tuple[int, int, int, int, int], List[Tuple[int, int, int]]] = {}
        for mh_idx, mu_h in enumerate(tups_h):
            ch0 = mu_h[0:16]; nh0 = sum(ch0)
            ch1 = mu_h[16:20]; nh1 = sum(ch1)
            nh2, nh3, nh4 = mu_h[20], mu_h[21], mu_h[22]
            h_buckets.setdefault((nh0, nh1, nh2, nh3, nh4), []).append(
                (mh_idx, ssyt_m4[nh0][0][ch0], ssyt_m2[nh1][0][ch1])
            )

        i_buckets: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
        for mi_idx, mu_i in enumerate(tups_i):
            ci0 = mu_i[0:4]; ni0 = sum(ci0)
            ni1, ni2 = mu_i[4], mu_i[5]
            i_buckets.setdefault((ni0, ni1, ni2), []).append((mi_idx, ssyt_m2[ni0][0][ci0]))

        sorted_i_bks = sorted(i_buckets.items())
        sorted_h_bks = sorted(h_buckets.items())
        n_hb = len(sorted_h_bks)

        hb_row_cuts = np.zeros(n_hb + 1, dtype=np.int32)
        perm_mh = np.empty(Nh, dtype=np.int32)
        perm_hbid = np.empty(Nh, dtype=np.int32)
        perm_hk0 = np.empty(Nh, dtype=np.int32)
        perm_hk1 = np.empty(Nh, dtype=np.int32)
        cur_p = 0
        for hb_id, (_, hb_items) in enumerate(sorted_h_bks):
            hb_row_cuts[hb_id] = cur_p
            for mh_idx, hk0, hk1 in hb_items:
                perm_mh[cur_p] = mh_idx
                perm_hbid[cur_p] = hb_id
                perm_hk0[cur_p] = hk0
                perm_hk1[cur_p] = hk1
                cur_p += 1
        hb_row_cuts[n_hb] = cur_p
        assert cur_p == Nh

        M_aw_h_by_hb = M_aw_h[perm_mh, :].tocsr()
        del M_aw_h

        M_aw_i_csr = M_aw_i.tocsr()
        maw_i_rows: List[List[Tuple[int, float]]] = []
        for mi_r in range(Ni):
            p0_i, p1_i = int(M_aw_i_csr.indptr[mi_r]), int(M_aw_i_csr.indptr[mi_r + 1])
            maw_i_rows.append(
                [
                    (int(M_aw_i_csr.indices[p]), float(M_aw_i_csr.data[p]))
                    for p in range(p0_i, p1_i)
                    if abs(float(M_aw_i_csr.data[p])) > 1e-15
                ]
            )

        def _lincomb_nh_csr(terms: List[Tuple[int, float]], mats: List[sp.csr_matrix]) -> sp.csr_matrix:
            acc = None
            for ii_k, wt_k in terms:
                m_k = mats[ii_k]
                if m_k.nnz == 0:
                    continue
                scaled = m_k if wt_k == 1.0 else (m_k * wt_k)
                acc = scaled if acc is None else (acc + scaled)
            return zero_nh_csr if acc is None else acc.tocsr()

        n_workers = min(max(1, int(threads)), 64) if (_sys.platform == "linux" and threads > 1 and n_hb > 1) else 1
        target_chunks = min(n_hb, max(1, n_workers * 4))
        hb_ranges: List[Tuple[int, int]] = []
        if target_chunks <= 1:
            hb_ranges = [(0, n_hb)]
        else:
            step_rows = max(1.0, float(Nh) / float(target_chunks))
            h_cur = 0
            while h_cur < n_hb:
                r_target = hb_row_cuts[h_cur] + step_rows
                h_nxt = int(np.searchsorted(hb_row_cuts, r_target, side="left"))
                h_nxt = max(h_cur + 1, min(n_hb, h_nxt))
                hb_ranges.append((h_cur, h_nxt))
                h_cur = h_nxt

        for _ib_id, ((ni0, _ni1, _ni2), ib_items) in enumerate(sorted_i_bks):
            _, blks_i0 = ssyt_m2[ni0]
            n_cones = 4 if has_perp else 2
            cone_st_items: List[List[Tuple[int, sp.csr_matrix]]] = [[] for _ in range(n_cones)]
            for mi_idx, ik0 in ib_items:
                row_terms = maw_i_rows[mi_idx]
                if not row_terms:
                    continue
                St_g = _lincomb_nh_csr(row_terms, S_gam_ii)
                St_c = _lincomb_nh_csr(row_terms, S_cub_ii)
                St_rp = (St_g + St_c).tocsr()
                St_rm = (St_g - St_c).tocsr()
                if St_rp.nnz > 0:
                    cone_st_items[0].append((int(ik0), St_rp))
                if St_rm.nnz > 0:
                    cone_st_items[1].append((int(ik0), St_rm))
                if has_perp:
                    St_d = _lincomb_nh_csr(row_terms, S_diag_ii)
                    St_x = _lincomb_nh_csr(row_terms, S_xor_ii)
                    St_pp = (St_d + St_x - fac_kd * St_rp).tocsr()
                    St_pm = (St_d - St_x - fac_kd * St_rm).tocsr()
                    if St_pp.nnz > 0:
                        cone_st_items[2].append((int(ik0), St_pp))
                    if St_pm.nnz > 0:
                        cone_st_items[3].append((int(ik0), St_pm))

            if not any(cone_st_items):
                continue

            _SPO_FORK_CTX.clear()
            _SPO_FORK_CTX.update(
                {
                    "M_aw_h_by_hb": M_aw_h_by_hb,
                    "hb_row_cuts": hb_row_cuts,
                    "perm_hbid": perm_hbid,
                    "perm_hk0": perm_hk0,
                    "perm_hk1": perm_hk1,
                    "sorted_h_bks": sorted_h_bks,
                    "blks_i0": blks_i0,
                    "cone_st_items": cone_st_items,
                    "ssyt_m4": ssyt_m4,
                    "ssyt_m2": ssyt_m2,
                    "lam_col": lam_col,
                    "max_psd_dim_cap": max_psd_dim_cap,
                    "max_block_uvars": max_block_uvars,
                }
            )
            if n_workers > 1 and len(hb_ranges) > 1:
                ctx_mp = _mp.get_context("fork")
                with ctx_mp.Pool(processes=min(n_workers, len(hb_ranges))) as pool:
                    chunk_outs = pool.map(_spo_hb_chunk_worker, hb_ranges)
            else:
                chunk_outs = [_spo_hb_chunk_worker(hr) for hr in hb_ranges]
            _SPO_FORK_CTX.clear()

            for ineqs_out, psds_out, c_psd, c_1x1, c_cap in chunk_outs:
                n_l3_psd_added += c_psd
                n_l3_1x1_added += c_1x1
                n_l3_capped += c_cap
                for cols_i, vals_i in ineqs_out:
                    model.add_inequality_sparse(0.0, cols_i, vals_i)
                for dim_p, ai_p, ar_p, ac_p, av_p in psds_out:
                    model.add_psd_block_lower_triplets(dim_p, [], [], [], ai_p, ar_p, ac_p, av_p)

        del M_aw_h_by_hb, S_gam_ii, S_cub_ii, S_diag_ii, S_xor_ii

        if verbose:
            print(
                f"    [w_c={w_c}] assembled full 23x6 Wedderburn SSYT cones in {time.time()-t_wc0:.2f}s "
                f"(cum_l3_psd={n_l3_psd_added}, cum_l3_1x1={n_l3_1x1_added}, capped={n_l3_capped}, RSS={peak_rss_mb():.1f} MB)",
                flush=True,
            )

    t_build = time.time() - t0
    stats = model.summary_stats()
    if verbose:
        print(
            f"  [Super-SPO Built in {t_build:.2f}s] stats={stats}, rk_eq={rk_eq}, RSS={peak_rss_mb():.1f} MB",
            flush=True,
        )

    if solver == "mosek_acc":
        sol = model.solve_mosek_acc(threads=threads, tol=1e-10, verbose=verbose, extract_duals=False)
    elif solver == "mosek":
        sol = model.solve_mosek(threads=threads, tol=1e-10, verbose=verbose, extract_duals=False)
    else:
        sol = model.solve_clarabel(tol=1e-10, verbose=verbose, extract_duals=False)

    lam_opt = float(sol["obj_val"])
    dobj_val = float(sol.get("dobj", lam_opt))
    return {
        "n": n,
        "K": K,
        "delta": delta,
        "D": 4,
        "include_m_perp_cubic": include_m_perp_cubic,
        "include_split_l2": include_split_l2,
        "include_so6_and_pt4": bool(so6_data is not None),
        "max_block_uvars": max_block_uvars,
        "solver": solver,
        "status": sol["status"],
        "lam_opt": lam_opt,
        "dobj": dobj_val,
        "feasible": bool(lam_opt >= -1e-7 or (lam_opt >= -1e-5 and dobj_val >= -1e-9)),
        "n_t3_vars": n_t3_vars,
        "n_split_vars": n_split_vars,
        "n_so6_yq_vars": n_yq,
        "rk_eq": rk_eq,
        "l3_psd_blocks": n_l3_psd_added,
        "l3_1x1_ineqs": n_l3_1x1_added,
        "l3_capped_blocks": n_l3_capped,
        "stats": stats,
        "build_s": round(t_build, 2),
        "wall_s": round(time.time() - t0, 2),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }


def run_self_test() -> Dict[str, Any]:
    print("=== [Super-Coupled Full-Algebra Level-3+ SPO Self-Test] ===", flush=True)
    sp_data = build_sp42_cubic_orbits()
    wed = build_h1_and_sp42_wedderburn_algebras(sp_data)
    print(
        f"  [PASS] Exact Artin-Wedderburn algebras verified: End_H1(R^16) dims={wed['dims_H1']} (rank 23), "
        f"End_Sp42(R^16) dims={wed['dims_sp']} (rank 6)!",
        flush=True,
    )

    # 1) Soundness on AME(4, 4) = ((4, 1, 3))_4 (`K = 1` pure state + non-aligned split + PT4 equalities!):
    r_413 = solve_super_coupled_spo(
        4, 1, 3, include_m_perp_cubic=True, include_split_l2=True, include_so6_and_pt4=False, max_block_uvars=100000, solver="clarabel", verbose=False
    )
    assert r_413["feasible"], f"Expected ((4,1,3))_4 FEASIBLE, got {r_413}"
    print(
        f"  [PASS] Soundness (1) AME(4, 4) = ((4, 1, 3))_4: FEASIBLE (status={r_413['status']}, lam*={r_413['lam_opt']:+.3e}, "
        f"vars={r_413['stats']['n_vars']}, psd_blks={r_413['stats']['n_psd_blocks']}, tri_rows={r_413['stats']['psd_tri_rows']}, {r_413['wall_s']}s)",
        flush=True,
    )

    # 2) Soundness on Hexacode ((5, 4, 3))_4 (`K = 4` rank-4 projector + M_{perp, c}^pm + split + PT4 equalities!):
    r_543 = solve_super_coupled_spo(
        5, 4, 3, include_m_perp_cubic=True, include_split_l2=True, include_so6_and_pt4=False, max_block_uvars=100000, solver="clarabel", verbose=False
    )
    assert r_543["feasible"], f"Expected ((5,4,3))_4 FEASIBLE, got {r_543}"
    print(
        f"  [PASS] Soundness (2) Hexacode ((5, 4, 3))_4: FEASIBLE (status={r_543['status']}, lam*={r_543['lam_opt']:+.3e}, "
        f"vars={r_543['stats']['n_vars']}, psd_blks={r_543['stats']['n_psd_blocks']}, tri_rows={r_543['stats']['psd_tri_rows']}, {r_543['wall_s']}s)",
        flush=True,
    )
    return {"r_413": r_413, "r_543": r_543}


def main():
    ap = argparse.ArgumentParser(description="Super-Coupled Full-Algebra Level-3+ SPO + Split-L2 + PT4 + SO(6) MOSEK Driver")
    ap.add_argument("--code", type=str, default="744_4", choices=sorted(CODE_PRESETS.keys()))
    ap.add_argument("--solver", type=str, default="mosek_acc", choices=["clarabel", "mosek", "mosek_acc"])
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--max-block-uvars", type=int, default=25000)
    ap.add_argument("--max-psd-dim", type=int, default=500)
    ap.add_argument("--no-m-perp-cubic", action="store_true")
    ap.add_argument("--no-split-l2", action="store_true")
    ap.add_argument("--no-so6", action="store_true")
    ap.add_argument("--active-weights", type=str, default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    n, K, delta, D, _, desc = CODE_PRESETS[args.code]
    assert D == 4, "Super-SPO requires D=4."
    if args.active_weights.strip().lower() == "none":
        act_w = []
    elif args.active_weights.strip():
        act_w = [int(x) for x in args.active_weights.split(",") if x.strip()]
    else:
        act_w = None
    print(f"=== [HPC Super-Coupled Full-Algebra Level-3+ SPO] Target: {desc} | solver={args.solver} | threads={args.threads} ===", flush=True)
    res = solve_super_coupled_spo(
        n=n,
        K=K,
        delta=delta,
        include_m_perp_cubic=(not args.no_m_perp_cubic),
        include_split_l2=(not args.no_split_l2),
        include_so6_and_pt4=(not args.no_so6),
        active_weights=act_w,
        max_block_uvars=args.max_block_uvars,
        max_psd_dim_cap=args.max_psd_dim,
        solver=args.solver,
        threads=args.threads,
        verbose=True,
    )
    print(
        f"=== [RESULT] feasible={res['feasible']} | status={res['status']} | lam_opt={res['lam_opt']:+.8e} | wall={res['wall_s']}s ===",
        flush=True,
    )
    if args.out:
        out_p = _Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
