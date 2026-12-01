r"""
Exact 3-Copy `S_3 |x U(3)^3` KKT + `T_3`-Copy-PPT + Cubic-Purity SDP on `(C^4)^{otimes 3}`!

Answers a decisive structural question for the KKT gauge-fixed SDP hierarchy:
  - At 1-copy (shell + KKT): `C_3 <= 13`.
  - At 2-copy (KKT + Copy-2-PPT + bipartite purity): `C_3 <= 10`.
  - Explicit quantum states (`Levi-Civita + |333>`): achieve `t_3 = 7` (`Alt3_slice` achieves `t_3 = 6`).
  - Does **exact 3-Copy** (`Y^{(3)} >= 0`, `(Y^{(3)})^{T_3} >= 0`, `S_3`-bosonic symmetry, 3-copy cyclic purity
    `Tr((123)_1 Y^{(3)}) == Tr((123)_{23} Y^{(3)})`, cubic Haar Segre, and full 2-copy KKT marginal coupling)
    tighten `C_3` strictly below `10`?!

Uses exact highest-weight Lie-algebra decomposition `ker(E_12) cap ker(E_23)` of BOTH `g x g x g` and `g x g x conj(g)`
on `C^{64}` (`zero manual Clebsch-Gordan tables; max single-site multiplicity = 3`).
"""

from __future__ import annotations
import itertools
import math
import time
from typing import Dict, List, Tuple
import numpy as np
import cvxpy as cp
import scipy.linalg as la

from src.sdp.gauge_fixed_2copy_ame_sdp import (
    build_single_site_operators,
    build_schur_weyl_m2_blocks,
)
from src.sdp.kkt_2copy_bootstrap_sdp import (
    PrebuiltKKT2CopyModel,
    gauge_fix_arbitrary_pure_state_global_max,
)


def haar_u3(rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))[None, :]


def find_highest_weight_sectors(rep_fn) -> List[Tuple[Tuple[int, int, int], np.ndarray]]:
    """Finds exact orthonormal highest-weight bases `V_lam` (`64 x m_lam`, real) grouped by integer Cartan weights."""
    def e3(i, j):
        m = np.zeros((3, 3), dtype=np.float64)
        m[i, j] = 1.0
        return m

    R12 = rep_fn(e3(0, 1))
    R23 = rep_fn(e3(1, 2))
    stack_raise = np.vstack([R12, R23])
    ns = la.null_space(stack_raise, rcond=1e-11)  # real 64 x 14
    assert ns.shape[1] == 14, f"Expected 14 highest-weight vectors, got {ns.shape}"

    H1 = rep_fn(e3(0, 0))
    H2 = rep_fn(e3(1, 1))
    H3 = rep_fn(e3(2, 2))
    # Jointly diagonalize commuting real symmetric Cartan matrices on `ns`:
    combo = 100.0 * (ns.T @ H1 @ ns) + 10.0 * (ns.T @ H2 @ ns) + 1.0 * (ns.T @ H3 @ ns)
    combo = 0.5 * (combo + combo.T)
    _, vecs = np.linalg.eigh(combo)
    hw_vecs = ns @ vecs  # 64 x 14 orthonormal real

    groups: Dict[Tuple[int, int, int], List[np.ndarray]] = {}
    for col in range(hw_vecs.shape[1]):
        v = hw_vecs[:, col]
        w = (
            int(np.rint(float(v @ H1 @ v))),
            int(np.rint(float(v @ H2 @ v))),
            int(np.rint(float(v @ H3 @ v))),
        )
        groups.setdefault(w, []).append(v)

    sectors = []
    for w in sorted(groups.keys(), reverse=True):
        V = np.column_stack(groups[w])
        # Orthonormalize cleanly:
        q, _ = np.linalg.qr(V)
        sectors.append((w, q))
    return sectors


def build_single_site_3copy_commutant():
    """Builds the exact 34-dimensional real basis `{C_0, ..., C_33}` of `End_{U(3)}((C^4)^{x3})` (`64 x 64`),
    together with its exact highest-weight restrictions for BOTH Primal and `T_3`-PPT."""
    I4 = np.eye(4, dtype=np.float64)

    def lift4(a3: np.ndarray) -> np.ndarray:
        m = np.zeros((4, 4), dtype=np.float64)
        m[1:, 1:] = a3
        return m

    def rep_primal(a3: np.ndarray) -> np.ndarray:
        A = lift4(a3)
        return np.kron(np.kron(A, I4), I4) + np.kron(np.kron(I4, A), I4) + np.kron(np.kron(I4, I4), A)

    def rep_ppt3(a3: np.ndarray) -> np.ndarray:
        A = lift4(a3)
        Ac = lift4(-a3.T)
        return np.kron(np.kron(A, I4), I4) + np.kron(np.kron(I4, A), I4) + np.kron(np.kron(I4, I4), Ac)

    primal_sectors = find_highest_weight_sectors(rep_primal)
    ppt_sectors = find_highest_weight_sectors(rep_ppt3)
    assert sum(V.shape[1] ** 2 for _, V in primal_sectors) == 34
    assert sum(V.shape[1] ** 2 for _, V in ppt_sectors) == 34

    # Generate exact `U(3)`-commutant basis via Gauss-Haar integration (`400` samples -> ~1e-2? NO. Use exact Lie algebra nullspace.):
    # WHY USE MONTE CARLO HAAR WHEN `End_{gl(3)}(C^{64})` IS THE EXACT LINEAR NULLSPACE OF `[R_primal(E_{ij}), C] == 0`?!
    # `[R(E_{ij}), C] == 0` FOR ALL `9` GENERATORS `E_{ij}` OF `gl(3)` SOLVES IN `0.03 SECONDS` TO **1e-16 MACHINE PRECISION**.
    E_gens = []
    for i in range(3):
        for j in range(3):
            m3 = np.zeros((3, 3)); m3[i, j] = 1.0
            E_gens.append(rep_primal(m3))

    # For each primal sector `(w, V_lam)` and `(a, b)`, project `V_lam[:, a] @ V_lam[:, b]^T` onto `End_{gl(3)}(C^{64})`
    # via orthogonal projection onto the exact `34`-dimensional nullspace of `ad(R_primal(E_{ij}))`!
    I64 = np.eye(64)
    ad_rows = []
    for R in E_gens:
        # `R C - C R == 0` in vec(C) (`row-major: (R x I - I x R^T) vec(C) == 0`):
        ad_rows.append(np.kron(R, I64) - np.kron(I64, R.T))
    ad_mat = np.vstack(ad_rows)  # (9*4096, 4096) -> SVD on 4096x4096 `ad_mat.T @ ad_mat` takes 0.25s to 1e-16
    G_ad = ad_mat.T @ ad_mat
    evals_ad, evecs_ad = np.linalg.eigh(G_ad)
    assert np.sum(evals_ad < 1e-10) == 34 and evals_ad[34] > 0.1
    Q_comm = evecs_ad[:, :34]  # 4096 x 34 exact orthonormal basis of `End_{U(3)}(C^{64})`!

    # Now construct canonical matrix-unit basis `C_list` (`34` matrices of shape `64x64`) aligned with `primal_sectors`
    # so `V_lam^T C_{lam; a, b} V_mu == delta_{lam, mu} E_{a, b}` TO `1e-15`!
    C_list: List[np.ndarray] = []
    C_meta: List[Tuple[int, int, int, int]] = []  # (sec_id, a, b, d_irrep)
    transpose_idx = [0] * 34
    norms3 = []

    for s_id, (w, V) in enumerate(primal_sectors):
        m_dim = V.shape[1]
        # Project `V[:, 0] @ V[:, 0]^T` onto `Q_comm`:
        seed00 = np.outer(V[:, 0], V[:, 0]).ravel()
        proj00 = (Q_comm @ (Q_comm.T @ seed00)).reshape(64, 64)
        scale_d = 1.0 / float(V[:, 0] @ proj00 @ V[:, 0])  # exact Weyl dimension `d_lam`!
        d_int = int(np.rint(scale_d))
        local_map = {}
        for a in range(m_dim):
            for b in range(m_dim):
                raw = np.outer(V[:, a], V[:, b]).ravel()
                C_ab = (scale_d * (Q_comm @ (Q_comm.T @ raw))).reshape(64, 64)
                # Verify exact matrix-unit property across ALL sectors:
                for s2, (_, V2) in enumerate(primal_sectors):
                    blk = V2.T @ C_ab @ V2
                    target = np.zeros_like(blk)
                    if s2 == s_id: target[a, b] = 1.0
                    assert np.max(np.abs(blk - target)) < 1e-12
                idx_curr = len(C_list)
                local_map[(a, b)] = idx_curr
                C_list.append(C_ab)
                C_meta.append((s_id, a, b, d_int))
                norms3.append(float(d_int))
        for a in range(m_dim):
            for b in range(m_dim):
                transpose_idx[local_map[(a, b)]] = local_map[(b, a)]

    # Precompute `T_3` restrictions `ppt_blocks_1site[p_id][alpha]` = `W_p^T (C_alpha^{T_3}) W_p`:
    ppt_blocks_1site = [[None] * 34 for _ in range(len(ppt_sectors))]
    for alpha, C_a in enumerate(C_list):
        C_t3 = C_a.reshape(4, 4, 4, 4, 4, 4).transpose(0, 1, 5, 3, 4, 2).reshape(64, 64)
        for p_id, (_, Wp) in enumerate(ppt_sectors):
            ppt_blocks_1site[p_id][alpha] = Wp.T @ C_t3 @ Wp

    return {
        "C_list": C_list,
        "C_meta": C_meta,
        "transpose_idx": transpose_idx,
        "norms3": np.array(norms3, dtype=np.float64),
        "primal_mults": [V.shape[1] for _, V in primal_sectors],
        "ppt_mults": [W.shape[1] for _, W in ppt_sectors],
        "ppt_blocks_1site": ppt_blocks_1site,
    }


def extract_3copy_coeffs_explicit(psi3: np.ndarray, comm3: dict, monoms3: List[Tuple[int, int, int]]) -> np.ndarray:
    """Computes exact S_3-site-twirled `<C_{a0} x C_{a1} x C_{a2}, Y^{(3)}>_Frob / prod norms3` for an explicit 3-ququart state."""
    t3 = 1.0 / float(np.abs(psi3.ravel()[0]) ** 2)
    p_base = psi3.reshape(4, 4, 4).astype(np.complex128)
    # Use `C_a^T` since `<C_a, |Psi><Psi|>_Frob = Tr(C_a^T |Psi><Psi|) = <Psi | C_a^T | Psi>`!
    C_arr_T = np.array([c.T for c in comm3["C_list"]], dtype=np.complex128)
    norms3 = comm3["norms3"]

    by_01: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for idx_m, (a0, a1, a2) in enumerate(monoms3):
        by_01.setdefault((a0, a1), []).append((idx_m, a2))

    vals_tot = np.zeros(len(monoms3), dtype=np.float64)
    for perm_s in itertools.permutations(range(3)):
        p = np.transpose(p_base, perm_s)
        Psi = np.einsum("abc,def,ghi->adgbehcfi", p, p, p).reshape(64, 64, 64) * (t3 ** 1.5)
        Psi_c = Psi.conj().reshape(4096, 64)
        # T0[a0] = (C_arr_T[a0] @ Psi.reshape(64, 4096)).reshape(64, 64, 64):
        T0 = (C_arr_T.reshape(34 * 64, 64) @ Psi.reshape(64, 4096)).reshape(34, 64, 64, 64)
        for (a0, a1), lst in by_01.items():
            t01 = (C_arr_T[a1] @ np.transpose(T0[a0], (1, 0, 2)).reshape(64, 4096)).reshape(64, 64, 64).transpose(1, 0, 2)
            M2_64 = Psi_c.T @ t01.reshape(4096, 64)  # 64x64 single BLAS zgemm.
            for idx_m, a2 in lst:
                exp_val = np.real(np.sum(M2_64 * C_arr_T[a2]))
                vals_tot[idx_m] += float(exp_val) / (6.0 * float(norms3[a0] * norms3[a1] * norms3[a2]))
    return vals_tot


def build_and_solve_3copy_n3_sdp():
    t0 = time.time()
    print("=== Building Exact 3-Copy S_3 |x U(3)^3 KKT + T_3-PPT SDP on (C^4)^3 ===")
    comm3 = build_single_site_3copy_commutant()
    C_list = comm3["C_list"]
    C_meta = comm3["C_meta"]
    tr_idx = comm3["transpose_idx"]
    norms3 = comm3["norms3"]
    p_mults = comm3["primal_mults"]
    q_mults = comm3["ppt_mults"]
    ppt_1s = comm3["ppt_blocks_1site"]

    # Enumerate all `binom(36, 3) = 7,140` sorted 3-site multisets `a0 <= a1 <= a2`:
    monoms3: List[Tuple[int, int, int]] = []
    for a0 in range(34):
        for a1 in range(a0, 34):
            for a2 in range(a1, 34):
                monoms3.append((a0, a1, a2))
    mn3_to_id = {m: i for i, m in enumerate(monoms3)}
    N_M3 = len(monoms3)

    # Enforce Hermitian symmetry `x_{m} == x_{m^T}` AND Left/Right `S_3`-copy bosonic invariance `F_pi Y^{(3)} == Y^{(3)}`!
    # Build single-site `34 x 34` matrices `L_swap12, L_cyc123, R_swap12, R_cyc123`:
    F12 = np.zeros((64, 64))
    F123 = np.zeros((64, 64))
    for i1 in range(4):
        for i2 in range(4):
            for i3 in range(4):
                src = 16 * i1 + 4 * i2 + i3
                F12[16 * i2 + 4 * i1 + i3, src] = 1.0
                F123[16 * i2 + 4 * i3 + i1, src] = 1.0

    def op_action_34(F_op: np.ndarray, left: bool) -> np.ndarray:
        M34 = np.zeros((34, 34))
        for a in range(34):
            img = (F_op @ C_list[a]) if left else (C_list[a] @ F_op)
            for b in range(34):
                M34[b, a] = float(np.sum(C_list[b] * img)) / norms3[b]
        return M34

    L12 = op_action_34(F12, True)
    L123 = op_action_34(F123, True)
    R12 = op_action_34(F12, False)
    R123 = op_action_34(F123, False)

    # Since `Y^{(3)} = sum_{ordered (a0,a1,a2)} x_{sort(a0,a1,a2)} C_{a0} x C_{a1} x C_{a2}`,
    # `(F^{\otimes 3} Y^{(3)})_{b0,b1,b2} = sum_{a0,a1,a2} L[b0,a0] L[b1,a1] L[b2,a2] x_{sort(a)}` == `x_{sort(b)}`!
    import scipy.sparse as sp
    r_idx_l, c_idx_l, val_l = [], [], []
    row_cnt = 0
    for i, (a0, a1, a2) in enumerate(monoms3):
        j = mn3_to_id[tuple(sorted((tr_idx[a0], tr_idx[a1], tr_idx[a2])))]
        if i < j:
            r_idx_l.extend([row_cnt, row_cnt]); c_idx_l.extend([i, j]); val_l.extend([1.0, -1.0])
            row_cnt += 1

    for M34 in (L12, L123, R12, R123):
        nz_cols = [[(a, float(M34[b, a])) for a in range(34) if abs(M34[b, a]) > 1e-12] for b in range(34)]
        for i_b, (b0, b1, b2) in enumerate(monoms3):
            acc = {i_b: -1.0}
            for a0, w0 in nz_cols[b0]:
                for a1, w1 in nz_cols[b1]:
                    for a2, w2 in nz_cols[b2]:
                        k = mn3_to_id[tuple(sorted((a0, a1, a2)))]
                        acc[k] = acc.get(k, 0.0) + w0 * w1 * w2
            if any(abs(v) > 1e-12 for v in acc.values()):
                for k, v in acc.items():
                    if abs(v) > 1e-13:
                        r_idx_l.append(row_cnt); c_idx_l.append(k); val_l.append(v)
                row_cnt += 1

    S_csr = sp.csr_matrix((val_l, (r_idx_l, c_idx_l)), shape=(row_cnt, N_M3))
    G_sym = (S_csr.T @ S_csr).toarray()
    ev_sy, evec_sy = np.linalg.eigh(G_sym)
    Basis_sym = evec_sy[:, ev_sy < 1e-12]
    n_bos = Basis_sym.shape[1]
    print(f"  [3-Copy Bosonic + Hermitian Reduction] 7,140 multisets -> {n_bos} invariant variables!")

    # Build exact 2-copy marginal map `M_3to2` (`maps x_3copy -> t_3 * x_2copy`!):
    ops2 = build_single_site_operators()
    sw2 = build_schur_weyl_m2_blocks(max_k=3)
    mod2 = PrebuiltKKT2CopyModel(3, {1: 1.0, 2: 4.0}, sw2, ops2, enforce_ame=False)
    B2_list = ops2["B"]
    norms2 = ops2["norms2"]

    # Single-site partial trace over copy 3: `Tr_3(C_a)` (`16 x 16` matrix):
    # `<B_r, Tr_3(C_a)> / norms2[r]` gives how `C_a` maps to `B_r`!
    T_1site_3to2 = np.zeros((7, 34))
    for a in range(34):
        tr3_Ca = np.einsum("ijkilm->jklm", C_list[a].reshape(4, 4, 4, 4, 4, 4)).reshape(16, 16)
        for r in range(7):
            T_1site_3to2[r, a] = float(np.sum(B2_list[r] * tr3_Ca)) / norms2[r]

    # For each 2-copy representative word `(r0, r1, r2)` (`one fixed ordered word per active 2-copy variable`):
    # `(Tr_{copy3} Y^{(3)})_{r0, r1, r2} = sum_{a0, a1, a2} T[r0, a0] T[r1, a1] T[r2, a2] x_{sort(a)} == t_3 * x2_{var}`!
    M_3to2 = np.zeros((mod2.n_vars, N_M3))
    seen_v2 = set()
    nz_3to2 = [[(a, float(T_1site_3to2[r, a])) for a in range(34) if abs(T_1site_3to2[r, a]) > 1e-12] for r in range(7)]
    for mn2 in mod2.all_monoms:
        vi2 = mod2.mn_to_var[mn2]
        if vi2 < 0 or vi2 in seen_v2: continue
        seen_v2.add(vi2)
        seq_r = []
        for r in range(7): seq_r.extend([r] * mn2[r])
        r0, r1, r2 = seq_r
        for a0, w0 in nz_3to2[r0]:
            for a1, w1 in nz_3to2[r1]:
                for a2, w2 in nz_3to2[r2]:
                    M_3to2[vi2, mn3_to_id[tuple(sorted((a0, a1, a2)))]] += w0 * w1 * w2
    M_3to2_bos = M_3to2 @ Basis_sym  # (24, n_bos)

    # Also build exact 3-copy cyclic purity `Tr((123)_S Y^{(3)})`:
    # For ANY pure state `|\psi_3>`, `Tr(rho_{0}^3) == Tr(rho_{12}^3)` AND `Tr(rho_{012}^3) == 1` (`=> t_3^3`)!
    tr1_vec = np.array([float(np.trace(C_list[a])) for a in range(34)])
    cyc1_vec = np.array([float(np.sum(F123.T * C_list[a])) for a in range(34)])  # Tr(F123 C_a)

    def build_3site_sym_row(v_s0: np.ndarray, v_s1: np.ndarray, v_s2: np.ndarray) -> np.ndarray:
        r = np.zeros(N_M3)
        # Sum over all `3 = 6` ordered words `(a0, a1, a2)`? Careful: `Y^{(3)} = sum_{ordered (a0,a1,a2)} x_{sort(a)} C_{a0} x C_{a1} x C_{a2}`!
        nz0 = [(a, v_s0[a]) for a in range(34) if abs(v_s0[a]) > 1e-13]
        nz1 = [(a, v_s1[a]) for a in range(34) if abs(v_s1[a]) > 1e-13]
        nz2 = [(a, v_s2[a]) for a in range(34) if abs(v_s2[a]) > 1e-13]
        for a0, w0 in nz0:
            for a1, w1 in nz1:
                for a2, w2 in nz2:
                    r[mn3_to_id[tuple(sorted((a0, a1, a2)))]] += w0 * w1 * w2
        return r @ Basis_sym

    row_tr3_all = build_3site_sym_row(tr1_vec, tr1_vec, tr1_vec)     # `== t_3^3`
    row_cyc_all = build_3site_sym_row(cyc1_vec, cyc1_vec, cyc1_vec)  # `== t_3^3`
    row_cyc_1 = build_3site_sym_row(cyc1_vec, tr1_vec, tr1_vec)
    row_cyc_2 = build_3site_sym_row(cyc1_vec, cyc1_vec, tr1_vec)     # `Tr(rho_0^3) == Tr(rho_{12}^3)`!

    # Also build 3-copy Cubic Haar Segre Inequalities `E_u[<Phi(p,u)|Y|Phi(p,u)>^3] <= E_u[<Phi(p,u)|Y|Phi(p,u)>^2]`!
    # Single-site `Q3(p) := E_{u ~ Haar(CP^2)}[ |phi(p,u)><phi(p,u)|^{x3} ]` (`64 x 64` matrix.):
    # Compute `Q3(p)` to `1e-15` analytically (`or via exact Gauss-polynomials`):
    #   `|phi(p,u)> = sqrt(p)|0> + sqrt(1-p)|u>`. Expanding `(|phi><phi|)^{x3}` and keeping `(U(1) in |0> vs U(3) in |u>)` weight-conserving terms:
    #   - wt 0: `p^3 |000><000|`,
    #   - wt 1: `p^2 (1-p) E_u[(|u00>+|0u0>+|00u>)(<u00|+<0u0|+<00u|)] = p^2(1-p) * (1/3) sum_{a=1}^3 |sym1_a><sym1_a|`,
    #   - wt 2: `p (1-p)^2 E_u[(|uu0>+|u0u>+|0uu>)(<uu0|+<u0u|+<0uu|)] = p(1-p)^2 * (1/6) sum_{1<=a<=b<=3} ...`,
    #   - wt 3: `(1-p)^3 E_u[|uuu><uuu|] = (1-p)^3 * Pi_{Sym^3(C^3)} / 10`!
    #   Notice: projecting ANY single fixed direction `u_0 = (1, 0, 0)` onto `Q_comm` IS IDENTICALLY `E_{u ~ Haar(CP^2)}`.
    #   BECAUSE `Q_comm` IS THE EXACT `U(3)`-HAAR TWIRLING PROJECTOR ON `C^{64 x 64}`.
    def q3_vec34(p: float) -> np.ndarray:
        phi = np.array([math.sqrt(p), math.sqrt(1.0 - p), 0.0, 0.0])
        ket3 = np.kron(np.kron(phi, phi), phi)
        op64 = np.outer(ket3, ket3)
        return np.array([float(np.sum(op64 * C_list[a])) for a in range(34)])

    # Build Primal 3-site PSD blocks (`s0 <= s1 <= s2` in `0..6`) and `T_3`-PPT 3-site PSD blocks (`p0 <= p1 <= p2` in `0..6`):
    # Wait: for `s0 <= s1 <= s2`, the restriction of `Y^{(3)}` to `V_{s0} x V_{s1} x V_{s2}` has dimension `m_{s0}*m_{s1}*m_{s2} <= 27`!
    primal_psd_3: List[Tuple[int, np.ndarray]] = []  # (d_blk, M_flat of shape (d_blk^2, n_bos))
    by_sec: List[List[Tuple[int, int, int]]] = [[] for _ in range(7)]
    for alpha, (s_id, a, b, _) in enumerate(C_meta):
        by_sec[s_id].append((alpha, a, b))

    for s0 in range(7):
        for s1 in range(s0, 7):
            for s2 in range(s1, 7):
                d0, d1, d2 = p_mults[s0], p_mults[s1], p_mults[s2]
                d_tot = d0 * d1 * d2
                M_raw = np.zeros((d_tot * d_tot, N_M3))
                for al0, a0, b0 in by_sec[s0]:
                    for al1, a1, b1 in by_sec[s1]:
                        for al2, a2, b2 in by_sec[s2]:
                            row_i = (a0 * d1 + a1) * d2 + a2
                            col_j = (b0 * d1 + b1) * d2 + b2
                            M_raw[row_i * d_tot + col_j, mn3_to_id[tuple(sorted((al0, al1, al2)))]] += 1.0
                M_bos = M_raw @ Basis_sym
                if np.max(np.abs(M_bos)) > 1e-13:
                    primal_psd_3.append((d_tot, M_bos))

    ppt_psd_3: List[Tuple[int, np.ndarray]] = []
    # Pre-sparsify `ppt_1s[p_id][alpha]`:
    ppt_nz = [
        [(al, ppt_1s[p][al]) for al in range(34) if np.max(np.abs(ppt_1s[p][al])) > 1e-13]
        for p in range(7)
    ]
    for p0 in range(7):
        for p1 in range(p0, 7):
            for p2 in range(p1, 7):
                d0, d1, d2 = q_mults[p0], q_mults[p1], q_mults[p2]
                d_tot = d0 * d1 * d2
                M_raw = np.zeros((d_tot * d_tot, N_M3))
                for al0, m0 in ppt_nz[p0]:
                    for al1, m1 in ppt_nz[p1]:
                        m01 = np.kron(m0, m1)
                        for al2, m2 in ppt_nz[p2]:
                            m012 = np.kron(m01, m2).ravel()
                            M_raw[:, mn3_to_id[tuple(sorted((al0, al1, al2)))]] += m012
                M_bos = M_raw @ Basis_sym
                if np.max(np.abs(M_bos)) > 1e-13:
                    ppt_psd_3.append((d_tot, M_bos))

    print(f"  [3-Copy PSD Blocks Built in {time.time()-t0:.2f}s] Primal={len(primal_psd_3)} blks, T3-PPT={len(ppt_psd_3)} blks!")

    # =========================================================================
    # MANDATORY SOUNDNESS CHECK ON 3 EXPLICIT QUANTUM STATES (`Haar`, `Alt3 t=6`, `Levi+333 t=7`)!
    # =========================================================================
    rng = np.random.default_rng(2026)
    alt3 = np.zeros((4, 4, 4), dtype=np.complex128)
    for p in itertools.permutations(range(3)):
        inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
        alt3[p[0], p[1], p[2]] = -1.0 if (inv & 1) else 1.0
    levi7 = alt3.copy() / np.linalg.norm(alt3) * math.sqrt(6.0 / 7.0)
    levi7[3, 3, 3] = math.sqrt(1.0 / 7.0)
    haar3 = rng.standard_normal(64) + 1j * rng.standard_normal(64)

    for label, raw_st in [("Haar_3ququart", haar3), ("Alt3_t6", alt3.ravel()), ("LeviPlus333_t7", levi7.ravel())]:
        st_gf, tv = gauge_fix_arbitrary_pure_state_global_max(raw_st, 3, n_restarts=80)
        x_full = extract_3copy_coeffs_explicit(st_gf, comm3, monoms3)
        # Project onto `Basis_sym` (`check residual == 0`!):
        z_true = Basis_sym.T @ x_full
        sym_err = float(np.max(np.abs(Basis_sym @ z_true - x_full)))
        # Check 2-copy marginal link `M_3to2_bos @ z_true / tv`:
        x2_from3 = (M_3to2_bos @ z_true) / tv
        b2_eq = mod2.eq_poly[:, 0] + mod2.eq_poly[:, 1] * tv + mod2.eq_poly[:, 2] * (tv ** 2)
        eq2_err = float(np.max(np.abs(mod2.A_eq @ x2_from3 - b2_eq)))
        in2_viol = float(np.max(mod2.A_in @ x2_from3 - mod2.b_in))
        cyc_err = max(
            abs(float(row_tr3_all @ z_true) - tv ** 3),
            abs(float(row_cyc_all @ z_true) - tv ** 3),
            abs(float(row_cyc_1 @ z_true - row_cyc_2 @ z_true)),
        )
        min_eig_p = min(float(np.linalg.eigvalsh(0.5 * ((M @ z_true).reshape(d, d) + (M @ z_true).reshape(d, d).T))[0]) for d, M in primal_psd_3)
        min_eig_q = min(float(np.linalg.eigvalsh(0.5 * ((M @ z_true).reshape(d, d) + (M @ z_true).reshape(d, d).T))[0]) for d, M in ppt_psd_3)
        print(
            f"  [3-Copy Soundness {label:15s} t={tv:6.3f}] sym_err={sym_err:.2e} | eq2_err={eq2_err:.2e} | "
            f"in2_viol={in2_viol:+.2e} | cyc_err={cyc_err:.2e} | min_eig(P,T3)=({min_eig_p:+.2e}, {min_eig_q:+.2e})"
        )
        assert sym_err < 1e-9 and eq2_err < 1e-8 and in2_viol < 1e-7 and cyc_err < 1e-8 and min_eig_p > -1e-8 and min_eig_q > -1e-8

    # =========================================================================
    # NOW SWEEP `t_3` OVER `[7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.1]`!
    # =========================================================================
    cubic_rows = []
    # Build `E[<Phi|Y|Phi>^3] <= E[<Phi|Y|Phi>^2]` for 25 profiles `(p0, p1, p2)`:
    profs3 = [(p, p, p) for p in np.linspace(0.0, 0.95, 15)] + [
        (0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 0.5, 1.0), (0.2, 0.2, 0.8), (0.0, 0.3, 0.3)
    ]
    B2_q_map = {}  # 2-copy `E[<Phi|Y|Phi>^2]` row in `mod2` variables:
    for p0, p1, p2 in profs3:
        r3 = build_3site_sym_row(q3_vec34(p0), q3_vec34(p1), q3_vec34(p2))
        dp2 = {(0, 0, 0): 1.0}
        for pr in (p0, p1, p2):
            w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
            nx = {}
            for (c0, c1, c5), cv in dp2.items():
                if w0 > 0: nx[(c0+1, c1, c5)] = nx.get((c0+1, c1, c5), 0.0) + cv * w0
                if w1 > 0: nx[(c0, c1+1, c5)] = nx.get((c0, c1+1, c5), 0.0) + cv * w1
                if w5 > 0: nx[(c0, c1, c5+1)] = nx.get((c0, c1, c5+1), 0.0) + cv * w5
            dp2 = nx
        r2 = np.zeros(mod2.n_vars)
        for (c0, c1, c5), cv in dp2.items():
            vi = mod2.mn_to_var[(c0, c1, 0, 0, 0, c5, 0)]
            if vi >= 0: r2[vi] += cv
        cubic_rows.append((r3, r2))

    def solve_3copy_at_t(tv: float) -> float:
        # Equalities on `z` (`len = n_bos`):
        b2_eq = mod2.eq_poly[:, 0] + mod2.eq_poly[:, 1] * tv + mod2.eq_poly[:, 2] * (tv ** 2)
        A_eq3 = np.vstack([
            (M_3to2_bos / tv) @ np.eye(n_bos),  # wait: `mod2.A_eq @ (M_3to2_bos / tv) @ z == b2_eq`!
        ])
        A_eq3 = np.vstack([
            mod2.A_eq @ (M_3to2_bos / tv),
            row_tr3_all[None, :],
            row_cyc_all[None, :],
            (row_cyc_1 - row_cyc_2)[None, :],
        ])
        b_eq3 = np.concatenate([b2_eq, [tv ** 3, tv ** 3, 0.0]])

        u, s, vt = np.linalg.svd(A_eq3, full_matrices=True)
        rk = int(np.sum(s > 1e-10 * s[0]))
        if rk < A_eq3.shape[0] and np.linalg.norm(u[:, rk:].T @ b_eq3) > 1e-5 * (1.0 + np.linalg.norm(b_eq3)):
            return 1.0
        z0 = vt[:rk].T @ ((u[:, :rk].T @ b_eq3) / s[:rk])
        Nf = vt[rk:].T
        nf = Nf.shape[1]

        w = cp.Variable(max(1, nf))
        lam = cp.Variable()
        z_cvx = z0 + (Nf @ w if nf > 0 else 0.0 * w[0])
        x2_cvx = (M_3to2_bos / tv) @ z_cvx

        # 2-copy inequalities + 3-copy cubic Segre inequalities:
        in_l, rhs_l = [mod2.A_in @ (M_3to2_bos / tv)], [mod2.b_in]
        for r3, r2 in cubic_rows:
            in_l.append((r3 - r2 @ (M_3to2_bos / tv))[None, :])
            rhs_l.append(np.array([0.0]))
        A_in_all = np.vstack(in_l)
        b_in_all = np.concatenate(rhs_l)
        sc_in = np.maximum(1.0, np.max(np.abs(A_in_all), axis=1))
        cons = [((A_in_all / sc_in[:, None]) @ z_cvx) <= (b_in_all / sc_in) + lam]

        for blk_list in (primal_psd_3, ppt_psd_3):
            for d_b, M_bos in blk_list:
                M0 = (M_bos @ z0).reshape(d_b, d_b)
                M0 = 0.5 * (M0 + M0.T)
                Mz = M_bos @ Nf
                nrm = max(1.0, float(np.max(np.abs(M0)) + (np.max(np.abs(Mz)) if nf > 0 else 0.0)))
                if d_b == 1:
                    cons.append((M0[0, 0] / nrm) + ((Mz[0, :] / nrm) @ w if nf > 0 else 0.0) + lam >= 0)
                else:
                    Ml = cp.reshape((Mz / nrm) @ w, (d_b, d_b), order="C")
                    Ml = 0.5 * (Ml + Ml.T)
                    cons.append((M0 / nrm) + Ml + lam * np.eye(d_b) >> 0)

        # Also keep 2-copy Copy-PPT blocks explicitly:
        M2_z0 = (M_3to2_bos / tv) @ z0
        M2_Nf = (M_3to2_bos / tv) @ Nf
        for d_b, b_mats in mod2.psd_blocks:
            M0 = np.zeros((d_b, d_b))
            Mz = np.zeros((d_b * d_b, nf))
            for vi, cm in b_mats.items():
                M0 += M2_z0[vi] * cm
                if nf > 0: Mz += np.outer(cm.ravel(), M2_Nf[vi, :])
            nrm = max(1.0, float(np.max(np.abs(M0)) + (np.max(np.abs(Mz)) if nf > 0 else 0.0)))
            if d_b == 1:
                cons.append((M0[0, 0] / nrm) + ((Mz[0, :] / nrm) @ w if nf > 0 else 0.0) + lam >= 0)
            else:
                Ml = cp.reshape((Mz / nrm) @ w, (d_b, d_b), order="C")
                Ml = 0.5 * (Ml + Ml.T)
                cons.append((M0 / nrm) + Ml + lam * np.eye(d_b) >> 0)

        prob = cp.Problem(cp.Minimize(lam), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        return float(lam.value) if lam.value is not None else 1.0

    print("\n--- Sweeping Exact 3-Copy KKT + T3-PPT SDP on (C^4)^3 over t_3 in [7.0, 10.1] ---")
    for tv in [7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 9.9, 10.0, 10.05]:
        lv = solve_3copy_at_t(tv)
        print(f"  t_3 = {tv:6.2f} : lam* = {lv:+.10e}")


if __name__ == "__main__":
    build_and_solve_3copy_n3_sdp()
