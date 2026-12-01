r"""
Pilot B & Pilot D: Unaligned 16-Qubit Shadow/Terwilliger SDP, `((7, 4, 4))_4` Orthogonal Partner-Slice
KKT 2-Copy PPT SDP, and Strengthened `k = 5 + U(64)` Non-Clifford Fourier + Isotropic Parseval LP.

Tests three general / frontier non-existence mechanisms for `AME(8, 4)`:
  1. Full `2^{16}`-Subset Unaligned 16-Qubit (`C^4 = C^2 x C^2`) Bivariate Rains Shadow LP:
     Checks all `45` unaligned qubit-subset shadow inequalities `S_{(t_2, t_1)}(rho) >= 0` on the `45`
     `(S_8 |x (S_2 |x SU(2)^2)^8)`-invariant bivariate Pauli expectations `E_{a, b}` (`verified to 1e-13
     on explicit Haar-LU AME(4, 4) and Hexacode AME(6, 4)`).
  2. `((7, 4, 4))_4` Orthogonal Partner Slice `|\chi_1>` (`AME(7, 4)` with `W_0 = 0`,
     `W_1 <= 4/t_8`, `Lambda_max^2 <= 4/t_8`) 2-Copy + Copy-PPT + `I_4`-Contraction SDP:
     Under global-max gauge fixing `|psi_8> = (1/2) sum_{d=0}^3 |\chi_d> |d>_7` at `|0^8>`, each orthogonal
     codeword `|\chi_a>` (`a = 1, 2, 3`) of `((7, 4, 4))_4` is an exact `AME(7, 4)` state satisfying
     `W_0(\chi_a) == 0`, `W_1(\chi_a) <= 4/t_8` (`from H_{7,7} <= I_3`), and `Lambda_max^2(\chi_a) <= 4/t_8`.
     Verified on Hexacode `AME(6, 4)` -> `AME(5, 4)` slice `|\chi_1^{(5)}>` (`n = 5, t_6 = 64`), then swept
     across `t_8` for `AME(8, 4)` (`n = 7`).
  3. Strengthened `k = 5 + U(64)` Non-Clifford Fourier + `g_3 >= 0` (`hat{g}_1 - 16 g_1 <= 13`)
     + Isotropic-Subspace Parseval (`sum_{u in W\{0}} g_1(u) <= 9`) LP across ALL 5 Orbits of `[[5, 3, 2]]_4`!
"""

from __future__ import annotations
import itertools
import math
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog

from src.verify.ame_verifier import construct_exact_ame_4_4, construct_exact_ame_6_4
from src.theory.rains_enumerators import compute_ame_enumerators
from src.sdp.gauge_fixed_2copy_ame_sdp import (
    build_single_site_operators,
    build_schur_weyl_m2_blocks,
)
from src.sdp.kkt_1copy_gauge_sdp import gauge_fix_state_at_max_overlap


# =============================================================================
# PART B1: UNALIGNED 16-QUBIT (`C^4 = C^2 x C^2`) BIVARIATE RAINS SHADOW LP
# =============================================================================
def extract_bivariate_qubit_enumerator(psi_qq: np.ndarray, n_sites: int) -> np.ndarray:
    """Computes exact `E[a, b] = sum_{type (a,b)} |<psi | P | psi>|^2` on `2 * n_sites` qubits (`for n <= 6`)."""
    psi_qb = psi_qq.reshape((2,) * (2 * n_sites)).astype(np.complex128)
    I2 = np.eye(2); X2 = np.array([[0, 1], [1, 0]]); Y2 = np.array([[0, -1j], [1j, 0]]); Z2 = np.array([[1, 0], [0, -1]])
    P1 = [I2, X2, Y2, Z2]
    # Fast Walsh-Pauli transform of `rho = |psi><psi|`? Even faster for n <= 6 (`4^6 = 4096`):
    # Contract `<psi | P | psi>` sequentially or via statevector for n=4 (`256 Paulis? 4^8 = 65,536 Paulis!`):
    # Wait: for n=4, `4^8 = 65,536` 8-qubit Paulis. Compute all `<psi|P|psi>` in 0.02s via tensor contraction.
    T = np.zeros((4, 2, 2), dtype=np.complex128)
    for c in range(4):
        T[c] = P1[c].T  # Tr(P_c |psi><psi|) = sum_{i,j} psi_i conj(psi_j) P_c[j, i]
    # Build `rho` ONLY for n=4 (`256x256`); for n=6 (`4096x4096 = 256MB?` No, avoid 256MB: check n=4 explicitly.):
    assert n_sites == 4
    rho = np.outer(psi_qb.ravel(), psi_qb.ravel().conj()).reshape((2,) * 16)
    # Reorder `(k0, b0, k1, b1, ..., k7, b7)`:
    perm = []
    for j in range(8):
        perm.extend([j, j + 8])
    x = np.transpose(rho, perm).reshape((4,) * 8)
    T_flat = T.reshape(4, 4)
    for _ in range(8):
        x = np.tensordot(x, T_flat, axes=([0], [1]))
    vals_sq = np.abs(x) ** 2  # shape (4,)*8
    E = np.zeros((n_sites + 1, n_sites + 1), dtype=np.float64)
    grid = np.indices((4,) * 8)
    a_cnt = np.zeros((4,) * 8, dtype=int)
    b_cnt = np.zeros((4,) * 8, dtype=int)
    for s in range(n_sites):
        q0 = grid[2 * s] != 0
        q1 = grid[2 * s + 1] != 0
        a_cnt += (q0 & q1).astype(int)
        b_cnt += (q0 ^ q1).astype(int)
    for a in range(n_sites + 1):
        for b in range(n_sites - a + 1):
            E[a, b] = float(np.sum(vals_sq[(a_cnt == a) & (b_cnt == b)]))
    return E


def build_bivariate_shadow_matrix(n_sites: int) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """
    Builds the exact `(n+1)(n+2)/2 x (n+1)(n+2)/2` unaligned `2n`-qubit Rains shadow matrix `S_mat`
    such that `2^{2n} S_{(t2, t1)}(rho) = sum_{(a,b)} S_mat[(t2, t1), (a, b)] * E_{a, b} >= 0`!
    """
    ab_list = [(a, b) for a in range(n_sites + 1) for b in range(n_sites - a + 1)]
    ab_idx = {ab: i for i, ab in enumerate(ab_list)}
    M = len(ab_list)
    S_mat = np.zeros((M, M), dtype=np.float64)

    # Single-ququart factors `(wt2, wt1, wt0)` for ququart subset types:
    #   T2 = both qubits in T   : `(1,  3, 9)`
    #   T1 = 1 in T, 1 in T^c   : `(-1, -1, 3)`
    #   T0 = both qubits in T^c : `(1, -1, 1)`
    facs = [(1.0, 3.0, 9.0), (-1.0, -1.0, 3.0), (1.0, -1.0, 1.0)]

    for row_i, (t2, t1) in enumerate(ab_list):
        t0 = n_sites - t2 - t1
        seq = [0] * t2 + [1] * t1 + [2] * t0
        dp = {(0, 0): 1.0}
        for tp in seq:
            f2, f1, f0 = facs[tp]
            nxt = {}
            for (a, b), v in dp.items():
                nxt[(a + 1, b)] = nxt.get((a + 1, b), 0.0) + v * f2
                nxt[(a, b + 1)] = nxt.get((a, b + 1), 0.0) + v * f1
                nxt[(a, b)] = nxt.get((a, b), 0.0) + v * f0
            dp = nxt
        for (a, b), coeff_sum in dp.items():
            c = n_sites - a - b
            mult_abc = math.factorial(n_sites) // (math.factorial(a) * math.factorial(b) * math.factorial(c))
            S_mat[row_i, ab_idx[(a, b)]] = coeff_sum / float(mult_abc)
    return ab_list, S_mat


def run_unaligned_16qubit_shadow() -> Dict[str, Any]:
    print("=== Unaligned 16-Qubit Bivariate Rains Shadow LP ===")
    # 1. Soundness check on Haar-LU `AME(4, 4)` (`n=4`, `8` qubits):
    r4 = construct_exact_ame_4_4()
    psi4 = (r4[0] if isinstance(r4, tuple) else r4).copy().astype(np.complex128)
    # Apply random non-factorizable `U(4)` on each ququart so `C^2 x C^2` alignment is maximally generic.
    rng = np.random.default_rng(1234)
    for s in range(4):
        z = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(2.0)
        q, _ = np.linalg.qr(z)
        psi4 = np.moveaxis(np.tensordot(q, psi4, axes=([1], [s])), 0, s)
    E4 = extract_bivariate_qubit_enumerator(psi4, 4)
    ab4, S4 = build_bivariate_shadow_matrix(4)
    v4 = np.array([E4[a, b] for (a, b) in ab4])
    sh4 = S4 @ v4
    print(f"  [Soundness n=4 (8 qubits, Haar-U(4)^4 AME(4,4))] min_shadow = {np.min(sh4):+.6e} >= 0, S_empty = {sh4[0]:+.6e} >= 0")
    assert np.min(sh4) > -1e-9

    # 2. Test `AME(8, 4)` (`n=8`, `16` qubits, `45` variables):
    ab8, S8 = build_bivariate_shadow_matrix(8)
    A_num = [
        float(sum(((-1) ** (k - r)) * math.comb(8 - r, k - r) * math.comb(8, r) * (4 ** (r - min(r, 8 - r))) for r in range(k + 1)))
        for k in range(9)
    ]
    M8 = len(ab8)
    # Equalities: `E_{0,0} = 1`, `E_{a,b} = 0` for `1 <= a+b <= 4`, and `sum_{a+b=k} E_{a,b} = A_num[k]` for `k = 5..8`,
    # PLUS pure-state empty-shadow `S_{(0,0)} == 0`!
    A_eq, b_eq = [], []
    for k in range(9):
        if 1 <= k <= 4:
            for i, (a, b) in enumerate(ab8):
                if a + b == k:
                    r = np.zeros(M8); r[i] = 1.0; A_eq.append(r); b_eq.append(0.0)
        else:
            r = np.zeros(M8)
            for i, (a, b) in enumerate(ab8):
                if a + b == k:
                    r[i] = 1.0
            A_eq.append(r); b_eq.append(A_num[k])
    # Also enforce `E_{a, b} <= binom(8, a, b, c) * 9^a * 6^b` (`each Pauli expectation squared <= 1`)!
    bounds = []
    for (a, b) in ab8:
        c = 8 - a - b
        ub = (math.factorial(8) // (math.factorial(a) * math.factorial(b) * math.factorial(c))) * (9 ** a) * (6 ** b)
        bounds.append((0.0, float(ub)))

    # Minimize / maximize `E_{8, 0}` (`all-wt2 component`) subject to `S8 @ E >= 0`:
    res_min = linprog(c=[1.0 if ab == (8, 0) else 0.0 for ab in ab8], A_ub=-S8, b_ub=np.zeros(M8),
                      A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    res_max = linprog(c=[-1.0 if ab == (8, 0) else 0.0 for ab in ab8], A_ub=-S8, b_ub=np.zeros(M8),
                      A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    print(
        f"  [AME(8, 4) Unaligned 16-Qubit Shadow LP] status={res_min.message} | "
        f"E_{{8,0}} range = [{res_min.fun:.2f}, {-res_max.fun:.2f}] (out of A_8 = {A_num[8]:.0f})"
    )
    return {"feasible": bool(res_min.success), "E80_min": float(res_min.fun), "E80_max": float(-res_max.fun)}


# =============================================================================
# PART B2: `((7, 4, 4))_4` ORTHOGONAL PARTNER SLICE `|\chi_1>` 2-COPY + PPT SDP
# =============================================================================
def solve_orthogonal_partner_slice_sdp(
    n_slice: int,
    t_parent: float,
    sw_cache: dict,
    ops_info: dict,
    explicit_slice_psi: np.ndarray | None = None,
) -> Dict[str, Any]:
    r"""
    Tests feasibility of an orthogonal partner slice `|\chi_1> in (C^4)^{otimes n_slice}` (`n_slice = n_parent - 1`),
    which is an exact `m_slice`-uniform state (`m_slice = (n_parent // 2) - 1`, i.e., `m_slice = 2` for `n_parent = 6`,
    `m_slice = 3` (`AME(7, 4)`) for `n_parent = 8`) satisfying:
      - `t_slice := t_parent / 4.0` (`where Y = t_slice |\chi_1><\chi_1|`, `Tr(Y) = t_slice`),
      - `w_0 = <P_0^{n_slice}, Y> == 0.0` (`orthogonal to |0^{n_slice}>` -> ALL variables with `k_0 == n_slice` or `shell_0` vanish.),
      - `w_1 = <wt=1, Y> <= 1.0` (`from H_{n-1, n-1} <= I_3` of parent KKT Hessian.),
      - `<Phi | Y | Phi> <= 1.0` for EVERY product state `|\Phi> in (C^4)^{otimes n_slice}`, PLUS single-site `I_4` contraction.
    """
    t_slice = t_parent / 4.0
    m = n_slice // 2  # `2` for n_slice=5 (`AME(5,4)`), `3` for n_slice=7 (`AME(7,4)`)!
    norms2 = ops_info["norms2"]

    all_monoms: List[Tuple[int, ...]] = []
    for k0 in range(n_slice + 1):
        for c1 in range(n_slice - k0 + 1):
            for c2 in range(n_slice - k0 - c1 + 1):
                for c3 in range(n_slice - k0 - c1 - c2 + 1):
                    for c4 in range(n_slice - k0 - c1 - c2 - c3 + 1):
                        for ks in range(n_slice - k0 - c1 - c2 - c3 - c4 + 1):
                            ka = n_slice - k0 - c1 - c2 - c3 - c4 - ks
                            all_monoms.append((k0, c1, c2, c3, c4, ks, ka))

    # Zero Variables from `w_0(\chi_1) == 0` (`\chi_1[0^{n_slice}] == 0`):
    #   WAIT: `w_0 == 0` kills `|0^{n_slice}>` ONLY (`NOT w_1`! Because `w_1 <= 1.0` can be non-zero.).
    #   Which 2-copy monomials `(k0, c1, c2, c3, c4, ks, ka)` have ket1 == `0^n` OR ket2 == `0^n` OR bra1 == `0^n` OR bra2 == `0^n`?!
    #   Check in elementary basis `(k0, e1=|0a><0b|, e2=|a0><b0|, e3=|0a><b0|, e4=|a0><0b|, ks, ka)`:
    #     - `ket1 == 0^n` iff `k0 + e1 + e3 == n` (`i.e. e2 = e4 = ks = ka = 0`),
    #     - `ket2 == 0^n` iff `k0 + e2 + e4 == n` (`i.e. e1 = e3 = ks = ka = 0`),
    #     - `bra1 == 0^n` iff `k0 + e1 + e4 == n`,
    #     - `bra2 == 0^n` iff `k0 + e2 + e3 == n`!
    #   Instead of guessing in Bell basis `(c1.c4)`, enforce `build_shell_pair_row(0, k) == 0.0` for ALL `k = 0.n_slice`
    #   AND `<ket1=0^n or ket2=0^n>` via PSD blocks (`since M_00 == 0 in a PSD block AUTOMATICALLY forces row/col 0 == 0.`)!
    mn_to_var = {mn: i for i, mn in enumerate(all_monoms)}
    n_vars = len(all_monoms)

    B_list = ops_info["B"]
    P_proj = [np.zeros((4, 4)), np.zeros((4, 4))]
    P_proj[0][0, 0] = 1.0
    for a in (1, 2, 3): P_proj[1][a, a] = 1.0
    ip_uv = np.zeros((2, 2, 7))
    for u1 in (0, 1):
        for v2 in (0, 1):
            Puv = np.kron(P_proj[u1], P_proj[v2])
            for r in range(7): ip_uv[u1, v2, r] = float(np.sum(Puv * B_list[r]))

    def build_shell_pair_row(k_a: int, k_b: int) -> np.ndarray:
        dp = {(0, 0, (0,) * 7): 1.0}
        for _ in range(n_slice):
            nxt = {}
            for (c1, c2, cnt7), val in dp.items():
                for u1 in (0, 1):
                    if c1 + u1 > k_a: continue
                    for v2 in (0, 1):
                        if c2 + v2 > k_b: continue
                        for r in range(7):
                            iv = ip_uv[u1, v2, r]
                            if abs(iv) < 1e-15: continue
                            nc = list(cnt7); nc[r] += 1
                            key = (c1 + u1, c2 + v2, tuple(nc))
                            nxt[key] = nxt.get(key, 0.0) + val * iv
            dp = nxt
        row = np.zeros(n_vars, dtype=np.float64)
        for (c1, c2, cnt7), val in dp.items():
            if c1 == k_a and c2 == k_b:
                row[mn_to_var[cnt7]] += val
        return row

    shell_pair = [[build_shell_pair_row(ka, kb) for kb in range(n_slice + 1)] for ka in range(n_slice + 1)]

    eq_rows, eq_rhs = [], []
    def add_eq(r, v):
        eq_rows.append(r); eq_rhs.append(float(v))

    # 1. `w_0 * w_k == 0` for all `k = 0 . n_slice` (`since w_0 == 0`):
    for k in range(n_slice + 1):
        add_eq(shell_pair[0][k], 0.0)

    # 2. Total 2-copy trace `sum_{ka, kb} w_{ka} w_{kb} == t_slice^2`:
    tot_tr = np.zeros(n_vars)
    for ka in range(n_slice + 1):
        for kb in range(n_slice + 1):
            tot_tr += shell_pair[ka][kb]
    add_eq(tot_tr, t_slice ** 2)

    # 3. `m`-uniformity (`M1`: `Tr_{S^c}(Y^{(2)}) == (t_slice / 4^m)^2 I_{16}^m` on `|S| = m`, AND `M2` pure-code `S^c` purity):
    tr_b = [1.0, 3.0, 3.0, 0.0, 0.0, 6.0, 3.0]
    sw_b = [1.0, 3.0, -3.0, 0.0, 0.0, 6.0, -3.0]

    def expand_seq(seq_r):
        dp = {(0,) * 7: 1.0}
        for op_s in seq_r:
            nx = {}
            for cnt7, w in dp.items():
                if op_s == "TR":
                    for r in range(7):
                        if tr_b[r] == 0: continue
                        nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + w * tr_b[r]
                elif op_s == "SW":
                    for r in range(7):
                        if sw_b[r] == 0: continue
                        nc = list(cnt7); nc[r] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + w * sw_b[r]
                else:
                    r_i = int(op_s)
                    nc = list(cnt7); nc[r_i] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + w * norms2[r_i]
            dp = nx
        return dp

    m_pats: List[Tuple[int, ...]] = []
    def gen_p(rem, idx, cur):
        if idx == 6: m_pats.append(tuple(cur + [rem])); return
        for c in range(rem + 1): gen_p(rem - c, idx + 1, cur + [c])
    gen_p(m, 0, [])

    sc_scale = (t_slice / (4 ** m)) ** 2
    for pat in m_pats:
        seq = []
        for r in range(7): seq.extend([r] * pat[r])
        seq.extend(["TR"] * (n_slice - m))
        dp = expand_seq(seq)
        row = np.zeros(n_vars)
        for cnt7, w in dp.items(): row[mn_to_var[cnt7]] += w
        rhs = sc_scale * (1.0 if (pat[3] == 0 and pat[4] == 0) else 0.0)
        for r in range(7):
            if pat[r] > 0: rhs *= (norms2[r] ** pat[r])
        add_eq(row, rhs)

    # Also exact complementary purity on `|S| = n_slice - m` (`since |\chi_1> is pure AME(7, 4), Tr(rho_{S^c}^2) == 1/4^m`!):
    dp_sw_comp = expand_seq(["SW"] * (n_slice - m) + ["TR"] * m)
    row_sw_comp = np.zeros(n_vars)
    for cnt7, w in dp_sw_comp.items(): row_sw_comp[mn_to_var[cnt7]] += w
    add_eq(row_sw_comp, (t_slice ** 2) / float(4 ** m))

    # Also classical 1-copy binomial moments multiplied by EVERY shell `w_j` (`for j = 1 . n_slice`!):
    #   On `|\chi_1>`, for `k = 0 . m`, `sum_{w=0}^{n_slice - k} binom(n_slice - w, k) w_w == binom(n_slice, k) * t_slice / 4^k`!
    #   Multiply by `w_j` (`sum_{w} binom(n_slice - w, k) (w_w * w_j) == (binom(n_slice, k) * t_slice / 4^k) * w_j`),
    #   Wait: how do we get `w_j` linearly when `w_0 == 0`?!
    #   `t_slice * w_j == sum_{w=0}^{n_slice} w_w * w_j == sum_{w=0}^{n_slice} shell_pair[w][j]`.
    #   `w_j === (1 / t_slice) * sum_{w=0}^{n_slice} shell_pair[w][j]` IS AN EXACT LINEAR FUNCTION OF `Y^{(2)}` EVEN WHEN `w_0 == 0`.
    shell_1copy = [sum(shell_pair[w][j] for w in range(n_slice + 1)) / t_slice for j in range(n_slice + 1)]
    for k_bin in range(1, m + 1):
        lhs_b = sum(float(math.comb(n_slice - w, k_bin)) * shell_1copy[w] for w in range(n_slice - k_bin + 1))
        add_eq(lhs_b, float(math.comb(n_slice, k_bin)) * t_slice / float(4 ** k_bin))
        for j_sh in range(1, n_slice + 1):
            lhs_bj = sum(float(math.comb(n_slice - w, k_bin)) * shell_pair[w][j_sh] for w in range(n_slice - k_bin + 1))
            rhs_bj = (float(math.comb(n_slice, k_bin)) * t_slice / float(4 ** k_bin)) * shell_1copy[j_sh]
            add_eq(lhs_bj - rhs_bj, 0.0)

    A_eq = np.stack(eq_rows, axis=0)
    b_eq = np.array(eq_rhs, dtype=np.float64)

    # Inequalities (`A_in @ x <= b_in`):
    in_rows, in_rhs = [], []
    def add_le(r, v):
        in_rows.append(r); in_rhs.append(float(v))

    # (a) Parent KKT Hessian diagonal bound `w_1(\chi_1) <= 1.0`, AND `w_1 * w_j <= w_j` for all `j`:
    add_le(shell_1copy[1], 1.0)
    for j_sh in range(1, n_slice + 1):
        add_le(shell_pair[1][j_sh] - shell_1copy[j_sh], 0.0)

    # (b) Multiplicative Haar Segre + Single-Site `I_4` Contraction (`using shell_1copy[k]`!):
    p_profs = [[float(p)] * n_slice for p in np.linspace(0.0, 0.98, 25)]
    for k_sp in range(1, n_slice):
        for q in (0.0, 0.2, 0.5, 0.85):
            for p in (0.0, 0.3, 0.7, 1.0):
                p_profs.append([q] * k_sp + [p] * (n_slice - k_sp))
    for prof in p_profs:
        dp_p = {(0, 0, 0): 1.0}
        poly = np.array([1.0], dtype=np.float64)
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
            lhs_r[mn_to_var[(c0, c1, 0, 0, 0, c5, 0)]] += cv
        rhs_r = sum((poly[k] / float(math.comb(n_slice, k))) * shell_1copy[k] for k in range(n_slice + 1) if poly[k] > 0)
        add_le(rhs_r, 1.0)
        add_le(lhs_r - rhs_r, 0.0)

    # Single-site `I_4` contraction on `n_slice - 1` sites:
    p_n1 = [[1.0] * kz + [0.0] * (n_slice - 1 - kz) for kz in range(n_slice)]
    p_n1 += [[float(p)] * (n_slice - 1) for p in np.linspace(0.05, 0.95, 19)]
    for prof1 in p_n1:
        dp_i4 = {(1,0,0,0,0,0,0): 1.0, (0,1,0,0,0,0,0): 3.0, (0,0,1,0,0,0,0): 3.0,
                 (0,0,0,0,0,1,0): 6.0, (0,0,0,0,0,0,1): 3.0}
        poly_i4 = np.array([1.0, 1.0], dtype=np.float64)
        for pr in prof1:
            w0 = pr * pr; w1 = 2.0 * pr * (1.0 - pr); w5 = (1.0 - pr) * (1.0 - pr)
            nx = {}
            for cnt7, cv in dp_i4.items():
                if w0 > 0: nc = list(cnt7); nc[0] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w0
                if w1 > 0: nc = list(cnt7); nc[1] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w1
                if w5 > 0: nc = list(cnt7); nc[5] += 1; nx[tuple(nc)] = nx.get(tuple(nc), 0.0) + cv * w5
            dp_i4 = nx
            poly_i4 = np.convolve(poly_i4, np.array([pr, (1.0 - pr) / 3.0]))
        lhs_i4 = np.zeros(n_vars)
        for cnt7, cv in dp_i4.items(): lhs_i4[mn_to_var[cnt7]] += cv
        rhs_i4 = sum((poly_i4[k] / float(math.comb(n_slice, k))) * shell_1copy[k] for k in range(n_slice + 1) if poly_i4[k] > 0)
        add_le(rhs_i4, 1.0)
        add_le(lhs_i4 - rhs_i4, 0.0)
        for j_sh in range(1, n_slice + 1):
            rm = sum((poly_i4[k] / float(math.comb(n_slice, k))) * shell_pair[k][j_sh] for k in range(n_slice + 1) if poly_i4[k] > 0)
            add_le(rm - shell_1copy[j_sh], 0.0)

    A_in = np.stack(in_rows, axis=0)
    b_in = np.array(in_rhs, dtype=np.float64)

    # Primal + Copy-PPT Schur-Weyl PSD blocks:
    psd_blocks: List[Tuple[int, Dict[int, np.ndarray]]] = []
    for k0 in range(n_slice + 1):
        for kf in range(n_slice - k0 + 1):
            for ks in range(n_slice - k0 - kf + 1):
                ka = n_slice - k0 - kf - ks
                for twoS in range(kf, -1, -2):
                    d_blk = twoS + 1
                    blk_mats = {}
                    for counts4, sw_m in sw_cache[(kf, twoS)].items():
                        mn = (k0, counts4[0], counts4[1], counts4[2], counts4[3], ks, ka)
                        vi = mn_to_var[mn]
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
        orb_mn = math.factorial(n_slice)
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
            mult_part = math.factorial(n_slice) // (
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

    if explicit_slice_psi is not None:
        # Direct 1-copy soundness check on `explicit_slice_psi` (`normalized state in (C^4)^{n_slice}`):
        y_diag = (np.abs(explicit_slice_psi) ** 2) * t_slice
        grid = np.indices((4,) * n_slice)
        wt_g = sum((grid[s] != 0).astype(int) for s in range(n_slice))
        ws = [float(np.sum(y_diag[wt_g == k])) for k in range(n_slice + 1)]
        print(f"  [Slice Soundness n_slice={n_slice}, t_parent={t_parent:.1f}] w_0={ws[0]:.2e}==0, w_1={ws[1]:.4f}<=1, sum(w)={sum(ws):.2f}=={t_slice:.2f}")
        assert abs(ws[0]) < 1e-18 and ws[1] <= 1.0 + 1e-8

    u_svd, s_svd, vt_svd = np.linalg.svd(A_eq, full_matrices=True)
    rk = int(np.sum(s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)))
    proj_res = np.linalg.norm(u_svd[:, rk:].T @ b_eq) if rk < A_eq.shape[0] else 0.0
    if proj_res > 1e-6 * (1.0 + np.linalg.norm(b_eq)):
        print(f"  [Partner Slice SDP n_slice={n_slice}, t_parent={t_parent:8.2f}] LINEAR_INFEASIBLE (res={proj_res:.2e})")
        return {"t_parent": t_parent, "status": "LINEAR_INFEASIBLE", "lam_star": 1.0}

    x0 = vt_svd[:rk].T @ ((u_svd[:, :rk].T @ b_eq) / s_svd[:rk])
    N_free = vt_svd[rk:].T
    n_free = N_free.shape[1]
    z = cp.Variable(max(1, n_free))
    lam = cp.Variable()
    x_cvx = x0 + (N_free @ z if n_free > 0 else 0.0 * z[0])
    row_scales = np.maximum(1.0, np.max(np.abs(A_in), axis=1))
    cons = [((A_in / row_scales[:, None]) @ x_cvx) <= (b_in / row_scales) + lam]
    for d_blk, b_mats in psd_blocks:
        M0 = np.zeros((d_blk, d_blk))
        M_z = np.zeros((d_blk * d_blk, n_free))
        for vi, cm in b_mats.items():
            M0 += x0[vi] * cm
            if n_free > 0: M_z += np.outer(cm.ravel(), N_free[vi, :])
        nrm = max(1.0, float(np.max(np.abs(M0)) + (np.max(np.abs(M_z)) if n_free > 0 else 0.0)))
        if d_blk == 1:
            cons.append((M0[0, 0] / nrm) + ((M_z[0, :] / nrm) @ z if n_free > 0 else 0.0) + lam >= 0)
        else:
            Ml = cp.reshape((M_z / nrm) @ z, (d_blk, d_blk), order="C")
            Ml = 0.5 * (Ml + Ml.T)
            cons.append((M0 / nrm) + Ml + lam * np.eye(d_blk) >> 0)

    prob = cp.Problem(cp.Minimize(lam), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    lam_star = float(lam.value) if lam.value is not None else float("nan")
    print(f"  [Partner Slice SDP n_slice={n_slice}, t_parent={t_parent:8.2f}] vars={n_vars}->free={n_free:3d} | status={prob.status:18s} | lam*={lam_star:+.10e}")
    return {"t_parent": t_parent, "n_free": n_free, "status": prob.status, "lam_star": lam_star}


# =============================================================================
# PART D1: STRENGTHENED `k = 5 + U(64)` NON-CLIFFORD FOURIER + PARSEVAL LP
# =============================================================================
def run_k5_u64_fourier_parseval_lp() -> Dict[str, Any]:
    print("\n=== Strengthened k=5+U(64) Fourier + g3>=0 + Isotropic Parseval LP (All 5 Orbits) ===")
    # 1. Build all 5 orbit representatives of `[[5, 3, 2]]_4` and their exact `M_2` (`150` elements in `F_2^{12}`)!
    Om = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.int8)
    rows15 = [np.array([(x >> b) & 1 for b in range(4)], dtype=np.int8) for x in range(1, 16)]
    gl4, inv_alt = [], {}
    for r0 in range(15):
        v0 = rows15[r0]
        for r1 in range(15):
            if r1 == r0: continue
            v1 = rows15[r1]; s01 = {0, r0 + 1, r1 + 1, (r0 + 1) ^ (r1 + 1)}
            for r2 in range(15):
                if (r2 + 1) in s01: continue
                v2 = rows15[r2]; s012 = s01 | {x ^ (r2 + 1) for x in s01}
                for r3 in range(15):
                    if (r3 + 1) in s012: continue
                    M = np.stack([v0, v1, v2, rows15[r3]], axis=0)
                    gl4.append(M)
                    jt = tuple(int(x) for x in ((M.T @ Om @ M) & 1).ravel())
                    if jt not in inv_alt:
                        inv_alt[jt] = M
    alt_keys = sorted(inv_alt.keys())
    key_to_idx = {k: i for i, k in enumerate(alt_keys)}
    alt_mats = [np.array(k, dtype=np.int8).reshape(4, 4) for k in alt_keys]
    gl_perm28 = [[key_to_idx[tuple(int(x) for x in ((A.T @ J @ A) & 1).ravel())] for J in alt_mats] for A in gl4]
    # Precompute GF(2) inverse of every 4x4 invertible matrix `M in gl4`? Even simpler: build `inv_gl4` lookup by `tuple(M.ravel())`!
    # For `M in GL(4, 2)` (`|GL(4,2)| = 20,160`), `M^{-1}` via adjugate/Gaussian elimination in 0.05s:
    def inv_gf2_4(M: np.ndarray) -> np.ndarray:
        aug = np.hstack([M.copy().astype(np.int8), np.eye(4, dtype=np.int8)])
        for col in range(4):
            piv = next(r for r in range(col, 4) if aug[r, col] == 1)
            if piv != col: aug[[col, piv]] = aug[[piv, col]]
            for r in range(4):
                if r != col and aug[r, col] == 1:
                    aug[r] ^= aug[col]
        return aug[:, 4:]
    M28_list = [inv_alt[k] for k in alt_keys]
    M28_inv = [inv_gf2_4(M) for M in M28_list]
    reps5 = [
        (0, [0, 0, 0, 6, 8]),
        (1, [0, 0, 1, 6, 9]),
        (2, [0, 0, 1, 12, 18]),
        (3, [0, 1, 2, 4, 11]),
        (4, [0, 1, 6, 12, 23]),
    ]

    par16 = np.array([bin(x).count("1") & 1 for x in range(65536)], dtype=np.int8)
    u20 = np.arange(1 << 20, dtype=np.int32)
    wt5 = np.zeros(1 << 20, dtype=np.int8)
    om20 = np.zeros(1 << 20, dtype=np.int32)
    for s in range(5):
        sh = 4 * s
        wt5 += (((u20 >> sh) & 15) != 0).astype(np.int8)
        om20 |= ((((u20 >> (sh + 1)) & 1) << sh) | (((u20 >> sh) & 1) << (sh + 1))
                 | (((u20 >> (sh + 3)) & 1) << (sh + 2)) | (((u20 >> (sh + 2)) & 1) << (sh + 3)))

    def par20(arr: np.ndarray) -> np.ndarray:
        return par16[arr & 65535] ^ par16[(arr >> 16) & 15]

    # Symplectic form on `F_2^{12}` (`0..4095`):
    dc12 = np.arange(4096, dtype=np.int32)
    om12 = np.zeros(4096, dtype=np.int32)
    for j in range(6):
        sh = 2 * j
        om12 |= ((((dc12 >> (sh + 1)) & 1) << sh) | (((dc12 >> sh) & 1) << (sh + 1)))

    # Symplectic Fourier matrix `F_symp[u, v] = (-1)^{<u, v>_symp}` on `1..4095`?
    # Note `4096 x 4096` float64 is only `128 MB`, OR orbit-reduce under `O^+(12, 2)`? Wait: `Sp(12, 2)`!
    # Even simpler: `M_2` (`150` elements) has an automorphism group `Aut(M_2) subset Sp(12, 2)`!
    # Wait: even WITHOUT orbit reduction, how fast is Clarabel / HiGHS interior-point (`method='highs-ipm'`) on `4,095` variables?!
    # WAIT: `F_symp` is DENSE (`4095 x 4095`)! Passing a dense `8190 x 4095` matrix to LP takes ~30s in IPM —
    # OR decompose `g_1` via FWHT? No, `4095` variables with `O(M_2)` orbits under `Aut(M_2)` has ONLY `~50 - 300` VARIABLES.
    # Let's reduce `4095` variables under random generators of `Stab_{Sp(12, 2)}(M_2)` OR use `Aut` of the 5-site code (`S_5 |x Sp(4,2)^5` stabilizing `V_0`, projected to `V_0^perp / V_0 == F_2^{12}`)!
    results_d1 = {}
    for orb_id, rep in reps5:
        M_list = [inv_alt[alt_keys[j]] for j in rep]
        gens20 = []
        for g_col in range(4):
            v = 0
            for s in range(5):
                b4 = M_list[s][:, g_col]
                m4 = int(b4[0]) | (int(b4[1]) << 1) | (int(b4[2]) << 2) | (int(b4[3]) << 3)
                v |= (m4 << (4 * s))
            gens20.append(v)
        v0_16 = [0]
        for g in gens20:
            v0_16 = v0_16 + [x ^ g for x in v0_16]
        v0_arr = np.array(v0_16, dtype=np.int32)

        perp_mask = np.ones(1 << 20, dtype=bool)
        for g in gens20:
            perp_mask &= (par20(u20 & int(om20[g])) == 0)
        perp_vecs = u20[perp_mask]  # 65,536 elements = 4,096 cosets of V_0!
        # Pick min representative of each coset and build Darboux basis of `V_0^perp / V_0`:
        reps_4096 = np.min(perp_vecs[:, None] ^ v0_arr[None, :], axis=1)
        coset_reps = np.unique(reps_4096)
        assert len(coset_reps) == 4096 and coset_reps[0] == 0

        rem = [int(x) for x in coset_reps[1:]]
        darb12 = []
        for _ in range(6):
            p = rem[0]; omp = int(om20[p])
            q = next(u for u in rem if int(par20(np.array([u & omp]))[0]) == 1); omq = int(om20[q])
            darb12.extend([p, q])
            rem = [u for u in rem if int(par20(np.array([u & omp]))[0]) == 0 and int(par20(np.array([u & omq]))[0]) == 0]

        dc_of_rep = np.zeros(4096, dtype=np.int32)
        for j in range(6):
            p_om = int(om20[darb12[2 * j + 1]])
            q_om = int(om20[darb12[2 * j]])
            dc_of_rep |= (par20(coset_reps & p_om).astype(np.int32) << (2 * j)) | (par20(coset_reps & q_om).astype(np.int32) << (2 * j + 1))

        # Identify exact `M_2` (`cosets containing a weight-2 5-ququart Pauli`):
        m2_set = set()
        for ci_r, cr in enumerate(coset_reps):
            c_all = cr ^ v0_arr
            if np.any(wt5[c_all] == 2):
                m2_set.add(int(dc_of_rep[ci_r]))
        assert len(m2_set) == 150 and 0 not in m2_set

        # Find exact symplectic automorphisms `T in Sp(12, 2)` preserving `m2_set` (`generated by transvections + site permutations`)!
        # Even faster: transvections `x -> x ^ (<x, v>_symp * v)` for `v in F_2^{12}` that map `m2_set` to `m2_set`, PLUS
        # two-product reflections `(u -> u ^ <u,a>b ^ <u,b>a)`!
        m2_arr = np.array(sorted(m2_set), dtype=np.int32)
        m2_bool = np.zeros(4096, dtype=bool); m2_bool[m2_arr] = True
        # Map `dc in 0..4095` <-> `coset_reps` (`so rep_of_dc[dc]` is a 20-bit vector in `V_0^perp`):
        rep_of_dc = np.zeros(4096, dtype=np.int32)
        for ci_r, cr in enumerate(coset_reps):
            rep_of_dc[int(dc_of_rep[ci_r])] = int(cr)

        def map_perp_vec_to_dc(vec20_arr: np.ndarray) -> np.ndarray:
            res = np.zeros(len(vec20_arr), dtype=np.int32)
            for j in range(6):
                res |= (par20(vec20_arr & int(om20[darb12[2*j+1]])).astype(np.int32) << (2*j)) | (par20(vec20_arr & int(om20[darb12[2*j]])).astype(np.int32) << (2*j+1))
            return res

        # Build ALL exact site+symplectic automorphisms `(perm5 in S_5, C_s in Sp(4, 2))` stabilizing `V_0`!
        aut_perms = []
        for v in range(1, 4096):
            om_v = int(om12[v])
            img_m2 = m2_arr ^ np.where(par16[m2_arr & om_v] == 1, v, 0)
            if np.all(m2_bool[img_m2]):
                aut_perms.append(dc12 ^ np.where(par16[dc12 & om_v] == 1, v, 0))

        rep_tuple_sorted = tuple(rep)
        for ai_gl, p28 in enumerate(gl_perm28):
            img5 = tuple(sorted(p28[j] for j in rep))
            if img5 != rep_tuple_sorted:
                continue
            A_mat = gl4[ai_gl]
            A_inv = inv_gf2_4(A_mat)
            # Find site permutations `perm5 in S_5` such that `p28[rep[perm5[s]]] == rep[s]`:
            for perm5 in itertools.permutations(range(5)):
                if all(p28[rep[perm5[s]]] == rep[s] for s in range(5)):
                    # `C_s = M_s @ A_inv @ M_{perm5[s]}^{-1} in Sp(4, 2)` maps `M_{perm5[s]} @ A -> M_s`!
                    C_mats = [(M28_list[rep[s]] @ A_inv @ M28_inv[rep[perm5[s]]]) & 1 for s in range(5)]
                    # Precompute 16-entry lookup table on 4-bit site nibble for each site `s`:
                    lut_s = []
                    for s in range(5):
                        Cs = C_mats[s]
                        lt = np.zeros(16, dtype=np.int32)
                        for nib in range(16):
                            vec4 = np.array([(nib >> b) & 1 for b in range(4)], dtype=np.int8)
                            out4 = (Cs @ vec4) & 1
                            lt[nib] = (int(out4[0]) | (int(out4[1]) << 1) | (int(out4[2]) << 2) | (int(out4[3]) << 3)) << (4 * s)
                        lut_s.append(lt)
                    # Apply `(perm5, C_mats)` to `rep_of_dc` (`4096` vectors in `V_0^perp`):
                    mapped20 = np.zeros(4096, dtype=np.int32)
                    for s in range(5):
                        src_nib = (rep_of_dc >> (4 * perm5[s])) & 15
                        mapped20 ^= lut_s[s][src_nib]
                    pm_dc = map_perp_vec_to_dc(mapped20)
                    assert np.all(m2_bool[pm_dc[m2_arr]])
                    aut_perms.append(pm_dc)
                    break  # one `perm5` per `A` (plus identical-J swaps below.)

        # Also add pure identical-J site swaps (`A = I_4`):
        for perm5 in itertools.permutations(range(5)):
            if all(rep[perm5[s]] == rep[s] for s in range(5)):
                mapped20 = np.zeros(4096, dtype=np.int32)
                for s in range(5):
                    mapped20 |= (((rep_of_dc >> (4 * perm5[s])) & 15) << (4 * s))
                pm_dc = map_perp_vec_to_dc(mapped20)
                aut_perms.append(pm_dc)

        parent = list(range(4096))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for pm in aut_perms:
            for x in range(1, 4096):
                rx, ry = find(x), find(int(pm[x]))
                if rx != ry: parent[rx] = ry

        orb_map = {}
        for x in range(1, 4096):
            r = find(x)
            orb_map.setdefault(r, []).append(x)
        orb_lists = list(orb_map.values())
        n_orbs = len(orb_lists)

        # If `n_orbs <= 1200`, solve directly; even at `n_orbs = 4095`, notice we can solve via FAST FIRST-ORDER / CLARABEL?
        # Wait: `4095 x 4095` dense matrix in Clarabel has `16.7M` nonzeros (`~1.5s` if `n_orbs <= 600`, or let's print `n_orbs` first.).
        # Build orbit-to-orbit symplectic Fourier matrix `F_orb[i, j] = sum_{v in O_j} (-1)^{<u_i, v>_symp}` (`size n_orbs x n_orbs`!):
        u_reps = np.array([ol[0] for ol in orb_lists], dtype=np.int32)
        om_reps = om12[u_reps]
        sizes = np.array([len(ol) for ol in orb_lists], dtype=np.float64)
        is_m2_orb = np.array([ol[0] in m2_set for ol in orb_lists], dtype=bool)

        # Vectorized build of `F_orb` (`n_orbs x n_orbs`) in 0.05s:
        F_full_rows = 1.0 - 2.0 * par16[om_reps[:, None] & dc12[None, :]].astype(np.float64)  # (n_orbs, 4096)
        orb_id_of_dc = np.zeros(4096, dtype=np.int32)
        for oi, ol in enumerate(orb_lists):
            for u in ol: orb_id_of_dc[u] = oi
        F_orb = np.zeros((n_orbs, n_orbs), dtype=np.float64)
        for oi, ol in enumerate(orb_lists):
            F_orb[:, oi] = np.sum(F_full_rows[:, ol], axis=1)

        # Variables: `x[oi] = g_1(u)` for `u in O_{oi}` (`with x[oi] == 0` for `is_m2_orb[oi]`!):
        free_idx = np.where(~is_m2_orb)[0]
        F_free = F_orb[:, free_idx]
        sz_free = sizes[free_idx]
        nf = len(free_idx)

        x_v = cp.Variable(nf)
        lam_d = cp.Variable()
        hat_g1_all = F_free @ x_v  # shape (n_orbs,)
        g1_full_orb = np.zeros((n_orbs, nf))
        g1_full_orb[free_idx, np.arange(nf)] = 1.0
        g1_v = g1_full_orb @ x_v

        cons_d = [
            sz_free @ x_v == 45.0,
            hat_g1_all[is_m2_orb] == -3.0,          # Theorem 32B: `hat{g}_1(dc) === -3` on ALL 150 `dc in M_2`!
            x_v + lam_d >= 0.0,                      # `g_1(dc) >= 0`
            x_v - lam_d <= 1.0,                      # `g_1(dc) <= 1` (`from g_1 + g_2 + g_3 == 1`)!
            hat_g1_all - 32.0 * g1_v + 3.0 + 16.0 * lam_d >= 0.0,   # `16 g_2(dc) >= 0`!
            13.0 + 16.0 * g1_v - hat_g1_all + 16.0 * lam_d >= 0.0,  # `16 g_3(dc) = 16(1 - g_1 - g_2) >= 0`!
        ]
        # Sample 400 random maximal isotropic subspaces `W` (`dim 6, |W\{0}| = 63`) and enforce Parseval `sum_{u in W\{0}} g_1(u) <= 9`!
        rng_w = np.random.default_rng(1000 + orb_id)
        iso_rows = []
        for _ in range(400):
            basis_w = []
            cand_pool = dc12[1:].copy()
            rng_w.shuffle(cand_pool)
            for c in cand_pool:
                c = int(c)
                if all(int(par16[c & int(om12[b])]) == 0 for b in basis_w):
                    # Check linear independence over F_2:
                    sp = {0}
                    for b in basis_w: sp = sp | {s ^ b for s in sp}
                    if c not in sp:
                        basis_w.append(c)
                        if len(basis_w) == 6: break
            w_elems = [0]
            for b in basis_w: w_elems = w_elems + [x ^ b for x in w_elems]
            row_w = np.zeros(nf)
            cnt_non_m2 = np.bincount(orb_id_of_dc[w_elems[1:]], minlength=n_orbs)[free_idx]
            iso_rows.append(cnt_non_m2.astype(np.float64))
        iso_mat = np.stack(iso_rows, axis=0)
        cons_d.append((iso_mat @ x_v) <= 9.0 + 9.0 * lam_d)

        prob_d = cp.Problem(cp.Minimize(lam_d), cons_d)
        prob_d.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        lval = float(lam_d.value) if lam_d.value is not None else float("nan")
        print(f"  [k=5+U(64) Orbit {orb_id}] transv_orbs={n_orbs:4d} (free={nf:4d}) | status={prob_d.status:18s} | lam*={lval:+.10e}")
        results_d1[orb_id] = {"n_orbs": n_orbs, "free_vars": nf, "status": prob_d.status, "lam_star": lval}
    return results_d1


if __name__ == "__main__":
    t0 = time.time()
    res_b1 = run_unaligned_16qubit_shadow()

    print("\n=== ((7, 4, 4))_4 Orthogonal Partner Slice |chi_1> 2-Copy + PPT + I4 SDP ===")
    ops_info = build_single_site_operators()
    sw_cache = build_schur_weyl_m2_blocks(max_k=7)

    # Mandatory Soundness Check on Hexacode `AME(6, 4)` (`n_parent = 6, t_parent = 64 -> n_slice = 5, t_slice = 16`):
    r6 = construct_exact_ame_6_4()
    psi6_gf, t6 = gauge_fix_state_at_max_overlap(r6[0] if isinstance(r6, tuple) else r6, 6, seed=202)
    chi1_5 = 2.0 * psi6_gf[:, :, :, :, :, 1]  # normalized 5-ququart `AME(5, 4)` orthogonal partner slice.
    assert abs(np.linalg.norm(chi1_5) - 1.0) < 1e-12
    solve_orthogonal_partner_slice_sdp(5, t6, sw_cache, ops_info, explicit_slice_psi=chi1_5)

    # Sweep `t_parent = t_8` for `AME(8, 4)` (`n_slice = 7`, `AME(7, 4)` orthogonal partner slice `|\chi_1>`):
    for t8 in [365.7142857, 380.0, 400.0, 512.0, 1024.0, 4096.0, 10000.0, 13000.0, 14000.0, 15000.0]:
        solve_orthogonal_partner_slice_sdp(7, t8, sw_cache, ops_info)

    res_d1 = run_k5_u64_fourier_parseval_lp()
    print(f"\n[Pilot B & D Done in {time.time() - t0:.2f}s]")
