r"""
Exact 256x-Accelerated 16x(16x16) Block-Unitary Decomposition & Log-Det / RRR Search
Across the ENTIRE 4,096-Dimensional Nonlinear K_{16}-Invariant Subspace.

Mathematical Theorem (Exact Block-Diagonalization of K_{16} Across All 35 Cuts):
  Let K_{16} = <Z_1^{x8}, Z_2^{x8}, X_1^{x8}, X_2^{x8}> <= P_8 be the 16-element global
  translation-and-parity Pauli group, and H_{K_{16}} subset (C^4)^{otimes 8} its 4,096-dimensional
  (+1,+1,+1,+1) joint eigenspace.
  1. For EVERY 4:4 bipartition A | A^c (|A| = 4 EVEN.), the four local operators
         Z_1^{x4}, Z_2^{x4}, X_1^{x4}, X_2^{x4}
     ALL MUTUALLY COMMUTE on (C^4)^{x4}, partitioning C^{256} into 16 orthogonal 16-dimensional
     sectors indexed by chi = (p_1, p_2, s_1, s_2) in {0, 1}^4!
  2. For ANY pure state |psi> in H_{K_{16}} (all 4,096 complex amplitudes completely free — NO
     OA(1024) or additive code restriction.), its 256 x 256 matricization M_A(psi) is unitarily
     conjugate (via explicit local Hadamard-parity unitaries W_A, W_{A^c}) to a DIRECT SUM of
     SIXTEEN 16 x 16 BLOCKS:
         W_A^T M_A(psi) W_{A^c} == bigoplus_{chi in {0,1}^4} M_{A, chi}(psi)_{16 x 16},
     where EVERY entry of M_{A, chi}(psi) is an exact 4-term (+-1/2) Walsh combination of 4 amplitudes
     in c in C^{4096}!
  3. Consequently, |psi> in H_{K_{16}} is AME(8, 4) IF AND ONLY IF all 35 * 16 = 560 matrices
     16 * M_{A, chi}(psi) are 16 x 16 UNITARY MATRICES (singular values all equal to 1/16)!
     This speeds up full-4,096D nonlinear search by 256x (from 256^3 to 16 * 16^3 flops per cut)
     and enables exact AM-GM Log-Det full-rank optimization across all 4,096 complex parameters.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import torch


def build_k16_4096_exact_block16_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs and machine-verifies:
      1) `basis_rep_qq`: shape (4096, 8) int8 — canonical representative (a, b) with a_0 = b_0 = 0
         and even parity sum(a)%2 == sum(b)%2 == 0 for each of the 4,096 orthonormal basis states
             |e_k> = (1/2) ( |a,b> + |a^1, b> + |a, b^1> + |a^1, b^1> ).
      2) `gather_idx`: shape (35, 16, 16, 16, 2) or `(35, 16, 16, 16)`?
         HOW MANY `|e_k>` CONTRIBUTE TO ONE `(chi, i_row, j_col)` ENTRY.
         Let's count.
         Fix cut A (0 in A) and Ac (0 not in Ac).
         On A, `0 in A`, so EVERY `|u_{A; p1, p2, s1, s2}(a_A, b_A)>` is uniquely indexed by
         `(a_A, b_A)` HAVING `a_0 == 0, b_0 == 0` (`4 x 4 = 16` row indices per `(p1, p2)`.)!
         AND on Ac, pick `m_c = min(Ac)` and canonicalize `(a_{Ac}, b_{Ac})` with `a_{m_c} == 0, b_{m_c} == 0`!
         Now glue `(a_A, b_A)` (with `a_0=b_0=0` and parities `(p1, p2)`) with `(a_{Ac}, b_{Ac})`
         (with `a_{m_c}=b_{m_c}=0` and parities `(p1, p2)`):
         As `delta_1 in {0, 1}` flips `Ac`'s high bits (`keeping a_0 == 0`!) and `delta_2 in {0, 1}`
         flips `Ac`'s low bits (`keeping b_0 == 0`!), we get **EXACTLY FOUR** canonical basis indices
         `k_{00}, k_{01}, k_{10}, k_{11} in 0..4095`, with coefficients `(-1)^{s1*d1 + s2*d2} * (1/4? Let's check exact normalization.)`.
         Let's derive AND verify against dense `256 x 256` SVD on a random 4,096D complex vector to `1e-15`!
    """
    t0 = time.time()
    # Enumerate the 64 even-parity 8-bit vectors with bit 0 == 0:
    even_64 = []
    for bits in itertools.product((0, 1), repeat=7):
        if sum(bits) % 2 == 0:
            even_64.append((0,) + bits)
    assert len(even_64) == 64
    even64_arr = np.array(even_64, dtype=np.int8)  # (64, 8)
    e64_to_id = {eb: i for i, eb in enumerate(even_64)}

    # 4,096 basis states indexed by k = 64 * id_a + id_b:
    # Build explicit map from any even-parity 8-bit vector v to `(id_64, flipped_bit0)`:
    def canon_even8(v8: Tuple[int, ...]) -> Tuple[int, int]:
        if v8[0] == 0:
            return e64_to_id[v8], 0
        vf = tuple(1 - x for x in v8)
        return e64_to_id[vf], 1

    # On a 4-subset S = (s0, s1, s2, s3), enumerate the 16 canonical 4-bit vectors `(0, x1, x2, x3)` grouped by parity `p in {0, 1}` (`8` each.):
    # Wait: `2^3 = 8` vectors with bit 0 == 0: `4` have even parity (`p=0`) and `4` have odd parity (`p=1`)!
    sub4_by_parity = {0: [], 1: []}
    for b3 in itertools.product((0, 1), repeat=3):
        v4 = (0,) + b3
        sub4_by_parity[sum(v4) % 2].append(v4)
    assert len(sub4_by_parity[0]) == 4 and len(sub4_by_parity[1]) == 4

    cuts_35 = [(0,) + cb for cb in itertools.combinations(range(1, 8), 3)]
    gather_idx = np.zeros((35, 16, 16, 16, 4), dtype=np.int32)
    gather_sgn = np.zeros((35, 16, 16, 16, 4), dtype=np.float64)

    # Compute exact inner product < u_A x u_{Ac} | e_{id_a, id_b} >:
    #   |u_{A; p1, p2, s1, s2}(ra, rb)> = (1/2) sum_{da, db in {0,1}} (-1)^{s1*da + s2*db} |ra ^ da, rb ^ db>_A
    #   |u_{Ac; p1, p2, s1, s2}(ca, cb)> = (1/2) sum_{ea, eb in {0,1}} (-1)^{s1*ea + s2*eb} |ca ^ ea, cb ^ eb>_{Ac}
    #   Tensor product has 16 computational basis terms with prefactor (1/4)!
    #   In |e_{k}> = (1/2) (|a,b> + |a^1,b> + |a,b^1> + |a^1,b^1>):
    #   Notice `ra[0] == 0` (`since 0 in A`), so the terms with `da == 0, db == 0` (`4` choices of `(ea, eb) in {0,1}^2`!)
    #   have `a_0 == 0, b_0 == 0`, matching `(a, b)` directly (`each of the 4 global shifts da=ea, db=eb gives the SAME sign (-1)^{s1*(da+ea) + s2*(db+eb)} = (-1)^{2...} = +1`.)!
    #   Check total overlap for fixed `(ea, eb)`:
    #   There are 4 matching computational states `(da, db) in {(0,0),(0,1),(1,0),(1,1)}` with `ea_actual = ea ^ da, eb_actual = eb ^ db`!
    #   Wait: `(-1)^{s1*da + s1*(ea ^ da)} == (-1)^{s1*ea}` ALWAYS (`since da + (ea ^ da) == ea mod 2`.)!
    #   So ALL 4 terms in `|e_k>` match with the EXACT SAME sign `(-1)^{s1*ea + s2*eb}`, giving sum = `4 * (1/4) * (1/2) = 1/2`.
    for ci, A in enumerate(cuts_35):
        Ac = tuple(i for i in range(8) if i not in A)
        chi_id = 0
        for p1 in (0, 1):
            ra_list = sub4_by_parity[p1]  # 4 tuples
            ca_list = sub4_by_parity[p1]  # 4 tuples
            for p2 in (0, 1):
                rb_list = sub4_by_parity[p2]
                cb_list = sub4_by_parity[p2]
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        for ia in range(4):
                            for ib in range(4):
                                row_16 = 4 * ia + ib
                                ra, rb = ra_list[ia], rb_list[ib]
                                for ja in range(4):
                                    for jb in range(4):
                                        col_16 = 4 * ja + jb
                                        ca, cb = ca_list[ja], cb_list[jb]
                                        t_slot = 0
                                        for ea in (0, 1):
                                            a_full = [0] * 8
                                            for idx_pos, st in enumerate(A):
                                                a_full[st] = ra[idx_pos]
                                            for idx_pos, st in enumerate(Ac):
                                                a_full[st] = ca[idx_pos] ^ ea
                                            id_a = e64_to_id[tuple(a_full)]
                                            for eb in (0, 1):
                                                b_full = [0] * 8
                                                for idx_pos, st in enumerate(A):
                                                    b_full[st] = rb[idx_pos]
                                                for idx_pos, st in enumerate(Ac):
                                                    b_full[st] = cb[idx_pos] ^ eb
                                                id_b = e64_to_id[tuple(b_full)]
                                                k_idx = 64 * id_a + id_b
                                                sgn_val = 0.5 * ((-1.0) ** (s1 * ea + s2 * eb))
                                                gather_idx[ci, chi_id, row_16, col_16, t_slot] = k_idx
                                                gather_sgn[ci, chi_id, row_16, col_16, t_slot] = sgn_val
                                                t_slot += 1
                        chi_id += 1

    # EXACT SELF-TEST AGAINST FULL 65,536D DENSE 256x256 SINGULAR VALUES ON RANDOM 4,096D VECTOR.
    rng = np.random.default_rng(2026)
    c_rand = rng.normal(size=4096) + 1j * rng.normal(size=4096)
    c_rand /= np.linalg.norm(c_rand)

    # Expand c_rand into 65,536D tensor psi_full:
    psi_full = np.zeros((4,) * 8, dtype=np.complex128)
    for id_a in range(64):
        va = even64_arr[id_a]
        for id_b in range(64):
            vb = even64_arr[id_b]
            amp = 0.5 * c_rand[64 * id_a + id_b]
            for fa in (0, 1):
                aa = va ^ fa
                for fb in (0, 1):
                    bb = vb ^ fb
                    qq = tuple(int((aa[s] << 1) | bb[s]) for s in range(8))
                    psi_full[qq] += amp
    assert abs(np.linalg.norm(psi_full) - 1.0) < 1e-13, "Basis norm check failed!"

    # Check singular values across ALL 35 cuts.
    blocks_all = np.sum(c_rand[gather_idx] * gather_sgn, axis=-1)  # (35, 16, 16, 16)
    max_sv_diff = 0.0
    for ci, A in enumerate(cuts_35):
        Ac = [i for i in range(8) if i not in A]
        mat_256 = np.transpose(psi_full, list(A) + Ac).reshape(256, 256)
        sv_256 = np.sort(np.linalg.svd(mat_256, compute_uv=False))
        sv_blk = np.sort(np.linalg.svd(blocks_all[ci], compute_uv=False).reshape(-1))
        max_sv_diff = max(max_sv_diff, float(np.max(np.abs(sv_256 - sv_blk))))
    assert max_sv_diff < 1e-14, f"Block-16 singular value mismatch: {max_sv_diff}"
    print(f"[Self-Test] Verified EXACT 16x(16x16) block decomposition of full 4,096D K_16 across all 35 cuts (max sv diff = {max_sv_diff:.2e}) in {time.time()-t0:.2f}s!")
    return even64_arr, gather_idx, gather_sgn


def run_k16_4096d_search(gather_idx: np.ndarray, gather_sgn: np.ndarray, num_restarts: int = 8) -> Dict[str, Any]:
    """
    Runs 256x-accelerated RRR + AM-GM Log-Det Barrier + L-BFGS across the ENTIRE 4,096D K_{16} space.
    Note: Notice the ADJOINT of the orthogonal map `M = sum_{t=0..3} sgn_t * c[idx_t]` (since `W_A` and `W_{Ac}` are
    unitary on each cut, the map `c -> (M_{A, chi})_{chi=0..15}` IS AN EXACT ISOMETRY `||M_A||_F == ||c||_2` FOR EVERY CUT A.)!
    Let's use that exact isometric adjoint for ultra-fast RRR in NumPy BEFORE Log-Det + L-BFGS in PyTorch.
    """
    # Build inverse scatter map for isometric adjoint `c_proj = (1/35) sum_{A} T_A^dagger(U_A V_A^H / 16)`:
    # Since `M_flat[p] = sum_{t=0..3} sgn[p, t] * c[idx[p, t]]`, each `k in 0..4095` appears in `35 * 4 = 140` `(p, t)` slots.
    N_cells = 35 * 16 * 16 * 16  # 143,360
    idx_2d = gather_idx.reshape(N_cells, 4)
    sgn_2d = gather_sgn.reshape(N_cells, 4)

    inv_cells = [[] for _ in range(4096)]
    inv_signs = [[] for _ in range(4096)]
    for cell_p in range(N_cells):
        for t in range(4):
            k = int(idx_2d[cell_p, t])
            inv_cells[k].append(cell_p)
            inv_signs[k].append(sgn_2d[cell_p, t])
    adj_cells = np.array(inv_cells, dtype=np.int32)    # (4096, 140)
    adj_signs = np.array(inv_signs, dtype=np.float64)  # (4096, 140)

    def polar_project_k16(c: np.ndarray) -> np.ndarray:
        mats = np.sum(c[gather_idx] * gather_sgn, axis=-1).reshape(560, 16, 16)
        U, _, Vh = np.linalg.svd(mats, full_matrices=False)
        u_flat = ((U @ Vh) * 0.0625).reshape(N_cells)
        # Adjoint of T_A has `sum_{t} sgn * u_flat`, averaged over 35 cuts (`divide by 35.0`!):
        return np.sum(u_flat[adj_cells] * adj_signs, axis=1) / 35.0

    # Verify isometric adjoint property: for random c, `(1/35) sum_A T_A^dagger(T_A(c)) == c`!
    rng_t = np.random.default_rng(11)
    ct = rng_t.normal(size=4096) + 1j * rng_t.normal(size=4096)
    mt_f = np.sum(ct[gather_idx] * gather_sgn, axis=-1).reshape(N_cells)
    ct_back = np.sum(mt_f[adj_cells] * adj_signs, axis=1) / 35.0
    assert np.allclose(ct, ct_back, atol=1e-13), "Isometric adjoint check failed!"
    print("[Self-Test 2] Verified exact isometric adjoint T_A^dagger T_A == I_4096 on all 35 cuts!")

    g_idx_t = torch.tensor(gather_idx, dtype=torch.long)
    g_sgn_t = torch.tensor(gather_sgn, dtype=torch.float64)
    eye16 = torch.eye(16, dtype=torch.complex128)

    best_loss = float("inf")
    best_rec = None
    runs = []

    for sd in range(num_restarts):
        rng = np.random.default_rng(9500 + sd)
        if sd % 2 == 0:
            ph = rng.uniform(0, 2 * np.pi, size=4096)
            x = np.exp(1j * ph) / 64.0
        else:
            x = rng.normal(size=4096) + 1j * rng.normal(size=4096)
            x /= np.linalg.norm(x)

        # Phase 1: 800 iterations of exact 560x(16x16) RRR.
        for it in range(800):
            p1 = polar_project_k16(x)
            p1 /= np.linalg.norm(p1)
            p2 = polar_project_k16(2.0 * p1 - x)
            x = x + 0.75 * (p2 - p1)
            if (it + 1) % 100 == 0:
                x /= np.linalg.norm(x)
        x /= np.linalg.norm(x)

        # Phase 2: Annealed Log-Det Barrier + L2 Polish in Complex128 L-BFGS.
        param = torch.nn.Parameter(torch.stack([torch.tensor(x.real, dtype=torch.float64), torch.tensor(x.imag, dtype=torch.float64)], dim=0))
        for eps_r, w_l2, n_out in [(1e-3, 50.0, 10), (1e-6, 500.0, 12), (1e-10, 50000.0, 15)]:
            opt = torch.optim.LBFGS([param], lr=0.85, max_iter=20, history_size=30, tolerance_grad=1e-13, line_search_fn="strong_wolfe")

            def obj_k16():
                c = torch.complex(param[0], param[1])
                c = c / torch.linalg.norm(c)
                mats = torch.sum(c[g_idx_t] * g_sgn_t, dim=-1)  # (35, 16, 16, 16)
                H = 256.0 * torch.matmul(mats, mats.conj().transpose(-1, -2))
                _, logabs = torch.linalg.slogdet(H + eps_r * eye16)
                diff = H - eye16
                frob = torch.sum(diff.real * diff.real + diff.imag * diff.imag) / 65536.0
                return (-torch.sum(logabs)) + w_l2 * frob

            for _ in range(n_out):
                def cl():
                    opt.zero_grad()
                    lv = obj_k16()
                    lv.backward()
                    return lv
                opt.step(cl)

        with torch.no_grad():
            cf = torch.complex(param[0], param[1])
            cf = (cf / torch.linalg.norm(cf)).numpy()
            mats = np.sum(cf[gather_idx] * gather_sgn, axis=-1)  # (35, 16, 16, 16)
            sv = np.linalg.svd(mats.reshape(560, 16, 16), compute_uv=False)
            min_sv = float(np.min(sv))
            msv_err = float(np.max(np.abs(sv - 0.0625)))
            rho = np.matmul(mats, np.conj(np.swapaxes(mats, -1, -2)))
            cexc = np.sum(rho.real ** 2 + rho.imag ** 2, axis=(1, 2, 3)) - (1.0 / 256.0)
            tot_l2 = float(np.sum(cexc))
            n_ex = int(np.sum(cexc < 1e-10))

        rec = {"seed": 9500 + sd, "loss_35": tot_l2, "exact_cuts": n_ex, "min_sv": min_sv, "max_sv_err": msv_err}
        runs.append(rec)
        print(f"  [K16_4096D sd={9500+sd}] loss_35={tot_l2:.12e} | exact_cuts={n_ex}/35 | min_sv={min_sv:.5e} | max_sv_err={msv_err:.5e}")
        if tot_l2 < best_loss:
            best_loss = tot_l2
            best_rec = rec

    return {"subspace": "K16_trivial_4096D", "blocks": "35 x 16 x (16x16)", "best": best_rec, "runs": runs}


if __name__ == "__main__":
    _, g_idx, g_sgn = build_k16_4096_exact_block16_tables()
    res = run_k16_4096d_search(g_idx, g_sgn, num_restarts=6)
    with open(str(_REPO_ROOT / "certificates/k16_4096d_block16_search.json"), "w") as f:
        json.dump(res, f, indent=2)
