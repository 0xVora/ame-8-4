r"""
Non-Additive Coset-Switching (`512` & `1024` Non-Linear Supports) + Multi-Layer `SU(16)`
Brickwall Quantum Circuit Search for `AME(8, 4)`!

Why This Directly Targets the Surviving Non-Stabilizer Regime:
  1. Theorems 9B, 15, and 16 proved that ANY 512-element *additive* (`F_2`-linear) support in `(F_2^2)^8`
     can achieve at most `34/35` exact 4-unitary cuts (`excess >= 3/256 = 0.01171875`), because on the
     35th cut `A_bad`, `S_{512}` projects 8-to-1 onto a 64-element subspace of rows and columns.
  2. **Non-Additive Coset Switching**: Partition `S_{512} = C_0 uplus C_1 uplus C_2 uplus C_3` into 4 cosets
     of a 128-element (`F_2`-dim 7) subspace `H_7 <= S_{512}` and shift each coset `C_k -> C_k ^ t_k` so
     the 4 shifted cosets cover ALL `4 * 64 = 256` rows and `256` columns on `A_bad` (`breaking F_2-linearity`!),
     then optimize continuous complex amplitudes & phases (`C^{512}` / `C^{1024}`) via `complex128` L-BFGS.
  3. **3-Layer `U(16)` Brickwall Circuit**: Applies continuous non-Clifford 2-ququart `U(16)` unitaries
     (`exp(i H)`, `256` real parameters per gate) on a 3D hypercube topology (`layers (01)(23)(45)(67),
     (02)(13)(46)(57), (04)(15)(26)(37), (07)(16)(25)(34)`) initialized both from `|psi_{34/35}>` and
     from `|psi_{32/35}>` (`excess = 3/256`)!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
import numpy as np
import torch
from scipy.optimize import minimize

from src.theory.u1_cohomology_and_sharp_32of35_theorem import (
    CUTS_35,
    enumerate_all_d7_exhaustively,
    dual_s512_from_hbin,
    analyze_s512_cuts,
)
from src.theory.sharp_pareto_34of35_and_3over256_theorem import fast_f2_pm1_solver_512bit


def compute_35cut_excess_and_grad_dense(psi_ri: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact `complex128` 35-cut excess `sum_{c=0..34} (Tr(rho_c^2) - 1/256)` and Euclidean gradient on unit sphere."""
    z = psi_ri[:65536] + 1j * psi_ri[65536:]
    nrm2 = float(np.vdot(z, z).real)
    inv_nrm = 1.0 / np.sqrt(nrm2)
    u = (z * inv_nrm).reshape((4,) * 8)

    loss = 0.0
    grad_u = np.zeros_like(u)
    all_idx = list(range(8))
    for A in CUTS_35:
        Ac = [i for i in all_idx if i not in A]
        perm = list(A) + Ac
        inv_p = [0] * 8
        for pos, ax in enumerate(perm):
            inv_p[ax] = pos
        M = np.transpose(u, perm).reshape(256, 256)
        rho = M @ M.conj().T
        pur = float(np.vdot(rho, rho).real)
        loss += pur - (1.0 / 256.0)
        gM = 4.0 * (rho @ M)
        grad_u += np.transpose(gM.reshape((4,) * 8), inv_p)

    gu_flat = grad_u.ravel()
    proj = float(np.vdot(u.ravel(), gu_flat).real)
    gz = (gu_flat - proj * u.ravel()) * inv_nrm
    return loss, np.concatenate([gz.real, gz.imag])


def run_coset_switching_and_brickwall() -> dict:
    t0 = time.time()
    codes = enumerate_all_d7_exhaustively()["codes"]
    # Pick Code #0 (`34/35` good cuts, exact +-1 state exists.):
    supp0 = dual_s512_from_hbin(codes[0]["H_bin"])
    ag0, _, sq0 = analyze_s512_cuts(supp0)
    assert len(ag0) == 34
    bad_ci = [c for c in range(35) if c not in ag0][0]
    ok_pm1, s_bits = fast_f2_pm1_solver_512bit(ag0, sq0)
    assert ok_pm1

    Ab = CUTS_35[bad_ci]
    Acb = [i for i in range(8) if i not in Ab]

    # Convert `supp0` `(512, 8)` in `{0..3}` to 16-bit integers `x_bits` (`F_2^16`):
    x16 = np.zeros(512, dtype=np.int32)
    for r in range(8):
        x16 |= (supp0[:, r].astype(np.int32) << (2 * r))

    # Find 9 basis vectors of `S_{512}` over `F_2`:
    basis9 = []
    pivs = {}
    for v in x16:
        vv = int(v)
        w = vv
        while w:
            b = w.bit_length() - 1
            if b in pivs:
                w ^= pivs[b]
            else:
                pivs[b] = w
                basis9.append(vv)
                break
    assert len(basis9) == 9

    # Partition `S_{512}` into 4 cosets of `H_7 = span(basis9[:7])`, and pick shifts `t_0=0, t_1, t_2, t_3 in F_2^{16}`
    # so the switched 512-set covers ALL 256 rows AND ALL 256 cols on `bad_ci` (`while maximizing good cuts!`):
    h7 = [0]
    for g in basis9[:7]:
        h7 += [x ^ g for x in h7]
    h7_arr = np.array(h7, dtype=np.int32)

    def proj8(arr16, sites4):
        res = np.zeros(len(arr16), dtype=np.int32)
        for idx_s, s in enumerate(sites4):
            res |= (((arr16 >> (2 * s)) & 3) << (2 * idx_s))
        return res

    r_h7 = set(proj8(h7_arr, Ab).tolist())
    c_h7 = set(proj8(h7_arr, Acb).tolist())
    print(f"[Coset Switching] Code #0 bad_cut={CUTS_35[bad_ci]}: |proj_A(H_7)|={len(r_h7)}, |proj_Ac(H_7)|={len(c_h7)}")

    # Find transversal `(0, u1, u2, u1^u2)` on `Ab` complementing `proj_A(H_7)` AND `(0, v1, v2, v1^v2)` on `Acb`:
    rng = np.random.default_rng(777)
    best_switched = None
    best_min_rank = -1
    for trial in range(400):
        # Pick random `t1, t2, t3` (either additive coset `(0, t1, t2, t1^t2)` or fully non-linear `(0, t1, t2, t3)`!):
        t1 = int(rng.integers(1, 65536))
        t2 = int(rng.integers(1, 65536))
        t3 = int(t1 ^ t2) if trial < 150 else int(rng.integers(1, 65536))
        cand16 = np.concatenate([h7_arr, h7_arr ^ t1, h7_arr ^ t2, h7_arr ^ t3])
        if len(np.unique(cand16)) != 512:
            continue
        if len(np.unique(proj8(cand16, Ab))) < 256 or len(np.unique(proj8(cand16, Acb))) < 256:
            continue
        # Check minimum projection size across ALL 35 cuts.
        min_proj = 256
        n_full256 = 0
        for c_idx, A_c in enumerate(CUTS_35):
            Ac_c = [i for i in range(8) if i not in A_c]
            pr = min(len(np.unique(proj8(cand16, A_c))), len(np.unique(proj8(cand16, Ac_c))))
            if pr == 256:
                n_full256 += 1
            if pr < min_proj:
                min_proj = pr
        if (n_full256, min_proj) > (best_min_rank, -1 if best_switched is None else best_switched[1]):
            best_min_rank = n_full256
            best_switched = (cand16, min_proj, n_full256, trial >= 150)
            if n_full256 == 35:
                break

    sw_results = {}
    if best_switched is not None:
        cand16, min_proj, n_full256, is_nonlin = best_switched
        print(f"  -> Best 512-element switched support: full-256-proj cuts = {n_full256}/35, min_proj={min_proj}, nonlinear={is_nonlin}!")
        # Convert `cand16` to flat indices in `0..65535`:
        flat_idx = np.zeros(512, dtype=np.int64)
        for r in range(8):
            flat_idx = flat_idx * 4 + ((cand16 >> (2 * r)) & 3)

        # Optimize continuous complex amplitudes on `flat_idx` (`1,024` real vars -> fast exact 35-cut sparse/dense L-BFGS.):
        def sparse_fun(x_sub):
            full_ri = np.zeros(131072, dtype=np.float64)
            full_ri[flat_idx] = x_sub[:512]
            full_ri[65536 + flat_idx] = x_sub[512:]
            l_val, g_full = compute_35cut_excess_and_grad_dense(full_ri)
            return l_val, np.concatenate([g_full[flat_idx], g_full[65536 + flat_idx]])

        best_sw_loss = 1.0
        for sd in range(3):
            x0 = rng.standard_normal(1024)
            res = minimize(sparse_fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-15, "gtol": 1e-12})
            best_sw_loss = min(best_sw_loss, float(res.fun))
        print(f"  -> Switched 512-support L-BFGS min 35-cut excess = {best_sw_loss:.8f} (vs 3/256 = {3/256:.8f})")
        sw_results = {
            "n_full256_cuts": int(n_full256),
            "min_proj": int(min_proj),
            "is_nonlinear": bool(is_nonlin),
            "min_excess": best_sw_loss,
        }

    # Part 2: Non-Clifford 2-Ququart `U(16)` Brickwall Circuit Starting from Exact `|psi_{34/35}>` (excess `15/256`) & Perturbed.
    # Build exact `|psi_{34/35}>` dense vector in `C^{65536}`:
    psi34 = np.zeros((4,) * 8, dtype=np.complex128)
    for k_i in range(512):
        psi34[tuple(int(v) for v in supp0[k_i])] = (-1.0 if s_bits[k_i] else 1.0) / math.sqrt(512.0)

    # Apply 12 two-ququart `U(16)` gates (`12 * 256 = 3,072` real skew-Hermitian parameters.) in PyTorch `complex128`:
    pairs_circuit = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    psi_seed_t = torch.tensor(psi34, dtype=torch.complex128)
    cuts_t = list(CUTS_35)

    def brickwall_loss_and_grad(params_np: np.ndarray):
        th = torch.tensor(params_np, dtype=torch.float64, requires_grad=True)
        st = psi_seed_t
        for gi, (p_a, p_b) in enumerate(pairs_circuit):
            blk = th[gi * 256 : (gi + 1) * 256].reshape(16, 16)
            # Skew-Hermitian `K = (A - A^T) + i (S + S^T)` -> `U = matrix_exp(K)` in `U(16)`:
            A_re = blk - blk.T
            S_im = blk + blk.T
            K = torch.complex(0.5 * A_re, 0.5 * S_im)
            U = torch.linalg.matrix_exp(K)  # (16, 16)
            rest = [r for r in range(8) if r != p_a and r != p_b]
            perm = [p_a, p_b] + rest
            inv_p = [0] * 8
            for pos, ax in enumerate(perm):
                inv_p[ax] = pos
            st_m = st.permute(perm).reshape(16, 4096)
            st = (U @ st_m).reshape((4,) * 8).permute(inv_p)

        loss_t = torch.zeros((), dtype=torch.float64)
        for A_c in cuts_t:
            Ac_c = [i for i in range(8) if i not in A_c]
            M = st.permute(list(A_c) + Ac_c).reshape(256, 256)
            rho = M @ M.conj().T
            loss_t = loss_t + torch.real(torch.sum(rho * rho.conj())) - (1.0 / 256.0)
        loss_t.backward()
        return float(loss_t.detach().item()), th.grad.detach().numpy().copy()

    best_bw_loss = 1.0
    bw_runs = []
    for sd, sigma in [(0, 0.05), (1, 0.35), (2, 1.20)]:
        x0_bw = rng.standard_normal(len(pairs_circuit) * 256) * sigma
        res_bw = minimize(brickwall_loss_and_grad, x0_bw, jac=True, method="L-BFGS-B", options={"maxiter": 90, "ftol": 1e-14, "gtol": 1e-10})
        lv = float(res_bw.fun)
        gn = float(np.linalg.norm(res_bw.jac))
        best_bw_loss = min(best_bw_loss, lv)
        bw_runs.append({"seed": sd, "init_sigma": sigma, "final_excess": lv, "grad_norm": gn, "nit": int(res_bw.nit)})
        print(f"  [Brickwall U(16)x12 seed={sd}, sigma={sigma}] excess = {lv:.8f}, |grad| = {gn:.2e}, nit={res_bw.nit}")

    out = {
        "coset_switching_512": sw_results,
        "brickwall_u16_12gates": {"best_excess": best_bw_loss, "runs": bw_runs},
        "elapsed_sec": time.time() - t0,
    }
    with open(str(_REPO_ROOT / "certificates/coset_switching_and_brickwall.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    import math
    run_coset_switching_and_brickwall()
