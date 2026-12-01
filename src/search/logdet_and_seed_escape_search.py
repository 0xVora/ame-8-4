r"""
AM-GM Log-Det Full-Rank Barrier on OA(1024, 8, 4, 4) & Rather-Zyczkowski Continuous
Seed-Perturbation Escape Around the 32/35 Exact-Unitary-Cut State.

Two High-Leverage Constructive Tests:
  1. Exact AM-GM Log-Det Barrier on All 2,240 Blocks (35 cuts x 64 blocks of 4x4) of OA(1024):
     For H_{A, b} := 256 * M_{A, b} M_{A, b}^dagger (4 x 4 PSD matrix), H_{A, b} == I_4 iff
         f(H_{A, b}) := Tr(H_{A, b}) - 4 - log det(H_{A, b} + eps * I_4) == 0   (as eps -> 0+)!
     Unlike L2 purity sum Tr(rho_A^2) (whose landscape has deep rank-deficient discrete subcode traps
     at 28/35 cuts [loss=7/256] and 32/35 cuts [loss=9/256] where singular values collapse to 0),
     `-log det` erects an infinite barrier against singular-value collapse (`sv -> 0`), forcing all
     2,240 blocks of size 4x4 to stay full rank 4 simultaneously.
  2. Rather-Zyczkowski Seed-Perturbation Protocol in Full 65,536D Space (MPS GPU / PyTorch):
     Embeds the 32/35 exact-4-unitary-cut state |psi_{32/35}> (and 28/35 state |psi_{28/35}>) into
     full (C^4)^{otimes 8} (dim = 65,536), injects controlled non-OA perturbations eps * |xi>
     (eps in {0.01, 0.05, 0.15, 0.30}) to break out of the linear OA(1024) support constraint,
     and runs full-space 35-cut RRR + L-BFGS / AdamW polish.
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

from src.search.oa1024_block_unitary_search import build_oa1024_block_structures


def run_logdet_barrier_oa1024(gen_ququarts: List[List[int]], label: str, num_restarts: int = 8) -> Dict[str, Any]:
    _, cut_blk = build_oa1024_block_structures(gen_ququarts)
    idx_t = torch.tensor(cut_blk, dtype=torch.long)
    eye4 = torch.eye(4, dtype=torch.complex128)

    best_l2 = float("inf")
    best_sv_err = float("inf")
    best_min_sv = 0.0
    runs = []

    for sd in range(num_restarts):
        rng = np.random.default_rng(7000 + sd)
        ph = rng.uniform(0, 2 * np.pi, size=1024)
        x0 = np.exp(1j * ph) / 32.0

        param = torch.nn.Parameter(
            torch.stack([torch.tensor(x0.real, dtype=torch.float64), torch.tensor(x0.imag, dtype=torch.float64)], dim=0)
        )

        # Continuation schedule on eps_reg in log det(256 M M^dagger + eps * I_4) + lambda_l2 * L2_purity:
        for eps_reg, weight_l2, n_outer in [(1e-2, 10.0, 12), (1e-4, 50.0, 15), (1e-7, 200.0, 20), (1e-10, 1000.0, 20)]:
            opt = torch.optim.LBFGS(
                [param], lr=0.8, max_iter=25, history_size=40, tolerance_grad=1e-13, line_search_fn="strong_wolfe"
            )

            def obj_fn():
                c = torch.complex(param[0], param[1])
                c = c / torch.linalg.norm(c)
                mats = c[idx_t]  # (35, 64, 4, 4)
                H = 256.0 * torch.matmul(mats, mats.conj().transpose(-1, -2))  # target: I_4 on all 2240 blocks.
                # Log-det barrier: sum (Tr(H) - 4 - logdet(H + eps I_4))
                # Note sum_{b=1..64} Tr(H_{A,b}) == 256 * Tr(rho_A) == 256 == 64 * 4 IDENTICALLY.
                sign, logabsdet = torch.linalg.slogdet(H + eps_reg * eye4)
                logdet_loss = -torch.sum(logabsdet)  # >= 0 when eps_reg -> 0 (by AM-GM since mean eig == 1)
                diff = H - eye4
                frob_loss = torch.sum(diff.real * diff.real + diff.imag * diff.imag) / 65536.0
                return logdet_loss + weight_l2 * frob_loss

            for _ in range(n_outer):
                def closure():
                    opt.zero_grad()
                    lv = obj_fn()
                    lv.backward()
                    return lv
                opt.step(closure)

        with torch.no_grad():
            cf = torch.complex(param[0], param[1])
            cf = (cf / torch.linalg.norm(cf)).numpy()
            mats = cf[cut_blk]
            sv = np.linalg.svd(mats.reshape(2240, 4, 4), compute_uv=False)
            min_sv = float(np.min(sv))
            max_sv_err = float(np.max(np.abs(sv - 0.0625)))
            rho = np.matmul(mats, np.conj(np.swapaxes(mats, -1, -2)))
            cut_exc = np.sum(rho.real * rho.real + rho.imag * rho.imag, axis=(1, 2, 3)) - (1.0 / 256.0)
            tot_l2 = float(np.sum(cut_exc))
            n_exact = int(np.sum(cut_exc < 1e-10))

        rec = {
            "seed": 7000 + sd,
            "loss_35": tot_l2,
            "exact_cuts": n_exact,
            "min_sv": min_sv,
            "max_sv_err": max_sv_err,
            "max_cut_excess": float(np.max(cut_exc)),
        }
        runs.append(rec)
        print(
            f"  [LogDet {label} sd={7000+sd}] loss_35={tot_l2:.10e} | min_sv={min_sv:.5e} (target 0.0625) | "
            f"max_sv_err={max_sv_err:.5e} | max_cut_exc={float(np.max(cut_exc)):.5e}"
        )
        if tot_l2 < best_l2:
            best_l2 = tot_l2
            best_sv_err = max_sv_err
            best_min_sv = min_sv

    return {"label": label, "best_loss_35": best_l2, "best_min_sv": best_min_sv, "best_max_sv_err": best_sv_err, "runs": runs}


def run_rather_zyczkowski_65536d_escape(gen_ququarts: List[List[int]], seed_init: int, label: str) -> Dict[str, Any]:
    """
    Reconstructs the exact 32/35 (or 28/35) stationary state inside OA(1024), embeds it into
    the FULL 65,536-dimensional Hilbert space (C^4)^{otimes 8}, applies controlled perturbations
    OUTSIDE OA(1024), and runs MPS/CPU full-space 35-cut RRR + Adam/L-BFGS.
    """
    qq_1024, cut_blk = build_oa1024_block_structures(gen_ququarts)
    # Map 1024 codewords to global indices in 0..65535:
    global_idx = np.zeros(1024, dtype=np.int64)
    for k in range(1024):
        idx_val = 0
        for st in range(8):
            idx_val = (idx_val << 2) | int(qq_1024[k, st])
        global_idx[k] = idx_val

    # Fast re-convergence to the seed_init state inside OA(1024):
    idx_flat = cut_blk.reshape(-1)
    inv_p = [[] for _ in range(1024)]
    for pos, k in enumerate(idx_flat):
        inv_p[k].append(pos)
    gather_35 = np.array(inv_p, dtype=np.int64)
    rng = np.random.default_rng(seed_init)
    ph = rng.uniform(0, 2 * np.pi, size=1024)
    x = np.exp(1j * ph) / 32.0
    for it in range(2500):
        U, _, Vh = np.linalg.svd(x[cut_blk].reshape(2240, 4, 4), full_matrices=False)
        p1 = np.mean(((U @ Vh) * 0.0625).reshape(-1)[gather_35], axis=1)
        p1 /= np.linalg.norm(p1)
        r1 = 2.0 * p1 - x
        U2, _, Vh2 = np.linalg.svd(r1[cut_blk].reshape(2240, 4, 4), full_matrices=False)
        p2 = np.mean(((U2 @ Vh2) * 0.0625).reshape(-1)[gather_35], axis=1)
        x = x + 0.7 * (p2 - p1)
        if (it + 1) % 200 == 0:
            x /= np.linalg.norm(x)
    x /= np.linalg.norm(x)

    idx_t = torch.tensor(cut_blk, dtype=torch.long)
    pm = torch.nn.Parameter(torch.stack([torch.tensor(x.real, dtype=torch.float64), torch.tensor(x.imag, dtype=torch.float64)], dim=0))
    opt0 = torch.optim.LBFGS([pm], lr=0.9, max_iter=25, history_size=40, line_search_fn="strong_wolfe")
    for _ in range(30):
        def cl0():
            opt0.zero_grad()
            c = torch.complex(pm[0], pm[1])
            c = c / torch.linalg.norm(c)
            m = c[idx_t]
            r = torch.matmul(m, m.conj().transpose(-1, -2))
            lv = torch.sum(r.real * r.real + r.imag * r.imag) - (35.0 / 256.0)
            lv.backward()
            return lv
        opt0.step(cl0)
    with torch.no_grad():
        c_seed = torch.complex(pm[0], pm[1])
        c_seed = (c_seed / torch.linalg.norm(c_seed)).numpy()
        m_s = c_seed[cut_blk]
        r_s = np.matmul(m_s, np.conj(np.swapaxes(m_s, -1, -2)))
        base_exc = float(np.sum(r_s.real ** 2 + r_s.imag ** 2) - 35.0 / 256.0)
        base_exact = int(np.sum(np.sum(r_s.real ** 2 + r_s.imag ** 2, axis=(1, 2, 3)) - 1.0 / 256.0 < 1e-10))
    print(f"  [Seed {label} reconstructed]: loss={base_exc:.12e} | exact_cuts={base_exact}/35")

    # Embed into full 65,536D tensor and run PyTorch MPS/CPU L-BFGS across 35 cuts after perturbation.
    psi_base = np.zeros(65536, dtype=np.complex128)
    psi_base[global_idx] = c_seed

    cuts_35 = [(0,) + cb for cb in itertools.combinations(range(1, 8), 3)]
    perms_35 = [list(A) + [i for i in range(8) if i not in A] for A in cuts_35]

    escape_trials = []
    for eps_pert in [0.005, 0.02, 0.08]:
        rng_p = np.random.default_rng(9100 + int(eps_pert * 1000))
        noise = rng_p.normal(size=65536) + 1j * rng_p.normal(size=65536)
        noise /= np.linalg.norm(noise)
        psi_init = (1.0 - eps_pert) * psi_base + eps_pert * noise
        psi_init /= np.linalg.norm(psi_init)

        # Optimize in full 65,536D space with float64 L-BFGS (20 outer steps * ~15 evals = ~15s):
        p64 = torch.nn.Parameter(
            torch.stack([torch.tensor(psi_init.real, dtype=torch.float64), torch.tensor(psi_init.imag, dtype=torch.float64)], dim=0)
        )
        opt64 = torch.optim.LBFGS([p64], lr=0.9, max_iter=15, history_size=20, line_search_fn="strong_wolfe")

        def loss_full_65536():
            v = torch.complex(p64[0], p64[1])
            v = (v / torch.linalg.norm(v)).view(4, 4, 4, 4, 4, 4, 4, 4)
            tot = torch.zeros((), dtype=torch.float64)
            for pm_ax in perms_35:
                mat = v.permute(*pm_ax).reshape(256, 256)
                rho = torch.matmul(mat, mat.conj().T)
                tot = tot + torch.sum(rho.real * rho.real + rho.imag * rho.imag) - (1.0 / 256.0)
            return tot

        for _ in range(12):
            def cl64():
                opt64.zero_grad()
                lv = loss_full_65536()
                lv.backward()
                return lv
            opt64.step(cl64)

        with torch.no_grad():
            vf = torch.complex(p64[0], p64[1])
            vf = vf / torch.linalg.norm(vf)
            oa_weight = float(torch.sum(torch.abs(vf[torch.tensor(global_idx, dtype=torch.long)]) ** 2).item())
            vt = vf.view(4, 4, 4, 4, 4, 4, 4, 4).numpy()
            cut_excs = []
            max_sv_e = 0.0
            for pm_ax in perms_35:
                mt = np.transpose(vt, pm_ax).reshape(256, 256)
                svs = np.linalg.svd(mt, compute_uv=False)
                max_sv_e = max(max_sv_e, float(np.max(np.abs(svs - 0.0625))))
                rh = mt @ mt.conj().T
                cut_excs.append(float(np.sum(rh.real ** 2 + rh.imag ** 2) - 1.0 / 256.0))
            tot_e = float(sum(cut_excs))
            n_ex = sum(1 for ce in cut_excs if ce < 1e-9)

        rec = {
            "eps_pert": eps_pert,
            "final_loss_35": tot_e,
            "exact_cuts": n_ex,
            "max_sv_err": max_sv_e,
            "weight_remaining_on_OA1024": oa_weight,
        }
        escape_trials.append(rec)
        print(
            f"    [Full-65536D Escape eps={eps_pert:.3f}] final_loss={tot_e:.10e} | exact_cuts={n_ex}/35 | "
            f"max_sv_err={max_sv_e:.5e} | OA_weight={oa_weight:.6f}"
        )

    return {"label": label, "seed_init": seed_init, "base_loss": base_exc, "base_exact_cuts": base_exact, "escape_trials": escape_trials}


if __name__ == "__main__":
    with open(str(_REPO_ROOT / "certificates/theorem9_symplectic_cws_bounds.json"), "r") as f:
        t9 = json.load(f)
    gen_orig = t9["explicit_code_z3"]["6"]["general_additive"]["generator_ququarts"]

    # Also load r6_C8 if oa512_and_deep_oa1024_results.json is ready, else solve r6_C8 quickly:
    from src.search.oa512_and_deep_oa1024_search import test_group_invariant_additive_code_z3
    c8_info = test_group_invariant_additive_code_z3(6, [(1, 2, 3, 4, 5, 6, 7, 0)], "r6_C8", timeout_ms=15000)
    gen_c8 = c8_info["generator_ququarts"]

    print("=== Part 1: AM-GM Log-Det Full-Rank Barrier Search on OA(1024, 8, 4, 4) ===")
    ld_c8 = run_logdet_barrier_oa1024(gen_c8, "r6_C8", num_restarts=6)
    ld_orig = run_logdet_barrier_oa1024(gen_orig, "orig_r6", num_restarts=6)

    print("\n=== Part 2: Rather-Zyczkowski Full-65,536D Perturbation Escape from 32/35 & 28/35 States ===")
    esc_32 = run_rather_zyczkowski_65536d_escape(gen_c8, 5001, "r6_C8_32of35")
    esc_28 = run_rather_zyczkowski_65536d_escape(gen_orig, 3017, "orig_r6_28of35")

    with open(str(_REPO_ROOT / "certificates/logdet_and_seed_escape_results.json"), "w") as f:
        json.dump({"logdet_c8": ld_c8, "logdet_orig": ld_orig, "escape_32of35": esc_32, "escape_28of35": esc_28}, f, indent=2)
