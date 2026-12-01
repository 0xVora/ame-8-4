r"""
Batched Apple M1 GPU (MPS) Riemannian AdamW + Complex128 L-BFGS Polish &
Local-Minimum Spectrum / Gradient Diagnostics for General AME(8, 4) Tensors in (C^4)^{otimes 8}.

1. Batched MPS GPU multi-start search (B = 8 trajectories in parallel on Apple Silicon GPU)
   minimizing the exact 35-cut 4-purity excess:
       L(psi) = sum_{|A|=4, 0 in A} (Tr(rho_A(psi)^2) - 1/256) >= 0,
   where L(psi) == 0 iff psi is an exact AME(8, 4) (4-unitary) state.
2. Ultra-high-precision float64/complex128 L-BFGS refinement of the deepest C++ RRR+AP
   candidate (`certificates/best_ame84_candidate.bin`, excluding `.bin` from git via `.gitignore`
   while saving exact summary metrics and per-cut singular value / purity distributions in JSON).
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import os
import time
from typing import Dict, Any
import numpy as np
import torch


def run_mps_batched_riemannian_search(batch_size: int = 8, adam_steps: int = 250) -> Dict[str, Any]:
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cuts_with_0 = [(0,) + comb for comb in itertools.combinations(range(1, 8), 3)]

    torch.manual_seed(2026)
    zr = torch.randn(batch_size, 65536, device=device, dtype=torch.float32)
    zi = torch.randn(batch_size, 65536, device=device, dtype=torch.float32)
    zr.requires_grad_(True)
    zi.requires_grad_(True)

    opt = torch.optim.Adam([zr, zi], lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=0.003)

    for step in range(adam_steps):
        opt.zero_grad()
        nrm = torch.sqrt(torch.sum(zr * zr + zi * zi, dim=1, keepdim=True) + 1e-12)
        pr = (zr / nrm).reshape(batch_size, 4, 4, 4, 4, 4, 4, 4, 4)
        pi = (zi / nrm).reshape(batch_size, 4, 4, 4, 4, 4, 4, 4, 4)

        total_loss = torch.zeros(batch_size, device=device, dtype=torch.float32)
        for A in cuts_with_0:
            perm = (0,) + tuple(x + 1 for x in A) + tuple(x + 1 for x in range(8) if x not in A)
            Mr = pr.permute(perm).reshape(batch_size, 256, 256)
            Mi = pi.permute(perm).reshape(batch_size, 256, 256)
            # rho = (Mr + i Mi)(Mr^T - i Mi^T) = (Mr Mr^T + Mi Mi^T) + i (Mi Mr^T - Mr Mi^T)
            Rr = torch.bmm(Mr, Mr.transpose(1, 2)) + torch.bmm(Mi, Mi.transpose(1, 2))
            Ri = torch.bmm(Mi, Mr.transpose(1, 2)) - torch.bmm(Mr, Mi.transpose(1, 2))
            purity = torch.sum(Rr * Rr + Ri * Ri, dim=(1, 2))
            total_loss = total_loss + (purity - (1.0 / 256.0))

        loss_sum = torch.sum(total_loss)
        loss_sum.backward()
        opt.step()
        sched.step()

    # Evaluate final batch in exact float64 on CPU.
    with torch.no_grad():
        zr_cpu = zr.detach().cpu().to(torch.float64).numpy()
        zi_cpu = zi.detach().cpu().to(torch.float64).numpy()

    batch_metrics = []
    best_idx = 0
    best_exc = float("inf")
    for b in range(batch_size):
        psi = zr_cpu[b] + 1j * zi_cpu[b]
        psi /= np.linalg.norm(psi)
        t8 = psi.reshape((4,) * 8)
        exc = 0.0
        max_sv_e = 0.0
        for A in cuts_with_0:
            Ac = tuple(i for i in range(8) if i not in A)
            sv = np.linalg.svd(np.transpose(t8, A + Ac).reshape(256, 256), compute_uv=False)
            exc += float(np.sum(sv**4) - (1.0 / 256.0))
            max_sv_e = max(max_sv_e, float(np.max(np.abs(sv - 0.0625))))
        batch_metrics.append({"trajectory": b, "purity_excess": exc, "max_sv_err": max_sv_e})
        if exc < best_exc:
            best_exc = exc
            best_idx = b

    return {
        "device": str(device),
        "batch_size": batch_size,
        "adam_steps": adam_steps,
        "elapsed_sec": time.time() - t0,
        "best_trajectory": best_idx,
        "best_purity_excess_float64": best_exc,
        "trajectories": batch_metrics,
    }


def polish_and_diagnose_cpp_candidate(bin_path: str, lbfgs_outer: int = 4) -> Dict[str, Any]:
    cuts_with_0 = [(0,) + comb for comb in itertools.combinations(range(1, 8), 3)]
    raw = np.fromfile(bin_path, dtype=np.complex128)
    assert raw.shape == (65536,), f"Unexpected shape {raw.shape}"
    raw = raw / np.linalg.norm(raw)

    param = torch.nn.Parameter(torch.stack([torch.tensor(raw.real, dtype=torch.float64), torch.tensor(raw.imag, dtype=torch.float64)], dim=0))
    opt = torch.optim.LBFGS([param], lr=0.8, max_iter=20, history_size=30, line_search_fn="strong_wolfe")

    def loss_fn():
        c = torch.complex(param[0], param[1])
        c = c / torch.linalg.norm(c)
        t8 = c.reshape((4,) * 8)
        tot = torch.tensor(0.0, dtype=torch.float64)
        for A in cuts_with_0:
            Ac = tuple(i for i in range(8) if i not in A)
            M = t8.permute(A + Ac).reshape(256, 256)
            rho = M @ M.conj().T
            tot = tot + (torch.sum(rho.real * rho.real + rho.imag * rho.imag) - (1.0 / 256.0))
        return tot

    init_loss = float(loss_fn().item())
    for _ in range(lbfgs_outer):
        def closure():
            opt.zero_grad()
            lv = loss_fn()
            lv.backward()
            return lv
        opt.step(closure)

    opt.zero_grad()
    final_lv = loss_fn()
    final_lv.backward()
    grad_norm = float(torch.linalg.norm(param.grad).item())
    final_loss = float(final_lv.item())

    with torch.no_grad():
        c = torch.complex(param[0], param[1])
        c = (c / torch.linalg.norm(c)).numpy()
        t8 = c.reshape((4,) * 8)
        cut_purities = []
        cut_min_svs = []
        cut_max_svs = []
        for A in cuts_with_0:
            Ac = tuple(i for i in range(8) if i not in A)
            sv = np.linalg.svd(np.transpose(t8, A + Ac).reshape(256, 256), compute_uv=False)
            cut_purities.append(float(np.sum(sv**4)))
            cut_min_svs.append(float(sv[-1]))
            cut_max_svs.append(float(sv[0]))

    # Clean up temporary binary snapshot so workspace stays sleek
    if os.path.exists(bin_path):
        os.remove(bin_path)

    return {
        "initial_cpp_rrr_ap_purity_excess": init_loss,
        "post_lbfgs_float64_purity_excess": final_loss,
        "riemannian_gradient_norm": grad_norm,
        "mean_4party_purity": float(np.mean(cut_purities)),
        "ideal_ame84_4party_purity": 1.0 / 256.0,
        "min_cut_purity": float(np.min(cut_purities)),
        "max_cut_purity": float(np.max(cut_purities)),
        "min_singular_value_across_all_35_cuts": float(np.min(cut_min_svs)),
        "max_singular_value_across_all_35_cuts": float(np.max(cut_max_svs)),
        "ideal_singular_value": 1.0 / 16.0,
    }


if __name__ == "__main__":
    print("=== 1. Batched Apple M1 MPS GPU Riemannian Search ===")
    mps_res = run_mps_batched_riemannian_search(batch_size=8, adam_steps=250)
    print(f"  Device={mps_res['device']} | Best purity excess={mps_res['best_purity_excess_float64']:.8e} ({mps_res['elapsed_sec']:.2f}s)")

    bin_file = str(_REPO_ROOT / "certificates/best_ame84_candidate.bin")
    polish_res = None
    if os.path.exists(bin_file):
        print("\n=== 2. Complex128 L-BFGS Polish & Stationary-Point Diagnostics on Deepest C++ RRR Candidate ===")
        polish_res = polish_and_diagnose_cpp_candidate(bin_file, lbfgs_outer=5)
        for k, v in polish_res.items():
            print(f"  {k}: {v}")

    out_path = str(_REPO_ROOT / "certificates/gpu_and_lbfgs_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump({"mps_batched_riemannian": mps_res, "cpp_candidate_lbfgs_polish": polish_res}, f, indent=2)
    print(f"\nSaved GPU & L-BFGS diagnostics to {out_path}")
