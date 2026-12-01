r"""
Gauge-Free Horizontal-Tangent Grassmannian `Gr(4, 16384)` Search for `((7, 4, 4))_4` = `AME(8, 4)`
Initialized from Orthonormalized Quadruples of Haar-Twisted `AME(7, 4)` States.

Key Mathematical & Algorithmic Innovations:
  1. **Zero-Gauge Horizontal Tangent Retraction on `Gr(4, 16384)`**:
     By Theorems 22B & 26A, `AME(8, 4)` exists iff there exists `[W] in Gr(4, 16384)` (`W in C^{16384 x 4}, W^H W = I_4`)
     whose 35 4-ququart marginals on `{0..6}` equal `(1/64) I_{256}`.
     Unlike `QR(W)` (`which suffers from a 16-real-parameter `U(4)` gauge nullspace`), we parameterize the horizontal
     tangent space `T_{W_0}^{horiz} = { Delta : W_0^H Delta === 0_{4x4} }` via:
         `Delta = Z - W_0 (W_0^H Z)`,      `W(Delta) = (W_0 + Delta) (I_4 + Delta^H Delta)^{-1/2}`,
     using an exact `4 x 4` Hermitian eigendecomposition (`zero 16384x4 QR, zero U(4) gauge degeneracy!`), periodically
     re-centering `W_0 <- W(Delta), Z <- 0` across `Gr(4, 16384)`.
  2. **Multi-`AME(7, 4)` Manifold Initialization**:
     Initializes `W_0` by orthonormalizing `4` independent local-unitary-rotated copies of exact `AME(7, 4)`
     (`each column individually has ALL 35 3-ququart marginals equal to I_{64}/64!`), as well as perturbations of
     `|\psi_{34/35}>`!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
from typing import Dict, Any, List
import numpy as np
import torch

from src.verify.ame_verifier import construct_exact_ame_7_4
from src.theory.u1_cohomology_and_sharp_32of35_theorem import CUTS_35, dual_s512_from_hbin


def polar_orthonormalize_cols(Phi: np.ndarray) -> np.ndarray:
    """Computes `Phi (Phi^H Phi)^{-1/2}` (`(16384, 4)`) via `4 x 4` Hermitian eigendecomposition."""
    G4 = Phi.conj().T @ Phi
    G4 = 0.5 * (G4 + G4.conj().T)
    vals, vecs = np.linalg.eigh(G4)
    inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-15))) @ vecs.conj().T
    return Phi @ inv_sqrt


def build_ame74_quadruple_w0(seed: int) -> np.ndarray:
    res7 = construct_exact_ame_7_4()
    psi7 = (res7[0] if isinstance(res7, tuple) else res7).reshape((4,) * 7)
    psi7 = psi7 / np.linalg.norm(psi7)
    rng = np.random.default_rng(seed)
    cols = []
    for j in range(4):
        st = psi7.copy()
        if j > 0:
            for r in range(7):
                G = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
                Q, R = np.linalg.qr(G)
                Q *= np.diag(R) / np.abs(np.diag(R))
                st = np.tensordot(Q, st, axes=([1], [r]))
                st = np.moveaxis(st, 0, r)
        cols.append(st.reshape(16384))
    Phi = np.stack(cols, axis=1)
    return polar_orthonormalize_cols(Phi)


def run_grassmann_ame74_quadruple_search(n_seeds: int = 4) -> Dict[str, Any]:
    t0 = time.time()
    # Precompute the 35 axis permutations of `(4,)*8` corresponding to `CUTS_35`:
    perms_35 = []
    for A in CUTS_35:
        Ac = [i for i in range(8) if i not in A]
        perms_35.append(list(A) + Ac)

    def retract_horizontal(W0_t: torch.Tensor, Zr: torch.Tensor, Zi: torch.Tensor) -> torch.Tensor:
        Z = torch.complex(Zr, Zi)
        # Project onto `W_0^H Delta == 0`:
        Delta = Z - torch.matmul(W0_t, torch.matmul(W0_t.conj().T, Z))
        G4 = torch.eye(4, dtype=torch.complex128) + torch.matmul(Delta.conj().T, Delta)
        G4 = 0.5 * (G4 + G4.conj().T)
        # Use 4x4 Cholesky (strictly SPD with eigenvalues >= 1, smooth backward at Delta = 0;
        # differs from polar by a right U(4) factor = local unitary on ququart 7, preserving all 35 cuts.):
        L4 = torch.linalg.cholesky(G4)
        return torch.linalg.solve_triangular(L4, (W0_t + Delta).mH, upper=False).mH.resolve_conj()

    def exact_loss_from_W(W: torch.Tensor) -> torch.Tensor:
        # `psi = 0.5 * W.reshape((4,)*8)` (`norm == 1` since `Tr(W^H W) == 4` => `0.25 * 4 == 1`!):
        psi = (0.5 * W).view(4, 4, 4, 4, 4, 4, 4, 4)
        tot = torch.zeros((), dtype=torch.float64)
        for pm in perms_35:
            M = psi.permute(*pm).contiguous().view(256, 256)
            rh = torch.matmul(M, M.conj().T)
            tot = tot + (torch.sum(rh.real**2 + rh.imag**2) - (1.0 / 256.0))
        return tot

    runs = []
    best_overall = 999.0

    for sd in range(n_seeds):
        ts = time.time()
        W_cur = build_ame74_quadruple_w0(seed=6100 + sd)
        with torch.no_grad():
            init_l = float(exact_loss_from_W(torch.tensor(W_cur, dtype=torch.complex128)).item())

        # Perform 4 re-centered horizontal-tangent L-BFGS epochs (`10` steps each):
        for ep in range(4):
            W0_t = torch.tensor(W_cur, dtype=torch.complex128)
            Zr = torch.nn.Parameter(torch.zeros((16384, 4), dtype=torch.float64))
            Zi = torch.nn.Parameter(torch.zeros((16384, 4), dtype=torch.float64))
            opt = torch.optim.LBFGS([Zr, Zi], lr=0.9, max_iter=18, history_size=25, tolerance_grad=1e-12, line_search_fn="strong_wolfe")

            def cl():
                opt.zero_grad()
                W = retract_horizontal(W0_t, Zr, Zi)
                lv = exact_loss_from_W(W)
                lv.backward()
                return lv

            for _ in range(8):
                opt.step(cl)
            with torch.no_grad():
                W_cur = retract_horizontal(W0_t, Zr, Zi).numpy()

        W0_t = torch.tensor(W_cur, dtype=torch.complex128)
        Zr = torch.nn.Parameter(torch.zeros((16384, 4), dtype=torch.float64))
        Zi = torch.nn.Parameter(torch.zeros((16384, 4), dtype=torch.float64))
        lv_t = exact_loss_from_W(retract_horizontal(W0_t, Zr, Zi))
        lv_t.backward()
        gn = float(torch.linalg.norm(Zr.grad).item() + torch.linalg.norm(Zi.grad).item())
        fin_l = float(lv_t.item())

        # Compute min singular value across all 35 cuts:
        psi_np = (0.5 * W_cur).reshape((4,) * 8)
        min_sv = min(float(np.min(np.linalg.svd(16.0 * np.transpose(psi_np, pm).reshape(256, 256), compute_uv=False))) for pm in perms_35)
        best_overall = min(best_overall, fin_l)
        print(
            f"  [Gr(4, 16384) AME(7,4)-Quad sd={sd}] init={init_l*256:.3f}/256 -> final={fin_l:.10e} "
            f"({fin_l*256:.6f}/256) | min_sv={min_sv:.4f} | ||grad_horiz||={gn:.2e} ({time.time()-ts:.1f}s)"
        )
        runs.append({
            "seed": sd,
            "init_loss_times_256": init_l * 256.0,
            "final_loss_35": fin_l,
            "final_times_256": fin_l * 256.0,
            "min_singular_value_all_35_cuts": min_sv,
            "horiz_grad_norm": gn,
        })

    out = {"best_loss_35": best_overall, "best_times_256": best_overall * 256.0, "runs": runs, "elapsed_sec": time.time() - t0}
    with open(str(_REPO_ROOT / "certificates/grassmann_ame74_quadruple_search.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run_grassmann_ame74_quadruple_search(n_seeds=3)
