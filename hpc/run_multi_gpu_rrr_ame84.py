#!/usr/bin/env python3
r"""
Backward-compatible entrypoint delegating to the Tensor Core Polar Express / Newton-Schulz
Multi-GPU RRR v2 production engine (`hpc/run_multi_gpu_rrr_v2.py`).

All legacy bottlenecks have been eliminated:
  - Self-contained deterministic `[[5, 3, 2]]_4` `1024 x 64` basis builder/cache (zero `/tmp` files).
  - Pure `torch.matmul` Batched Polar Express + Newton-Schulz polar projection (saturating H100 Tensor Cores).
  - Multi-manifold frontier seed mixing (`Haar`, perturbed `|psi_{34/35}>`, `|psi_{32/35}>`, sparse cosets)
    with automatic `complex64 -> complex128` promotion and zero-error `SymPy` algebraic verification.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from hpc.run_multi_gpu_rrr_v2 import (
    build_ame_cut_index_tensors,
    compute_batch_cut_excess,
    load_or_build_k5_orbit_basis,
    main,
    run_multi_gpu_rrr_v2,
)

__all__ = [
    "build_ame_cut_index_tensors",
    "compute_batch_cut_excess",
    "load_or_build_k5_orbit_basis",
    "run_multi_gpu_rrr_v2",
    "main",
]

if __name__ == "__main__":
    main()
