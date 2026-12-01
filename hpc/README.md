# High-Performance Computing & Multi-GPU Production Engines (`hpc/`)

This directory contains the self-contained, zero-bottleneck cloud/cluster drivers for scaling both the **non-existence semidefinite programming hierarchies** and the **existence non-convex Tensor Core polar-projection searches** for **IQOQI Open Quantum Problem #35** ($\mathrm{AME}(8, 4) \iff (\!(8, 1, 5)\!)_4 \iff (\!(7, 4, 4)\!)_4$).

For complete cloud instance sizing, verified hourly pricing tables, Stage-1 pilot commands, Stage-2 production launch scripts, and local zero-error certificate verification instructions, see **[`hpc/README_HPC_SPEC.md`](README_HPC_SPEC.md)**.

---

## Contents

1. **[`run_mosek_super_spo_ame84.py`](run_mosek_super_spo_ame84.py)** — *Super-Coupled Full-Algebra Level-3+ SPO Engine*:
   - Unified State Polynomial Optimization driver for $(\!(7, 4, 4)\!)_4$, $(\!(8, 1, 5)\!)_4$, and soundness controls ($(\!(5, 4, 3)\!)_4$, $(\!(6, 1, 4)\!)_4$), combining full $23 \times 6$ Wedderburn SSYT cones ($L_{\rho,c}^\pm$, $M_{\perp,c}^\pm$), non-aligned Split-L2, PT3/PT4, 21 exact $\mathbb{Q}$ Pauli-Brauer bridge equations, 4-copy $\mathrm{SO}(6)$ Plücker/Pfaffian, and $1,226 \times 1,226$ Reflection blocks with factored fork-parallel sparse assembly.

2. **[`run_mosek_spo_744_sdp.py`](run_mosek_spo_744_sdp.py)** — *Modular SPO Level 1–3 Engine*:
   - 7-ququart $(\!(7, 4, 4)\!)_4$ and 8-ququart $(\!(8, 1, 5)\!)_4$ State Polynomial Optimization (`arXiv:2408.10323` generalized to $D \in \{2, 4\}$) + Complementary Projector Localizing Matrix $\tilde{M}_\perp(\varrho) \succeq 0$ + Split-Terwilliger & $\mathrm{SO}(6)$ Plücker/Reflection SDP.
   - Supports Native MOSEK `barvar`, MOSEK Affine Conic Constraints (`mosek_acc`), and Clarabel, plus exact rational $\mathrm{LDL}^T$ Farkas certificate extraction over `fractions.Fraction`.

3. **[`run_mosek_3copy_fast_ame84.py`](run_mosek_3copy_fast_ame84.py)** & **[`run_mosek_3copy_kkt_ame84_sdp.py`](run_mosek_3copy_kkt_ame84_sdp.py)** (+ [`../src/cpp/ame84_3copy_sparse.cpp`](../src/cpp/ame84_3copy_sparse.cpp)) — *Sparse 3-Copy KKT–PPT + Venn/Brauer/SO(6) Engines*:
   - 100% sparse refactoring of the 3-copy $S_n \ltimes U(3)^n$ Bosonic + $T_3$-Copy-PPT + Global-Max KKT + explicit 2-copy PSD coupling + AME Venn + $(S_3)^n$ Brauer + Pauli + $\mathrm{SO}(6)$ SDP.
   - Multithreaded C++17 Mackey Orbit-Stabilizer builder (`188` vars at $n=3$ up to `1,385,343` raw / `1,302,831` $W_1$-active vars at $n=8$) with sparse CSR/clique-capped MOSEK `barvar` assembly.

4. **[`run_multi_gpu_rrr_v2.py`](run_multi_gpu_rrr_v2.py)** — *Multi-GPU Tensor Core Existence Search Engine*:
   - Batched Schatten-4 Normalized **Polar Express + Newton-Schulz** (`torch.matmul`, `arXiv:2505.16932`) Multi-GPU Divide-and-Concur RRR solver across 6 modes (`complex`, `real`, `k5_orb4`, `k5_orb1`, `tn_u16`, `block_sparse`).

5. **[`deploy/`](deploy/)** — *Cloud Provisioning & Launch Scripts*:
   - [`deploy/requirements_cpu_mosek.txt`](deploy/requirements_cpu_mosek.txt) (lightweight CPU + MOSEK environment without CUDA PyTorch)
   - [`deploy/requirements_hpc.txt`](deploy/requirements_hpc.txt)
   - [`deploy/setup_cpu_mosek.sh`](deploy/setup_cpu_mosek.sh) (high-RAM CPU + MOSEK 11.2+ setup)
   - [`deploy/setup_gpu_h100.sh`](deploy/setup_gpu_h100.sh) (multi-GPU NVIDIA Tensor Core setup)

---

## Completed Cloud Campaign Summary

All verified certificates from the 1.36 TiB RAM `MOSEK 11.2.9` + `2x NVIDIA A40` cloud campaign are stored under [`../certificates/`](../certificates/) and audited automatically by `python run_all_verifications.py` (see [`../certificates/hpc_vast_1tb_campaign_summary.json`](../certificates/hpc_vast_1tb_campaign_summary.json)).
