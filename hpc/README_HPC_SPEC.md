# `AME(8, 4)` Paid HPC & Multi-GPU Production Specification (`hpc/README_HPC_SPEC.md`)

Complete operational manual, verified resource budgets, cloud instance recommendations, and step-by-step commands for resolving **IQOQI Open Quantum Problem #35** (`AME(8, 4)` $\iff$ pure $(\!(8, 1, 5)\!)_4$ $\iff$ rank-4 pure $(\!(7, 4, 4)\!)_4$ projector) across both **Non-Existence (MOSEK Sparse SDP)** and **Existence (Multi-GPU Tensor Core RRR v2)** tracks.

---

## 1. Recommended Cloud Instances & Verified Cost Table

### Track B — Existence Search (Multi-GPU Tensor Core RRR v2)
Target hardware: **4x or 8x NVIDIA H100 SXM 80GB** (TF32 `494 TFLOPS` / FP64 `67 TFLOPS` per GPU; `NVSwitch` high-bandwidth interconnect).

| Provider | Configuration | Hourly Rate (per GPU) | Node Hourly Rate (8x H100 SXM) | Recommended Campaign | Est. Campaign Cost (6–12 hrs) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Vast.ai** (Verified Datacenter) | 8x H100 SXM 80GB | \$1.73 – \$2.50 / hr | \$13.84 – \$20.00 / hr | 6 modes (`complex`, `k5_orb4`, `k5_orb1`, `real`, `tn_u16`, `block_sparse`) | **\$85 – \$240** |
| **RunPod** (Community / Secure) | 8x H100 SXM 80GB | \$2.69 – \$3.99 / hr | \$21.52 – \$31.92 / hr | Full multi-seed RRR v2 (`B=128/GPU`, `1,024` parallel chains) | **\$130 – \$380** |
| **Lambda Labs** (On-Demand) | 8x H100 SXM 80GB | \$4.29 – \$4.59 / hr | \$34.32 – \$36.72 / hr | Zero-egress enterprise run | **\$205 – \$440** |

### Track A — Non-Existence Certification (High-RAM CPU + MOSEK 10.2+ 30-Day Free Trial)
Target software: Free 30-day **MOSEK Trial License** (`https://www.mosek.com/products/trial/`, `mosek.lic` placed at `~/mosek/mosek.lic`).

| Workload | Peak RAM Budget | Recommended Instance | Specs | On-Demand / Spot Rate | Est. Wall Time & Cost |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **`((7, 4, 4))_4` SPO Level 3** (`91,295` $S_4$-canonical vars) | `~145 GB` | **AWS `r7i.16xlarge`** | 64 vCPU (Sapphire Rapids), **512 GiB RAM** | \$4.23 / hr (Spot: \$1.40–\$1.88 / hr) | `~35–60 min` (**\$2 – \$5**) |
| **3-Copy KKT `n = 6, 7` Pilot** (`50,939` / `277,645` bosonic vars) | `14 – 96 GB` | **AWS `r7i.16xlarge`** | 64 vCPU, **512 GiB RAM** | \$4.23 / hr (Spot: \$1.40–\$1.88 / hr) | `~20–90 min` (**\$2 – \$7**) |
| **3-Copy KKT `n = 8` Full `AME(8, 4)`** (`1,385,343` bosonic vars) | `520 – 720 GB` | **AWS `r7i.24xlarge` / `r7a.24xlarge`** or **`r7i.32xlarge`** | 96–128 vCPU, **768 – 1,024 GiB RAM** | \$6.35 – \$11.50 / hr (Spot: \$2.00–\$4.80 / hr) | `4 – 12 hrs` (**\$25 – \$135**) |
| **Dedicated 1 TB Bare-Metal Alternative** | `up to 1,024 GB` | **Hetzner `AX162-R` (1 TB)** or **GCP `m3-ultramem-64`** | 48c/96t EPYC 1 TB DDR5 or 64 vCPU 1,952 GiB RAM | GCP Spot: \$1.15–\$4.82 / hr (On-Demand: \$12.18 / hr) | Unlimited 30-day runs / Spot sweep |

---

## 2. Production Engine Architecture & Measured Scaling

### A1. Primary Non-Existence Engine: `hpc/run_mosek_spo_744_sdp.py`
Operates on the 4-dimensional pure $(\!(7, 4, 4)\!)_4$ code projector $P = 4\varrho$ ($P^2 = P$, $\operatorname{Tr}(P) = 4$, $1/4$ the Hilbert dimension of $n = 8$):
- **Level 1 (`--level 1`)**: Exact $\mathbb{Q}$-reduced $S_n \ltimes \mathrm{Sp}(2r, 2)^n$ State Polynomial Optimization (`arXiv:2408.10323` generalized to $D \in \{2, 4\}$) + Complementary Covariance $\tilde{\Gamma}^c \succeq 0$ + **Complementary Projector Localizing Matrix $\tilde{M}_\perp(\varrho) = D^{-n}\operatorname{Tr}(S^\dagger T(I - K\varrho)) \succeq 0$** + $D$-ary Rains shadows + automatic facial reduction + **Exact Rational `LDL^T` Farkas Certificate Extractor (`fractions.Fraction`)**.
  * Verified soundness: $(\!(5, 4, 3)\!)_4$ (`AME(6, 4)`) $\to$ `FEASIBLE`; $(\!(7, 1, 4)\!)_2$ (`AME(7, 2)`) $\to$ `INFEASIBLE` with exact $\mathbb{Q}$ `LDL^T` certificate; $(\!(8, 9, 3)\!)_2$ $\to$ `INFEASIBLE`.
- **Level 2 (`--level 2`)**: Full $C^4 = C^2 \otimes C^2$ Non-Aligned Split-Terwilliger ($S_7 \ltimes (S_2 \ltimes S_3^2)^7$, 15 single-site orbits, Schur-Weyl SSYT block reduction) + 14/16-qubit Bivariate Non-Aligned Rains Shadows + Non-Aligned Cubic Partial-Transpose Moment Hierarchy, coupled (`--include-so6-plucker`) to the exact 4-copy $\mathrm{SO}(6)$ Plücker / Pfaffian / Brauer $\mathfrak{B}_2(6)$ + Copy-PPT + $4:4$ Spectral Cap + $1,226 \times 1,226$ 35-Cut Reflection SDP.
- **Level 3 (`--level 3`)**: Centralizer-Localized Cubic-SPO (`29` single-site $\mathrm{Sp}(4, 2)$ triple-orbits, $R_c^\pm = I \pm \langle E_c \rangle E_c \succeq 0$ on $\mathcal{C}(c)$, exact cubic projector row-sums $\sum_b \mathcal{T}(a, b, c) = \frac{4^n}{K}\Gamma_{a, c}$): `1,726,669` surviving 7-tuples $\to$ **`91,295` exact $S_4$-canonical variables** for $(\!(7, 4, 4)\!)_4$.

### A2. Auxiliary Non-Existence Engine: `hpc/run_mosek_3copy_kkt_ame84_sdp.py` + `src/cpp/ame84_3copy_sparse.cpp`
100% sparse refactoring removing every legacy memory bottleneck (zero Python 95.5M tuple dictionary, zero `.toarray()`, zero `full_matrices=True` SVD, zero CVXPY):
- **C++17 Mackey Orbit-Stabilizer Builder**: Exploits the Natural Signed-Permutation Single-Site $U(3)$ Basis (`30/34` operators are exact monomial signed permutations under $G_{72}$), building all `1,385,343` bosonic variables at $n = 8$ in **`< 4.5s`** on 8 cores (`avg 215.2 nnz/var`).
- **Dual Matrix-Unit Bases (`{C_0..C_33}` & `{D_0..D_33}`) + SSYT Young-Projector Block Reduction**:

| $n$ | Multisets $\binom{n+33}{n}$ | Exact Molien `n_bos` | `nnz(Basis_sym)` | Primal + $T_3$-PPT SSYT Blocks | Max PSD Block | Est. Peak RAM |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| $3$ | $7,140$ | $188$ | $6,964$ | $261$ | $30 \times 30$ | $< 0.3\text{ GB}$ |
| $4$ | $66,045$ | $1,312$ | $88,080$ | $814$ | $60 \times 60$ | $< 0.5\text{ GB}$ |
| $5$ | $501,942$ | $8,517$ | $874,396$ | $2,250$ | $135 \times 135$ | $\sim 1.2\text{ GB}$ |
| $6$ | $3,262,623$ | $50,939$ | $7,120,749$ | $5,668$ | $270 \times 270$ | $\sim 14\text{ GB}$ |
| $7$ | $18,643,560$ | $277,645$ | $49,271,766$ | $13,248$ | $540 \times 540$ | $\sim 96\text{ GB}$ |
| $8$ | $95,548,245$ | $1,385,343$ | $298,112,310$ | $29,106$ | $1,008 \times 1,008$ | $\sim 580\text{ GB}$ |

### B. Primary Existence Engine: `hpc/run_multi_gpu_rrr_v2.py`
- **Batched Schatten-4 Normalized Polar Express + Newton-Schulz (`torch.matmul`)**: Replaces `cuSOLVER` SVD with pure Tensor Core GEMMs, achieving `< 1e-6` unitarity in `complex64` (TF32/FP32) and `< 1e-15` in `complex128` (FP64).
- **Automatic Three-Stage Promotion**: `complex64` global exploration (Adaptive-$\beta$ + Basin Hopping) $\to$ `excess < 1e-4` auto-promotion to `complex128` polish $\to$ `excess < 1e-10` local $U(1)^{Dn}$ phase canonicalization + PSLQ/rational algebraic reconstruction + `SymPy` 35-cut zero-error verification (`certificates/eureka_*.npz` & `.json`).
- **6 Self-Contained Search Modes** (zero `/tmp` dependency): `complex`, `real`, `k5_orb4`, `k5_orb1` (plus `k5_orb0,2,3`), `tn_u16` (Pozsgay–Wanless 2-unitary $U(16)$ circuit ansatz), and `block_sparse` ($16$-block Latin-monomial support).

---

## 3. Step-by-Step Operational Playbook

### Step 0 — Clone Repository on Cloud Node
```bash
git clone https://github.com/0xVora/ame-8-4.git
cd ame-8-4
```

### Step 1 — Stage-1 Pilot Commands (5–10 Minute Sanity & Throughput Gate)

#### On Multi-GPU H100 SXM Node:
```bash
# Automated CUDA/PyTorch check + mandatory Polar Express & AME(6,4)/AME(4,6) exact recovery self-test:
bash hpc/deploy/setup_gpu_h100.sh --setup-only

# 2-minute multi-GPU throughput pilot (verifies NVSwitch/NCCL scaling & Tensor Core saturation):
source .venv_hpc/bin/activate
PYTHONPATH=. torchrun --standalone --nproc_per_node=8 hpc/run_multi_gpu_rrr_v2.py \
    --mode complex --batch-per-gpu 128 --sweeps 500 --log-every 50
```

#### On High-Memory CPU + MOSEK Node:
```bash
# Place 30-day free trial license at ~/mosek/mosek.lic, then run setup & soundness self-tests:
mkdir -p ~/mosek && cp /path/to/mosek.lic ~/mosek/mosek.lic
bash hpc/deploy/setup_cpu_mosek.sh --setup-only

# Stage-1 Pilot: ((7, 4, 4))_4 Level 2 Coupled + 3-Copy n=6 dry-run memory check:
source .venv_mosek/bin/activate
PYTHONPATH=. python3 hpc/run_mosek_spo_744_sdp.py --code 744_4 --level 2 --solver mosek --threads 64
PYTHONPATH=. python3 hpc/run_mosek_3copy_kkt_ame84_sdp.py --n-sites 6 --build-only --threads 64
```

---

### Step 2 — Stage-2 Full Production Campaign Commands

#### Existence Campaign (8x H100 SXM 80GB — Run sequentially or across nodes in `tmux`):
```bash
# Campaign 1: Full continuous (C^4)^8 space (Haar + perturbed |psi_{34/35}>, |psi_{32/35}>, sparse seeds)
MODE=complex BATCH_PER_GPU=128 SWEEPS=300000 bash hpc/deploy/setup_gpu_h100.sh

# Campaign 2: Non-Clifford [[5, 3, 2]]_4 + U(64) Orbit 4 & Orbit 1 (proven 3/256 < 7/256 advantage!)
MODE=k5_orb4 BATCH_PER_GPU=128 SWEEPS=300000 bash hpc/deploy/setup_gpu_h100.sh
MODE=k5_orb1 BATCH_PER_GPU=128 SWEEPS=300000 bash hpc/deploy/setup_gpu_h100.sh

# Campaign 3: Pozsgay-Wanless U(16) Tensor Network & Block-Sparse Monomial Manifolds
MODE=tn_u16 BATCH_PER_GPU=128 SWEEPS=250000 bash hpc/deploy/setup_gpu_h100.sh
MODE=block_sparse BATCH_PER_GPU=128 SWEEPS=250000 bash hpc/deploy/setup_gpu_h100.sh
```

#### Non-Existence Campaign (512 GiB – 1 TiB RAM CPU + MOSEK 10.2+):
```bash
# Campaign A1 (512 GiB RAM, ~45 min): ((7, 4, 4))_4 Level-3 Centralizer-Localized Cubic SPO (91,295 vars)
TRACK=spo_l3 THREADS=64 bash hpc/deploy/setup_cpu_mosek.sh

# Campaign A2 (768 GiB - 1 TiB RAM, ~6-12 hrs): Full n = 8 AME(8, 4) 3-Copy KKT + T3-PPT 25-point sweep
TRACK=3copy_n8 THREADS=96 bash hpc/deploy/setup_cpu_mosek.sh
```

---

### Step 3 — Downloading Results & Local Zero-Error Verification

1. **Bundle certificates on the cloud server**:
   ```bash
   # On GPU node:
   bash hpc/deploy/setup_gpu_h100.sh --backup
   # On CPU node:
   bash hpc/deploy/setup_cpu_mosek.sh --backup
   ```

2. **Download archive to local workstation (`macOS / Linux`)**:
   ```bash
   scp user@<CLOUD_IP>:~/ame-8-4/backups/*.tar.gz ./
   tar -xzf ame84_*_results_*.tar.gz
   ```

3. **Run zero-floating-point verification locally**:
   - **If `eureka_ame84_*.npz` was found (Existence)**:
     ```bash
     .venv/bin/python -c '
     import numpy as np
     from hpc.run_multi_gpu_rrr_v2 import finalize_exact_symbolic_eureka
     data = np.load("certificates/eureka_ame84_complex_rank0.npz")
     rep = finalize_exact_symbolic_eureka(data["psi"], n_sites=8, local_d=4)
     print("Numerical max Fro err:", rep["numerical_verification"]["max_fro_error"])
     print("Exact SymPy 35-cut zero-error verified:", rep["symbolic_zero_error_verified"])
     '
     ```
   - **If `INFEASIBLE` rational Farkas certificate was generated (Non-Existence)**:
     ```bash
     .venv/bin/python -c '
     import json
     with open("certificates/hpc_spo_744_level3.json") as f:
         res = json.load(f)
     print("Feasible:", res["feasible"], "| Exact Q LDL^T Cert:", res.get("exact_rational_certificate"))
     '
     ```
   - **Run full repository master verification suite (`0` float tolerance)**:
     ```bash
     .venv/bin/python run_all_verifications.py
     ```
