# Reproducibility & Artifact Evaluation Guide (`REPRODUCIBILITY.md`)

This document provides step-by-step instructions to independently verify every mathematical claim, exact rational certificate, and cloud HPC benchmark in `0xVora/ame-8-4` (`v1.2.0`).

---

## 1. Epistemic Tiers of Verification

To maintain strict scientific transparency, all results in this repository are separated into three distinct verification tiers:

| Tier | Scope | Precision / Guarantee | Hardware & Runtime | Command |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 — Exact Mathematical Proofs** | Theorems 1–41, $\mathrm{AME}(7, 4)$ overlap bound ($\Lambda_{\max}^2 \le 7/640$), 21 $\mathbb{Q}$ Pauli–Brauer eqs | **Zero floating-point tolerance** ($\mathbb{Z}$, $\mathbb{Z}[i]$, $\mathbb{Q}$, $\mathbb{Q}[i]$, $\mathbb{Q}(\zeta_7, \sqrt{2})$, $\mathbb{Q}(\zeta_{24}, \sqrt{5})$, $\mathbb{F}_q$, `Z3`) | Any workstation (Python $\ge 3.10$, ~6–9 min) | `python run_all_verifications.py` |
| **Tier 2 — Instant Certificate Audit** | All MOSEK 11.2.9 HPC JSON certificates + exact $\mathrm{AME}(7, 4)$ & Pauli–Brauer proofs | Exact $\mathbb{Q}$ / `Z3` + machine-readable JSON verdict audit | Any workstation (`< 0.1 s`) | `python src/sdp/ame74_overlap_and_hpc_summary.py` |
| **Tier 3 — Cloud HPC Reproduction** | Re-solving full $n = 8$ 3-copy (`1.30M` vars), Level-3+ Super-SPO (`555k` vars), and Multi-GPU RRR v2 | Floating-point interior-point (`MOSEK 11.2+`) & Tensor Core RRR (`PyTorch`) | High-RAM CPU (64–128 vCPU, 512 GiB–1 TiB RAM + MOSEK license) / Multi-GPU CUDA node | See [`hpc/README_HPC_SPEC.md`](hpc/README_HPC_SPEC.md) |

---

## 2. Environment Setup (Tier 1 & Tier 2)

No commercial solver or GPU is required to verify all 33 exact theorem suites and audit all stored certificates.

```bash
git clone https://github.com/0xVora/ame-8-4.git
cd ame-8-4
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Tested environment:
- Python `3.10` – `3.13` (macOS Apple Silicon & Ubuntu 24.04 x86_64)
- `numpy>=1.26`, `scipy>=1.12`, `sympy>=1.12`, `z3-solver>=4.12`, `cvxpy>=1.5`, `clarabel>=0.7`
- Optional: `clang++` or `g++` (C++17) for compiling standalone exhaustive search binaries under `src/theory/` and `src/cpp/`.

---

## 3. Running the Verification Suites

### 3.1 Master Exact Verification Suite (Tier 1)
```bash
python run_all_verifications.py
```
Expected outcome:
- Prints `[PASS 1/33]` through `[PASS 33/33]`
- Terminates with `All 33 verification suites passed cleanly` (exit code `0`, ~6–9 minutes).
- Every theorem assertion reconstructs matrices and checks factorizations (`LDL^T`, Hermitian `LDL^\dagger` over $\mathbb{Q}(\zeta_{24})$, Walsh–Hadamard blocks, Gaussian-integer commutators, finite-field orbits, `Z3` UNSAT proofs) directly from exact arithmetic without relying on floating-point solver tolerances.

### 3.2 Instant Audit of Cloud HPC Certificates & $\mathrm{AME}(7, 4)$ Bound (Tier 2)
```bash
PYTHONPATH=. python src/sdp/ame74_overlap_and_hpc_summary.py
```
Expected outcome (`< 0.1 s`):
- Independently re-proves $70|\langle\Phi|\psi_7\rangle|^2 + 36 W_1 + 15 W_2 + 4 W_3 + W_6 = 49/64$ over `fractions.Fraction` and `z3.Q`.
- Re-eliminates all 97 Pauli moments over $\mathbb{Q}$ to verify the 21 exact Pauli–Brauer bridge equations (`0/21` violation).
- Loads and cross-checks all audited MOSEK 11.2.9 certificates under `certificates/hpc_*.json`.

### 3.3 Recompiling Optional C++17 Kernels
If you wish to rebuild the sparse 3-copy Mackey orbit builder or exhaustive C++ classification programs from source:
```bash
# Sparse 3-copy C++17 shared library (macOS / Linux):
g++ -O3 -std=c++17 -fopenmp -shared -fPIC src/cpp/ame84_3copy_sparse.cpp -o src/cpp/libame84_3copy_sparse.so

# Standalone exhaustive OA(512, 8, 4, 4) d_H >= 4, additive OA(512, 7, 4, 4) / d_H = 3 slice seeds, and ((7, 2, 4))_4 verifiers:
g++ -O3 -std=c++17 src/theory/prove_nonlinear_oa512_d4.cpp -o bin/prove_nonlinear_oa512_d4
g++ -O3 -std=c++17 src/theory/prove_additive_oa512_7_and_d3_seeds.cpp -o bin/prove_additive_oa512_7_and_d3_seeds
g++ -O3 -std=c++17 src/theory/prove_724_unconditional.cpp -o bin/prove_724_unconditional
```
*(On macOS with Apple `clang++`, omit `-fopenmp` or link `libomp` and use `.dylib`.)*

---

## 4. Reproducing the Cloud HPC Runs (Tier 3)

### 4.1 High-RAM CPU + MOSEK 11.2+ Setup
MOSEK requires a valid license (`mosek.lic`, available free for academic use or 30-day evaluation from `https://www.mosek.com/`). Never commit `mosek.lic` into version control (`*.lic` is ignored in `.gitignore`).

```bash
export MOSEKLM_LICENSE_FILE="$HOME/mosek/mosek.lic"
bash hpc/deploy/setup_cpu_mosek.sh --setup-only
source .venv_mosek/bin/activate
```

Key reproduction commands:
```bash
# Soundness checks (5-site Hexacode & 6-site AME(6,4), < 10 min, < 25 GB RAM):
PYTHONPATH=. python hpc/run_mosek_super_spo_ame84.py --code 543_4 --solver mosek --threads 32 --max-block-uvars 5000
PYTHONPATH=. python hpc/run_mosek_super_spo_ame84.py --code 614_4 --solver mosek --threads 32 --max-block-uvars 500

# Full-algebra ((7, 4, 4))_4 Level-3+ Super-SPO (~75 min, ~53 GB RAM):
PYTHONPATH=. python hpc/run_mosek_super_spo_ame84.py --code 744_4 --solver mosek --threads 20 --max-block-uvars 500

# Full 8-site n=8 AME(8,4) 3-Copy KKT + T3-PPT + Venn + Brauer + Pauli + SO(6) (~406 GB peak RAM):
PYTHONPATH=. python hpc/run_mosek_3copy_fast_ame84.py --n-sites 8 --enforce-ame --solver mosek \
    --build-threads 64 --solve-threads 24 --max-ppt-uvars 350 --t-list 365.7142857142857,1200.0,3000.0,8720.0
```

### 4.2 Multi-GPU Tensor Core RRR v2 Setup
```bash
bash hpc/deploy/setup_gpu_h100.sh --setup-only
source .venv_hpc/bin/activate
PYTHONPATH=. torchrun --standalone --nproc_per_node=2 hpc/run_multi_gpu_rrr_v2.py \
    --mode complex --batch-per-gpu 64 --sweeps 15000 --log-every 200
```

---

## 5. Independent Inspection of Certificates

Every file in `certificates/` is plain UTF-8 JSON. Rational entries are encoded as exact integer-ratio strings (`"p/q"`) so they can be parsed directly with Python's `fractions.Fraction`, `SymPy`, `Mathematica`, or `SageMath` with zero decimal truncation. See [`certificates/README.md`](certificates/README.md) for the complete catalog.
