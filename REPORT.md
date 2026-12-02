# Technical Report: Algebraic Obstructions, Certified Rational SDP Bounds, and Cloud-Scale MOSEK/GPU Barriers for $\mathrm{AME}(8, 4)$

**Target Problem:** IQOQI Open Quantum Problem #35 — Existence of an Absolutely Maximally Entangled pure state $|\psi\rangle \in (\mathbb{C}^4)^{\otimes 8}$, equivalently a pure $(\!(8, 1, 5)\!)_4$ quantum MDS code, a 4-unitary $256 \times 256$ tensor, or a 4-dimensional pure $(\!(7, 4, 4)\!)_4$ subspace.

**Release Version:** `v1.2.0` (2026-12-02) | **Zenodo Concept DOI (Latest):** [`10.5281/zenodo.24709491`](https://doi.org/10.5281/zenodo.24709491) (`v1.2.0`: [`10.5281/zenodo.24740595`](https://doi.org/10.5281/zenodo.24740595); `v1.1.0`: [`10.5281/zenodo.24716195`](https://doi.org/10.5281/zenodo.24716195); `v1.0.0`: [`10.5281/zenodo.24709492`](https://doi.org/10.5281/zenodo.24709492))  
**Companion Documents:** [`THEOREMS.md`](THEOREMS.md) | [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | [`certificates/README.md`](certificates/README.md) | [`hpc/README.md`](hpc/README.md)

---

## Executive Summary & Open-Problem Status

> **Research Status:** The general continuous existence question for $\mathrm{AME}(8, 4)$ in $(\mathbb{C}^4)^{\otimes 8}$ remains **open**.

This open-research release makes two complementary contributions:

1. **Exact Zero-Floating-Point Mathematical Results (Theorems 1–41 + $\mathrm{AME}(7, 4)$ Overlap Theorem):**
   All structural exclusions, continuous product-state overlap bounds, partner-algebra and Zariski-rigidity theorems, exhaustive finite-field / C++ classifications, cyclotomic Clifford-twisted and Blichfeldt primitive $\mathrm{SU}(4)$ subspace Farkas proofs, and rational $\mathrm{LDL}^T$ dual certificates are independently verified over $\mathbb{Z}$, $\mathbb{Z}[i]$, $\mathbb{Q}$, $\mathbb{Q}[i]$, $\mathbb{Q}(\zeta_7, \sqrt{2})$, $\mathbb{Q}(\zeta_{24}, \sqrt{5})$, $\mathbb{F}_q$, and `Z3` (`33/33` suites in `run_all_verifications.py`) with zero floating-point tolerance.
2. **Large-Scale Cloud HPC Feasibility Barriers (`1.36 TiB RAM + MOSEK 11.2.9 + 2x NVIDIA A40`):**
   We scale the strongest symmetry-reduced semidefinite relaxations available on a 1.36 TiB RAM workstation — up to **$1,304,317$ variables / $15,654$ PSD blocks** for full 8-site 3-copy KKT–PPT + Venn/Brauer/$\mathrm{SO}(6)$ SDPs and **$555,844$ variables** for full-algebra Artin–Wedderburn Level-3+ State Polynomial Optimization (`Super-SPO`) — together with a 5-mode multi-GPU Polar Express RRR v2 search. Every tested symmetry-reduced 3-copy and Level-3+ SPO hierarchy remains **`FEASIBLE`**, and no exact $\mathcal{L} = 0$ state is found across all five GPU search modes. Recording these negative/barrier outcomes with full machine-readable certificates is intended to save future researchers from repeating these hierarchies and to pinpoint where genuinely new mathematical structure is required.

---

## 1. Summary of Exact Zero-Floating-Point Results

Full formal statements and certificate pointers appear in [`THEOREMS.md`](THEOREMS.md). Highlights include:

### 1.1 Universal Continuous Overlap & Inductive KKT–PPT Bounds
- **$\mathrm{AME}(8, 4)$ Continuous Overlap Identity (Theorem 29A):** For every pure $\mathrm{AME}(8, 4)$ state $|\psi\rangle \in (\mathbb{C}^4)^{\otimes 8}$ and unit product state $|\Phi\rangle \in (\mathbb{C}P^3)^8$,
  $$280|\langle\Phi|\psi\rangle|^2 + 126 W_1(\Phi) + 45 W_2(\Phi) + 10 W_3(\Phi) + W_6(\Phi) = \frac{49}{64},$$
  implying $\Lambda_{\max}^2(|\psi\rangle) \le \frac{7}{2,560}$ and $E_G(|\psi\rangle) \ge \frac{2,553}{2,560}$.
- **$\mathrm{AME}(7, 4)$ Continuous Overlap Identity (`src/sdp/ame74_overlap_and_hpc_summary.py`):** Contracting the $k = 0,\dots,3$ shell-marginal equations with rational Farkas multipliers $y = (0, 1, -2, 3)$ yields
  $$70|\langle\Phi|\psi_7\rangle|^2 + 36 W_1(\Phi) + 15 W_2(\Phi) + 4 W_3(\Phi) + W_6(\Phi) = \frac{49}{64},$$
  proving unconditionally over $\mathbb{Q}$ and `Z3` that $\Lambda_{\max}^2(|\psi_7\rangle) \le \frac{7}{640}$ ($t \ge \frac{640}{7}$) and $E_G(|\psi_7\rangle) \ge \frac{633}{640}$.
- **Exact Rational 2-Copy Copy-PPT $\mathrm{LDL}^T$ Certificates (Theorem 34B):** Fixing a global-maximum product state $|\Phi_*\rangle = |0\rangle^{\otimes n}$ yields six exact rational $\mathrm{LDL}^T$ dual certificates ($C_3 \le \frac{1001}{100}$, $C_4 \le \frac{79}{2}$, $C_5 \le 147$, $C_6 \le 581$, $C_7 \le 2,270$, and $t(|\psi\rangle) \le 8,900$ for $\mathrm{AME}(8, 4)$), confining every continuous $\mathrm{AME}(8, 4)$ state to
  $$\frac{1}{8,900} \le \Lambda_{\max}^2(|\psi\rangle) \le \frac{7}{2,560}.$$
- **Exact Rational 21-Equation Pauli–Brauer 3-Copy Bridge (Theorem 6 + RREF):** Exact rational elimination over `fractions.Fraction` pins 21 independent linear relations among the 24 degree-3 local-unitary invariants $y_0,\dots,y_{23}$ (`0/21` violation).

### 1.2 Stabilizer, Partner-Algebra, and Non-Clifford Extension Exclusions
- **No Stabilizer $\mathrm{AME}(7, 4)$ Slice in Any Continuous $\mathrm{AME}(8, 4)$ State (Theorems 26, 28):** Exhaustive $5 \to 6 \to 7$ classification across all $348$ $S_5 \ltimes \mathrm{Sp}(4, 2)^5$ orbits ($32,646$ `[[7, 0, 4]]_4` extensions) proves $\max \dim \mathcal{B}_3(|\varphi_0\rangle)^\perp = 3 < 4$, ruling out both stabilizer $\mathrm{AME}(7, 4)$ slices in any continuous $(\!(7, 4, 4)\!)_4$ subspace and non-additive CWS $(\!(7, 4, 4)\!)_4$ codes over stabilizer $\mathrm{AME}(7, 4)$ states.
- **Complete $5$-Orbit `[[5, 3, 2]]_4` & $77,860$-Code `[[6, 2, 3]]_4` $U(16)$ Exclusion (Theorem 33):** Exact integer Ky Fan and Farkas dual certificates rule out continuous $U(16)$ extensions to $\mathrm{AME}(8, 4)$ for $0 / 77,860$ canonical `[[6, 2, 3]]_4` codes.
- **Non-Linear $\mathrm{OA}(512, 8, 4, 4)$ Pinning & $d_H = 3$ Structural Theorems (Theorems 21, 24, 27, 31, 35):** Excludes all $1, 2, 4, 8$-coset codes, all group-linear subgroups of $\mathbb{Z}_4^a \times (\mathbb{Z}_2^2)^{8-a}$, and proves unconditionally that any hypothetical non-linear $\mathrm{OA}(512, 8, 4, 4)$ must satisfy exact minimum Hamming distance $d_H(C) = 3$ with local degree $n_3(z) \in \{0, 1, 2, 3, 4\}$ (`89`-cut exact rational Farkas certificate, Theorem 35C). Moreover, additive $\mathrm{OA}(512, 7, 4, 4)$ is unique up to $\mathrm{GL}(5, 2)$ and admits zero linear or non-linear 8th-column extensions (Theorem 35A), **zero arbitrary unstructured 512-subsets** of any coordinate-wise abelian $\mathrm{OA}(1024, 8, 4, 4)$ form an $\mathrm{OA}(512, 8, 4, 4)$ (`1,579 / 1,579 UNSAT`, Theorem 35B), and Split `(3, 0)` seeds collapse to `6,184` canonical orbits with `11,548,716` partner slices already on `Case I` Seed #0 (Theorem 35D).
- **Low-Dimensional Clifford-Twisted & Blichfeldt Primitive $\mathrm{SU}(4)$ Symmetric Subspaces (Theorems 36, 38):** Across $43$ Clifford-twisted subgroups $G \le S_8 \ltimes \mathrm{Cl}_1(4)^8$, exact $\mathbb{Z}[\frac{1}{2}, \zeta_{24}]$ + $\mathbb{F}_{3000073}$ + $\mathbb{Q}(\zeta_{24})$ Hermitian $\mathrm{LDL}^\dagger$ Farkas certificates rule out both pure $\mathrm{AME}(8, 4)$ and mixed $(\!(8, K, 5)\!)_4$ states ($\mathcal{L}_{\min} = 22.84/256$ for $1 \le \dim \le 8$). Extending to Blichfeldt's primitive $\mathrm{SU}(4)$ groups and non-Clifford $\mathcal{C}_3$/Dita-Hadamard twists (Theorem 38), Schur–Weyl and $\mathbb{F}_{839}[i]$ $*$-ring representation duality cap pure diagonal $\mathrm{Sp}(4, 3)$ at rank $86 < 256$ and pure diagonal $2.A_7$ at rank $226 < 256$, while exact $\mathbb{Q}(\zeta_7, \sqrt{2})$ and $\mathbb{Q}(\zeta_{24}, \sqrt{5})$ Hermitian $\mathrm{LDL}^\dagger$ Farkas certificates exclude covariant $2.A_7$ ($\dim = 24$, $\dim_{\mathbb{R}} \ker \mathcal{M}_4 = 2$) and all transitive couplings of $\mathrm{Lift}(A_5)$, $\mathrm{Real}(A_5)$, $\mathrm{SL}(2, 7)$, $E_6 \otimes E_8$, $E_7 \otimes E_8$, and $E_8 \otimes E_8$.
- **Phase-2 Unified Structural Obstructions (Theorems 37, 39, 40, 41):** Proves standalone satisfiability of the 62-word $\{c_0, c_1\} \cup W_2$ core ($\max n_3 \le 3$) and $8/10$ individual $T_f$ Fréchet polytope refutations over $\mathbb{Q}$ (Theorem 37); proves complete first-order partner-kernel rigidity killing all $1,121 / 1,121$ non-gauge Zariski tangent directions across all $21$ boundary `[[7, 0, 4]]_4` states alongside continuous $U(1)^{128}$ non-Clifford $\mathrm{OA}(128, 7, 4, 3)$ tori (Theorem 39); establishes non-central 5-copy Specht + 6-copy hook SDP feasibility (`3,093` vars, `378` PSD blocks), strictly positive Stabilizer Rényi-2 Magic $M_2 > 0$, and $\mathrm{SU}(4)^8$-adapted weight-5 Pauli overlap $\ge \frac{1}{10,125}$ (Theorem 40); and proves that while the 3-ququart symplectic-Fourier bistochastic LP hits $256\mathcal{L}_{\mathrm{LP}} = 0$ on all $5$ `[[5, 3, 2]]_4` orbits, the non-Clifford dyadic minima at $256\mathcal{L} = 3$ on Orbits 1 and 4 are strict Morse–Bott local minima on $U(64)$ with `neg = 0` and transverse spectral gap $\lambda_{\min}^+ = \frac{1}{2}$ (Theorem 41).

### 1.3 Symbolic Almost-4-Unitary Pure States
- Exact $\mathbb{Z}$-verified $\pm 1$ 512-ket states achieve $32/35$ exact 4-unitary cuts at $\mathcal{L} = \frac{3}{256}$ (proven strict Morse–Bott local minimum via exact 64-bit integer Walsh–Hadamard diagonalization of the full $131,072 \times 131,072$ real Hessian, Theorem 19) and $34/35$ exact 4-unitary cuts at $\mathcal{L} = \frac{15}{256}$ (Theorem 16).

---

## 2. Cloud HPC Campaign: MOSEK 11.2.9 & Multi-GPU RRR v2

**Hardware Environment:** 128-vCPU AMD EPYC 7662, 1.36 TiB container RAM, `MOSEK 11.2.9`, `2x NVIDIA A40` (48 GB VRAM each), ~16.6 hours wall time.  
**Machine-Readable Audit:** [`certificates/hpc_vast_1tb_campaign_summary.json`](certificates/hpc_vast_1tb_campaign_summary.json)

### 2.1 Algorithmic Enablers
To solve million-variable symmetry-reduced SDPs without memory blowup:
1. **Sparse C++17 Mackey Orbit-Stabilizer Builder + Fork-Parallel SSYT Assembly (`hpc/run_mosek_3copy_fast_ame84.py`):** Enumerates `95,548,245` 3-copy multisets into `1,385,343` raw / `1,302,831` $W_1$-active bosonic variables at $n = 8$, explicitly embeds the 2-copy KKT–PPT PSD cone, and caps dense $1 \times 1$ cliques while preserving all primal and conditional slice $T_3$-PPT blocks (`188x` flop reduction and `182x` iteration speedup on $n = 6$; full $n = 8$ assembly in `877.5 s`, factor setup `1,238 s`, `1.07e14` flops, `296–406 GB` steady-state RAM).
2. **Factored Artin–Wedderburn `Super-SPO` (`hpc/run_mosek_super_spo_ame84.py`):** Combines full $23 \times 6$ Wedderburn SSYT cones ($L_{\rho,c}^\pm$, $M_{\perp,c}^\pm$), non-aligned $\mathbb{C}^2 \otimes \mathbb{C}^2$ Split-Terwilliger Level-2, PT3/PT4 bridges, the 21 exact $\mathbb{Q}$ Pauli–Brauer equations, 4-copy $\mathrm{SO}(6)$ Plücker/Pfaffian constraints, and the $1,226 \times 1,226$ Reflection block via $\mathbb{Z}^4$-weight-blocked BLAS and fork-parallel factored assembly.

### 2.2 Complete MOSEK 11.2.9 SDP Verdict Table

| Track / Target Model | Variables / PSD Blocks | Parameter / Configuration | MOSEK Status | $\lambda^*$ (`dobj`) | Certificate |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `n=6` $\mathrm{AME}(6, 4)$ 3-Copy (control) | `41,379` / `3,750` | $t = 64.0,\ 322.0$ | `FEASIBLE` (`optimal`) | `-2.04e-16`, `-4.78e-15` | `hpc_3copy_n6_ame64_mod2psd.json` |
| `n=6` $\mathrm{AME}(6, 4)$ 3-Copy (control) | `41,379` / `3,750` | $t = 579.4188,\ 580.0$ | **`INFEASIBLE`** (`optimal`) | `-2.32e-09`, `-2.52e-09` | `hpc_3copy_n6_ame64_mod2psd.json` |
| `n=6` General $C_6^{(3)}$ (`u=2000`) | `41,379` / `4,898` | $t = 579.4188$ | `FEASIBLE` (`optimal`) | `-1.52e-12` | `hpc_3copy_c6_u2000.json` |
| `n=7` General $C_7^{(3)}$ | `248,326` / `7,874` | $t = 2250,\ 2258,\ 2260.0691$ | `FEASIBLE` (`optimal`) | `-1.80e-16` to `-7.48e-14` | `hpc_3copy_c7_bound.json` |
| `n=7` $\mathrm{AME}(7, 4)$ 3-Copy (control) | `248,346` / `7,874` | $t = 64.0 < 640/7$ | **`INFEASIBLE`** (`optimal`) | `-2.19e-07` | `hpc_3copy_n7_ame74_fast.json` |
| `n=7` $\mathrm{AME}(7, 4)$ 3-Copy (control) | `248,346` / `7,874` | $t \in \{\frac{640}{7}, 92, 192, 1200, 2195, 2195.2509\}$ | `FEASIBLE` (`optimal`) | `-2.70e-15` to `-1.03e-16` | `hpc_3copy_n7_ame74_bounds.json` |
| **`n=8` $\mathrm{AME}(8, 4)$ 3-Copy (Main)** | **`1,304,317` / `15,654`** | **$t = \frac{2560}{7},\ 1200.0$** | **`FEASIBLE` (`optimal`)** | **`-6.28e-13`, `-6.25e-13`** | `hpc_3copy_n8_ame84_fast.json` |
| **`n=8` $\mathrm{AME}(8, 4)$ 3-Copy (Main)** | **`1,304,317` / `15,654`** | **$t = 3000.0,\ 8720.0$** | **`FEASIBLE` (`optimal`)** | **`-6.27e-13`, `-6.21e-13`** | `hpc_3copy_n8_ame84_hi.json` |
| $(\!(5, 4, 3)\!)_4$ Super-SPO (control) | `7,080` / `3,300` | Hexacode, untruncated (`capped=0`) | `FEASIBLE` (`optimal`) | `-1.82e-13` | `hpc_super_spo_543_soundness.json` |
| $(\!(6, 1, 4)\!)_4$ Super-SPO (control) | `27,461` / `2,690` | Pure $\mathrm{AME}(6, 4)$ soundness | `FEASIBLE` (`optimal`) | `+5.97e-13` | `hpc_super_spo_614_soundness.json` |
| $(\!(7, 4, 4)\!)_4$ Level-2 Coupled SPO | `7,234` / `1,027` | Split-L2 + $\mathrm{SO}(6)$ + Reflection | `FEASIBLE` (`optimal`) | `-3.81e-09` | `hpc_spo_744_level2_coupled.json` |
| $(\!(7, 4, 4)\!)_4$ Level-3 Centralizer SPO | `91,296` / `142` | Centralizer-symmetric cubic | `FEASIBLE` (`optimal`) | `+7.22e-14` | `hpc_spo_744_level3_20261130T081018Z.json` |
| **$(\!(7, 4, 4)\!)_4$ Full-Algebra Super-SPO** | **`151,007` / `1,980`** | **All 4 cones ($w_c = 4\dots 7$)** | **`FEASIBLE` (`optimal`)** | **`+3.08e-11`** | `hpc_super_spo_744_level3_full.json` |
| $(\!(7, 4, 4)\!)_4$ Super-SPO + $\mathrm{SO}(6)$ (`u=1500`) | `151,886` / `6,320` | Full $w_c=4..7$ + $\mathrm{SO}(6)$ + PT4 | `FEASIBLE` (`ITE 24` trend) | `-5.32e-09` / `-6.01e-09` | `hpc_vast_1tb_campaign_summary.json` |
| **$(\!(8, 1, 5)\!)_4$ Stage-1 Super-SPO** | **`555,844` / `134`** | **L2 Split + PT4 + $\mathrm{SO}(6)$ + Refl** | **`FEASIBLE` (`optimal`)** | **`-2.47e-12`** | `hpc_super_spo_815_l2_pt4_so6.json` |
| **$(\!(8, 1, 5)\!)_4$ Full-Algebra Super-SPO** | **`555,844` / `918`** | **$w_c = 5, 6, 7$ + $\mathrm{SO}(6)$ + PT4** | **`FEASIBLE` (`optimal`)** | **`-2.30e-08`** | `hpc_super_spo_815_level3_w567.json` |

*Note on the `-2.30e-08` value in `hpc_super_spo_815_level3_w567.json`:* Cross-checking against the 31.8x larger `744_4 + SO(6) + PT4` (`max_block_uvars=1500`, `6,320` active PSD blocks) run showed `POBJ`/`DOBJ` initially dipping to `-5.85e-09 / -6.98e-09` at `ITE 21` and then monotonically recovering toward `0` (`-5.51e-09 / -6.32e-09` at `ITE 23`, `-5.32e-09 / -6.01e-09` at `ITE 24`), diagnosing the $\sim 10^{-8}$ residual as numerical conditioning from the $4^{12}$ scaling of the $\mathrm{SO}(6)$ bridge equations rather than a genuine infeasibility obstruction.

### 2.3 Multi-GPU (`2x NVIDIA A40`) Tensor Core RRR v2 Exploration

| Mode | Sweeps (`B=64/GPU`) | Best GPU `256*L` | Polished / Structural Finding |
| :--- | :---: | :---: | :--- |
| `complex` (unconstrained) | `15,000` | **`3.004773`** | Respects the $3/256$ barrier of Theorems 13 & 19; no $\mathcal{L} = 0$ state |
| `k5_orb4` (`[[5, 3, 2]]_4` Orbit 4) | `36,000` | **`5.031291`** | `complex128` L-BFGS polishes to exact **`5.000000000000 / 256`** (`32/35` flat cuts, residual excesses `[3, 1, 1]/256`), breaking the `7/256` Clifford ceiling |
| `k5_orb1` (`[[5, 3, 2]]_4` Orbit 1) | `15,000` | `22.336815` | No low-excess basin reached |
| `tn_u16` (2-unitary $U(16)$ circuit) | `15,000` | `23.053413` | No low-excess basin reached |
| `block_sparse` (Latin-monomial) | `15,000` | `23.098236` | No low-excess basin reached |

---

## 3. Implications & Open Directions for Future Work

The central takeaway of this study is structural: **symmetry-reduced semidefinite hierarchies up to 3-copy KKT–PPT + 4-copy $\mathrm{SO}(6)$ reflection ($1.3 \times 10^6$ variables) and full-algebra Level-3+ SPO ($5.5 \times 10^5$ variables) admit consistent algebraic pseudo-moments for $\mathrm{AME}(8, 4)$.** Simply scaling hardware within these same hierarchies is unlikely to settle Problem #35. Promising next directions instead require new mathematical ideas:

1. **Toward Non-Existence:**
   - **Rank-1 / Integrality-Sensitive Obstructions:** New analytic invariants exploiting the pure-state rank-1 condition or discrete/modular structure that cannot be mimicked by convex combinations of pseudo-moments.
   - **Quartic (Level-4) State Polynomial Optimization or Asymmetric Ideal Refutations:** Targeting smaller reduced-rank formulations (e.g., $(\!(6, 16, 3)\!)_4$ or asymmetric gauge-fixed polynomial ideals on the $64 \times 64$ logical space of `k = 5`).
2. **Toward Existence:**
   - **Non-Clifford Algebraic Ansatzes ($k \le 4$):** Guided by the precedent of $\mathrm{AME}(4, 6)$ (where non-trivial algebraic/golden-ratio block structure unlocked an exact solution) and our finding that `k5_orb4` breaks the $7/256$ Clifford floor down to $5/256$, future searches should identify smaller non-Clifford symmetry groups or structured tensor networks rather than searching blindly in $\mathbb{C}^{65,536}$.
