# Certificates & Data Manifest (`certificates/`)

This directory contains **105 machine-readable JSON certificates, exact rational and cyclotomic dual/primal witnesses, exhaustive orbit tables, and cloud HPC MOSEK 11.2.9 solver outputs** supporting the theorems and barriers documented in [`README.md`](../README.md), [`REPORT.md`](../REPORT.md), and [`THEOREMS.md`](../THEOREMS.md).

All exact rational numbers are stored as exact string fractions (`"numerator/denominator"`) so they can be parsed losslessly in Python (`fractions.Fraction`), SymPy, SageMath, or Mathematica.

---

## 1. Master Campaign Summary & Exact Rational Theorem Certificates

| File | Description | Verified By |
| :--- | :--- | :--- |
| `theorem41_k5_u64_fourier_and_hessian.json` | Exact rational symplectic-Fourier bistochastic LP zero-loss witnesses ($256\mathcal{L}_{\mathrm{LP}} = 0$) across all $5$ canonical `[[5, 3, 2]]_4` orbits, plus exact Gaussian-integer scalings of $U_* \in U(64)$ ($256\mathcal{L} = 3$, $\nabla\mathcal{L} \equiv 0$) and full $4,096\text{D}$ Riemannian Hessian Morse–Bott invariants ($\mathrm{neg}=0$, $\lambda_{\min}^+ = 1/2$) | Check 33 (`src/theory/k5_u64_symplectic_fourier_and_hessian_theorem.py`) |
| `theorem40_purification_specht_and_magic_bounds.json` | Exact Boolean Möbius subset Pauli weights, bipartite purification 4-sector decomposition, exact rational $S_5$ Young-Seminormal $*$-symmetrizers, coupled non-central 5-copy Specht + 6-copy hook SDP audit, and `Z3`-certified $\mathrm{SU}(4)$ Cartan weight-5 Pauli overlap bound ($\ge 1/10125$) | Check 32 (`src/sdp/noncentral_5copy_specht_and_magic_bounds.py`) |
| `theorem39_ame74_zariski_rigidity_and_oa128_tori.json` | Exact Zariski tangent dimension ($1,226$) and complete first-order partner-kernel rigidity ($1,121/1,121$ non-gauge directions killed) across all $21$ boundary `[[7, 0, 4]]_4` states, plus continuous non-Clifford $\mathrm{OA}(128, 7, 4, 3)$ $U(1)^{128}$ tori & single-support rank cap ($128 < 256$) | Check 31 (`src/theory/ame74_zariski_rigidity_and_nonlinear_oa128_tori.py`) |
| `theorem38_blichfeldt_and_nonclifford_subspaces.json` | Representation-duality rank barriers for $\mathrm{Sp}(4, 3)$ ($\le 86$) and pure diagonal $2.A_7$ ($\le 226$ via $\mathbb{F}_{839}[i]$ $*$-ring), exact $\mathbb{Q}(\zeta_7, \sqrt{2})$ and $\mathbb{Q}(\zeta_{24}, \sqrt{5})$ Hermitian $\mathrm{LDL}^\dagger$ Farkas certificates for covariant $2.A_7$ and primitive Blichfeldt couplings, and $\mathcal{C}_3$/Dita-Hadamard subspace exclusions | Check 30 (`src/theory/blichfeldt_and_nonclifford_twisted_subspaces.py`) |
| `theorem37_d3_oa512_w2_core_and_shell_identities.json` | Exact block column-multiset pinning, universal `Z3`-verified $W_5$ shell identity, constructive 62-word standalone $\{c_0, c_1\} \cup W_2^*$ witness ($\min d_H = 3$, $\max n_3 \le 3$), and exact rational $T_f$ Fréchet contingency obstruction ($8/10$ blocks UNSAT) | Check 29 (`src/theory/d3_oa512_w2_core_and_shell_identities.py`) |
| `theorem36_clifford_twisted_subspaces.json` | Exact $\mathbb{F}_{3000073}$ rank witnesses, $\mathbb{Z}[\zeta_{24}]$ invariant bases, and $\mathbb{Q}(\zeta_{24})$ Hermitian $\mathrm{LDL}^\dagger$ Farkas certificates excluding pure $\mathrm{AME}(8, 4)$ and mixed $(\!(8, K, 5)\!)_4$ states across all $43$ Clifford-twisted subgroups $G \le S_8 \ltimes \mathrm{Cl}_1(4)^8$ + Hexacode $3 \cdot S_6$ soundness control | Check 28 (`src/theory/clifford_twisted_subspaces.py`) |
| `theorem35_d3_oa512_and_halving.json` | Canonical unique additive $\mathrm{OA}(512, 7, 4, 4)$ generator/parity-check matrices, mixed abelian $\mathrm{OA}(1024)$ collapse table, 89-cut exact integer/rational Farkas certificate proving $n_3(z) \le 4$ ($37465811679/8000000000 < 5$), and Split `(3,0)` `6,184`-orbit / `4+4` MITM slice counts | Check 27 (`src/theory/d3_oa512_halving_and_local_degree_theorem.py`) |
| `hpc_vast_1tb_campaign_summary.json` | Consolidated audit of the $\mathrm{AME}(7, 4)$ exact $\mathbb{Q}$ overlap theorem ($\Lambda_{\max}^2 \le 7/640$), 21 $\mathbb{Q}$ Pauli–Brauer bridge equations, all cloud MOSEK 11.2.9 SDP verdicts, and 5-mode `2x A40` GPU RRR v2 bounds | Check 26 (`src/sdp/ame74_overlap_and_hpc_summary.py`) |
| `theorem34_inductive_kkt_and_ame84_bounds.json` | 6 exact rational $\mathrm{LDL}^T$ 2-copy Copy-PPT dual certificates ($C_3 \le 1001/100 \dots C_7 \le 2270$, $\mathrm{AME}(8, 4)$ $t \le 8900$) & 1-copy `Z3` KKT bounds | Check 26 (`run_all_verifications.py`) |
| `theorem29_continuous_overlap_and_gauge_sdp.json` | Exact rational Farkas certificate proving $280|\langle\Phi|\psi\rangle|^2 + 126 W_1 + 45 W_2 + 10 W_3 + W_6 = 49/64$ ($\Lambda_{\max}^2 \le 7/2560$) | Check 22 |
| `theorem28_unconditional_724_and_ame74_partners.json` | Exhaustive 348-orbit `[[7, 0, 4]]_4` covering-defect distribution ($\max \dim \mathcal{B}_3(|\varphi_0\rangle)^\perp = 3$) and explicit non-cyclic $(\!(7, 2, 4)\!)_4$ code | Check 21 |
| `theorem33_complete_5orbit_77860_k6_and_nonclifford_gap.json` | Complete 5-orbit `[[5, 3, 2]]_4` classification, $0 / 77,860$ `[[6, 2, 3]]_4` $U(16)$ exclusion, and $3/256 < 7/256$ non-Clifford $O(64)$ separation | Check 25 |
| `theorem31_nonlinear_oa512_d4_exclusion.json` & `theorem32_u64_fourier_and_oa512_d3_pinning.json` | Exhaustive $5 \to 6 \to 7 \to 8$ C++ exclusion of $d_H \ge 4$ non-linear $\mathrm{OA}(512, 8, 4, 4)$ (pinning $d_H = 3$) and exact $\mathbb{Q}[i]$ $U(64)$ symplectic Fourier law | Check 24 |
| `theorem21b_complete_8coset_oa512.json` & `r6_1579_monomial_classes.json` | All $1,579$ canonical $(8, 64, \ge 5)_4$ monomial classes and complete exclusion of $2, 4, 8$-coset non-additive $\mathrm{OA}(512, 8, 4, 4)$ codes | Check 15 |
| `exact_rational_sdp_ame84.json`, `degree4_pauli_exact_cert.json`, `degree5_brauer_sdp_ame84.json`, `full_29d_clifford_4copy_sdp.json` | Exact rational primal/dual certificates across Terwilliger, 4-copy Pauli double-coset, 29D Clifford commutant, and 5th-order Walled-Brauer + Reflection SDP hierarchies | Checks 6, 8, 9, 14 |
| `theorem13_exact_3over256_and_oa1024_bh.json`, `exact_3over256_and_oa1024_bh_z3.json`, `sub_7over256_quantum_states_anatomy.json` | Exact integer witnesses for $|\psi_{32/35}\rangle$ ($\mathcal{L} = 3/256$), $|\psi_{34/35}\rangle$ ($\mathcal{L} = 15/256$), and full 64-bit integer Hessian rigidity | Checks 12, 13 |

---

## 2. Cloud HPC MOSEK 11.2.9 Certificates (`hpc_*.json`)

### 2.1 Sparse 3-Copy KKT + $T_3$-PPT + Venn + $(S_3)^n$ Brauer + Pauli + $\mathrm{SO}(6)$
- `hpc_3copy_n8_ame84_fast.json` — Main $n = 8$ $\mathrm{AME}(8, 4)$ (`1,304,317` vars, `15,654` PSD blocks): $t = 2560/7,\ 1200.0$ (`FEASIBLE`, `solsta.optimal`).
- `hpc_3copy_n8_ame84_hi.json` — Main $n = 8$ $\mathrm{AME}(8, 4)$ upper grid: $t = 3000.0,\ 8720.0$ (`FEASIBLE`, `solsta.optimal`).
- `hpc_3copy_n7_ame74_fast.json` & `hpc_3copy_n7_ame74_bounds.json` — $n = 7$ $\mathrm{AME}(7, 4)$ soundness grid ($t = 64.0$ `INFEASIBLE`; $t \in [640/7, 2195.2509]$ `FEASIBLE`).
- `hpc_3copy_c7_bound.json` — General $n = 7$ upper-bound check ($t = 2250, 2258, 2260.0691$).
- `hpc_3copy_n6_ame64_mod2psd.json` & `hpc_3copy_n6_ame64_nobox.json` — $n = 6$ $\mathrm{AME}(6, 4)$ soundness controls ($t = 64, 322$ `FEASIBLE`; $t = 579.4188, 580$ `INFEASIBLE` with explicit 2-copy PSD coupling).
- `hpc_3copy_c6_bound.json`, `hpc_3copy_c6_mod2psd_u350.json`, `hpc_3copy_c6_u2000.json` — General $n = 6$ $C_6^{(3)}$ clique-cap ablation benchmarks (`max_ppt_uvars = 350` vs. `2000`).
- `hpc_3copy_local_benchmarks.json` — Local scaling benchmarks ($n = 3, 4, 5$).

### 2.2 State Polynomial Optimization (`SPO`) & Full-Algebra `Super-SPO`
- `hpc_super_spo_815_level3_w567.json` — Main $(\!(8, 1, 5)\!)_4$ full-algebra Level-3+ Super-SPO (`555,844` vars, $w_c = 5, 6, 7$ + Split-L2 + PT4 + $\mathrm{SO}(6)$ + Reflection; `FEASIBLE`).
- `hpc_super_spo_815_l2_pt4_so6.json` — Stage-1 $(\!(8, 1, 5)\!)_4$ coupled L2 Split + PT4 + $\mathrm{SO}(6)$ + Reflection (`FEASIBLE`, $\lambda^* = -2.47 \times 10^{-12}$).
- `hpc_super_spo_744_level3_full.json` — Full-algebra $(\!(7, 4, 4)\!)_4$ Level-3+ Super-SPO (`151,007` vars, `1,980` PSD blocks, all weights $w_c = 4\dots 7$; `FEASIBLE`, $\lambda^* = +3.08 \times 10^{-11}$).
- `hpc_spo_744_level3_20261130T081018Z.json` — Centralizer-localized cubic SPO on $(\!(7, 4, 4)\!)_4$ (`91,296` vars; `FEASIBLE`, $\lambda^* = +7.22 \times 10^{-14}$).
- `hpc_spo_744_level2_coupled.json` — Level-2 Split-SPO + Non-Aligned + $\mathrm{SO}(6)$ on $(\!(7, 4, 4)\!)_4$ (`mosek_acc`; `FEASIBLE`).
- `hpc_super_spo_543_soundness.json` & `hpc_super_spo_614_soundness.json` — Soundness controls on the Hexacode $(\!(5, 4, 3)\!)_4$ (`capped = 0`, $\lambda^* = -1.82 \times 10^{-13}$) and $\mathrm{AME}(6, 4)$ ($\lambda^* = +5.97 \times 10^{-13}$).

---

## 3. Common JSON Schema Notes

- **Exact rational certificates:** Include `"verified_exact_q": true` or `"z3_strict_unsat..."` flags alongside string-encoded `"p/q"` arrays (`"farkas_y"`, `"ldlt_d"`, `"dual_y"`, etc.).
- **MOSEK HPC certificates:** Include problem dimensions (`"stats": {"n_vars", "n_eq", "n_ineq", "n_psd_blocks", "max_psd_dim", "psd_tri_rows", "nnz_total"}`), solver status (`"status": "solsta.optimal"`), dual objective (`"dobj"` / `"lam_opt"` / `"lam_min_eig"`), timing (`"build_s"`, `"solve_s"` / `"wall_s"`), and peak resident memory (`"peak_rss_mb"`).
