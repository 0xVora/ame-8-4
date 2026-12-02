# On the Existence of $\mathrm{AME}(8, 4)$ Pure Quantum States and $(\!(8, 1, 5)\!)_4$ Quantum MDS Codes

**Algebraic Obstructions, Certified Rational Semidefinite Programming Bounds, Symbolic Almost-4-Unitary Constructions, and Cloud-Scale SDP Feasibility Barriers**

[![DOI](https://zenodo.org/badge/github/1474783001.svg)](https://doi.org/10.5281/zenodo.24709491)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v1.2.0](https://img.shields.io/badge/Release-v1.2.0-brightgreen.svg)](https://github.com/0xVora/ame-8-4/releases/tag/v1.2.0)
[![Exact Verification: 33/33 PASS](https://img.shields.io/badge/Exact%20Verification-33%2F33%20PASS-success.svg)](REPRODUCIBILITY.md)
[![Problem: IQOQI #35](https://img.shields.io/badge/IQOQI-Open%20Quantum%20Problem%20%2335-informational.svg)](REPORT.md)
[![Citation: CFF 1.2.0](https://img.shields.io/badge/Citation-CFF%201.2.0-lightgrey.svg)](CITATION.cff)

---

## Abstract & Open-Problem Status

This open-research repository accompanies our systematic investigation of **IQOQI Open Quantum Problem #35**: the existence of an Absolutely Maximally Entangled pure state of eight four-level systems, $|\psi\rangle \in (\mathbb{C}^4)^{\otimes 8}$, equivalently a 4-unitary $256 \times 256$ tensor, a pure $(\!(8, 1, 5)\!)_4$ quantum MDS code, or a four-dimensional pure $(\!(7, 4, 4)\!)_4$ subspace in $(\mathbb{C}^4)^{\otimes 7}$.

> **Open-Problem Status:** The general continuous existence of $\mathrm{AME}(8, 4)$ in $(\mathbb{C}^4)^{\otimes 8}$ remains **open**.
> - **Unconditional Exact Results (`33/33` zero-floating-point checks):** Every theorem in **Theorems 1–41** plus the universal continuous $\mathrm{AME}(7, 4)$ overlap theorem ($\Lambda_{\max}^2 \le \frac{7}{640}$) is independently verified over $\mathbb{Z}$, $\mathbb{Z}[i]$, $\mathbb{Q}$, $\mathbb{Q}[i]$, $\mathbb{Q}(\zeta_7, \sqrt{2})$, $\mathbb{Q}(\zeta_{24}, \sqrt{5})$, $\mathbb{F}_q$, and `Z3` with zero floating-point tolerance.
> - **Cloud-Scale Feasibility Barriers (`1.36 TiB RAM + MOSEK 11.2.9 + 2x NVIDIA A40`):** Full 8-site 3-copy KKT–PPT + Venn/Brauer/$\mathrm{SO}(6)$ SDPs (`1,304,317` variables, `15,654` PSD blocks) and full-algebra Artin–Wedderburn Level-3+ State Polynomial Optimization (`555,844` variables on $(\!(8, 1, 5)\!)_4$; `151,007` variables on $(\!(7, 4, 4)\!)_4$) all remain **`FEASIBLE`**, and 5-mode multi-GPU Tensor Core RRR v2 searches find no $\mathcal{L} = 0$ solution. We publish all 105 certificates transparently to document the exact boundary of current SDP and non-convex search methods.

### Documentation Map

| Document | Contents |
| :--- | :--- |
| **[`REPORT.md`](REPORT.md)** | Full technical research report: exact theorems, cloud MOSEK 11.2.9 & 2x A40 campaign analysis, and open directions |
| **[`THEOREMS.md`](THEOREMS.md)** | Formal mathematical definitions, statements of **Theorems 1–41**, constructive Pareto tables, and HPC benchmark table |
| **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)** | Artifact evaluation & zero-trust verification guide (Tier 1 exact local suite, Tier 2 instant audit, Tier 3 cloud reproduction) |
| **[`certificates/README.md`](certificates/README.md)** | Complete manifest and JSON schema guide for all 105 exact rational, cyclotomic, orbit, and MOSEK certificates |
| **[`hpc/README.md`](hpc/README.md)** & **[`hpc/README_HPC_SPEC.md`](hpc/README_HPC_SPEC.md)** | Cloud-scale MOSEK `Super-SPO`, C++17 sparse 3-copy KKT–PPT, and multi-GPU Tensor Core RRR v2 production engines |

---

## Summary of Main Results

### I. Continuous Product-State Overlap & Inductive KKT–PPT Hierarchies (Theorems 6, 10–11, 17–18, 20, 29, 34)
- **Universal Continuous Overlap & GME Bounds (Theorem 29A & $\mathrm{AME}(7, 4)$ Bound):** Every pure $\mathrm{AME}(8, 4)$ state $|\psi\rangle \in (\mathbb{C}^4)^{\otimes 8}$ and pure $\mathrm{AME}(7, 4)$ state $|\psi_7\rangle \in (\mathbb{C}^4)^{\otimes 7}$ satisfy exact nonnegative rational shell identities for every unit product state $|\Phi\rangle$:
  $$280|\langle\Phi|\psi\rangle|^2 + 126 W_1 + 45 W_2 + 10 W_3 + W_6 = \frac{49}{64} \implies \Lambda_{\max}^2(|\psi\rangle) \le \frac{7}{2,560}, \quad E_G(|\psi\rangle) \ge \frac{2,553}{2,560},$$
  $$70|\langle\Phi|\psi_7\rangle|^2 + 36 W_1 + 15 W_2 + 4 W_3 + W_6 = \frac{49}{64} \implies \Lambda_{\max}^2(|\psi_7\rangle) \le \frac{7}{640}, \quad E_G(|\psi_7\rangle) \ge \frac{633}{640}.$$
- **Inductive Global-Maximum KKT + Copy-PPT Rational Bootstrap (Theorems 34A–C):** Exact rational $\mathrm{LDL}^T$ dual certificates improve upon Qi–Zhang–Ni ($4^{n-1}$) for every $n \ge 3$ ($C_3 \le \frac{1001}{100}$, $C_4 \le \frac{79}{2}$, $C_5 \le 147$, $C_6 \le 581$, $C_7 \le 2,270$) and confine every continuous $\mathrm{AME}(8, 4)$ state to
  $$\frac{1}{8,900} \le \Lambda_{\max}^2(|\psi\rangle) \le \frac{7}{2,560} \qquad \left(t = \Lambda_{\max}^{-2} \in \left[\frac{2,560}{7},\, 8,900\right]\right).$$
- **Global-Twirled & Non-Central Specht Hierarchies (Theorems 6, 10–11, 17–18, 20, 40):** Exact rational RREF pins `21 / 24` cubic LU invariants over $\mathbb{Q}$, refutes $U_{4, 8}$ Cauchy-MDS analytic continuation at order $k = 5$, proves strictly positive Stabilizer Rényi-2 Magic $M_2(|\psi\rangle) > 0$ with $5\times$-sharpened $\mathrm{SU}(4)^8$-adapted weight-5 Pauli overlap $\ge \frac{1}{10,125}$, and certifies feasibility up through coupled non-central 5-copy Young-Seminormal Specht blocks (`up to 36x36`) + 6-copy 26D hook ideals (`3,093` vars, `378` PSD blocks).

### II. Partner Algebras, Covering Defects & Non-Clifford Exclusions (Theorems 22–23, 25–26, 28, 30, 32–33, 39, 41)
- **Complete $348$-Orbit `[[7, 0, 4]]_4` Covering-Defect & First-Order Zariski Rigidity Theorems (Theorems 26, 28, 39):** Classifies all $32,646$ `[[7, 0, 4]]_4` extensions ($\max \dim \mathcal{B}_3(|\varphi_0\rangle)^\perp = 3$) and proves across all $21$ boundary states that first-order preservation of $\dim \ker Q_{\mathrm{sum}} \ge 3$ annihilates **all $1,121 / 1,121$ non-gauge Zariski tangent directions**, excluding an open tubular neighborhood of the entire stabilizer $\mathrm{AME}(7, 4)$ locus (while all $45$ $d_H = 4$ $\mathrm{OA}(128, 7, 4, 3)$ codes define continuous $U(1)^{128}$ non-Clifford $\mathrm{AME}(7, 4)$ tori capped at 8th-site fiber rank $128 < 256$).
- **Complete $5$-Orbit `[[5, 3, 2]]_4`, $77,860$-Code `[[6, 2, 3]]_4` Exclusion & $U(64)$ Morse–Bott Rigidity (Theorems 22B, 23, 32–33, 41):** Proves **$0 / 77,860$** canonical `[[6, 2, 3]]_4` codes extend to $\mathrm{AME}(8, 4)$ under any continuous $U(16)$, proves that the 3-ququart symplectic-Fourier bistochastic LP hits $256\mathcal{L}_{\mathrm{LP}} = 0$ on all $5$ `[[5, 3, 2]]_4` orbits, and proves that the non-Clifford dyadic minima at $256\mathcal{L}(U_*) = 3$ on Orbits 1 and 4 are strict Morse–Bott local minima on $U(64)$ (`neg = 0`, transverse spectral gap $\lambda_{\min}^+ = \frac{1}{2}$).

### III. Classical, Non-Linear $\mathrm{OA}(512, 8, 4, 4)$, Clifford-Twisted & Blichfeldt Primitive $\mathrm{SU}(4)$ Obstructions (Theorems 1–3, 5, 7–9, 14A, 21, 24, 27, 31, 35–38)
- Excludes support-$\le 256$ phase-weighted states ($N_6 = -84$), all $4^8 = 65,536$ mixed order-16 NEB / $K = 1$ CWS codes, punctured $[\![8, 1, 4]\!]_4$ and $[\![8, 2, 4]\!]_4$ superpositions, all $1, 2, 4, 8$-coset codes across all $1,579$ monomial classes of $(8, 64, \ge 5)_4$, and all group-linear subgroups of $\mathbb{Z}_4^a \times (\mathbb{Z}_2^2)^{8-a}$.
- Combines the Gijswijt–Schrijver–Tanaka Terwilliger SDP ($d_H \ge 3$) with an exhaustive $5 \to 6 \to 7 \to 8$ C++ classification ($19 \to 24 \to 45 \to 0$ for $d_H \ge 4$) to prove unconditionally that **every hypothetical non-linear $\mathrm{OA}(512, 8, 4, 4)$ must satisfy $d_H(C) = 3$**.
- **Phase-1 & Phase-2 Obstructions (Theorems 35–38):** Proves uniqueness and non-extendability of additive $\mathrm{OA}(512, 7, 4, 4)$, `1,579 / 1,579 UNSAT` arbitrary 512-subset halving exclusion across all coordinate-wise abelian $\mathrm{OA}(1024, 8, 4, 4)$ codes, exact Farkas degree bound $n_3(z) \le 4$, standalone satisfiability of the 62-word $\{c_0, c_1\} \cup W_2$ core ($\max n_3 \le 3$) with $8/10$ $T_f$ Fréchet polytope refutations over $\mathbb{Q}$ (Theorem 37), and zero-floating-point cyclotomic Hermitian $\mathrm{LDL}^\dagger$ / representation-duality exclusion of pure $\mathrm{AME}(8, 4)$ and mixed $(\!(8, K, 5)\!)_4$ states across all **43 Clifford-twisted symmetry groups** (Theorem 36), Blichfeldt primitive $\mathrm{SU}(4)$ groups ($\mathrm{Sp}(4, 3)$ rank $\le 86$, pure diagonal $2.A_7$ rank $\le 226$, covariant $2.A_7$, $\mathrm{Lift}(A_5)$, $\mathrm{Real}(A_5)$, $\mathrm{SL}(2, 7)$, $E_6 \otimes E_8$, $E_7 \otimes E_8$, $E_8 \otimes E_8$), and non-Clifford $\mathcal{C}_3$/Dita-Hadamard twists (Theorem 38).

### IV. Symbolic Almost-4-Unitary Pure States & Hessian Rigidity (Theorems 12–16, 19)
- Constructs exact $\mathbb{Z}$-verified $\pm 1$ 512-ket states: $|\psi_{32/35}\rangle$ (**32 / 35** exact 4-unitary cuts, $\mathcal{L} = \frac{3}{256}$, proven global minimum over all $675$ additive 512-supports and strict Morse–Bott local minimum in $(\mathbb{C}^4)^{\otimes 8}$ via exact integer diagonalization of the $131,072 \times 131,072$ real Hessian) and $|\psi_{34/35}\rangle$ (**34 / 35** exact 4-unitary cuts, $\mathcal{L} = \frac{15}{256}$).

### V. Cloud HPC Feasibility Barriers (`1.36 TiB RAM + MOSEK 11.2.9 + 2x NVIDIA A40`)
Full breakdown in [`REPORT.md`](REPORT.md) and [`certificates/hpc_vast_1tb_campaign_summary.json`](certificates/hpc_vast_1tb_campaign_summary.json):

| Benchmark Track | Scale | Verdict | Key Certificate |
| :--- | :---: | :---: | :--- |
| **`n = 8` $\mathrm{AME}(8, 4)$ 3-Copy KKT–PPT + Venn/Brauer/$\mathrm{SO}(6)$** | `1,304,317` vars / `15,654` PSD blocks (`406.5 GB` RAM) | **`FEASIBLE`** across $t \in \{\frac{2560}{7}, 1200, 3000, 8720\}$ ($\lambda^* \approx -6.2 \times 10^{-13}$) | [`hpc_3copy_n8_ame84_fast.json`](certificates/hpc_3copy_n8_ame84_fast.json), [`hpc_3copy_n8_ame84_hi.json`](certificates/hpc_3copy_n8_ame84_hi.json) |
| **$(\!(7, 4, 4)\!)_4$ Full-Algebra Level-3+ Super-SPO** | `151,007` vars / `1,980` PSD blocks (`w_c = 4..7`) | **`FEASIBLE`** ($\lambda^* = +3.08 \times 10^{-11}$; `SO(6)+PT4` extension with `6,320` blocks recovers monotonically toward $0$) | [`hpc_super_spo_744_level3_full.json`](certificates/hpc_super_spo_744_level3_full.json) |
| **$(\!(8, 1, 5)\!)_4$ Full-Algebra Level-3+ Super-SPO (`w567`)** | `555,844` vars + Split-L2 + PT4 + $\mathrm{SO}(6)$ + Refl | **`FEASIBLE`** ($\lambda^* = -2.30 \times 10^{-8}$; `543_4` and `614_4` controls pass at $10^{-13}$) | [`hpc_super_spo_815_level3_w567.json`](certificates/hpc_super_spo_815_level3_w567.json) |
| **`2x A40` Multi-GPU Polar Express RRR v2 (5 Modes)** | `complex`, `k5_orb4`, `k5_orb1`, `tn_u16`, `block_sparse` | No $\mathcal{L} = 0$ solution; `complex` floor `3.0048/256`; `k5_orb4` exact `5/256` (`32/35` flat cuts) | [`hpc_vast_1tb_campaign_summary.json`](certificates/hpc_vast_1tb_campaign_summary.json) |

---

## Quickstart: Reproducible Verification

```bash
git clone https://github.com/0xVora/ame-8-4.git
cd ame-8-4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Instant audit of exact AME(7,4) overlap bound, 21 Q Pauli-Brauer eqs & HPC certificates (< 0.1 s):
PYTHONPATH=. python src/sdp/ame74_overlap_and_hpc_summary.py

# 2. Full zero-floating-point master verification suite (33/33 exact suites, ~6–9 min):
python run_all_verifications.py
```

For full artifact evaluation instructions, C++17 rebuild commands, and cloud MOSEK/GPU deployment, see **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**.

---

## Repository Structure

```text
.
├── README.md                   # Research overview, main results, and quickstart
├── REPORT.md                   # Technical report & cloud HPC campaign analysis
├── THEOREMS.md                 # Formal mathematical statements (Theorems 1–41) & Pareto tables
├── REPRODUCIBILITY.md          # Tiered artifact evaluation & reproduction guide
├── CITATION.cff                # Machine-readable CFF 1.2.0 citation metadata
├── run_all_verifications.py    # Master exact verification suite (33/33 checks over Z, Z[i], Q, cyclotomic, F_q, Z3)
├── certificates/               # 105 exact rational/cyclotomic LDL^T/Z3 certs, orbit tables & HPC MOSEK certs
│   └── README.md               # Certificate manifest & JSON schema guide
├── src/
│   ├── theory/                 # Algebraic, symplectic, partner-holonomy, and coding-theoretic proofs
│   ├── sdp/                    # Terwilliger, Walled-Brauer, Clifford, Schrijver, KKT-PPT & HPC audit modules
│   ├── search/                 # Riemannian, Grassmannian, LogDet, and coset/circuit optimization modules
│   ├── cpp/                    # C++17 sparse 3-copy Mackey builder & polar-projection kernels
│   └── verify/                 # Symbolic (SymPy) and numerical multi-unitarity verifiers
└── hpc/                        # Cloud-scale Super-SPO, fast sparse 3-copy KKT SDP, Tensor Core RRR v2 & deploy kit
```

---

## Selected References

1. E. M. Rains, *Quantum shadow enumerators*, IEEE Trans. Inf. Theory **45**, 2361–2366 (1999), `arXiv:quant-ph/9611001`.
2. A. J. Scott, *Multipartite entanglement, quantum-error-correcting codes, and entangling power of quantum evolutions*, Phys. Rev. A **69**, 052330 (2004), `arXiv:quant-ph/0310137`.
3. D. Gijswijt, A. Schrijver, and H. Tanaka, *New upper bounds for nonbinary codes based on the Terwilliger algebra and semidefinite programming*, J. Comb. Theory Ser. A **113**, 1719–1731 (2006).
4. F. Huber, O. Gühne, and J. Siewert, *Absolutely maximally entangled states of seven qubits do not exist*, Phys. Rev. Lett. **118**, 200502 (2017), `arXiv:1608.06228`.
5. L. Qi, G. Zhang, and G. Ni, *How entangled can a multi-party system possibly be?*, Phys. Lett. A **382**, 1465–1471 (2018), `arXiv:1708.05793`.
6. S. A. Rather, A. Burchardt, W. Bruzda, G. Rajchel-Mieldzioć, A. Lakshminarayan, and K. Życzkowski, *Thirty-six entangled officers of Euler: Quantum solution to a classically impossible problem*, Phys. Rev. Lett. **128**, 080507 (2022), `arXiv:2104.05122`.
7. S. Ball, E. Moreno, and R. Simoens, *Stabiliser codes over fields of even order*, IEEE Trans. Inf. Theory **71**, 3707–3718 (2025), `arXiv:2401.06618`.
8. G. Anglès Munné, A. Nemec, and F. Huber, *SDP bounds on quantum codes*, `arXiv:2408.10323` (2024).

---

## Citation

If you use these proofs, exact rational certificates, HPC benchmarks, or code in your research, please cite this release via Zenodo (also available through GitHub's *"Cite this repository"* button via [`CITATION.cff`](CITATION.cff)):

- **Concept DOI (all versions, resolves to latest `v1.2.0`):** [`10.5281/zenodo.24709491`](https://doi.org/10.5281/zenodo.24709491)
- **`v1.2.0` Version DOI:** [`10.5281/zenodo.24740595`](https://doi.org/10.5281/zenodo.24740595)
- **Archived `v1.1.0` / `v1.0.0` Version DOIs:** [`10.5281/zenodo.24716195`](https://doi.org/10.5281/zenodo.24716195) (`v1.1.0`), [`10.5281/zenodo.24709492`](https://doi.org/10.5281/zenodo.24709492) (`v1.0.0`)

```bibtex
@software{ame84_investigation_2026,
  author       = {0xVora},
  title        = {On the Existence of {AME}(8, 4) Pure Quantum States and ((8, 1, 5))\_4 Quantum {MDS} Codes: Algebraic Obstructions, Certified {SDP} Bounds, and Cloud-Scale Feasibility Barriers},
  version      = {1.2.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24709491},
  url          = {https://doi.org/10.5281/zenodo.24709491},
  license      = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
