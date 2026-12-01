# Mathematical Supplement: Definitions, Theorem Statements, and Constructive Bounds

This document provides the mathematical definitions, theorem statements (**Theorems 1–36**), proof summaries, and constructive Pareto tables verified by `run_all_verifications.py`.

---

## 1. Preliminaries and Equivalence Formulations

Let $\mathcal{H} = (\mathbb{C}^4)^{\otimes 8} \cong \mathbb{C}^{65,536}$. A unit vector $|\psi\rangle \in \mathcal{H}$ is an **Absolutely Maximally Entangled state** $\mathrm{AME}(8, 4)$ if and only if any of the following equivalent conditions holds:

1. **Uniform 4-body marginals:** For every subset $A \subset \{0, \dots, 7\}$ with $|A| = 4$, the reduced density operator satisfies $\rho_A := \operatorname{Tr}_{A^c}(|\psi\rangle\langle\psi|) = \frac{1}{256} I_{256}$.
2. **4-unitarity:** Across all $\frac{1}{2}\binom{8}{4} = 35$ bipartitions $A \sqcup A^c = \{0, \dots, 7\}$ ($|A| = 4$), the $256 \times 256$ reshaping $M_A(|\psi\rangle)$ satisfies $16 M_A(|\psi\rangle) \in U(256)$.
3. **Pure $(\!(8, 1, 5)\!)_4$ quantum MDS code:** $\langle\psi| E |\psi\rangle = 0$ for every non-identity tensor-product operator $E$ of ququart weight $1 \le \operatorname{wt}_4(E) \le 4$.
4. **Pure $(\!(7, 4, 4)\!)_4$ quantum MDS code:** Expanding $|\psi\rangle = \frac{1}{2} \sum_{j=0}^3 |\chi_j\rangle \otimes |j\rangle$ yields an orthonormal 4-frame $\{|\chi_0\rangle, \dots, |\chi_3\rangle\} \subset (\mathbb{C}^4)^{\otimes 7}$ whose projector $P = \sum_{j=0}^3 |\chi_j\rangle\langle\chi_j|$ satisfies $P E P = \frac{1}{4}\operatorname{Tr}(E) P$ for all 7-ququart operators of weight $\le 3$, and whose individual vectors $|\chi_j\rangle$ are pure $\mathrm{AME}(7, 4)$ states.

For any unit vector $|\psi\rangle \in (\mathbb{C}^4)^{\otimes n}$, its maximum squared product-state overlap and Geometric Measure of Entanglement are
$$\Lambda_{\max}^2(|\psi\rangle) := \max_{|\Phi\rangle = \bigotimes_{r=0}^{n-1} |\phi_r\rangle \in (\mathbb{C}P^3)^n} |\langle\Phi|\psi\rangle|^2, \qquad t(|\psi\rangle) := \Lambda_{\max}^{-2}(|\psi\rangle), \qquad E_G(|\psi\rangle) := 1 - \Lambda_{\max}^2(|\psi\rangle).$$
For quantifying proximity to $\mathrm{AME}(8, 4)$ on $(\mathbb{C}^4)^{\otimes 8}$, we define the 35-cut purity excess functional
$$\mathcal{L}(|\psi\rangle) := \sum_{c=1}^{35} \left(\operatorname{Tr}(\rho_{A_c}^2) - \frac{1}{256}\right) \ge 0, \qquad \mathcal{L}(|\psi\rangle) = 0 \iff |\psi\rangle \in \mathrm{AME}(8, 4).$$

---

## 2. Continuous Overlap Bounds and Semidefinite Hierarchies

### Theorem 29A & 29B (Universal Continuous Product-State Overlap Identity & 2-Copy PPT Threshold)
*Modules:* `src/sdp/gauge_fixed_ame84_overlap_theorem.py`, `src/sdp/gauge_fixed_2copy_ame_sdp.py`  
*Certificate:* `certificates/theorem29_continuous_overlap_and_gauge_sdp.json`

Let $|\psi\rangle \in (\mathbb{C}^4)^{\otimes 8}$ be any pure $\mathrm{AME}(8, 4)$ state and let $|\Phi\rangle \in (\mathbb{C}P^3)^8$ be any unit product state. Denoting by $W_k(\Phi)$ ($0 \le k \le 8$) the squared norm of $|\psi\rangle$ in Hamming shell $k$ relative to a local orthonormal frame adapted to $|\Phi\rangle$, the five shell-marginal equations of $\rho_A = \frac{1}{256}I_{256}$ combine with Farkas multipliers $y = (0, 0, 1, -3, 6)$ to give the exact nonnegative combination
$$280|\langle\Phi|\psi\rangle|^2 + 126 W_1(\Phi) + 45 W_2(\Phi) + 10 W_3(\Phi) + W_6(\Phi) = \frac{49}{64}.$$
In particular, every continuous pure $\mathrm{AME}(8, 4)$ state satisfies
$$\Lambda_{\max}^2(|\psi\rangle) \le \frac{7}{2,560} = 0.002734375 < \frac{1}{256}, \qquad E_G(|\psi\rangle) \ge \frac{2,553}{2,560} = 0.997265625.$$
Under arbitrary single-ket gauge fixing ($|\langle 0^{\otimes 8}|\psi\rangle|^2 = 1/t$ without global-maximum optimality), the $606$-variable $S_8 \ltimes U(3)^8$ 2-copy Schur-Weyl + Copy-2-PPT SDP exhibits its exact feasibility transition at $t^* = \frac{2,560}{7}$.

### Theorems 34A, 34B & 34C (Inductive Global-Maximum KKT + Copy-PPT Rational Bootstrap & 3-Copy Separation)
*Modules:* `src/sdp/inductive_kkt_entanglement_and_ame84_bounds.py`, `src/sdp/kkt_2copy_bootstrap_sdp.py`, `src/sdp/kkt_3copy_bosonic_sdp.py`, `src/sdp/coupled_4site_slice_3copy_ame84.py`  
*Certificate:* `certificates/theorem34_inductive_kkt_and_ame84_bounds.json`

Choosing $|\Phi_*\rangle = |0\rangle^{\otimes n}$ by local $U(4)^n$ gauge freedom to achieve the global maximum $\Lambda_{\max}^2(|\psi\rangle) = 1/t$ imposes without loss of generality:
1. **First-order stationarity:** $W_1(|0^{\otimes n}\rangle) = 0$ (all $3n$ weight-1 amplitudes vanish identically).
2. **Second-order Hessian bound:** The weight-2 symmetric tensor satisfies $\sigma_{\max}(M_2) \le t^{-1/2}$, implying $W_2 \le 12/t$ and 2-copy Frobenius constraints.
3. **Recursive $m$-site contractions:** For every $S \subset \{0, \dots, n-1\}$ with $|S| = m < n$, the conditional unnormalized state $\langle 0_{S^c}|\psi\rangle \in (\mathbb{C}^4)^{\otimes m}$ has maximum product overlap $\le 1/t$, hence $\operatorname{Tr}_{S^c} R^{(0)} \le C_m / t$, where $C_m := \sup_{|\varphi\rangle \in (\mathbb{C}^4)^{\otimes m}} \Lambda_{\max}^{-2}(|\varphi\rangle)$.

- **Theorem 34A (1-Copy Shell KKT Hierarchy over $\mathbb{Q}$):** Exact rational LP bounds yield $C_3 \le 13$, $C_4 \le 51$, $C_5 \le \frac{407}{2}$, $C_6 \le \frac{8137}{10}$, $C_7 \le \frac{16273}{5}$, $C_8 \le \frac{455639}{35}$, and $t(|\psi\rangle) \le \frac{89344}{7} \approx 12,763.43$ for $\mathrm{AME}(8, 4)$, strictly improving upon $4^{n-1}$ (Qi–Zhang–Ni, 2018) for every $n \ge 3$.
- **Theorem 34B (Exact Rational 2-Copy Copy-PPT $\mathrm{LDL}^T$ Certificates):** Formulating the $S_n \ltimes U(3)^n$ Schur-Weyl primal and Copy-2-PPT blocks over $\mathbb{Q}$ via integer spin ladders $(|01\rangle - |10\rangle)^{\otimes p} \otimes |0\rangle^{\otimes 2S}$ and integer singlet congruence $\{|00\rangle, \sum_{a=1}^3 |aa\rangle\}$ yields six zero-floating-point rational $\mathrm{LDL}^T$ dual certificates:
  $$C_3 \le \frac{1001}{100},\quad C_4 \le \frac{79}{2},\quad C_5 \le 147,\quad C_6 \le 581,\quad C_7 \le 2,270, \quad \text{and for } \mathrm{AME}(8, 4): \quad t(|\psi\rangle) \le 8,900$$
  (numerical 2-copy optima: $10.000,\ 39.467,\ 146.131,\ 579.419,\ 2260.069$, and $t_{\max} \approx 8,701.6$). Combined with Theorem 29A, every continuous pure $\mathrm{AME}(8, 4)$ state satisfies $\frac{1}{8,900} \le \Lambda_{\max}^2(|\psi\rangle) \le \frac{7}{2,560}$.
- **Theorem 34C (3-Copy Bosonic $T_3$-PPT Separation):** On $(\mathbb{C}^4)^{\otimes 3}$, reducing the $7,140$ 3-copy multisets to $188$ bosonic invariants across $66$ primal and $74$ $T_3$-Copy-PPT highest-weight $\mathfrak{gl}_3$ blocks refutes $t_3 = 10.00$ ($\lambda^* = +3.34\times 10^{-4}$) and $t_3 = 9.90$ ($\lambda^* = +3.75\times 10^{-6}$), establishing strict separation below 2-copy. Coupling all 4-site conditional 3-copy slices $|\tilde{\phi}_A\rangle = 16\langle 0_{A^c}|\psi\rangle \in (\mathbb{C}^4)^{\otimes 4}$ ($1,312$ bosonic variables) to the 8-site 2-copy $\mathrm{AME}(8, 4)$ SDP remains feasible across $[2560/7, 8700]$, demonstrating that full 8-site simultaneous 3-copy correlations ($\sim 620,000$ bosonic variables) are required for further tightening.

### Theorems 6, 10–11, 17–18 & 20 (Global-Twirled Terwilliger, Walled-Brauer, and 29D Clifford Hierarchies)
*Modules:* `src/sdp/symplectic_terwilliger_sdp.py`, `src/sdp/coupled_pauli_brauer_sdp.py`, `src/sdp/degree5_brauer_sdp.py`, `src/sdp/full_29d_clifford_4copy_commutant_sdp.py`, `src/theory/cauchy_mds_analytic_continuation.py`  
*Certificates:* `certificates/exact_rational_sdp_ame84.json`, `certificates/degree4_pauli_exact_cert.json`, `certificates/degree5_brauer_sdp_ame84.json`, `certificates/full_29d_clifford_4copy_sdp.json`

- **Theorem 6:** Enforcing all $1,287$ $(S_3 \times S_3)$ cubic local-unitary identities on the 3-copy Pauli–Brauer bridge pins $21$ of the $24$ degree-3 LU invariants of any $\mathrm{AME}(8, 4)$ state over $\mathbb{Q}$.
- **Theorems 10 & 11:** Formal analytic continuation of the uniform-matroid $U_{4, 8}$ Cauchy-MDS moments from prime powers $D \ge 7$ down to $D = 4$ satisfies all moments of order $k \le 4$, but fails positivity on $17$ of $40$ rank-5 antisymmetric $P_{(1^5)}$ projectors at order $k = 5$.
- **Theorems 17, 18 & 20:** Across the $\mathrm{Sp}(4, 2) \wr S_8$ Terwilliger algebra ($190$ blocks), 4-copy Pauli double-coset symplectic Fourier equations ($444/543$ general, $540/543$ abelian stabilizer), 4-copy $29$-dimensional $\mathrm{Cl}_2$ central-projector algebra ($3,003$ projectors), and 5th-order $7,915$-variable Walled-Brauer + reflection hierarchy (which refutes $\mathrm{AME}(8, 3)$ over $\mathbb{Q}$ with dual value $-47/419904$), exact rational primal certificates confirm feasibility of $\mathrm{AME}(8, 4)$ under global twirling.

---

## 3. Partner Algebras, Covering Defects, and Stabilizer/Non-Clifford Exclusions

### Theorems 22A, 25A–B & 30A–B (Partner Operator Algebras and Holonomy)
*Modules:* `src/theory/partner_algebra_and_clifford_ame84_proof.py`, `src/theory/continuous_partner_stabilizer_and_compression_theorem.py`, `src/theory/overlapping_partner_holonomy_and_k5_decomposition.py`

For any pure $\mathrm{AME}(2m, 4)$ state $|\psi\rangle$ ($m \in \{3, 4\}$), every subset $F$ of size $m+1$, and $r \in F$ with $A = F \setminus \{r\}$ ($|A| = m$), define $C_\alpha^{(r \to A)} := 4 \operatorname{Tr}_r\big((E_\alpha^{(r)} \otimes I_A)\Pi_F\big)$, where $\Pi_F = 4^{m-1}\rho_F$ is the rank-$4^{m-1}$ code projector on $F$. Then:
1. $\Phi_{r \to A} : E_\alpha \mapsto C_\alpha^{(r \to A)}$ is an unital $^*$-anti-homomorphism $M_4(\mathbb{C})^{\mathrm{op}} \hookrightarrow M_{4^m}(\mathbb{C})_A$ satisfying $(C_\alpha^{(r \to A)} \otimes I_{A^c})|\psi\rangle = (E_\alpha^{(r)} \otimes I_{\{r\}^c})|\psi\rangle$.
2. For any fixed $A$ of size $m$ and its $m$ external sites $A^c = \{r_0, \dots, r_{m-1}\}$, the images commute pairwise across distinct $r_s \ne r_t$ and generate the full matrix algebra $\bigotimes_{t=0}^{m-1} \Phi_{r_t \to A}(M_4(\mathbb{C})^{\mathrm{op}}) \cong M_{4^m}(\mathbb{C})_A$.
3. Across overlapping subsets $A, A'$ with $r \notin A \cup A'$, the holonomy operator $P_\alpha = C_\alpha^{(r \to A)} C_\alpha^{(r \to A')}$ acts as the identity on $\operatorname{Im}(\Pi_{A \cup A'})$, and the weight-$(m, m+1)$ squared norms on $\Pi_{m+1}$ split identically as $4 + 12 = 16$ ($m = 3$) and $20 + 44 = 64$ ($m = 4$).

### Theorems 26A–B & 28A–C (Non-Cyclic $(\!(7, 2, 4)\!)_4$ Codes and Complete `[[7, 0, 4]]_4` Covering-Defect Theorem)
*Modules:* `src/theory/ame74_covering_radius_and_cyclic_724_nogo.py`, `src/theory/unconditional_724_and_ame74_partner_theorem.py`, `src/theory/prove_724_unconditional.cpp`  
*Certificate:* `certificates/theorem28_unconditional_724_and_ame74_partners.json`

1. **Theorem 26A & 26B:** A pure $(\!(7, 4, 4)\!)_4$ subspace requires $M_4(P) = 0$. The circulant $\mathbb{F}_4$-graph $\mathrm{AME}(7, 4)$ state has weight-3 Pauli ball dimension $\dim \mathcal{B}_3(|\varphi_0\rangle) = 16,384 = 4^7$ (zero orthogonal partners), and $0$ of the $5,917$ $\mathbb{Z}_7$-cyclic candidate subspaces yield a pure $(\!(7, 2, 4)\!)_4$ stabilizer code.
2. **Theorem 28A:** Explicit non-cyclic pure $(\!(7, 2, 4)\!)_4$ symplectic stabilizer codes exist in $(\mathbb{F}_2^4)^7$ (weight enumerator $W(D_{13}) = [1, 0, 0, 0, 35, 546, 2380, 5230]$), and every pure $(\!(7, 2, 4)\!)_4$ stabilizer code satisfies $\mathcal{B}_3(\mathcal{V}_0) = \mathbb{C}^{16,384}$.
3. **Theorems 28B & 28C:** Exhaustive $5 \to 6 \to 7$ shortening across all $348$ exact $S_5 \ltimes \mathrm{Sp}(4, 2)^5$ orbits of shortened 5-site codes ($256,849$ quotiented $W_2$ pairs, $10,882$ quotiented $(\!(7, 2, 4)\!)_4$ codes, $32,646$ `[[7, 0, 4]]_4` extensions) yields the exact distribution $\{1: 32,185,\ 2: 440,\ 3: 21,\ \ge 4: 0\}$ for $\dim \mathcal{B}_3(|\varphi_0\rangle)^\perp$, proving $\max_{|\varphi_0\rangle} \dim \mathcal{B}_3(|\varphi_0\rangle)^\perp = 3$. Consequently, **no stabilizer $\mathrm{AME}(7, 4)$ state can belong to any continuous $(\!(7, 4, 4)\!)_4 = \mathrm{AME}(8, 4)$ subspace**, and no non-additive CWS $(\!(7, 4, 4)\!)_4$ code exists over any stabilizer $\mathrm{AME}(7, 4)$ state.

### Theorems 22B, 23, 25C, 32A–B & 33A–C (Complete 5-Orbit `[[5, 3, 2]]_4` Classification, $77,860$-Code $U(16)$ Exclusion, and $U(64)$ Symplectic Fourier Law)
*Modules:* `src/theory/nonclifford_k6_extension_nogo_theorem.py`, `src/theory/nonlinear_oa512_d4_and_u64_fourier_theorem.py`, `src/theory/complete_5orbit_k5_k6_sealing_and_nonclifford_separation.py`  
*Certificates:* `certificates/theorem23_nonclifford_k6_extension_nogo.json`, `certificates/theorem32_u64_fourier_and_oa512_d3_pinning.json`, `certificates/theorem33_complete_5orbit_77860_k6_and_nonclifford_gap.json`

1. **Theorems 33A & 33B:** Across all $3,080$ valid 5-multisets in $\mathcal{A}_4^{\mathrm{inv}}$, `[[5, 3, 2]]_4` decomposes into exactly $5$ $S_5 \ltimes \mathrm{Sp}(4, 2)^5$ orbits (three with duplicate alternating forms and two with pairwise distinct forms), generating $77,860$ canonical `[[6, 2, 3]]_4` subspaces ($31,738 + 46,122$). Exact integer Ky Fan and Farkas dual certificates prove that **$0$ of all $77,860$ `[[6, 2, 3]]_4` subspaces admit a continuous $U(16)$ extension to $\mathrm{AME}(8, 4)$** (and $0$ extend to $k = 7, 8$ stabilizer subspaces).
2. **Theorems 32A–B & 33C:** For any `[[5, 3, 2]]_4` code and arbitrary $U \in U(64)$ with Pauli-frame weights $g_w(dc) = \frac{1}{64}|\operatorname{Tr}(U^\dagger P_{dc} U Q_w)|^2$, the universal affine symplectic Fourier law $16 g_2(dc) = 3 - 32 g_1(dc) + \hat{g}_1(dc)$ holds identically over $\mathbb{Q}[i]$. Moreover, an explicit dyadic orthogonal gate $U_* \in O(64)$ achieves $\mathcal{L}(U_*) = \frac{3}{256}$ on Orbits 1 and 4 with all $56$ 3-ququart marginals maximally mixed, strictly below the Clifford $U(64)$ lower bound $\frac{7}{256}$.

---

## 4. Classical, Coset, Quaternary, and Non-Linear Orthogonal Array Obstructions

- **Theorems 1–3, 5, 7–8:** Rules out support-$\le 256$ states ($N_6 = -84$), all $4^8 = 65,536$ mixed order-16 nice error bases and $K = 1$ CWS codes, non-stabilizer superpositions inside punctured $[\![8, 1, 4]\!]_4$ ($15/15$) and $[\![8, 2, 4]\!]_4$ ($225/225$) MDS codes, $\mathrm{ASL}(3, 2)$, $\mathrm{PGL}(2, 7)$, $D_8$, and $15 \times 8$ non-trivial $K_{16}$ character sectors (rank $\le 232 < 256$), all $91$ minimal $GQ(2, 2)$ blocking configurations, and $557,056$ symmetric quartic Boolean hypergraph states (algebraic normal form degree $\le 11$).
- **Theorems 9A–B, 14A, 21A–B & 24A–B:** Proves non-existence of additive $\mathrm{OA}(512, 8, 4, 4)$ codes, classifies all $14$ additive $\mathrm{OA}(1024, 8, 4, 4)$ weight distributions ($1,579$ monomial classes of $(8, 64, \ge 5)_4$), excludes all $2, 4, 8$-coset non-additive $\mathrm{OA}(512, 8, 4, 4)$ codes in $(\mathbb{F}_2^2)^8$ as well as $14$ canonical $16$-coset $V_5$ families, and excludes all group-linear $\mathrm{OA}(512, 8, 4, 4)$ subgroups of $\mathbb{Z}_4^a \times (\mathbb{Z}_2^2)^{8-a}$ for $0 \le a \le 8$ (establishing sharp minimum run size $N_{\min} = 4,096$ for $\mathbb{Z}_4$-linear strength-4 arrays).
- **Theorems 27A–B & 31A–B (`src/sdp/schrijver_hamming_oa512_sdp.py`, `src/theory/prove_nonlinear_oa512_d4.cpp`):** For an arbitrary (not necessarily linear or coset-structured) $\mathrm{OA}(512, 8, 4, 4)$ code $C \subset \{0, 1, 2, 3\}^8$:
  1. $C$ is necessarily simple ($n_2 = -168 < 0$), and the $136$-variable $q = 4$ Gijswijt–Schrijver–Tanaka Terwilliger SDP collapses to $13$ free rational variables with $46$ forced zeros, proving $A_1(C) = A_2(C) = 0$, hence $d_H(C) \ge 3$ and $A_3(C) \le \frac{66625}{17079}$.
  2. Exhaustive canonical $5 \to 6 \to 7 \to 8$ C++ extension under $S_k \ltimes S_4^k$ ($19$ orbits of $\mathrm{OA}(8, 5, 4, 1)$ $\to$ $24$ orbits of $\mathrm{OA}(32, 6, 4, 2)$ $\to$ $45$ completions of $\mathrm{OA}(128, 7, 4, 3)$, including $39$ genuinely non-linear codes $\to$ $0$ completions at $n = 8$) proves $d_H(C) \le 3$, pinning **$d_H(C) = 3$** unconditionally.
- **Theorems 35A–D (Unique Additive $\mathrm{OA}(512, 7, 4, 4)$ Non-Extendability, Complete Abelian $\mathrm{OA}(1024)$ Arbitrary-Halving Exclusion, Exact $n_3(z) \le 4$ Degree Bound, and Split `(3, 0)` Slice Branching):**  
  *Modules:* `src/theory/d3_oa512_halving_and_local_degree_theorem.py`, `src/theory/prove_additive_oa512_7_and_d3_seeds.cpp`, `src/sdp/pair_rooted_d3_oa512_sdp.py`  
  *Certificate:* `certificates/theorem35_d3_oa512_and_halving.json`
  1. **Theorem 35A (Uniqueness & Non-Extendability of Additive $\mathrm{OA}(512, 7, 4, 4)$):** Viewing an $\mathbb{F}_2$-linear $[7, 2.5, 5]_4$ code ($2^9 = 512$ codewords, dual distance $\ge 5$) via its $5 \times 14$ parity-check matrix as a 7-multiset of projective lines in $\mathrm{PG}(4, 2)$ ($155$ lines) in which every 4-subset spans $\mathbb{F}_2^5$, all $21,504$ valid 7-line multisets containing $L_0 = \operatorname{span}(e_1, e_2)$ collapse under $|\mathrm{Stab}_{\mathrm{GL}(5,2)}(L_0)| = 64,512$ into **a single canonical $\mathrm{GL}(5, 2)$ orbit** $C_7^{\mathrm{add}}$ with Hamming weight enumerator $[1, 0, 0, 35, 105, 126, 182, 63]$. Moreover, $C_7^{\mathrm{add}}$ contains **zero $\mathrm{OA}(128, 7, 4, 3)$ sub-slices** (`Z3` UNSAT over `{0, 1}^512`), proving that $C_7^{\mathrm{add}}$ admits neither a linear nor a non-linear 8th-column extension to $\mathrm{OA}(512, 8, 4, 4)$.
  2. **Theorem 35B (Complete Mixed-Abelian Collapse & $1,579/1,579$ Arbitrary 512-Subset Exclusion):** Across all nine coordinate-wise abelian group signatures $G_k = \mathbb{Z}_4^k \times (\mathbb{Z}_2^2)^{8-k}$ ($0 \le k \le 8$), $0$ of the $1,579$ monomial classes of $(8, 64, \ge 5)_4$ admit a $\le 1$-dimensional coordinate projection and binary $[k, m, \ge 5]_2$ dimension bounds force $0$ group-linear $\mathrm{OA}(1024, 8, 4, 4)$ subgroups for every $1 \le k \le 8$. At $k = 0$ ($(\mathbb{F}_2^2)^8$), exhaustive SAT/0-1 integer programming across all $1,579$ canonical additive $\mathrm{OA}(1024, 8, 4, 4)$ codes proves `1,579 / 1,579 UNSAT`: **no arbitrary unstructured 512-element subset of any coordinate-wise abelian group-linear $\mathrm{OA}(1024, 8, 4, 4)$ forms an $\mathrm{OA}(512, 8, 4, 4)$** (removing all coset-alignment assumptions of Theorem 21B).
  3. **Theorem 35C (Pair-Rooted $L$-Weight Pinning & Exact Rational $n_3(z) \le 4$ Farkas Bound):** Fixing any distance-3 pair $c_0 = (0^5, 000)$ and $c_1 = (0^5, 111)$ in a hypothetical $d_H = 3$ $\mathrm{OA}(512, 8, 4, 4)$, saturation of $(0, 0, 0, 0)$ on every $\binom{5}{4} = 5$ subset of $L = \{0, \dots, 4\}$ forces $w_L(z) \ge 2$ for all $z \in C \setminus \{c_0, c_1\}$ and uniquely pins the $L$-weight distribution $(N_0, \dots, N_5) = (2, 0, 60, 120, 210, 120)$. In the $S_3 \times S_3$-invariant pair-rooted 4-point + Lovász–Schrijver $N_+$ relaxation ($116\text{D}$ $Q_R$ commutant over $\mathbb{Z}$, $3,070$ equalities, $89$ active inequalities), an exact integer/rational Farkas dual certificate proves
     $$n_3(c_0) \le \frac{37,465,811,679}{8,000,000,000} = 4.683226459875 < 5 \implies \forall z \in C,\quad n_3(z) \in \{0, 1, 2, 3, 4\}$$
     (tightening to $n_3(c_0) \in [1, 4.000004]$ with tetrahedral 4-clique + $\mathrm{CG}(4)$ cuts, while remaining SDP-feasible even in the isolated-pair regime $n_3 \le 1$).
  4. **Theorem 35D (Canonical Split `(3, 0)` Slice Orbits & `4+4` Meet-in-the-Middle Branching Barrier):** Fixing the $(0, 0, 0)$ slice on $R = \{5, 6, 7\}$ yields $38,102,184$ valid $8 \times 5$ seeds collapsing under $S_5 \times (S_3)^5$ to exactly **$6,184$ canonical seed orbits** ($1,113$ orbits with $k_{\max} = 1$). Exact 64-bit `4+4` meet-in-the-middle enumeration on canonical Seed #0 yields $836,370$ valid 4-row half-slices and **$11,548,716$ valid $8 \times 5$ partner slices** at $k_{\max} = 1$ ($14,933,016$ half-slices and $> 10^9$ partner slices at $k_{\max} \le 4$), establishing quantitatively why unstructured $d_H = 3$ $\mathrm{OA}(512, 8, 4, 4)$ requires $\ge 5$-point algebraic invariants rather than tree search.

### Theorems 36A, 36B & 36C (Low-Dimensional Clifford-Twisted Symmetric Subspaces $G \le S_8 \ltimes \mathrm{Cl}_1(4)^8$ over $\mathbb{Q}(\zeta_{24})$)
*Module:* `src/theory/clifford_twisted_subspaces.py`  
*Certificate:* `certificates/theorem36_clifford_twisted_subspaces.json`

Motivated by the Hexacode $\mathrm{AME}(6, 4)$ state (which spans a 1D subspace invariant under a Frobenius-twisted $3 \cdot S_6 \ltimes \mathrm{Cl}_1(4)^6$ group rather than pure permutations), let $G \le S_8 \ltimes \mathrm{Cl}_1(4)^8$ act on $\mathcal{H}_8 = (\mathbb{C}^4)^{\otimes 8}$ over the cyclotomic ring $\mathbb{Z}[\frac{1}{2}, \zeta_{24}]$ ($\zeta_{24}^8 - \zeta_{24}^4 + 1 = 0$).
1. **Theorem 36A (Frobenius-Twisted Bypass of the Untwisted Theorem 5A Rank Barrier):** Whereas untwisted odd party involutions of cycle type $1^2 2^3$ ($\mathrm{PGL}(2, 7) \setminus \mathrm{PSL}(2, 7)$, $D_8 \setminus C_8$) or $1^4 2^2$ (Cube $O_h$, $\mathrm{ASL}(3, 2)$) force $\operatorname{rank}(M_A) < 256$ on invariant 4:4 cuts by Theorem 5A, twisting odd permutations by the $\mathbb{F}_4$ Frobenius gate $F = \mathrm{diag}(1, 1, 0, 0) + |2\rangle\langle 3| + |3\rangle\langle 2|$ ($\operatorname{Tr}(F) = 2$, $\operatorname{Tr}(F^2) = 4$) equalizes positive and negative eigenspace traces across invariant 4:4 cuts ($2^2 \cdot 4 = 16$ and $2^4 = 16$), yielding low-dimensional subspaces with **full rank $256$ across all $35$ bipartitions** and non-zero indefinite flat-marginal Hermitian nullspaces ($\dim_{\mathbb{R}} \ker \mathcal{M}_4$ up to $44$).
2. **Theorem 36B (Zero-Floating-Point $\mathbb{F}_{3000073}$ Dimension & $\mathbb{Q}(\zeta_{24})$ Semidefinite Farkas Exclusion):** Across a 43-group catalog spanning Frobenius/Galois/monomial/sublattice-twisted extensions of $\mathrm{PGL}(2, 7)$, $\mathrm{PSL}(2, 7)$, $\mathrm{AGammaL}(1, 8)$, $\mathrm{AGL}(1, 8)$, $\mathrm{ASL}(3, 2)$, Cube $O_h$, $S_4$, $D_8$, $C_8$, $Q_8$, and $E_8$ coupled with $\mathbb{F}_4$-linear and 2-qubit/$\mathbb{Z}_4$ 1-ququart Clifford subgroups ($10$ groups with $\dim_{\mathbb{C}} \mathcal{H}_8^G = 0$, $27$ low-dimensional groups with $1 \le \dim_{\mathbb{C}} \mathcal{H}_8^G \le 8$, and $6$ bonus groups with $9 \le \dim_{\mathbb{C}} \mathcal{H}_8^G \le 15$), exact monomial-BFS + $\mathbb{F}_{3000073}$ Galois interpolation reconstructs exact $\mathbb{Z}[\zeta_{24}]$ bases for all $33$ non-zero subspaces, and sparse rational-weighted marginal combinations certified positive definite via exact fraction-free Hermitian $\mathrm{LDL}^\dagger$ over $\mathbb{Q}(\zeta_{24})$ (`math.isqrt`-certified rational lower bounds in $\mathbb{Q}(\sqrt{2}, \sqrt{3})$) prove with **zero floating-point tolerance** that **neither a pure $\mathrm{AME}(8, 4)$ state nor any mixed $(\!(8, K, 5)\!)_4$ quantum MDS code ($K \ge 1$) supported inside $\mathcal{H}_8^G$ exists** across all $43$ groups (while passing positive soundness on the 1D Hexacode $3 \cdot S_6$ $\mathrm{AME}(6, 4)$ control).
3. **Theorem 36C (Low-Dimensional Purity-Excess Floor):** Across all $27$ non-zero Clifford-twisted subspaces with $1 \le \dim_{\mathbb{C}} \mathcal{H}_8^G \le 8$, the lowest 35-cut purity excess is $\mathcal{L}_{\min} \approx 0.089237$ ($22.84 / 256$), attained at $\dim_{\mathbb{C}} = 5$ (`AGammaL18_x_SL2F4_K16` and `AGammaL18_GalToMw_x_K16_DFT_Sf4`, both with full rank $256$ on $35/35$ cuts and $\dim_{\mathbb{R}} \ker \mathcal{M}_4 = 11$), strictly above the untwisted 512-ket barrier $\frac{3}{256}$.

---

## 5. Constructive Almost-4-Unitary States and Critical Points

| Construction / Subspace | Support / Parameters | Exact 4-Unitary Cuts | 35-Cut Purity Excess $\mathcal{L}$ | Structural Properties & Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Symbolic state $\|\psi_{32/35}\rangle$ (Thms 13A, 15, 19)** | $512$ kets ($\{\pm 1\}$, quadratic ANF) | $32 / 35$ | $\frac{3}{256} = 0.01171875$ | Exact over $\mathbb{Z}$; global minimum on all $675$ 512-additive supports; $131,072\text{D}$ Hessian PSD over $\mathbb{Z}$ (nullity $122$, min positive integer eigenvalue $16$) |
| **Non-Clifford $k = 5 + U(64)$ state (Thm 33C)** | $U_* \in O(64)$ on Orbits 1 & 4 | $32 / 35$ | $\frac{3}{256} = 0.01171875$ | Exact dyadic entries; $56/56$ flat 3-marginals; strictly below $\frac{7}{256}$ Clifford $U(64)$ floor |
| **$\mathrm{OA}(1024)$ subspace state (`r6_Q8`)** | $1,024$ kets | $30 / 35$ | $\frac{5}{256} = 0.01953125$ | Butson $BH(4, 2)$ / $BH(4, 4)$ excluded over $\mathbb{Z}$ (`Z3` Theorems 13B, 14B) |
| **Full-rank non-affine critical point** | $448$ kets ($\sigma_{\min} = 0.0352 > 0$) | Rank $256$ on $35/35$ | $0.02399416$ | Full matrix rank across all 35 cuts; strictly below additive 256-support bound $\frac{7}{256}$ (Thm 12) |
| **4-coset extension of $\|\psi_{34/35}\rangle$** | $2,048$ kets ($\mathbb{C}^{2048}$) | $34 / 35$ near-exact | $\frac{8}{256} = 0.03125000$ | Continuous complex L-BFGS critical point |
| **12-gate $U(16)$ circuit on $\|\psi_{34/35}\rangle$** | $3,072\;\mathbb{R}$ ($12 \times U(16)$) | Dense ($65,536$) | $\frac{10}{256} = 0.03906250$ | Stationary point ($\|\nabla\| < 10^{-8}$) |
| **$\mathrm{AGammaL}(1, 8)_{\mathrm{triv}} \times K_{16,\mathrm{triv}}$** | $46\;\mathbb{C}$ ($90\;\mathbb{R}$) | Rank $256$ on $35/35$ | $0.04994351$ | Isolated Gauss–Newton minimum (Jacobian rank $90/90$, $\|\nabla\| = 1.4 \times 10^{-11}$) |
| **Symbolic state $\|\psi_{34/35}\rangle$ (Thm 16)** | $512$ kets ($\{\pm 1\}$) | $34 / 35$ | $\frac{15}{256} = 0.05859375$ | Exact over $\mathbb{Z}$ on Orbit #0 of the $675$ additive 512-supports (single non-unitary cut of rank 16) |
| **Horizontal Grassmannian $\mathrm{Gr}(4, 16384)$** | $4 \times \mathrm{AME}(7, 4)$ ($131,040\;\mathbb{R}$) | Rank $256$ on $35/35$ | $0.07241197$ ($18.54 / 256$) | Gauge-free Cholesky horizontal retraction on $(\!(7, 4, 4)\!)_4$ subspaces |

---

## 6. Exact $\mathrm{AME}(7, 4)$ Overlap Bound & Cloud HPC SDP Barrier Benchmarks

*Module:* `src/sdp/ame74_overlap_and_hpc_summary.py`  
*Summary Certificate:* `certificates/hpc_vast_1tb_campaign_summary.json`

### Exact $\mathbb{Q}$ Continuous $\mathrm{AME}(7, 4)$ Overlap Theorem
Contracting the $k = 0,\dots,3$ shell-marginal identities of any pure $\mathrm{AME}(7, 4)$ state $|\psi_7\rangle \in (\mathbb{C}^4)^{\otimes 7}$ with Farkas multipliers $y = (0, 1, -2, 3)$ yields the exact nonnegative identity
$$70|\langle\Phi|\psi_7\rangle|^2 + 36 W_1(\Phi) + 15 W_2(\Phi) + 4 W_3(\Phi) + W_6(\Phi) = \frac{49}{64}$$
for every unit product state $|\Phi\rangle \in (\mathbb{C}P^3)^7$, establishing unconditionally over $\mathbb{Q}$ and `Z3`:
$$\Lambda_{\max}^2(|\psi_7\rangle) \le \frac{7}{640} < \frac{1}{64}, \qquad t(|\psi_7\rangle) \ge \frac{640}{7}, \qquad E_G(|\psi_7\rangle) \ge \frac{633}{640}.$$

### Large-Scale MOSEK 11.2.9 Feasibility Barriers & Multi-GPU RRR v2 Summary
| Track | Scale / Formulation | Verdict | Certificate |
| :--- | :--- | :--- | :--- |
| **`n = 8` $\mathrm{AME}(8, 4)$ 3-Copy KKT–PPT + Venn/Brauer/SO(6)** | $1,304,317$ vars, $15,654$ PSD blocks, $43.39\text{M}$ rows (`406.5 GB` peak RAM) | **`FEASIBLE`** across $t \in \{\frac{2560}{7}, 1200, 3000, 8720\}$ ($\lambda^* \approx -6.2 \times 10^{-13}$) | `hpc_3copy_n8_ame84_fast.json`, `hpc_3copy_n8_ame84_hi.json` |
| **`n = 6, 7` 3-Copy Soundness Controls** | $\mathrm{AME}(6, 4)$ & $\mathrm{AME}(7, 4)$ with 2-copy PSD coupling | Exact interior/exterior separation ($t=64$ infeasible on $\mathrm{AME}(7, 4)$; $t \in [\frac{640}{7}, 2195.2509]$ feasible) | `hpc_3copy_n6_ame64_mod2psd.json`, `hpc_3copy_n7_ame74_fast.json`, `hpc_3copy_n7_ame74_bounds.json` |
| **$(\!(7, 4, 4)\!)_4$ Super-Coupled Level-3+ SPO** | $151,007$ vars, $1,980$ PSD blocks (`M_perp` + Split-L2 + Wedderburn) | **`FEASIBLE`** ($\lambda^* = +3.08 \times 10^{-11}$; `SO(6)+PT4` extension with $6,320$ blocks monotonically recovers toward $0$ at `ITE 24`) | `hpc_super_spo_744_level3_full.json` |
| **$(\!(8, 1, 5)\!)_4$ Super-Coupled Level-3+ SPO (`w567`)** | $555,844$ vars + Split-L2 + PT4 + $\mathrm{SO}(6)$ + $1,226 \times 1,226$ Refl | **`FEASIBLE`** ($\lambda^* = -2.30 \times 10^{-8}$; `543_4` and `614_4` soundness pass at $10^{-13}$) | `hpc_super_spo_815_level3_w567.json`, `hpc_super_spo_543_soundness.json`, `hpc_super_spo_614_soundness.json` |
| **`2x A40` Multi-GPU Polar Express RRR v2 (5 Modes)** | `k5_orb4`, `complex`, `k5_orb1`, `tn_u16`, `block_sparse` | No $\mathcal{L} = 0$ solution. `complex`: $3.0048/256$; `k5_orb4`: exact $5/256$ stationary point ($32/35$ flat cuts) | `hpc_vast_1tb_campaign_summary.json` |
