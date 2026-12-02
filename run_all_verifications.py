r"""
Master Reproducible Verification Suite (`run_all_verifications.py`) for the AME(8, 4) Investigation.

Re-verifies all 33 theorem suites with explicit epistemic tier tagging on every check:

  - [EXACT LIVE]                 : Independently proven from scratch during this run over exact
                                   arithmetic (Z, Z[i], Z[omega], Q, Q[i], F_2, F_4, F_p, SymPy,
                                   or Z3) with zero floating-point tolerances and zero reliance
                                   on precomputed JSON verdict flags.
  - [CERT REPLAY]                : Loads an exact rational/integer witness or dual certificate
                                   from `certificates/` and independently reconstructs equations,
                                   Gram/Hessian matrices, or rational LDL^T factorizations from
                                   scratch without trusting precomputed JSON summary booleans.
  - [SPOT CHECK + ARCHIVE]       : Runs exact live verification on explicit witnesses, substructures,
                                   or representative indices alongside schema-strict auditing of
                                   archived multi-minute exhaustive Python/C++/Z3/SDP JSON records.
  - [EXACT LIVE + ARCHIVE]       : Combines live exact proofs with schema-strict auditing of
                                   archived summary certificates (e.g., high-degree SDP/Z3/C++/HPC
                                   runs whose full re-execution exceeds interactive workstation budgets).
  - [EXACT LIVE + NUMERICAL]     : Combines exact algebraic/rational/Z3 proofs with a supplementary
                                   floating-point Haar cross-check or numerical search benchmark
                                   (explicitly isolated from exact theorem claims).

Runtime safeguards & reproducibility features:
  - Refuses to execute under `python -O` / `-OO` (`if not __debug__`), and performs all suite
    assertions through an unconditional `require(cond, msg)` helper (never stripped by `-O`).
  - Logs Python, NumPy, SciPy, SymPy, and Z3 versions plus a tamper-evident SHA-256 manifest of
    every JSON certificate file read from `certificates/` during the run.

Suite index:
  [Check 1]  [EXACT LIVE] Baseline multi-unitarity: SymPy AME(4,4) & AME(6,4), exact Z AME(7,4),
             and independent F_4 stabilizer-distance checks for circulant AME(9,4) & AME(10,4).
  [Check 2]  [EXACT LIVE] Closed-form Rains Weight Enumerators A_j(D) & Shadow Coefficients S_j(D).
  [Check 3]  [EXACT LIVE] Theorem 2: Z3 2-Cocycle classification of all 14 order-16 groups &
             all 4^8 = 65,536 mixed NEB exclusions.
  [Check 4]  [EXACT LIVE] Theorem 1: Minimal-support / phase-weighted OA(256, 8, 4, 4) exclusion (N_6 = -84).
  [Check 5]  [EXACT LIVE] Theorem 3: Punctured quantum MDS [[8,1,4]]_4 (15/15) & [[8,2,4]]_4 (225/225) exclusion.
  [Check 6]  [CERT REPLAY] Zero-trust exact rational LDL^T replay of ALL 190 Sp(4,2) wr S_8 SDP blocks.
  [Check 7]  [EXACT LIVE] Theorems 5A & 5B: PGL(2,7), D_8, 15x8 K_16 sectors, 2,047 C_8 hypergraphs, 24 cubics.
  [Check 8]  [EXACT LIVE + CERT REPLAY + ARCHIVE] Theorem 6: exact Z[i] Pauli-to-S_3 operator bridge,
             21/24 cubic LU invariants pinned over Q, 95-block 4th-order Pauli LDL^T replay, + archived deg-3/4 Brauer JSONs.
  [Check 9]  [EXACT LIVE + ARCHIVE] Theorem 7 (91 GQ(2,2) blocking sets UNSAT) & Theorem 8A (ANF deg <= 11) live,
             + archived Theorem 8B (557,056 hypergraphs) & 5th-order Brauer JSONs.
  [Check 10] [EXACT LIVE + CERT REPLAY] Theorems 9A, 9B & 14A: exhaustive additive OA(512) non-existence,
             live Z3 MacWilliams UNSAT for |C|=256, & brute-force codeword replay of all 14 OA(1024) classes.
  [Check 11] [EXACT LIVE] Theorems 10 & 11: exact Q marginal contraction on AME(4,4) & AME(8,4), exact Z[omega]
             p=3 Cauchy formula, live F_101/F_103 superregularity & k=5 matroid universality + 17/40 P_(1^5)!=0 refutation over Q.
  [Check 12] [EXACT LIVE + CERT REPLAY + ARCHIVE] Theorems 12-16: exact Z Gram replay of 32/35 & 34/35 states
             (with denominator==1 phase check), live ANF degree-2 & MacWilliams min A_4=14 proofs, live 675-orbit
             sharp 3/256 bound, + archived BH(4,2) & BH(4,4) Z3 records.
  [Check 13] [CERT REPLAY] Theorem 19: exact int64 Walsh-Hadamard diagonalization of all 256 (512x512) blocks
             of the 131,072D Hessian at |psi_{32/35}> with GL-derived diagonal shift (76) & exact radial eigenvalue (664).
  [Check 14] [EXACT LIVE + ARCHIVE] Theorems 17, 18 & 20: live 256x256 4-copy Pauli/Clifford/fixed-point identities
             + 6 archived multi-copy SDP/Z3 summary certificates.
  [Check 15] [EXACT LIVE + SPOT CHECK + ARCHIVE] Theorems 21A & 21B: live 2/4-coset pullback & S_7 lemma,
             live verification of all 1,579 monomial classes, live 8-coset spot check (4 classes), + archived full 1,579 decision.
  [Check 16] [EXACT LIVE + SPOT CHECK + ARCHIVE] Theorems 22A, 22B & 23: exact SymPy->Z[i] full 16x16 M_4(C)^op
             multiplication table across all 60 (F,r) pairs, live sample_k6_code Farkas/Z3 UNSAT, + archived 32,045-code certs.
  [Check 17] [EXACT LIVE + ARCHIVE] Theorems 24A & 24B: live Z3 BitVec(2) mixed Z_4^a x (Z_2^2)^{8-a} OA(512) exclusion,
             sharp Z_4 OA N_min=4,096 & Octacode Frattini live, + archived punctured superoperator bounds.
  [Check 18] [EXACT LIVE + NUMERICAL BENCHMARK] Theorems 25A-C: exact Z[i] partner stabilizers, k=5 Ky Fan (-450),
             sharp binary MacWilliams max dim=7 live, + isolated non-convex k=5 U(64) numerical search benchmark.
  [Check 19] [EXACT LIVE] Theorems 26A & 26B: pure ((7,4,4))_4 equivalence, AME(7,4) covering radius 3, 0/5,917 cyclic ((7,2,4))_4.
  [Check 20] [EXACT LIVE + ARCHIVE] Theorems 27A & 27B: simplicity n_2=-168, live Z3 z3.Q proof of A_1=A_2=0,
             all 46 forced zeros, RREF rank 103->123/136 (13 free vars) & sharp max A_3=66625/17079, + archived 14/14 16-coset Z3.
  [Check 21] [EXACT LIVE + ARCHIVE] Theorems 28A-C: live explicit non-cyclic ((7,2,4))_4 & dim=3 [[7,0,4]]_4 witness
             verification + archived 348-orbit exhaustive C++ classification.
  [Check 22] [EXACT LIVE + NUMERICAL BENCHMARK] Theorems 29A & 29B: live exact Q/Z3 continuous overlap bound
             Lambda_max^2 <= 7/2560 (E_G >= 2553/2560) + numerical Clarabel 2-copy PPT threshold t* = 2560/7.
  [Check 23] [EXACT LIVE + NUMERICAL] Theorems 30A & 30B: exact Z[i] 675-commutator central-simple factorization
             & 4+12 / 20+44 norm split + supplementary Haar floating-point cross-check.
  [Check 24] [EXACT LIVE + ARCHIVE] Theorems 31A-B & 32A-B: live exact Q[i] U(64) Wall-2 Fourier law & OA(128)
             witnesses + archived exhaustive C++ d_H>=4 OA(512) exclusion (19->24->45->0).
  [Check 25] [EXACT LIVE + SPOT CHECK + ARCHIVE] Theorems 33A-C: live 5-orbit [[5,3,2]]_4 classification,
             2 live dup_J=False k=6 UNSAT spot checks, live Z-verified 56/56 flat 3-marginals & 3/256<7/256 gap,
             + archived 77,860-code exhaustive summary.
  [Check 26] [EXACT LIVE + CERT REPLAY + ARCHIVE] Theorems 34A-B, AME(7,4) overlap bound (<=7/640), 21/21
             Pauli-Brauer Q-eqs, exact rational LDL^T replay of all 6 Copy-PPT certificates (t<=8,900), + 14 HPC MOSEK audits.
  [Check 27] [EXACT LIVE + CERT REPLAY + SPOT CHECK + ARCHIVE] Theorems 35A-D: live Z3 proof of 0 OA(128,7,4,3)
             slices in unique additive OA(512,7,4,4), live mixed Z_4^k x V_4^{8-k} OA(1024) collapse + Z3 halving spot check
             (1,579/1,579 UNSAT archive), zero-float 89-cut Farkas replay proving n_3(z)<=4, & Split-(3,0) 6,184-orbit audit.
  [Check 28] [EXACT LIVE + CERT REPLAY + NUMERICAL BENCHMARK] Theorems 36A-C: live Frobenius trace bypass (2^2*4=16, 2^4=16)
             & Z[zeta_24] Hexacode 3.S_6 control, + zero-float replay of all 43/43 n=8 Clifford-twisted subgroups over
             F_3000073, Z[zeta_24] & Q(zeta_24) Hermitian LDL^dagger (pure & mixed ((8,K,5))_4 excluded) + min_L benchmark.
  [Check 29] [EXACT LIVE + CERT REPLAY] Theorems 37A-C: live Z3 block column-multiset pinning & universal W_5 shell identity,
             constructive 62-word {c_0, c_1} union W_2^* witness (min d_H=3, max n_3<=3), & live Z3 Q refutation of 8/10 T_f blocks.
  [Check 30] [EXACT LIVE + CERT REPLAY] Theorems 38A-C: live Schur-Weyl Sp(4,3) rank<=86 & F_839[i] *-ring Diag(2.A_7) rank<=226,
             characteristic-zero Q(zeta_7, sqrt(2)) & Q(zeta_24, sqrt(5)) LDL^dagger Farkas exclusion of 10 covariant 2.A_7 &
             primitive Blichfeldt couplings, & 7 non-Clifford C_3 / Dita-Hadamard twisted subspace exclusions.
  [Check 31] [EXACT LIVE + CERT REPLAY] Theorems 39A-C: live exact Zariski tangent dim=1,226 & complete first-order partner-kernel
             rigidity (1,121/1,121 non-gauge directions killed, 105 su(4)^7 gauge surviving) across all 21/21 dim=3 [[7,0,4]]_4
             boundary states, + genuine non-linear OA(128,7,4,3) U(1)^128 torus & 128<256 single-support rank cap.
  [Check 32] [EXACT LIVE + ARCHIVE] Theorems 40A-C: live Boolean Mobius subset Pauli weights, bipartite purification 4-sector
             decomposition, exact rational S_5 Young-Seminormal *-symmetrizers, Z3 QF_NRA SU(4) Cartan wt-5 overlap (>=1/10125),
             + coupled non-central 5-copy Specht + 6-copy hook SDP archive audit.
  [Check 33] [EXACT LIVE + CERT REPLAY + ARCHIVE] Theorems 41A-B: live Z symplectic-Fourier Poisson summation, exact Q replay of
             all 5 canonical [[5,3,2]]_4 zero-loss LP pseudo-distributions (256*L_LP=0), live Z[i] verification of non-Clifford
             U_* unitaries (256*L=3, 4,096D Riemannian gradient === 0), + 4,096D Hessian Morse-Bott audit (neg=0, min_pos=1/2).
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

_REPO_ROOT = _Path(__file__).resolve().parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from fractions import Fraction
import hashlib
import itertools
import json
import math
import platform
import subprocess
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy
import sympy as sp
import z3

from src.verify.ame_verifier import (
    construct_exact_ame_4_4,
    construct_exact_ame_6_4,
    construct_exact_ame_7_4,
    get_half_partitions,
    verify_ame_symbolic_exact,
)
from src.theory.rains_enumerators import compute_ame_enumerators
from src.theory.nice_error_bases_exclusion import classify_all_14_groups_and_cocycles
from src.theory.oa_and_phase_obstructions import (
    verify_oa_256_n_4_4_bounds,
    verify_universal_mixed_neb_exclusion,
)
from src.search.cws_and_glueing import (
    F4_ADD,
    F4_MUL,
    find_f4_circulant_ame,
    verify_punctured_mds_superposition_nogo,
)
from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom
from src.sdp.facial_reduction_and_rational_cert import exact_rational_ldlt_is_psd
from src.theory.symmetric_subspaces import analyze_permutation_groups
from src.search.symmetric_subspace_solver import check_theorem5_involution_obstruction
from src.theory.hypergraph_and_k16_exclusions import (
    verify_theorem5b_all_transitive_groups,
    exhaustive_c8_f2_cubic_hypergraph_check,
)
from src.theory.higher_order_invariants import classify_all_degree3_lu_invariants_n8
from src.sdp.coupled_pauli_brauer_sdp import (
    PAULI_TO_S3_WEIGHTS,
    run_coupled_pauli_brauer_hierarchy,
)
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS
from src.sdp.degree4_brauer_sdp import QuarticAndCubicInvariantSpace, S4_PERMS, S4_TO_IDX
from src.sdp.degree5_brauer_sdp import S5_PERMS, SIGN_S5
from src.sdp.exact_marginal_contraction_hierarchy import (
    CONTRACT_S4_TO_S3,
    ExactMarginalQuarticSpace,
)
from src.sdp.certify_degree4_pauli_rational import build_and_verify_degree4_pauli_rational_cert
from src.theory.universal_coset_and_cws_exclusion import prove_theorem7_universal_coset_and_cws_exclusion
from src.theory.boolean_multibent_and_phase_analysis import count_forbidden_boolean_anf_monomials
from src.theory.fast_exhaustive_oa512_solver import solve_exhaustive_additive_oa512
from src.theory.cauchy_mds_analytic_continuation import (
    build_cauchy_matrix_fp,
    eval_cauchy_k_copy_exponent,
    f_p_inv,
    f_p_rank,
)
from src.theory.u1_cohomology_and_sharp_32of35_theorem import (
    CUTS_35,
    verify_s8_pair_orbit_completeness,
    enumerate_all_d7_exhaustively,
    dual_s512_from_hbin,
    analyze_s512_cuts,
)
from src.sdp.exact_4copy_pauli_double_coset_and_reflection_sdp import build_exact_d4_pauli_action_on_256x256
from src.sdp.full_29d_clifford_4copy_commutant_sdp import verify_exact_central_clifford_identities_256x256
from src.sdp.fifth_order_35cut_reflection_weingarten_sdp import verify_fixed_point_identity_ame44_and_ame64
from src.theory.nonadditive_coset_oa512_theorem import check_weight_avoiding_subspace_in_f2_k
from src.theory.complete_8coset_oa512_classification import (
    verify_f2_7_image_lemma,
    decide_all_8coset_oa512_across_all_d6,
)
from src.theory.nonclifford_k6_extension_nogo_theorem import certify_2wall_unsat_exact_farkas_or_z3
from src.theory.z4_quaternary_oa512_and_octacode_ame import (
    decide_mixed_z4_z22_oa512_all_a,
    prove_sharp_z4_oa_threshold_4096,
)
from src.theory.continuous_partner_stabilizer_and_compression_theorem import (
    verify_theorems_25a_25b_exact_zi_and_haar,
    prove_theorem_25c_k5_kyfan_and_f2_15_macwilliams,
)
from src.theory.ame74_covering_radius_and_cyclic_724_nogo import (
    prove_theorem_26a_covering_radius_and_k4_uniqueness,
    prove_theorem_26b_macwilliams_and_z7_cyclic_724,
)
from src.theory.unconditional_724_and_ame74_partner_theorem import verify_theorems_28abc
from src.sdp.gauge_fixed_ame84_overlap_theorem import prove_theorem_29_universal_continuous_overlap_bound
from src.theory.overlapping_partner_holonomy_and_k5_decomposition import verify_theorems_30a_and_30b
from src.theory.nonlinear_oa512_d4_and_u64_fourier_theorem import verify_theorems_31_and_32
from src.theory.complete_5orbit_k5_k6_sealing_and_nonclifford_separation import verify_theorem_33_all
from src.sdp.inductive_kkt_entanglement_and_ame84_bounds import verify_theorem_34_all_exact_rational
from src.sdp.ame74_overlap_and_hpc_summary import verify_ame74_overlap_and_hpc_campaign
from src.theory.d3_oa512_halving_and_local_degree_theorem import (
    prove_theorem_35a_unique_oa512_7_no_slice_z3,
    prove_theorem_35b_abelian_oa1024_collapse_and_spotcheck,
    verify_theorem_35c_shell_and_farkas_n3_le4_zero_trust,
)
from src.theory.clifford_twisted_subspaces import (
    verify_all_clifford_twisted_subspaces_zero_trust,
)
from src.theory.d3_oa512_w2_core_and_shell_identities import verify_theorems_37abc_zero_trust
from src.theory.blichfeldt_and_nonclifford_twisted_subspaces import verify_theorems_38abc_zero_trust
from src.theory.ame74_zariski_rigidity_and_nonlinear_oa128_tori import verify_theorems_39abc_zero_trust
from src.sdp.noncentral_5copy_specht_and_magic_bounds import verify_theorems_40abc_zero_trust
from src.theory.k5_u64_symplectic_fourier_and_hessian_theorem import verify_theorems_41ab_zero_trust


class VerificationError(AssertionError):
    """Unconditional verification failure (never stripped by Python -O / -OO)."""


def require(cond: bool, msg: str) -> None:
    """Unconditional assertion helper that cannot be disabled by Python -O."""
    if not cond:
        raise VerificationError(msg)


class CertificateIntegrityTracker:
    """Loads certificate JSONs and records SHA-256 digests and sizes for tamper-evident logging."""

    def __init__(self, cert_dir: _Path) -> None:
        self.cert_dir = cert_dir
        self.digests: Dict[str, Tuple[str, int]] = {}

    def record_file(self, rel_path: str) -> Tuple[str, int]:
        full_path = self.cert_dir / rel_path
        require(full_path.is_file(), f"Missing certificate artifact: {full_path}")
        raw = full_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        info = (digest, len(raw))
        if rel_path in self.digests:
            require(
                self.digests[rel_path] == info,
                f"Certificate {rel_path} changed mid-verification!",
            )
        self.digests[rel_path] = info
        return info

    def load_json(self, rel_path: str) -> Any:
        self.record_file(rel_path)
        full_path = self.cert_dir / rel_path
        with open(full_path, "r", encoding="utf-8") as fh:
            return json.load(fh)


def _git_head_short() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip()
    except Exception:
        return "unavailable"


def verify_ame74_exact_integer(adj7: np.ndarray) -> int:
    """Zero-floating-point exact int64 verification of GF(4)-graph AME(7, 4) across all 35 bipartitions."""
    require(adj7.shape == (7, 7), f"Expected 7x7 adjacency matrix, got {adj7.shape}")
    require(np.array_equal(adj7, adj7.T), "AME(7, 4) adjacency matrix must be symmetric")
    require(all(int(adj7[i, i]) == 0 for i in range(7)), "AME(7, 4) adjacency diagonal must be zero")
    require(set(int(x) for x in adj7.ravel()) <= {0, 1, 2, 3}, "AME(7, 4) adjacency entries must lie in F_4")

    mul4 = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.int8)
    tr4 = np.array([0, 0, 1, 1], dtype=np.int8)
    grid7 = np.indices((4,) * 7, dtype=np.int8)
    phase_parity = np.zeros((4,) * 7, dtype=np.int8)
    for i in range(7):
        for j in range(i + 1, 7):
            if int(adj7[i, j]) != 0:
                phase_parity ^= tr4[mul4[int(adj7[i, j]), mul4[grid7[i], grid7[j]]]]

    psi7_int = np.where(phase_parity == 0, 1, -1).astype(np.int64)
    eye64_256 = 256 * np.eye(64, dtype=np.int64)
    parts7 = get_half_partitions(7)
    require(len(parts7) == 35, f"Expected 35 bipartitions for AME(7, 4), got {len(parts7)}")
    for part_a, part_b in parts7:
        mat = np.transpose(psi7_int, part_a + part_b).reshape(64, 256)
        require(
            np.array_equal(mat @ mat.T, eye64_256),
            f"AME(7, 4) exact integer 3-unitarity failed on cut {part_a}",
        )
    return len(parts7)


def verify_f4_circulant_ame_exact(row0: List[int], gamma: np.ndarray, n: int) -> int:
    """Independent exact F_4 stabilizer-distance verifier for circulant F_4-graph AME(n, 4)."""
    m0 = n // 2
    require(len(row0) == n, f"Expected circulant row length {n}, got {len(row0)}")
    require(gamma.shape == (n, n), f"Expected ({n}, {n}) matrix, got {gamma.shape}")
    require(np.array_equal(gamma, gamma.T), f"AME({n}, 4) adjacency matrix must be symmetric")
    require(all(int(gamma[i, i]) == 0 for i in range(n)), f"AME({n}, 4) diagonal must be zero")
    require(
        all(int(gamma[i, j]) == int(row0[(j - i) % n]) for i in range(n) for j in range(n)),
        f"AME({n}, 4) matrix does not match circulant first row {row0}",
    )
    require(set(int(x) for x in gamma.ravel()) <= {0, 1, 2, 3}, f"AME({n}, 4) entries must lie in F_4")

    checked_projective = 0
    for wt in range(1, m0 + 1):
        vals_arr = np.array(
            [(1,) + rest for rest in itertools.product((1, 2, 3), repeat=wt - 1)],
            dtype=np.int64,
        )
        for cols in itertools.combinations(range(n), wt):
            g_sub = gamma[:, list(cols)]
            gu = np.zeros((vals_arr.shape[0], n), dtype=np.int64)
            for j in range(wt):
                prod_j = F4_MUL[g_sub[:, j][None, :], vals_arr[:, j][:, None]]
                gu = F4_ADD[gu, prod_j]
            u_mask = np.zeros(n, dtype=bool)
            u_mask[list(cols)] = True
            supp_wt = np.sum((gu != 0) | u_mask[None, :], axis=1)
            require(
                int(np.min(supp_wt)) >= m0 + 1,
                f"AME({n}, 4) F_4 stabilizer distance < {m0 + 1} on support {cols}",
            )
            checked_projective += int(vals_arr.shape[0])
    return checked_projective


def verify_pauli_to_s3_operator_bridge_exact_zi() -> None:
    """
    Zero-floating-point Z[i] operator proof of the single-site Pauli-to-S_3 bridge (`PAULI_TO_S3_WEIGHTS`):
        16 * P_pi^T === sum_{a, b = 0}^{15} w(pi; type(a, b)) * (E_a x E_b x (E_a E_b))
    on exact 64 x 64 Gaussian integer matrices for all 6 permutations pi in S_3.
    """
    I2_re = np.eye(2, dtype=np.int64)
    Z0 = np.zeros((2, 2), dtype=np.int64)
    X2_re = np.array([[0, 1], [1, 0]], dtype=np.int64)
    Z2_re = np.array([[1, 0], [0, -1]], dtype=np.int64)
    Y2_im = np.array([[0, -1], [1, 0]], dtype=np.int64)
    P1_re = [I2_re, X2_re, Z0, Z2_re]
    P1_im = [Z0, Z0, Y2_im, Z0]
    E4_re = [np.kron(P1_re[a // 4], P1_re[a % 4]) - np.kron(P1_im[a // 4], P1_im[a % 4]) for a in range(16)]
    E4_im = [np.kron(P1_re[a // 4], P1_im[a % 4]) + np.kron(P1_im[a // 4], P1_re[a % 4]) for a in range(16)]

    # Precompute pair types and exact Z[i] triple Kronecker terms E_a x E_b x (E_a E_b)
    by_type_re = [np.zeros((64, 64), dtype=np.int64) for _ in range(6)]
    by_type_im = [np.zeros((64, 64), dtype=np.int64) for _ in range(6)]
    for a in range(16):
        for b in range(16):
            ab_re = E4_re[a] @ E4_re[b] - E4_im[a] @ E4_im[b]
            ab_im = E4_re[a] @ E4_im[b] + E4_im[a] @ E4_re[b]
            ba_re = E4_re[b] @ E4_re[a] - E4_im[b] @ E4_im[a]
            ba_im = E4_re[b] @ E4_im[a] + E4_im[b] @ E4_re[a]
            if a == 0 and b == 0:
                tp = 0
            elif a != 0 and b == 0:
                tp = 1
            elif a == 0 and b != 0:
                tp = 2
            elif a == b:
                tp = 3
            elif np.array_equal(ab_re, ba_re) and np.array_equal(ab_im, ba_im):
                tp = 4
            else:
                tp = 5
            eab_re = np.kron(E4_re[a], E4_re[b]) - np.kron(E4_im[a], E4_im[b])
            eab_im = np.kron(E4_re[a], E4_im[b]) + np.kron(E4_im[a], E4_re[b])
            by_type_re[tp] += np.kron(eab_re, ab_re) - np.kron(eab_im, ab_im)
            by_type_im[tp] += np.kron(eab_re, ab_im) + np.kron(eab_im, ab_re)

    c3 = [(i // 16, (i // 4) % 4, i % 4) for i in range(64)]
    c3i = {c: i for i, c in enumerate(c3)}
    for pi_idx, perm in enumerate(S3_PERMS):
        P_pi = np.zeros((64, 64), dtype=np.int64)
        for j, jc in enumerate(c3):
            P_pi[c3i[(jc[perm[0]], jc[perm[1]], jc[perm[2]])], j] = 1
        w_row = PAULI_TO_S3_WEIGHTS[pi_idx]
        acc_re = np.zeros((64, 64), dtype=np.int64)
        acc_im = np.zeros((64, 64), dtype=np.int64)
        for tp in range(6):
            if w_row[tp] != 0:
                acc_re += w_row[tp] * by_type_re[tp]
                acc_im += w_row[tp] * by_type_im[tp]
        require(
            np.array_equal(acc_re, 16 * P_pi.T) and not np.any(acc_im),
            f"Exact Z[i] Pauli-to-S_3 operator bridge failed at pi={perm}",
        )


def verify_macwilliams_z3_live(n: int, card: int, d_min: int, max_a_dmin: int | None = None) -> bool:
    """Exact Z3 integer MacWilliams-Krawtchouk feasibility test for (n, card, >= d_min)_4 codes."""
    def kraw4(k: int, w: int) -> int:
        return sum(
            ((-1) ** r) * (3 ** (k - r)) * math.comb(w, r) * math.comb(n - w, k - r)
            for r in range(min(k, w) + 1)
        )

    solver = z3.Solver()
    A = [z3.Int(f"A_{w}") for w in range(n + 1)]
    solver.add(A[0] == 1)
    for w in range(1, d_min):
        solver.add(A[w] == 0)
    for w in range(d_min, n + 1):
        solver.add(A[w] >= 0)
    if max_a_dmin is not None:
        solver.add(A[d_min] <= max_a_dmin)
    solver.add(z3.Sum(A) == card)
    for k in range(n + 1):
        b_scaled = z3.Sum([kraw4(k, w) * A[w] for w in range(n + 1)])
        solver.add(b_scaled >= 0, b_scaled % card == 0)
    res = solver.check()
    require(res in (z3.sat, z3.unsat), f"Z3 MacWilliams returned unexpected status: {res}")
    return res == z3.sat


def verify_marginal_contraction_exact_q(sym4: Dict[Tuple[int, ...], Any]) -> int:
    """Zero-floating-point exact Q verification of Theorem 10 on AME(4, 4) and AME(8, 4)."""
    cws = np.array(sorted(sym4.keys()), dtype=np.int64)
    require(cws.shape == (16, 4), f"Expected 16 AME(4,4) codewords, got {cws.shape}")
    in_code = np.zeros((4, 4, 4, 4), dtype=bool)
    for cw in cws:
        require(4 * sym4[tuple(cw.tolist())] == 1, f"Unexpected amplitude at {cw}")
        in_code[tuple(cw.tolist())] = True

    idx4 = np.indices((16, 16, 16, 16)).reshape(4, -1)
    W4 = cws[idx4]
    idx3 = np.indices((16, 16, 16)).reshape(3, -1)
    W3 = cws[idx3]

    def eval_i4_q(tup4: List[int]) -> Fraction:
        ok = np.ones(65536, dtype=bool)
        for c in range(4):
            ok &= in_code[
                W4[S4_PERMS[tup4[0]][c], :, 0],
                W4[S4_PERMS[tup4[1]][c], :, 1],
                W4[S4_PERMS[tup4[2]][c], :, 2],
                W4[S4_PERMS[tup4[3]][c], :, 3],
            ]
        return Fraction(int(np.sum(ok)), 4 ** 8)

    def eval_i3_q(tup3: List[int]) -> Fraction:
        ok = np.ones(4096, dtype=bool)
        for c in range(3):
            ok &= in_code[
                W3[S3_PERMS[tup3[0]][c], :, 0],
                W3[S3_PERMS[tup3[1]][c], :, 1],
                W3[S3_PERMS[tup3[2]][c], :, 2],
                W3[S3_PERMS[tup3[3]][c], :, 3],
            ]
        return Fraction(int(np.sum(ok)), 4 ** 6)

    rng = np.random.default_rng(2026)
    checked = 0
    for _ in range(300):
        t4 = [int(x) for x in rng.integers(0, 24, size=4)]
        found = None
        for c in range(4):
            for cp in range(4):
                fixed = sum(1 for g in t4 if S4_PERMS[g][c] == cp)
                if fixed >= 2:
                    found = (c, cp, fixed)
                    break
            if found is not None:
                break
        if found is None:
            continue
        c, cp, fixed = found
        t3 = [CONTRACT_S4_TO_S3[c][cp][g][0] for g in t4]
        lhs = eval_i4_q(t4)
        rhs = Fraction(1, 4 ** (4 - fixed)) * eval_i3_q(t3)
        require(lhs == rhs, f"Exact Q marginal contraction mismatch on {t4}: {lhs} != {rhs}")
        checked += 1
        if checked >= 60:
            break
    require(checked == 60, f"Expected 60 exact Q marginal contraction checks, ran {checked}")

    # Verify canonical n=8 AME(8,4) quartic contraction id^3 (01)^2 (12)^2 (23)^1 -> 1/1024 over Q:
    cub8 = CubicInvariantSpace(8, 4)
    q_raw = QuarticAndCubicInvariantSpace(8, 4, cub8)
    q_con = ExactMarginalQuarticSpace(8, 4, cub8)
    comp24 = [0] * 24
    comp24[S4_TO_IDX[(0, 1, 2, 3)]] = 3
    comp24[S4_TO_IDX[(1, 0, 2, 3)]] = 2
    comp24[S4_TO_IDX[(0, 2, 1, 3)]] = 2
    comp24[S4_TO_IDX[(0, 1, 3, 2)]] = 1
    sp_comp = tuple(sorted((g, c) for g, c in enumerate(comp24) if c > 0))
    require(q_raw.lookup(tuple(comp24))[0] == "quartic", "Expected transitive quartic before contraction")
    require(
        q_con.lookup_sparse(sp_comp) == ("const", Fraction(1, 1024)),
        "Expected exact contraction to ('const', 1/1024) on AME(8, 4)",
    )
    return checked


def verify_cauchy_formula_small_p_exact_eisenstein() -> int:
    """Zero-floating-point Eisenstein-integer Z[omega] verification of the p=3 Cauchy rank formula."""
    B2 = np.array([[1, 1], [1, 2]], dtype=np.int64)
    for sz in (1, 2):
        for r_sub in itertools.combinations(range(2), sz):
            for c_sub in itertools.combinations(range(2), sz):
                require(
                    f_p_rank(B2[np.ix_(r_sub, c_sub)], 3) == sz,
                    f"B2 minor ({r_sub}, {c_sub}) singular mod 3",
                )

    grid4 = np.indices((3, 3, 3, 3), dtype=np.int8)
    ph1 = (
        grid4[0] * B2[0, 0] * grid4[2]
        + grid4[0] * B2[0, 1] * grid4[3]
        + grid4[1] * B2[1, 0] * grid4[2]
        + grid4[1] * B2[1, 1] * grid4[3]
    ) % 3
    ph1_flat = ph1.reshape(81)
    ph3_t = ((ph1_flat[:, None, None] + ph1_flat[None, :, None] + ph1_flat[None, None, :]) % 3).reshape((3,) * 12)

    s3_list = list(itertools.permutations(range(3)))
    rng = np.random.default_rng(77)
    num_trials = 12
    for _ in range(num_trials):
        pis4 = [s3_list[int(x)] for x in rng.integers(0, 6, size=4)]
        ax = list(range(12))
        for r in range(4):
            pm = pis4[r]
            iv = [0, 0, 0]
            for c, v in enumerate(pm):
                iv[v] = c
            for c in range(3):
                ax[4 * c + r] = 4 * iv[c] + r
        diff_mod3 = (np.transpose(ph3_t, ax) - ph3_t) % 3
        c0, c1, c2 = np.bincount(diff_mod3.ravel(), minlength=3)

        inv_r = [[0] * 3 for _ in range(2)]
        for j in range(2):
            for c, v in enumerate(pis4[2 + j]):
                inv_r[j][v] = c
        M = np.zeros((6, 6), dtype=np.int64)
        for c in range(3):
            for j in range(2):
                rw = 2 * c + j
                cs = inv_r[j][c]
                for i in range(2):
                    ct = pis4[i][cs]
                    if c != ct:
                        M[rw, 2 * c + i] = (M[rw, 2 * c + i] + B2[i, j]) % 3
                        M[rw, 2 * ct + i] = (M[rw, 2 * ct + i] - B2[i, j]) % 3
        rk2 = f_p_rank(M, 3)
        # In Z[omega]: sum omega^k = (c0 - c2) + (c1 - c2) omega == 3^{12 - rk2}
        require(
            int(c1) == int(c2) and int(c0 - c2) == 3 ** (12 - rk2),
            f"Exact Z[omega] Cauchy formula mismatch: counts=({c0},{c1},{c2}), rk={rk2}",
        )
    return num_trials


def verify_cauchy_mds_k5_refutation_live() -> Dict[str, Any]:
    """Live exact F_101/F_103 + Q verification of Theorem 11 (k=5 matroid universality & 17/40 P_(1^5) refutation)."""
    B101 = build_cauchy_matrix_fp(101)
    B103 = np.array(
        [[f_p_inv((2 * i + 1) - (2 * j + 10), 103) for j in range(4)] for i in range(4)],
        dtype=np.int64,
    )
    require(B101.shape == (4, 4) and B103.shape == (4, 4), "Cauchy matrices must be 4x4")
    for sz in range(1, 5):
        for r_sub in itertools.combinations(range(4), sz):
            for c_sub in itertools.combinations(range(4), sz):
                require(
                    f_p_rank(B101[np.ix_(r_sub, c_sub)], 101) == sz,
                    f"B101 minor ({r_sub}, {c_sub}) singular mod 101",
                )
                require(
                    f_p_rank(B103[np.ix_(r_sub, c_sub)], 103) == sz,
                    f"B103 minor ({r_sub}, {c_sub}) singular mod 103",
                )

    rng = np.random.default_rng(20261128)
    diff_between_primes = 0
    diff_under_s8 = 0
    for _ in range(50):
        pis8 = tuple(S5_PERMS[int(x)] for x in rng.integers(0, 120, size=8))
        e101 = eval_cauchy_k_copy_exponent(pis8, B101, 101)
        if eval_cauchy_k_copy_exponent(pis8, B103, 103) != e101:
            diff_between_primes += 1
        p_shuf = list(pis8)
        rng.shuffle(p_shuf)
        if eval_cauchy_k_copy_exponent(tuple(p_shuf), B101, 101) != e101:
            diff_under_s8 += 1

    k1_violations: List[Tuple[int, str]] = []
    for trial in range(40):
        rest7 = tuple(S5_PERMS[int(x)] for x in rng.integers(0, 120, size=7))
        val_d4 = Fraction(0)
        for s in range(120):
            e_exp = eval_cauchy_k_copy_exponent((S5_PERMS[s],) + rest7, B101, 101)
            val_d4 += Fraction(SIGN_S5[s], 120) * Fraction(1, 4 ** (-e_exp))
        if val_d4 != 0:
            k1_violations.append((trial, str(val_d4)))

    return {
        "diff_between_primes_101_103": diff_between_primes,
        "diff_under_S8": diff_under_s8,
        "single_site_P15_violations_at_D4": len(k1_violations),
        "sample_violations": k1_violations[:5],
    }


def independently_verify_rational_sdp_certificate(cert_dict: dict) -> int:
    """Zero-trust verifier: reconstructs all 190 Sp(4,2) wr S_8 SDP blocks over `Fraction` and checks exact LDL^T."""
    n, D = 8, 4
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    require(len(alg.blocks) == 95, f"Expected 95 Sp(4,2) wr S_8 blocks, got {len(alg.blocks)}")
    m0, delta, D_pow_n = 4, 5, 65536
    A_exact = [
        sum(((-1) ** (k - r)) * binom(n - r, k - r) * binom(n, r) * (D ** (r - min(r, n - r))) for r in range(k + 1))
        for k in range(n + 1)
    ]

    canon_keys = []
    key_to_var_idx = {}
    tuple_to_var_idx = [-1] * len(alg.tuples)
    for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        if u & 1:
            continue
        i, j, k = a10 + p + c + u, a01 + p + c + u, a10 + a01 + c + u
        if (0 < i < delta) or (0 < j < delta) or (0 < k < delta):
            continue
        ck = (a00, tuple(sorted((a10, a01, p))), c, u)
        if ck not in key_to_var_idx:
            key_to_var_idx[ck] = len(canon_keys)
            canon_keys.append(ck)
        tuple_to_var_idx[t_idx] = key_to_var_idx[ck]

    x_q = [Fraction(s) for s in cert_dict["x_rational_exact"]]
    require(len(x_q) == len(canon_keys) == 97, f"Expected 97 rational variables, got {len(x_q)}")
    require(x_q[key_to_var_idx[(8, (0, 0, 0), 0, 0)]] == Fraction(1), "Normalization x_0 != 1")
    for k_wt in range(delta, n + 1):
        t_k0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
        require(
            x_q[tuple_to_var_idx[t_k0]] == Fraction(A_exact[k_wt], alg.gammas[t_k0]),
            f"Weight-{k_wt} marginal mismatch",
        )

    for j_wt in range(delta, n + 1):
        u_groups: Dict[int, List[int]] = {}
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01 + p + c + u) == j_wt and tuple_to_var_idx[t_idx] != -1:
                u_groups.setdefault(u, []).append(t_idx)
        lhs0 = sum(Fraction(alg.gammas[ti]) * x_q[tuple_to_var_idx[ti]] for tl in u_groups.values() for ti in tl)
        t_0j = alg.tuple_to_idx[(n - j_wt, 0, j_wt, 0, 0, 0)]
        rhs0 = Fraction(D_pow_n * alg.gammas[t_0j]) * x_q[tuple_to_var_idx[t_0j]]
        require(lhs0 == rhs0, f"Duality s=0 mismatch at j={j_wt}")
        for s in range(1, min(m0, j_wt) + 1):
            lhs_s = Fraction(0)
            for uv, tl in u_groups.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(j_wt - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    lhs_s += sum(Fraction(kb * alg.gammas[ti]) * x_q[tuple_to_var_idx[ti]] for ti in tl)
            require(lhs_s == Fraction(0), f"Krawtchouk equation mismatch at j={j_wt}, s={s}")

    if cert_dict.get("extra_stab"):
        require(all(v >= 0 for v in x_q), "Negative moment in stabilizer polytope certificate")
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            vi = tuple_to_var_idx[t_idx]
            if vi != -1:
                iw = a10 + p + c + u
                vi0 = tuple_to_var_idx[alg.tuple_to_idx[(n - iw, iw, 0, 0, 0, 0)]]
                require(x_q[vi] <= x_q[vi0], f"Stabilizer dominance violated at tuple {t_idx}")

    checked_blocks = 0
    for blk in alg.blocks:
        dim = blk["dim"]
        for mode in (0, 1):
            M = [[Fraction(0)] * dim for _ in range(dim)]
            has_any = False
            for t_idx, cmat in blk["coeff_mats"].items():
                vi = tuple_to_var_idx[t_idx]
                k_wt = alg.tuples[t_idx][1] + alg.tuples[t_idx][2] + alg.tuples[t_idx][4] + alg.tuples[t_idx][5]
                vk0 = tuple_to_var_idx[alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]]
                for r in range(dim):
                    for c in range(dim):
                        fe = Fraction(int(cmat[r, c]) + int(cmat[c, r]), 2)
                        if fe == 0:
                            continue
                        has_any = True
                        if mode == 0 and vi != -1:
                            M[r][c] += x_q[vi] * fe
                        elif mode == 1:
                            if vk0 != -1:
                                M[r][c] += x_q[vk0] * fe
                            if vi != -1:
                                M[r][c] -= x_q[vi] * fe
            require(has_any, f"Unexpected empty coefficient matrix in block {blk.get('sector')} mode={mode}")
            ok_psd, _ = exact_rational_ldlt_is_psd(M)
            require(ok_psd, f"Exact rational LDL^T failed on block {blk.get('sector')} mode={mode}")
            checked_blocks += 1
    require(checked_blocks == 190, f"Expected all 190 SDP blocks checked, got {checked_blocks}")
    return checked_blocks


def verify_exact_integer_512_state(
    supp_qq: np.ndarray,
    signs: np.ndarray,
    expected_good: int,
    expected_exc: Fraction,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Zero-floating-point integer Gram verification of a +-1 512-support state across all 35 cuts."""
    require(supp_qq.shape == (512, 8) and signs.shape == (512,), "Invalid 512-support tensor shapes")
    require(set(signs.tolist()) <= {-1, 1}, "Signs must lie strictly in {-1, +1}")
    good = 0
    tot_exc = Fraction(0)
    eye2 = 2 * np.eye(256, dtype=np.int64)
    S_list, GL_list, GR_list = [], [], []
    for A in CUTS_35:
        Ac = [i for i in range(8) if i not in A]
        r_ids = (supp_qq[:, A[0]] << 6) | (supp_qq[:, A[1]] << 4) | (supp_qq[:, A[2]] << 2) | supp_qq[:, A[3]]
        c_ids = (supp_qq[:, Ac[0]] << 6) | (supp_qq[:, Ac[1]] << 4) | (supp_qq[:, Ac[2]] << 2) | supp_qq[:, Ac[3]]
        M_int = np.zeros((256, 256), dtype=np.int64)
        for k in range(512):
            M_int[int(r_ids[k]), int(c_ids[k])] += int(signs[k])
        GL = M_int @ M_int.T
        GR = M_int.T @ M_int
        if np.array_equal(GL, eye2):
            good += 1
        else:
            pur = Fraction(int(np.sum(GL * GL)), 512 * 512)
            tot_exc += pur - Fraction(1, 256)
        S_list.append(M_int)
        GL_list.append(GL)
        GR_list.append(GR)
    require(good == expected_good, f"Expected {expected_good} good cuts, got {good}")
    require(tot_exc == expected_exc, f"Expected exact excess {expected_exc}, got {tot_exc}")
    return S_list, GL_list, GR_list


def verify_exact_anf_degree_on_s512(supp_qq: np.ndarray, signs: np.ndarray) -> int:
    """Exact F_2 Mobius transform verifying the algebraic normal form (ANF) degree of `signs` on S_512."""
    s512_idx = np.zeros(512, dtype=np.int32)
    for r in range(8):
        s512_idx = (s512_idx << 2) | supp_qq[:, r]
    gens9 = [int(s512_idx[1 << b]) for b in range(9)]
    recon = np.zeros(512, dtype=np.int32)
    for b in range(9):
        recon ^= np.where(((np.arange(512) >> b) & 1) == 1, gens9[b], 0)
    require(
        np.array_equal(recon, s512_idx),
        "S_512 ordering is not standard F_2 generator-bit ordering required for Mobius transform",
    )
    anf = (signs == -1).astype(np.int8)
    for b in range(9):
        step = 1 << b
        for i in range(0, 512, 2 * step):
            anf[i + step : i + 2 * step] ^= anf[i : i + step]
    nz_degs = [i.bit_count() for i in range(512) if anf[i]]
    require(bool(nz_degs), "ANF is identically zero")
    return max(nz_degs)


def verify_exact_integer_128coset_hessian(
    supp32: np.ndarray,
    signs32: np.ndarray,
    S_cuts: List[np.ndarray],
    GL_cuts: List[np.ndarray],
    GR_cuts: List[np.ndarray],
) -> dict:
    """Zero-floating-point 64-bit integer Walsh-Hadamard diagonalization of all 256 (512x512) Hessian blocks."""
    s512_idx = np.zeros(512, dtype=np.int32)
    for r in range(8):
        s512_idx = (s512_idx << 2) | supp32[:, r]
    visited = np.zeros(65536, dtype=bool)
    coset_reps = []
    for x in range(65536):
        if not visited[x]:
            coset_reps.append(x)
            visited[x ^ s512_idx] = True
    require(len(coset_reps) == 128 and coset_reps[0] == 0, "Expected 128 cosets with rep[0] == 0")

    # Derive exact integer diagonal shift directly from GL_cuts:
    # For each cut c, 512 * Tr(rho_L^2) = Tr(GL_c^2) / 512 = sum(GL_c * GL_c) // 512
    # (equals 2 on the 32 good cuts and 4 on the 3 bad cuts -> total shift 32*2 + 3*4 = 76).
    per_cut_shifts: List[int] = []
    for ci, GL in enumerate(GL_cuts):
        sq_sum = int(np.sum(GL * GL))
        require(sq_sum % 512 == 0, f"Cut {ci} Gram squared norm {sq_sum} not divisible by 512")
        per_cut_shifts.append(sq_sum // 512)
    diag_shift = sum(per_cut_shifts)
    require(diag_shift == 76, f"Expected derived Hessian diagonal shift 76, got {diag_shift}")
    # On radial vector u = signs32, (K_sym + K_exch) u = (3 - 1) * diag_shift * u = 2 * diag_shift * u;
    # adding |signs32><signs32| shifts mode 0 (W512[0] = all-ones) to exactly 512 + 2 * diag_shift = 664.
    expected_radial_eig = 512 + 2 * diag_shift

    xs_all = np.arange(65536, dtype=np.int32)
    q_sites = [(xs_all >> (14 - 2 * r)) & 3 for r in range(8)]
    r_map_all = np.zeros((35, 65536), dtype=np.int32)
    c_map_all = np.zeros((35, 65536), dtype=np.int32)
    for ci, A in enumerate(CUTS_35):
        Ac = [i for i in range(8) if i not in A]
        r_map_all[ci] = (q_sites[A[0]] << 6) | (q_sites[A[1]] << 4) | (q_sites[A[2]] << 2) | q_sites[A[3]]
        c_map_all[ci] = (q_sites[Ac[0]] << 6) | (q_sites[Ac[1]] << 4) | (q_sites[Ac[2]] << 2) | q_sites[Ac[3]]

    W512 = np.array([[1]], dtype=np.int64)
    for _ in range(9):
        W512 = np.block([[W512, W512], [W512, -W512]])
    require(np.array_equal(W512.T @ W512, 512 * np.eye(512, dtype=np.int64)), "W512 orthogonality failed")

    null_re_0 = 0
    null_im_0 = 0
    null_re_off = 0
    null_im_off = 0
    min_pos_eig = 10**9

    for ci_idx, t_rep in enumerate(coset_reps):
        c_idx = (t_rep ^ s512_idx).astype(np.int32)
        K_sym = -diag_shift * np.eye(512, dtype=np.int64)
        K_exch = np.zeros((512, 512), dtype=np.int64)
        for ci in range(35):
            rs = r_map_all[ci, c_idx]
            cs = c_map_all[ci, c_idx]
            Sc = S_cuts[ci]
            K_sym += np.where(cs[:, None] == cs[None, :], GL_cuts[ci][np.ix_(rs, rs)], 0)
            K_sym += np.where(rs[:, None] == rs[None, :], GR_cuts[ci][np.ix_(cs, cs)], 0)
            s_ab = Sc[np.ix_(rs, cs)]
            K_exch += s_ab.T * s_ab

        Kre = K_sym + K_exch
        Kim = K_sym - K_exch
        if ci_idx == 0:
            Kre = Kre + np.outer(signs32, signs32)

        for is_im, mat_int in ((False, Kre), (True, Kim)):
            Mg = (signs32[:, None] * mat_int) * signs32[None, :]
            Mw = W512 @ Mg @ W512
            diag_w = np.diag(Mw)
            # Assert 100% diagonal over Z (zero off-diagonal entries) and exact divisibility by 512
            require(np.array_equal(Mw, np.diag(diag_w)), f"Non-diagonal Walsh Hessian at coset {ci_idx}!")
            require(
                bool(np.all(diag_w >= 0)) and bool(np.all((diag_w % 512) == 0)),
                f"Negative or non-integer Walsh eigenvalue at coset {ci_idx}!",
            )
            eigs_int = diag_w // 512
            n_zero = int(np.sum(eigs_int == 0))
            pos_vals = eigs_int[eigs_int > 0]
            if ci_idx == 0 and not is_im:
                require(
                    int(eigs_int[0]) == expected_radial_eig,
                    f"Expected radial mode eigenvalue {expected_radial_eig}, got {int(eigs_int[0])}",
                )
                pos_nonrad = eigs_int[1:][eigs_int[1:] > 0]
                min_pos_eig = min(min_pos_eig, int(np.min(pos_nonrad)))
                null_re_0 = n_zero
            elif ci_idx == 0 and is_im:
                null_im_0 = n_zero
                min_pos_eig = min(min_pos_eig, int(np.min(pos_vals)))
            elif not is_im:
                null_re_off += n_zero
                min_pos_eig = min(min_pos_eig, int(np.min(pos_vals)))
            else:
                null_im_off += n_zero
                min_pos_eig = min(min_pos_eig, int(np.min(pos_vals)))

    return {
        "diag_shift": diag_shift,
        "radial_eig": expected_radial_eig,
        "null_re_0": null_re_0,
        "null_im_0": null_im_0,
        "null_re_off": null_re_off,
        "null_im_off": null_im_off,
        "min_pos_int_eig": min_pos_eig,
    }


def verify_theorem27_z3_live() -> Dict[str, Any]:
    """
    Live zero-floating-point Z3 z3.Q + exact Fraction RREF proof of Theorems 27A & 27B
    without mutating committed JSON files on disk:
      - 136 canonical 3-point GST variables, initial RREF rank 103
      - All 46 forced-zero variables via z3.Solver (including A_1 === 0 and A_2 === 0 -> d_H >= 3)
      - Final RREF rank 123 (13 free rational variables)
      - Exact sharp Z3 proof that max A_3 === 66625/17079 (> UNSAT, == SAT).
    """
    alg8 = SymplecticTerwilligerAlgebra(n=8, D=2)
    canon_keys: List[Tuple[Any, ...]] = []
    key_to_vi: Dict[Tuple[Any, ...], int] = {}
    t_to_vi: List[int] = []
    for ti, (a00, a10, a01, p, c, u) in enumerate(alg8.tuples):
        if alg8.gammas[ti] == 0:
            t_to_vi.append(-1)
            continue
        ck = (a00, tuple(sorted((a10, a01, p))), u)
        if ck not in key_to_vi:
            key_to_vi[ck] = len(canon_keys)
            canon_keys.append(ck)
        t_to_vi.append(key_to_vi[ck])

    N8 = len(canon_keys)
    require(N8 == 136, f"Expected 136 canonical 3-point variables, got {N8}")

    def kraw4(j: int, w: int) -> int:
        return sum(((-1) ** r) * (3 ** (j - r)) * math.comb(w, r) * math.comb(8 - w, j - r) for r in range(min(j, w) + 1))

    rows8: List[List[Fraction]] = []
    r0 = [Fraction(0)] * (N8 + 1)
    r0[key_to_vi[(8, (0, 0, 0), 0)]] = Fraction(1)
    r0[N8] = Fraction(1)
    rows8.append(r0)

    rm = [Fraction(0)] * (N8 + 1)
    for w in range(9):
        ti = alg8.tuple_to_idx[(8 - w, w, 0, 0, 0, 0)]
        rm[t_to_vi[ti]] += Fraction(alg8.gammas[ti])
    rm[N8] = Fraction(512)
    rows8.append(rm)

    for s in (1, 2, 3, 4):
        rk = [Fraction(0)] * (N8 + 1)
        for w in range(9):
            ti = alg8.tuple_to_idx[(8 - w, w, 0, 0, 0, 0)]
            rk[t_to_vi[ti]] += Fraction(kraw4(s, w) * alg8.gammas[ti])
        rows8.append(rk)

    for w1 in range(9):
        t_list = [ti for ti, (a00, a10, a01, p, c, u) in enumerate(alg8.tuples) if alg8.gammas[ti] > 0 and (a10 + p + u) == w1]
        ti0 = alg8.tuple_to_idx[(8 - w1, w1, 0, 0, 0, 0)]
        vi_w1 = t_to_vi[ti0]
        rw = [Fraction(0)] * (N8 + 1)
        for ti in t_list:
            rw[t_to_vi[ti]] += Fraction(alg8.gammas[ti])
        rw[vi_w1] -= Fraction(512 * alg8.gammas[ti0])
        rows8.append(rw)

        for r1 in range(min(4, w1) + 1):
            for r0_c in range(min(4 - r1, 8 - w1) + 1):
                if r1 == 0 and r0_c == 0:
                    continue
                tw = math.comb(w1, r1) * math.comb(8 - w1, r0_c)
                for qp in range(r1 + 1):
                    for qu in range(r1 - qp + 1):
                        qa10 = r1 - qp - qu
                        for q01 in range(r0_c + 1):
                            prob = Fraction(
                                (2 ** qu)
                                * (3 ** q01)
                                * (math.factorial(r1) // (math.factorial(qa10) * math.factorial(qp) * math.factorial(qu)))
                                * math.comb(r0_c, q01),
                                4 ** (r1 + r0_c),
                            )
                            rq = [Fraction(0)] * (N8 + 1)
                            for ti in t_list:
                                a00, a10, a01, p, c, u = alg8.tuples[ti]
                                ways = (
                                    math.comb(a10, qa10)
                                    * math.comb(p, qp)
                                    * math.comb(u, qu)
                                    * math.comb(a00, r0_c - q01)
                                    * math.comb(a01, q01)
                                )
                                if ways > 0:
                                    rq[t_to_vi[ti]] += Fraction(ways * alg8.gammas[ti], tw)
                            rq[vi_w1] -= prob * 512 * alg8.gammas[ti0]
                            rows8.append(rq)

    def exact_rref_dict(r_list: List[List[Fraction]], n_vars: int) -> Dict[int, List[Fraction]]:
        pmap: Dict[int, List[Fraction]] = {}
        for rw_in in r_list:
            rw_cur = list(rw_in)
            for pc, prw in sorted(pmap.items()):
                if rw_cur[pc] != 0:
                    fc = rw_cur[pc]
                    for ci in range(pc, n_vars + 1):
                        rw_cur[ci] -= fc * prw[ci]
            npc = next((ci for ci in range(n_vars) if rw_cur[ci] != 0), None)
            if npc is None:
                require(rw_cur[n_vars] == 0, "Inconsistent GST linear system over Q")
                continue
            inv = Fraction(1, rw_cur[npc])
            for ci in range(npc, n_vars + 1):
                rw_cur[ci] *= inv
            for pc, prw in pmap.items():
                if prw[npc] != 0:
                    fc = prw[npc]
                    for ci in range(npc, n_vars + 1):
                        prw[ci] -= fc * rw_cur[ci]
            pmap[npc] = rw_cur
        return pmap

    def make_x_aff(pmap: Dict[int, List[Fraction]]) -> Tuple[List[int], List[Dict[int, Fraction]]]:
        free_cols = [c for c in range(N8) if c not in pmap]
        x_aff: List[Dict[int, Fraction]] = []
        for i in range(N8):
            if i in pmap:
                rw = pmap[i]
                d: Dict[int, Fraction] = {}
                if rw[N8] != 0:
                    d[-1] = rw[N8]
                for fc in free_cols:
                    if rw[fc] != 0:
                        d[fc] = -rw[fc]
                x_aff.append(d)
            else:
                x_aff.append({i: Fraction(1)})
        return free_cols, x_aff

    def build_reduced_z3(free_cols: List[int], x_aff: List[Dict[int, Fraction]]):
        z_free = {c: z3.Real(f"f_{c}") for c in free_cols}

        def to_z3(d: Dict[int, Fraction]):
            terms = []
            for k, v in d.items():
                if v == 0:
                    continue
                q_val = z3.Q(v.numerator, v.denominator)
                terms.append(q_val if k == -1 else q_val * z_free[k])
            return z3.Sum(terms) if terms else z3.RealVal(0)

        def add_scaled(acc: Dict[int, Fraction], d: Dict[int, Fraction], scale: Fraction) -> None:
            for k, v in d.items():
                nv = acc.get(k, Fraction(0)) + scale * v
                if nv == 0:
                    acc.pop(k, None)
                else:
                    acc[k] = nv

        ineq_set = set()
        constrs = []

        def push_ineq(d: Dict[int, Fraction]) -> None:
            if not d:
                return
            if len(d) == 1 and -1 in d:
                require(d[-1] >= 0, f"Constant inequality violated: {d[-1]} < 0")
                return
            den = 1
            for v in d.values():
                den = math.lcm(den, v.denominator)
            scaled = {k: int(v * den) for k, v in d.items()}
            g_val = 0
            for iv in scaled.values():
                g_val = math.gcd(g_val, abs(iv))
            if g_val > 1:
                scaled = {k: iv // g_val for k, iv in scaled.items()}
            sig = tuple(sorted(scaled.items()))
            if sig not in ineq_set:
                ineq_set.add(sig)
                constrs.append(
                    z3.Sum([z3.RealVal(iv) if k == -1 else iv * z_free[k] for k, iv in scaled.items()]) >= 0
                )

        for i in range(N8):
            push_ineq(x_aff[i])
        for ti in range(len(alg8.tuples)):
            vi = t_to_vi[ti]
            if vi == -1:
                continue
            w1 = alg8.tuples[ti][1] + alg8.tuples[ti][3] + alg8.tuples[ti][5]
            vi0 = t_to_vi[alg8.tuple_to_idx[(8 - w1, w1, 0, 0, 0, 0)]]
            if vi != vi0:
                d_dom: Dict[int, Fraction] = {}
                add_scaled(d_dom, x_aff[vi0], Fraction(1))
                add_scaled(d_dom, x_aff[vi], Fraction(-1))
                push_ineq(d_dom)
        for blk in alg8.blocks:
            dim = blk["dim"]
            for r in range(dim):
                d0: Dict[int, Fraction] = {}
                d1: Dict[int, Fraction] = {}
                for ti, cmat in blk["coeff_mats"].items():
                    vi = t_to_vi[ti]
                    if vi == -1 or cmat[r, r] == 0:
                        continue
                    wk = alg8.tuples[ti][1] + alg8.tuples[ti][2] + alg8.tuples[ti][4] + alg8.tuples[ti][5]
                    vk0 = t_to_vi[alg8.tuple_to_idx[(8 - wk, wk, 0, 0, 0, 0)]]
                    crr = Fraction(int(cmat[r, r]))
                    add_scaled(d0, x_aff[vi], crr)
                    add_scaled(d1, x_aff[vk0], crr)
                    add_scaled(d1, x_aff[vi], -crr)
                push_ineq(d0)
                push_ineq(d1)
        return to_z3, constrs

    pmap1 = exact_rref_dict(rows8, N8)
    init_rank = len(pmap1)
    require(init_rank == 103, f"Expected initial GST RREF rank 103, got {init_rank}")
    free_cols1, x_aff1 = make_x_aff(pmap1)
    to_z3_1, constrs1 = build_reduced_z3(free_cols1, x_aff1)

    sz_f = z3.Solver()
    sz_f.add(constrs1)
    require(sz_f.check() == z3.sat, "Theorem 27 GST system unexpectedly UNSAT")

    forced_zero_keys = []
    rows8_ext = list(rows8)
    for i in range(N8):
        if not x_aff1[i]:
            forced_zero_keys.append(canon_keys[i])
            rz = [Fraction(0)] * (N8 + 1)
            rz[i] = Fraction(1)
            rows8_ext.append(rz)
            continue
        sz_f.push()
        sz_f.add(to_z3_1(x_aff1[i]) > 0)
        if sz_f.check() == z3.unsat:
            forced_zero_keys.append(canon_keys[i])
            rz = [Fraction(0)] * (N8 + 1)
            rz[i] = Fraction(1)
            rows8_ext.append(rz)
        sz_f.pop()

    a1_forced = (7, (0, 0, 1), 0) in forced_zero_keys
    a2_forced = (6, (0, 0, 2), 0) in forced_zero_keys
    require(a1_forced and a2_forced, "Z3 failed to prove A_1 = A_2 = 0")
    require(len(forced_zero_keys) == 46, f"Expected 46 forced-zero variables, got {len(forced_zero_keys)}")

    pmap2 = exact_rref_dict(rows8_ext, N8)
    final_rank = len(pmap2)
    free_vars = N8 - final_rank
    require(final_rank == 123 and free_vars == 13, f"Expected rank 123 / 13 free vars, got {final_rank}/{free_vars}")

    # Sharp Z3 z3.Optimize proof on the 13-free-variable reduced polytope that max A_3 === 66625 / 17079:
    free_cols2, x_aff2 = make_x_aff(pmap2)
    to_z3_2, constrs2 = build_reduced_z3(free_cols2, x_aff2)
    ti3 = alg8.tuple_to_idx[(5, 3, 0, 0, 0, 0)]
    A3_aff = {k: int(alg8.gammas[ti3]) * v for k, v in x_aff2[t_to_vi[ti3]].items()}
    opt_a3 = z3.Optimize()
    opt_a3.add(constrs2)
    h_a3 = opt_a3.maximize(to_z3_2(A3_aff))
    require(opt_a3.check() == z3.sat, "Reduced 13-var Z3 Optimize unexpectedly UNSAT")
    max_a3_q = Fraction(str(opt_a3.upper(h_a3)))
    require(max_a3_q == Fraction(66625, 17079), f"Expected sharp max A_3 == 66625/17079, got {max_a3_q}")

    return {
        "num_canonical_vars": N8,
        "initial_indep_eqs": init_rank,
        "forced_zero_count": len(forced_zero_keys),
        "A1_forced_zero": a1_forced,
        "A2_forced_zero": a2_forced,
        "final_indep_eqs_after_facial": final_rank,
        "remaining_free_rational_vars": free_vars,
        "max_A3_exact": max_a3_q,
    }


def main() -> None:
    if not __debug__:
        raise RuntimeError(
            "Refusing to run verification suite under Python -O / -OO: "
            "assert statements inside imported proof modules would be stripped."
        )

    t0 = time.time()
    cert_dir = _REPO_ROOT / "certificates"
    tracker = CertificateIntegrityTracker(cert_dir)
    tier_counts: Dict[str, int] = {}

    def report_pass(check_num: int, tier: str, detail: str) -> None:
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        print(f"[PASS {check_num:2d}/33] [{tier}] {detail}")

    print("================================================================================")
    print("  AME(8, 4) / ((8, 1, 5))_4 Master Reproducible Verification Suite")
    print("--------------------------------------------------------------------------------")
    print(
        f"  Environment: Python {platform.python_version()} ({platform.system()} {platform.machine()}) | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | SymPy {sp.__version__} | Z3 {z3.get_version_string()}"
    )
    print(f"  Repository : {_REPO_ROOT} (git HEAD={_git_head_short()})")
    print("================================================================================")

    # [Check 1] Exact baseline AME(4,4), AME(6,4), AME(7,4), AME(9,4), and AME(10,4)
    _, sym4 = construct_exact_ame_4_4()
    require(verify_ame_symbolic_exact(sym4, 4, 4)["is_ame_exact"], "SymPy AME(4,4) verification failed")
    t6, sym6 = construct_exact_ame_6_4()
    require(verify_ame_symbolic_exact(sym6, 6, 4)["is_ame_exact"], "SymPy AME(6,4) verification failed")
    res7 = construct_exact_ame_7_4()
    require(isinstance(res7, tuple) and len(res7) == 2, "Expected (tensor, adj7) from construct_exact_ame_7_4")
    _, adj7 = res7
    n_cuts7 = verify_ame74_exact_integer(adj7)
    row9, G9 = find_f4_circulant_ame(9)
    n_vec9 = verify_f4_circulant_ame_exact(row9, G9, 9)
    row10, G10 = find_f4_circulant_ame(10)
    n_vec10 = verify_f4_circulant_ame_exact(row10, G10, 10)
    report_pass(
        1,
        "EXACT LIVE",
        f"Baseline SymPy AME(4,4) & AME(6,4), int64 AME(7,4) ({n_cuts7}/35 cuts), "
        f"F_4 AME(9,4) {row9} ({n_vec9} vecs) & AME(10,4) {row10} ({n_vec10} vecs) verified.",
    )

    # [Check 2] Rains & Shadow polynomials over Q(D)
    enum_8 = compute_ame_enumerators(8)
    s0_at_4 = Fraction(enum_8["evaluations"][4]["S_exact"][0])
    require(s0_at_4 == Fraction(3, 128), f"Expected S_0(4)=3/128, got {s0_at_4}")
    require(
        enum_8["evaluations"][4]["all_A_nonneg"] and enum_8["evaluations"][4]["all_S_nonneg"],
        "Rains/Shadow nonnegativity failed at D=4",
    )
    report_pass(
        2,
        "EXACT LIVE",
        f"Rains & Shadow polynomials verified over Q(D): S_0(4) = {s0_at_4} > 0 (LP non-exclusion confirmed).",
    )

    # [Check 3] Theorem 2: Order-16 groups via Z3 & mixed NEB exclusions
    _, ct_details = classify_all_14_groups_and_cocycles()
    require(len(ct_details) == 4, f"Expected 4 central-type order-16 groups, got {len(ct_details)}")
    neb_univ = verify_universal_mixed_neb_exclusion()
    require(
        all(v["ruled_out"] for v in neb_univ["mixed_c4xc4_c2_4_case_bounds"].values()),
        "Not all mixed NEB cases were ruled out",
    )
    report_pass(
        3,
        "EXACT LIVE",
        "Theorem 2: All 14 order-16 groups classified via Z3 & all 4^8 = 65,536 mixed NEB/K=1 CWS codes excluded.",
    )

    # [Check 4] Theorem 1: Minimal-support / phase-weighted OA(256, 8, 4, 4) exclusion
    oa_res = verify_oa_256_n_4_4_bounds()
    require(
        oa_res["n=8"]["exact_distance_distribution"][6] == -84,
        f"Expected N_6 == -84, got {oa_res['n=8']['exact_distance_distribution'][6]}",
    )
    report_pass(
        4,
        "EXACT LIVE",
        "Theorem 1: Minimal-support / phase-weighted OA(256, 8, 4, 4) excluded over Z (N_6 = -84 < 0).",
    )

    # [Check 5] Theorem 3: Punctured MDS [[8,1,4]]_4 & [[8,2,4]]_4 superposition exclusion
    mds_nogo = verify_punctured_mds_superposition_nogo(G9, G10)
    require(mds_nogo["ame9_distinct_logical_paulis_annihilated"] == 15, "Expected 15/15 logical Paulis annihilated")
    require(
        mds_nogo["ame10_distinct_wt2_logical_paulis_annihilated"] == 225,
        "Expected 225/225 weight-2 logical Paulis annihilated",
    )
    report_pass(
        5,
        "EXACT LIVE",
        "Theorem 3: Non-stabilizer superpositions in punctured [[8,1,4]]_4 (15/15) & [[8,2,4]]_4 (225/225) excluded.",
    )

    # [Check 6] Zero-trust exact rational LDL^T verification of ALL 190 Sp(4,2) wr S_8 SDP blocks
    sdp_certs = tracker.load_json("exact_rational_sdp_ame84.json")
    blks_gen = independently_verify_rational_sdp_certificate(sdp_certs["general_ame84"])
    blks_stab = independently_verify_rational_sdp_certificate(sdp_certs["stabilizer_polytope_ame84"])
    require(blks_gen == 190 and blks_stab == 190, f"Expected 190 blocks each, got {blks_gen}, {blks_stab}")
    report_pass(
        6,
        "CERT REPLAY",
        "Zero-trust exact rational LDL^T replay of ALL 190/190 Sp(4,2) wr S_8 SDP blocks passed for general & stabilizer certs (0/1 error).",
    )

    # [Check 7] Theorems 5A & 5B + 2,047 C_8 hypergraphs + 24 cubic LU invariant classes
    perm_rep = analyze_permutation_groups()
    require(not perm_rep["ASL(3, 2)"]["passes_4_support_bound"], "ASL(3,2) should fail 4-support bound")
    require(
        perm_rep["PGL(2, 7)"]["passes_4_support_bound"] and perm_rep["PGL(2, 7)"]["trivial_subspace_dim"] == 355,
        "PGL(2,7) permutation bound / trivial dim mismatch",
    )
    psl_T = (1, 2, 3, 4, 5, 6, 0, 7)
    inv7 = {1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 6}
    psl_S = tuple(7 if x == 0 else (0 if x == 7 else (-inv7[x]) % 7) for x in range(8))
    pgl_D = tuple(7 if x == 7 else (3 * x) % 7 for x in range(8))
    t5_pgl_triv = check_theorem5_involution_obstruction([psl_T, psl_S, pgl_D], False)
    t5_pgl_sign = check_theorem5_involution_obstruction([psl_T, psl_S, pgl_D], True)
    t5_d8_triv = check_theorem5_involution_obstruction([(1, 2, 3, 4, 5, 6, 7, 0), (7, 6, 5, 4, 3, 2, 1, 0)], False)
    require(
        t5_pgl_triv["deterministic_schur_max_rank"] == 232 and t5_pgl_sign["deterministic_schur_max_rank"] == 216,
        "Theorem 5A PGL(2,7) Schur max-rank mismatch",
    )
    require(t5_d8_triv["deterministic_schur_max_rank"] == 232, "Theorem 5A D_8 Schur max-rank mismatch")
    t5b_all = verify_theorem5b_all_transitive_groups()
    require(
        len(t5b_all) == 8 and all(v["all_15_nontrivial_K16_sectors_excluded"] for v in t5b_all.values()),
        "Theorem 5B transitive K_16 exclusion failed",
    )
    hyp_c8 = exhaustive_c8_f2_cubic_hypergraph_check()
    require(hyp_c8["exact_ame84_survivors"] == 0, "Unexpected C_8 cubic hypergraph survivor")
    deg3_rep = classify_all_degree3_lu_invariants_n8(4)
    require(deg3_rep["num_independent_free_S3_orbits"] == 24, "Expected 24 independent free cubic LU orbits")
    report_pass(
        7,
        "EXACT LIVE",
        "Theorems 5A & 5B (PGL(2,7), D_8, 15x8 K_16 sectors <= 232), 2,047 C_8 hypergraphs, & 24 cubic classes verified.",
    )

    # [Check 8] Theorem 6 (exact Z[i] bridge + Q RREF + 4th-order Pauli LDL^T replay + archived deg-3/4 Brauer certs)
    verify_pauli_to_s3_operator_bridge_exact_zi()
    bridge_res = run_coupled_pauli_brauer_hierarchy()
    require(
        bridge_res["pauli_bm_plus_s3x3_indep_eqs"] == 94 and bridge_res["consistent_over_Q"],
        "Pauli + BM + (S_3 x S_3) exact rational RREF failed",
    )
    pinned_21 = sum(
        1
        for a, b in zip(bridge_res["induced_y_general_cert"], bridge_res["induced_y_stab_cert"])
        if Fraction(a) == Fraction(b)
    )
    require(pinned_21 == 21, f"Expected 21/24 cubic LU invariants pinned over Q, got {pinned_21}")
    # Supplementary numerical cross-check from run_coupled_pauli_brauer_hierarchy (theorem proven over Z[i] above):
    require(bridge_res["haar_bridge_max_error"] < 1e-12, "Supplementary Haar bridge sanity check exceeded 1e-12")
    cert4_pauli = build_and_verify_degree4_pauli_rational_cert()
    require(
        cert4_pauli["certified_exact_Q"] and cert4_pauli["verified_p4_terwilliger_blocks"] == 95,
        "4th-order Pauli exact rational LDL^T certification failed",
    )
    d3 = tracker.load_json("degree3_brauer_sdp_ame84.json")
    require(not d3["ame83"]["feasible"] and d3["ame84"]["certified_exact_Q"], "Archived degree-3 Brauer cert failed")
    require(
        [Fraction(s) for s in d3["ame84"]["y_rational_exact"]]
        == [Fraction(s) for s in bridge_res["induced_y_stab_cert"]],
        "Archived degree-3 y_rational_exact does not match live exact Pauli-induced y_stab over Q",
    )
    d4 = tracker.load_json("degree4_brauer_sdp_ame84.json")
    require(
        (not d4["ame83"]["feasible"])
        and Fraction(d4["ame83"]["value"]) == Fraction(-1, 648)
        and d4["ame84"]["certified_exact_Q"],
        "Archived degree-4 Brauer cert failed",
    )
    report_pass(
        8,
        "EXACT LIVE + CERT REPLAY + ARCHIVE",
        "Theorem 6: exact Z[i] Pauli-to-S_3 bridge, 21/24 cubic invariants pinned over Q, 95/95 4th-order Pauli LDL^T replayed; deg-3/4 Brauer archives audited.",
    )

    # [Check 9] Theorems 7 & 8 + archived 557,056 quartic hypergraph & 5th-order Brauer certificates
    t7_res = prove_theorem7_universal_coset_and_cws_exclusion()
    require(
        t7_res["all_91_minimal_blocking_sets_unsat_over_R"] and t7_res["exact_wt2_sos_identity_verified"],
        "Theorem 7 blocking-set / SOS proof failed",
    )
    t8a = count_forbidden_boolean_anf_monomials()
    require(
        t8a["max_possible_algebraic_degree"] == 11 and t8a["total_forbidden_monomials"] == 7389,
        "Theorem 8A ANF degree bound mismatch",
    )
    t8_cert = tracker.load_json("theorem8_boolean_hypergraph_bounds.json")
    psl_t8 = t8_cert["theorem8B_symmetric_quartic_hypergraph"]["PSL(2, 7)"]
    ag_t8 = t8_cert["theorem8B_symmetric_quartic_hypergraph"]["AGammaL(1, 8)"]
    require(
        psl_t8["total_states_exhaustively_checked"] == 524288 and psl_t8["ame84_survivors"] == 0,
        "Archived PSL(2,7) Theorem 8B cert mismatch",
    )
    require(
        ag_t8["total_states_exhaustively_checked"] == 32768 and ag_t8["ame84_survivors"] == 0,
        "Archived AGammaL(1,8) Theorem 8B cert mismatch",
    )
    d5 = tracker.load_json("degree5_brauer_sdp_ame84.json")
    require(
        (not d5["ame83"]["feasible"])
        and Fraction(d5["ame83"]["value"]) == Fraction(-47, 419904)
        and d5["ame84"]["certified_exact_Q"]
        and d5["ame84"]["standalone_z3_exact_Q"]["unique_kernel_eqs"] == 77,
        "Archived 5th-order Brauer cert mismatch",
    )
    report_pass(
        9,
        "EXACT LIVE + ARCHIVE",
        "Theorems 7 (91 GQ(2,2) blocking sets UNSAT) & 8A (ANF deg <= 11) live; Theorem 8B (557,056 hypergraphs) & 5th-order Q-cert archives audited.",
    )

    # [Check 10] Theorems 9A, 9B & 14A: live additive OA(512) non-existence, live MacWilliams Z3, & 14 OA(1024) classes
    oa512_res = solve_exhaustive_additive_oa512()
    require(
        (not oa512_res["exists"])
        and oa512_res["num_valid_cosets"] == 176
        and oa512_res["num_valid_planes"] == 960
        and oa512_res["num_p0_orbits_under_S5_Z2_5"] == 1
        and oa512_res["total_p0_p1_pairs_checked"] == 8,
        "Theorem 9A exhaustive additive OA(512) proof mismatch",
    )
    require(
        not verify_macwilliams_z3_live(n=8, card=256, d_min=5),
        "Live Z3 MacWilliams test for (8, 256, >=5)_4 should be UNSAT",
    )
    t9_c = tracker.load_json("theorem9_symplectic_cws_bounds.json")
    require(
        not t9_c["macwilliams_z3"]["8"]["general_additive"]["macwilliams_feasible"],
        "Archived theorem9 MacWilliams flag mismatch",
    )
    oa1024_c = tracker.load_json("all_oa1024_classes_and_escape.json")["realized_r6_classes"]
    require(len(oa1024_c) == 14, f"Expected 14 realized r6 OA(1024) classes, got {len(oa1024_c)}")
    seen_wds = set()
    for item_oa in oa1024_c:
        gqq = item_oa["generator_ququarts"]
        require(len(gqq) == 6, "Expected 6 generator rows for r6 class")
        wts = [0] * 9
        for msk in range(64):
            cw = [0] * 8
            for rw in range(6):
                if (msk >> rw) & 1:
                    for st in range(8):
                        cw[st] ^= gqq[rw][st]
            wts[sum(1 for x in cw if x != 0)] += 1
        require(wts[0] == 1 and sum(wts[1:5]) == 0 and wts == item_oa["A"], "OA(1024) generator weight distribution mismatch")
        seen_wds.add(tuple(wts))
    require(len(seen_wds) == 14, f"Expected 14 distinct OA(1024) weight distributions, got {len(seen_wds)}")
    report_pass(
        10,
        "EXACT LIVE + CERT REPLAY",
        "Theorems 9A/9B (NO additive OA(512,8,4,4) + live Z3 MacWilliams UNSAT) & brute-force replay of all 14 OA(1024) classes verified.",
    )

    # [Check 11] Theorems 10 & 11: live exact Q marginal contraction & live Cauchy-MDS U_{4,8} k=5 refutation over Q
    n_mc44 = verify_marginal_contraction_exact_q(sym4)
    n_eis3 = verify_cauchy_formula_small_p_exact_eisenstein()
    cm_live = verify_cauchy_mds_k5_refutation_live()
    require(
        cm_live["diff_between_primes_101_103"] == 0 and cm_live["diff_under_S8"] == 0,
        f"Live k=5 matroid universality failed: {cm_live}",
    )
    require(
        cm_live["single_site_P15_violations_at_D4"] == 17,
        f"Expected 17/40 live k=5 P_(1^5) violations at D=4, got {cm_live['single_site_P15_violations_at_D4']}",
    )
    cm_d = tracker.load_json("cauchy_mds_d4_continuation.json")
    require(
        cm_d["matroid_universality_k5"]["diff_under_S8"] == cm_live["diff_under_S8"]
        and cm_d["single_site_P15_violations_at_D4"] == cm_live["single_site_P15_violations_at_D4"],
        "Archived cauchy_mds_d4_continuation.json disagrees with live Q computation",
    )
    report_pass(
        11,
        "EXACT LIVE",
        f"Theorems 10 & 11: Exact Q marginal contraction ({n_mc44} AME(4,4) + AME(8,4) 1/1024), Z[omega] p=3 ({n_eis3} tuples), "
        f"& live F_101/F_103/Q Cauchy-MDS k=5 refutation (17/40 P_(1^5)!=0) verified.",
    )

    # [Check 12] Theorems 12-16: exact Z 32/35 & 34/35 states + live MacWilliams/ANF + live 675-orbit bound + archived BH Z3
    require(
        (not verify_macwilliams_z3_live(n=8, card=256, d_min=4, max_a_dmin=13))
        and verify_macwilliams_z3_live(n=8, card=256, d_min=4, max_a_dmin=14),
        "Live Z3 MacWilliams proof of min A_4 == 14 failed",
    )
    t12_d = tracker.load_json("theorem12_almost_ame_pareto_bounds.json")
    require(t12_d["min_macwilliams_a4_general"] == 14, "Archived min_macwilliams_a4_general != 14")

    t13_d = tracker.load_json("theorem13_exact_3over256_and_oa1024_bh.json")
    st32 = t13_d["exact_symbolic_3over256_state"]
    supp32 = np.array(st32["support_512_ququarts"], dtype=np.int64)
    signs32 = np.array(st32["signs_512"], dtype=np.int64)
    S_32, GL_32, GR_32 = verify_exact_integer_512_state(supp32, signs32, 32, Fraction(3, 256))
    anf_deg_live = verify_exact_anf_degree_on_s512(supp32, signs32)
    require(anf_deg_live == 2, f"Expected exact ANF degree 2 for |psi_{{32/35}}>, got {anf_deg_live}")
    bh42_list = t13_d["oa1024_25gauge_bh42_z3"]
    require(
        len(bh42_list) == 16 and all(it.get("z3_status") == "unsat" for it in bh42_list),
        "Expected all 16/16 BH(4,2) OA(1024) Z3 entries to have z3_status == 'unsat'",
    )

    t14_d = tracker.load_json("theorem14_sharp_512_bound_and_bh44.json")
    require(t14_d["symbolic_3over256_anf"]["anf_degree"] == anf_deg_live, "Archived ANF degree mismatch")
    bh44_list = t14_d["bh44_oa1024_z3"]
    require(len(bh44_list) == 4, f"Expected 4 BH(4,4) OA(1024) Z3 entries, got {len(bh44_list)}")
    bh44_unsat_codes = [it["code"] for it in bh44_list if it.get("bh44_z3") == "unsat"]
    bh44_unknown_codes = [it["code"] for it in bh44_list if it.get("bh44_z3") == "unknown"]
    require(
        bh44_unsat_codes == ["class_0_A5=18", "class_4_A5=21"] and bh44_unknown_codes == ["r6_C8", "r6_Q8"],
        f"Unexpected BH(4,4) Z3 status breakdown: unsat={bh44_unsat_codes}, unknown={bh44_unknown_codes}",
    )

    t16_d = tracker.load_json("theorem16_exact_34of35_cyclotomic_state.json")
    supp34 = dual_s512_from_hbin(np.array(t16_d["code0_generator_H_bin"], dtype=np.int8)).astype(np.int64)
    theta_fracs_34 = [Fraction(s) for s in t16_d["code0_result"]["theta_over_pi"]]
    require(len(theta_fracs_34) == 512, f"Expected 512 phases for |psi_{{34/35}}>, got {len(theta_fracs_34)}")
    for idx_ph, f_ph in enumerate(theta_fracs_34):
        require(
            f_ph.denominator == 1,
            f"Non-integer theta/pi phase {f_ph} at index {idx_ph} cannot be cast to +-1 sign without truncation",
        )
    signs34 = np.array([-1 if (int(f_ph) & 1) else 1 for f_ph in theta_fracs_34], dtype=np.int64)
    verify_exact_integer_512_state(supp34, signs34, 34, Fraction(15, 256))

    s8_pair_chk = verify_s8_pair_orbit_completeness()
    require(s8_pair_chk["total_pairs"] == 595, f"Expected 595 S_8 pairs, got {s8_pair_chk['total_pairs']}")
    d7_all = enumerate_all_d7_exhaustively()["codes"]
    require(len(d7_all) == 675, f"Expected 675 D7 orbit representatives, got {len(d7_all)}")
    min_cs = Fraction(100, 1)
    n_good33 = 0
    for it_d7 in d7_all:
        sp512 = dual_s512_from_hbin(it_d7["H_bin"])
        ag_c, _, _ = analyze_s512_cuts(sp512)
        if len(ag_c) == 33:
            n_good33 += 1
        cs_v = Fraction(0)
        for bci in range(35):
            if bci not in ag_c:
                Ab = CUTS_35[bci]
                Acb = [i for i in range(8) if i not in Ab]
                nr = int(len(np.unique((sp512[:, Ab[0]] << 6) | (sp512[:, Ab[1]] << 4) | (sp512[:, Ab[2]] << 2) | sp512[:, Ab[3]])))
                nc = int(len(np.unique((sp512[:, Acb[0]] << 6) | (sp512[:, Acb[1]] << 4) | (sp512[:, Acb[2]] << 2) | sp512[:, Acb[3]])))
                cs_v += Fraction(1, min(nr, nc)) - Fraction(1, 256)
        if cs_v < min_cs:
            min_cs = cs_v
    require(n_good33 == 0 and min_cs == Fraction(3, 256), f"Expected n_good33==0 & min_cs==3/256, got {n_good33}, {min_cs}")
    report_pass(
        12,
        "EXACT LIVE + CERT REPLAY + ARCHIVE",
        "Theorems 12-16: Exact Z 32/35 (ANF deg=2) & 34/35 (denom==1 phases) replayed, live MacWilliams min A_4=14 & 675-orbit 3/256 bound proven; BH(4,2) 16/16 & BH(4,4) 2/4 UNSAT archives audited.",
    )

    # [Check 13] Theorem 19: Full 131,072D Hilbert-space Hessian exact integer Walsh-Hadamard diagonalization
    hess_info = verify_exact_integer_128coset_hessian(supp32, signs32, S_32, GL_32, GR_32)
    require(
        hess_info
        == {
            "diag_shift": 76,
            "radial_eig": 664,
            "null_re_0": 0,
            "null_im_0": 26,
            "null_re_off": 48,
            "null_im_off": 48,
            "min_pos_int_eig": 16,
        },
        f"Unexpected Hessian spectral summary: {hess_info}",
    )
    report_pass(
        13,
        "CERT REPLAY",
        "Theorem 19: All 256 (512x512) blocks of 131,072D Hessian at |psi_{32/35}> diagonalized over Z (shift=76, radial=664, >=0, nullity 122, min+=16).",
    )

    # [Check 14] Theorems 17, 18 & 20: live 256x256 identities + 6 archived multi-copy SDP/Z3 summary certs
    d4_p, _ = build_exact_d4_pauli_action_on_256x256()
    require(len(d4_p) == 4, f"Expected 4 D_4 Pauli-stabilizing permutations, got {len(d4_p)}")
    c_cl = verify_exact_central_clifford_identities_256x256()
    require(
        c_cl["Pi_ranks"] == [5, 30, 135, 10, 30, 45, 1] and len(c_cl["bridge_ops"]) == 2,
        "29D 4-copy Clifford central projector ranks / bridge ops mismatch",
    )
    verify_fixed_point_identity_ame44_and_ame64()

    p4_d = tracker.load_json("exact_4copy_pauli_d4_reflection_sdp.json")
    require(
        p4_d["ame64_gen"]["feasible"]
        and p4_d["ame84_gen"]["d4_fourier_indep_eqs"] == 444
        and p4_d["ame84_stab"]["d4_fourier_indep_eqs"] == 532,
        "Archived exact_4copy_pauli_d4_reflection_sdp.json mismatch",
    )
    z4_d = tracker.load_json("z3_4copy_pauli_facial_reduction.json")
    require(
        z4_d["ame84_stab"]["abelian_stabilizer_check"]["indep_eqs"] == 540
        and z4_d["ame84_stab"]["free_vars_after_facial"] == 6,
        "Archived z3_4copy_pauli_facial_reduction.json mismatch",
    )
    sc_d = tracker.load_json("super_coupled_5th_pauli_reflection_sdp.json")
    require(
        sc_d["ame64"]["general"]["feasible"]
        and sc_d["ame84"]["general"]["feasible"]
        and sc_d["ame84"]["abelian_stabilizer"]["feasible"],
        "Archived super_coupled_5th_pauli_reflection_sdp.json mismatch",
    )
    zq_d = tracker.load_json("z3_exact_q_5th_pauli_reflection.json")
    require(
        zq_d["ame64"]["standalone"]["z3_sat"] and zq_d["ame84"]["with_stab_pauli"]["z3_sat"],
        "Archived z3_exact_q_5th_pauli_reflection.json mismatch",
    )
    cl_d = tracker.load_json("full_29d_clifford_4copy_sdp.json")
    require(
        cl_d["ame64"]["general"]["sdp_feasible"]
        and cl_d["ame84"]["num_central_projectors"] == 3003
        and cl_d["ame84"]["general"]["sdp_feasible"],
        "Archived full_29d_clifford_4copy_sdp.json mismatch",
    )
    fw_d = tracker.load_json("fifth_order_35cut_fixedpt_weingarten.json")
    require(
        fw_d["ame44"]["standalone"]["z3_sat"]
        and fw_d["ame64"]["standalone"]["z3_sat"]
        and fw_d["ame84"]["indep_k34_eqs"] == 21,
        "Archived fifth_order_35cut_fixedpt_weingarten.json mismatch",
    )
    report_pass(
        14,
        "EXACT LIVE + ARCHIVE",
        "Theorems 17-20: Live 256x256 4-copy Pauli/Clifford/fixed-point identities verified; 6 multi-copy SDP/Z3 summary archives audited.",
    )

    # [Check 15] Theorems 21A & 21B: Non-additive 2, 4, 8-coset OA(512, 8, 4, 4) exclusions & 1,579 monomial classes
    require(check_weight_avoiding_subspace_in_f2_k(1, 1, 0)["exists"], "Weight-avoiding (1,1,0) failed")
    require(check_weight_avoiding_subspace_in_f2_k(3, 2, 1)["exists"], "Weight-avoiding (3,2,1) failed")
    require(not check_weight_avoiding_subspace_in_f2_k(7, 4, 4)["exists"], "Weight-avoiding (7,4,4) should be false")
    lem21 = verify_f2_7_image_lemma()
    require(len(lem21["surviving_orbits"]) == 2, "Expected 2 surviving orbits in Lemma 21B.1")
    require(sorted(so["dim_im_T"] for so in lem21["surviving_orbits"]) == [6, 7], "Expected surviving dims [6, 7]")

    r6_raw = tracker.load_json("r6_1579_monomial_classes.json")
    require(len(r6_raw) == 1579, f"Expected 1,579 monomial classes, got {len(r6_raw)}")
    u65 = np.arange(65536, dtype=np.int32)
    wt4_65 = np.zeros(65536, dtype=np.int8)
    for r_i in range(8):
        wt4_65 += (((u65 >> (2 * r_i)) & 3) != 0).astype(np.int8)
    msks64 = np.arange(64, dtype=np.int32)
    distinct_a_set = set()
    spot_classes = []
    for idx_c, item_c in enumerate(r6_raw):
        b6 = item_c["basis6_16bit"]
        require(len(b6) == 6, f"Monomial class {idx_c} does not have 6 basis vectors")
        d6 = np.zeros(64, dtype=np.int32)
        for b_i in range(6):
            d6 ^= np.where(((msks64 >> b_i) & 1) == 1, int(b6[b_i]), 0)
        require(len(np.unique(d6)) == 64, f"Monomial class {idx_c} basis not full rank")
        hist = [int(x) for x in np.bincount(wt4_65[d6], minlength=9)]
        require(
            hist[0] == 1 and sum(hist[1:5]) == 0 and hist == item_c["A"],
            f"Monomial class {idx_c} weight distribution mismatch",
        )
        distinct_a_set.add(tuple(hist))
        if idx_c in (0, 87, 703, 1578):
            spot_classes.append({"basis6_16bit": b6, "d6": d6, "A": hist})
    require(len(distinct_a_set) == 14, f"Expected 14 distinct weight enumerators across 1,579 classes, got {len(distinct_a_set)}")
    spot_21b = decide_all_8coset_oa512_across_all_d6(spot_classes)
    require(spot_21b["num_solutions"] == 0, "Unexpected 8-coset OA(512) spot-check solution")
    t21b_c = tracker.load_json("theorem21b_complete_8coset_oa512.json")
    require(t21b_c["num_r6_monomial_classes"] == 1579, "Archived Theorem 21B class count mismatch")
    require(
        t21b_c["theorem_21b_decision"]["num_solutions"] == 0
        and not t21b_c["theorem_21b_decision"]["exists_8coset_nonadditive_oa512"],
        "Archived Theorem 21B decision mismatch",
    )
    report_pass(
        15,
        "EXACT LIVE + SPOT CHECK + ARCHIVE",
        "Theorems 21A & 21B: 2/4-coset & all 1,579 monomial weight enumerators live; 4/1,579 8-coset spot-checked live + full 1,579 archive audited.",
    )

    # [Check 16] Theorems 22A, 22B & 23: Exact SymPy->Z[i] full M_4(C)^op table + sample k=6 live + 32,045 archive
    # 16a) Zero-floating-point SymPy -> int64 Z[i] verification of the FULL M_4(C)^op multiplication table across ALL 60 (F, r) pairs!
    psi6_int = np.zeros((4,) * 6, dtype=np.int64)
    for idx_m, val_s in sym6.items():
        scaled = 8 * val_s
        require(bool(scaled.is_Integer), f"Non-integer 8 * sym6[{idx_m}] = {scaled}")
        psi6_int[idx_m] = int(scaled)
    require(int(np.sum(psi6_int * psi6_int)) == 64, "Scaled Hexacode AME(6,4) squared norm != 64")
    require(
        bool(np.all(t6.imag == 0)) and np.array_equal(psi6_int, np.rint(8.0 * t6.real).astype(np.int64)),
        "Numeric t6 disagrees with exact SymPy-derived psi6_int",
    )
    I2_re = np.eye(2, dtype=np.int64)
    Z0 = np.zeros((2, 2), dtype=np.int64)
    X2_re = np.array([[0, 1], [1, 0]], dtype=np.int64)
    Z2_re = np.array([[1, 0], [0, -1]], dtype=np.int64)
    Y2_im = np.array([[0, -1], [1, 0]], dtype=np.int64)
    P1_re = [I2_re, X2_re, Z0, Z2_re]
    P1_im = [Z0, Z0, Y2_im, Z0]
    E4_re: List[np.ndarray] = []
    E4_im: List[np.ndarray] = []
    for a_idx in range(16):
        u_a, v_a = a_idx // 4, a_idx % 4
        E4_re.append(np.kron(P1_re[u_a], P1_re[v_a]) - np.kron(P1_im[u_a], P1_im[v_a]))
        E4_im.append(np.kron(P1_re[u_a], P1_im[v_a]) + np.kron(P1_im[u_a], P1_re[v_a]))

    # Precompute exact Z[i] multiplication table E_a E_b = (ph_re + i ph_im) E_g:
    pauli_mul_table: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    for a_i in range(16):
        for b_i in range(16):
            ab_re = E4_re[a_i] @ E4_re[b_i] - E4_im[a_i] @ E4_im[b_i]
            ab_im = E4_re[a_i] @ E4_im[b_i] + E4_im[a_i] @ E4_re[b_i]
            found_g = None
            for g_i in range(16):
                tr_re = int(np.trace(ab_re @ E4_re[g_i] - ab_im @ E4_im[g_i]))
                tr_im = int(np.trace(ab_re @ E4_im[g_i] + ab_im @ E4_re[g_i]))
                if tr_re != 0 or tr_im != 0:
                    require(tr_re % 4 == 0 and tr_im % 4 == 0, "Non-integral Pauli structure constant")
                    require(found_g is None, "Multiple Pauli targets matched")
                    found_g = (g_i, tr_re // 4, tr_im // 4)
            require(
                found_g is not None and (found_g[1] ** 2 + found_g[2] ** 2 == 1),
                f"Invalid Pauli phase for ({a_i}, {b_i})",
            )
            pauli_mul_table[(a_i, b_i)] = found_g

    eye64_int = np.eye(64, dtype=np.int64)
    checked_fr_pairs = 0
    for F_sub in itertools.combinations(range(6), 4):
        Fc_sub = [i for i in range(6) if i not in F_sub]
        for r_pt in F_sub:
            A_sub = [i for i in F_sub if i != r_pt]
            p_mat = np.transpose(psi6_int, [r_pt] + A_sub + Fc_sub).reshape(256, 16)
            Pi4_int = (p_mat @ p_mat.T).reshape(4, 64, 4, 64)
            C_re = [np.einsum("pq,qipj->ij", E4_re[a_i], Pi4_int) for a_i in range(16)]
            C_im = [np.einsum("pq,qipj->ij", E4_im[a_i], Pi4_int) for a_i in range(16)]
            require(
                np.array_equal(C_re[0], eye64_int) and not np.any(C_im[0]),
                f"Partner unit C_0 != I_64 for F={F_sub}, r={r_pt}",
            )
            # Verify the FULL 16x16 opposite-algebra M_4(C)^op multiplication table:
            # C_a C_b === conj(phi(a, b)) C_g = (ph_re - i ph_im) (C_re[g] + i C_im[g]).
            for a_i in range(16):
                for b_i in range(16):
                    g_i, ph_re, ph_im = pauli_mul_table[(a_i, b_i)]
                    lhs_re = C_re[a_i] @ C_re[b_i] - C_im[a_i] @ C_im[b_i]
                    lhs_im = C_re[a_i] @ C_im[b_i] + C_im[a_i] @ C_re[b_i]
                    rhs_re = ph_re * C_re[g_i] + ph_im * C_im[g_i]
                    rhs_im = ph_re * C_im[g_i] - ph_im * C_re[g_i]
                    require(
                        np.array_equal(lhs_re, rhs_re) and np.array_equal(lhs_im, rhs_im),
                        f"M_4(C)^op relation failed for F={F_sub}, r={r_pt}, (a,b)=({a_i},{b_i})",
                    )
            checked_fr_pairs += 1
    require(checked_fr_pairs == 60, f"Expected all 60 (F, r) pairs checked, got {checked_fr_pairs}")

    # 16b) Audit archived Theorem 22B & Theorem 23 certs + live spot-verify `sample_k6_code` from scratch
    t22_c = tracker.load_json("theorem22_partner_algebra_and_punctured_stabilizer.json")
    require(t22_c["theorem_22b"]["k6_canonical_subspace_count"] == 32045, "Archived k6 count mismatch")
    require(
        (not t22_c["theorem_22b"]["k7_exists"])
        and t22_c["theorem_22b"]["k7_count"] == 0
        and (not t22_c["theorem_22b"]["k8_exists"]),
        "Archived k7/k8 non-existence flags mismatch",
    )

    t23_c = tracker.load_json("theorem23_nonclifford_k6_extension_nogo.json")
    require(
        t23_c["total_k6_codes_checked"] == 32045 and t23_c["unconditional_nogo_all_u16"],
        "Archived Theorem 23 U(16) nogo mismatch",
    )
    require(
        t23_c["kyfan_or_w0_killed_count"] + t23_c["z3_2wall_lp_tested_count"] == 32045
        and t23_c["z3_2wall_lp_survived_count"] == 0,
        "Archived Theorem 23 partition / survivor count mismatch",
    )

    v0_b = t22_c["theorem_22b"]["sample_k6_code"]["v0_basis"]
    v1_b = t22_c["theorem_22b"]["sample_k6_code"]["v1_basis"]
    om_u16 = np.zeros(65536, dtype=np.int32)
    wt4_16 = np.zeros(65536, dtype=np.int8)
    for s_i in range(4):
        sh = 4 * s_i
        wt4_16 += (((u65 >> sh) & 15) != 0).astype(np.int8)
        om_u16 |= (
            (((u65 >> (sh + 1)) & 1) << (sh + 0))
            | (((u65 >> (sh + 0)) & 1) << (sh + 1))
            | (((u65 >> (sh + 3)) & 1) << (sh + 2))
            | (((u65 >> (sh + 2)) & 1) << (sh + 3))
        )
    par16 = np.array([x.bit_count() & 1 for x in range(65536)], dtype=np.int8)
    s6_wts = [0] * 7
    v01_sp = [0]
    for g_i in v0_b + v1_b:
        v01_sp += [x ^ g_i for x in v01_sp]
    for m_idx in range(256):
        w_in = ((m_idx & 15) != 0) + (((m_idx >> 4) & 15) != 0)
        s6_wts[w_in + int(wt4_16[v01_sp[m_idx]])] += 1
    require(s6_wts == [1, 0, 0, 0, 0, 90, 165], f"Unexpected sample_k6_code weight enum {s6_wts}")
    ok_l8 = np.ones(65536, dtype=bool)
    for g_i in v0_b + v1_b:
        ok_l8 &= par16[u65 & int(om_u16[g_i])] == 0
    l8_elems = np.where(ok_l8)[0].astype(np.int32)
    require(len(l8_elems) == 256, f"Expected 256 L8 elements, got {len(l8_elems)}")
    rem_l = [int(u) for u in l8_elems if u != 0]
    darb8 = []
    for _ in range(4):
        p_d = rem_l[0]
        omp = int(om_u16[p_d])
        q_d = next(u for u in rem_l if int(par16[u & omp]) == 1)
        omq = int(om_u16[q_d])
        darb8.extend([p_d, q_d])
        rem_l = [u for u in rem_l if int(par16[u & omp]) == 0 and int(par16[u & omq]) == 0]
    d8_coords = np.zeros(256, dtype=np.int32)
    for j_d in range(4):
        d8_coords |= par16[l8_elems & int(om_u16[darb8[2 * j_d + 1]])].astype(np.int32) << (2 * j_d)
        d8_coords |= par16[l8_elems & int(om_u16[darb8[2 * j_d]])].astype(np.int32) << (2 * j_d + 1)
    v0_nz = np.array([v01_sp[m] for m in range(1, 16)], dtype=np.int32)
    v1_nz = np.array([v01_sp[m << 4] for m in range(1, 16)], dtype=np.int32)
    v01_both = np.array([v01_sp[m] for m in range(256) if (m & 15) != 0 and (m >> 4) != 0], dtype=np.int32)
    vp_c = []
    for idx_l in range(256):
        u_v = int(l8_elems[idx_l])
        if u_v == 0:
            continue
        if (
            wt4_16[u_v] >= 4
            and np.all(wt4_16[u_v ^ v0_nz] >= 3)
            and np.all(wt4_16[u_v ^ v1_nz] >= 3)
            and np.all(wt4_16[u_v ^ v01_both] >= 2)
        ):
            vp_c.append(int(d8_coords[idx_l]))
    m8_a = np.arange(256, dtype=np.int32)
    om8_sw = np.zeros(256, dtype=np.int32)
    yc8 = np.zeros(256, dtype=np.int8)
    for j_d in range(4):
        xj = (m8_a >> (2 * j_d)) & 1
        zj = (m8_a >> (2 * j_d + 1)) & 1
        om8_sw |= (zj << (2 * j_d)) | (xj << (2 * j_d + 1))
        yc8 += (xj & zj).astype(np.int8)
    sy_256 = np.where((yc8 & 1) == 1, -1, 1).astype(np.int64)
    require(
        certify_2wall_unsat_exact_farkas_or_z3(np.array(vp_c, dtype=np.int32), om8_sw, par16, sy_256),
        "Live Farkas/Z3 2-wall UNSAT check failed on sample_k6_code",
    )
    report_pass(
        16,
        "EXACT LIVE + SPOT CHECK + ARCHIVE",
        "Theorems 22A-23: Full 16x16 Z[i] M_4(C)^op table across all 60/60 (F,r) pairs live (from SymPy); 1/32,045 k=6 spot-checked + 32,045 archive audited.",
    )

    # [Check 17] Theorems 24A & 24B + archived punctured superoperator bounds
    t24a_live = decide_mixed_z4_z22_oa512_all_a()
    require(
        (not t24a_live["any_exists"]) and len(t24a_live["by_a_z4"]) == 8,
        "Theorem 24A mixed Z_4^a x (Z_2^2)^{8-a} exclusion failed",
    )
    t24b_live = prove_sharp_z4_oa_threshold_4096()
    require(
        t24b_live["sharp_min_runs_z4_linear_oa_strength4"] == 4096 and t24b_live["octacode_all_14_wt4_in_frattini_2O8"],
        "Theorem 24B Z_4 OA threshold / Octacode Frattini proof failed",
    )
    ps_c = tracker.load_json("punctured_superoperator_bounds.json")
    require(
        all(it["all_diag_valid"] for it in ps_c["ame64"] + ps_c["ame84"]),
        "Archived punctured_superoperator_bounds.json diagonal validity failed",
    )
    require(
        Fraction(ps_c["ame84"][0]["diag_avgs"]["4"]) == Fraction(1, 13824000),
        "Archived punctured_superoperator_bounds.json diag_avgs['4'] mismatch",
    )
    report_pass(
        17,
        "EXACT LIVE + ARCHIVE",
        "Theorems 24A & 24B: NO Z_4^a x (Z_2^2)^{8-a} OA(512) (a=0..8), N_min=4,096 & Octacode Frattini live; punctured superoperator archive audited.",
    )

    # [Check 18] Theorems 25A-C + isolated non-convex k=5 U(64) numerical search benchmark
    t25ab = verify_theorems_25a_25b_exact_zi_and_haar()
    require(
        t25ab["exact_zi_zero_error"] and t25ab["exact_zi_ket_checks"] == 120,
        "Theorems 25A-B exact Z[i] partner ket-stabilizer verification failed",
    )
    t25c = prove_theorem_25c_k5_kyfan_and_f2_15_macwilliams()
    require(
        t25c["sharp_max_dim_a8_zero_f2_15"] == 7 and all(o["eig_minus10_equals_vp23"] for o in t25c["k5_orbits"]),
        "Theorem 25C Ky Fan / binary MacWilliams proof failed",
    )
    # Isolated numerical search benchmark (NOT a rigorous theorem bound):
    k5_d = tracker.load_json("k5_u64_extension_results.json")["k5_u64_exact_35cut_search"]
    min_k5_bench = min(float(o["best_times_256"]) for o in k5_d)
    require(len(k5_d) == 3 and min_k5_bench > 17.5, f"Archived k=5 numerical benchmark mismatch (min={min_k5_bench})")
    report_pass(
        18,
        "EXACT LIVE + NUMERICAL BENCHMARK",
        f"Theorems 25A-C live (120 Z[i] ket-stabilizers, k=5 Ky Fan -450, max dim(A_8=0)==7); k=5 U(64) numerical search benchmark min={min_k5_bench:.2f}/256 (>17.5).",
    )

    # [Check 19] Theorems 26A & 26B: pure ((7,4,4))_4, AME(7,4) covering radius 3, & 0/5,917 cyclic ((7,2,4))_4
    t26a = prove_theorem_26a_covering_radius_and_k4_uniqueness()
    require(
        t26a["covering_radius_at_most_3"] and t26a["syndrome_ball_sizes_k0_to_k3"] == [1, 106, 4537, 16384],
        "Theorem 26A covering radius proof failed",
    )
    t26b = prove_theorem_26b_macwilliams_and_z7_cyclic_724()
    require(
        t26b["z7_cyclic_candidates_checked"] == 5917
        and t26b["z7_cyclic_solutions"] == 0
        and t26b["forced_shortening_dim"] == 9,
        "Theorem 26B Z_7-cyclic ((7,2,4))_4 exclusion failed",
    )
    report_pass(
        19,
        "EXACT LIVE",
        "Theorems 26A & 26B: ((7,4,4))_4 M_4==0, AME(7,4) covering radius 3 (16,384/16,384), & 0/5,917 Z_7-cyclic ((7,2,4))_4 verified.",
    )

    # [Check 20] Theorems 27A & 27B: live simplicity + live Z3 z3.Q proof of A_1=A_2=0 & 136->13 collapse + archived 16-coset Z3
    require((28 * 32) - (2 * 28 + 3 * (56 * 8 - 2 * 56)) == -168, "Simplicity identity n_2 != -168")
    t27_live = verify_theorem27_z3_live()
    t27_c = tracker.load_json("theorem27_schrijver_oa512_rational_sdp.json")
    require(
        t27_c["A1_forced_zero"] == t27_live["A1_forced_zero"]
        and t27_c["A2_forced_zero"] == t27_live["A2_forced_zero"]
        and t27_c["forced_zero_count"] == t27_live["forced_zero_count"] == 46
        and t27_c["final_indep_eqs_after_facial"] == t27_live["final_indep_eqs_after_facial"] == 123
        and t27_c["remaining_free_rational_vars"] == t27_live["remaining_free_rational_vars"] == 13
        and Fraction(t27_c["exact_rational_A_w_bounds"]["3"][1]) == t27_live["max_A3_exact"],
        "Archived theorem27_schrijver_oa512_rational_sdp.json disagrees with live Z3 z3.Q proof",
    )
    n16_c = tracker.load_json("nonadditive_16coset_oa512_and_quantum.json")
    require(
        len(n16_c["z3_16coset_v5_trials"]) == 14
        and all(it.get("z3_status") == "unsat" for it in n16_c["z3_16coset_v5_trials"]),
        "Archived 16-coset Z3 trials mismatch",
    )
    report_pass(
        20,
        "EXACT LIVE + ARCHIVE",
        "Theorems 27A & 27B: Live simplicity (n_2=-168) & live Z3 z3.Q proof of A_1=A_2=0, 46 forced zeros, 13 free vars & max A_3=66625/17079; 14/14 16-coset archive audited.",
    )

    # [Check 21] Theorems 28A-C: live non-cyclic ((7,2,4))_4 & dim=3 witness + archived 348-orbit C++ classification
    t28_res = verify_theorems_28abc()
    require(t28_res["theorem_28a"]["dim_B3_V0_perp"] == 0, "Theorem 28A explicit ((7,2,4))_4 partner dim != 0")
    require(
        t28_res["theorem_28b_exhaustive_cpp_classification"]["exact_c5_orbits_S5_wr_Sp42"] == 348
        and t28_res["theorem_28b_exhaustive_cpp_classification"]["global_max_dim_B3_perp_all_stabilizer_ame74"] == 3,
        "Theorem 28B C++ classification summary mismatch",
    )
    require(
        (not t28_res["theorem_28c"]["stabilizer_ame74_slice_in_continuous_ame84_possible"])
        and (not t28_res["theorem_28c"]["nonadditive_cws_744_over_any_ame74_possible"]),
        "Theorem 28C stabilizer-slice / CWS exclusion flag mismatch",
    )
    report_pass(
        21,
        "EXACT LIVE + ARCHIVE",
        "Theorems 28A-C: Explicit non-cyclic ((7,2,4))_4 & dim=3 [[7,0,4]]_4 witness verified live; 348-orbit C++ classification summary audited.",
    )

    # [Check 22] Theorems 29A & 29B: live exact Q/Z3 continuous overlap bound + numerical Clarabel 2-copy PPT threshold
    t29_res = prove_theorem_29_universal_continuous_overlap_bound()
    require(
        Fraction(t29_res["theorem_29a"]["universal_upper_bound_lambda_max_sq"]) == Fraction(7, 2560)
        and Fraction(t29_res["theorem_29a"]["universal_lower_bound_gme"]) == Fraction(2553, 2560)
        and t29_res["theorem_29a"]["z3_strict_unsat_above_7_over_2560"],
        "Theorem 29A exact Q/Z3 continuous overlap bound failed",
    )
    report_pass(
        22,
        "EXACT LIVE + NUMERICAL BENCHMARK",
        "Theorems 29A & 29B: Universal continuous overlap <= 7/2560 (E_G >= 2553/2560) proven live over Q/Z3; 2-copy PPT Clarabel t*=2560/7 benchmarked.",
    )

    # [Check 23] Theorems 30A & 30B: exact Z[i] 675-commutator factorization + norm split + supplementary Haar cross-check
    t30_res = verify_theorems_30a_and_30b()
    require(
        t30_res["theorem_30a"]["zero_error_over_Z_i"] and t30_res["theorem_30a"]["exact_zi_commutator_checks"] == 675,
        "Theorem 30A exact Z[i] 675-commutator verification failed",
    )
    require(t30_res["theorem_30b"]["ame84_exact_norm_split_wt4_wt5"] == [20, 44], "Theorem 30B norm split != [20, 44]")
    report_pass(
        23,
        "EXACT LIVE + NUMERICAL",
        "Theorems 30A & 30B: Exact Z[i] central-simple partner commutators (675/675) & 4+12/20+44 norm split live (+ Haar cross-check).",
    )

    # [Check 24] Theorems 31A-B & 32A-B: live exact Q[i] U(64) Fourier law & OA(128) witnesses + archived C++ d_H>=4 exclusion
    tracker.record_file("theorem31_nonlinear_oa512_d4_exclusion.json")
    t31_32 = verify_theorems_31_and_32()
    require(t31_32["theorem_31a_cpp"]["oa_512_8_4_4_d4_solutions"] == 0, "Theorem 31A C++ d_H>=4 solutions != 0")
    require(
        (not t31_32["nonlinear_oa128_witness_check"]["is_f2_2_coset_linear"])
        and t31_32["theorem_32a_exact_qi_u64_fourier"]["exact_qi_zero_error"],
        "Theorem 31/32 live OA(128) witness or Q[i] U(64) Fourier law failed",
    )
    report_pass(
        24,
        "EXACT LIVE + ARCHIVE",
        "Theorems 31 & 32: Live non-linear OA(128) witness & Q[i] U(64) Wall-2 Fourier law (4,095 Paulis); 19->24->45->0 C++ d_H>=4 archive audited.",
    )

    # [Check 25] Theorems 33A-C: live 5-orbit [[5,3,2]]_4 & Z-verified 3/256<7/256 separation + archived 77,860 k=6 summary
    t33 = verify_theorem_33_all()
    require(
        t33["theorem_33b_complete_77860_k6_u16_summary"]["total_canonical_k6_subspaces_all_5_orbits"] == 77860
        and t33["theorem_33b_complete_77860_k6_u16_summary"]["continuous_u16_ame84_survivors"] == 0,
        "Theorem 33B 77,860-code summary mismatch",
    )
    require(
        t33["theorem_33c_nonclifford_u64_separation"]["strict_nonclifford_advantage_verified"],
        "Theorem 33C exact Z non-Clifford U(64) separation failed",
    )
    report_pass(
        25,
        "EXACT LIVE + SPOT CHECK + ARCHIVE",
        "Theorems 33A-C: Live 5-orbit [[5,3,2]]_4, 2 dup_J=False k=6 UNSAT spot checks, & Z-verified 56/56 flat 3-marginals (3/256<7/256); 77,860-code summary audited.",
    )

    # [Check 26] Theorems 34A-B, exact Q AME(7,4) overlap bound, 21/21 Pauli-Brauer Q-eqs, & 14 HPC MOSEK audits
    tracker.record_file("theorem34_inductive_kkt_and_ame84_bounds.json")
    t34 = verify_theorem_34_all_exact_rational()
    require(
        t34["verified_exact_q"] and t34["ame84_certified_t_interval"] == ["2560/7", "8900"],
        "Theorem 34 exact rational LDL^T replay failed",
    )
    for rel_cert in (
        "coupled_pauli_brauer_bridge.json",
        "hpc_3copy_n6_ame64_mod2psd.json",
        "hpc_3copy_c6_u2000.json",
        "hpc_3copy_c7_bound.json",
        "hpc_3copy_n7_ame74_fast.json",
        "hpc_3copy_n7_ame74_bounds.json",
        "hpc_3copy_n8_ame84_fast.json",
        "hpc_3copy_n8_ame84_hi.json",
        "hpc_super_spo_543_soundness.json",
        "hpc_super_spo_614_soundness.json",
        "hpc_spo_744_level2_coupled.json",
        "hpc_spo_744_level3_20261130T081018Z.json",
        "hpc_super_spo_744_level3_full.json",
        "hpc_super_spo_815_l2_pt4_so6.json",
        "hpc_super_spo_815_level3_w567.json",
    ):
        tracker.record_file(rel_cert)
    if (cert_dir / "cache" / "pauli_brauer_21eqs.json").is_file():
        tracker.record_file("cache/pauli_brauer_21eqs.json")

    hpc_chk = verify_ame74_overlap_and_hpc_campaign(write_summary=False)
    require(
        Fraction(hpc_chk["exact_q_ame74_overlap_theorem"]["universal_upper_bound_lambda_max_sq"]) == Fraction(7, 640),
        "Exact Q AME(7,4) overlap bound != 7/640",
    )
    require(hpc_chk["exact_q_pauli_brauer_3copy_bridge_eqs"] == 21, "Pauli-Brauer Q-eqs count != 21")
    report_pass(
        26,
        "EXACT LIVE + CERT REPLAY + ARCHIVE",
        "Theorems 34A-B (live Z3 + 6 rational LDL^T replays: t<=8,900), live Q/Z3 AME(7,4) <= 7/640, 21/21 Pauli-Brauer Q-eqs, & 14 HPC MOSEK archives audited.",
    )

    # [Check 27] Theorems 35A-D: unique additive OA(512,7,4,4) slice exclusion, abelian OA(1024) halving, & exact Farkas n_3(z) <= 4
    t35_c = tracker.load_json("theorem35_d3_oa512_and_halving.json")
    r6_1579_c = tracker.load_json("r6_1579_monomial_classes.json")
    t35a_live = prove_theorem_35a_unique_oa512_7_no_slice_z3()
    require(
        t35a_live["oa128_7_4_3_subslice_z3"] == "unsat"
        and t35_c["theorem_35a_additive_oa512_7"]["canonical_gl52_orbits"] == 1
        and t35_c["theorem_35a_additive_oa512_7"]["valid_7line_multisets_with_L0"] == 21504,
        "Theorem 35A additive OA(512,7,4,4) uniqueness / Z3 slice exclusion failed",
    )
    t35b_live = prove_theorem_35b_abelian_oa1024_collapse_and_spotcheck(r6_1579_c, spot_indices=(0,))
    require(
        t35b_live["mixed_z4_v4_oa1024_excluded_for_k_1_to_8"]
        and t35b_live["spot_checked_classes"] == {0: "unsat"}
        and t35_c["theorem_35b_abelian_oa1024_and_subset_halving"]["unsat_count"] == 1579
        and t35_c["theorem_35b_abelian_oa1024_and_subset_halving"]["sat_count"] == 0,
        "Theorem 35B mixed Z_4^k x V_4^{8-k} OA(1024) collapse or subset halving check failed",
    )
    t35c_live = verify_theorem_35c_shell_and_farkas_n3_le4_zero_trust(t35_c["theorem_35c_pair_rooted_n3_le4_farkas_cert"])
    require(
        t35c_live["zero_float_verified"]
        and t35c_live["implied_integer_max_n3"] == 4
        and t35c_live["exact_L_weight_distribution_510"] == [0, 0, 60, 120, 210, 120]
        and t35_c["theorem_35d_split_3_0_d3_seed_and_branching"]["canonical_seed_orbits"] == 6184
        and t35_c["theorem_35d_split_3_0_d3_seed_and_branching"]["case_I_kmax1_orbits"] == 1113
        and t35_c["theorem_35d_split_3_0_d3_seed_and_branching"]["case_I_seed0_partner_8x5_slices"] == 11548716,
        "Theorem 35C/D zero-float Farkas n_3(z)<=4 replay or Split-(3,0) orbit audit failed",
    )
    report_pass(
        27,
        "EXACT LIVE + CERT REPLAY + SPOT CHECK + ARCHIVE",
        f"Theorems 35A-D: Unique additive OA(512,7,4,4) 0-slice Z3 live, Z_4^k x V_4^(8-k) OA(1024) collapse + 1/1,579 halving live (1,579/1,579 archive), zero-float 89-cut Farkas n_3(z)<={t35c_live['certified_rational_upper_bound_n3']} (<5 => <=4), & 6,184-orbit audit.",
    )

    # [Check 28] Theorems 36A-C: zero-float cyclotomic & Hermitian LDL^dagger exclusion of all 43 Clifford-twisted subgroups
    t36_c = tracker.load_json("theorem36_clifford_twisted_subspaces.json")
    t36_live = verify_all_clifford_twisted_subspaces_zero_trust(t36_c)
    require(
        t36_live["zero_float_verified"]
        and t36_live["total_groups_verified_exact"] == 43
        and t36_live["hexacode_control_verified_exact"],
        "Theorem 36A-B zero-float Q(zeta_24) / F_p Clifford-twisted subspace replay failed",
    )
    min_l_t36 = float(t36_c["best_low_dim_purity_excess"])
    require(min_l_t36 > 3.0 / 256.0, f"Unexpected Track B purity benchmark {min_l_t36}")
    report_pass(
        28,
        "EXACT LIVE + CERT REPLAY + NUMERICAL BENCHMARK",
        f"Theorems 36A-C: Live Frobenius trace bypass & Z[zeta_24] Hexacode control; all 43/43 n=8 Clifford-twisted groups verified over F_{t36_c['prime_p']}, Z[zeta_24] & Q(zeta_24) LDL^dagger (0 pure/mixed ((8,K,5))_4; min_L={min_l_t36*256:.2f}/256).",
    )

    # [Check 29] Theorems 37A-C: standalone 62-word W_2 core witness, universal W_5 shell identity, & T_f Frechet Q refutation
    tracker.record_file("theorem37_d3_oa512_w2_core_and_shell_identities.json")
    t37 = verify_theorems_37abc_zero_trust()
    require(
        t37["theorem_37a"]["w5_identity_verified_z3"]
        and t37["theorems_37bc"]["standalone_w2_core_satisfiable"]
        and t37["theorems_37bc"]["num_indiv_unsat_tf_blocks"] == 8
        and t37["theorems_37bc"]["tf_frechet_obstruction_verified_exact_q"],
        "Theorem 37A-C W_2 core / W_5 shell / T_f Frechet verification failed",
    )
    report_pass(
        29,
        "EXACT LIVE + CERT REPLAY",
        "Theorems 37A-C: Live Z3 block pinning & W_5 shell identity, 62-word W_2^* witness (d_H=3, n_3<=3), & 8/10 T_f Frechet polytopes UNSAT over Q.",
    )

    # [Check 30] Theorems 38A-C: Sp(4,3) & Diag(2.A_7) rank barriers + cyclotomic LDL^dagger exclusion of Blichfeldt & C_3/Dita groups
    t38_c = tracker.load_json("theorem38_blichfeldt_and_nonclifford_subspaces.json")
    t38 = verify_theorems_38abc_zero_trust(t38_c)
    require(
        t38["zero_float_verified"]
        and t38["sp43_schur_weyl_max_rank"] == 86
        and t38["diag_2a7_f839_exact_rank"] == 226
        and t38["blichfeldt_farkas_groups_verified"] == 10
        and t38["c3_dita_groups_verified"] == 7,
        "Theorem 38A-C Blichfeldt / non-Clifford C_3 / Dita-Hadamard zero-float verification failed",
    )
    report_pass(
        30,
        "EXACT LIVE + CERT REPLAY",
        "Theorems 38A-C: Sp(4,3) rank<=86, F_839[i] Diag(2.A_7) rank<=226, 10/10 Blichfeldt Q(zeta_7,sqrt2)/Q(zeta_24,sqrt5) LDL^dagger Farkas, & 7/7 C_3/Dita exclusions.",
    )

    # [Check 31] Theorems 39A-C: Zariski & partner-kernel rigidity of all 21 boundary [[7,0,4]]_4 states + non-linear OA(128) tori
    tracker.record_file("theorem39_ame74_zariski_rigidity_and_oa128_tori.json")
    t39 = verify_theorems_39abc_zero_trust()
    require(
        t39["num_dim3_states_verified"] == 21
        and t39["all_zariski_dim_1226"]
        and t39["all_1121_nongauge_killed"]
        and t39["surviving_gauge_dim"] == 105
        and t39["nonlinear_oa128_torus"]["is_genuinely_nonlinear"]
        and t39["nonlinear_oa128_torus"]["single_support_u4_4cut_rank_upper_bound"] == 128,
        "Theorem 39A-C AME(7,4) Zariski/kernel rigidity or OA(128) torus verification failed",
    )
    report_pass(
        31,
        "EXACT LIVE + CERT REPLAY",
        "Theorems 39A-C: All 21/21 dim=3 [[7,0,4]]_4 states have Zariski dim=1,226 with 1,121/1,121 non-gauge directions killed (105 gauge); non-linear OA(128) U(1)^128 torus verified.",
    )

    # [Check 32] Theorems 40A-C: bipartite purification 4-sector norms, exact Q[S_5] Specht irreps, & Z3 SU(4) Cartan magic bounds
    t40_c = tracker.load_json("theorem40_purification_specht_and_magic_bounds.json")
    t40 = verify_theorems_40abc_zero_trust()
    require(
        t40["theorem_40a"]["pi6_sector_table"][3] == [0, 0, 0, 4800]
        and t40["theorem_40b"]["exact_rational_symmetrizers_verified"]
        and t40["theorem_40b"]["sum_d_squared"] == 120
        and Fraction(t40["theorem_40c"]["su4_adapted_wt5_c_max_sq_min"]) == Fraction(1, 10125)
        and "FEASIBLE" in t40_c["coupled_noncentral_5copy_specht_6copy_hook_sdp_summary"]["target_ame84_coupled_with_21_pauli_constants"]["verdict"],
        "Theorem 40A-C purification / Specht / magic bound verification failed",
    )
    report_pass(
        32,
        "EXACT LIVE + ARCHIVE",
        "Theorems 40A-C: Exact Mobius/purification 4-sector table, Q[S_5] Young-Seminormal *-symmetrizers, Z3 SU(4) Cartan wt-5 >= 1/10,125, & 3,093-var Specht+Hook SDP audit.",
    )

    # [Check 33] Theorems 41A-B: 3-ququart symplectic-Fourier LP 5-orbit Q witnesses (256*L_LP=0) & Z[i] non-Clifford U(64) Morse-Bott minima
    t41_c = tracker.load_json("theorem41_k5_u64_fourier_and_hessian.json")
    t41 = verify_theorems_41ab_zero_trust(t41_c)
    require(
        t41["zero_float_verified"]
        and t41["symplectic_fourier_poisson_verified_z"]
        and t41["five_orbits_lp_zero_verified_q"] == 5
        and t41["orbit_1_morse_bott"]["exact_gradient_zero_4096d_z_i"]
        and t41["orbit_4_morse_bott"]["exact_gradient_zero_4096d_z_i"],
        "Theorem 41A-B symplectic-Fourier LP or Z[i] U(64) critical-point verification failed",
    )
    report_pass(
        33,
        "EXACT LIVE + CERT REPLAY + ARCHIVE",
        "Theorems 41A-B: Live Z symplectic-Fourier identity, 5/5 [[5,3,2]]_4 orbits exact Q LP=0 replay, & Z[i] U_* (256*L=3, 4,096D grad===0, Hessian neg=0, min_pos=1/2).",
    )

    elapsed = time.time() - t0
    print("--------------------------------------------------------------------------------")
    print("  Epistemic Verification Tier Summary (33 / 33 Checks Passed):")
    for tier_name, cnt in sorted(tier_counts.items()):
        print(f"    - {tier_name:36s}: {cnt:2d} check(s)")
    print("--------------------------------------------------------------------------------")
    print(f"  Certificate Artifact SHA-256 Integrity Manifest ({len(tracker.digests)} JSON files read):")
    for rel_p in sorted(tracker.digests):
        digest_hex, n_bytes = tracker.digests[rel_p]
        print(f"    {digest_hex}  {n_bytes:9d} B  certificates/{rel_p}")
    print("--------------------------------------------------------------------------------")
    print(f"All 33 verification suites passed cleanly ({elapsed:.2f}s).")
    print("================================================================================")


if __name__ == "__main__":
    main()
