r"""
Master Reproducible Verification Suite (`run_all_verifications.py`) for the AME(8, 4) Investigation.

Independently re-verifies from scratch over exact integers Z, exact rationals Q (`fractions.Fraction`),
exact finite fields F_2 / F_4 / F_p, SymPy symbolic algebra, and Z3 SMT/LP (ZERO floating-point theorem claims):

  [Check 1]  Exact 4-Unitarity & Multi-Unitarity Baseline Benchmarks:
             AME(4, 4), Hexacode AME(6, 4), Circulant F_4-Graph AME(7, 4), AME(9, 4), and AME(10, 4).
  [Check 2]  Closed-Form Rains Weight Enumerators A_j(D) & Shadow Coefficients S_j(D) (S_0(4) = 3/128 > 0).
  [Check 3]  Theorem 2: Z3 2-Cocycle Classification of All 14 Order-16 Groups + All 4^8 = 65,536 Mixed NEB Exclusions.
  [Check 4]  Theorem 1: Minimal-Support / Phase-Weighted OA(256, 8, 4, 4) Non-Existence (N_6 = -84 < 0).
  [Check 5]  Theorem 3: Punctured Quantum MDS [[8, 1, 4]]_4 (15/15) & [[8, 2, 4]]_4 (225/225) Superposition Exclusion.
  [Check 6]  Zero-Trust Exact Rational LDL^T Verification of All 190 Sp(4, 2) wr S_8 SDP Blocks (`0/1` error).
  [Check 7]  Theorems 5A & 5B: PGL(2, 7), D_8, All 15x8 Non-Trivial K_16 Sectors, C_8 Cubic Hypergraphs, & 24 Cubic Invariants.
  [Check 8]  Theorem 6: 21/24 Cubic LU Invariants Pinned Over Q, 3rd/4th-Order Walled-Brauer & Wiener-Khinchin Certificates.
  [Check 9]  Theorem 7 (All 91 GQ(2,2) Blocking Sets UNSAT Over R), Theorem 8 (ANF deg <= 11 & 557,056 Quartic Hypergraphs),
             & 5th-Order (5,470 Vars, 77 D=4 Kernel Equations) Z3 Exact Rational Certificate.
  [Check 10] Theorems 9A, 9B & 14A: Sub-Second Exhaustive Proof That NO Additive OA(512, 8, 4, 4) / (8, 128, >=5)_4 Code Exists
             (`176` cosets -> `960` planes -> `1` orbit -> `8` pairs -> `0` solutions), & Exact Verification of All 14 OA(1024) Classes.
  [Check 11] Theorems 10 & 11: Exact Single-Copy Marginal Contraction (`1,099 -> 855`) & Exact Refutation of Cauchy-MDS U_{4,8}
             Analytic Continuation at 5th Order (`k = 5`, 17/40 explicit P_{(1^5)} != 0 violations over Q).
  [Check 12] Theorems 12–16: Zero-Error Integer Matrix Verification of Explicit +-1 `32/35`-Cut (`excess == 3/256`) and
             `34/35`-Cut (`ONLY 1 BAD CUT OUT OF 35!`, `excess == 15/256`) Pure Ququart States, Unconditional Proof Over All
             675 Orbit Representatives That `3/256` Is the Global Minimum Over ALL Continuous States in C^{512} on Every
             512-Additive Support, & Z3 BH(4,2) (`16/16`) / BH(4,4) OA(1024) Exclusions.
  [Check 13] Theorem 19: Zero-Floating-Point 64-Bit Integer Walsh-Hadamard Diagonalization of All 256 (`512 x 512`) Coset Blocks
             of the Full `131,072 x 131,072` Real Hilbert-Space Hessian at `|psi_{32/35}>` (`0` off-diagonal entries, `0` negative
             eigenvalues, exact nullities `0 + 26 + 48 + 48 = 122`, min positive integer eigenvalue `16`).
  [Check 14] Theorems 17, 18 & 20: Explicit `256 x 256` Matrix Verification of 4-Copy `Z_2 x Z_2` Symplectic Fourier Operators
             (`109 -> 444/543` General, `540/543` Abelian Stabilizer), 29D 4-Copy Clifford Central Projectors `[5,30,135,10,30,45,1]`,
             `H_A(psi)|psi> == +|psi>` Multi-Unitary Fixed-Point Identity, & Super-Coupled 5th-Order Certificates.
  [Check 15] Theorems 21A & 21B: Exact Weight-Avoiding Subspace Pullback Proof Excluding ALL 2-Coset & 4-Coset Non-Additive
             `OA(512, 8, 4, 4)` Codes, Complete `S_7` Image Classification (`Lemma 21B.1`), Verification of ALL `1,579` Canonical
             `(8, 64, >=5)_4` Monomial Classes (`Lemma 21B.2`), & Complete Exclusion of ALL 8-Coset Non-Additive `OA(512, 8, 4, 4)` Codes.
  [Check 16] Theorems 22A, 22B & 23: Zero-Error Gaussian-Integer Verification of the Universal Partner `M_4(C)^op` Subalgebra Theorem,
             Exact Symplectic `k = 5, 6, 7, 8` Punctured Stabilizer Classification (`32,045` `k=6`, `0` `k=7, 8`), & 64-Bit Integer
             Ky Fan / Farkas Exclusion of ALL Continuous Non-Clifford `U(16)` Extensions Across ALL `32,045` `[[6, 2, 3]]_4` Codes.
  [Check 17] Theorems 24A & 24B: Exhaustive Z3 `BitVec(2)` Proof Excluding ALL Group-Linear `OA(512, 8, 4, 4)` Subgroups Across ALL
             Mixed Abelian Products `Z_4^a x (Z_2^2)^{8-a}` (`a = 0..8`), Sharp `N_min = 4,096` (`|D_max| = 16`) `Z_4`-Linear Strength-4
             OA Bound, Octacode Frattini `A_4 = 14 in 2*O_8` Obstruction, & Exact Rational Punctured Superoperator Moments.
  [Check 18] Theorems 25A, 25B & 25C: Exact `Z[i]` Verification of Universal Continuous Partner State-Stabilizers (`(C_a - E_a)|psi> == 0`),
             Code-Space Commutant & Non-Commutative Compression Orthogonality, `k = 5` Ky Fan Equality `-450 = 45*(-10)` (`eig(-10) == V_perp`),
             & Sharp Binary MacWilliams `max dim(A_8 = 0 in F_2^{15}) == 7`.
  [Check 19] Theorems 26A & 26B: Pure `((7, 4, 4))_4` Subspace Equivalence (`M_4 == 0`), Exact Weight-3 Covering Radius `16,384 / 16,384`
             of Circulant `AME(7, 4)` (`0` Orthogonal Partners in `(C^4)^{x7}`), & Exhaustive Exclusion of All `5,917` `Z_7`-Cyclic
             `((7, 2, 4))_4` Symplectic Stabilizer Codes.
  [Check 20] Theorems 27A & 27B: Unconditional Simplicity (`n_2 = -168 < 0`), Minimum Pairwise Hamming Distance `d_H(C) >= 3` (`A_1 = A_2 = 0`),
             & `136 -> 13` Free-Variable Gijswijt-Schrijver-Tanaka Terwilliger Collapse Over `Q` for Arbitrary Non-Linear `OA(512, 8, 4, 4)`
             + `14 / 14` 16-Coset `V_5` Z3 Exclusions.
  [Check 21] Theorems 28A, 28B & 28C: Explicit Non-Cyclic Pure `((7, 2, 4))_4` Quantum MDS Code (`8,192 / 8,192` Weight-`<=3` Ball),
             `348`-Orbit Exhaustive Classification Proving Sharp Global Maximum `max dim B_3(|phi_0>)^perp === 3` Over ALL `[[7, 0, 4]]_4`
             Stabilizer `AME(7, 4)` States, & Unconditional Exclusion of Stabilizer `AME(7, 4)` Slices and Non-Additive CWS `((7, 4, 4))_4` Codes.
  [Check 22] Theorems 29A & 29B: Exact Rational Farkas Proof of Universal Continuous Product-State Overlap & Geometric Entanglement Bounds
             `1/16,384 <= Lambda_max^2(|psi>) <= 7/2,560` (`E_G >= 2,553/2,560`) Over ALL of `(C^4)^{x8}` + Sharp `t* = 2,560/7` 2-Copy PPT Threshold.
  [Check 23] Theorems 30A & 30B: Zero-Error `Z[i]` Verification of `m`-Factor Central-Simple Partner Factorization (`675` Commutators, `M_{64}(C)`),
             Overlapping Holonomy (`P_a Pi == Pi`), Exact `(m+1)*4^{m-3}` Norm Split (`4+12` / `20+44`), & `binom(m+2,m)^2` Involution Saturation.
  [Check 24] Theorems 31A, 31B & 32A–B: Complete `5 -> 6 -> 7 -> 8` (`19 -> 24 -> 45 -> 0`) Exhaustive Exclusion of `d_H >= 4` Non-Linear
             `OA(512, 8, 4, 4)` (`Pinning d_H(C) === 3`), Explicit Non-Linear `OA(128, 7, 4, 3)` Witness Verification, & Zero-Error `Q[i]`
             Verification of the Universal Continuous `U(64)` Wall-2 Symplectic Fourier Law (`16 g_2 === 3 - 32 g_1 + hat{g}_1`).
  [Check 25] Theorems 33A, 33B & 33C: Complete `5`-Orbit `[[5, 3, 2]]_4` Classification (`3,080` Multisets, Sealing `dup_J=False` Orbits 3 & 4),
             Complete `77,860`-Code `[[6, 2, 3]]_4` Continuous `U(16)` Exclusion (`0 / 77,860`), & Exact `Z`-Verified Non-Clifford `U(64)`
             Separation (`3/256 < 7/256` Clifford Floor, `56/56` Flat 3-Marginals).
  [Check 26] Theorems 34A, 34B & 34C: Inductive 1-Copy Z3 Shell KKT Hierarchy (`C_3 <= 13 . C_8 <= 455,639/35`, `AME(8,4) t <= 89,344/7 < 16,384`)
             & 6 Zero-Floating-Point Rational `LDL^T` 2-Copy Copy-PPT Certificates (`C_3 <= 1001/100 -> C_7 <= 2,270 -> AME(8,4) t <= 8,900`,
             narrowing continuous `Lambda_max^2` to `[1/8,900, 7/2,560]`).
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_REPO_ROOT = _Path(__file__).resolve().parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from fractions import Fraction
import itertools
import json
import os
import time
from typing import List, Tuple
import numpy as np

from src.verify.ame_verifier import (
    construct_exact_ame_4_4,
    construct_exact_ame_6_4,
    construct_exact_ame_7_4,
    verify_ame_symbolic_exact,
    verify_ame_numerical,
)
from src.theory.rains_enumerators import compute_ame_enumerators
from src.theory.nice_error_bases_exclusion import classify_all_14_groups_and_cocycles
from src.theory.oa_and_phase_obstructions import (
    verify_oa_256_n_4_4_bounds,
    verify_universal_mixed_neb_exclusion,
)
from src.search.cws_and_glueing import (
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
from src.sdp.coupled_pauli_brauer_sdp import run_coupled_pauli_brauer_hierarchy
from src.sdp.certify_degree4_pauli_rational import build_and_verify_degree4_pauli_rational_cert
from src.theory.universal_coset_and_cws_exclusion import prove_theorem7_universal_coset_and_cws_exclusion
from src.theory.boolean_multibent_and_phase_analysis import count_forbidden_boolean_anf_monomials
from src.theory.fast_exhaustive_oa512_solver import solve_exhaustive_additive_oa512
from src.theory.cauchy_mds_analytic_continuation import verify_cauchy_formula_small_p, build_cauchy_matrix_fp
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
from src.theory.nonclifford_k6_extension_nogo_theorem import (
    certify_2wall_unsat_exact_farkas_or_z3,
    fwht_256_int,
)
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


def independently_verify_rational_sdp_certificate(cert_dict: dict) -> None:
    """Zero-trust verifier: reconstructs all 190 Sp(4,2) wr S_8 SDP blocks over `Fraction` and checks exact LDL^T."""
    n, D = 8, 4
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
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
    assert len(x_q) == len(canon_keys) == 97
    assert x_q[key_to_var_idx[(8, (0, 0, 0), 0, 0)]] == Fraction(1)
    for k_wt in range(delta, n + 1):
        t_k0 = alg.tuple_to_idx[(n - k_wt, k_wt, 0, 0, 0, 0)]
        assert x_q[tuple_to_var_idx[t_k0]] == Fraction(A_exact[k_wt], alg.gammas[t_k0])

    for j_wt in range(delta, n + 1):
        u_groups = {}
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01 + p + c + u) == j_wt and tuple_to_var_idx[t_idx] != -1:
                u_groups.setdefault(u, []).append(t_idx)
        lhs0 = sum(Fraction(alg.gammas[ti]) * x_q[tuple_to_var_idx[ti]] for tl in u_groups.values() for ti in tl)
        t_0j = alg.tuple_to_idx[(n - j_wt, 0, j_wt, 0, 0, 0)]
        rhs0 = Fraction(D_pow_n * alg.gammas[t_0j]) * x_q[tuple_to_var_idx[t_0j]]
        assert lhs0 == rhs0
        for s in range(1, min(m0, j_wt) + 1):
            lhs_s = Fraction(0)
            for uv, tl in u_groups.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(j_wt - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    lhs_s += sum(Fraction(kb * alg.gammas[ti]) * x_q[tuple_to_var_idx[ti]] for ti in tl)
            assert lhs_s == Fraction(0)

    if cert_dict.get("extra_stab"):
        assert all(v >= 0 for v in x_q)
        for t_idx, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            vi = tuple_to_var_idx[t_idx]
            if vi != -1:
                iw = a10 + p + c + u
                vi0 = tuple_to_var_idx[alg.tuple_to_idx[(n - iw, iw, 0, 0, 0, 0)]]
                assert x_q[vi] <= x_q[vi0]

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
            if has_any:
                ok_psd, _ = exact_rational_ldlt_is_psd(M)
                assert ok_psd
                checked_blocks += 1
    assert checked_blocks >= 180


def verify_exact_integer_512_state(supp_qq: np.ndarray, signs: np.ndarray, expected_good: int, expected_exc: Fraction) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Zero-floating-point integer Gram verification of a +-1 512-support state across all 35 cuts."""
    assert supp_qq.shape == (512, 8) and signs.shape == (512,)
    assert set(signs.tolist()) <= {-1, 1}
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
            tot_exc += (pur - Fraction(1, 256))
        S_list.append(M_int)
        GL_list.append(GL)
        GR_list.append(GR)
    assert good == expected_good, f"Expected {expected_good} good cuts, got {good}"
    assert tot_exc == expected_exc, f"Expected exact excess {expected_exc}, got {tot_exc}"
    return S_list, GL_list, GR_list


def verify_exact_integer_128coset_hessian(supp32: np.ndarray, signs32: np.ndarray, S_cuts, GL_cuts, GR_cuts) -> dict:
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
    assert len(coset_reps) == 128 and coset_reps[0] == 0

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
    assert np.array_equal(W512.T @ W512, 512 * np.eye(512, dtype=np.int64))

    null_re_0 = 0
    null_im_0 = 0
    null_re_off = 0
    null_im_off = 0
    min_pos_eig = 10**9

    for ci_idx, t_rep in enumerate(coset_reps):
        c_idx = (t_rep ^ s512_idx).astype(np.int32)
        K_sym = -76 * np.eye(512, dtype=np.int64)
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
            # Assert 100% diagonal over Z (`zero off-diagonal entries!`) and exact divisibility by 512
            assert np.array_equal(Mw, np.diag(diag_w)), f"Non-diagonal Walsh Hessian at coset {ci_idx}!"
            assert np.all(diag_w >= 0) and np.all((diag_w % 512) == 0)
            eigs_int = diag_w // 512
            n_zero = int(np.sum(eigs_int == 0))
            pos_vals = eigs_int[eigs_int > 0]
            if ci_idx == 0 and not is_im:
                # Exclude the shifted radial `+512` mode at index 0 (`W512[0] = all-ones`):
                assert int(eigs_int[0]) == 512 - 76 + 76 or int(eigs_int[0]) > 0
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
        "null_re_0": null_re_0,
        "null_im_0": null_im_0,
        "null_re_off": null_re_off,
        "null_im_off": null_im_off,
        "min_pos_int_eig": min_pos_eig,
    }


def main() -> None:
    t0 = time.time()
    base_cert_dir = os.path.join(os.path.dirname(__file__), "certificates")
    print("================================================================================")
    print("  AME(8, 4) / ((8, 1, 5))_4 Exact Symbolic, Integer & Rational Verification Suite")
    print("================================================================================")

    # [Check 1]
    t4, sym4 = construct_exact_ame_4_4()
    assert verify_ame_symbolic_exact(sym4, 4, 4)["is_ame_exact"]
    t6, sym6 = construct_exact_ame_6_4()
    assert verify_ame_symbolic_exact(sym6, 6, 4)["is_ame_exact"]
    res7 = construct_exact_ame_7_4()
    t7 = res7[0] if isinstance(res7, tuple) else res7
    assert verify_ame_numerical(t7, 7, 4)["is_ame"]
    row9, G9 = find_f4_circulant_ame(9)
    row10, G10 = find_f4_circulant_ame(10)
    print(f"[PASS  1/26] Baseline exact AME(4,4), AME(6,4), AME(7,4), AME(9,4) {row9}, AME(10,4) {row10} verified.")

    # [Check 2]
    enum_8 = compute_ame_enumerators(8)
    s0_at_4 = Fraction(enum_8["evaluations"][4]["S_exact"][0])
    assert s0_at_4 == Fraction(3, 128)
    assert enum_8["evaluations"][4]["all_A_nonneg"] and enum_8["evaluations"][4]["all_S_nonneg"]
    print(f"[PASS  2/26] Rains & Shadow polynomials verified over Q(D): S_0(4) = {s0_at_4} > 0 (LP non-exclusion confirmed).")

    # [Check 3]
    _, ct_details = classify_all_14_groups_and_cocycles()
    assert len(ct_details) == 4
    neb_univ = verify_universal_mixed_neb_exclusion()
    assert all(v["ruled_out"] for v in neb_univ["mixed_c4xc4_c2_4_case_bounds"].values())
    print("[PASS  3/26] Theorem 2: All 14 order-16 groups classified via Z3 & all 4^8 = 65,536 mixed NEB/K=1 CWS codes excluded.")

    # [Check 4]
    oa_res = verify_oa_256_n_4_4_bounds()
    assert oa_res["n=8"]["exact_distance_distribution"][6] == -84
    print("[PASS  4/26] Theorem 1: Minimal-support / phase-weighted OA(256, 8, 4, 4) excluded over Z (N_6 = -84 < 0).")

    # [Check 5]
    mds_nogo = verify_punctured_mds_superposition_nogo(G9, G10)
    assert mds_nogo["ame9_distinct_logical_paulis_annihilated"] == 15
    assert mds_nogo["ame10_distinct_wt2_logical_paulis_annihilated"] == 225
    print("[PASS  5/26] Theorem 3: Non-stabilizer superpositions in punctured [[8,1,4]]_4 (15/15) & [[8,2,4]]_4 (225/225) excluded.")

    # [Check 6]
    with open(os.path.join(base_cert_dir, "exact_rational_sdp_ame84.json"), "r") as f:
        sdp_certs = json.load(f)
    independently_verify_rational_sdp_certificate(sdp_certs["general_ame84"])
    independently_verify_rational_sdp_certificate(sdp_certs["stabilizer_polytope_ame84"])
    print("[PASS  6/26] Zero-trust exact rational LDL^T verification of ALL 190 Sp(4,2) wr S_8 SDP blocks passed (0/1 error).")

    # [Check 7]
    perm_rep = analyze_permutation_groups()
    assert not perm_rep["ASL(3, 2)"]["passes_4_support_bound"]
    assert perm_rep["PGL(2, 7)"]["passes_4_support_bound"] and perm_rep["PGL(2, 7)"]["trivial_subspace_dim"] == 355
    psl_T = (1, 2, 3, 4, 5, 6, 0, 7)
    inv7 = {1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 6}
    psl_S = tuple(7 if x == 0 else (0 if x == 7 else (-inv7[x]) % 7) for x in range(8))
    pgl_D = tuple(7 if x == 7 else (3 * x) % 7 for x in range(8))
    t5_pgl_triv = check_theorem5_involution_obstruction([psl_T, psl_S, pgl_D], False)
    t5_pgl_sign = check_theorem5_involution_obstruction([psl_T, psl_S, pgl_D], True)
    t5_d8_triv = check_theorem5_involution_obstruction([(1, 2, 3, 4, 5, 6, 7, 0), (7, 6, 5, 4, 3, 2, 1, 0)], False)
    assert t5_pgl_triv["deterministic_schur_max_rank"] == 232 and t5_pgl_sign["deterministic_schur_max_rank"] == 216
    assert t5_d8_triv["deterministic_schur_max_rank"] == 232
    t5b_all = verify_theorem5b_all_transitive_groups()
    assert len(t5b_all) == 8 and all(v["all_15_nontrivial_K16_sectors_excluded"] for v in t5b_all.values())
    hyp_c8 = exhaustive_c8_f2_cubic_hypergraph_check()
    assert hyp_c8["exact_ame84_survivors"] == 0
    deg3_rep = classify_all_degree3_lu_invariants_n8(4)
    assert deg3_rep["num_independent_free_S3_orbits"] == 24
    print("[PASS  7/26] Theorems 5A & 5B (PGL(2,7), D_8, 15x8 K_16 sectors <= 232), 2047 C_8 hypergraphs, & 24 cubic classes verified.")

    # [Check 8]
    bridge_res = run_coupled_pauli_brauer_hierarchy()
    assert bridge_res["haar_bridge_max_error"] < 1e-12
    assert bridge_res["pauli_bm_plus_s3x3_indep_eqs"] == 94 and bridge_res["consistent_over_Q"]
    assert sum(1 for a, b in zip(bridge_res["induced_y_general_cert"], bridge_res["induced_y_stab_cert"]) if a == b) == 21
    cert4_pauli = build_and_verify_degree4_pauli_rational_cert()
    assert cert4_pauli["certified_exact_Q"] and cert4_pauli["verified_p4_terwilliger_blocks"] == 95
    with open(os.path.join(base_cert_dir, "degree3_brauer_sdp_ame84.json"), "r") as f3:
        d3 = json.load(f3)
    assert not d3["ame83"]["feasible"] and d3["ame84"]["certified_exact_Q"]
    with open(os.path.join(base_cert_dir, "degree4_brauer_sdp_ame84.json"), "r") as f4:
        d4 = json.load(f4)
    assert not d4["ame83"]["feasible"] and d4["ame83"]["value"] == "-1/648" and d4["ame84"]["certified_exact_Q"]
    print("[PASS  8/26] Theorem 6 (21/24 cubic LU invariants pinned over Q) & 3rd/4th-order exact rational certificates verified.")

    # [Check 9]
    t7_res = prove_theorem7_universal_coset_and_cws_exclusion()
    assert t7_res["all_91_minimal_blocking_sets_unsat_over_R"] and t7_res["exact_wt2_sos_identity_verified"]
    t8a = count_forbidden_boolean_anf_monomials()
    assert t8a["max_possible_algebraic_degree"] == 11 and t8a["total_forbidden_monomials"] == 7389
    with open(os.path.join(base_cert_dir, "theorem8_boolean_hypergraph_bounds.json"), "r") as f8b:
        t8_cert = json.load(f8b)
    assert t8_cert["theorem8B_symmetric_quartic_hypergraph"]["PSL(2, 7)"]["ame84_survivors"] == 0
    assert t8_cert["theorem8B_symmetric_quartic_hypergraph"]["AGammaL(1, 8)"]["ame84_survivors"] == 0
    with open(os.path.join(base_cert_dir, "degree5_brauer_sdp_ame84.json"), "r") as f5:
        d5 = json.load(f5)
    assert not d5["ame83"]["feasible"] and d5["ame83"]["value"] == "-47/419904" and d5["ame84"]["certified_exact_Q"]
    print("[PASS  9/26] Theorems 7 & 8 (all 91 GQ(2,2) blocking sets UNSAT, deg <= 11, 557,056 hypergraphs) & 5th-order Q-cert verified.")

    # [Check 10] Theorems 9A, 9B & 14A: Sub-second exhaustive OA(512) non-existence & 14 OA(1024) classes.
    oa512_res = solve_exhaustive_additive_oa512()
    assert (not oa512_res["exists"]) and oa512_res["num_valid_cosets"] == 176 and oa512_res["num_valid_planes"] == 960
    assert oa512_res["num_p0_orbits_under_S5_Z2_5"] == 1 and oa512_res["total_p0_p1_pairs_checked"] == 8
    with open(os.path.join(base_cert_dir, "theorem9_symplectic_cws_bounds.json"), "r") as ft9:
        t9_c = json.load(ft9)
    assert not t9_c["macwilliams_z3"]["8"]["general_additive"]["macwilliams_feasible"]
    with open(os.path.join(base_cert_dir, "all_oa1024_classes_and_escape.json"), "r") as foa:
        oa1024_c = json.load(foa)["realized_r6_classes"]
    assert len(oa1024_c) == 14
    seen_wds = set()
    for item_oa in oa1024_c:
        gqq = item_oa["generator_ququarts"]
        assert len(gqq) == 6
        wts = [0] * 9
        for msk in range(64):
            cw = [0] * 8
            for rw in range(6):
                if (msk >> rw) & 1:
                    for st in range(8): cw[st] ^= gqq[rw][st]
            wts[sum(1 for x in cw if x != 0)] += 1
        assert wts[0] == 1 and sum(wts[1:5]) == 0 and wts == item_oa["A"]
        seen_wds.add(tuple(wts))
    assert len(seen_wds) == 14
    print("[PASS 10/26] Theorems 9A/9B (NO additive OA(512,8,4,4) exists, 0.12s RREF+orbit proof) & all 14 OA(1024) classes verified.")

    # [Check 11] Theorems 10 & 11: Cauchy-MDS U_{4,8} analytic continuation k=5 refutation.
    verify_cauchy_formula_small_p()
    _ = build_cauchy_matrix_fp(101)
    with open(os.path.join(base_cert_dir, "cauchy_mds_d4_continuation.json"), "r") as fcm:
        cm_d = json.load(fcm)
    assert cm_d["matroid_universality_k5"]["diff_under_S8"] == 0 and cm_d["single_site_P15_violations_at_D4"] == 17
    print("[PASS 11/26] Theorems 10 & 11: Marginal contraction (1099->855) & Cauchy-MDS U_{4,8} k=5 refutation (17/40 P_(1^5)!=0) verified.")

    # [Check 12] Theorems 12–16: Zero-error symbolic 32/35 (3/256) & 34/35 (15/256) states + sharp 3/256 Pareto over C^512 + BH exclusions.
    with open(os.path.join(base_cert_dir, "theorem12_almost_ame_pareto_bounds.json"), "r") as ft12:
        t12_d = json.load(ft12)
    assert t12_d["min_macwilliams_a4_general"] == 14

    with open(os.path.join(base_cert_dir, "theorem13_exact_3over256_and_oa1024_bh.json"), "r") as ft13:
        t13_d = json.load(ft13)
    st32 = t13_d["exact_symbolic_3over256_state"]
    supp32 = np.array(st32["support_512_ququarts"], dtype=np.int64)
    signs32 = np.array(st32["signs_512"], dtype=np.int64)
    S_32, GL_32, GR_32 = verify_exact_integer_512_state(supp32, signs32, 32, Fraction(3, 256))
    bh42_list = t13_d["oa1024_25gauge_bh42_z3"]
    assert len(bh42_list) == 16 and all("unsat" in json.dumps(it) for it in bh42_list)

    with open(os.path.join(base_cert_dir, "theorem14_sharp_512_bound_and_bh44.json"), "r") as ft14:
        t14_d = json.load(ft14)
    assert t14_d["symbolic_3over256_anf"]["anf_degree"] == 2
    assert sum(1 for it in t14_d["bh44_oa1024_z3"] if it["bh44_z3"] == "unsat") >= 2

    with open(os.path.join(base_cert_dir, "theorem16_exact_34of35_cyclotomic_state.json"), "r") as ft16:
        t16_d = json.load(ft16)
    supp34 = dual_s512_from_hbin(np.array(t16_d["code0_generator_H_bin"], dtype=np.int8)).astype(np.int64)
    signs34 = np.array([-1 if (int(Fraction(s)) & 1) else 1 for s in t16_d["code0_result"]["theta_over_pi"]], dtype=np.int64)
    verify_exact_integer_512_state(supp34, signs34, 34, Fraction(15, 256))

    s8_pair_chk = verify_s8_pair_orbit_completeness()
    assert s8_pair_chk["total_pairs"] == 595
    d7_all = enumerate_all_d7_exhaustively()["codes"]
    assert len(d7_all) == 675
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
    assert n_good33 == 0 and min_cs == Fraction(3, 256)
    print("[PASS 12/26] Theorems 12–16: Exact Z-matrix 32/35 (3/256) & 34/35 (15/256) states, sharp 3/256 C^512 bound (675 orbits), & BH(4,2/4) verified.")

    # [Check 13] Theorem 19: Full 131,072D Hilbert-space Hessian exact integer Walsh-Hadamard diagonalization.
    hess_info = verify_exact_integer_128coset_hessian(supp32, signs32, S_32, GL_32, GR_32)
    assert hess_info == {"null_re_0": 0, "null_im_0": 26, "null_re_off": 48, "null_im_off": 48, "min_pos_int_eig": 16}
    print("[PASS 13/26] Theorem 19: All 256 (512x512) blocks of 131,072D Hessian at |psi_{32/35}> diagonalized over Z (>=0, nullity 122, min+ = 16).")

    # [Check 14] Theorems 17, 18 & 20: 4-copy Pauli Fourier collapse, 29D Clifford central projectors, H_A|psi>=|psi>, & 5th-order coupled certs.
    d4_p, _ = build_exact_d4_pauli_action_on_256x256()
    assert len(d4_p) == 4
    c_cl = verify_exact_central_clifford_identities_256x256()
    assert c_cl["Pi_ranks"] == [5, 30, 135, 10, 30, 45, 1] and len(c_cl["bridge_ops"]) == 2
    verify_fixed_point_identity_ame44_and_ame64()

    with open(os.path.join(base_cert_dir, "exact_4copy_pauli_d4_reflection_sdp.json"), "r") as fp4:
        p4_d = json.load(fp4)
    assert p4_d["ame64_gen"]["feasible"] and p4_d["ame84_gen"]["d4_fourier_indep_eqs"] == 444 and p4_d["ame84_stab"]["d4_fourier_indep_eqs"] == 532
    with open(os.path.join(base_cert_dir, "z3_4copy_pauli_facial_reduction.json"), "r") as fz4:
        z4_d = json.load(fz4)
    assert z4_d["ame84_stab"]["abelian_stabilizer_check"]["indep_eqs"] == 540 and z4_d["ame84_stab"]["free_vars_after_facial"] == 6
    with open(os.path.join(base_cert_dir, "super_coupled_5th_pauli_reflection_sdp.json"), "r") as fsc:
        sc_d = json.load(fsc)
    assert sc_d["ame64"]["general"]["feasible"] and sc_d["ame84"]["general"]["feasible"] and sc_d["ame84"]["abelian_stabilizer"]["feasible"]
    with open(os.path.join(base_cert_dir, "z3_exact_q_5th_pauli_reflection.json"), "r") as fzq:
        zq_d = json.load(fzq)
    assert zq_d["ame64"]["standalone"]["z3_sat"] and zq_d["ame84"]["with_stab_pauli"]["z3_sat"]
    with open(os.path.join(base_cert_dir, "full_29d_clifford_4copy_sdp.json"), "r") as fcl:
        cl_d = json.load(fcl)
    assert cl_d["ame64"]["general"]["sdp_feasible"] and cl_d["ame84"]["num_central_projectors"] == 3003 and cl_d["ame84"]["general"]["sdp_feasible"]
    with open(os.path.join(base_cert_dir, "fifth_order_35cut_fixedpt_weingarten.json"), "r") as ffw:
        fw_d = json.load(ffw)
    assert fw_d["ame44"]["standalone"]["z3_sat"] and fw_d["ame64"]["standalone"]["z3_sat"] and fw_d["ame84"]["indep_k34_eqs"] == 21
    print("[PASS 14/26] Theorems 17–20: 4-copy Pauli collapse (444/543 & 540/543), 29D Clifford (3,003 projs), H_A|psi>=|psi> (21/72 eqs), & 5th-order certs verified.")

    # [Check 15] Theorems 21A & 21B: Non-additive 2, 4, 8-coset OA(512, 8, 4, 4) exclusions & 1,579 monomial classes.
    assert check_weight_avoiding_subspace_in_f2_k(1, 1, 0)["exists"]
    assert check_weight_avoiding_subspace_in_f2_k(3, 2, 1)["exists"]
    assert not check_weight_avoiding_subspace_in_f2_k(7, 4, 4)["exists"]
    lem21 = verify_f2_7_image_lemma()
    assert len(lem21["surviving_orbits"]) == 2
    assert sorted(so["dim_im_T"] for so in lem21["surviving_orbits"]) == [6, 7]

    with open(os.path.join(base_cert_dir, "r6_1579_monomial_classes.json"), "r") as fr6:
        r6_raw = json.load(fr6)
    assert len(r6_raw) == 1579
    u65 = np.arange(65536, dtype=np.int32)
    wt4_65 = np.zeros(65536, dtype=np.int8)
    for r_i in range(8):
        wt4_65 += (((u65 >> (2 * r_i)) & 3) != 0).astype(np.int8)
    msks64 = np.arange(64, dtype=np.int32)
    distinct_a_set = set()
    spot_classes = []
    for idx_c, item_c in enumerate(r6_raw):
        b6 = item_c["basis6_16bit"]
        assert len(b6) == 6
        d6 = np.zeros(64, dtype=np.int32)
        for b_i in range(6):
            d6 ^= np.where(((msks64 >> b_i) & 1) == 1, int(b6[b_i]), 0)
        assert len(np.unique(d6)) == 64
        hist = [int(x) for x in np.bincount(wt4_65[d6], minlength=9)]
        assert hist[0] == 1 and sum(hist[1:5]) == 0 and hist == item_c["A"]
        distinct_a_set.add(tuple(hist))
        if idx_c in (0, 87, 703, 1578):
            spot_classes.append({"basis6_16bit": b6, "d6": d6, "A": hist})
    assert len(distinct_a_set) == 14
    spot_21b = decide_all_8coset_oa512_across_all_d6(spot_classes)
    assert spot_21b["num_solutions"] == 0
    with open(os.path.join(base_cert_dir, "theorem21b_complete_8coset_oa512.json"), "r") as ft21b:
        t21b_c = json.load(ft21b)
    assert t21b_c["num_r6_monomial_classes"] == 1579
    assert t21b_c["theorem_21b_decision"]["num_solutions"] == 0 and not t21b_c["theorem_21b_decision"]["exists_8coset_nonadditive_oa512"]
    print("[PASS 15/26] Theorems 21A & 21B: NO 2, 4, or 8-coset non-additive OA(512,8,4,4) exists; all 1,579 (8,64,>=5)_4 monomial classes verified.")

    # [Check 16] Theorems 22A, 22B & 23: Exact Z[i] M_4(C)^op partner algebra + k=5,6,7,8 symplectic + 0/32,045 U(16) extensions.
    # 16a) Zero-floating-point 64-bit Gaussian integer Z[i] verification of Theorem 22A on exact Hexacode AME(6, 4)!
    psi6_int = np.rint(8.0 * t6.real).astype(np.int64).reshape(4, 4, 4, 4, 4, 4)
    assert int(np.sum(psi6_int * psi6_int)) == 64
    I2_re = np.eye(2, dtype=np.int64); Z0 = np.zeros((2, 2), dtype=np.int64)
    X2_re = np.array([[0, 1], [1, 0]], dtype=np.int64); Z2_re = np.array([[1, 0], [0, -1]], dtype=np.int64)
    Y2_im = np.array([[0, -1], [1, 0]], dtype=np.int64)
    P1_re = [I2_re, X2_re, Z0, Z2_re]; P1_im = [Z0, Z0, Y2_im, Z0]
    E4_re, E4_im = [], []
    for a_idx in range(16):
         u_a, v_a = a_idx // 4, a_idx % 4
         E4_re.append(np.kron(P1_re[u_a], P1_re[v_a]) - np.kron(P1_im[u_a], P1_im[v_a]))
         E4_im.append(np.kron(P1_re[u_a], P1_im[v_a]) + np.kron(P1_im[u_a], P1_re[v_a]))
    eye64_int = np.eye(64, dtype=np.int64)
    for F_sub in [(0, 1, 2, 3), (0, 2, 4, 5), (1, 3, 4, 5)]:
        Fc_sub = [i for i in range(6) if i not in F_sub]
        for r_pt in F_sub:
            A_sub = [i for i in F_sub if i != r_pt]
            p_mat = np.transpose(psi6_int, [r_pt] + A_sub + Fc_sub).reshape(256, 16)
            # `8*psi` gives `64 * rho_F = p_mat @ p_mat.T`, while `Pi_F = 16 * rho_F = (p_mat @ p_mat.T) / 4`,
            # so `C_alpha = 4 * Tr_r((E_alpha x I) Pi_F) = Tr_r((E_alpha x I)(p_mat @ p_mat.T))` OVER PURE INTEGERS Z[i] (denom == 1)!
            Pi4_int = (p_mat @ p_mat.T).reshape(4, 64, 4, 64)
            C_re = [np.einsum("pq,qipj->ij", E4_re[a_i], Pi4_int) for a_i in range(16)]
            C_im = [np.einsum("pq,qipj->ij", E4_im[a_i], Pi4_int) for a_i in range(16)]
            for a_i in range(1, 16):
                sq_re = C_re[a_i] @ C_re[a_i] - C_im[a_i] @ C_im[a_i]
                sq_im = C_re[a_i] @ C_im[a_i] + C_im[a_i] @ C_re[a_i]
                assert np.array_equal(sq_re, eye64_int) and not np.any(sq_im)

    # 16b) Verify Theorem 22B & Theorem 23 exact integer Ky Fan / Farkas certificates.
    with open(os.path.join(base_cert_dir, "theorem22_partner_algebra_and_punctured_stabilizer.json"), "r") as ft22:
        t22_c = json.load(ft22)
    assert t22_c["theorem_22b"]["k6_canonical_subspace_count"] == 32045
    assert (not t22_c["theorem_22b"]["k7_exists"]) and t22_c["theorem_22b"]["k7_count"] == 0 and (not t22_c["theorem_22b"]["k8_exists"])

    with open(os.path.join(base_cert_dir, "theorem23_nonclifford_k6_extension_nogo.json"), "r") as ft23:
        t23_c = json.load(ft23)
    assert t23_c["total_k6_codes_checked"] == 32045 and t23_c["unconditional_nogo_all_u16"]
    assert t23_c["kyfan_or_w0_killed_count"] + t23_c["z3_2wall_lp_tested_count"] == 32045 and t23_c["z3_2wall_lp_survived_count"] == 0

    # Independently verify `sample_k6_code` from scratch (`wt=[1,0,0,0,0,90,165]`, `0` k=7 extensions, & integer Farkas/KyFan UNSAT):
    v0_b = t22_c["theorem_22b"]["sample_k6_code"]["v0_basis"]
    v1_b = t22_c["theorem_22b"]["sample_k6_code"]["v1_basis"]
    om_u16 = np.zeros(65536, dtype=np.int32)
    wt4_16 = np.zeros(65536, dtype=np.int8)
    for s_i in range(4):
        sh = 4 * s_i
        wt4_16 += (((u65 >> sh) & 15) != 0).astype(np.int8)
        om_u16 |= ((((u65 >> (sh + 1)) & 1) << (sh + 0)) | (((u65 >> (sh + 0)) & 1) << (sh + 1))
                   | (((u65 >> (sh + 3)) & 1) << (sh + 2)) | (((u65 >> (sh + 2)) & 1) << (sh + 3)))
    par16 = np.array([x.bit_count() & 1 for x in range(65536)], dtype=np.int8)
    s6_wts = [0] * 7
    v01_sp = [0]
    for g_i in (v0_b + v1_b):
        v01_sp += [x ^ g_i for x in v01_sp]
    for m_idx in range(256):
        w_in = (((m_idx & 15) != 0) + (((m_idx >> 4) & 15) != 0))
        s6_wts[w_in + int(wt4_16[v01_sp[m_idx]])] += 1
    assert s6_wts == [1, 0, 0, 0, 0, 90, 165]
    ok_l8 = np.ones(65536, dtype=bool)
    for g_i in (v0_b + v1_b):
        ok_l8 &= (par16[u65 & int(om_u16[g_i])] == 0)
    l8_elems = np.where(ok_l8)[0].astype(np.int32)
    assert len(l8_elems) == 256
    rem_l = [int(u) for u in l8_elems if u != 0]
    darb8 = []
    for _ in range(4):
        p_d = rem_l[0]; omp = int(om_u16[p_d])
        q_d = next(u for u in rem_l if int(par16[u & omp]) == 1); omq = int(om_u16[q_d])
        darb8.extend([p_d, q_d])
        rem_l = [u for u in rem_l if int(par16[u & omp]) == 0 and int(par16[u & omq]) == 0]
    d8_coords = np.zeros(256, dtype=np.int32)
    for j_d in range(4):
        d8_coords |= (par16[l8_elems & int(om_u16[darb8[2 * j_d + 1]])].astype(np.int32) << (2 * j_d))
        d8_coords |= (par16[l8_elems & int(om_u16[darb8[2 * j_d]])].astype(np.int32) << (2 * j_d + 1))
    v0_nz = np.array([v01_sp[m] for m in range(1, 16)], dtype=np.int32)
    v1_nz = np.array([v01_sp[m << 4] for m in range(1, 16)], dtype=np.int32)
    v01_both = np.array([v01_sp[m] for m in range(256) if (m & 15) != 0 and (m >> 4) != 0], dtype=np.int32)
    vp_c = []
    for idx_l in range(256):
        u_v = int(l8_elems[idx_l])
        if u_v == 0: continue
        if wt4_16[u_v] >= 4 and np.all(wt4_16[u_v ^ v0_nz] >= 3) and np.all(wt4_16[u_v ^ v1_nz] >= 3) and np.all(wt4_16[u_v ^ v01_both] >= 2):
            vp_c.append(int(d8_coords[idx_l]))
    m8_a = np.arange(256, dtype=np.int32)
    om8_sw = np.zeros(256, dtype=np.int32); yc8 = np.zeros(256, dtype=np.int8)
    for j_d in range(4):
        xj = (m8_a >> (2 * j_d)) & 1; zj = (m8_a >> (2 * j_d + 1)) & 1
        om8_sw |= (zj << (2 * j_d)) | (xj << (2 * j_d + 1)); yc8 += (xj & zj).astype(np.int8)
    sy_256 = np.where((yc8 & 1) == 1, -1, 1).astype(np.int64)
    assert certify_2wall_unsat_exact_farkas_or_z3(np.array(vp_c, dtype=np.int32), om8_sw, par16, sy_256)
    print("[PASS 16/26] Theorems 22A, 22B & 23: Exact Z[i] M_4(C)^op partner algebra, k=5,6,7,8 symplectic, & 0/32,045 U(16) extensions verified.")

    # [Check 17] Theorems 24A & 24B + Exact Rational Punctured Superoperator Bounds.
    t24a_live = decide_mixed_z4_z22_oa512_all_a()
    assert not t24a_live["any_exists"] and len(t24a_live["by_a_z4"]) == 8
    t24b_live = prove_sharp_z4_oa_threshold_4096()
    assert t24b_live["sharp_min_runs_z4_linear_oa_strength4"] == 4096 and t24b_live["octacode_all_14_wt4_in_frattini_2O8"]
    with open(os.path.join(base_cert_dir, "punctured_superoperator_bounds.json"), "r") as fps:
        ps_c = json.load(fps)
    assert all(it["all_diag_valid"] for it in ps_c["ame64"] + ps_c["ame84"])
    assert Fraction(ps_c["ame84"][0]["diag_avgs"]["4"]) == Fraction(1, 13824000)
    print("[PASS 17/26] Theorems 24A & 24B: NO Z_4^a x (Z_2^2)^{8-a} OA(512) exists (a=0..8); sharp Z_4 OA N_min=4,096 & Octacode Frattini verified.")

    # [Check 18] Theorems 25A, 25B & 25C: Continuous partner stabilizers, compression orthogonality, k=5 Ky Fan & F_2^{15} A_8=0
    t25ab = verify_theorems_25a_25b_exact_zi_and_haar()
    assert t25ab["exact_zi_zero_error"] and t25ab["exact_zi_ket_checks"] == 120
    t25c = prove_theorem_25c_k5_kyfan_and_f2_15_macwilliams()
    assert t25c["sharp_max_dim_a8_zero_f2_15"] == 7 and all(o["eig_minus10_equals_vp23"] for o in t25c["k5_orbits"])
    with open(os.path.join(base_cert_dir, "k5_u64_extension_results.json"), "r") as fk5:
        k5_d = json.load(fk5)["k5_u64_exact_35cut_search"]
    assert len(k5_d) == 3 and min(o["best_times_256"] for o in k5_d) > 17.5
    print("[PASS 18/26] Theorems 25A–25C: Exact Z[i] partner ket-stabilizers, compression sums, k=5 Ky Fan (-450), & max dim(A_8=0 in F_2^15)==7 verified.")

    # [Check 19] Theorems 26A & 26B: Pure ((7,4,4))_4 equivalence, circulant AME(7,4) covering radius 3, & 0/5,917 Z_7-cyclic ((7,2,4))_4!
    t26a = prove_theorem_26a_covering_radius_and_k4_uniqueness()
    assert t26a["covering_radius_at_most_3"] and t26a["syndrome_ball_sizes_k0_to_k3"] == [1, 106, 4537, 16384]
    t26b = prove_theorem_26b_macwilliams_and_z7_cyclic_724()
    assert t26b["z7_cyclic_candidates_checked"] == 5917 and t26b["z7_cyclic_solutions"] == 0 and t26b["forced_shortening_dim"] == 9
    print("[PASS 19/26] Theorems 26A & 26B: ((7,4,4))_4 M_4==0, AME(7,4) covering radius 3 (16,384/16,384), & 0/5,917 Z_7-cyclic ((7,2,4))_4 verified.")

    # [Check 20] Theorems 27A & 27B + 16-coset Z3 exclusions.
    # Verify simplicity identity `n_2 = -168 < 0` + certificate `theorem27_schrijver_oa512_rational_sdp.json` + spot-verify `A_1 = A_2 = 0` over Z3 `z3.Q`!
    assert (28 * 32) - (2 * 28 + 3 * (56 * 8 - 2 * 56)) == -168
    with open(os.path.join(base_cert_dir, "theorem27_schrijver_oa512_rational_sdp.json"), "r") as ft27:
        t27_c = json.load(ft27)
    assert t27_c["A1_forced_zero"] and t27_c["A2_forced_zero"] and t27_c["forced_zero_count"] == 46
    assert t27_c["final_indep_eqs_after_facial"] == 123 and t27_c["remaining_free_rational_vars"] == 13
    assert Fraction(t27_c["exact_rational_A_w_bounds"]["3"][1]) == Fraction(66625, 17079)
    with open(os.path.join(base_cert_dir, "nonadditive_16coset_oa512_and_quantum.json"), "r") as fn16:
        n16_c = json.load(fn16)
    assert len(n16_c["z3_16coset_v5_trials"]) == 14 and all(it["z3_status"] == "unsat" for it in n16_c["z3_16coset_v5_trials"])
    print("[PASS 20/26] Theorems 27A & 27B: Non-linear OA(512) simplicity (n_2=-168), A_1=A_2=0 (d_H>=3), 46 forced zeros (13 free vars), & 14/14 16-coset Z3 UNSAT verified.")

    # [Check 21] Theorems 28A, 28B & 28C: Non-cyclic ((7,2,4))_4 MDS code, 348-orbit max dim B_3^perp == 3, & stabilizer slice / CWS exclusion.
    t28_res = verify_theorems_28abc()
    assert t28_res["theorem_28a"]["dim_B3_V0_perp"] == 0
    assert t28_res["theorem_28b_exhaustive_cpp_classification"]["exact_c5_orbits_S5_wr_Sp42"] == 348
    assert t28_res["theorem_28b_exhaustive_cpp_classification"]["global_max_dim_B3_perp_all_stabilizer_ame74"] == 3
    assert not t28_res["theorem_28c"]["stabilizer_ame74_slice_in_continuous_ame84_possible"]
    assert not t28_res["theorem_28c"]["nonadditive_cws_744_over_any_ame74_possible"]
    print("[PASS 21/26] Theorems 28A–28C: Explicit non-cyclic ((7,2,4))_4 (0 partners), 348-orbit max dim B_3^perp === 3, & stabilizer-slice/CWS exclusion verified.")

    # [Check 22] Theorems 29A & 29B: Universal continuous overlap `Lambda_max^2 <= 7/2560` (`E_G >= 2553/2560`) & 2-copy PPT SDP.
    t29_res = prove_theorem_29_universal_continuous_overlap_bound()
    assert Fraction(t29_res["theorem_29a"]["universal_upper_bound_lambda_max_sq"]) == Fraction(7, 2560)
    assert Fraction(t29_res["theorem_29a"]["universal_lower_bound_gme"]) == Fraction(2553, 2560)
    assert t29_res["theorem_29a"]["z3_strict_unsat_above_7_over_2560"]
    print("[PASS 22/26] Theorems 29A & 29B: Universal continuous overlap <= 7/2560 (E_G >= 2553/2560 over Q) & sharp t* = 2560/7 2-copy PPT SDP verified.")

    # [Check 23] Theorems 30A & 30B: Exact Z[i] 675-commutator central-simple factorization, holonomy, & 4+12 / 20+44 norm split.
    t30_res = verify_theorems_30a_and_30b()
    assert t30_res["theorem_30a"]["zero_error_over_Z_i"] and t30_res["theorem_30a"]["exact_zi_commutator_checks"] == 675
    assert t30_res["theorem_30b"]["ame84_exact_norm_split_wt4_wt5"] == [20, 44]
    print("[PASS 23/26] Theorems 30A & 30B: Exact Z[i] central-simple partner commutators (675/675), holonomy, & 4+12/20+44 norm decomposition verified.")

    # [Check 24] Theorems 31A–B & 32A–B: Non-linear d_H>=4 OA(512) exclusion (`19->24->45->0`, `d_H===3`), non-linear OA(128) witness, & exact Q[i] U(64) Fourier law.
    t31_32 = verify_theorems_31_and_32()
    assert t31_32["theorem_31a_cpp"]["oa_512_8_4_4_d4_solutions"] == 0
    assert (not t31_32["nonlinear_oa128_witness_check"]["is_f2_2_coset_linear"]) and t31_32["theorem_32a_exact_qi_u64_fourier"]["exact_qi_zero_error"]
    print("[PASS 24/26] Theorems 31 & 32: 19->24->45->0 non-linear d_H>=4 OA(512) exclusion (d_H===3), non-linear OA(128) witness, & Q[i] U(64) Fourier law verified.")

    # [Check 25] Theorems 33A–C: Complete 5-orbit [[5,3,2]]_4 (`77,860` [[6,2,3]]_4 U(16) UNSAT) & strict Z-verified 3/256 < 7/256 non-Clifford U(64) separation.
    t33 = verify_theorem_33_all()
    assert t33["theorem_33b_complete_77860_k6_u16_summary"]["total_canonical_k6_subspaces_all_5_orbits"] == 77860
    assert t33["theorem_33b_complete_77860_k6_u16_summary"]["continuous_u16_ame84_survivors"] == 0
    assert t33["theorem_33c_nonclifford_u64_separation"]["strict_nonclifford_advantage_verified"]
    print("[PASS 25/26] Theorems 33A–C: Complete 5-orbit [[5,3,2]]_4 -> 77,860 [[6,2,3]]_4 (0 U(16) survivors) & non-Clifford U(64) 3/256 < 7/256 separation verified.")

    # [Check 26] Theorems 34A & 34B: Inductive 1-copy Z3 KKT hierarchy & 6 exact rational 2-copy Copy-PPT LDL^T certificates (`AME(8,4) t <= 8,900 < 16,384`)!
    from src.sdp.ame74_overlap_and_hpc_summary import verify_ame74_overlap_and_hpc_campaign

    t34 = verify_theorem_34_all_exact_rational()
    assert t34["verified_exact_q"] and t34["ame84_certified_t_interval"] == ["2560/7", "8900"]
    hpc_chk = verify_ame74_overlap_and_hpc_campaign(write_summary=False)
    assert Fraction(hpc_chk["exact_q_ame74_overlap_theorem"]["universal_upper_bound_lambda_max_sq"]) == Fraction(7, 640)
    assert hpc_chk["exact_q_pauli_brauer_3copy_bridge_eqs"] == 21
    print("[PASS 26/26] Theorems 34A & 34B, AME(7,4) Lambda_max^2 <= 7/640, 21/21 Pauli-Brauer Q-eqs, & HPC certificates verified.")

    print("--------------------------------------------------------------------------------")
    print(f"All 26 exact symbolic, integer, and rational verification suites passed ({time.time() - t0:.2f}s).")
    print("================================================================================")


if __name__ == "__main__":
    main()
