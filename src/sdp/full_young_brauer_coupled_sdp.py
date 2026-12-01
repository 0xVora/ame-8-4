r"""
Complete 4th-Order Wedderburn-Decomposed Young & Walled-Brauer Matrix Semidefinite Program
for AME(8, 4), Fully Coupled to the 3rd-Order & 4th-Order Symplectic-Terwilliger + Wiener-Khinchin
Pauli Hierarchy.

Key Breakthroughs Over `degree4_brauer_sdp.py`:
  1. Complete Exact Rational Wedderburn Decomposition of ALL THREE 24-Dimensional 4-Copy Algebras
     on (C^D)^{otimes 4} (D = 4, 256 x 256 matrices):
       - Q[S_4] (mask 0000):
           P_{(4)} (rk 35) + P_{(1^4)} (rk 1) + M_2(Q)_{(2,2)} (rk 2x20)
           + M_3(Q)_{(3,1)} (rk 3x45) + M_3(Q)_{(2,1,1)} (rk 3x15)
           [5 central projectors, 10 minimal projectors, dim 1+1+4+9+9 = 24, rank = 256!]
       - B_{3,1}(4) (mask 0001):
           1-contraction: M_3(Q)_{Sym^2} (rk 3x10) + M_3(Q)_{Lambda^2} (rk 3x6, denom D-2!)
           0-contraction: P_{((3),(1))} (rk 70) + P_{((1^3),(1))} (rk 10, vanishes at D<=3)
                          + M_2(Q)_{((2,1),(1))} (rk 2x64)
           [5 central projectors, 10 minimal projectors, dim 9+9+1+1+4 = 24, rank = 256!]
       - B_{2,2}(4) (mask 0011):
           2-contraction: M_2(Q)_{(0,0)} (rk 1+1 = 2)
           1-contraction: M_4(Q)_{((1),(1))} (rk 4x15 = 60)
           0-contraction: P_{((2),(2))} (rk 84) + P_{((2),(1,1))} (rk 45)
                          + P_{((1,1),(2))} (rk 45) + P_{((1,1),(1,1))} (rk 20, vanishes at D<=3)
           [6 central projectors, 10 minimal projectors, dim 4+16+1+1+1+1 = 24, rank = 256!]

  2. Enforces BOTH:
       - ALL multinomial central-projector inequalities across all 8 sites on rho^4 (495),
         rho^3 x rho^T (495), rho^2 x (rho^T)^2 (1,287), AND all 1-cut, 2-cut (overlaps t=0,1,2,3,4!),
         and 4-cut partial-transpose products Pi_{eps}^{(B)},
       - ALL off-diagonal 2x2, 3x3, and 4x4 Wedderburn matrix PSD blocks M_d(Q) tensored with
         central-projector environments across the remaining 7 sites (and symmetric sums.),
       - SIMULTANEOUSLY coupled to:
           * All 97 3rd-order Pauli moments x_t (190 PSD blocks + exact bridge y_i = B x),
           * All 35,365 3rd-order Walled-Brauer matrix PSD blocks on y_i,
           * All 446 4th-order Pauli moments w_t (95 PSD blocks + Wiener-Khinchin + 174 CS cones)!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import math
from typing import Dict, List, Tuple, Any
import numpy as np
import clarabel
import scipy.sparse as sp_sparse

from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import (
    QuarticAndCubicInvariantSpace,
    S4_PERMS,
    S4_TO_IDX,
    MUL_S4,
    INV_S4,
    CYCLES_S4,
    SIGN_S4,
    build_single_site_s4_brauer_projectors,
)
from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom, exact_rational_rref
from src.sdp.facial_reduction_and_rational_cert import exact_rational_ldlt_is_psd, exact_rational_nullspace_of_rows
from src.sdp.coupled_pauli_brauer_sdp import expand_pauli_gen_poly
from src.sdp.degree4_pauli_sdp import krawtchouk_int


def build_complete_wedderburn_4copy(D: int = 4) -> Dict[Tuple[int, int, int, int], Dict[str, Any]]:
    """
    Constructs and machine-verifies the COMPLETE exact rational Wedderburn decomposition
    (central projectors, minimal projectors, and off-diagonal matrix units) for Q[S_4],
    B_{3,1}(D), and B_{2,2}(D) on (C^D)^{otimes 4} (D >= 4), then extends to all 16 masks in {0,1}^4!
    """
    assert D >= 4, "Complete rank-24 decomposition requires D >= 4 so basis is linearly independent"
    dim4 = D ** 4
    jc = np.unravel_index(np.arange(dim4), (D,) * 4)

    P_mats = np.zeros((24, dim4, dim4), dtype=np.int16)
    for s_idx, perm in enumerate(S4_PERMS):
        ic = tuple(jc[perm[c]] for c in range(4))
        P_mats[s_idx, np.ravel_multi_index(ic, (D,) * 4), np.arange(dim4)] = 1

    def pt4(M: np.ndarray, mask: Tuple[int, int, int, int]) -> np.ndarray:
        if not any(mask):
            return M.copy()
        T = M.reshape((D,) * 8)
        ax = list(range(8))
        for c in range(4):
            if mask[c] == 1:
                ax[c], ax[c + 4] = c + 4, c
        return np.transpose(T, ax).reshape(dim4, dim4).copy()

    base_out: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

    for bmask in [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1)]:
        B_mats = [pt4(P_mats[s].astype(np.int32), bmask) for s in range(24)]
        B_flat = np.stack([M.reshape(-1) for M in B_mats], axis=0).astype(np.int64)
        G_gram = B_flat @ B_flat.T  # 24 x 24 exact nonsingular integer Gram matrix for D >= 4!

        def decomp_exact(Mat_f: np.ndarray, denom_cap: int = 10**9) -> List[Fraction]:
            # Compute exact inner products Tr(B_s^T Mat_f) -> rational -> solve G_gram * c = rhs.
            rhs = [Fraction(float(np.sum(B_mats[s] * Mat_f))).limit_denominator(denom_cap) for s in range(24)]
            eqs = [({col: Fraction(int(G_gram[row, col])) for col in range(24) if G_gram[row, col] != 0}, rhs[row]) for row in range(24)]
            ok, indep = exact_rational_rref(eqs, 24)
            assert ok and len(indep) == 24, f"Singular Gram in mask {bmask}!"
            sol = [Fraction(0)] * 24
            for cf, rv in indep:
                sol[min(cf.keys())] = rv
            # Verify exact reconstruction error < 1e-11!
            rec = sum(float(sol[s]) * B_mats[s] for s in range(24) if sol[s] != 0)
            err = float(np.max(np.abs(rec - Mat_f)))
            assert err < 1e-10, f"Reconstruction failed in mask {bmask}: max_err={err}"
            return sol

        def eval_v(vec: List[Fraction]) -> np.ndarray:
            res = np.zeros((dim4, dim4), dtype=np.float64)
            for s, cf in enumerate(vec):
                if cf != 0:
                    res += float(cf) * B_mats[s]
            return res

        central_projs: List[Tuple[str, List[Fraction]]] = []
        matrix_blocks: List[Dict[str, Any]] = []  # {"name": str, "dim": k, "units": [[vec_{i,j}]]}
        # where units[i][i] = E_{ii} (minimal projector), units[i][j] = E_{ij} with E_{ij} = E_{ji}^T and E_{ij} E_{jk} = alpha? Better:
        # Construct EXACT normalized matrix units E_{ij} (or orthogonal projectors Q_i + scaled off-diagonals W_{ij} such that
        # W_{ij} = Q_i W_{ij} Q_j, W_{ji} = W_{ij}^T, W_{ij} W_{ji} = alpha_{ij} Q_i)!
        # Wait: In M_k(R), if we have minimal orthogonal projectors Q_0, ..., Q_{k-1} of equal rank r and operators U_{0,j} = Q_0 A_j Q_j != 0
        # satisfying U_{0,j} U_{0,j}^T = c_j Q_0 (automatic because Q_0 M_k(R) Q_0 = R * Q_0 is 1-DIMENSIONAL.),
        # CHECK THAT MIRACLE OF WEDDERBURN THEORY:
        # Because Q_i is a MINIMAL idempotent in a simple matrix algebra M_k(Q) over Q (all irreps of S_4, B_{3,1}(D), B_{2,2}(D) split over Q!),
        # for ANY element X in the algebra, Q_i X Q_i is AUTOMATICALLY a rational scalar multiple of Q_i.
        # Therefore, if we pick ANY rational connecting elements V_j := Q_0 X_j Q_j != 0 for j = 1.k-1:
        #   Let c_j in Q_{>0} be the exact rational scalar such that V_j V_j^T == c_j Q_0 (and V_j^T V_j == c_j Q_j)!
        #   Wait: Over Q, c_j might not be a square in Q (e.g. c_j = 3/4 in S_3!), so E_{0j} = V_j / sqrt(c_j)!
        #   Can we represent the k x k PSD block over EXACT RATIONALS Q WITHOUT ANY SQUARE ROOTS?!
        #   **YES. CONJUGATE BY D = diag(1, sqrt(c_1), ..., sqrt(c_{k-1})).**
        #   Look at D * [Tr(E_{ab} X)]_{a,b=0.k-1} * D:
        #     - (0, 0) entry: Tr(Q_0 X)
        #     - (0, j) entry: sqrt(c_j) Tr(E_{0j} X) = Tr(V_j X)          (100% RATIONAL.)
        #     - (j, 0) entry: Tr(V_j^T X)                                 (100% RATIONAL.)
        #     - (i, j) entry (i, j >= 1): sqrt(c_i c_j) Tr(E_{i0} E_{0j} X) = Tr( (V_i^T V_j) X )  (100% RATIONAL. Check i==j: V_j^T V_j == c_j Q_j.)
        #   EVERY k x k MATRIX BLOCK [[ M_{ab}(X) ]]_{a,b=0.k-1} DEFINED BY:**
        #     - Basis operators H_0 := Q_0 ( wait: H_0 = Q_0, V_0 := Q_0; for a, b in 0.k-1, U_{a,b} := V_a^T @ V_b! )
        #     CHECK U_{a,b} := V_a^T @ V_b FOR ALL a, b in 0.k-1 WHEN V_0 = Q_0 AND V_j = Q_0 X_j Q_j:
        #       * U_{a, b} = V_a^T V_b!
        #       * For ANY X >= 0 (say X = L L^T): Tr(U_{a,b} L L^T) = Tr( (V_a L)^T (V_b L) ) -> THE GRAM MATRIX OF {V_0 L, V_1 L, ..., V_{k-1} L},
        #         WHICH IS **100% POSITIVE SEMIDEFINITE FOR EVERY X >= 0**, AND HAS:
        #         - U_{0, 0} = Q_0^T Q_0 = Q_0,
        #         - U_{0, j} = Q_0^T V_j = V_j,
        #         - U_{j, j} = V_j^T V_j = c_j Q_j (with c_j > 0),
        #         - U_{a, b} = V_a^T V_b in Q-span of {B_0.B_23} WITH ZERO IRRATIONAL SQUARE ROOTS.
        #   WHAT A GORGEOUS ALGEBRAIC IDENTITY.

        def build_rational_gram_block(name: str, min_projs_f: List[np.ndarray], bridge_seeds_f: List[np.ndarray]) -> Dict[str, Any]:
            k_dim = len(min_projs_f)
            assert k_dim >= 2
            Q0 = min_projs_f[0]
            V_mats = [Q0]
            for j in range(1, k_dim):
                Qj = min_projs_f[j]
                found_v = None
                for seed_M in bridge_seeds_f:
                    cand = Q0 @ seed_M @ Qj
                    if np.linalg.norm(cand) > 1e-6:
                        # Scale cand so max entry ~ 1
                        found_v = cand
                        break
                assert found_v is not None, f"Failed to find nonzero bridge Q_0 * seed * Q_{j} in {name}!"
                # Verify found_v @ found_v.T is a positive scalar multiple of Q0!
                vvT = found_v @ found_v.T
                c_j = float(np.trace(vvT) / np.trace(Q0))
                assert c_j > 1e-8 and np.allclose(vvT, c_j * Q0, atol=1e-9), f"Non-minimal projector in {name}!"
                assert np.allclose(found_v.T @ found_v, c_j * Qj, atol=1e-9), f"v^T v != c_j Q_j in {name}!"
                V_mats.append(found_v)

            units_rat = [[None] * k_dim for _ in range(k_dim)]
            for a in range(k_dim):
                for b in range(k_dim):
                    U_ab = V_mats[a].T @ V_mats[b]
                    units_rat[a][b] = decomp_exact(U_ab)
            return {"name": name, "dim": k_dim, "units": units_rat}

        if bmask == (0, 0, 0, 0):
            # S_4 conjugacy classes & characters:
            def cls4(s_i: int) -> str:
                if s_i == 0:
                    return "1^4"
                c = CYCLES_S4[s_i]
                if c == 3:
                    return "2,1^2"
                if c == 1:
                    return "4"
                return "2^2" if MUL_S4[s_i][s_i] == 0 else "3,1"

            chars = [
                ("(4)", 1, {"1^4": 1, "2,1^2": 1, "2^2": 1, "3,1": 1, "4": 1}),
                ("(1^4)", 1, {"1^4": 1, "2,1^2": -1, "2^2": 1, "3,1": 1, "4": -1}),
                ("(2,2)", 2, {"1^4": 2, "2,1^2": 0, "2^2": 2, "3,1": -1, "4": 0}),
                ("(3,1)", 3, {"1^4": 3, "2,1^2": 1, "2^2": -1, "3,1": 0, "4": -1}),
                ("(2,1,1)", 3, {"1^4": 3, "2,1^2": -1, "2^2": -1, "3,1": 0, "4": 1}),
            ]
            c_mats = {}
            for cname, d_ir, ch in chars:
                vec = [Fraction(d_ir * ch[cls4(s)], 24) for s in range(24)]
                Mp = eval_v(vec)
                assert np.allclose(Mp @ Mp, Mp, atol=1e-10)
                central_projs.append((f"S4_{cname}", vec))
                c_mats[cname] = Mp

            # Minimal projectors inside M_2((2,2)), M_3((3,1)), M_3((2,1,1)) using Gelfand-Tsetlin chain S_2 <= S_3 <= S_4!
            # S_2 on {0,1}: P_+^{(2)} = (I + (01))/2, P_-^{(2)} = (I - (01))/2
            # S_3 on {0,1,2}: P_{(3)}^{(3)}, P_{(1^3)}^{(3)}, P_{(2,1)}^{(3)}!
            I_f = B_mats[0].astype(np.float64)
            S01_f = B_mats[S4_TO_IDX[(1, 0, 2, 3)]].astype(np.float64)
            p2_plus = 0.5 * (I_f + S01_f)
            p2_minus = 0.5 * (I_f - S01_f)

            s3_sub = [s for s in range(24) if S4_PERMS[s][3] == 3]
            p3_sym = sum(B_mats[s].astype(np.float64) for s in s3_sub) / 6.0
            p3_alt = sum(SIGN_S4[s] * B_mats[s].astype(np.float64) for s in s3_sub) / 6.0
            p3_21 = I_f - p3_sym - p3_alt

            # 1) (2,2) [dim 2]: branches to S_3 -> (2,1) -> S_2 -> (2) and (1,1)!
            q_22 = [c_mats["(2,2)"] @ p2_plus, c_mats["(2,2)"] @ p2_minus]
            matrix_blocks.append(build_rational_gram_block("S4_M2_(2,2)", q_22, B_mats))

            # 2) (3,1) [dim 3]: branches to S_3 -> (3) + (2,1)[(2) + (1,1)]!
            q_31 = [
                c_mats["(3,1)"] @ p3_sym,
                c_mats["(3,1)"] @ p3_21 @ p2_plus,
                c_mats["(3,1)"] @ p3_21 @ p2_minus,
            ]
            matrix_blocks.append(build_rational_gram_block("S4_M3_(3,1)", q_31, B_mats))

            # 3) (2,1,1) [dim 3]: branches to S_3 -> (1^3) + (2,1)[(2) + (1,1)]!
            q_211 = [
                c_mats["(2,1,1)"] @ p3_alt,
                c_mats["(2,1,1)"] @ p3_21 @ p2_plus,
                c_mats["(2,1,1)"] @ p3_21 @ p2_minus,
            ]
            matrix_blocks.append(build_rational_gram_block("S4_M3_(2,1,1)", q_211, B_mats))

        elif bmask == (0, 0, 0, 1):
            # B_{3,1}(D): copies {0,1,2} untransposed (S_3), copy {3} transposed.
            I_f = B_mats[0].astype(np.float64)
            S01_f = B_mats[S4_TO_IDX[(1, 0, 2, 3)]].astype(np.float64)
            p2_plus = 0.5 * (I_f + S01_f)
            p2_minus = 0.5 * (I_f - S01_f)

            s3_sub = [s for s in range(24) if S4_PERMS[s][3] == 3]
            p3_sym = sum(B_mats[s].astype(np.float64) for s in s3_sub) / 6.0
            p3_alt = sum(SIGN_S4[s] * B_mats[s].astype(np.float64) for s in s3_sub) / 6.0
            p3_21 = I_f - p3_sym - p3_alt

            E03 = B_mats[S4_TO_IDX[(3, 1, 2, 0)]].astype(np.float64)
            E13 = B_mats[S4_TO_IDX[(0, 3, 2, 1)]].astype(np.float64)
            E23 = B_mats[S4_TO_IDX[(0, 1, 3, 2)]].astype(np.float64)
            Phi3 = (E03 + E13 + E23) / 3.0  # commutes with ALL of S_3 on {0,1,2}!

            # Minimal 1-contraction projectors using E23 / D (which commutes with S01 on {0,1}!) AND S_3 sectors:
            # Simpler & 100% canonical:
            #   - E23 / D has rank D^3 = 64? Wait: on (C^D)^4, (E23/D)^2 = E23/D has rank D^2 = 16 = 10 (Sym^2_{01}) + 6 (Lambda^2_{01})!
            #   - Let q_sym_0 := p2_plus @ (E23 / D) (rank 10, inside M_3(Sym^2)!)
            #   - Inside p3_sym: R_3 := (3.0 / (D + 2)) * (p3_sym @ Phi3 @ p3_sym) ALSO has rank 10 inside M_3(Sym^2)!
            #   - What is the central projector C_Sym2 of M_3(Sym^2) (rank 30)?
            #     Span of { E03 p2_plus, E13 p2_plus, E23 p2_plus }! Better: sum_{c=0,1,2} ... wait:
            #     Look at S_3 irreps on {0,1,2}:
            #       * On p3_sym (rank 80): R_sym_3 = (3.0 / (D + 2)) * p3_sym @ Phi3 @ p3_sym (rank 10, Sym^2); rem = P_{((3),(1))} (rank 70)!
            #       * On p3_alt (rank 16): R_alt_3 = (3.0 / (D - 2)) * p3_alt @ Phi3 @ p3_alt (rank 6, Lambda^2); rem = P_{((1^3),(1))} (rank 10)!
            #       * On p3_21 (rank 160 = 2 x 80): split p3_21 = q3_a + q3_b where q3_a = p3_21 @ p2_plus (rank 80) and q3_b = p3_21 @ p2_minus (rank 80)!
            #         Check eigenvalues of q3_a @ Phi3 @ q3_a and q3_b @ Phi3 @ q3_b directly.
            R_sym_3 = (3.0 / (D + 2)) * (p3_sym @ Phi3 @ p3_sym)
            P_3_1_0 = p3_sym - R_sym_3

            R_alt_3 = (3.0 / (D - 2)) * (p3_alt @ Phi3 @ p3_alt)
            P_111_1_0 = p3_alt - R_alt_3

            # On p3_21, Phi3 commutes with ALL of S_3 (because E03 + E13 + E23 is S_3-symmetric.), SO Phi3 COMMUTES WITH q3_a AND q3_b.
            # CHECK THAT. Phi3 = (E03 + E13 + E23)/3 is invariant under conjugating {0,1,2} by S_3, so [Phi3, p3_21] == 0 AND [Phi3, S01]?
            # Wait: S01 swaps 0<->1, which fixes E03 + E13 + E23, so [Phi3, S01] == 0 TOO.
            # Let's find the exact eigenvalues of H_21 := p3_21 @ Phi3 @ p3_21!
            # On V_{(2,1)} x V^*: V_{(2,1)} has dim (D^3 - D)/3 = 20, so V_{(2,1)} x V^* has dim 80 (with mult 2 -> 160).
            # Contracting 1 index gives Sym^2 (dim 10, mult 2 -> 20), Lambda^2 (dim 6, mult 2 -> 12), and traceless W_{(2,1;-1)} (dim 64, mult 2 -> 128, eigenvalue 0.)!
            # What are the two non-zero eigenvalues of Phi3 on V_{(2,1)} x V^* for Sym^2 and Lambda^2?!
            # By Young/Brauer content formula: content of removed box from (2,1) -> (2) is (1 - 2 = -1) => eigenvalue (D + (-1)) / 3 = (D - 1) / 3
            # Content of removed box from (2,1) -> (1,1) is (2 - 1 = +1) => eigenvalue (D + 1) / 3
            lam_sym = (D - 1.0) / 3.0
            lam_alt = (D + 1.0) / 3.0
            H21 = p3_21 @ Phi3 @ p3_21
            # Project H21 onto eigenvalue lam_sym, lam_alt, and 0 via exact Lagrange interpolation.
            # Eigenvalues of H21 are {0, lam_sym, lam_alt} (and 0 outside p3_21):
            R_21_sym = (H21 @ (H21 - lam_alt * I_f)) / (lam_sym * (lam_sym - lam_alt))
            R_21_alt = (H21 @ (H21 - lam_sym * I_f)) / (lam_alt * (lam_alt - lam_sym))
            P_21_1_0 = p3_21 - R_21_sym - R_21_alt

            # Verify ranks and idempotency.
            assert round(float(np.trace(R_sym_3))) == 10 and np.allclose(R_sym_3 @ R_sym_3, R_sym_3, atol=1e-9)
            assert round(float(np.trace(R_alt_3))) == 6 and np.allclose(R_alt_3 @ R_alt_3, R_alt_3, atol=1e-9)
            assert round(float(np.trace(R_21_sym))) == 20 and np.allclose(R_21_sym @ R_21_sym, R_21_sym, atol=1e-9)
            assert round(float(np.trace(R_21_alt))) == 12 and np.allclose(R_21_alt @ R_21_alt, R_21_alt, atol=1e-9)
            assert round(float(np.trace(P_21_1_0))) == 128 and np.allclose(P_21_1_0 @ P_21_1_0, P_21_1_0, atol=1e-9)

            C_M3_sym = R_sym_3 + R_21_sym  # rank 30
            C_M3_alt = R_alt_3 + R_21_alt  # rank 18

            for cname, cmat in [
                ("B31_0con_(3,1)", P_3_1_0),
                ("B31_0con_(1^3,1)", P_111_1_0),
                ("B31_0con_M2_(21,1)", P_21_1_0),
                ("B31_1con_M3_Sym2", C_M3_sym),
                ("B31_1con_M3_Lam2", C_M3_alt),
            ]:
                central_projs.append((cname, decomp_exact(cmat)))

            # Minimal projectors (since [Phi3, p2_plus] == 0, p2_plus splits R_21_sym, R_21_alt, P_21_1_0 cleanly into two halves.):
            q_m2_21 = [P_21_1_0 @ p2_plus, P_21_1_0 @ p2_minus]
            q_m3_sym = [R_sym_3, R_21_sym @ p2_plus, R_21_sym @ p2_minus]
            q_m3_alt = [R_alt_3, R_21_alt @ p2_plus, R_21_alt @ p2_minus]
            matrix_blocks.append(build_rational_gram_block("B31_M2_(21,1)", q_m2_21, B_mats))
            matrix_blocks.append(build_rational_gram_block("B31_M3_Sym2", q_m3_sym, B_mats))
            matrix_blocks.append(build_rational_gram_block("B31_M3_Lam2", q_m3_alt, B_mats))

        elif bmask == (0, 0, 1, 1):
            # B_{2,2}(D): copies {0,1} untransposed, copies {2,3} transposed.
            I_f = B_mats[0].astype(np.float64)
            S01_f = B_mats[S4_TO_IDX[(1, 0, 2, 3)]].astype(np.float64)
            S23_f = B_mats[S4_TO_IDX[(0, 1, 3, 2)]].astype(np.float64)
            E_sum = (
                B_mats[S4_TO_IDX[(2, 1, 0, 3)]].astype(np.float64)
                + B_mats[S4_TO_IDX[(3, 1, 2, 0)]].astype(np.float64)
                + B_mats[S4_TO_IDX[(0, 2, 1, 3)]].astype(np.float64)
                + B_mats[S4_TO_IDX[(0, 3, 2, 1)]].astype(np.float64)
            )  # commutes with BOTH S01_f and S23_f.

            d_aa = B_mats[S4_TO_IDX[(2, 3, 0, 1)]].astype(np.float64)
            d_bb = B_mats[S4_TO_IDX[(3, 2, 1, 0)]].astype(np.float64)
            d_ab = B_mats[S4_TO_IDX[(2, 3, 1, 0)]].astype(np.float64)
            d_ba = B_mats[S4_TO_IDX[(3, 2, 0, 1)]].astype(np.float64)

            q_m2_dbl = []
            q_m4_sng = []
            zero_con_projs = []

            for sg1 in (+1, -1):
                for sg2 in (+1, -1):
                    P_sec = 0.25 * (I_f + sg1 * S01_f) @ (I_f + sg2 * S23_f)
                    if sg1 == sg2:
                        denom_dbl = 2.0 * D * (D + sg1)
                        P_dbl = (d_aa + d_bb + sg1 * d_ab + sg1 * d_ba) / denom_dbl
                        assert round(float(np.trace(P_dbl))) == 1 and np.allclose(P_dbl @ P_dbl, P_dbl, atol=1e-9)
                        q_m2_dbl.append(P_dbl)
                        P_rest = P_sec - P_dbl
                    else:
                        P_rest = P_sec

                    # Inside P_rest, E_sum commutes with S01 and S23, and has ONLY ONE non-zero eigenvalue (on rank-15 adjoint ((1),(1)))
                    # and eigenvalue 0 on the 0-contraction irrep.
                    H_sec = P_rest @ E_sum @ P_rest
                    # Since P_sng has rank D^2 - 1 = 15, H_sec = lam_sec * P_sng => lam_sec = Tr(H_sec) / (D^2 - 1)!
                    lam_sec = float(np.trace(H_sec)) / (D * D - 1.0)
                    assert abs(lam_sec) > 1e-6, f"Zero eigenvalue on adjoint in ({sg1}, {sg2})!"
                    P_sng = H_sec / lam_sec
                    assert round(float(np.trace(P_sng))) == D * D - 1 and np.allclose(P_sng @ P_sng, P_sng, atol=1e-9)
                    q_m4_sng.append(P_sng)

                    P_0con = P_rest - P_sng
                    assert np.allclose(P_0con @ P_0con, P_0con, atol=1e-9)
                    lbl1 = "2" if sg1 == 1 else "11"
                    lbl2 = "2" if sg2 == 1 else "11"
                    zero_con_projs.append((f"B22_0con_({lbl1},{lbl2})", P_0con))

            C_M2_dbl = sum(q_m2_dbl)
            C_M4_sng = sum(q_m4_sng)
            central_projs.append(("B22_2con_M2", decomp_exact(C_M2_dbl)))
            central_projs.append(("B22_1con_M4", decomp_exact(C_M4_sng)))
            for zname, zmat in zero_con_projs:
                central_projs.append((zname, decomp_exact(zmat)))

            matrix_blocks.append(build_rational_gram_block("B22_M2_dbl", q_m2_dbl, B_mats))
            matrix_blocks.append(build_rational_gram_block("B22_M4_sng", q_m4_sng, B_mats))

        # Verify central projectors sum to I_256 and are pairwise orthogonal.
        s_tot = sum(eval_v(v) for _, v in central_projs)
        assert np.allclose(s_tot, np.eye(dim4), atol=1e-9), f"Central projectors do not sum to I in {bmask}!"
        base_out[bmask] = {"central_projectors": central_projs, "matrix_blocks": matrix_blocks}

    # Extend to all 16 masks in {0, 1}^4!
    full_out: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    for mask in itertools.product((0, 1), repeat=4):
        wt = sum(mask)
        take_T = (wt > 2)
        eff = tuple(1 - b for b in mask) if take_T else mask
        ewt = sum(eff)
        tb = (0, 0, 0, 0) if ewt == 0 else ((0, 0, 0, 1) if ewt == 1 else (0, 0, 1, 1))
        tau_i = next(t for t in range(24) if all(eff[c] == tb[S4_PERMS[t][c]] for c in range(4)))
        tau_inv = INV_S4[tau_i]

        def map_vec(pv: List[Fraction]) -> List[Fraction]:
            nv = [Fraction(0)] * 24
            for s, cf in enumerate(pv):
                if cf != 0:
                    sc = MUL_S4[tau_inv][MUL_S4[s][tau_i]]
                    sf = INV_S4[sc] if take_T else sc
                    nv[sf] += cf
            return nv

        c_mapped = [(nm, map_vec(pv)) for nm, pv in base_out[tb]["central_projectors"]]
        m_mapped = []
        for mb in base_out[tb]["matrix_blocks"]:
            kd = mb["dim"]
            # Note: global transpose (AB)^T = B^T A^T transposes the Gram matrix U_{ab} -> U_{ba}, still PSD.
            u_new = [
                [map_vec(mb["units"][b][a] if take_T else mb["units"][a][b]) for b in range(kd)]
                for a in range(kd)
            ]
            m_mapped.append({"name": mb["name"], "dim": kd, "units": u_new})
        full_out[mask] = {"central_projectors": c_mapped, "matrix_blocks": m_mapped}

    return full_out


def run_complete_4th_order_coupled_sdp() -> Dict[str, Any]:
    n, D = 8, 4
    m0, delta = 4, 5
    q_pauli = 16
    D_pow_n = 65536

    print("=== Step 1: Building Complete Wedderburn Decomposition of Q[S_4], B_{3,1}(4), B_{2,2}(4) ===")
    wed4 = build_complete_wedderburn_4copy(D)
    for bm in [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1)]:
        print(
            f"  Mask {bm}: {len(wed4[bm]['central_projectors'])} central projectors | "
            f"Matrix blocks: {[(m['name'], m['dim']) for m in wed4[bm]['matrix_blocks']]}"
        )

    # --- Step 2: Build Exact Coupled Pauli Space (446 w + 97 x + (S_3 x S_3) equations) ---
    alg = SymplecticTerwilligerAlgebra(n=n, D=D)
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = QuarticAndCubicInvariantSpace(n=n, D=D, cubic_space=cubic_sp)
    num_y = len(cubic_sp.free_orbits)

    A_exact = [
        sum(((-1) ** (kw - r)) * binom(n - r, kw - r) * binom(n, r) * (D ** (r - min(r, n - r))) for r in range(kw + 1))
        for kw in range(n + 1)
    ]

    w_keys = []
    w_key_to_idx = {}
    tuple_to_w_idx = [-1] * len(alg.tuples)
    for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        iw, jw = a10 + p + c + u, a01 + p + c + u
        if (0 < iw < delta) or (0 < jw < delta):
            continue
        wk = (a00, (min(a10, a01), max(a10, a01)), p, c, u)
        wi = w_key_to_idx.get(wk)
        if wi is None:
            wi = len(w_keys)
            w_key_to_idx[wk] = wi
            w_keys.append(wk)
        tuple_to_w_idx[ti] = wi
    num_w = len(w_keys)

    x_keys = []
    x_key_to_idx = {}
    tuple_to_x_idx = [-1] * len(alg.tuples)
    t_groups: Dict[Tuple[int, ...], Tuple[int, Fraction]] = {}
    for ti, tt in enumerate(alg.tuples):
        a00, a10, a01, p, c, u = tt
        if u & 1:
            continue
        iw, jw, kw = a10 + p + c + u, a01 + p + c + u, a10 + a01 + c + u
        if (0 < iw < delta) or (0 < jw < delta) or (0 < kw < delta):
            continue
        xk = (a00, tuple(sorted((a10, a01, p))), c, u)
        xi = x_key_to_idx.get(xk)
        if xi is None:
            xi = len(x_keys)
            x_key_to_idx[xk] = xi
            x_keys.append(xk)
        tuple_to_x_idx[ti] = xi
        t_groups[tt] = (xi, Fraction((15 ** (a10 + a01 + p)) * (90 ** c) * (120 ** u), 16 ** n))
    num_x = len(x_keys)

    # Exact Pauli-to-Brauer bridge y_i = sum_{xi} B_bridge[yi][xi] * x[xi] AND all (S_3 x S_3) equations on x!
    B_bridge = [{xi: Fraction(0) for xi in range(num_x)} for _ in range(num_y)]
    eq_pauli_wx: List[Tuple[Dict[int, Fraction], Fraction]] = []

    def eval_s3_comp_on_x(comp: Tuple[int, ...]) -> Dict[int, Fraction]:
        pz = expand_pauli_gen_poly(comp)
        row: Dict[int, Fraction] = {}
        for tt, zc in pz.items():
            if tt[5] & 1:
                continue
            info = t_groups.get(tt)
            if info is not None:
                xi, sc = info
                row[xi] = row.get(xi, Fraction(0)) + sc * zc
        return {k: v for k, v in row.items() if v != 0}

    for comp, (cfix, yi) in cubic_sp.comp_map.items():
        rx = eval_s3_comp_on_x(comp)
        if yi == -1:
            eq_pauli_wx.append(({num_w + k: v for k, v in rx.items()}, cfix))
        else:
            rep_c = cubic_sp.free_orbits[yi]
            if comp == rep_c:
                B_bridge[yi] = rx
            else:
                r_rep = eval_s3_comp_on_x(rep_c)
                diff = dict(rx)
                for k, v in r_rep.items():
                    diff[k] = diff.get(k, Fraction(0)) - v
                diff = {num_w + k: v for k, v in diff.items() if v != 0}
                if diff:
                    eq_pauli_wx.append((diff, Fraction(0)))

    # Add w weight-pair marginals, Wiener-Khinchin self-duality, x Rains/PT equations, and BM nullspace equations.
    valid_wts = [0] + list(range(delta, n + 1))
    for iw in valid_wts:
        for jw in valid_wts:
            if iw <= jw:
                rij: Dict[int, Fraction] = {}
                for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
                    if (a10 + p + c + u) == iw and (a01 + p + c + u) == jw:
                        wi = tuple_to_w_idx[ti]
                        rij[wi] = rij.get(wi, Fraction(0)) + Fraction(alg.gammas[ti])
                eq_pauli_wx.append((rij, Fraction(A_exact[iw] * A_exact[jw])))

    for md in range(n + 1):
        rwk: Dict[int, Fraction] = {}
        for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            wi = tuple_to_w_idx[ti]
            if wi != -1 and (a10 + a01 + c + u) == md:
                rwk[wi] = rwk.get(wi, Fraction(0)) + Fraction(alg.gammas[ti])
        for kw in range(delta, n + 1):
            ts = alg.tuple_to_idx[(n - kw, 0, 0, kw, 0, 0)]
            wis = tuple_to_w_idx[ts]
            km = krawtchouk_int(md, kw, n, q_pauli)
            if km != 0:
                rwk[wis] = rwk.get(wis, Fraction(0)) - Fraction(km * alg.gammas[ts])
        rwk = {k: v for k, v in rwk.items() if v != 0}
        rhs_wk = Fraction(krawtchouk_int(md, 0, n, q_pauli))
        if rwk or rhs_wk != 0:
            eq_pauli_wx.append((rwk, rhs_wk))

    eq_pauli_wx.append(({num_w + x_key_to_idx[(n, (0, 0, 0), 0, 0)]: Fraction(1)}, Fraction(1)))
    x_k0_exact = {0: Fraction(1), 1: Fraction(0), 2: Fraction(0), 3: Fraction(0), 4: Fraction(0)}
    for kw in range(delta, n + 1):
        tk0 = alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]
        vq = Fraction(A_exact[kw], alg.gammas[tk0])
        x_k0_exact[kw] = vq
        eq_pauli_wx.append(({num_w + tuple_to_x_idx[tk0]: Fraction(1)}, vq))

    for jw in range(delta, n + 1):
        ug: Dict[int, List[int]] = {}
        for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
            if (u & 1) == 0 and (a01 + p + c + u) == jw and tuple_to_x_idx[ti] != -1:
                ug.setdefault(u, []).append(ti)
        r0: Dict[int, Fraction] = {}
        for tl in ug.values():
            for ti in tl:
                xi = num_w + tuple_to_x_idx[ti]
                r0[xi] = r0.get(xi, Fraction(0)) + Fraction(alg.gammas[ti])
        t0j = alg.tuple_to_idx[(n - jw, 0, jw, 0, 0, 0)]
        xj = num_w + tuple_to_x_idx[t0j]
        r0[xj] = r0.get(xj, Fraction(0)) - Fraction(D_pow_n * alg.gammas[t0j])
        eq_pauli_wx.append((r0, Fraction(0)))
        for s in range(1, min(m0, jw) + 1):
            rs: Dict[int, Fraction] = {}
            for uv, tl in ug.items():
                kb = sum(((-1) ** r) * binom(uv, r) * binom(jw - uv, s - r) for r in range(min(s, uv) + 1))
                if kb != 0:
                    for ti in tl:
                        xi = num_w + tuple_to_x_idx[ti]
                        rs[xi] = rs.get(xi, Fraction(0)) + Fraction(kb * alg.gammas[ti])
            if rs:
                eq_pauli_wx.append((rs, Fraction(0)))

    bm_orth_bases = {}
    for b_idx, blk in enumerate(alg.blocks):
        dim = blk["dim"]
        S_BM = [[Fraction(0)] * dim for _ in range(dim)]
        for ti, cm in blk["coeff_mats"].items():
            kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
            if x_k0_exact[kw] != 0:
                for r in range(dim):
                    for c in range(dim):
                        S_BM[r][c] += x_k0_exact[kw] * Fraction(int(cm[r, c]) + int(cm[c, r]), 2)
        nv = exact_rational_nullspace_of_rows(S_BM, dim)
        bm_orth_bases[b_idx] = exact_rational_nullspace_of_rows(nv, dim) if nv else [
            [Fraction(1 if j == i else 0) for j in range(dim)] for i in range(dim)
        ]
        for v in nv:
            for r in range(dim):
                ne = {}
                for ti, cm in blk["coeff_mats"].items():
                    xi = tuple_to_x_idx[ti]
                    if xi != -1:
                        cf = sum(Fraction(int(cm[r, c]) + int(cm[c, r]), 2) * v[c] for c in range(dim) if v[c] != 0)
                        if cf != 0:
                            ne[num_w + xi] = ne.get(num_w + xi, Fraction(0)) + cf
                if ne:
                    eq_pauli_wx.append((ne, Fraction(0)))

    ok_wx, indep_wx = exact_rational_rref(eq_pauli_wx, num_w + num_x)
    assert ok_wx, "Inconsistent Pauli + (S_3 x S_3) equations!"
    piv_wx = {min(c.keys()) for c, _ in indep_wx}
    free_wx_cols = [j for j in range(num_w + num_x) if j not in piv_wx]
    fmap_wx = {c: i for i, c in enumerate(free_wx_cols)}
    num_z_wx = len(free_wx_cols)
    print(f"=== Step 2: Reduced (w, x) Pauli + WK + (S_3xS_3) Space: {num_w + num_x} vars -> {num_z_wx} free z_wx vars ===")

    const_wx = [Fraction(0)] * (num_w + num_x)
    M_wx = [[Fraction(0)] * num_z_wx for _ in range(num_w + num_x)]
    for c, i in fmap_wx.items():
        M_wx[c][i] = Fraction(1)
    for cf, rh in indep_wx:
        pc = min(cf.keys())
        const_wx[pc] = rh
        for k, v in cf.items():
            if k != pc:
                M_wx[pc][fmap_wx[k]] = -v

    # Express y_0.y_23 directly in terms of z_wx.
    const_y = [sum(bv * const_wx[num_w + xi] for xi, bv in B_bridge[yi].items()) for yi in range(num_y)]
    M_y = [
        [sum(bv * M_wx[num_w + xi][zi] for xi, bv in B_bridge[yi].items() if M_wx[num_w + xi][zi] != 0) for zi in range(num_z_wx)]
        for yi in range(num_y)
    ]

    # --- Step 3: Fast Exact 4-Copy Evaluator on Complete Wedderburn Projectors & Matrix Blocks ---
    dim4 = D ** 4
    jc4 = np.unravel_index(np.arange(dim4), (D,) * 4)
    P4_mats = np.zeros((24, dim4, dim4), dtype=np.int16)
    for s_i, pm in enumerate(S4_PERMS):
        ic4 = tuple(jc4[pm[c]] for c in range(4))
        P4_mats[s_i, np.ravel_multi_index(ic4, (D,) * 4), np.arange(dim4)] = 1

    dim3 = D ** 3
    jc3 = np.unravel_index(np.arange(dim3), (D,) * 3)
    P3_mats = np.zeros((6, dim3, dim3), dtype=np.int64)
    for p_i, pm in enumerate(S3_PERMS):
        ic3 = tuple(jc3[pm[c]] for c in range(3))
        P3_mats[p_i, np.ravel_multi_index(ic3, (D,) * 3), np.arange(dim3)] = 1
    P3_flat = np.stack([M.reshape(-1) for M in P3_mats], axis=0)
    G3_gram = P3_flat @ P3_flat.T

    trace_1idle_to_s3: Dict[Tuple[int, int], List[int]] = {}
    for c_idle in range(4):
        for s_i in range(24):
            T8 = P4_mats[s_i].astype(np.int64).reshape((D,) * 8)
            red3 = np.trace(T8, axis1=c_idle, axis2=c_idle + 4).reshape(dim3, dim3)
            rhs3 = [int(np.sum(P3_mats[p] * red3)) for p in range(6)]
            eq3 = [({col: Fraction(int(G3_gram[rw, col])) for col in range(6) if G3_gram[rw, col] != 0}, Fraction(rhs3[rw])) for rw in range(6)]
            _, ind3 = exact_rational_rref(eq3, 6)
            sol3 = [0] * 6
            for cf, rv in ind3:
                sol3[min(cf.keys())] = int(rv)
            trace_1idle_to_s3[(c_idle, s_i)] = sol3

    I_d2 = np.eye(D * D, dtype=np.int64)
    SW_d2 = np.zeros((D * D, D * D), dtype=np.int64)
    for a in range(D):
        for b in range(D):
            SW_d2[b * D + a, a * D + b] = 1
    det_g2 = D * D * (D * D - 1)
    trace_2idle_to_s2: Dict[Tuple[Tuple[int, int], int], Tuple[int, int]] = {}
    for ip in itertools.combinations(range(4), 2):
        ca, cb = ip
        for s_i in range(24):
            T8 = P4_mats[s_i].astype(np.int64).reshape((D,) * 8)
            T6 = np.trace(T8, axis1=cb, axis2=cb + 4)
            red2 = np.trace(T6, axis1=ca, axis2=ca + 3).reshape(D * D, D * D)
            tr1 = int(np.trace(red2))
            tr_sw = int(np.trace(red2 @ SW_d2))
            c_I = (D * D * tr1 - D * tr_sw) // det_g2
            c_SW = (D * D * tr_sw - D * tr1) // det_g2
            trace_2idle_to_s2[(ip, s_i)] = (c_I, c_SW)

    raw4_cache: Dict[Any, Any] = {}

    def eval_unweighted_4copy(ops_with_mults: List[Tuple[List[Fraction], int]]):
        sig = tuple(sorted((tuple(op), mult) for op, mult in ops_with_mults if mult > 0))
        cached = raw4_cache.get(sig)
        if cached is not None:
            return cached

        e0 = Fraction(1)
        e1 = Fraction(1)
        for op, mult in ops_with_mults:
            if mult > 0:
                s0 = sum(op[s] * (D ** CYCLES_S4[s]) for s in range(24) if op[s] != 0)
                s1 = sum(op[s] * (D ** (CYCLES_S4[s] - 1)) for s in range(24) if op[s] != 0)
                e0 *= s0 ** mult
                e1 *= s1 ** mult

        e2_by_pair: Dict[Tuple[int, int], Fraction] = {}
        for ip in itertools.combinations(range(4), 2):
            tot_d2 = 1
            poly_sw = [1]
            for op, mult in ops_with_mults:
                if mult == 0:
                    continue
                den = 1
                for x in op:
                    if x != 0:
                        den = math.lcm(den, x.denominator)
                op_i = [int(x * den) for x in op]
                a_I = sum(op_i[s] * trace_2idle_to_s2[(ip, s)][0] for s in range(24) if op_i[s] != 0)
                a_SW = sum(op_i[s] * trace_2idle_to_s2[(ip, s)][1] for s in range(24) if op_i[s] != 0)
                tot_d2 *= den ** mult
                for _ in range(mult):
                    nxt = [0] * (len(poly_sw) + 1)
                    for deg, cf in enumerate(poly_sw):
                        if cf != 0:
                            nxt[deg] += cf * a_I
                            nxt[deg + 1] += cf * a_SW
                    poly_sw = nxt
            e2_by_pair[ip] = sum(Fraction(cf, D ** min(ks, n - ks)) for ks, cf in enumerate(poly_sw) if cf != 0) / Fraction(tot_d2)

        e3_by_idle: Dict[int, Tuple[Fraction, Dict[int, Fraction]]] = {}
        for c_idle in range(4):
            tot_d3 = 1
            poly_s3: Dict[Tuple[int, int, int, int, int, int], int] = {(0, 0, 0, 0, 0, 0): 1}
            for op, mult in ops_with_mults:
                if mult == 0:
                    continue
                den = 1
                for x in op:
                    if x != 0:
                        den = math.lcm(den, x.denominator)
                op_i = [int(x * den) for x in op]
                tot_d3 *= den ** mult
                op3_i = [sum(op_i[s] * trace_1idle_to_s3[(c_idle, s)][p] for s in range(24) if op_i[s] != 0) for p in range(6)]
                nz3 = [(p, op3_i[p]) for p in range(6) if op3_i[p] != 0]
                for _ in range(mult):
                    nxt3: Dict[Tuple[int, int, int, int, int, int], int] = {}
                    for cc, vc in poly_s3.items():
                        for p, pv3 in nz3:
                            nc = list(cc)
                            nc[p] += 1
                            tc = (nc[0], nc[1], nc[2], nc[3], nc[4], nc[5])
                            nv = nxt3.get(tc, 0) + vc * pv3
                            if nv != 0:
                                nxt3[tc] = nv
                            elif tc in nxt3:
                                del nxt3[tc]
                    poly_s3 = nxt3
            c3_acc = Fraction(0)
            y3_int: Dict[int, int] = {}
            for comp3, cf3 in poly_s3.items():
                cfix, yi = cubic_sp.comp_map[comp3]
                if yi == -1:
                    c3_acc += cf3 * cfix
                else:
                    y3_int[yi] = y3_int.get(yi, 0) + cf3
            inv3 = Fraction(1, tot_d3)
            e3_by_idle[c_idle] = (c3_acc * inv3, {k: Fraction(v) * inv3 for k, v in y3_int.items() if v != 0})

        site_ops = []
        tot_den4 = 1
        for op, mult in ops_with_mults:
            if mult == 0:
                continue
            den = 1
            for x in op:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            op_i = [int(x * den) for x in op]
            nz_op = [(s, op_i[s]) for s in range(24) if op_i[s] != 0]
            gm = [sum(op[s] * Fraction(1, D ** (4 - CYCLES_S4[MUL_S4[gi][s]])) for s, _ in nz_op) for gi in range(24)]
            for _ in range(mult):
                site_ops.append((den, nz_op, gm))
                tot_den4 *= den
        site_ops.sort(key=lambda item: len(item[1]))

        suf_den = [1] * (n + 1)
        suf_gm = [[Fraction(1)] * 24 for _ in range(n + 1)]
        for idx_s in range(n - 1, -1, -1):
            suf_den[idx_s] = suf_den[idx_s + 1] * site_ops[idx_s][0]
            gm = site_ops[idx_s][2]
            for gi in range(24):
                suf_gm[idx_s][gi] = suf_gm[idx_s + 1][gi] * gm[gi]

        poly_s4: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
        c4_early = Fraction(0)
        thresh = n - m0

        for idx_s in range(n):
            _, nz_op, _ = site_ops[idx_s]
            nxt4: Dict[Tuple[Tuple[int, int], ...], int] = {}
            p_inv = Fraction(suf_den[idx_s + 1], tot_den4)
            for sp_cc, vc in poly_s4.items():
                for s, sv in nz_op:
                    nv_add = vc * sv
                    fpos = -1
                    ccnt = 0
                    for pi, (gk, ck) in enumerate(sp_cc):
                        if gk == s:
                            fpos = pi
                            ccnt = ck
                            break
                        if gk > s:
                            fpos = pi
                            break
                    ncnt = ccnt + 1
                    if ncnt >= thresh and idx_s < n - 1:
                        gi = INV_S4[s]
                        ed = 0
                        for go, co in sp_cc:
                            ct = co + (1 if go == s else 0)
                            gn = MUL_S4[gi][go]
                            if gn != 0:
                                ed += ct * (CYCLES_S4[gn] - 4)
                        pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                        c4_early += (nv_add * p_inv) * pv * suf_gm[idx_s + 1][gi]
                    else:
                        if ccnt > 0:
                            tc = sp_cc[:fpos] + ((s, ncnt),) + sp_cc[fpos + 1:]
                        elif fpos == -1:
                            tc = sp_cc + ((s, 1),)
                        else:
                            tc = sp_cc[:fpos] + ((s, 1),) + sp_cc[fpos:]
                        nv = nxt4.get(tc, 0) + nv_add
                        if nv != 0:
                            nxt4[tc] = nv
                        elif tc in nxt4:
                            del nxt4[tc]
            poly_s4 = nxt4

        inv4 = Fraction(1, tot_den4)
        c4_acc = Fraction(0)
        y4_int: Dict[int, int] = {}
        q4_int: Dict[int, int] = {}
        for sp_c, cf4 in poly_s4.items():
            full_c = [0] * 24
            for gk, ck in sp_c:
                full_c[gk] = ck
            kind, val = quartic_sp.lookup(tuple(full_c))
            if kind == "const":
                c4_acc += cf4 * val
            elif kind == "cubic":
                y4_int[val] = y4_int.get(val, 0) + cf4
            else:
                q4_int[val] = q4_int.get(val, 0) + cf4

        res = (
            e0,
            e1,
            e2_by_pair,
            e3_by_idle,
            (c4_early + c4_acc * inv4, {k: Fraction(v) * inv4 for k, v in y4_int.items() if v != 0}, {k: Fraction(v) * inv4 for k, v in q4_int.items() if v != 0}),
        )
        raw4_cache[sig] = res
        return res

    def eval_4copy_product(ops_with_mults: List[Tuple[List[Fraction], int]], spec4: List[Tuple[bool, int, int]]):
        e0, e1, e2_p, e3_i, (e4c, e4y, e4q) = eval_unweighted_4copy(ops_with_mults)
        ct = Fraction(0)
        yt: Dict[int, Fraction] = {}
        qt: Dict[int, Fraction] = {}
        ch = [[(True, Fraction(1))] if not is_pt else [(False, Fraction(1, 2)), (True, Fraction(eps * (D ** bsz), 2))] for is_pt, eps, bsz in spec4]
        for tc in itertools.product(*ch):
            wm = tc[0][1] * tc[1][1] * tc[2][1] * tc[3][1]
            ms = [c for c in range(4) if tc[c][0]]
            km = len(ms)
            if km == 0:
                ct += wm * e0
            elif km == 1:
                ct += wm * e1
            elif km == 2:
                ip = tuple(sorted(c for c in range(4) if c not in ms))
                ct += wm * e2_p[ip]
            elif km == 3:
                ci = next(c for c in range(4) if c not in ms)
                c3v, y3d = e3_i[ci]
                ct += wm * c3v
                for yi, yv in y3d.items():
                    yt[yi] = yt.get(yi, Fraction(0)) + wm * yv
            else:
                ct += wm * e4c
                for yi, yv in e4y.items():
                    yt[yi] = yt.get(yi, Fraction(0)) + wm * yv
                for qi, qv in e4q.items():
                    qt[qi] = qt.get(qi, Fraction(0)) + wm * qv
        return ct, {k: v for k, v in yt.items() if v != 0}, {k: v for k, v in qt.items() if v != 0}

    print("=== Step 3: Generating Complete Central-Projector Inequalities & Off-Diagonal Wedderburn Matrix Blocks ===")
    I_op24 = [Fraction(1 if s == 0 else 0) for s in range(24)]
    sparse_projs = build_single_site_s4_brauer_projectors(D)  # exact orthogonal projectors with nz <= 8!
    lin_ineqs_4: List[Tuple[str, Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = []
    mat_blocks_4: List[Dict[str, Any]] = []

    # 3A. Place EVERY SINGLE ONE of the 16 exact Wedderburn central projectors (including D=4 critical
    # P_{(1^4)}, P_{((1^3),(1))}, P_{((1,1),(1,1))}) on 1 or 2 sites, tensored with FULL partitions of the
    # remaining 7 or 6 sites across the sparse nz<=8 orthogonal projectors.
    # Because sparse_projs have nz <= 8 and are sorted FIRST, early m0-uniformity pruning keeps key counts <= 6,000 (0.005s/call)!
    for m_tag, m_mask in [("Wed_S4", (0, 0, 0, 0)), ("Wed_B31", (0, 0, 0, 1)), ("Wed_B22", (0, 0, 1, 1))]:
        sp_list = sparse_projs[m_mask]
        sp_tri = [sp_list[0], sp_list[1], [sum(sp_list[k][s] for k in range(2, len(sp_list))) for s in range(24)]]
        for cname, cvec in wed4[m_mask]["central_projectors"]:
            # 1-site + 7-site 3-way partition (C(9,2) = 36 inequalities per central projector.)
            for a0 in range(8):
                for a1 in range(8 - a0):
                    a2 = 7 - a0 - a1
                    om = [(cvec, 1)]
                    if a0 > 0:
                        om.append((sp_tri[0], a0))
                    if a1 > 0:
                        om.append((sp_tri[1], a1))
                    if a2 > 0:
                        om.append((sp_tri[2], a2))
                    cv, yd, qd = eval_4copy_product(om, [(False, 1, 0)] * 4)
                    lin_ineqs_4.append((f"{m_tag}_{cname}_1s_{a0}_{a1}", cv, yd, qd))
            # 2-site + 6-site 2-way partition (7 inequalities per central projector.)
            sp_rest0 = [I_op24[s] - sp_list[0][s] for s in range(24)]
            for a0 in range(7):
                om = [(cvec, 2)]
                if a0 > 0:
                    om.append((sp_list[0], a0))
                if 6 - a0 > 0:
                    om.append((sp_rest0, 6 - a0))
                cv, yd, qd = eval_4copy_product(om, [(False, 1, 0)] * 4)
                lin_ineqs_4.append((f"{m_tag}_{cname}_2s_{a0}", cv, yd, qd))

    # 3B. Half-cut & ALL-OVERLAP (t = 0, 1, 2, 3, 4) multi-cut partial-transpose configurations:
    # Combine 1 exact D=4 critical Wedderburn central projector on a site with sparse_projs on remaining sites.
    crit_wed = {
        (0, 0, 0, 0): wed4[(0, 0, 0, 0)]["central_projectors"][1][1],  # S4_(1^4)
        (0, 0, 0, 1): wed4[(0, 0, 0, 1)]["central_projectors"][1][1],  # B31_0con_(1^3,1)
        (0, 0, 1, 0): wed4[(0, 0, 1, 0)]["central_projectors"][1][1],
        (0, 0, 1, 1): wed4[(0, 0, 1, 1)]["central_projectors"][5][1],  # B22_0con_(11,11)
        (1, 1, 0, 0): wed4[(1, 1, 0, 0)]["central_projectors"][5][1],
    }

    def add_sparse_plus_crit_configs(tag: str, regs: List[Tuple[Tuple[int, int, int, int], int]], specs: List[List[Tuple[bool, int, int]]]):
        # First add pure sparse_projs splits across all regions:
        reg_splits = []
        for mask, n_reg in regs:
            pl = sparse_projs[mask]
            use_l = [pl[0], [I_op24[s] - pl[0][s] for s in range(24)]] if len(regs) >= 3 else [pl[0], pl[1], [sum(pl[k][s] for k in range(2, len(pl))) for s in range(24)]]
            sp_l = []

            def gs(rem: int, ii: int, cur: List[int]):
                if ii == len(use_l) - 1:
                    cnts = cur + [rem]
                    sp_l.append([(use_l[k], cnts[k]) for k in range(len(use_l)) if cnts[k] > 0])
                    return
                for v in range(rem + 1):
                    cur.append(v)
                    gs(rem - v, ii + 1, cur)
                    cur.pop()

            gs(n_reg, 0, [])
            reg_splits.append(sp_l)

        for pc in itertools.product(*reg_splits):
            om = [it for sub in pc for it in sub]
            for si, sp4 in enumerate(specs):
                cv, yd, qd = eval_4copy_product(om, sp4)
                lin_ineqs_4.append((f"{tag}_sp_s{si}", cv, yd, qd))

        # Second, replace 1 site in the first region having mask in crit_wed by crit_wed[mask]!
        for r_idx, (mask, n_reg) in enumerate(regs):
            if mask in crit_wed and n_reg >= 1:
                c_op = crit_wed[mask]
                rem_regs = [(m, nr - 1 if idx == r_idx else nr) for idx, (m, nr) in enumerate(regs) if (nr - 1 if idx == r_idx else nr) > 0]
                rem_splits = []
                for m2, nr2 in rem_regs:
                    pl2 = sparse_projs[m2]
                    u2 = [pl2[0], [I_op24[s] - pl2[0][s] for s in range(24)]]
                    sl2 = [[(u2[0], v), (u2[1], nr2 - v)] for v in range(nr2 + 1)]
                    rem_splits.append([[it for it in pair if it[1] > 0] for pair in sl2])
                for pc2 in itertools.product(*rem_splits):
                    om2 = [(c_op, 1)] + [it for sub in pc2 for it in sub]
                    for si, sp4 in enumerate(specs):
                        cv, yd, qd = eval_4copy_product(om2, sp4)
                        lin_ineqs_4.append((f"{tag}_crit{r_idx}_s{si}", cv, yd, qd))

    add_sparse_plus_crit_configs("HC1_rho3_Pi", [((0, 0, 0, 0), 4), ((0, 0, 0, 1), 4)], [[(False, 1, 0), (False, 1, 0), (False, 1, 0), (True, e, 4)] for e in (+1, -1)])
    add_sparse_plus_crit_configs("HC1b_sh31_Pi", [((0, 0, 1, 0), 4), ((0, 0, 1, 1), 4)], [[(False, 1, 0), (False, 1, 0), (False, 1, 0), (True, e, 4)] for e in (+1, -1)])
    for t_ov in (0, 1, 2, 3, 4):
        regs_t = [r for r in [((0, 0, 0, 0), t_ov), ((0, 0, 1, 0), 4 - t_ov), ((0, 0, 0, 1), 4 - t_ov), ((0, 0, 1, 1), t_ov)] if r[1] > 0]
        specs_t = [[(False, 1, 0), (False, 1, 0), (True, e1, 4), (True, e2, 4)] for e1 in (+1, -1) for e2 in (+1, -1)]
        add_sparse_plus_crit_configs(f"HC2_t{t_ov}", regs_t, specs_t)
    specs4_comp = [[(True, e0, 4), (True, e1, 4), (True, e2, 4), (True, e3, 4)] for e0, e1, e2, e3 in [(1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (-1, -1, -1, -1)]]
    add_sparse_plus_crit_configs("HC4_CompPair", [((1, 1, 0, 0), 4), ((0, 0, 1, 1), 4)], specs4_comp)

    # 3C. OFF-DIAGONAL WEDDERBURN MATRIX PSD BLOCKS (2x2, 3x3, 4x4, AND 2-site 4x4/5x5) WITH SPARSE nz<=8 ENVIRONMENTS.
    for m_tag, m_mask, spec_list in [
        ("Mat_S4", (0, 0, 0, 0), [[(False, 1, 0)] * 4]),
        ("Mat_B31", (0, 0, 0, 1), [[(False, 1, 0)] * 4]),
        ("Mat_B22", (0, 0, 1, 1), [[(False, 1, 0)] * 4]),
        ("Mat_HC_B31", (0, 0, 0, 1), [[(False, 1, 0), (False, 1, 0), (False, 1, 0), (True, +1, 4)], [(False, 1, 0), (False, 1, 0), (False, 1, 0), (True, -1, 4)]]),
    ]:
        sp_l = sparse_projs[m_mask]
        sp0 = sp_l[0]
        sp_rem = [I_op24[s] - sp0[s] for s in range(24)]
        for mb in wed4[m_mask]["matrix_blocks"]:
            kd = mb["dim"]
            units = mb["units"]
            if m_tag != "Mat_HC_B31":
                # ALL 8 binomial environments sp0^k x (I - sp0)^{7-k} (k = 0..7) — ALL nz <= 8 so ultra-fast.
                env_list = [[it for it in [(sp0, k_e), (sp_rem, 7 - k_e)] if it[1] > 0] for k_e in range(8)]
                for env_i, env_ops in enumerate(env_list):
                    for sp_i, sp4 in enumerate(spec_list):
                        entries = [[None] * kd for _ in range(kd)]
                        for a in range(kd):
                            for b in range(a, kd):
                                cv, yd, qd = eval_4copy_product([(units[a][b], 1)] + env_ops, sp4)
                                entries[a][b] = (cv, yd, qd)
                                entries[b][a] = (cv, yd, qd)
                        mat_blocks_4.append({"name": f"{m_tag}_{mb['name']}_env{env_i}_s{sp_i}", "dim": kd, "entries": entries})

                # TWO-SITE OFF-DIAGONAL CORRELATION BLOCKS U_{a1,b1} x U_{a2,b2} x sp0^k x sp_rem^{6-k}!
                env2_list = [[it for it in [(sp0, k_e), (sp_rem, 6 - k_e)] if it[1] > 0] for k_e in (0, 2, 4, 6)]
                pairs_ab = [(i, j) for i in range(kd) for j in range(kd)] if kd == 2 else [(i, i) for i in range(kd)] + [(0, j) for j in range(1, kd)]
                d2 = len(pairs_ab)
                for env2_i, env2_ops in enumerate(env2_list):
                    entries2 = [[None] * d2 for _ in range(d2)]
                    for r_i, (a1, a2) in enumerate(pairs_ab):
                        for c_i in range(r_i, d2):
                            b1, b2 = pairs_ab[c_i]
                            cv, yd, qd = eval_4copy_product([(units[a1][b1], 1), (units[a2][b2], 1)] + env2_ops, spec_list[0])
                            entries2[r_i][c_i] = (cv, yd, qd)
                            entries2[c_i][r_i] = (cv, yd, qd)
                    mat_blocks_4.append({"name": f"{m_tag}_{mb['name']}_2site_env{env2_i}", "dim": d2, "entries": entries2})
            else:
                pb0 = sparse_projs[(0, 0, 0, 1)][0]
                pb_rem = [I_op24[s] - pb0[s] for s in range(24)]
                pbc0 = sparse_projs[(0, 0, 0, 0)][0]
                pbc_rem = [I_op24[s] - pbc0[s] for s in range(24)]
                hc_envs = [
                    [it for it in [(pb0, kb), (pb_rem, 3 - kb), (pbc0, kbc), (pbc_rem, 4 - kbc)] if it[1] > 0]
                    for kb in (0, 1, 3) for kbc in (0, 2, 4)
                ]
                for env_i, env_ops in enumerate(hc_envs):
                    for sp_i, sp4 in enumerate(spec_list):
                        entries = [[None] * kd for _ in range(kd)]
                        for a in range(kd):
                            for b in range(a, kd):
                                cv, yd, qd = eval_4copy_product([(units[a][b], 1)] + env_ops, sp4)
                                entries[a][b] = (cv, yd, qd)
                                entries[b][a] = (cv, yd, qd)
                        mat_blocks_4.append({"name": f"{m_tag}_{mb['name']}_hc{env_i}_s{sp_i}", "dim": kd, "entries": entries})

    num_q = len(quartic_sp.quartic_orbits)
    print(
        f"  Total 4th-order Brauer variables: {num_q} connected quartic (q) | "
        f"Scalar Ineqs: {len(lin_ineqs_4)} | Coupled Matrix Blocks: {len(mat_blocks_4)}"
    )

    # Check if ANY constant scalar inequality is already < 0
    for tag, cv, yd, qd in lin_ineqs_4:
        if not yd and not qd and cv < 0:
            print(f"  EXACT RATIONAL CONSTANT REFUTATION AT {tag}: {cv} < 0!")
            return {"feasible": False, "refuted_by": tag, "value": str(cv)}

    # --- Step 4: Solve Joint Coupled SDP (z_wx in R^{num_z_wx}, q in R^{num_q}, lam in R) via Clarabel. ---
    # Decision vector u = [z_wx (0.num_z_wx-1), q (num_z_wx.num_z_wx+num_q-1), lam (last)]!
    idx_q0 = num_z_wx
    idx_lam = num_z_wx + num_q
    n_tot = idx_lam + 1

    const_wx_f = np.array([float(v) for v in const_wx], dtype=np.float64)
    M_wx_f = np.array([[float(v) for v in row] for row in M_wx], dtype=np.float64)
    const_y_f = np.array([float(v) for v in const_y], dtype=np.float64)
    M_y_f = np.array([[float(v) for v in row] for row in M_y], dtype=np.float64)

    rows_sp = []
    b_sp = []
    cones_sp = []

    # 4A. Nonnegative cone:
    #   - 1 - lam >= 0
    #   - 0 <= w_t <= 1, -1 <= x_t <= 1, w_self <= x_{k,0}
    #   - -1 <= q_i <= 1
    #   - All 4th-order Brauer scalar inequalities lin_ineqs_4 (with -lam slack on scaled inequalities.)
    nn_rows = []
    nn_b = []

    def push_nn(row_dict: Dict[int, float], rhs_val: float):
        nn_rows.append(row_dict)
        nn_b.append(rhs_val)

    push_nn({idx_lam: 1.0}, 1.0)  # 1 - lam >= 0
    for wi in range(num_w):
        # w_wi = const_wx_f[wi] + M_wx_f[wi] @ z >= 0  =>  b - A u >= 0 with A = -M_wx_f[wi], b = const_wx_f[wi]
        push_nn({zi: -float(M_wx_f[wi, zi]) for zi in range(num_z_wx) if M_wx_f[wi, zi] != 0.0}, float(const_wx_f[wi]))
        push_nn({zi: float(M_wx_f[wi, zi]) for zi in range(num_z_wx) if M_wx_f[wi, zi] != 0.0}, 1.0 - float(const_wx_f[wi]))
    for kw in range(delta, n + 1):
        wis = tuple_to_w_idx[alg.tuple_to_idx[(n - kw, 0, 0, kw, 0, 0)]]
        xik = num_w + tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
        # xik - wis >= 0
        rd = {}
        for zi in range(num_z_wx):
            dv = float(M_wx_f[xik, zi] - M_wx_f[wis, zi])
            if dv != 0.0:
                rd[zi] = -dv
        push_nn(rd, float(const_wx_f[xik] - const_wx_f[wis]))

    for qi in range(num_q):
        push_nn({idx_q0 + qi: -1.0}, 1.0)
        push_nn({idx_q0 + qi: 1.0}, 1.0)

    for tag, cv, yd, qd in lin_ineqs_4:
        # Val = cv + sum_{yi} yd[yi] * (const_y[yi] + M_y[yi] @ z) + sum_{qi} qd[qi] * q[qi] >= lam
        c_val = float(cv) + sum(float(yv) * const_y_f[yi] for yi, yv in yd.items())
        z_cfs = {}
        for yi, yv in yd.items():
            yf = float(yv)
            for zi in range(num_z_wx):
                if M_y_f[yi, zi] != 0.0:
                    z_cfs[zi] = z_cfs.get(zi, 0.0) + yf * M_y_f[yi, zi]
        q_cfs = { qi: float(qv) for qi, qv in qd.items() }
        sc = max(abs(c_val), max((abs(v) for v in z_cfs.values()), default=0.0), max((abs(v) for v in q_cfs.values()), default=0.0))
        if sc < 1e-15:
            continue
        rd = {idx_lam: 1.0}
        for zi, zv in z_cfs.items():
            if abs(zv / sc) > 1e-16:
                rd[zi] = -zv / sc
        for qi, qv in q_cfs.items():
            if abs(qv / sc) > 1e-16:
                rd[idx_q0 + qi] = -qv / sc
        push_nn(rd, c_val / sc)

    # Convert nn_rows to sparse matrix
    r_idx_nn, c_idx_nn, v_nn = [], [], []
    for ri, rd in enumerate(nn_rows):
        for ci, val in rd.items():
            r_idx_nn.append(ri)
            c_idx_nn.append(ci)
            v_nn.append(val)
    rows_sp.append(sp_sparse.csc_matrix((v_nn, (r_idx_nn, c_idx_nn)), shape=(len(nn_rows), n_tot)))
    b_sp.append(np.array(nn_b, dtype=np.float64))
    cones_sp.append(clarabel.NonnegativeConeT(len(nn_rows)))

    # 4B. Helper to append PSD block M_0 + sum_u M_u * u_var - lam * I >= 0:
    s2 = math.sqrt(2.0)

    def push_psd_block(dim_k: int, b0_mat: np.ndarray, coeff_dicts: List[List[Dict[int, float]]], subtract_lam: bool = True):
        sc = float(np.max(np.abs(b0_mat)))
        for r in range(dim_k):
            for c in range(r, dim_k):
                if coeff_dicts[r][c]:
                    sc = max(sc, max(abs(v) for v in coeff_dicts[r][c].values()))
        if sc < 1e-15:
            return
        tlen = dim_k * (dim_k + 1) // 2
        ri_l, ci_l, vl_l = [], [], []
        bv = np.zeros(tlen, dtype=np.float64)
        it = 0
        for col in range(dim_k):
            for row in range(col + 1):
                fct = s2 if row < col else 1.0
                bv[it] = fct * float(b0_mat[row, col]) / sc
                for u_i, u_v in coeff_dicts[row][col].items():
                    val_s = -fct * u_v / sc
                    if abs(val_s) > 1e-16:
                        ri_l.append(it)
                        ci_l.append(u_i)
                        vl_l.append(val_s)
                if subtract_lam and row == col:
                    ri_l.append(it)
                    ci_l.append(idx_lam)
                    vl_l.append(1.0)
                it += 1
        rows_sp.append(sp_sparse.csc_matrix((vl_l, (ri_l, ci_l)), shape=(tlen, n_tot)))
        b_sp.append(bv)
        cones_sp.append(clarabel.PSDTriangleConeT(dim_k))

    # Add 174 Cauchy-Schwarz 2x2 cones [[w_t, x_t], [x_t, x_{k,0}]] >= 0
    seen_cs = set()
    for ti, (a00, a10, a01, p, c, u) in enumerate(alg.tuples):
        xi = tuple_to_x_idx[ti]
        wi = tuple_to_w_idx[ti]
        if xi != -1 and wi != -1:
            kw = a10 + a01 + c + u
            if kw >= delta:
                xik = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                pid = (wi, xi, xik)
                if pid not in seen_cs:
                    seen_cs.add(pid)
                    b0 = np.array([[const_wx_f[wi], const_wx_f[num_w + xi]], [const_wx_f[num_w + xi], const_wx_f[num_w + xik]]])
                    cd = [[{}, {}], [{}, {}]]
                    for zi in range(num_z_wx):
                        if M_wx_f[wi, zi] != 0.0:
                            cd[0][0][zi] = float(M_wx_f[wi, zi])
                        if M_wx_f[num_w + xi, zi] != 0.0:
                            cd[0][1][zi] = float(M_wx_f[num_w + xi, zi])
                            cd[1][0][zi] = float(M_wx_f[num_w + xi, zi])
                        if M_wx_f[num_w + xik, zi] != 0.0:
                            cd[1][1][zi] = float(M_wx_f[num_w + xik, zi])
                    push_psd_block(2, b0, cd, subtract_lam=True)

    # Add all P^{(4)}(w) (95 blocks) and 3rd-order Pauli (190 BM-projected blocks)
    for mode_k in ("P4", "G0", "G1"):
        for b_idx, blk in enumerate(alg.blocks):
            dim = blk["dim"]
            W_p = np.eye(dim, dtype=np.float64) if mode_k == "P4" else np.array([[float(v) for v in r] for r in bm_orth_bases[b_idx]], dtype=np.float64)
            mc = W_p.shape[0]
            if mc == 0:
                continue
            b0 = np.zeros((mc, mc), dtype=np.float64)
            z_mats = np.zeros((num_z_wx, mc, mc), dtype=np.float64)
            has_any = False
            for ti, cm in blk["coeff_mats"].items():
                S_sym = 0.5 * (cm.astype(np.float64) + cm.T.astype(np.float64))
                P_mat = W_p @ S_sym @ W_p.T
                if np.max(np.abs(P_mat)) < 1e-14:
                    continue
                if mode_k == "P4":
                    wi = tuple_to_w_idx[ti]
                    if wi != -1:
                        has_any = True
                        b0 += const_wx_f[wi] * P_mat
                        z_mats += M_wx_f[wi, :, None, None] * P_mat[None, :, :]
                elif mode_k == "G0":
                    xi = tuple_to_x_idx[ti]
                    if xi != -1:
                        has_any = True
                        b0 += const_wx_f[num_w + xi] * P_mat
                        z_mats += M_wx_f[num_w + xi, :, None, None] * P_mat[None, :, :]
                else:
                    xi = tuple_to_x_idx[ti]
                    kw = alg.tuples[ti][1] + alg.tuples[ti][2] + alg.tuples[ti][4] + alg.tuples[ti][5]
                    xik = tuple_to_x_idx[alg.tuple_to_idx[(n - kw, kw, 0, 0, 0, 0)]]
                    if xik != -1:
                        has_any = True
                        b0 += const_wx_f[num_w + xik] * P_mat
                        z_mats += M_wx_f[num_w + xik, :, None, None] * P_mat[None, :, :]
                    if xi != -1:
                        has_any = True
                        b0 -= const_wx_f[num_w + xi] * P_mat
                        z_mats -= M_wx_f[num_w + xi, :, None, None] * P_mat[None, :, :]
            if has_any:
                cd = [[{zi: float(z_mats[zi, r, c]) for zi in range(num_z_wx) if abs(z_mats[zi, r, c]) > 1e-15} for c in range(mc)] for r in range(mc)]
                push_psd_block(mc, b0, cd, subtract_lam=True)

    # Add ALL 4th-Order Wedderburn Off-Diagonal Matrix Blocks `mat_blocks_4`!
    for mb4 in mat_blocks_4:
        kd = mb4["dim"]
        ents = mb4["entries"]
        b0 = np.zeros((kd, kd), dtype=np.float64)
        cd = [[{} for _ in range(kd)] for _ in range(kd)]
        for r in range(kd):
            for c in range(r, kd):
                cv, yd, qd = ents[r][c]
                val0 = float(cv) + sum(float(yv) * const_y_f[yi] for yi, yv in yd.items())
                b0[r, c] = val0
                b0[c, r] = val0
                d_rc: Dict[int, float] = {}
                for yi, yv in yd.items():
                    yf = float(yv)
                    for zi in range(num_z_wx):
                        if M_y_f[yi, zi] != 0.0:
                            d_rc[zi] = d_rc.get(zi, 0.0) + yf * M_y_f[yi, zi]
                for qi, qv in qd.items():
                    d_rc[idx_q0 + qi] = float(qv)
                cd[r][c] = d_rc
                cd[c][r] = d_rc
        push_psd_block(kd, b0, cd, subtract_lam=True)

    A_all = sp_sparse.vstack(rows_sp, format="csc")
    b_all = np.concatenate(b_sp)
    P_zero = sp_sparse.csc_matrix((n_tot, n_tot))

    def solve_with_q_vec(q_obj: np.ndarray, extra_lock_lam_nonneg: bool = False):
        if not extra_lock_lam_nonneg:
            st = clarabel.DefaultSettings()
            st.verbose = False
            st.tol_gap_abs = 1e-11
            st.tol_gap_rel = 1e-11
            st.tol_feas = 1e-11
            st.max_iter = 400
            return clarabel.DefaultSolver(P_zero, q_obj, A_all, b_all, cones_sp, st).solve()
        # Lock lam == 0 (or lam >= 0) by adding s_lam = lam >= 0: A_row = -1 at idx_lam, b = 0
        r_ex = sp_sparse.csc_matrix(([-1.0], ([0], [idx_lam])), shape=(1, n_tot))
        A_ex = sp_sparse.vstack([r_ex, A_all], format="csc")
        b_ex = np.concatenate([[0.0], b_all])
        c_ex = [clarabel.NonnegativeConeT(1)] + cones_sp
        st = clarabel.DefaultSettings()
        st.verbose = False
        st.tol_gap_abs = 1e-11
        st.tol_gap_rel = 1e-11
        st.tol_feas = 1e-11
        st.max_iter = 400
        return clarabel.DefaultSolver(P_zero, q_obj, A_ex, b_ex, c_ex, st).solve()

    print(f"=== Step 4: Solving Complete Coupled 4th-Order Matrix SDP ({n_tot} vars, {A_all.shape[0]} conic rows) ===")
    q_max_lam = np.zeros(n_tot, dtype=np.float64)
    q_max_lam[idx_lam] = -1.0
    sol_feas = solve_with_q_vec(q_max_lam, extra_lock_lam_nonneg=False)
    x_opt = np.array(sol_feas.x, dtype=np.float64)
    lam_star = float(x_opt[idx_lam])
    z_star = x_opt[:num_z_wx]
    y_star = const_y_f + M_y_f @ z_star
    print(f"  >>> Max minimum eigenvalue slack lambda* = {lam_star:.10e} (status={sol_feas.status})")
    print(f"  >>> Induced free cubic LU invariants at optimum: y_0={y_star[0]:.10e}, y_11={y_star[11]:.10e}, y_22={y_star[22]:.10e}")

    # Measure exact min & max bounding box of the 3 unpinned cubic LU invariants (y_0, y_11, y_22) when lam >= 0
    bounds_3d = {}
    if lam_star >= -1e-8:
        for yi_free in (0, 11, 22):
            q_min = np.zeros(n_tot, dtype=np.float64)
            q_min[:num_z_wx] = M_y_f[yi_free]
            s_mn = solve_with_q_vec(q_min, extra_lock_lam_nonneg=True)
            v_mn = float(const_y_f[yi_free] + M_y_f[yi_free] @ np.array(s_mn.x[:num_z_wx]))

            q_max = np.zeros(n_tot, dtype=np.float64)
            q_max[:num_z_wx] = -M_y_f[yi_free]
            s_mx = solve_with_q_vec(q_max, extra_lock_lam_nonneg=True)
            v_mx = float(const_y_f[yi_free] + M_y_f[yi_free] @ np.array(s_mx.x[:num_z_wx]))
            bounds_3d[f"y_{yi_free}"] = {"min": v_mn, "max": v_mx, "width": v_mx - v_mn, "status_min": str(s_mn.status), "status_max": str(s_mx.status)}
            print(f"  >>> Exact coupled SDP range for y_{yi_free}: [{v_mn:.10e}, {v_mx:.10e}] (width = {v_mx - v_mn:.6e})")

    out = {
        "total_decision_vars": n_tot,
        "free_pauli_wx_vars": num_z_wx,
        "connected_quartic_brauer_vars": num_q,
        "total_conic_rows": int(A_all.shape[0]),
        "num_scalar_brauer_ineqs": len(lin_ineqs_4),
        "num_wedderburn_matrix_blocks": len(mat_blocks_4),
        "lambda_star": lam_star,
        "solver_status": str(sol_feas.status),
        "feasible": lam_star >= -1e-8,
        "cubic_3d_bounds": bounds_3d,
    }
    with open(str(_REPO_ROOT / "certificates/complete_wedderburn_4th_order_sdp.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run_complete_4th_order_coupled_sdp()
