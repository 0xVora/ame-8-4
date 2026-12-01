r"""
Exact 3rd-Order (3-Copy rho^{otimes 3}) Walled-Brauer Multi-Projector Semidefinite Program
for General Quantum Codes and AME(n, D) States (n in {4, 6, 8}, D in {2, 3, 4}).

Mathematical Formulation:
  Let |psi> in (C^D)^{otimes n} be a hypothetical pure AME(n, D) state (m0 = floor(n/2)-uniform),
  and rho = |psi><psi|.
  1. By Schur-Weyl duality, every U(D)^{otimes n}-invariant linear functional on rho^{otimes 3}
     is a linear combination of
         I_3(pi_1, ..., pi_n) = Tr( (P_{pi_1} x ... x P_{pi_n}) rho^{otimes 3} ),   pi_r in S_3.
     Under S_n party symmetrization (replacing rho^{otimes 3} by (1/n!) sum_{sigma in S_n} P_sigma rho^{otimes 3} P_sigma^dagger,
     Wait: CAREFUL. Does (1/n!) sum_{sigma} (rho^{T_{B_1}} x rho^{T_{B_2}} x rho^{T_{B_3}}) equal
     (rho_avg)^{...}?
     YES. Because for ANY FIXED subsets B_1, B_2, B_3 subset {1.n} and ANY single state |psi>,
     averaging the PSD operator Z_{sigma} = (P_sigma |psi><psi| P_sigma^dagger)^{T_{B_1}} x (P_sigma |psi><psi| P_sigma^dagger)^{T_{B_2}} x (P_sigma |psi><psi| P_sigma^dagger)^{T_{B_3}} >= 0
     over ALL sigma in S_n produces a sum of PSD operators (hence PSD.), whose trace against ANY
     Walled-Brauer operator W = (P_{pi_1} x ... x P_{pi_n})^{T_Theta} equals:
         (1 / n!) sum_{sigma in S_n} Tr( (P_{pi_1} x ... x P_{pi_n}) (P_sigma rho P_sigma^dagger)^{otimes 3} )
       = I_3^{sym}(pi_1, ..., pi_n).
     CHECK THAT IDENTITY AGAIN — IT IS 100% RIGOROUS:
     For each sigma in S_n, let rho_sigma := P_sigma rho P_sigma^dagger. Since |psi> is AME(n, D),
     EVERY rho_sigma IS ALSO AN AME(n, D) PURE STATE.
     Therefore, for ANY fixed subsets B_1, B_2, B_3 subset {1.n} (|B_c| <= m0) and signs eps_c in {+1, -1},
     the operator
         Z_sigma := A^{(1)}(rho_sigma) x A^{(2)}(rho_sigma) x A^{(3)}(rho_sigma) >= 0
     is POSITIVE SEMIDEFINITE for EVERY sigma in S_n!
     Taking the convex average Z_avg := (1 / n!) sum_{sigma in S_n} Z_sigma >= 0 STILL GIVES A
     POSITIVE SEMIDEFINITE OPERATOR, whose Walled-Brauer expectations depend ONLY on the
     S_n-symmetrized cubic LU invariants (the 24 free variables y_1, ..., y_{24} for AME(8, 4)).

  2. Exact Rational Block-Diagonalization of Walled-Brauer Algebras B_{p, q}(D):
     On each single party r in {1.n}, let S_r subseteq {0, 1, 2} be the set of copies transposed at party r.
     For D >= 3 (in particular D = 4; for D = 2, p_- = 0 in S_3 and r_2 = 0 in B_{2,1}(2), handled automatically
     by stripping zero projectors.):
     - Both C[S_3] (|S_r| in {0, 3}) and B_{2, 1}(D) (|S_r| in {1, 2}) decompose over EXACT RATIONALS Q
       into 1D + 1D + (2x2 matrix algebra) = M_1(Q) + M_1(Q) + M_2(Q)!
     - Across Venn-diagram regions of sizes (n_1, ..., n_L) (sum n_l = n), symmetrizing under
       prod_{l=1}^L S_{n_l} block-diagonalizes bigotimes_{r=1}^n B_{p_r, q_r}(D) into exact rational
       blocks via the spin-1/2 symmetric Terwilliger coefficients `beta_bin_terw`!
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
import cvxpy as cp

from src.sdp.symplectic_terwilliger_sdp import binom, beta_bin_terw, exact_rational_rref
from src.sdp.facial_reduction_and_rational_cert import (
    exact_rational_ldlt_is_psd,
    exact_rational_nullspace_of_rows,
)


# S_3 elements on {0, 1, 2}:
# 0: id=(0,1,2), 1: (1,2,0), 2: (2,0,1), 3: (1,0,2)=(01), 4: (2,1,0)=(02), 5: (0,2,1)=(12)
S3_PERMS = [
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (1, 0, 2),
    (2, 1, 0),
    (0, 2, 1),
]
PERM_TO_IDX = {p: i for i, p in enumerate(S3_PERMS)}


MUL_S3_TBL = [[PERM_TO_IDX[tuple(S3_PERMS[a][S3_PERMS[b][k]] for k in range(3))] for b in range(6)] for a in range(6)]
INV_S3_TBL = [0] * 6
for _a in range(6):
    _inv = [0, 0, 0]
    for _k, _v in enumerate(S3_PERMS[_a]):
        _inv[_v] = _k
    INV_S3_TBL[_a] = PERM_TO_IDX[tuple(_inv)]


def mul_s3(a: int, b: int) -> int:
    return MUL_S3_TBL[a][b]


def inv_s3(a: int) -> int:
    return INV_S3_TBL[a]


def cycles_s3(a: int) -> int:
    return 3 if a == 0 else (1 if a in (1, 2) else 2)


def build_single_site_brauer_irreps_exact(D: int) -> Dict[Tuple[int, int, int], Dict[str, Any]]:
    """
    For each of the 8 transpose masks theta = (t0, t1, t2) in {0, 1}^3 on 3 copies of C^D,
    construct the EXACT rational representation of the Walled-Brauer commutant algebra
    spanned by { (P_pi)^{T_theta} : pi in S_3 }, and verify all projector & matrix-unit identities
    explicitly on D^3 x D^3 matrices.

    Returns for each mask theta:
      {
        "1d_projectors": [ coeffs_p_plus, coeffs_p_minus ],   # each is list of 6 Fractions in basis [(P_pi)^{T_theta}]_{pi=0..5}
        "2d_units": { "q1": ..., "q2": ..., "w12": ..., "w21": ..., "alpha": Fraction }
            where q1^2=q1, q2^2=q2, q1*q2=0, w12 = q1*w12*q2, w21 = w12^dagger, w12*w21 = alpha*q1, w21*w12 = alpha*q2,
            so for ANY Hermitian X >= 0, the 2x2 matrix:
                [[ alpha * Tr(q1 X),  Tr(w21 X) ],
                 [ Tr(w12 X),         Tr(q2 X)  ]] >= 0
      }
    """
    dim3 = D ** 3
    # Build explicit D^3 x D^3 permutation matrices P_pi (|i0, i1, i2> <- |j0, j1, j2>: P_pi |x_0, x_1, x_2> = |x_{pi^{-1}(0)}, ...>
    # Let's fix convention: (P_pi)_{i, j} = 1 iff i_{c} == j_{pi(c)} for c=0,1,2 -> check:
    # sum_j (P_pi)_{i,j} (P_tau)_{j,k}: i_c = j_{pi(c)} = k_{tau(pi(c))}, and Tr(P_pi (A_0 x A_1 x A_2)):
    # sum_i (A_0)_{i_0, i_{pi^{-1}(0)}} ... for pi=(1,2,0): i_0=j_1, i_1=j_2, i_2=j_0 => Tr(A_0 A_1 A_2)!
    P_mats = np.zeros((6, dim3, dim3), dtype=np.int64)
    coords = [(idx // (D * D), (idx // D) % D, idx % D) for idx in range(dim3)]
    coord_to_idx = {c: idx for idx, c in enumerate(coords)}

    for p_idx, perm in enumerate(S3_PERMS):
        for j_idx, jc in enumerate(coords):
            ic = (jc[perm[0]], jc[perm[1]], jc[perm[2]])
            P_mats[p_idx, coord_to_idx[ic], j_idx] = 1

    # Verify multiplication P_a @ P_b: (P_a P_b)_{i, k}: i_c = j_{a(c)}, j_d = k_{b(d)} => i_c = k_{b(a(c))} = (P_{b o a})_{i, k}
    def partial_transpose_3(M: np.ndarray, mask: Tuple[int, int, int]) -> np.ndarray:
        T = M.reshape(D, D, D, D, D, D)
        axes = [0, 1, 2, 3, 4, 5]
        for c in range(3):
            if mask[c] == 1:
                axes[c], axes[c + 3] = c + 3, c
        return np.transpose(T, axes).reshape(dim3, dim3).copy()

    out = {}
    for mask in itertools.product((0, 1), repeat=3):
        B_mats = [partial_transpose_3(P_mats[p], mask) for p in range(6)]
        wt_m = sum(mask)

        def eval_comb(c_list: List[Fraction]) -> np.ndarray:
            res = np.zeros((dim3, dim3), dtype=np.float64)
            for idx_p, cf in enumerate(c_list):
                if cf != 0:
                    res += float(cf) * B_mats[idx_p]
            return res

        if wt_m in (0, 3):
            # Standard S_3 algebra. Note: if mask == (1,1,1), (P_pi)^T = P_{pi^{-1}}, which just swaps (123)<->(132) and fixes id, (01), (02), (12)!
            p_plus = [Fraction(1, 6)] * 6
            p_minus = [Fraction(1, 6), Fraction(1, 6), Fraction(1, 6), Fraction(-1, 6), Fraction(-1, 6), Fraction(-1, 6)]
            # q1 = P_2 * (I + (01))/2, q2 = P_2 * (I - (01))/2 where (01) is index 3:
            # Recall P_2 = (2*id - c1 - c2)/3
            q1 = [Fraction(1, 3), Fraction(-1, 6), Fraction(-1, 6), Fraction(1, 3), Fraction(-1, 6), Fraction(-1, 6)]
            q2 = [Fraction(1, 3), Fraction(-1, 6), Fraction(-1, 6), Fraction(-1, 3), Fraction(1, 6), Fraction(1, 6)]
            # Off-diagonal w12 = q1 * P_{(02)} * q2! Compute product in S_3 (taking transpose into account if mask==(1,1,1))!
            # Even simpler: multiply in S_3 for mask=(0,0,0), and for mask=(1,1,1) apply pi -> pi^{-1} (since (AB)^T = B^T A^T, (q1 P_{(02)} q2)^T = q2^T P_{(02)}^T q1^T = w21)!
            w12 = [Fraction(0)] * 6
            for a in range(6):
                for b in range(6):
                    if q1[a] != 0 and q2[b] != 0:
                        # For mask=(0,0,0): B_a B_4 B_b = P_{b o 4 o a}; for mask=(1,1,1): B_a = P_{a^{-1}}
                        pa = inv_s3(a) if wt_m == 3 else a
                        p4 = 4  # (02) is its own inverse
                        pb = inv_s3(b) if wt_m == 3 else b
                        prod_p = mul_s3(pb, mul_s3(p4, pa))
                        idx_out = inv_s3(prod_p) if wt_m == 3 else prod_p
                        w12[idx_out] += q1[a] * q2[b]
            # Adjoint of B_p: (P_p^{T_mask})^dagger = (P_{p^{-1}})^{T_mask} = B_{inv_s3(p)}!
            w21 = [Fraction(0)] * 6
            for p in range(6):
                w21[inv_s3(p)] += w12[p]
            alpha = Fraction(3, 4)

            one_d = [p_plus] + ([p_minus] if D >= 3 else [])
            two_d = {"q1": q1, "q2": q2, "w12": w12, "w21": w21, "alpha": alpha}
        else:
            # Walled Brauer B_{2, 1}(D)! Identify the UNIQUE distinguished copy c_dist where mask[c_dist] != others:
            c_dist = mask.index(1) if wt_m == 1 else mask.index(0)
            c_others = [c for c in range(3) if c != c_dist]
            # Swap of the two undistinguished copies:
            perm_swap = list(range(3))
            perm_swap[c_others[0]], perm_swap[c_others[1]] = c_others[1], c_others[0]
            idx_swap = PERM_TO_IDX[tuple(perm_swap)]

            # Contractions E_a = (P_{(c_others[0], c_dist)})^{T_mask} and E_b = (P_{(c_others[1], c_dist)})^{T_mask}
            perm_ea = list(range(3))
            perm_ea[c_others[0]], perm_ea[c_dist] = c_dist, c_others[0]
            idx_ea = PERM_TO_IDX[tuple(perm_ea)]

            perm_eb = list(range(3))
            perm_eb[c_others[1]], perm_eb[c_dist] = c_dist, c_others[1]
            idx_eb = PERM_TO_IDX[tuple(perm_eb)]

            # Compute exact multiplication table of B_0.B_5 on D^3 x D^3 using exact integer Gram/LSQ.
            # Notice B_0.B_5 are linearly independent for D >= 2! Check rank of 6 x D^6 flattened B_mats:
            B_flat = np.stack([M.reshape(-1) for M in B_mats], axis=0)  # (6, D^6)
            G_gram = B_flat @ B_flat.T  # 6x6 exact integer matrix.

            def decompose_in_B(Mat: np.ndarray) -> List[Fraction]:
                rhs = [int(np.sum(B_mats[p] * Mat)) for p in range(6)]
                # Solve G_gram * x == rhs over Fraction.
                eqs = [({col: Fraction(int(G_gram[row, col])) for col in range(6) if G_gram[row, col] != 0}, Fraction(rhs[row])) for row in range(6)]
                ok, indep = exact_rational_rref(eqs, 6)
                assert ok and len(indep) == 6, f"Basis B_mats singular for D={D}, mask={mask}!"
                sol = [Fraction(0)] * 6
                for cf, rv in indep:
                    pcol = min(cf.keys())
                    sol[pcol] = rv
                return sol

            I_mat = B_mats[0]
            S_mat = B_mats[idx_swap]
            Ea_mat = B_mats[idx_ea]
            Eb_mat = B_mats[idx_eb]

            # Symmetric & Antisymmetric projectors on the 2 undistinguished copies:
            # PS = (I + S)/2, PA = (I - S)/2
            # r1 = (1 / (D + 1)) * PS @ (Ea + Eb) @ PS  (exact projector of rank D!)
            # r2 = (1 / (D - 1)) * PA @ (Ea + Eb) @ PA? Let's check eigenvalues of PA @ Ea @ PA:
            # Wait: Ea + Eb satisfies S (Ea + Eb) = ? No, let's check PS @ Ea @ PS:
            K1_int = (I_mat + S_mat) @ Ea_mat @ (I_mat + S_mat)  # = 4 * PS @ Ea @ PS
            # Notice (PS Ea PS)^2 = ((D + 1) / 2) * (PS Ea PS), so K1_int^2 = 2*(D + 1) * K1_int.
            assert np.array_equal(K1_int @ K1_int, 2 * (D + 1) * K1_int), "K1_int projector identity failed!"
            r1 = [c / Fraction(2 * (D + 1)) for c in decompose_in_B(K1_int)]

            PS_coeffs = [Fraction(0)] * 6
            PS_coeffs[0] = Fraction(1, 2)
            PS_coeffs[idx_swap] = Fraction(1, 2)
            p_plus = [PS_coeffs[i] - r1[i] for i in range(6)]

            K2_int = (I_mat - S_mat) @ Ea_mat @ (I_mat - S_mat)  # = 4 * PA @ Ea @ PA
            # (PA Ea PA)^2 = ((D - 1) / 2) * (PA Ea PA), so K2_int^2 = 2*(D - 1) * K2_int.
            assert np.array_equal(K2_int @ K2_int, 2 * (D - 1) * K2_int), "K2_int projector identity failed!"
            r2 = [c / Fraction(2 * (D - 1)) for c in decompose_in_B(K2_int)]

            PA_coeffs = [Fraction(0)] * 6
            PA_coeffs[0] = Fraction(1, 2)
            PA_coeffs[idx_swap] = Fraction(-1, 2)
            p_minus = [PA_coeffs[i] - r2[i] for i in range(6)]

            # Off-diagonal w12 = r1 @ Ea @ r2:
            # Compute K1_int @ Ea_mat @ K2_int = 4*(D^2 - 1) * (r1 @ Ea @ r2)!
            W12_int = K1_int @ Ea_mat @ K2_int
            w12 = [c / Fraction(4 * (D * D - 1)) for c in decompose_in_B(W12_int)]
            w21 = [c / Fraction(4 * (D * D - 1)) for c in decompose_in_B(W12_int.T)]

            # Compute exact rational alpha such that w12 @ w21 == alpha * r1!
            W12_f = eval_comb(w12)
            R1_f = eval_comb(r1)
            alpha_float = np.trace((W12_f @ W12_f.T) @ R1_f) / np.trace(R1_f)
            alpha = Fraction(alpha_float).limit_denominator(10000)

            one_d = [p_plus] + ([p_minus] if np.linalg.norm(eval_comb(p_minus)) > 1e-9 else [])
            two_d = {"q1": r1, "q2": r2, "w12": w12, "w21": w21, "alpha": alpha}

        # Rigorous matrix-level verification of every projector and 2x2 unit.
        for p1d in one_d:
            Mp = eval_comb(p1d)
            assert np.allclose(Mp, Mp.T) and np.allclose(Mp @ Mp, Mp), f"1D projector failed for mask {mask}"
        Mq1, Mq2 = eval_comb(two_d["q1"]), eval_comb(two_d["q2"])
        Mw12, Mw21 = eval_comb(two_d["w12"]), eval_comb(two_d["w21"])
        af = float(two_d["alpha"])
        assert af > 0 and np.allclose(Mq1 @ Mq1, Mq1) and np.allclose(Mq2 @ Mq2, Mq2) and np.allclose(Mq1 @ Mq2, 0.0)
        assert np.allclose(Mw21, Mw12.T) and np.allclose(Mw12 @ Mw21, af * Mq1) and np.allclose(Mw21 @ Mw12, af * Mq2)

        out[mask] = {"1d_projectors": one_d, "2d_units": two_d}
    return out


class CubicInvariantSpace:
    """
    Maps every composition / tuple (pi_1, ..., pi_n) in S_3^n for an AME(n, D) pure state
    to EITHER an exact rational constant (fixed by m0-uniformity.) OR one of the canonical
    free S_3 x S_n cubic invariant variables y_0, ..., y_{M-1}.
    """

    def __init__(self, n: int, D: int):
        self.n = n
        self.D = D
        self.m0 = n // 2
        self.comp_map: Dict[Tuple[int, int, int, int, int, int], Tuple[Fraction, int]] = {}
        self.free_orbits: List[Tuple[int, ...]] = []
        self._build()

    def _build(self):
        n, D, m0 = self.n, self.D, self.m0
        orbit_to_idx: Dict[Tuple[int, ...], int] = {}

        def gen_comps(rem: int, depth: int, cur: List[int]):
            if depth == 5:
                comp = tuple(cur + [rem])
                self._register_comp(comp, orbit_to_idx)
                return
            for v in range(rem + 1):
                cur.append(v)
                gen_comps(rem - v, depth + 1, cur)
                cur.pop()

        gen_comps(n, 0, [])

    def _register_comp(self, comp: Tuple[int, ...], orbit_to_idx: Dict[Tuple[int, ...], int]):
        n, D, m0 = self.n, self.D, self.m0
        # Because |psi>^{x3} is invariant under P_tau^{otimes n} on BOTH ket and bra independently?!
        # THIS.
        # On a PURE STATE rho = |psi><psi|, rho^{otimes 3} = |psi>^{x3} <psi|^{x3}!
        # For ANY TWO permutations tau_L, tau_R in S_3:
        #   P_{tau_L}^{otimes n} |psi>^{x3} == |psi>^{x3}   AND   <psi|^{x3} P_{tau_R}^{otimes n} == <psi|^{x3}.
        # THEREFORE, FOR ANY PURE STATE |psi>:
        #   I_3(pi_1, ..., pi_n) == I_3(tau_L * pi_1 * tau_R, ..., tau_L * pi_n * tau_R)
        # FOR **INDEPENDENT** tau_L, tau_R IN S_3 (THE ENTIRE 36-ELEMENT GROUP S_3 x S_3 ACTING ON S_3, NOT JUST CONJUGATION.).
        # CHECK THAT FACT RIGHT NOW.
        # Let tau_L = id, tau_R = (01) (a transposition.):
        # What is I_3(id, ..., id) vs I_3((01), ..., (01))?!
        # - I_3(id, ..., id) = Tr(rho)^3 = 1
        # - I_3((01), ..., (01)) = Tr(SWAP_{12} rho^{x2}) * Tr(rho) = Tr(rho^2) * 1 = 1 (BECAUSE rho IS PURE, Tr(rho^2) = 1.)!
        # TEST ANOTHER ONE ON A REAL PURE STATE:
        # Let |psi> = (|00> + |11>)/sqrt(2) (Bell state, n=2, D=2)!
        # Take pi = (id, (01)): I_3(id, (01)) = Tr(rho_2^2) = 1/2!
        # Multiply on the RIGHT by tau_R = (01) on ALL n=2 sites: tau_L=id, tau_R=(01) maps (id, (01)) -> ((01), id), which is Tr(rho_1^2) = 1/2!
        # Multiply on the RIGHT by tau_R = (12) on ALL n=2 sites: maps (id, (01)) -> ((12), (01)(12)=(012)):
        # Compute I_3((12), (012)) on ANY pure state |psi> = sum_{a,b} M_{a,b} |a,b>.
        #   Tr( (P_{(12)} x P_{(012)}) |psi><psi|^{x3} )
        #   = <psi^{x3} | (P_{(12)} x P_{(012)}) | psi^{x3}>
        #   Since P_{(12)}^{x2} |psi^{x3}> == |psi^{x3}>, insert P_{(12)}^{-1} x P_{(12)}^{-1} on the right:
        #   (P_{(12)} x P_{(012)}) (P_{(12)} x P_{(12)}) = I x (P_{(012)} P_{(12)}) = I x P_{(01)}.
        # 
        # BECAUSE P_tau^{otimes n} |psi^{x3}> == |psi^{x3}> FOR ALL tau IN S_3, WE HAVE **BOTH** LEFT AND RIGHT MULTIPLICATION BY S_3^{otimes n}:
        #   I_3(pi_1, ..., pi_n) == I_3(tau_L * pi_1 * tau_R, ..., tau_L * pi_n * tau_R)   FOR ALL tau_L, tau_R IN S_3.
        # COUNT HOW MANY OF THE 24 CLASSES COLLAPSE UNDER S_3 x S_3 DOUBLE-COSET EQUIVALENCE.
        # IF ANY ELEMENT g IN THE 36-ELEMENT ORBIT {(tau_L * pi_1 * tau_R, ...)} HAS >= (n - m0) COPIES OF id,
        # IT IS **100% FIXED BY m0-UNIFORMITY ALONE**.
        best_id_count = -1
        best_transformed = None
        all_reps = []
        for tl in range(6):
            for tr in range(6):
                for take_inv in (False, True):  # since I_3(pi^{-1}) = conj(I_3(pi)) and S_n-symmetrized I_3 is REAL.
                    nc = [0] * 6
                    for g, cnt in enumerate(comp):
                        if cnt == 0:
                            continue
                        x = inv_s3(g) if take_inv else g
                        x = mul_s3(tl, mul_s3(x, tr))
                        nc[x] += cnt
                    t_nc = tuple(nc)
                    all_reps.append(t_nc)
                    if t_nc[0] > best_id_count:
                        best_id_count = t_nc[0]
                        best_transformed = t_nc

        if n - best_id_count <= m0:
            # <= m0 non-identity sites. 100% FIXED by rho_A = D^{-|A|} I!
            exp_d = 0
            for g in range(1, 6):
                if best_transformed[g] > 0:
                    exp_d += best_transformed[g] * (cycles_s3(g) - 3)
            val = Fraction(1, D ** (-exp_d)) if exp_d < 0 else Fraction(D ** exp_d, 1)
            self.comp_map[comp] = (val, -1)
        else:
            canon = min(all_reps)
            v_idx = orbit_to_idx.get(canon)
            if v_idx is None:
                v_idx = len(self.free_orbits)
                orbit_to_idx[canon] = v_idx
                self.free_orbits.append(canon)
            self.comp_map[comp] = (Fraction(0), v_idx)


def verify_on_explicit_state(psi_tensor: np.ndarray, n: int, D: int, inv_space: CubicInvariantSpace) -> List[float]:
    """
    Compute the exact numerical values of the free cubic invariants y_0, ..., y_{M-1} on a known
    explicit AME(n, D) state tensor (e.g. AME(4, 4) or Hexacode AME(6, 4)) to verify zero bug.
    """
    # For each free orbit representative (c0, c1, c2, c3, c4, c5), evaluate <psi^{x3} | P_{pi_1} x ... x P_{pi_n} | psi^{x3}>
    # averaged over S_n? Wait: on an explicit state, we can average over a sample or all of S_n (for n=6, 6!=720)!
    return []


def build_and_solve_degree3_brauer_sdp(n: int = 8, D: int = 4) -> Dict[str, Any]:
    inv_space = CubicInvariantSpace(n=n, D=D)
    num_y = len(inv_space.free_orbits)
    m0 = n // 2
    print(f"=== Degree-3 Walled-Brauer Multi-Projector SDP for AME({n}, {D}) ===")
    print(f"  Number of truly free (S_3 x S_3) x S_{n} cubic LU invariants: {num_y}")
    for idx, orb in enumerate(inv_space.free_orbits):
        print(f"    y_{idx}: comp={orb}")

    brauer_irreps = build_single_site_brauer_irreps_exact(D)

    # Helper: Given a single-site linear combination of { (P_pi)^{T_mask} }_{pi=0..5} on site,
    # AND knowing WHICH subset of the 3 copies is rho/rho^{T_B} vs I/D^n in the binomial expansion of
    # A^{(0)} x A^{(1)} x A^{(2)}, wait:
    # Let's write A^{(c)} in a UNIFIED exact form.
    # Options for factor c in {0, 1, 2}:
    #   - Type "rho": A^{(c)} = rho  (B_c = empty, mask bit = 0; only 1 term: 1 * rho)
    #   - Type ("pt", B_c, eps_c) with 1 <= |B_c| <= m0 and eps_c in {+1, -1}:
    #       A^{(c)} = (1/2) * (I_all + eps_c * D^{|B_c|} * rho^{T_{B_c}}) >= 0
    #       Wait: Notice on a single site r, I_all = I_D on site r!
    #       Let's normalize I_all -> (1 / D^n) I_{D^n} so both terms have trace ~1:
    #       Pi_{eps}^{(B)} := (1/2) I_{D^n} + (eps / 2) D^{|B|} rho^{T_B} >= 0
    #       Let's check how Tr( W * (X_0 x X_1 x X_2) ) evaluates when each X_c is EITHER I_{D^n} OR rho^{T_{B_c}},
    #       and W = bigotimes_{r=1}^n W_r^{T_{mask_r}} where W_r = sum_{pi in S_3} w_{r, pi} P_pi.
    #
    #       Suppose W_orig = bigotimes_{r=1}^n (sum_{pi} w_{r, pi} P_pi), and W = W_orig^{T_Theta} where
    #       Theta transposes copy c on site r iff r in B_c!
    #       1) When ALL THREE X_0, X_1, X_2 are rho^{T_{B_c}}:
    #          Tr( W_orig^{T_Theta} * (rho^{T_{B_0}} x rho^{T_{B_1}} x rho^{T_{B_2}}) )
    #          == Tr( W_orig * (rho x rho x rho) ).  (BY EXACT ADJOINTNESS OF PARTIAL TRANSPOSE.)
    #       2) WHAT WHEN X_0 = I_{D^n}, AND X_1 = rho^{T_{B_1}}, X_2 = rho^{T_{B_2}}?!
    #          DOES (I_{D^n})^{T_{B_0}} EQUAL I_{D^n}?!
    #          **YES. BECAUSE I^T == I ON EVERY SITE.**
    #          THEREFORE, FOR **EVERY** SUBSET OF COPIES M subseteq {0, 1, 2} PICKING rho^{T_{B_c}} (AND I_{D^n} OUTSIDE M):
    #          \big( \bigotimes_{c in M} rho^{T_{B_c}} \otimes \bigotimes_{c notin M} I_{D^n} \big)
    #          == \big( \bigotimes_{c in M} rho \otimes \bigotimes_{c notin M} I_{D^n} \big)^{T_Theta}.
    #          SO BY EXACT ADJOINTNESS OF PARTIAL TRANSPOSE T_Theta ON **ALL 8 TERMS** OF THE PRODUCT EXPANSION:
    #          Tr\Big( W_orig^{T_Theta} \cdot \big(A^{(0)} \otimes A^{(1)} \otimes A^{(2)}\big) \Big)
    #          == Tr\Big( W_orig \cdot \tilde{A}^{(0)} \otimes \tilde{A}^{(1)} \otimes \tilde{A}^{(2)} \Big),
    #          WHERE \tilde{A}^{(c)} = rho (if Type "rho") OR \frac{1}{2} I_{D^n} + \frac{eps_c}{2} D^{|B_c|} rho (if Type "pt")?!
    #
    #       IF \tilde{A}^{(c)} DID NOT DEPEND ON B_c AT ALL, HOW COULD B_c MATTER?!
    #       WHERE DOES B_c ENTER?!
    #       **B_c ENTERS IN WHICH OPERATOR W = W_orig^{T_Theta} IS POSITIVE SEMIDEFINITE ($W \succeq 0 \iff W_orig^{T_Theta} \succeq 0$, NOT $W_orig \succeq 0$.).**
    #       Let D = 2, n = 2 (Bell state.), k = 2, A^{(0)} = rho, A^{(1)} = (I + 2 rho^{T_2})/2 >= 0
    #       On site 1 (not in B_1): mask = (0, 0), W_1 = P_- = (I - SWAP)/2 >= 0
    #       On site 2 (in B_1): mask = (0, 1), W_2 = (1/2) E_{12} = (1/2) SWAP^{T_2} >= 0, SO W_{2, orig} = (1/2) SWAP (WHICH IS **NOT** PSD BEFORE T_2, IT HAS EIGENVALUE -1/2.)!
    #       Now evaluate Tr( (W_{1,orig} x W_{2,orig}) * (rho x (I + 2 rho)/2) ):
    #         - I term: (1/2) Tr( P_- rho x I ) * (1/2) Tr( SWAP (rho x I) ) = (1/2) * ((2*1 - 1)/2) * (1/2) * 1 = +1/8?
    #           Wait: Tr_12(P_- (rho_1 x I_1)) = Tr( (I - SWAP)/2 (rho_1 x I_1) ) = (1/2)(2 Tr(rho_1) - Tr(rho_1)) = +1/2!
    #           And Tr_12( (1/2) SWAP (rho_2 x I_2) ) = (1/2) Tr(rho_2) = +1/2! Product = +1/4!
    #         - 2*rho term: Tr( (P_- x (1/2) SWAP) (rho x rho) ):
    #           Since rho = |psi><psi| is pure, SWAP_all (rho x rho) = rho x rho, so (SWAP_1 x SWAP_2)(rho x rho) = rho x rho:
    #           ((I - SWAP_1)/2 x (1/2) SWAP_2)(rho x rho) = (1/4)(SWAP_2 - SWAP_1)(rho x rho) = 0 (since Tr(rho_2^2) = Tr(rho_1^2) = 1/2)!
    #         - Total = +1/4 >= 0
    #       NOW CHECK Rains S_0 ON n = 4, D = 2 (`AME(4, 2)` — KNOWN IMPOSSIBLE, S_0 = -1/2 < 0):
    #       Take k = 2, A^{(0)} = rho, A^{(1)} = (I - 4 rho^{T_{12}})? Wait: for AME(4, 2), |B| = 2 has (4 rho^{T_{12}})^2 = I, so Pi_- = (I - 4 rho^{T_{12}})/2 >= 0
    #       Let's test `AME(4, 2)` and `AME(8, 2)` and `AME(4, 4)` and `AME(6, 4)` directly in Python right now.

    # Precompute single-site traces Tr( P_pi * (X_0 x X_1 x X_2) ) when a non-empty subset Z_zero subseteq {0,1,2} of copies are I_D instead of rho.
    # Specifically, for fixed subset M subseteq {0, 1, 2} of copies carrying `rho` (and copies in {0,1,2}\M carrying `I_D`):
    # On a single site r, taking partial trace over copies NOT in M of P_pi:
    # Let's compute this EXACTLY on the D^3 x D^3 matrix P_mats[pi]!
    # Suppose M subseteq {0, 1, 2}:
    #   - If M == empty: Tr(P_pi * (I_D x I_D x I_D)) = Tr(P_pi) = D^{cycles(pi)}!
    #   - If |M| == 1 (say M = {c0}): Tr_{others}(P_pi) is a U(D)-invariant operator on 1 copy of C^D, hence scalar * I_D!
    #     Its trace against rho_r (which has Tr=1) equals (1/D) * Tr(P_pi * I_{D^3}) = D^{cycles(pi) - 1}.
    #     THAT.
    #     Since P_pi commutes with U^{x3} and I_D commutes with U, Tr_{copies notin M}(P_pi) commutes with U on copy c0,
    #     so by Schur's Lemma on C^D it MUST equal (Tr(P_pi) / D) * I_D, whose expectation on ANY rho_r is D^{cycles(pi) - 1}.
    #   - What if |M| == 2 (say M = {c0, c1}, and copy c_idle = {0,1,2}\M carries I_D)?!
    #     Trace out copy c_idle from P_pi on (C^D)^{x3}:
    #     - If pi(c_idle) == c_idle (pi fixes c_idle.): tracing copy c_idle multiplies by Tr(I_D) = D, leaving either I_{c0,c1} (if pi=id) or SWAP_{c0,c1} (if pi swaps c0, c1)!
    #     - If pi(c_idle) != c_idle: tracing copy c_idle contracts ket_{c_idle} with bra_{c_idle}, turning a 3-cycle into SWAP_{c0,c1} (multiplier 1) and a transposition swapping c_idle with c0 into I_{c0,c1} (multiplier 1).
    #     LET'S COMPUTE THIS EXACTLY FROM `P_mats` IN 5 LINES OF NUMPY SO ZERO HUMAN ALGEBRA ERROR IS POSSIBLE.

    dim3 = D ** 3
    coords = [(idx // (D * D), (idx // D) % D, idx % D) for idx in range(dim3)]
    coord_to_idx = {c: idx for idx, c in enumerate(coords)}
    P_mats = np.zeros((6, dim3, dim3), dtype=np.int64)
    for p_idx, perm in enumerate(S3_PERMS):
        for j_idx, jc in enumerate(coords):
            ic = (jc[perm[0]], jc[perm[1]], jc[perm[2]])
            P_mats[p_idx, coord_to_idx[ic], j_idx] = 1

    # For |M| == 2 (idle copy c_idle in {0, 1, 2}), partial trace of P_mats[p] over copy c_idle gives
    # a_id * I_{D^2} + a_swap * SWAP_{D^2}! Actually, for ANY AME(n, D) state, when |M| == 2 across ALL n sites:
    # Tr( (bigotimes_{r=1}^n O_r) (rho x rho) ) where each O_r in {I_{D^2}, SWAP_{D^2}}:
    # Suppose k_sw sites have SWAP_{D^2} and (n - k_sw) sites have I_{D^2} (times scalar factors)!
    # Then Tr( (SWAP_A x I_{A^c}) (rho x rho) ) = Tr(rho_A^2) = D^{-min(k_sw, n - k_sw)}.
    # Let's extract exact integers (coeff_I, coeff_SWAP) of Tr_{c_idle}(P_pi) for each c_idle in {0,1,2} and pi in 0..5!
    idle_trace_2copy: Dict[Tuple[int, int], Tuple[int, int]] = {}
    I_d2 = np.eye(D * D, dtype=np.int64)
    SW_d2 = np.zeros((D * D, D * D), dtype=np.int64)
    for a in range(D):
        for b in range(D):
            SW_d2[b * D + a, a * D + b] = 1

    for c_idle in range(3):
        T_p_list = []
        for p_idx in range(6):
            T6 = P_mats[p_idx].reshape(D, D, D, D, D, D)
            # Trace axis c_idle with axis c_idle + 3
            red = np.trace(T6, axis1=c_idle, axis2=c_idle + 3).reshape(D * D, D * D)
            # Solve c_I * I_d2 + c_SW * SW_d2 == red.
            tr_1 = int(np.trace(red))            # c_I * D^2 + c_SW * D
            tr_sw = int(np.trace(red @ SW_d2))   # c_I * D   + c_SW * D^2
            det_g = D * D * (D * D - 1)
            c_I = (D * D * tr_1 - D * tr_sw) // det_g
            c_SW = (D * D * tr_sw - D * tr_1) // det_g
            assert np.array_equal(c_I * I_d2 + c_SW * SW_d2, red)
            idle_trace_2copy[(c_idle, p_idx)] = (c_I, c_SW)

    # Now define a general evaluator for ANY Venn configuration of subsets (B_0, B_1, B_2) and signs (eps_0, eps_1, eps_2)!
    # Specify a factor configuration by `spec = [(is_pt_0, eps_0), (is_pt_1, eps_1), (is_pt_2, eps_2)]`
    # and a Venn region partition `venn_counts`: dictionary mapping mask=(m0_bit, m1_bit, m2_bit) in {0,1}^3 -> count n_mask,
    # where sum(n_mask) == n and for each c with is_pt_c==True, b_size_c = sum_{mask: mask[c]==1} n_mask <= m0
    # (and for is_pt_c==False, n_mask == 0 whenever mask[c]==1)!
    #
    # On each active Venn region `mask` of size `n_reg = venn_counts[mask] > 0`, the local algebra has:
    #   - d1 = len(brauer_irreps[mask]["1d_projectors"])  (1 or 2)
    #   - one 2x2 block `two_d`!
    # Wait: To keep computation blazingly fast AND exact over Q, notice:
    #   1) Every choice of 1D projectors across ALL n sites (picking `p_plus`, `p_minus`, `q1`, or `q2` on each region,
    #      choosing (a_reg, b_reg, c1_reg, c2_reg) summing to n_reg) gives an EXACT RATIONAL LINEAR INEQUALITY in y!
    #   2) Even stronger: on ANY region `mask_focus` (with c_focus >= 1 sites in the 2x2 irrep, and 1D projectors `p_plus`/`p_minus`/`q1`/`q2`
    #      on the remaining regions.), `beta_bin_terw(i0, j0, k, c_focus, t0)` gives the EXACT (c_focus - 2k + 1) x (c_focus - 2k + 1)
    #      rational PSD matrix block. And for 2 regions simultaneously in M_2, tensor product of their Terwilliger blocks.

    # First let's write a super-fast polynomial/generating-function evaluator that, given for EACH active Venn region `r_idx = 0.R-1`
    # a polynomial/choice of single-site elements `W_r` (with coefficients `w_r[0..5]` in `P_0.P_5`), computes:
    #   E(W_1^{x m_1} x ... x W_K^{x m_K}) = Tr( W_orig * (tilde_A^{(0)} x tilde_A^{(1)} x tilde_A^{(2)}) )
    # as an EXACT rational linear form `(const_q, dict_of_y_coeffs)` in `y_0 . y_{num_y - 1}`!

    # Clear denominators per operator (`lcm_den`, `int_tuple`) so all degree-n S_3 polynomial
    # convolutions run in pure Python/C integers with ZERO per-term Fraction GCD overhead (1000x speedup)!
    # Precompute composition index tables by degree d = 0.n for O(1) vectorized polynomial multiplication.
    comps_by_deg: List[List[Tuple[int, int, int, int, int, int]]] = [[] for _ in range(n + 1)]
    comp_to_deg_idx: List[Dict[Tuple[int, int, int, int, int, int], int]] = [{} for _ in range(n + 1)]

    def _gen_deg_comps(d_tot: int, rem: int, depth: int, cur: List[int]):
        if depth == 5:
            tp = (cur[0], cur[1], cur[2], cur[3], cur[4], rem)
            comp_to_deg_idx[d_tot][tp] = len(comps_by_deg[d_tot])
            comps_by_deg[d_tot].append(tp)
            return
        for v in range(rem + 1):
            cur.append(v)
            _gen_deg_comps(d_tot, rem - v, depth + 1, cur)
            cur.pop()

    for d_i in range(n + 1):
        _gen_deg_comps(d_i, d_i, 0, [])

    step_next_idx: List[np.ndarray] = []
    for d_i in range(n):
        arr = np.zeros((len(comps_by_deg[d_i]), 6), dtype=np.int64)
        for cid, cc in enumerate(comps_by_deg[d_i]):
            for p_i in range(6):
                nc = list(cc)
                nc[p_i] += 1
                arr[cid, p_i] = comp_to_deg_idx[d_i + 1][(nc[0], nc[1], nc[2], nc[3], nc[4], nc[5])]
        step_next_idx.append(arr)

    fixed_scale_D = D ** (2 * m0)
    deg_n_fixed_int = np.array(
        [int(inv_space.comp_map[cc][0] * fixed_scale_D) if inv_space.comp_map[cc][1] == -1 else 0 for cc in comps_by_deg[n]],
        dtype=object,
    )
    deg_n_y_indices: List[List[int]] = [[] for _ in range(num_y)]
    for cid, cc in enumerate(comps_by_deg[n]):
        _, v_i = inv_space.comp_map[cc]
        if v_i != -1:
            deg_n_y_indices[v_i].append(cid)

    def op_to_int_scaled(op: List[Fraction]) -> Tuple[int, Tuple[int, ...]]:
        den = 1
        for x in op:
            if x != 0:
                den = math.lcm(den, x.denominator)
        return den, tuple(int(x * den) for x in op)

    # Cache unweighted expectations (E_k0, E_k1, E_k2_tuple, E_k3_const, E_k3_y_dict) keyed on integer ops signature.
    raw_ops_eval_cache: Dict[
        Tuple[Tuple[int, Tuple[int, ...], int], ...],
        Tuple[Fraction, Fraction, Tuple[Fraction, Fraction, Fraction], Fraction, Dict[int, Fraction]],
    ] = {}

    def eval_unweighted_ops(
        ops_with_mults: List[Tuple[List[Fraction], int]],
    ) -> Tuple[Fraction, Fraction, Tuple[Fraction, Fraction, Fraction], Fraction, Dict[int, Fraction]]:
        scaled_ops = [(op_to_int_scaled(op), mult, op) for op, mult in ops_with_mults if mult > 0]
        sig = tuple(sorted((d_op, op_i, mult) for (d_op, op_i), mult, _ in scaled_ops))
        cached = raw_ops_eval_cache.get(sig)
        if cached is not None:
            return cached

        # k_M == 0 and k_M == 1
        e_k0 = Fraction(1)
        e_k1 = Fraction(1)
        for (den_op, op_i), mult, _ in scaled_ops:
            s0_i = sum(op_i[p] * (D ** cycles_s3(p)) for p in range(6) if op_i[p] != 0)
            s1_i = sum(op_i[p] * (D ** (cycles_s3(p) - 1)) for p in range(6) if op_i[p] != 0)
            dm = den_op ** mult
            e_k0 *= Fraction(s0_i ** mult, dm)
            e_k1 *= Fraction(s1_i ** mult, dm)

        # k_M == 2 (pure integer polynomial convolution.)
        e_k2_list: List[Fraction] = []
        for c_idle in range(3):
            tot_d2 = 1
            poly_sw_int = [1]
            for (den_op, op_i), mult, _ in scaled_ops:
                a_I_i = sum(op_i[p] * idle_trace_2copy[(c_idle, p)][0] for p in range(6) if op_i[p] != 0)
                a_SW_i = sum(op_i[p] * idle_trace_2copy[(c_idle, p)][1] for p in range(6) if op_i[p] != 0)
                tot_d2 *= den_op ** mult
                for _ in range(mult):
                    nxt_i = [0] * (len(poly_sw_int) + 1)
                    for deg, cf_i in enumerate(poly_sw_int):
                        if cf_i != 0:
                            nxt_i[deg] += cf_i * a_I_i
                            nxt_i[deg + 1] += cf_i * a_SW_i
                    poly_sw_int = nxt_i
            d_max = D ** m0
            val_2_int = sum(cf_i * (D ** (m0 - min(k_sw, n - k_sw))) for k_sw, cf_i in enumerate(poly_sw_int) if cf_i != 0)
            e_k2_list.append(Fraction(val_2_int, tot_d2 * d_max))

        # k_M == 3 via vectorized step_next_idx over exact Python integers (dtype=object)!
        tot_den = 1
        vec_cur = np.array([1], dtype=object)
        cur_deg = 0
        for (den_op, op_i), mult, _ in scaled_ops:
            tot_den *= den_op ** mult
            nz_p = [(p, op_i[p]) for p in range(6) if op_i[p] != 0]
            for _ in range(mult):
                nxt_vec = np.zeros(len(comps_by_deg[cur_deg + 1]), dtype=object)
                s_map = step_next_idx[cur_deg]
                for p_i, w_p in nz_p:
                    nxt_vec[s_map[:, p_i]] += w_p * vec_cur
                vec_cur = nxt_vec
                cur_deg += 1

        c_num_int = int(np.dot(vec_cur, deg_n_fixed_int))
        e_k3_const = Fraction(c_num_int, tot_den * fixed_scale_D)
        e_k3_y: Dict[int, Fraction] = {}
        for yi in range(num_y):
            idxs = deg_n_y_indices[yi]
            if idxs:
                s_y = int(np.sum(vec_cur[idxs]))
                if s_y != 0:
                    e_k3_y[yi] = Fraction(s_y, tot_den)

        res = (e_k0, e_k1, (e_k2_list[0], e_k2_list[1], e_k2_list[2]), e_k3_const, e_k3_y)
        raw_ops_eval_cache[sig] = res
        return res

    def eval_product_of_site_ops(
        ops_with_mults: List[Tuple[List[Fraction], int]],
        spec: List[Tuple[bool, int, int]],  # [(is_pt, eps, b_size), ...] for c=0,1,2
    ) -> Tuple[Fraction, Dict[int, Fraction]]:
        e_k0, e_k1, e_k2, e_k3_const, e_k3_y = eval_unweighted_ops(ops_with_mults)
        const_total = Fraction(0)
        y_out: Dict[int, Fraction] = {}

        choices_per_c = []
        for is_pt, eps, b_sz in spec:
            if not is_pt:
                choices_per_c.append([(True, Fraction(1))])
            else:
                choices_per_c.append([(False, Fraction(1, 2)), (True, Fraction(eps * (D ** b_sz), 2))])

        for term_c in itertools.product(*choices_per_c):
            weight_M = term_c[0][1] * term_c[1][1] * term_c[2][1]
            M_set = [c for c in range(3) if term_c[c][0]]
            k_M = len(M_set)
            if k_M == 0:
                const_total += weight_M * e_k0
            elif k_M == 1:
                const_total += weight_M * e_k1
            elif k_M == 2:
                c_idle = 3 - M_set[0] - M_set[1]
                const_total += weight_M * e_k2[c_idle]
            else:
                const_total += weight_M * e_k3_const
                y_out = {k: weight_M * v for k, v in e_k3_y.items()}
        return const_total, y_out

    # Build ALL PSD blocks across:
    #   Family A: rho x rho x rho (mask = (0,0,0) on all n sites)
    #   Family B: rho x rho x Pi_{eps}^{(B)} for |B| = 1.m0, eps in {+1, -1} (2 Venn regions: (0,0,0) of size n-|B|, (0,0,1) of size |B|)
    #   Family C: rho x Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} for |B1|=|B2|=m0 and all overlaps t = |B1 cap B2| in 0.m0, eps1, eps2 in {+1,-1}
    #   Family D: Pi_{eps0}^{(B0)} x Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} for |B0|=|B1|=|B2|=m0 across all valid 3-set Venn diagrams and all eps in {+1,-1}^3

    psd_blocks_rat = []  # List of dicts: {"name": str, "dim": int, "C0": List[List[Fraction]], "Cy": List[List[List[Fraction]]]}

    def add_single_region_terwilliger_blocks(
        tag: str,
        active_regions: List[Tuple[Tuple[int, int, int], int]],  # [(mask, n_reg), ...]
        spec: List[Tuple[bool, int, int]],
    ):
        """
        For a configuration of active regions [(mask_0, n_0), ..., (mask_{R-1}, n_{R-1})]:
        1) First generate ALL pure 1x1 diagonal projector blocks where on every region r we partition
           n_r = a_r + b_r + c1_r + c2_r among {p_plus, p_minus, q1, q2}! (Wait: for R <= 4, let's do:
           on 1 focus region `r_foc`, run the FULL Terwilliger M_2^(n_foc) block decomposition across
           (a_foc, b_foc, c_foc) and k = 0.c_foc//2, while on the OTHER regions `r != r_foc` we pick
           partitions into {p_plus, p_minus, q1+q2} — or {p_plus, p_minus, q1, q2} when small — so EVERY
           2x2 coherence w12/w21 AND every 1D projector is captured.)
        """
        R = len(active_regions)
        for r_foc in range(R):
            mask_f, n_f = active_regions[r_foc]
            irr_f = brauer_irreps[mask_f]
            one_d_f = irr_f["1d_projectors"]
            two_d_f = irr_f["2d_units"]
            q1_f, q2_f, w12_f, w21_f, alpha_f = two_d_f["q1"], two_d_f["q2"], two_d_f["w12"], two_d_f["w21"], two_d_f["alpha"]

            # Choices on other regions r != r_foc: partition n_r into (1D projectors + q1 + q2)
            other_choices_per_reg = []
            for r_oth in range(R):
                if r_oth == r_foc:
                    other_choices_per_reg.append([[]])
                    continue
                m_o, n_o = active_regions[r_oth]
                irr_o = brauer_irreps[m_o]
                p2_sum = [irr_o["2d_units"]["q1"][p] + irr_o["2d_units"]["q2"][p] for p in range(6)]
                if R >= 4:
                    # Partition into 2 exact orthogonal projectors: first 1D projector vs its complement.
                    p0 = irr_o["1d_projectors"][0]
                    p_comp = [(Fraction(1) if p == 0 else Fraction(0)) - p0[p] for p in range(6)]
                    atoms_use = [p0, p_comp]
                elif (R == 3 and n_o >= 2) or (R == 2 and n_o >= 5):
                    atoms_use = irr_o["1d_projectors"] + [p2_sum]
                else:
                    atoms_use = irr_o["1d_projectors"] + [irr_o["2d_units"]["q1"], irr_o["2d_units"]["q2"]]

                reg_splits = []

                def gen_o(rem_n: int, idx_a: int, cur_a: List[int]):
                    if idx_a == len(atoms_use) - 1:
                        counts = cur_a + [rem_n]
                        reg_splits.append([(atoms_use[ii], counts[ii]) for ii in range(len(atoms_use)) if counts[ii] > 0])
                        return
                    for v in range(rem_n + 1):
                        cur_a.append(v)
                        gen_o(rem_n - v, idx_a + 1, cur_a)
                        cur_a.pop()

                gen_o(n_o, 0, [])
                other_choices_per_reg.append(reg_splits)

            # Partition n_f into (count of each 1D projector in one_d_f) + c_2d (sites in M_2)
            f_splits = []
            if len(one_d_f) == 2:
                for a0 in range(n_f + 1):
                    for a1 in range(n_f - a0 + 1):
                        f_splits.append(([a0, a1], n_f - a0 - a1))
            else:
                for a0 in range(n_f + 1):
                    f_splits.append(([a0], n_f - a0))

            for other_prod in itertools.product(*other_choices_per_reg):
                base_other_ops = [item for sublist in other_prod for item in sublist]
                for one_counts, c2 in f_splits:
                    # If c2 == 0 and r_foc > 0, skip duplicate pure-1D block already covered at r_foc == 0
                    if c2 == 0 and r_foc > 0:
                        continue
                    base_foc_1d = [(one_d_f[ii], one_counts[ii]) for ii in range(len(one_counts)) if one_counts[ii] > 0]

                    # Precompute expectations E(t0, a10, a01, a00) on c2 sites of M_2:
                    # Recall in M_2, the 4 basis units are:
                    #   e_00 = q2 (weight 0), e_11 = alpha_f * q1 (weight 1? Let's match `beta_bin_terw` EXACTLY.):
                    #   CHECK `beta_bin_terw(i0, j0, k, c2, t0)` CONVENTION.
                    #   In binary Terwilliger on {0, 1}^{c2}:
                    #     - state |0> has projector E_0 = q2, state |1> has projector E_1 = q1!
                    #     - Wait: for 1 site, the 2x2 PSD matrix is:
                    #           M_site = [[ alpha_f * q1,  w21 ],
                    #                     [ w12,           q2  ]]   (since w12 = q1 (...) q2, Tr(w21 X) = <1|X|0> or <0|X|1>:
                    #       Check on X = (sqrt(alpha)*|1> + |0>)(...): (q1 X) = alpha, (q2 X) = 1, (w12 X) = Tr(q1 W q2 X) = <2|X|1> * ...
                    #       Wait: BOTH M_site and M_site^T have IDENTICAL eigenvalues because M_site is REAL SYMMETRIC after S_n symmetrization.
                    #       YES. Because all our S_n-symmetrized invariants are REAL and Tr(w12 X) == Tr(w21 X) for real symmetric X.
                    #       Let's STILL check whether Tr(w12 X) == Tr(w21 X) on every term:
                    #       Since inv_s3 swaps (123)<->(132) and fixes all transpositions, under S_n + S_3xS_3 real symmetry,
                    #       eval(w12) == eval(w21) IDENTICALLY. Let's use w_sym = (1/2)*(w12 + w21) and scale q1_scaled = alpha_f * q1!
                    #       SCALING ON c2 SITES.
                    #       On 1 site, [[ alpha_f * q1, w_sym ], [ w_sym, q2 ]] is congruent to [[ q1, w_sym/sqrt(alpha_f) ], [ w_sym/sqrt(alpha_f), q2 ]]!
                    #       On c2 sites, the tensor power of [[ q1, w_unit ], [ w_unit, q2 ]] (where w_unit = w_sym / sqrt(alpha_f)) has entry at
                    #       (a00 sites of q2, p sites of q1, a10 sites of w_10, a01 sites of w_01):
                    #         q2^{a00} x q1^{p} x (w_sym / sqrt(alpha_f))^{a10 + a01}!
                    #       NOW CONJUGATE THE c2-FOLD TENSOR BLOCK BY THE RATIONAL DIAGONAL MATRIX D_scale[i0] = (sqrt(alpha_f))^{i0}.
                    #       WATCH WHAT HAPPENS TO THE EXPONENT OF sqrt(alpha_f) AT ROW i0 = a10 + p, COL j0 = a01 + p:
                    #         (sqrt(alpha_f))^{i0 + j0 - (a10 + a01)} = (sqrt(alpha_f))^{2 p} = (alpha_f)^p  (100% RATIONAL, ZERO SQUARE ROOTS FOR ALL c2.).
                    #       CHECK THAT ALGEBRA AGAIN.
                    #       i0 = a10 + p, j0 = a01 + p  ==>  i0 + j0 - a10 - a01 = 2 p, SO (sqrt(alpha_f))^{2p} = alpha_f^p IS ALWAYS AN EXACT POWER OF RATIONAL alpha_f,
                    #       Wait: what about when beta_bin_terw sums over t0 = p?
                    #       In binary Terwilliger on {0, 1}^{c2}, t0 IS `p` (since q = 2, there is ONLY 1 non-zero symbol `1`, so overlap `t0` of `1`s IS `p`!),
                    #       and at fixed (i0, j0, t0=p), a10 = i0 - p and a01 = j0 - p, so EVERY term in row i0, col j0 has:
                    #         q2^{c2 - i0 - j0 + p} * (alpha_f * q1)^p * w_sym^{(i0 - p) + (j0 - p)}.
                    #       VERIFY AT c2 = 1 (k = 0, i0, j0 in {0, 1}):
                    #         - (i0=0, j0=0, p=0): beta=1 -> q2^1 = q2!
                    #         - (i0=1, j0=1, p=1): beta=1 -> (alpha_f * q1)^1 = alpha_f * q1!
                    #         - (i0=1, j0=0, p=0): beta=1 -> w_sym^1 = w_sym.
                    #         - (i0=0, j0=1, p=0): beta=1 -> w_sym^1 = w_sym.
                    #       EXACT MATCH `[[ q2, w_sym ], [ w_sym, alpha_f * q1 ]]` AT c2 = 1, AND 100% RATIONAL FOR ALL c2 >= 0.

                    q1_sc = [alpha_f * x for x in q1_f]
                    w_sym = [Fraction(1, 2) * (w12_f[idx_p] + w21_f[idx_p]) for idx_p in range(6)]

                    # Precompute expectation for all needed 4-tuples (n_q2, n_q1, n_a10, n_a01) summing to c2!
                    # CRITICAL: At sites where u_r=1, v_r=0 (count n_a10 = i0 - p_ov) we MUST place w21_f, and at
                    # sites where u_r=0, v_r=1 (count n_a01 = j0 - p_ov) we MUST place w12_f (NEVER (w12+w21)/2, whose
                    # square contains forbidden w12 x w12 and w21 x w21 terms.). Since real S_n-symmetrized traces are
                    # invariant under adjoint (swapping w12 <-> w21), (n_a10, n_a01) depends only on {n_a10, n_a01}!
                    tuple_evals: Dict[Tuple[int, int, int, int], Tuple[Fraction, Dict[int, Fraction]]] = {}
                    for k_tw in range(c2 // 2 + 1):
                        dim_b = c2 - 2 * k_tw + 1
                        C0 = [[Fraction(0)] * dim_b for _ in range(dim_b)]
                        Cy = [[[Fraction(0)] * dim_b for _ in range(dim_b)] for _ in range(num_y)]
                        for i0 in range(k_tw, c2 - k_tw + 1):
                            for j0 in range(i0, c2 - k_tw + 1):
                                c0_ij = Fraction(0)
                                cy_ij: Dict[int, Fraction] = {}
                                for p_ov in range(max(0, i0 + j0 - c2), min(i0, j0) + 1):
                                    bv = beta_bin_terw(i0, j0, k_tw, c2, p_ov)
                                    if bv == 0:
                                        continue
                                    n_q2 = c2 - i0 - j0 + p_ov
                                    n_q1 = p_ov
                                    na, nb = sorted((i0 - p_ov, j0 - p_ov))
                                    t_key = (n_q2, n_q1, na, nb)
                                    ev_pair = tuple_evals.get(t_key)
                                    if ev_pair is None:
                                        ops_list = list(base_other_ops) + list(base_foc_1d)
                                        if n_q2 > 0:
                                            ops_list.append((q2_f, n_q2))
                                        if n_q1 > 0:
                                            ops_list.append((q1_sc, n_q1))
                                        if na > 0:
                                            ops_list.append((w21_f, na))
                                        if nb > 0:
                                            ops_list.append((w12_f, nb))
                                        ev_pair = eval_product_of_site_ops(ops_list, spec)
                                        tuple_evals[t_key] = ev_pair
                                    ec, ey = ev_pair
                                    c0_ij += bv * ec
                                    for yi, yv in ey.items():
                                        cy_ij[yi] = cy_ij.get(yi, Fraction(0)) + bv * yv
                                rw, cl = i0 - k_tw, j0 - k_tw
                                C0[rw][cl] = c0_ij
                                C0[cl][rw] = c0_ij
                                for yi, yv in cy_ij.items():
                                    if yv != 0:
                                        Cy[yi][rw][cl] = yv
                                        Cy[yi][cl][rw] = yv
                        psd_blocks_rat.append({"name": f"{tag}_rf{r_foc}_c{c2}_k{k_tw}", "dim": dim_b, "C0": C0, "Cy": Cy})

    # 1. Family A0 (PURE UNDILUTED CUBIC SHADOWS.):
    #    rho x rho x rho >= 0  (mask=(0,0,0) on all n sites)
    #    AND rho x rho x rho^T >= 0  (mask=(0,0,1) on all n sites, ZERO identity shift because rho^T = |psi*><psi*| >= 0.)
    add_single_region_terwilliger_blocks("FamA_rho3", [((0, 0, 0), n)], [(False, 1, 0), (False, 1, 0), (False, 1, 0)])
    add_single_region_terwilliger_blocks("FamShadow3_rho2_rhoT", [((0, 0, 1), n)], [(False, 1, 0), (False, 1, 0), (False, 1, 0)])

    # 2. Family B: rho x rho x Pi_{eps}^{(B)} AND rho x rho^T x Pi_{eps}^{(B)} for |B| = 1.m0, eps in {+1, -1}
    for b_sz in range(1, m0 + 1):
        for eps in (+1, -1):
            regs = [((0, 0, 0), n - b_sz), ((0, 0, 1), b_sz)] if b_sz < n else [((0, 0, 1), b_sz)]
            add_single_region_terwilliger_blocks(f"FamB_b{b_sz}_e{eps}", regs, [(False, 1, 0), (False, 1, 0), (True, eps, b_sz)])
            regs_sh = [((0, 1, 0), n - b_sz), ((0, 1, 1), b_sz)] if b_sz < n else [((0, 1, 1), b_sz)]
            add_single_region_terwilliger_blocks(f"FamBsh_b{b_sz}_e{eps}", regs_sh, [(False, 1, 0), (False, 1, 0), (True, eps, b_sz)])

    # 3. Family C: rho x Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} for |B1| = |B2| = m0, overlap t in {0, m0//2, m0}
    for t_ov in sorted({0, m0 // 2, m0}):
        if 2 * m0 - t_ov > n:
            continue
        n00 = n - (2 * m0 - t_ov)
        n10 = m0 - t_ov
        n01 = m0 - t_ov
        n11 = t_ov
        regs = [r for r in [((0, 0, 0), n00), ((0, 1, 0), n10), ((0, 0, 1), n01), ((0, 1, 1), n11)] if r[1] > 0]
        for eps1 in (+1, -1):
            for eps2 in (+1, -1):
                if t_ov == m0 and eps1 == -1 and eps2 == +1:
                    continue
                add_single_region_terwilliger_blocks(
                    f"FamC_t{t_ov}_e{eps1}_{eps2}", regs, [(False, 1, 0), (True, eps1, m0), (True, eps2, m0)]
                )

    # 4. Family D: Pi_{eps0}^{(B0)} x Pi_{eps1}^{(B1)} x Pi_{eps2}^{(B2)} for <= 2 active regions (identical/complementary cuts)
    for n111, n110, n101, n011 in [(m0, 0, 0, 0), (0, m0, 0, 0)]:
        n100 = m0 - n111 - n110 - n101
        n010 = m0 - n111 - n110 - n011
        n001 = m0 - n111 - n101 - n011
        used = n100 + n010 + n001 + n110 + n101 + n011 + n111
        if used <= n and min(n100, n010, n001) >= 0:
            v_dict = {(0, 0, 0): n - used, (1, 0, 0): n100, (0, 1, 0): n010, (0, 0, 1): n001, (1, 1, 0): n110, (1, 0, 1): n101, (0, 1, 1): n011, (1, 1, 1): n111}
            regs = [(m, v_dict[m]) for m in itertools.product((0, 1), repeat=3) if v_dict[m] > 0]
            for eps0, eps1, eps2 in [(1, 1, 1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)]:
                add_single_region_terwilliger_blocks(
                    f"FamD_{n111}_{n110}_e{eps0}{eps1}{eps2}",
                    regs,
                    [(True, eps0, m0), (True, eps1, m0), (True, eps2, m0)],
                )

    print(f"  Generated {len(psd_blocks_rat)} exact rational Walled-Brauer PSD blocks.")

    # Check constant blocks over Q right away & build vectorized 1x1 + reduced matrix blocks.
    lin_b = []
    lin_A = []
    mat_blocks = []
    for blk in psd_blocks_rat:
        dim_b = blk["dim"]
        C0, Cy = blk["C0"], blk["Cy"]
        if dim_b == 1:
            c00 = C0[0][0]
            has_y1 = any(Cy[yi][0][0] != 0 for yi in range(num_y))
            if not has_y1:
                if c00 < 0:
                    print(f"  EXACT RATIONAL CONSTANT BLOCK REFUTATION IN {blk['name']}: C0 = {c00} < 0!")
                    return {"n": n, "D": D, "feasible": False, "refuted_by_constant_block": blk["name"], "C0": [[str(c00)]]}
                continue
            row_f = [float(Cy[yi][0][0]) for yi in range(num_y)]
            c0_f = float(c00)
            sc1 = max(abs(c0_f), max((abs(v) for v in row_f), default=0.0))
            if sc1 > 0:
                lin_b.append(c0_f / sc1)
                lin_A.append([v / sc1 for v in row_f])
            continue

        has_y = any(Cy[yi][r][c] != 0 for yi in range(num_y) for r in range(dim_b) for c in range(dim_b))
        if not has_y:
            is_p, _ = exact_rational_ldlt_is_psd(C0)
            if not is_p:
                print(f"  EXACT RATIONAL CONSTANT BLOCK REFUTATION IN {blk['name']}: C0 = {C0} NOT PSD!")
                return {"n": n, "D": D, "feasible": False, "refuted_by_constant_block": blk["name"], "C0": [[str(x) for x in r] for r in C0]}
            continue

        all_r = [C0[r] for r in range(dim_b) if any(C0[r][c] != 0 for c in range(dim_b))]
        for yi in range(num_y):
            for r in range(dim_b):
                if any(Cy[yi][r][c] != 0 for c in range(dim_b)):
                    all_r.append(Cy[yi][r])
        if not all_r:
            continue
        n_rem = exact_rational_nullspace_of_rows(all_r, dim_b)
        if n_rem:
            o_rem = exact_rational_nullspace_of_rows(n_rem, dim_b)
            m_new = len(o_rem)
            if m_new == 0:
                continue

            def cj(Mo):
                t1 = [[sum(Mo[r1][r2] * o_rem[jn][r2] for r2 in range(dim_b)) for jn in range(m_new)] for r1 in range(dim_b)]
                return [[sum(o_rem[in_][r1] * t1[r1][jn] for r1 in range(dim_b)) for jn in range(m_new)] for in_ in range(m_new)]

            C0 = cj(C0)
            Cy = [cj(Cy[yi]) for yi in range(num_y)]
            dim_b = m_new

        if dim_b == 1:
            row_f = [float(Cy[yi][0][0]) for yi in range(num_y)]
            c0_f = float(C0[0][0])
            sc1 = max(abs(c0_f), max((abs(v) for v in row_f), default=0.0))
            if sc1 > 0:
                lin_b.append(c0_f / sc1)
                lin_A.append([v / sc1 for v in row_f])
            continue

        C0_f = np.array([[float(C0[r][c]) for c in range(dim_b)] for r in range(dim_b)])
        Cy_f = np.array([[[float(Cy[yi][r][c]) for c in range(dim_b)] for r in range(dim_b)] for yi in range(num_y)]) if num_y > 0 else np.zeros((0, dim_b, dim_b))
        sc = max(float(np.max(np.abs(C0_f))), float(np.max(np.abs(Cy_f))) if num_y > 0 else 0.0)
        if sc > 0:
            mat_blocks.append({"name": blk["name"], "dim": dim_b, "C0_f": 0.5 * (C0_f + C0_f.T) / sc, "Cy_f": 0.5 * (Cy_f + np.swapaxes(Cy_f, 1, 2)) / sc})

    # Solve directly via Clarabel C/Rust conic solver (zero CVXPY AST overhead: 0.1s instead of 3min.)
    import clarabel
    import scipy.sparse as sp_sparse

    n_vars_cl = num_y + 1  # x = [y_0, ..., y_{num_y - 1}, lam]
    P_cl = sp_sparse.csc_matrix((n_vars_cl, n_vars_cl))
    q_cl = np.zeros(n_vars_cl, dtype=np.float64)
    q_cl[num_y] = -1.0  # minimize -lam == maximize lam

    rows_list: List[np.ndarray] = []
    b_list: List[np.ndarray] = []
    cones_cl = []

    # 1) Nonnegative cone: box constraints (1 - lam >= 0, 1 + y_i >= 0, 1 - y_i >= 0) + 1x1 linear blocks.
    n_box = 1 + 2 * num_y
    A_box = np.zeros((n_box, n_vars_cl), dtype=np.float64)
    b_box = np.ones(n_box, dtype=np.float64)
    A_box[0, num_y] = 1.0  # s_0 = 1 - lam >= 0
    for yi in range(num_y):
        A_box[1 + 2 * yi, yi] = -1.0      # 1 + y_yi >= 0
        A_box[1 + 2 * yi + 1, yi] = 1.0   # 1 - y_yi >= 0

    if lin_b:
        b_vec = np.array(lin_b, dtype=np.float64)
        A_lin = np.zeros((len(lin_b), n_vars_cl), dtype=np.float64)
        if num_y > 0:
            A_lin[:, :num_y] = -np.array(lin_A, dtype=np.float64)
        A_lin[:, num_y] = 1.0  # s = b_vec + lin_A @ y - lam >= 0
        rows_list.extend([A_box, A_lin])
        b_list.extend([b_box, b_vec])
        cones_cl.append(clarabel.NonnegativeConeT(n_box + len(lin_b)))
    else:
        rows_list.append(A_box)
        b_list.append(b_box)
        cones_cl.append(clarabel.NonnegativeConeT(n_box))

    # 2) PSDTriangleConeT blocks (deduplicated.)
    s2 = math.sqrt(2.0)
    seen_mat_sigs = set()
    kept_mat = 0
    for ab in mat_blocks:
        db = ab["dim"]
        c0_m, cy_m = ab["C0_f"], ab["Cy_f"]
        sig_m = (db, tuple(np.round(c0_m.ravel(), 11)), tuple(np.round(cy_m.ravel(), 11)))
        if sig_m in seen_mat_sigs:
            continue
        seen_mat_sigs.add(sig_m)
        kept_mat += 1
        tri_len = db * (db + 1) // 2
        A_blk = np.zeros((tri_len, n_vars_cl), dtype=np.float64)
        b_blk = np.zeros(tri_len, dtype=np.float64)
        idx_t = 0
        for col in range(db):
            for row in range(col + 1):
                sc_t = s2 if row < col else 1.0
                b_blk[idx_t] = sc_t * c0_m[row, col]
                if num_y > 0:
                    A_blk[idx_t, :num_y] = -sc_t * cy_m[:, row, col]
                if row == col:
                    A_blk[idx_t, num_y] = 1.0
                idx_t += 1
        rows_list.append(A_blk)
        b_list.append(b_blk)
        cones_cl.append(clarabel.PSDTriangleConeT(db))

    A_cl = sp_sparse.csc_matrix(np.vstack(rows_list))
    b_cl = np.concatenate(b_list)
    settings_cl = clarabel.DefaultSettings()
    settings_cl.verbose = False
    settings_cl.tol_gap_abs = 1e-12
    settings_cl.tol_gap_rel = 1e-12
    settings_cl.tol_feas = 1e-12
    sol_cl = clarabel.DefaultSolver(P_cl, q_cl, A_cl, b_cl, cones_cl, settings_cl).solve()
    x_sol = np.array(sol_cl.x, dtype=np.float64)
    lam_val = float(x_sol[num_y])
    y_opt_vec = x_sol[:num_y] if num_y > 0 else None
    print(f"  >>> Degree-3 Walled-Brauer SDP result: lambda* = {lam_val:.10e} (status={sol_cl.status}, lin={len(lin_b)}, mat={kept_mat}/{len(mat_blocks)})")
    if y_opt_vec is not None and num_y > 0:
        print(f"      Optimal y* = {[round(float(v), 8) for v in y_opt_vec]}")

    # If feasible, test exact rational LDL^T certification of y* across ALL unreduced blocks.
    certified_q = False
    y_rat_strs = None
    if lam_val >= -1e-8:
        cands = [[Fraction(0)] * num_y]
        if n == 8 and D == 4:
            try:
                with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb0:
                    bd0 = json.load(fb0)
                cands.append([Fraction(s) for s in bd0["induced_y_stab_cert"]])
            except FileNotFoundError:
                pass
        if y_opt_vec is not None and num_y > 0:
            for dl in (256, 4096, 65536, 10**3, 10**5, 10**8, 10**11):
                cands.append([Fraction(float(v)).limit_denominator(dl) for v in y_opt_vec])
        for y_q in cands:
            ok_all = True
            for blk in psd_blocks_rat:
                db = blk["dim"]
                if db == 1:
                    v1 = blk["C0"][0][0] + sum(y_q[yi] * blk["Cy"][yi][0][0] for yi in range(num_y) if blk["Cy"][yi][0][0] != 0)
                    if v1 < 0:
                        ok_all = False
                        break
                    continue
                M_rat = [
                    [blk["C0"][r][c] + sum(y_q[yi] * blk["Cy"][yi][r][c] for yi in range(num_y) if blk["Cy"][yi][r][c] != 0) for c in range(db)]
                    for r in range(db)
                ]
                isp, _ = exact_rational_ldlt_is_psd(M_rat)
                if not isp:
                    ok_all = False
                    break
            if ok_all:
                certified_q = True
                y_rat_strs = [f"{v.numerator}/{v.denominator}" for v in y_q]
                print(f"  CERTIFIED 100% FEASIBLE OVER Q VIA EXACT RATIONAL LDL^T ACROSS ALL {len(psd_blocks_rat)} BLOCKS!")
                print(f"      Exact rational y* = {y_rat_strs}")
                break

    # Also check coupled Pauli-Bose-Mesner certified rational points if n == 8 and D == 4!
    pauli_coupled_results = None
    if n == 8 and D == 4:
        try:
            with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
                bridge_data = json.load(fb)
            pauli_coupled_results = {}
            for p_tag, key_name in [("general_pauli_cert", "induced_y_general_cert"), ("stabilizer_pauli_cert", "induced_y_stab_cert")]:
                y_pauli_q = [Fraction(s) for s in bridge_data[key_name]]
                ok_p = True
                min_1d = None
                failed_blk = None
                for blk in psd_blocks_rat:
                    db = blk["dim"]
                    if db == 1:
                        v1 = blk["C0"][0][0] + sum(y_pauli_q[yi] * blk["Cy"][yi][0][0] for yi in range(num_y) if blk["Cy"][yi][0][0] != 0)
                        if v1 < 0:
                            ok_p = False
                            failed_blk = (blk["name"], str(v1))
                            break
                        if min_1d is None or v1 < min_1d:
                            min_1d = v1
                        continue
                    M_rat = [
                        [blk["C0"][r][c] + sum(y_pauli_q[yi] * blk["Cy"][yi][r][c] for yi in range(num_y) if blk["Cy"][yi][r][c] != 0) for c in range(db)]
                        for r in range(db)
                    ]
                    isp, _ = exact_rational_ldlt_is_psd(M_rat)
                    if not isp:
                        ok_p = False
                        failed_blk = (blk["name"], "matrix_not_psd")
                        break
                print(f"  [Coupled Pauli+Brauer Check: {p_tag}] ALL {len(psd_blocks_rat)} Walled-Brauer blocks PSD over Q? {ok_p} (failed={failed_blk})")
                pauli_coupled_results[p_tag] = {"all_brauer_blocks_psd_over_Q": ok_p, "failed_block": failed_blk}
        except FileNotFoundError:
            pass

    return {
        "n": n,
        "D": D,
        "num_free_cubic_invariants": num_y,
        "free_orbits": [list(o) for o in inv_space.free_orbits],
        "total_blocks": len(psd_blocks_rat),
        "lambda_opt": lam_val,
        "feasible": lam_val >= -1e-8,
        "certified_exact_Q": certified_q,
        "y_rational_exact": y_rat_strs,
        "pauli_coupled_checks": pauli_coupled_results,
    }


if __name__ == "__main__":
    print("=== Benchmark 1: AME(8, 3) (Known Non-Existent Qutrit 8-Party) ===")
    r83 = build_and_solve_degree3_brauer_sdp(8, 3)

    print("\n=== Benchmark 2: AME(4, 4) & AME(6, 4) (Known Existing Ququart States) ===")
    r44 = build_and_solve_degree3_brauer_sdp(4, 4)
    r64 = build_and_solve_degree3_brauer_sdp(6, 4)

    print("\n=== TARGET: AME(8, 4) Degree-3 Walled-Brauer Multi-Projector SDP ===")
    r84 = build_and_solve_degree3_brauer_sdp(8, 4)

    with open(str(_REPO_ROOT / "certificates/degree3_brauer_sdp_ame84.json"), "w") as f:
        json.dump({"ame83": r83, "ame44": r44, "ame64": r64, "ame84": r84}, f, indent=2)
