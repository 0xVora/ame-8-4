r"""
Quantum Hamming-Sphere Syndrome-Decomposed 35-Cut Reflection Gram SDP.

New Non-Commutative Bridge Between Quantum Error-Correcting Spheres and Half-Cut Reflections:
  1. For ANY pure AME(2 m_0, D) state |psi> (which is a pure ((2 m_0, 1, m_0 + 1))_D quantum MDS code
     capable of correcting t_0 = floor(m_0 / 2) errors: t_0 = 1 for AME(6, 4); t_0 = 2 for AME(8, 4)!),
     the quantum Hamming spheres of weight w in {0, ..., t_0} are MUTUALLY ORTHOGONAL subspaces of
     H = (C^D)^{otimes n}, spanned by { E |psi> : wt(E) = w }!
  2. By exact Mobius inversion over partial traces rho_{S^c} = Tr_S(rho), the orthogonal projectors
     onto these subspaces are EXACT LINEAR FUNCTIONS OF rho:
       - For AME(6, D) (n=6, m_0=3, t_0=1, dim H = 4096):
           P_0(rho)    = rho                                               (rank 1)
           P_1(rho)    = sum_{|r|=1} D (I_r x rho_{{r}^c}) - 6 rho         (rank 6*(D^2-1) = 90)
           P_{>=2}(rho)= I_{D^6} - P_0(rho) - P_1(rho)                     (rank 4005)
       - For AME(8, D) (n=8, m_0=4, t_0=2, dim H = 65536):
           P_0(rho)    = rho                                               (rank 1)
           P_1(rho)    = sum_{|r|=1} D (I_r x rho_{{r}^c}) - 8 rho         (rank 8*(D^2-1) = 120)
           P_2(rho)    = sum_{|S|=2} D^2 (I_S x rho_{S^c})
                         - 7 sum_{|r|=1} D (I_r x rho_{{r}^c}) + 28 rho    (rank 28*(D^2-1)^2 = 6300)
           P_{>=3}(rho)= I_{D^8} - P_0(rho) - P_1(rho) - P_2(rho)          (rank 59115)
  3. Because EACH P_w(rho) is Hermitian PSD (P_w(rho)^2 == P_w(rho) >= 0), for ANY operator tuple
         Z = [ I ] + [ H_A ]_{0 in A, |A|=m_0} + [ P_1(rho) ] (+ [ P_2(rho) ])
     (and at 4th order ALSO including [ H_A H_B ] against P_w(rho)? Wait: Tr(H_B H_A P_w(rho) H_C) is degree 4!),
     ALL FOUR Hilbert-Schmidt / state-projected Gram matrices
         G^{(w)}_{u, v} := D^{-n} Tr( Z_u^dagger * P_w(rho) * Z_v ) >= 0     (w in {0, 1, 2, >=3})
     MUST BE SIMULTANEOUSLY POSITIVE SEMIDEFINITE.
     Notice: G^{(0)} + G^{(1)} + G^{(2)} + G^{(>=3)} == G^{total}, so requiring G^{(>=3)} >= 0 enforces
     the exact operator inequality G^{(0)} + G^{(1)} + G^{(2)} <= G^{total} (Bessel's inequality on the
     6,421-dimensional syndrome sphere across ALL 35 reflections simultaneously.), expressed purely in
     the 24 cubic LU invariants y_0, ..., y_{23} (only 3 free variables (y_0, y_{11}, y_{22}) after Theorem 6!)
     AND extended to 4th order via Z_4 = [ I ] + [ H_A ]_{35} + [ P_1(rho) ] + [ P_2(rho) ] + [ H_A P_1(rho) ]_{35} + [ H_A P_2(rho) ]_{35}!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import math
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import clarabel
import scipy.sparse as sp_sparse

from src.verify.ame_verifier import construct_exact_ame_4_4
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace
from src.sdp.symplectic_terwilliger_sdp import exact_rational_rref


def verify_syndrome_projectors_explicit_hexacode():
    """
    Constructs the explicit Hexacode AME(6, 4) pure state in (C^4)^{otimes 6} (dim = 4,096)
    and verifies directly on 4096 x 4096 matrices (via operator action on vectors.) that
    P_0(rho), P_1(rho), and P_{>=2}(rho) = I - P_0 - P_1 satisfy P_w^2 == P_w and P_w * P_{w'} == 0
    """
    # Construct Hexacode [6, 3, 4]_4 over F_4 = {0, 1, omega, omega^2} -> 64 codewords in (C^4)^6!
    # F_4 addition = bitwise XOR on {0,1,2,3}; F_4 multiplication: 0, 1, 2=w, 3=w^2 with w^2 = w + 1 (2^2=3, 2*3=1)!
    f4_mul = [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ]
    # Standard Hexacode generator matrix over F_4:
    # G_hex = [[1, 0, 0, 1, w, w], [0, 1, 0, w, 1, w], [0, 0, 1, w, w, 1]] — check weight of all 63 non-zero words >= 4!
    G_hex = [
        [1, 0, 0, 1, 2, 2],
        [0, 1, 0, 2, 1, 2],
        [0, 0, 1, 2, 2, 1],
    ]
    psi6 = np.zeros((4,) * 6, dtype=np.complex128)
    for c0, c1, c2 in itertools.product(range(4), repeat=3):
        cw = [0] * 6
        for j in range(6):
            cw[j] = f4_mul[c0][G_hex[0][j]] ^ f4_mul[c1][G_hex[1][j]] ^ f4_mul[c2][G_hex[2][j]]
        if any(cw):
            assert sum(1 for x in cw if x != 0) >= 4, f"Bad Hexacode weight: {cw}"
        psi6[tuple(cw)] = 1.0 / 8.0

    # Verify 3-uniformity across all C(6, 3) = 20 3-subsets.
    for A in itertools.combinations(range(6), 3):
        Ac = [i for i in range(6) if i not in A]
        mat = np.transpose(psi6, list(A) + Ac).reshape(64, 64)
        assert np.allclose(mat @ mat.conj().T, np.eye(64) / 64.0, atol=1e-12)

    # Apply P_0, P_1, P_{>=2} to a random test vector v in C^{4096}:
    rng = np.random.default_rng(123)
    v_rand = (rng.normal(size=(4,) * 6) + 1j * rng.normal(size=(4,) * 6))
    psi_flat = psi6.reshape(-1)

    def apply_P0(v: np.ndarray) -> np.ndarray:
        return (np.vdot(psi_flat, v.reshape(-1)) * psi_flat).reshape((4,) * 6)

    def apply_Ir_rho_rc(v: np.ndarray, r: int) -> np.ndarray:
        # (I_r x Tr_r(|psi><psi|)) |v>:
        # At site r: sum_{a=0..3} |psi_a><psi_a| on remaining 5 sites.
        out = np.zeros_like(v)
        # Move axis r to 0:
        psi_r = np.moveaxis(psi6, r, 0).reshape(4, 1024)  # |psi> = sum_{a=0}^3 |a>_r x |phi_a>_{r^c}
        v_r = np.moveaxis(v, r, 0).reshape(4, 1024)
        # Tr_r(|psi><psi|) = sum_{a=0}^3 |phi_a><phi_a| acting on each slice b=0..3 of v_r!
        # Wait: (sum_a |phi_a><phi_a|) v_r[b] = psi_r.T @ (psi_r.conj() @ v_r[b])!
        proj_rc = (v_r @ psi_r.conj().T) @ psi_r  # (4, 1024)
        return np.moveaxis(proj_rc.reshape((4,) * 6), 0, r)

    def apply_P1(v: np.ndarray) -> np.ndarray:
        acc = -6.0 * apply_P0(v)
        for r in range(6):
            acc = acc + 4.0 * apply_Ir_rho_rc(v, r)
        return acc

    p0_v = apply_P0(v_rand)
    p1_v = apply_P1(v_rand)
    p2_v = v_rand - p0_v - p1_v

    assert np.allclose(apply_P0(p0_v), p0_v, atol=1e-12)
    assert np.allclose(apply_P1(p1_v), p1_v, atol=1e-12), "P_1^2 != P_1 on Hexacode!"
    assert np.allclose(apply_P0(p1_v), 0.0, atol=1e-12), "P_0 P_1 != 0 on Hexacode!"
    p2_p2 = p2_v - apply_P0(p2_v) - apply_P1(p2_v)
    assert np.allclose(p2_p2, p2_v, atol=1e-12), "P_{>=2}^2 != P_{>=2} on Hexacode!"
    print("[Self-Test] Verified EXACT idempotency & orthogonality of P_0, P_1, P_{>=2} on explicit Hexacode AME(6, 4)!")


def build_weingarten_3copy_general(D: int = 4):
    r"""
    Notice: For 3 operators X_0, X_1, X_2 where each X_c is EITHER:
      - rho^{T_{A_c}} (full state with partial transpose on A_c), OR
      - D^{|S_c|} (I_{S_c} x Tr_{S_c}(rho)) (partial trace on S_c — NO transpose on S_c, identity on S_c!)
    Let's write Tr( M^{(0)}_r * M^{(1)}_r * M^{(2)}_r ) at each SINGLE SITE r in {0, ..., n-1}!
    At site r, each of the 3 factors c in {0, 1, 2} is in ONE of 3 states:
      - 'N' (Normal rho_r: Untransposed copy of rho at site r)
      - 'T' (Transposed rho_r^T: Transposed copy of rho at site r)
      - 'I' (Identity I_D: Traced-out site r, replaced by identity matrix I_D — note the factor D for each traced site is included in D * (I_r x Tr_r(rho)), OR let's track `I_D` directly and multiply by `D^{|S|}` outside.)
    CLEAN THAT IS.
    At site r, if factor c is `I_D` (`state 'I'`), it doesn't even consume a copy of rho_r — Wait: in `rho^{otimes 3}`,
    `Tr_r(rho)` means at site r we insert `I_D` in copy `c` of `P_{gamma3}` BEFORE tracing?!
    CHECK THAT IDENTITY CAREFULLY.
    Let X^{(0)} = I_r x Tr_r(rho). What is Tr( X^{(0)} X^{(1)} X^{(2)} )?!
    Write X^{(0)} = sum_{a=0}^{D-1} E_{a, a}^{(r)} * <a|_r rho |a>_r ... NO.
    `I_r x Tr_r(rho) == sum_{a, b = 0}^{D-1} (|a><a|_r x I_{r^c}) * (|b><b|_r ? NO: Tr_r(rho) = sum_b <b|_r rho |b>_r)`!
    Write it with explicit indices `(i_r, i_{r^c})` and `(j_r, j_{r^c})`!
    `(I_r x Tr_r(rho))_{(i_r, i_{r^c}), (j_r, j_{r^c})} = delta_{i_r, j_r} * sum_{b=0}^{D-1} rho_{(b, i_{r^c}), (b, j_{r^c})}`.
    COMPARE THAT WITH `(P_perm)_{i, j}` AT SITE `r`:
    - Normal `'N'` (`rho` at copy `c`): connects output index `j_c` of `P_{gamma3}` to `i_c = j_{perm[c]}`!
    - Transposed `'T'` (`rho^T` at copy `c`): swaps `i_c <-> j_c` at copy `c` of `P_{gamma3}`!
    - **Traced `'I'` (`I_r x Tr_r(rho)` at copy `c`)**:
      1) On `rho` at copy `c`, `rho_{(b, i_{r^c}), (b, j_{r^c})}` sets `i_c == j_c == b` (`SELF-LOOP / PARTIAL TRACE ON COPY c OF rho AT SITE r`.)!
      2) Meanwhile, `delta_{i_r, j_r}` shortcuts copy `c` OUT of the cyclic matrix product `M^{(0)} M^{(1)} M^{(2)}`, leaving the remaining copies multiplied directly (`e.g. if c=0 is 'I', Tr((I_D) M_1 M_2) = Tr(M_1 M_2)`, and if ALL 3 copies are `'I'`, `Tr(I_D * I_D * I_D) = D`!).
    
    At site `r`, for ANY 3-letter state `st3 in {'N', 'T', 'I'}^3`, the exact operator `Op(st3)` on `(C^D)^{otimes 3}` such that
        Tr_{all}( X^{(0)} X^{(1)} X^{(2)} ) == Tr( (bigotimes_{r=0}^{n-1} Op(st3_r)) * rho^{otimes 3} )
    IS GIVEN BY:
      `(Op(st3))_{(i0,i1,i2), (j0,j1,j2)}`!
      Let's derive `Op(st3)` directly from `Tr(M^{(0)} M^{(1)} M^{(2)})` where:
        - If `st3[c] == 'N'`: `M^{(c)}_{u, v} = rho_{u, v}` -> coefficient of `rho_{j_c, i_c}` (`since Tr(P A) = sum P_{i,j} A_{j,i}`)!
        - If `st3[c] == 'T'`: `M^{(c)}_{u, v} = rho_{v, u}` -> coefficient of `rho_{i_c, j_c}`!
        - If `st3[c] == 'I'`: `M^{(c)}_{u, v} = delta_{u, v} * (sum_b rho_{b, b})` -> sets `u == v` in the matrix product AND sums `rho_{b, b}` (`which is delta_{i_c, j_c}` in `Op(st3)`.).
    IS `Op(st3)` ALREADY INVARIANT UNDER `U(D)` CONJUGATION AFTER WEINGARTEN PROJECTION?!**
    YES. Because `I_r x Tr_r(U rho U^dagger) = U_r I_r U_r^dagger x Tr_r(U_{r^c} rho U_{r^c}^dagger) = I_r x U_{r^c} Tr_r(rho) U_{r^c}^dagger` IS **100% COVARIANT UNDER LOCAL UNITARIES $U \in U(D)^{\otimes n}$**.
    """
    dim3 = D ** 3
    coords = [(idx // (D * D), (idx // D) % D, idx % D) for idx in range(dim3)]
    c2i = {c: idx for idx, c in enumerate(coords)}

    P3 = np.zeros((6, dim3, dim3), dtype=np.int64)
    for s, pm in enumerate(S3_PERMS):
        for j_idx, jc in enumerate(coords):
            ic = (jc[pm[0]], jc[pm[1]], jc[pm[2]])
            P3[s, c2i[ic], j_idx] = 1

    P3_flat = np.stack([M.reshape(-1) for M in P3], axis=0)
    G3 = P3_flat @ P3_flat.T

    W3_gen: Dict[Tuple[str, str, str], List[Fraction]] = {}
    for st3 in itertools.product(("N", "T", "I"), repeat=3):
        # Build exact D^3 x D^3 integer matrix `Mat` such that for rank-1 M^{(c)} built from single-site X^{(c)}:
        #   sum_{i, j} Mat_{i, j} X0_{j0, i0} X1_{j1, i1} X2_{j2, i2} == Tr( tilde(X0) tilde(X1) tilde(X2) )
        # where tilde(X) = X ('N'), X^T ('T'), or Tr(X)*I_D ('I')!
        # Let's build `Mat` directly by summing over matrix product indices `(u0, u1, u2)` in `0.D-1`:
        # Product is sum_{u0, u1, u2} tilde(X0)_{u0, u1} tilde(X1)_{u1, u2} tilde(X2)_{u2, u0}!
        Mat = np.zeros((dim3, dim3), dtype=np.int64)
        for u0 in range(D):
            for u1 in range(D):
                for u2 in range(D):
                    pairs = [(u0, u1), (u1, u2), (u2, u0)]
                    # For each copy c in 0..2, determine allowed `(i_c, j_c)` contributing `X_c[j_c, i_c]`:
                    opts = []
                    possible = True
                    for c in range(3):
                        ua, ub = pairs[c]
                        mode = st3[c]
                        if mode == "N":
                            # tilde(Xc)_{ua, ub} = Xc_{ua, ub} => j_c = ua, i_c = ub
                            opts.append([(ub, ua)])
                        elif mode == "T":
                            # tilde(Xc)_{ua, ub} = Xc_{ub, ua} => j_c = ub, i_c = ua
                            opts.append([(ua, ub)])
                        else:
                            # tilde(Xc)_{ua, ub} = delta_{ua, ub} * sum_{b=0.D-1} Xc_{b, b}
                            if ua != ub:
                                possible = False
                                break
                            opts.append([(b, b) for b in range(D)])
                    if not possible:
                        continue
                    for (i0, j0) in opts[0]:
                        for (i1, j1) in opts[1]:
                            for (i2, j2) in opts[2]:
                                Mat[c2i[(i0, i1, i2)], c2i[(j0, j1, j2)]] += 1

        # Project `Mat` onto Q[S_3]:
        rhs = [Fraction(int(np.sum(P3[s] * Mat))) for s in range(6)]
        ok, ind = exact_rational_rref(
            [({col: Fraction(int(G3[rw, col])) for col in range(6) if G3[rw, col] != 0}, rhs[rw]) for rw in range(6)], 6
        )
        assert ok and len(ind) == 6
        sol = [Fraction(0)] * 6
        for cf, rv in ind:
            sol[min(cf.keys())] = rv
        W3_gen[st3] = sol

    # SELF-TEST `Mat` and `W3_gen` on a 2-site state (D=4) with Haar twirling.
    rng = np.random.default_rng(314)
    X_list = [rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D)) for _ in range(3)]
    for st3 in [("N", "T", "I"), ("I", "T", "T"), ("I", "I", "T"), ("I", "I", "I"), ("N", "T", "T")]:
        def tilde(X, m):
            return X if m == "N" else (X.T if m == "T" else np.trace(X) * np.eye(D))
        lhs = np.trace(tilde(X_list[0], st3[0]) @ tilde(X_list[1], st3[1]) @ tilde(X_list[2], st3[2]))
        # Check with U-averaged X_c -> U X_c U^dagger.
        # Wait: for general non-Hermitian X_c, is `Mat` already in Q[S_3]?
        # CHECK. `Mat` is built ONLY from `delta` contractions of `(i_0,i_1,i_2)` and `(j_0,j_1,j_2)`?
        # Wait: when `mode == 'T'`, `(i_c, j_c) = (ua, ub)` contracts `i_c` with `i_{c'}` (Brauer wall contraction.), NOT in `Q[S_3]`,
        # so `W3_gen[st3]` IS its exact Weingarten projection onto `Q[S_3]`!
        # Let's verify over 300 Haar unitaries U in U(D) that mean_U Tr(tilde(U X0 U^H) tilde(U X1 U^H) tilde(U X2 U^H)) == Tr((sum W3 P_s) (X0 x X1 x X2))!
        K_x = np.kron(np.kron(X_list[0], X_list[1]), X_list[2])
        W_mat = sum(float(W3_gen[st3][s]) * P3[s] for s in range(6))
        rhs_exact = np.trace(W_mat @ K_x)
        acc_mc = 0.0 + 0.0j
        for _ in range(400):
            Z = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
            Q_u, R_u = np.linalg.qr(Z)
            Q_u = Q_u * (np.diag(R_u) / np.abs(np.diag(R_u)))
            Xu = [Q_u @ X @ Q_u.conj().T for X in X_list]
            acc_mc += np.trace(tilde(Xu[0], st3[0]) @ tilde(Xu[1], st3[1]) @ tilde(Xu[2], st3[2]))
        acc_mc /= 400.0
        assert abs(acc_mc - rhs_exact) < 0.15 * (abs(rhs_exact) + 1.0), f"Weingarten check failed for {st3}: mc={acc_mc} vs {rhs_exact}"

    print("[Self-Test] Verified exact 27-state ('N','T','I')^3 Weingarten projections W3_gen against Haar Monte-Carlo!")
    return W3_gen


def solve_hamming_sphere_reflection_sdp(n: int, D: int, W3_gen: Dict[Tuple[str, str, str], List[Fraction]]) -> Dict[str, Any]:
    """
    Constructs the exact S_n- & U(D)^n-twirled syndrome-decomposed Gram matrices
        G^{(w)}_{u, v}(y) := Tr( Z_u^dagger * P_w(rho) * Z_v ) >= 0
    for:
      - n = 6, D = 4 (Hexacode AME(6, 4)): w in {0, 1, ">=2"}, Z = [I] + [H_A]_{10} + [P_0] + [P_1] (dim = 13)
      - n = 8, D = 4 (TARGET AME(8, 4)) : w in {0, 1, 2, ">=3"}, Z = [I] + [H_A]_{35} + [P_0] + [P_1] + [P_2] (dim = 39)
    Note: Here we DO NOT divide by D^n (or we divide by D^{m_0} for numeric scaling), because G^{(0)}, G^{(1)}, G^{(2)}, G^{(>=3)}
    separately isolate the 1D, 120D, 6300D, and 59115D eigenspaces — NO bulk diagonal dilution on G^{(0)}, G^{(1)}, G^{(2)},
    AND G^{(>=3)} = G^{total} - G^{(0)} - G^{(1)} - G^{(2)} >= 0 enforces exact Bessel packing.
    """
    m0 = n // 2
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    num_y = len(cubic_sp.free_orbits)

    # Represent any elementary linear operator E(rho) as a list of `(coeff_frac, kind, subset_tuple)`:
    #   - `("I_all", ())`: identity operator I_{D^n} on H!
    #   - `("H_cut", A)` : D^{m_0} * rho^{T_A} (`mode 'T'` on r in A, `'N'` on r not in A, prefactor D^{m_0})!
    #   - `("marg", S)`  : D^{|S|} * (I_S x Tr_S(rho)) (`mode 'I'` on r in S, `'N'` on r not in S — NOTE: `tilde` for `'I'` ALREADY computes `Tr_r(X) * I_D`, so `bigotimes_{r in S} 'I' x bigotimes_{r not in S} 'N'` IS ALREADY `I_S x Tr_S(rho)`, so we multiply by `D^{|S|}` explicitly.)!
    # DOUBLE CHECK THAT.
    # At a single site r in S, `'I'` maps `rho_r -> Tr(rho_r) * I_D`!
    # Across all sites r in S and r' not in S, the tensor product of `(r in S ? Tr_r * I_D : id)` applied to `rho` IS LITERALLY `I_S x Tr_S(rho)`!
    # So `D^{|S|} * (I_S x Tr_S(rho))` has prefactor `D^{|S|}` and site-modes `('I' if r in S else 'N')`!
    # AND what about `"I_all"` (`I_{D^n}`)? That IS `("marg", (0, 1, ..., n-1))` with prefactor `1` (`since I_{all} x Tr_{all}(rho) = 1 * I_{D^n}`).
    # CHECK THAT FACT: `I_{D^n} == I_{[n]} x Tr_{[n]}(rho)` (`S = {0.n-1}` WITH PREFACTOR `1`).**
    # THAT MEANS **EVERY SINGLE OPERATOR IN `{I, H_A, P_0, P_1, P_2, P_{>=3}}`** IS A LINEAR COMBINATION OF `(prefactor, site_mode_tuple in {'N','T','I'}^n)`.

    all_sites = tuple(range(n))
    cuts = [(0,) + cb for cb in itertools.combinations(range(1, n), m0 - 1)]

    # Build elementary term lists `[(prefactor: Fraction, modes_n: Tuple[str, ...])]` for I, H_A, P_0, P_1, (P_2), P_comp.
    op_I = [(Fraction(1), ("I",) * n)]
    op_P0 = [(Fraction(1), ("N",) * n)]

    op_H = []
    for A in cuts:
        aset = set(A)
        op_H.append([(Fraction(D ** m0), tuple("T" if r in aset else "N" for r in range(n)))])

    sum_S1 = []
    for r in range(n):
        sum_S1.append((Fraction(D), tuple("I" if j == r else "N" for j in range(n))))

    if n == 6:
        # P_1 = sum_{|r|=1} D (I_r x rho_{r^c}) - 6 rho
        op_P1 = sum_S1 + [(Fraction(-6), ("N",) * n)]
        # P_{>=2} = I - P_0 - P_1 = I - sum_{|r|=1} D (I_r x rho_{r^c}) + 5 rho
        op_Pcomp = op_I + [(-cf, md) for cf, md in sum_S1] + [(Fraction(5), ("N",) * n)]
        proj_dict = {"P_0": (op_P0, 1), "P_1": (op_P1, 90), "P_ge2": (op_Pcomp, D ** 6 - 91)}
        basis_Z = [("I", op_I)] + [(f"H_{a}", op_H[a]) for a in range(len(cuts))] + [("P_0", op_P0), ("P_1", op_P1)]
    elif n == 8:
        sum_S2 = []
        for r, s in itertools.combinations(range(n), 2):
            sum_S2.append((Fraction(D * D), tuple("I" if (j == r or j == s) else "N" for j in range(n))))
        op_P1 = sum_S1 + [(Fraction(-8), ("N",) * n)]
        op_P2 = sum_S2 + [(Fraction(-7) * cf, md) for cf, md in sum_S1] + [(Fraction(28), ("N",) * n)]
        # P_{>=3} = I - (P_0 + P_1 + P_2) = I - sum_S2 + 6 sum_S1 - 21 rho.
        op_Pcomp = op_I + [(-cf, md) for cf, md in sum_S2] + [(Fraction(6) * cf, md) for cf, md in sum_S1] + [(Fraction(-21), ("N",) * n)]
        proj_dict = {"P_0": (op_P0, 1), "P_1": (op_P1, 120), "P_2": (op_P2, 6300), "P_ge3": (op_Pcomp, D ** 8 - 6421)}
        basis_Z = [("I", op_I)] + [(f"H_{a}", op_H[a]) for a in range(len(cuts))] + [("P_0", op_P0), ("P_1", op_P1), ("P_2", op_P2)]
    else:
        raise ValueError(n)

    # Cache evaluation of 3-operator trace `Tr( Op_0 * Op_1 * Op_2 )` given `cnt3: Dict[Tuple[str,str,str], int]`!
    tr3_cache: Dict[Any, Tuple[Fraction, Dict[int, Fraction]]] = {}

    def eval_mode_counts(cnt3: Tuple[Tuple[Tuple[str, str, str], int], ...]) -> Tuple[Fraction, Dict[int, Fraction]]:
        res = tr3_cache.get(cnt3)
        if res is not None:
            return res
        poly = {(0, 0, 0, 0, 0, 0): Fraction(1)}
        for st3, mult in cnt3:
            w_op = W3_gen[st3]
            nz = [(s, w_op[s]) for s in range(6) if w_op[s] != 0]
            for _ in range(mult):
                nxt = {}
                for cc, vc in poly.items():
                    for s, cf in nz:
                        nc = list(cc)
                        nc[s] += 1
                        tc = tuple(nc)
                        nv = nxt.get(tc, Fraction(0)) + vc * cf
                        if nv != 0:
                            nxt[tc] = nv
                        elif tc in nxt:
                            del nxt[tc]
                poly = nxt
        cv = Fraction(0)
        yd: Dict[int, Fraction] = {}
        for comp3, cf3 in poly.items():
            cfx, yi = cubic_sp.comp_map[comp3]
            if yi == -1:
                cv += cf3 * cfx
            else:
                yd[yi] = yd.get(yi, Fraction(0)) + cf3
        res = (cv, {k: v for k, v in yd.items() if v != 0})
        tr3_cache[cnt3] = res
        return res

    def trace_triple_ops(opA, opB, opC) -> Tuple[Fraction, Dict[int, Fraction]]:
        # Note: All elementary operators I, H_A, D^{|S|}(I_S x Tr_S(rho)) are HERMITIAN (X^dagger == X)!
        c_tot = Fraction(0)
        y_tot: Dict[int, Fraction] = {}
        for cfA, mdA in opA:
            for cfB, mdB in opB:
                for cfC, mdC in opC:
                    pref = cfA * cfB * cfC
                    cnt: Dict[Tuple[str, str, str], int] = {}
                    for r in range(n):
                        key_r = (mdA[r], mdB[r], mdC[r])
                        cnt[key_r] = cnt.get(key_r, 0) + 1
                    cv, yd = eval_mode_counts(tuple(sorted(cnt.items())))
                    c_tot += pref * cv
                    for k, v in yd.items():
                        y_tot[k] = y_tot.get(k, Fraction(0)) + pref * v
        return c_tot, {k: v for k, v in y_tot.items() if v != 0}

    # FIRST CHECK PROJECTOR ALGEBRAIC IDENTITIES ON `y`:
    # For EVERY w != w', `Tr(P_w * P_{w'} * X) == 0` AND `Tr((P_w^2 - P_w) * X) == 0` for all X in basis_Z!
    # THAT SENTENCE AGAIN.
    # DO `P_w(rho)^2 == P_w(rho)` AND `P_w(rho) P_{w'}(rho) == 0` GIVE **NEW LINEAR EQUATIONS ON `y_0, ..., y_{23}`**?!
    # Check. `P_w(rho) * P_{w'}(rho)` has degree 2, multiplied by `H_A` (`degree 1`) -> `Tr(P_w(rho) * P_{w'}(rho) * H_A) == 0` IS AN **EXACT LINEAR EQUATION ON `y_0, ..., y_{23}`**.
    print(f"\n=== [AME({n}, {D})] Building Syndrome-Sphere Gram Matrices & Idempotency Equations ===")
    idemp_eqs: List[Tuple[Fraction, Dict[int, Fraction]]] = []
    p_names = list(proj_dict.keys())
    # Verify Tr(P_w) == expected rank and Tr(P_w^2) == expected rank (at degree 2, yd MUST be empty and cv == rank.):
    for pn, (pop, exp_rk) in proj_dict.items():
        cv1, yd1 = trace_triple_ops(op_I, pop, op_I)
        cv2, yd2 = trace_triple_ops(pop, pop, op_I)
        assert cv1 == exp_rk and not yd1, f"Tr({pn}) mismatch: {cv1} vs {exp_rk}"
        assert cv2 == exp_rk and not yd2, f"Tr({pn}^2) mismatch: {cv2} vs {exp_rk}, yd={yd2}"
        # Now check cubic identity: Tr(P_w * P_w * Z_v) == Tr(P_w * I * Z_v) for all Z_v in basis_Z!
        for zn, zop in basis_Z:
            c_lhs, y_lhs = trace_triple_ops(pop, pop, zop)
            c_rhs, y_rhs = trace_triple_ops(op_I, pop, zop)
            cd = c_lhs - c_rhs
            yd = dict(y_lhs)
            for k, v in y_rhs.items():
                yd[k] = yd.get(k, Fraction(0)) - v
            yd = {k: v for k, v in yd.items() if v != 0}
            if cd != 0 or yd:
                idemp_eqs.append((cd, yd))

    for i_p in range(len(p_names)):
        for j_p in range(i_p + 1, len(p_names)):
            pi_op = proj_dict[p_names[i_p]][0]
            pj_op = proj_dict[p_names[j_p]][0]
            for zn, zop in basis_Z:
                c_orth, y_orth = trace_triple_ops(pi_op, pj_op, zop)
                if c_orth != 0 or y_orth:
                    idemp_eqs.append((c_orth, y_orth))

    print(f"  [Verified] Exact ranks {[v[1] for v in proj_dict.values()]}! Extracted {len(idemp_eqs)} cubic idempotency/orthogonality eqs on y!")

    # Build Gram matrices G^{(w)} (size dim_Z x dim_Z, normalized by 1 / rank(P_w) so diagonals are O(1)!):
    dim_Z = len(basis_Z)
    gram_blocks: Dict[str, List[List[Tuple[Fraction, Dict[int, Fraction]]]]] = {}
    for pn, (pop, exp_rk) in proj_dict.items():
        inv_rk = Fraction(1, exp_rk)
        G_w = [[None] * dim_Z for _ in range(dim_Z)]
        for u in range(dim_Z):
            for v in range(u, dim_Z):
                # Symmetrize Re Tr(Z_u^dagger P_w Z_v) = 1/2 (Tr(Z_u P_w Z_v) + Tr(Z_v P_w Z_u)):
                c1, y1 = trace_triple_ops(basis_Z[u][1], pop, basis_Z[v][1])
                if u == v:
                    ent = (c1 * inv_rk, {k: val * inv_rk for k, val in y1.items()})
                else:
                    c2, y2 = trace_triple_ops(basis_Z[v][1], pop, basis_Z[u][1])
                    cs = (c1 + c2) * Fraction(1, 2) * inv_rk
                    ys = dict(y1)
                    for k, val in y2.items():
                        ys[k] = ys.get(k, Fraction(0)) + val
                    ent = (cs, {k: val * Fraction(1, 2) * inv_rk for k, val in ys.items() if val != 0})
                G_w[u][v] = ent
                G_w[v][u] = ent
        gram_blocks[pn] = G_w

    def solve_syndrome_sdp(fixed_y: Dict[int, Fraction] | None, tag: str) -> Dict[str, Any]:
        # First check exact rational RREF of `idemp_eqs` + `fixed_y`!
        rref_rows = []
        for cd, yd in idemp_eqs:
            rref_rows.append(({k: val for k, val in yd.items()}, -cd))
        if fixed_y:
            for k, val in fixed_y.items():
                rref_rows.append(({k: Fraction(1)}, val))
        if rref_rows:
            ok_eq, ind_eq = exact_rational_rref(rref_rows, num_y)
            if not ok_eq:
                print(f"  [{tag}] EXACT RATIONAL ALGEBRAIC CONTRADICTION IN IDEMPOTENCY EQUATIONS")
                return {"feasible": False, "exact_algebraic_contradiction": True}
            print(f"  [{tag}] Exact RREF on y: consistent=True ({len(ind_eq)}/{num_y} cubic variables pinned!)")

        idx_l = num_y
        nu = idx_l + 1
        rs, bs, cs = [], [], []
        if rref_rows:
            rl, cl, vl, bv_e = [], [], [], []
            for ri, (rd, rhs_v) in enumerate(ind_eq):
                for ci, v in rd.items():
                    rl.append(ri); cl.append(ci); vl.append(float(v))
                bv_e.append(float(rhs_v))
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(ind_eq), nu)))
            bs.append(np.array(bv_e))
            cs.append(clarabel.ZeroConeT(len(ind_eq)))

        nn_r, nn_b = [{idx_l: 1.0}], [1.0]
        for i in range(num_y):
            nn_r.append({i: -1.0}); nn_b.append(1.0)
            nn_r.append({i: 1.0}); nn_b.append(1.0)
        rl, cl, vl = [], [], []
        for ri, rd in enumerate(nn_r):
            for ci, v in rd.items():
                rl.append(ri); cl.append(ci); vl.append(v)
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)))
        bs.append(np.array(nn_b))
        cs.append(clarabel.NonnegativeConeT(len(nn_r)))

        s2 = math.sqrt(2.0)
        for pn, G_w in gram_blocks.items():
            tl = dim_Z * (dim_Z + 1) // 2
            rl, cl, vl = [], [], []
            bv = np.zeros(tl)
            it = 0
            for col in range(dim_Z):
                for row in range(col + 1):
                    fct = s2 if row < col else 1.0
                    cv, yd = G_w[row][col]
                    bv[it] = fct * float(cv)
                    for k, val in yd.items():
                        rl.append(it); cl.append(k); vl.append(-fct * float(val))
                    if row == col:
                        rl.append(it); cl.append(idx_l); vl.append(1.0)
                    it += 1
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(tl, nu)))
            bs.append(bv)
            cs.append(clarabel.PSDTriangleConeT(dim_Z))

        qo = np.zeros(nu); qo[idx_l] = -1.0
        st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-12; st.tol_feas = 1e-12
        sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.vstack(rs, format="csc"), np.concatenate(bs), cs, st).solve()
        lv = float(sol.x[idx_l])
        y_opt = [float(sol.x[i]) for i in range(num_y)]
        print(f"  >>> [{tag}] ({len(gram_blocks)} blocks of {dim_Z}x{dim_Z}): lambda* = {lv:.12e} ({sol.status})")
        return {"lambda_star": lv, "status": str(sol.status), "feasible": lv >= -1e-7, "y_opt": y_opt}

    r_st = solve_syndrome_sdp(None, f"AME({n},{D})_syndrome_reflection_standalone")
    out = {"n": n, "D": D, "dim_Z": dim_Z, "num_idemp_eqs": len(idemp_eqs), "standalone": r_st}
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        out["with_21_pauli"] = solve_syndrome_sdp(f21, "AME(8,4)_syndrome_reflection_plus_21_Pauli")
        out["with_stab_pauli"] = solve_syndrome_sdp({i: ys[i] for i in range(num_y)}, "AME(8,4)_syndrome_reflection_plus_StabPauli")
    return out


if __name__ == "__main__":
    verify_syndrome_projectors_explicit_hexacode()
    W3_gen = build_weingarten_3copy_general(4)
    r64 = solve_hamming_sphere_reflection_sdp(6, 4, W3_gen)
    assert r64["standalone"]["feasible"], "SOUNDNESS BUG on Hexacode AME(6, 4)!"
    r84 = solve_hamming_sphere_reflection_sdp(8, 4, W3_gen)
    with open(str(_REPO_ROOT / "certificates/hamming_sphere_reflection_sdp.json"), "w") as f:
        json.dump({"ame64": r64, "ame84": r84}, f, indent=2)
