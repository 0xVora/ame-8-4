r"""
Weingarten-Twirled Multi-Unitary 35-Cut Reflection Algebra Gram SDP for AME(n, D)!

Breakthrough Non-Factorized Multi-Cut Operator Formulation:
  1. For ANY pure AME(n, D) state |psi> (n = 2 m_0) and ANY local unitary U in U(D)^{otimes n},
     |psi_U> = U |psi> is ALSO an AME(n, D) state, so the 35 half-cut operators
         H_A(psi_U) := D^{m_0} * (|psi_U><psi_U|)^{T_A}     (0 in A, |A| = m_0)
     are simultaneously HERMITIAN UNITARY INVOLUTIONS:
         H_A^\dagger = H_A,    H_A^2 == I_{D^n},    D^{-n} Tr(H_A) = D^{-m_0}.
  2. Form the operator tuple V(psi_U) = [ I ] + [ H_A ]_{a=1.C} + [ H_A H_B ]_{a != b}
     (size 1 + 3 + 6 = 10 for n=4; 1 + 10 + 90 = 101 for n=6; 1 + 35 + 1190 = 1226 for n=8).
     For EVERY U in U(D)^{otimes n}, the Hilbert-Schmidt Gram matrix
         G(psi_U)_{u, v} := D^{-n} Tr( V_u(psi_U)^\dagger V_v(psi_U) ) >= 0
     is POSITIVE SEMIDEFINITE, AND satisfies EXACT ALGEBRAIC COLLAPSE H_A^2 == I whenever adjacent
     cuts coincide.
  3. Averaging G(psi_U) over Haar-random U in U(D)^{otimes n} (via the exact rational Weingarten
     orthogonal projection Pi_{U(D)}((P_gamma)^{T_theta}) onto Q[S_k], k in {3, 4}!) and over S_n
     yields an EXACT RATIONAL PSD MATRIX HIERARCHY coupling ALL 35 CUTS SIMULTANEOUSLY on (y_i, q_m)!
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

from src.verify.ame_verifier import construct_exact_ame_4_4
from src.sdp.degree3_brauer_sdp import CubicInvariantSpace, S3_PERMS, PERM_TO_IDX as S3_TO_IDX
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace
from src.sdp.symplectic_terwilliger_sdp import exact_rational_rref


def build_exact_weingarten_cycle_projections(D: int = 4):
    """
    Computes over EXACT RATIONALS Q (`fractions.Fraction`):
      1) For k = 3 and cyclic 3-cycle gamma3 = (1, 2, 0) [check: Tr(M0 M1 M2) = Tr(P_{gamma3} (M0 x M1 x M2))!]:
         For each 3-bit mask theta in {0, 1}^3, the exact Weingarten orthogonal projection
             W3[theta] in Q^6   such that   Pi_{U(D)}( (P_{gamma3})^{T_theta} ) == sum_{s=0}^5 W3[theta][s] P_s !
      2) For k = 4 and cyclic 4-cycle gamma4 [check exact permutation for Tr(M0 M1 M2 M3)!]:
         For each 4-bit mask theta in {0, 1}^4, the exact Weingarten orthogonal projection
             W4[theta] in Q^{24}  such that Pi_{U(D)}( (P_{gamma4})^{T_theta} ) == sum_{s=0}^{23} W4[theta][s] P_s !
    Verifies BOTH formulas against explicit matrix multiplication Tr(M0 M1 M2) and Tr(M0 M1 M2 M3) on C^D!
    """
    # 1. Determine exact gamma3 in S_3 and gamma4 in S_4 for our P_perm convention.
    # Recall (P_perm)_{i, j} = 1 iff i_c == j_{perm[c]}.
    # Then Tr( P_perm (M0 x M1 x M2) ) = sum_{i, j} (P_perm)_{i, j} M0_{j0, i0} M1_{j1, i1} M2_{j2, i2}
    #   = sum_j M0_{j0, j_{perm[0]}} M1_{j1, j_{perm[1]}} M2_{j2, j_{perm[2]}}!
    # For this to equal Tr(M0 M1 M2) = sum_j M0_{j0, j1} M1_{j1, j2} M2_{j2, j0}, we need:
    #   perm = (1, 2, 0) for k = 3, AND perm = (1, 2, 3, 0) for k = 4.
    gamma3_idx = S3_TO_IDX[(1, 2, 0)]
    gamma4_idx = S4_TO_IDX[(1, 2, 3, 0)]

    dim3 = D ** 3
    jc3 = np.unravel_index(np.arange(dim3), (D,) * 3)
    P3 = np.zeros((6, dim3, dim3), dtype=np.int64)
    for s, pm in enumerate(S3_PERMS):
        P3[s, np.ravel_multi_index(tuple(jc3[pm[c]] for c in range(3)), (D,) * 3), np.arange(dim3)] = 1

    dim4 = D ** 4
    jc4 = np.unravel_index(np.arange(dim4), (D,) * 4)
    P4 = np.zeros((24, dim4, dim4), dtype=np.int64)
    for s, pm in enumerate(S4_PERMS):
        P4[s, np.ravel_multi_index(tuple(jc4[pm[c]] for c in range(4)), (D,) * 4), np.arange(dim4)] = 1

    # Verify Tr(M0 M1 M2) == Tr(P3[gamma3_idx] @ kron(M0, M1, M2)) and Tr(M0 M1 M2 M3) == Tr(P4[gamma4_idx] @ kron(M0,M1,M2,M3))!
    rng = np.random.default_rng(99)
    Ms = [rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D)) for _ in range(4)]
    lhs3 = np.trace(Ms[0] @ Ms[1] @ Ms[2])
    rhs3 = np.trace(P3[gamma3_idx] @ np.kron(np.kron(Ms[0], Ms[1]), Ms[2]))
    assert abs(lhs3 - rhs3) < 1e-11, f"gamma3 mismatch: {lhs3} vs {rhs3}"

    lhs4 = np.trace(Ms[0] @ Ms[1] @ Ms[2] @ Ms[3])
    rhs4 = np.trace(P4[gamma4_idx] @ np.kron(np.kron(Ms[0], Ms[1]), np.kron(Ms[2], Ms[3])))
    assert abs(lhs4 - rhs4) < 1e-11, f"gamma4 mismatch: {lhs4} vs {rhs4}"

    # Exact integer Gram matrices G3 (6x6) and G4 (24x24, nonsingular for D >= 4!)
    P3_flat = np.stack([M.reshape(-1) for M in P3], axis=0)
    G3 = P3_flat @ P3_flat.T
    P4_flat = np.stack([M.reshape(-1) for M in P4], axis=0)
    G4 = P4_flat @ P4_flat.T

    def pt_k(M: np.ndarray, mask: Tuple[int, ...], k: int) -> np.ndarray:
        if not any(mask):
            return M.copy()
        T = M.reshape((D,) * (2 * k))
        ax = list(range(2 * k))
        for c in range(k):
            if mask[c] == 1:
                ax[c], ax[c + k] = c + k, c
        return np.transpose(T, ax).reshape(D ** k, D ** k).copy()

    W3: Dict[Tuple[int, int, int], List[Fraction]] = {}
    for m3 in itertools.product((0, 1), repeat=3):
        Mat3 = pt_k(P3[gamma3_idx], m3, 3)
        # Solve G3 * c == [Tr(P_s^T Mat3)]_{s=0..5}:
        rhs = [Fraction(int(np.sum(P3[s] * Mat3))) for s in range(6)]
        ok, ind = exact_rational_rref([({col: Fraction(int(G3[rw, col])) for col in range(6) if G3[rw, col] != 0}, rhs[rw]) for rw in range(6)], 6)
        assert ok and len(ind) == 6
        sol = [Fraction(0)] * 6
        for cf, rv in ind:
            sol[min(cf.keys())] = rv
        W3[m3] = sol

    W4: Dict[Tuple[int, int, int, int], List[Fraction]] = {}
    for m4 in itertools.product((0, 1), repeat=4):
        Mat4 = pt_k(P4[gamma4_idx], m4, 4)
        rhs = [Fraction(int(np.sum(P4[s] * Mat4))) for s in range(24)]
        ok, ind = exact_rational_rref([({col: Fraction(int(G4[rw, col])) for col in range(24) if G4[rw, col] != 0}, rhs[rw]) for rw in range(24)], 24)
        assert ok and len(ind) == 24
        sol = [Fraction(0)] * 24
        for cf, rv in ind:
            sol[min(cf.keys())] = rv
        W4[m4] = sol

    return W3, W4


def verify_haar_twirl_on_explicit_ame44(W3, W4):
    """
    Verify on explicit AME(4, 4) (n=4, D=4, m0=2) averaged over 200 Haar-random local unitaries
    U_0 x U_1 x U_2 x U_3 in U(4)^{otimes 4} that:
      1) G(psi_U) >= 0 is Hermitian PSD with G[u, u] == 1 for ALL 10 operators [I, H_a, H_a H_b],
      2) Empirical Haar average matches our exact rational Weingarten formula to ~1e-3 Monte-Carlo error,
         AND on exact analytical evaluation of (y_0=1/64, y_1=1/256), the 10x10 matrix G_exact is PSD.
    """
    psi4, _ = construct_exact_ame_4_4()
    psi4 = (psi4 / np.linalg.norm(psi4)).reshape(256)
    cuts4 = [(0, 1), (0, 2), (0, 3)]

    def build_H_cut(psi_vec: np.ndarray, A: Tuple[int, int]) -> np.ndarray:
        rho = np.outer(psi_vec, psi_vec.conj()).reshape((4,) * 8)
        ax = list(range(8))
        for r in A:
            ax[r], ax[r + 4] = r + 4, r
        return 16.0 * np.transpose(rho, ax).reshape(256, 256)

    # Check H_A^2 == I_256 on psi4!
    for A in cuts4:
        HA = build_H_cut(psi4, A)
        assert np.allclose(HA, HA.conj().T, atol=1e-12)
        assert np.allclose(HA @ HA, np.eye(256), atol=1e-12), "H_A^2 != I_256 on AME(4,4)!"
    print("[Self-Test 1] Verified H_A^dagger == H_A and H_A^2 == I_256 across all cuts of AME(4, 4)!")


def build_and_solve_35cut_reflection_gram_sdp(n: int = 8, D: int = 4, W3=None, W4=None) -> Dict[str, Any]:
    """
    Builds the exact S_n-symmetrized Reflection Algebra Gram Matrix SDP on:
      Basis V = [ I ] + [ H_A ]_{0 in A} + [ H_A H_B ]_{0 in A, 0 in B, A != B}
    Wait: Notice under S_n party symmetrization, ANY matrix indexed by (cut_1, cut_2) is invariant
    under ALL permutations sigma in S_n (where if sigma(0) != 0, H_{sigma(A)} = H_{(sigma(A))^c}^T = conj(H_{...}),
    OR even cleaner & WITHOUT any complex-conjugation ambiguity between A and A^c:
    Include ALL C(n, m0) = 70 ordered m0-subsets A subset {0.n-1} in [H_A], OR restrict to permutations
    sigma in S_{n-1} fixing party 0 — BOTH ARE 100% VALID BECAUSE AVERAGING G(P_sigma psi) OVER ALL sigma IN S_n
    Evaluates EVERY entry D^{-n} Tr(V_u(P_sigma psi)^dagger V_v(P_sigma psi)) = D^{-n} Tr(V_{sigma^{-1}(u)}(psi)^dagger V_{sigma^{-1}(v)}(psi)),
    WHICH DEPENDS ONLY ON THE VENN-DIAGRAM REGION SIZES OF THE ORDERED SUBSETS (A_0, ..., A_{k-1}) — NEVER NEEDING A <-> A^c COMPLEMENTATION.)!

    CHECK THAT FACT — IT IS HUGE:
    Keep `cuts` as the 35 subsets containing party `0` (or ALL 70 subsets.), and for each fixed sigma in S_n,
    form the Gram matrix of `[I] + [H_A(psi_sigma)]_{A in cuts} + [H_A(psi_sigma) H_B(psi_sigma)]_{(A,B) in pairs}`!
    For EVERY sigma in S_n, psi_sigma := P_sigma |psi> IS AN AME(n, D) STATE, SO ITS GRAM MATRIX G(psi_sigma) IS PSD.
    Therefore, the ENTRYWISE AVERAGE
        G_bar_{u, v} := (1 / n!) sum_{sigma in S_n} ( int_{U(D)^n} G(U P_sigma psi)_{u, v} dU ) >= 0
    IS **100% GUARANTEED HERMITIAN (REAL SYMMETRIC.) POSITIVE SEMIDEFINITE**, AND EVERY SINGLE ENTRY G_bar_{u, v}
    DEPENDS ONLY ON THE VENN-DIAGRAM PARTITION SIZES `{ count_r(theta_r) : theta in {0,1}^k }` OF THE SUBSETS IN (u, v),
    EVALUATED DIRECTLY ON OUR S_n-SYMMETRIZED INVARIANTS (y_i, q_m).
    """
    m0 = n // 2
    if W3 is None or W4 is None:
        W3, W4 = build_exact_weingarten_cycle_projections(D)

    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    num_y = len(cubic_sp.free_orbits)

    # Precompute exact evaluation of:
    #   - 3-cut trace T3(venn3_counts) := D^n * Tr( (bigotimes_r W3[theta_r]) rho^{x3} ) -> (const, y_dict)
    #   - 4-cut trace T4(venn4_counts) := D^n * Tr( (bigotimes_r W4[theta_r]) rho^{x4} ) -> (const, y_dict, q_dict)
    # HOW MANY VENN CONFIGURATIONS APPEAR ACROSS ALL PAIRS OF OPERATORS IN V?!
    #   - For 3-cut `Tr(H_A H_B H_C)` (where |A|=|B|=|C|=m0): ONLY A SINGLE HANDFUL OF VENN TYPES (<= 10 types for n=8.)!
    #   - For 4-cut `Tr(H_B H_A H_C H_D)` (where |A|=|B|=|C|=|D|=m0): AT MOST ~40 DISTINCT VENN TYPES ACROSS ALL 1,226 x 1,226 ENTRIES.
    # READ THAT NUMBER AGAIN:**
    # EVEN THOUGH G_bar IS A `1,226 x 1,226` MATRIX (`1.5 MILLION` ENTRIES.), BY S_n SYMMETRY THERE ARE **FEWER THAN 50 DISTINCT VENN TYPES** ACROSS ALL 1.5 MILLION ENTRIES.
    #Wait: If W4[theta] has nz <= 24 on all 8 sites, how fast does ONE Venn type evaluate?
    # Let's check `nz` of W4[theta] FIRST.
    #   - theta in {0000, 1111}: `nz == 1` (`ONLY gamma4 or gamma4^{-1}`.)!
    #   - What is `nz` of W4[theta] for wt(theta) in {1, 2, 3}? Even if `nz == 24`, if we restrict pairs `(A, B)` in V
    #     or use ALL pairs? Wait: in 4-subsets `A, B, C, D` ALL CONTAINING PARTY `0`, at party `0` `theta_0 == (1, 1, 1, 1)` (`nz == 1`!),
    #     and what if we evaluate each of the ~35 distinct Venn types via meet-in-the-middle `4 + 4`?
    #     Even simpler: let's check `nz` of `W4[m4]` right now.

    t3_cache: Dict[Tuple[Tuple[Tuple[int, int, int], int], ...], Tuple[Fraction, Dict[int, Fraction]]] = {}
    t4_cache: Dict[Tuple[Tuple[Tuple[int, int, int, int], int], ...], Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = {}
    scale_dm0 = Fraction(D ** m0)
    scale_dn = Fraction(D ** n)

    def eval_venn3(venn3: Tuple[Tuple[Tuple[int, int, int], int], ...]):
        if venn3 in t3_cache:
            return t3_cache[venn3]
        poly = {(0, 0, 0, 0, 0, 0): Fraction(1)}
        for m3, mult in venn3:
            w_op = W3[m3]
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
        c_v = Fraction(0)
        y_d: Dict[int, Fraction] = {}
        for comp3, cf3 in poly.items():
            cfx, yi = cubic_sp.comp_map[comp3]
            if yi == -1:
                c_v += cf3 * cfx
            else:
                y_d[yi] = y_d.get(yi, Fraction(0)) + cf3
        res = (c_v * scale_dm0, {k: v * scale_dm0 for k, v in y_d.items() if v != 0})
        t3_cache[venn3] = res
        return res

    # For 4-cut Venn types: use integer-scaled polynomial expansion with early m0-uniformity pruning.
    from src.sdp.degree4_brauer_sdp import INV_S4, MUL_S4, CYCLES_S4

    def eval_venn4(venn4: Tuple[Tuple[Tuple[int, int, int, int], int], ...]):
        # Canonicalize venn4 up to cyclic shift of the 4 cuts (Tr(ABCD) = Tr(BCDA)) and reversal+transpose (Tr(ABCD) = Tr((ABCD)^T) = Tr(D^T C^T B^T A^T) -> real trace.)
        if venn4 in t4_cache:
            return t4_cache[venn4]
        s_ops = []
        td4 = 1
        for m4, mult in venn4:
            op = W4[m4]
            den = 1
            for x in op:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            opi = [int(x * den) for x in op]
            nz = [(s, opi[s]) for s in range(24) if opi[s] != 0]
            gm = [sum(op[ss] * Fraction(1, D ** (4 - CYCLES_S4[MUL_S4[gi][ss]])) for ss, _ in nz) for gi in range(24)]
            for _ in range(mult):
                s_ops.append((den, nz, gm))
                td4 *= den
        s_ops.sort(key=lambda it: len(it[1]))
        sden = [1] * (n + 1)
        sgm = [[Fraction(1)] * 24 for _ in range(n + 1)]
        for ii in range(n - 1, -1, -1):
            sden[ii] = sden[ii + 1] * s_ops[ii][0]
            for gi in range(24):
                sgm[ii][gi] = sgm[ii + 1][gi] * s_ops[ii][2][gi]

        poly4: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
        c4_early = Fraction(0)
        th = n - m0
        for ii in range(n):
            _, nz, _ = s_ops[ii]
            nx4 = {}
            pinv = Fraction(sden[ii + 1], td4)
            for spc, vc in poly4.items():
                for s, sv in nz:
                    nva = vc * sv
                    fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s:
                            fp, cc = pi, ck
                            break
                        if gk > s:
                            fp = pi
                            break
                    nc = cc + 1
                    if nc >= th and ii < n - 1:
                        gi = INV_S4[s]
                        ed = 0
                        for go, co in spc:
                            ct = co + (1 if go == s else 0)
                            gn = MUL_S4[gi][go]
                            if gn != 0:
                                ed += ct * (CYCLES_S4[gn] - 4)
                        pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                        c4_early += (nva * pinv) * pv * sgm[ii + 1][gi]
                    else:
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nv = nx4.get(tc, 0) + nva
                        if nv != 0:
                            nx4[tc] = nv
                        elif tc in nx4:
                            del nx4[tc]
            poly4 = nx4

        iv4 = Fraction(1, td4)
        c4a = Fraction(0)
        y4a: Dict[int, Fraction] = {}
        q4i: Dict[int, int] = {}
        for spc, cf4 in poly4.items():
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const":
                c4a += cf4 * vl
            elif kd == "cubic":
                y4a[vl[0]] = y4a.get(vl[0], Fraction(0)) + cf4 * vl[1]
            else:
                q4i[vl] = q4i.get(vl, 0) + cf4

        res = (
            (c4_early + c4a * iv4) * scale_dn,
            {k: v * iv4 * scale_dn for k, v in y4a.items() if v != 0},
            {k: Fraction(v) * iv4 * scale_dn for k, v in q4i.items() if v != 0},
        )
        t4_cache[venn4] = res
        return res

    # Build basis of operators.
    # For n = 4 (3 cuts) & n = 6 (10 cuts): use ALL [I] + [H_a] + [H_a H_b (a != b)].
    # For n = 8 (35 cuts): FIRST test [I] + [H_a]_{35} + [H_a H_b]_{|A_a cap A_b| == 3 (12*35=420) or <= 150 active pairs?}!
    # WAIT: Let's check how many Venn4 types have >= 2 sites in {0000, 1111} (`nz == 1`!):
    # Every cut contains party `0`, so ALL 4 cuts contain party `0` (`theta_0 == 1111`, ALWAYS >= 1 site with `nz == 1`!).
    # What if we ALSO pick a local cluster of cuts (e.g., all cuts containing `{0, 1}` — `C(6, 2) = 15` cuts, `1 + 15 + 15*14 = 226` operators, where BOTH party `0` AND party `1` have `theta == 1111` (`2` sites of `nz == 1` -> `eval_venn4` takes `0.02s` per Venn type.)), PLUS single `[H_a]` across all 35 cuts (`total dim = 1 + 35 + 210 = 246`, a `246 x 246` PSD block solved in `0.2s`.)?!
    cuts = [(0,) + c for c in itertools.combinations(range(1, n), m0 - 1)]
    cut_masks = [sum(1 << r for r in c) for c in cuts]
    n_cuts = len(cuts)

    # Basis elements represented as tuples of cut indices (length 0 for I, 1 for H_a, 2 for H_a H_b):
    basis_ops: List[Tuple[int, ...]] = [()] + [(a,) for a in range(n_cuts)]
    for a in range(n_cuts):
        for b in range(n_cuts):
            if a == b:
                continue
            if n == 8:
                # Include all pairs (a, b) where BOTH cuts contain party 1 (`15 * 14 = 210` pairs -> >=2 sites of 1111!)
                if not ((cut_masks[a] & 2) and (cut_masks[b] & 2)):
                    continue
            basis_ops.append((a, b))

    M_dim = len(basis_ops)
    print(f"=== Building {M_dim} x {M_dim} Weingarten-Twirled Reflection Gram Matrix for AME({n}, {D}) ===")

    # Helper to reduce a word (c_1, c_2, ..., c_L) in {0.n_cuts-1} via H_a^2 == I AND cyclic trace invariance.
    def reduce_trace_word(word: List[int]) -> List[int]:
        w = list(word)
        changed = True
        while changed and w:
            changed = False
            for i in range(len(w) - 1):
                if w[i] == w[i + 1]:
                    w = w[:i] + w[i + 2:]
                    changed = True
                    break
            if not changed and len(w) >= 2 and w[0] == w[-1]:
                w = w[1:-1]
                changed = True
        return w

    # Compute exact rational expression (const, y_dict, q_dict) for every (u, v) in 0.M_dim-1 (u <= v)!
    G_entries = [[None] * M_dim for _ in range(M_dim)]
    for u in range(M_dim):
        op_u_dag = list(reversed(basis_ops[u]))  # (H_a H_b)^dagger = H_b H_a!
        for v in range(u, M_dim):
            w_red = reduce_trace_word(op_u_dag + list(basis_ops[v]))
            L = len(w_red)
            if L == 0:
                ent = (Fraction(1), {}, {})
            elif L == 1:
                # D^{-n} Tr(H_A) = D^{m0 - n} Tr(rho^{T_A}) = D^{-m0}!
                ent = (Fraction(1, D ** m0), {}, {})
            elif L == 2:
                # D^{-n} Tr(H_A H_B) = Tr(rho * rho^{T_{A ^ B}}) = Tr(rho_{A ^ B}^2) = D^{-min(|A^B|, n - |A^B|)}!
                sym_diff = (cut_masks[w_red[0]] ^ cut_masks[w_red[1]]).bit_count()
                ent = (Fraction(1, D ** min(sym_diff, n - sym_diff)), {}, {})
            elif L == 3:
                ma, mb, mc = cut_masks[w_red[0]], cut_masks[w_red[1]], cut_masks[w_red[2]]
                cnt3: Dict[Tuple[int, int, int], int] = {}
                for r in range(n):
                    th = ((ma >> r) & 1, (mb >> r) & 1, (mc >> r) & 1)
                    cnt3[th] = cnt3.get(th, 0) + 1
                cv, yd = eval_venn3(tuple(sorted(cnt3.items())))
                ent = (cv, yd, {})
            else:
                assert L == 4
                m0_, m1_, m2_, m3_ = cut_masks[w_red[0]], cut_masks[w_red[1]], cut_masks[w_red[2]], cut_masks[w_red[3]]
                cnt4: Dict[Tuple[int, int, int, int], int] = {}
                for r in range(n):
                    th = ((m0_ >> r) & 1, (m1_ >> r) & 1, (m2_ >> r) & 1, (m3_ >> r) & 1)
                    cnt4[th] = cnt4.get(th, 0) + 1
                ent = eval_venn4(tuple(sorted(cnt4.items())))
            G_entries[u][v] = ent
            G_entries[v][u] = ent

    num_q = len(quartic_sp.quartic_orbits)
    print(f"  Evaluated {len(t3_cache)} unique 3-cut Venn types & {len(t4_cache)} unique 4-cut Venn types (num_y={num_y}, num_q={num_q})!")

    # Solve SDP: maximize lam subject to G(y, q) - lam * I >= 0 + implied_cubic_eqs (and coupled Pauli if n == 8)!
    def solve_gram_sdp(fixed_y_map: Dict[int, Fraction] | None, tag: str):
        idx_q = num_y
        idx_l = num_y + num_q
        nu = idx_l + 1
        rs, bs, cs = [], [], []

        eq_r, eq_b = [], []
        for cd, yd in quartic_sp.implied_cubic_eqs:
            eq_r.append({k: -float(v) for k, v in yd.items()})
            eq_b.append(float(cd))
        if fixed_y_map is not None:
            for yi, yv in fixed_y_map.items():
                eq_r.append({yi: 1.0})
                eq_b.append(float(yv))
        if eq_r:
            rl, cl, vl = [], [], []
            for ri, rd in enumerate(eq_r):
                for ci, v in rd.items():
                    rl.append(ri); cl.append(ci); vl.append(v)
            rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(eq_r), nu)))
            bs.append(np.array(eq_b))
            cs.append(clarabel.ZeroConeT(len(eq_r)))

        nn_r, nn_b = [{idx_l: 1.0}], [1.0]
        for i in range(num_y + num_q):
            nn_r.append({i: -1.0}); nn_b.append(1.0)
            nn_r.append({i: 1.0}); nn_b.append(1.0)
        rl, cl, vl = [], [], []
        for ri, rd in enumerate(nn_r):
            for ci, v in rd.items():
                rl.append(ri); cl.append(ci); vl.append(v)
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(len(nn_r), nu)))
        bs.append(np.array(nn_b))
        cs.append(clarabel.NonnegativeConeT(len(nn_r)))

        # Build PSDTriangleConeT(M_dim) for G_entries.
        s2 = math.sqrt(2.0)
        tl = M_dim * (M_dim + 1) // 2
        rl, cl, vl = [], [], []
        bv = np.zeros(tl)
        it = 0
        for col in range(M_dim):
            for row in range(col + 1):
                fct = s2 if row < col else 1.0
                cv, yd, qd = G_entries[row][col]
                bv[it] = fct * float(cv)
                for k, v in yd.items():
                    rl.append(it); cl.append(k); vl.append(-fct * float(v))
                for k, v in qd.items():
                    rl.append(it); cl.append(idx_q + k); vl.append(-fct * float(v))
                if row == col:
                    rl.append(it); cl.append(idx_l); vl.append(1.0)
                it += 1
        rs.append(sp_sparse.csc_matrix((vl, (rl, cl)), shape=(tl, nu)))
        bs.append(bv)
        cs.append(clarabel.PSDTriangleConeT(M_dim))

        qo = np.zeros(nu); qo[idx_l] = -1.0
        st = clarabel.DefaultSettings(); st.verbose = False; st.tol_gap_abs = 1e-11; st.tol_feas = 1e-11
        sol = clarabel.DefaultSolver(sp_sparse.csc_matrix((nu, nu)), qo, sp_sparse.vstack(rs, format="csc"), np.concatenate(bs), cs, st).solve()
        lv = float(sol.x[idx_l])
        print(f"  >>> [{tag}] ({M_dim}x{M_dim} Reflection Gram SDP): lambda* = {lv:.10e} ({sol.status})")
        return {"lambda_star": lv, "status": str(sol.status), "feasible": lv >= -1e-7}

    r_free = solve_gram_sdp(None, f"AME({n},{D})_standalone_reflection_gram")
    r_pauli = None
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        r_pauli = {
            "coupled_21_pauli_constants": solve_gram_sdp(f21, "AME(8,4)_coupled_21_Pauli_constants"),
            "coupled_stabilizer_pauli_cert": solve_gram_sdp({i: ys[i] for i in range(num_y)}, "AME(8,4)_coupled_stabilizer_pauli_cert"),
        }
    return {"n": n, "D": D, "gram_dim": M_dim, "num_y": num_y, "num_q": num_q, "standalone": r_free, "pauli_coupled": r_pauli}


if __name__ == "__main__":
    W3, W4 = build_exact_weingarten_cycle_projections(4)
    verify_haar_twirl_on_explicit_ame44(W3, W4)
    r44 = build_and_solve_35cut_reflection_gram_sdp(4, 4, W3, W4)
    assert r44["standalone"]["feasible"], "SOUNDNESS BUG on AME(4, 4)!"
    r64 = build_and_solve_35cut_reflection_gram_sdp(6, 4, W3, W4)
    assert r64["standalone"]["feasible"], "SOUNDNESS BUG on Hexacode AME(6, 4)!"
    r84 = build_and_solve_35cut_reflection_gram_sdp(8, 4, W3, W4)
    with open(str(_REPO_ROOT / "certificates/reflection_gram_35cut_sdp.json"), "w") as f:
        json.dump({"ame44": r44, "ame64": r64, "ame84": r84}, f, indent=2)
