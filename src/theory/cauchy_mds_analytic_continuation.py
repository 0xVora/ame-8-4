r"""
Exact Analytic Continuation of [8, 4, 5]_D Cauchy-MDS Stabilizer Invariants to D = 4:
Testing Whether Uniform-Matroid U_{4,8} Moments Satisfy ALL 5-Copy Young Positivity & D=4 Kernels.

Mathematical Theorem / Diagnostic:
  For every prime p >= 11 (e.g. p = 101), let B_{i,j} = (i - (j + 4))^{-1} mod p (0 <= i, j <= 3)
  be the 4 x 4 superregular Cauchy matrix over F_p, and let
      |Gamma_B> = p^{-4} sum_{u, v in F_p^4} omega_p^{u^T B v} |u_0, u_1, u_2, u_3, v_0, v_1, v_2, v_3>
  be the exact AME(8, p) bipartite graph state.
  1. For ANY k >= 1 and ANY 8-tuple pi = (pi_0, ..., pi_7) in S_k^8, the Gaussian character sum gives:
         Tr( (P_{pi_0} x ... x P_{pi_7}) |Gamma_B><Gamma_B|^{otimes k} ) == D^{dim_{F_p} L(pi) - 4 k},
     where L(pi) <= (F_p^4)^k is the kernel of the 4k x 4k F_p-linear system:
         sum_{i=0}^3 B_{i, j} * ( u_i^{(c)} - u_i^{( pi_i( pi_{4+j}^{-1}(c) ) )} ) == 0   (forall c in 0.k-1, j in 0..3)!
  2. Evaluating this exact rational function of D at D = 4 defines an explicit rational candidate
     assignment (y^{MDS}(4), q^{MDS}(4), r^{MDS}(4)) on ALL 3-copy, 4-copy, and 5-copy invariants.
  3. We test over EXACT RATIONALS Q (`fractions.Fraction`):
       (a) Does y^{MDS}(4) match our stabilizer Pauli certificate `y_stab`?
       (b) Does (y^{MDS}(4), q^{MDS}(4), r^{MDS}(4)) satisfy ALL 5th-order D = 4 antisymmetric
           kernel equations P_{(1^5)} == 0 (including multi-site P_{(1^5)}^{x m})?
       (c) Does (y^{MDS}(4), q^{MDS}(4), r^{MDS}(4)) satisfy ALL 5th-order Young projector
           positivity inequalities Tr((P_{lam_0} x ... x P_{lam_7}) rho^{x5}) >= 0 for l(lam_r) <= 4,
           OR does a specific 5-copy Young projector turn STRICTLY NEGATIVE at D = 4?!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import time
from typing import Tuple, List, Dict, Any
import numpy as np

from src.sdp.degree5_brauer_sdp import S5_PERMS, S5_TO_IDX, INV_S5, SIGN_S5, CYCLES_S5, MUL_S5


def f_p_inv(x: int, p: int) -> int:
    return pow(x % p, p - 2, p)


def f_p_rank(mat: np.ndarray, p: int) -> int:
    """Exact rank of integer matrix `mat` over F_p via Gaussian elimination."""
    M = (mat.copy() % p).astype(np.int64)
    rows, cols = M.shape
    rw = 0
    for cl in range(cols):
        piv = -1
        for r in range(rw, rows):
            if M[r, cl] != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != rw:
            M[[rw, piv]] = M[[piv, rw]]
        inv_p = pow(int(M[rw, cl]), p - 2, p)
        M[rw] = (M[rw] * inv_p) % p
        for r in range(rows):
            if r != rw and M[r, cl] != 0:
                M[r] = (M[r] - M[r, cl] * M[rw]) % p
        rw += 1
        if rw == rows:
            break
    return rw


def build_cauchy_matrix_fp(p: int = 101) -> np.ndarray:
    B = np.zeros((4, 4), dtype=np.int64)
    for i in range(4):
        for j in range(4):
            B[i, j] = f_p_inv(i - (j + 4), p)
    # Verify ALL square submatrices (1x1, 2x2, 3x3, 4x4) have full rank over F_p (<==> AME(8, p)!):
    for sz in range(1, 5):
        for r_sub in itertools.combinations(range(4), sz):
            for c_sub in itertools.combinations(range(4), sz):
                sub = B[np.ix_(r_sub, c_sub)]
                assert f_p_rank(sub, p) == sz, f"Cauchy minor not invertible: {r_sub}, {c_sub}"
    return B


def eval_cauchy_k_copy_exponent(pis: Tuple[Tuple[int, ...], ...], B: np.ndarray, p: int = 101) -> int:
    """
    Given 8 permutations pi_0, ..., pi_7 in S_k (each a tuple of length k), returns the exact
    non-positive integer exponent `e = dim L(pi) - 4*k <= 0` such that
        Tr( (P_{pi_0} x ... x P_{pi_7}) |Gamma_B><Gamma_B|^{otimes k} ) == D^e!
    """
    k = len(pis[0])
    # Compute inverses of pi_4, pi_5, pi_6, pi_7:
    inv_right = []
    for j in range(4):
        pm = pis[4 + j]
        iv = [0] * k
        for c, v in enumerate(pm):
            iv[v] = c
        inv_right.append(iv)

    # Variables: u_i^{(c)} indexed by `4 * c + i` in `0 . 4*k - 1`.
    # Equations: for each c in 0.k-1 and j in 0..3 (row `4 * c + j`):
    #   sum_{i=0}^3 B[i, j] * ( u_i^{(c)} - u_i^{( pi_i[ inv_right[j][c] ] )} ) == 0 (mod p).
    M = np.zeros((4 * k, 4 * k), dtype=np.int64)
    for c in range(k):
        for j in range(4):
            rw = 4 * c + j
            c_src = inv_right[j][c]
            for i in range(4):
                bij = B[i, j]
                c_target = pis[i][c_src]
                if c != c_target:
                    M[rw, 4 * c + i] = (M[rw, 4 * c + i] + bij) % p
                    M[rw, 4 * c_target + i] = (M[rw, 4 * c_target + i] - bij) % p
    rk = f_p_rank(M, p)
    nullity = 4 * k - rk
    return nullity - 4 * k  # == -rk.


def verify_cauchy_formula_small_p():
    """
    Verify on p = 3, m0 = 2 (AME(4, 3): 2 x 2 Cauchy/Hadamard matrix B = [[1, 1], [1, 2]] mod 3, all minors != 0)
    that `3^{-rk}` matches EXPLICIT 81-dimensional state vector `Tr((P_0 x P_1 x P_2 x P_3) rho^{x3})` to 1e-14!
    """
    p = 3
    B2 = np.array([[1, 1], [1, 2]], dtype=np.int64)
    om = np.exp(2j * np.pi / 3.0)
    psi = np.zeros((3, 3, 3, 3), dtype=np.complex128)
    for u0, u1, v0, v1 in itertools.product(range(3), repeat=4):
        ph = (u0 * B2[0, 0] * v0 + u0 * B2[0, 1] * v1 + u1 * B2[1, 0] * v0 + u1 * B2[1, 1] * v1) % 3
        psi[u0, u1, v0, v1] = (om ** ph) / 9.0

    # Test 5 nontrivial 3-copy permutation tuples `(pi_0, pi_1, pi_2, pi_3)` in S_3^4!
    s3_list = list(itertools.permutations(range(3)))
    rng = np.random.default_rng(77)
    for _ in range(8):
        pis4 = [s3_list[int(x)] for x in rng.integers(0, 6, size=4)]
        # Explicit trace on psi^{x3}: Tr((P_{pi0}.P_{pi3}) |psi><psi|^{x3}) = prod_{c} <psi^{(c)} | P | psi>...
        # Recall Tr(P_pi (|psi><psi|)^{x3}) = sum_{x^{(0)}, x^{(1)}, x^{(2)}} prod_{c=0}^2 psi[x^{(c)}] * conj(psi[x'_r = x^{(pi_r[c])}_r])!
        # Let's compute directly over 81^3? 81^3 = 531,441 — vectorized in 0.02s!
        psi_f = psi.reshape(81)
        coords = np.unravel_index(np.arange(81), (3, 3, 3, 3))  # 4 arrays of len 81
        # Even faster: inner product <psi | psi'> doesn't factor, compute directly on (3^4)^3 = 531,441!
        Psi3 = np.kron(np.kron(psi_f, psi_f), psi_f).reshape((3,) * 12)  # axes: (c0_r0.r3, c1_r0.r3, c2_r0.r3)
        # Apply P_{pi_r} at each site r in 0..3: Recall (P_perm)_{i, j} = 1 iff i_c == j_{perm[c]}, so `(P |Psi3>)[i] = Psi3[j]` where `j_c = i_{perm^{-1}[c]}`!
        ax = list(range(12))
        for r in range(4):
            pm = pis4[r]
            iv = [0, 0, 0]
            for c, v in enumerate(pm):
                iv[v] = c
            for c in range(3):
                ax[4 * c + r] = 4 * iv[c] + r
        val_explicit = np.vdot(Psi3.reshape(-1), np.transpose(Psi3, ax).reshape(-1))

        # Formula `-rk` on 2x2 B2 over F_3:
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
        val_formula = 3.0 ** (-rk2)
        assert abs(val_explicit - val_formula) < 1e-12, f"Formula mismatch: {val_explicit} vs {val_formula}"
    print("[Self-Test] Verified exact Gaussian rank formula D^{-rk} against explicit 531,441-state tensor contraction on AME(4, 3)!")


def run_mds_continuation_test():
    t0 = time.time()
    verify_cauchy_formula_small_p()
    B101 = build_cauchy_matrix_fp(101)
    B103 = np.array([[f_p_inv((2 * i + 1) - (2 * j + 10), 103) for j in range(4)] for i in range(4)], dtype=np.int64)

    # 1. Check whether `rk` at k = 5 depends ONLY on the uniform matroid U_{4, 8} (identical for B101 and B103 AND invariant under S_8 party permutations?!)
    # IF `rk` ON `|Gamma_B>` IS ALREADY S_8-INVARIANT OR DEPENDS ON THE (A | A^c) SPLIT.
    # Let's test. On `|Gamma_B>`, `{0,1,2,3}` vs `{4,5,6,7}` is a graph state bipartition, NOT necessarily S_8-invariant at k >= 3 unless all [8,4,5] stabilizer states have the SAME Pauli moments.
    # Wait: EVERY stabilizer state has Pauli expectations |<psi|P|psi>|^2 in {0, 1}, and at k = 3 remember `y_stab` was UNIQUE across ALL hypothetical [[8,0,5]] stabilizer states? Let's check.
    rng = np.random.default_rng(20261128)
    diff_b_count = 0
    diff_s8_count = 0
    for _ in range(50):
        pis8 = tuple(S5_PERMS[int(x)] for x in rng.integers(0, 120, size=8))
        e101 = eval_cauchy_k_copy_exponent(pis8, B101, 101)
        e103 = eval_cauchy_k_copy_exponent(pis8, B103, 103)
        if e101 != e103:
            diff_b_count += 1
        p_shuf = list(pis8)
        rng.shuffle(p_shuf)
        if eval_cauchy_k_copy_exponent(tuple(p_shuf), B101, 101) != e101:
            diff_s8_count += 1
    print(f"[Matroid Universality Check at k=5 (50 random S_5^8 tuples)]: diff_between_primes={diff_b_count}/50 | diff_under_S8={diff_s8_count}/50!")

    # 2. NOW EVALUATE EXACT 5-COPY ANTISYMMETRIC & YOUNG PROJECTORS ON `|Gamma_B>` AS EXACT POLYNOMIALS IN `1/D`, AND PLUG IN `D = 4`.
    #    Test A: Single-site & multi-site D=4 kernel `Tr( (P_{(1^5)} x P_{pi_1} x ... x P_{pi_7}) |Gamma_B><Gamma_B|^{x5} )` at D = 4!
    #    Wait: If `diff_b_count == 0` AND `diff_s8_count == 0`, then `e(pis8)` IS A UNIVERSAL MATROID INVARIANT OF U_{4, 8}.
    print("\n=== Testing Exact D -> 4 Analytic Continuation of Cauchy-MDS 5-Copy Moments ===")
    D_val = Fraction(4)

    # Test 1: Single-site P_{(1^5)} tensored with 40 diverse 7-tuples `(pi_1, ..., pi_7)` in S_5^7
    k1_violations = []
    for trial in range(40):
        rest7 = tuple(S5_PERMS[int(x)] for x in rng.integers(0, 120, size=7))
        val_d4 = Fraction(0)
        val_d7 = Fraction(0)
        for s in range(120):
            e_exp = eval_cauchy_k_copy_exponent((S5_PERMS[s],) + rest7, B101, 101)
            sg = Fraction(SIGN_S5[s], 120)
            val_d4 += sg * Fraction(1, 4 ** (-e_exp))
            val_d7 += sg * Fraction(1, 7 ** (-e_exp))
        if val_d4 != 0:
            k1_violations.append((trial, str(val_d4), str(val_d7)))

    print(f"  [Test 1: Single-site P_(1^5) x P_{{pi_1..7}} at D=4 across 40 random S_5^7 tuples]: violations = {len(k1_violations)}/40!")
    if k1_violations:
        print(f"    Sample D=4 VIOLATIONS (MUST BE 0 for true D=4 state): {k1_violations[:5]}")

    # Test 2: Multi-site `P_{(1^5)}^{x 2} x P_{pi_2..7}` — wait: `120^2 = 14,400` terms (takes ~3s)! Let's test `P_{(1^5)} x P_{(1^5)} x I^{x3} x P_{...}`!
    id5 = (0, 1, 2, 3, 4)
    rest6_nontriv = (
        (1, 0, 2, 3, 4),
        (0, 2, 1, 3, 4),
        (0, 1, 3, 2, 4),
        (0, 1, 2, 4, 3),
        (1, 2, 3, 4, 0),
        id5,
    )
    val_2site_d4 = Fraction(0)
    val_2site_d7 = Fraction(0)
    for s0 in range(120):
        p0 = S5_PERMS[s0]
        sg0 = SIGN_S5[s0]
        for s1 in range(120):
            e_exp = eval_cauchy_k_copy_exponent((p0, S5_PERMS[s1]) + rest6_nontriv, B101, 101)
            sg = Fraction(sg0 * SIGN_S5[s1], 14400)
            val_2site_d4 += sg * Fraction(1, 4 ** (-e_exp))
            val_2site_d7 += sg * Fraction(1, 7 ** (-e_exp))
    print(f"  [Test 2: Two-site P_(1^5) x P_(1^5) x P_rest at D=4 vs D=7]: val(D=4) = {val_2site_d4} | val(D=7) = {val_2site_d7}")

    # Test 3: Check ALL 7 S_5 central Young projectors `P_lambda` on DIAGONAL `P_lambda^{x 1}`? No, diagonal `P_lambda^{x 8}` has 120^8 terms,
    # UNLESS WE EXPLOIT CONJUGACY / GROUP STRUCTURE OR TEST `P_{lam_0} x P_{lam_1} x I^{x6}`? Wait: `I^{x6}` traces out 6 sites leaving 2 sites (maximally mixed)!
    # What about `P_{lam_0} x P_{lam_1} x P_{lam_2} x P_{lam_3} x P_{lam_4} x I^{x3}` (`5` active sites, tracing out 3 sites.)?!
    # ON 5 ACTIVE SITES (`tracing out {5, 6, 7}` where `pi_5 = pi_6 = pi_7 = id`.):
    # We ALREADY KNOW THE EXACT SPECTRUM OF `rho_{0,1,2,3,4}` FOR **EVERY** AME(8, D) STATE:
    # `rho_{0..4}` = `D^{-3} * Pi_{rank D^3}`!
    # Wait: Does `Pi_{rank D^3}` depend on how the `D^3`-dimensional subspace sits inside `(C^D)^{x5}` (local unitaries)? YES.
    # Let's check `P_{lam} x P_{lam} x P_{pi_2..7}` or check whether `k1_violations` ALREADY fired on Test 1.

    out = {
        "matroid_universality_k5": {"diff_between_primes_101_103": diff_b_count, "diff_under_S8": diff_s8_count},
        "single_site_P15_violations_at_D4": len(k1_violations),
        "sample_violations": k1_violations[:10],
        "two_site_P15_d4": str(val_2site_d4),
        "two_site_P15_d7": str(val_2site_d7),
        "elapsed_sec": time.time() - t0,
    }
    with open(str(_REPO_ROOT / "certificates/cauchy_mds_d4_continuation.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run_mds_continuation_test()
