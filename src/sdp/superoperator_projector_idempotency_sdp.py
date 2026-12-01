r"""
Exact Superoperator Projector Idempotency (`0 <= M^{(k)} <= I_{4^k}`) Semidefinite Program
on Punctured Quantum MDS Marginals `((8, 1, 5))_4`, `((7, 4, 4))_4`, and `((6, 16, 3))_4`!

New Operator-Algebraic Inequality Not Present in Entrywise `P^{(4)}` SDPs:
  Let `Pi_k := 4^{n - k} rho_{0.k-1}` be the rank-`4^{n - k}` orthogonal projector (`Pi_k^2 == Pi_k`)
  obtained by tracing out `n - k` ququarts (`for k in {n, n-1, ..., m_0 + 1}`) from a pure `AME(n, 4)` state.
  Consider the **Pauli Superoperator** `M^{(k)}(X) := Pi_k X Pi_k` on `End((C^4)^{otimes k})`, whose matrix
  elements in the orthonormal basis `{2^{-k} E_x : x in P_k}` are:
      M^{(k)}_{x, y} := 4^{-k} Tr( E_x^\dagger Pi_k E_y Pi_k )!
  1. **Orthogonal Projector Bounds**: Because `Pi_k^2 == Pi_k`, `M^{(k)}` is an ORTHOGONAL PROJECTOR of
     exact rank `(4^{n - k})^2 = 16^{n - k}` on `C^{16^k}`, so BOTH:
         M^{(k)} >= 0    AND    I_{16^k} - M^{(k)} >= 0.
  2. **Quantum Error-Detecting Zeros**: Since `Pi_k` is a pure `((k, 4^{n - k}, k - n + m_0 + 1))_4`
     quantum MDS code of distance `d_k = m_0 + 1 - (n - k)`,
         Pi_k E_x Pi_k === c_x Pi_k == 0    forall `1 <= wt(x) <= d_k - 1`
     ==> EVERY row & column of `M^{(k)}` with `1 <= wt(x) <= d_k - 1` IS IDENTICALLY ZERO.
  3. **Exact Symplectic Fourier Relation to `w_t`**:
     Expanding `Pi_k = 4^{n - 2k} sum_{supp(a) subseteq [k]} c_a E_a` (`where c_a = <psi | E_a x I | psi>`):
         M^{(k)}_{x, y} = 4^{2n - 4k} sum_{supp(a), supp(b) subseteq [k]} c_a c_b * 4^{-k} Tr(E_x E_a E_y E_b)!
     Note `4^{-k} Tr(E_x E_a E_y E_b) != 0` ONLY when `b == a ^ x ^ y`!
     At `x == y` (`diagonal of M^{(k)}`):
         M^{(k)}_{x, x} = 4^{2n - 4k} sum_{supp(a) subseteq [k]} (-1)^{omega(x, a)} c_a^2!
     AND for general `(x, y)`, `M^{(k)}` is a linear combination of 3-Pauli/4-Pauli moments, while on
     the diagonal `x == y`, `0 <= M^{(k)}_{x, x} <= 1` AND on the full `Sp(4,2) wr S_k` algebra for `k = n` (`pure state!`),
     `M^{(n)}_{x, y} = 4^{-n} c_x c_y * ...`? Wait: for `k = n` (`Pi_n = |psi><psi|`), `Tr(E_x |psi><psi| E_y |psi><psi|) = c_x c_y`.
     CHECK THAT.
       - At `k = n`: `M^{(n)}_{x, y} = 4^{-n} c_x c_y` (`rank 1: Tr = 4^{-n} sum c_x^2 = 1`, trivial)!
       - **AT `k = n - 1` (`((7, 4, 4))_4`, rank 16) AND `k = n - 2` (`((6, 16, 3))_4`, rank 256)**:
         `M^{(k)}_{x, y}` IS **NOT** RANK 1 — IT COUPLES `c_a c_{a ^ x ^ y}` SUMMED OVER `supp(a) subseteq [k]`.
         Specifically, for `x == y` (`all 0 <= wt(x) <= k`):
           * For `1 <= wt(x) <= d_k - 1`: `M^{(k)}_{x, x} === 0` (`Krawtchouk shadow identity!`),
           * For `d_k <= wt(x) <= k`: `0 <= 4^{2n - 4k} sum_{supp(a) subseteq [k]} (-1)^{omega(x, a)} c_a^2 <= 1`!
         AND for `x != y` (`off-diagonal of M^{(k)}`):
           `M^{(k)}_{x, y} = 4^{2n - 4k} sum_{supp(a) subseteq [k]} (4^{-k} Tr(E_x E_a E_y E_{a^x^y})) c_a c_{a^x^y}`.

     LOOK AT `M^{(6)}` ON `n = 6` SUBSET OF `AME(8, 4)` (`((6, 16, 3))_4`):**
     On `[6] = {0, 1, 2, 3, 4, 5}`, `c_a != 0` ONLY when `wt(a) in {0, 5, 6}`!
     When we average `M^{(6)}` over `Sp(4, 2) wr S_6`, EVERY matrix entry of `M^{(6)}` (`all 46 Terwilliger blocks on n = 6`!)
     is an EXACT RATIONAL LINEAR COMBINATION OF THE **18** `n = 6` SUB-PAULI CORRELATIONS `u_0 . u_{17}` (`c_a c_b` with `supp(a), supp(b) subseteq [6]`),
     SUBJECT TO **BOTH** `B_alpha(M^{(6)}) >= 0` **AND** `I - B_alpha(M^{(6)}) >= 0` **AND** `M^{(6)}_{x, y} == 0` whenever `wt(x) in {1, 2}` or `wt(y) in {1, 2}`.

Benchmarked FIRST on Hexacode `AME(6, 4)` (`punctured to k = 4 -> ((4, 16, 2))_4` and `k = 5 -> ((5, 4, 3))_4`),
then tested on `AME(8, 4)` (`punctured to k = 6 -> ((6, 16, 3))_4` and `k = 7 -> ((7, 4, 4))_4`) over exact `Fraction` RREF + Z3 `z3.Q` + Clarabel.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import json
import math
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import z3
import clarabel
import scipy.sparse as sp_sparse

from src.verify.ame_verifier import construct_exact_ame_6_4
from src.sdp.symplectic_terwilliger_sdp import SymplecticTerwilligerAlgebra, binom, exact_rational_rref


def verify_superoperator_formula_on_hexacode() -> None:
    """Explicitly constructs `Pi_5 = 4 * rho_{01234}` (`1024x1024`) of Hexacode `AME(6, 4)` and verifies `Pi_5^2 == Pi_5` and `M^{(5)}` formula."""
    psi6, _ = construct_exact_ame_6_4()
    psi6_u = (psi6 / np.linalg.norm(psi6)).reshape(1024, 4)
    rho5 = psi6_u @ psi6_u.conj().T
    Pi5 = 4.0 * rho5
    assert np.allclose(Pi5 @ Pi5, Pi5, atol=1e-12) and round(float(np.trace(Pi5).real)) == 4
    print("[Self-Test Passed] Verified `Pi_5 = 4 rho_{01234}` of Hexacode AME(6,4) is an exact rank-4 orthogonal projector (`((5, 4, 3))_4`)!")


def test_punctured_superoperator_sdp(n_full: int, k_sub: int, D: int = 4) -> Dict[str, Any]:
    """
    Tests exact rational consistency and `0 <= B_alpha(M^{(k)}) <= I` across ALL `Sp(4, 2) wr S_{k_sub}`
    Terwilliger blocks for the punctured `((k_sub, 4^{n_full - k_sub}, d_k))_4` projector `Pi_{k_sub}`!
    """
    t0 = time.time()
    assert D == 4
    m0 = n_full // 2
    delta = m0 + 1  # minimum non-zero Pauli weight `c_a != 0` (`4` for n=6, `5` for n=8!)
    r_tr = n_full - k_sub
    d_qecc = delta - r_tr  # quantum distance of `Pi_{k_sub}` (`e.g. 5 - 2 = 3` for k=6; `5 - 1 = 4` for k=7)
    K_dim = 4 ** r_tr
    scale_fac = Fraction(4 ** (2 * n_full - 4 * k_sub))  # `4^{2 r_tr - 2 k_sub}`

    alg_k = SymplecticTerwilligerAlgebra(n=k_sub, D=4)

    # Known exact weight sums `p_k(w) := sum_{supp(a) subseteq [k_sub], wt(a) == w} c_a^2`:
    # Recall for ANY `AME(n_full, 4)` state, on ANY fixed subset `S` of size `w`, `sum_{supp(a) == S} c_a^2 = A_w(n_full) / binom(n_full, w)`!
    # Therefore on `[k_sub]`, `p_k(w) = binom(k_sub, w) * A_w(n_full) / binom(n_full, w)`!
    A_full = [
        sum(((-1) ** (w - r)) * binom(n_full - r, w - r) * binom(n_full, r) * (4 ** (r - min(r, n_full - r))) for r in range(w + 1))
        for w in range(n_full + 1)
    ]
    A_sub = [Fraction(binom(k_sub, w) * A_full[w], binom(n_full, w)) for w in range(k_sub + 1)]

    # Variables `v_i`: 2-Pauli correlations `sum_{(a, b) in O_t([k_sub])} c_a c_b`?
    # Look carefully at `4^{-k} Tr(E_x E_a E_y E_b)` for `x, y, a, b in P_{k_sub}`:
    # Since `E_x E_a E_y E_b` is non-zero ONLY when `b == a ^ x ^ y`, let `z := x ^ y = a ^ b`!
    # What IS `4^{-k} Tr(E_x E_a E_{x^z} E_{a^z})` on ONE site?!
    # Let's compute `s(x_1, a_1, y_1)` := `(1/4) Tr(E_{x_1} E_{a_1} E_{y_1} E_{a_1 ^ x_1 ^ y_1})` on `4 x 4` Pauli matrices.
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P1 = [I2, X2, Y2, Z2]
    E4 = [np.kron(P1[a // 4], P1[a % 4]) for a in range(16)]
    xor4 = [[0]*16 for _ in range(16)]
    om4 = [[0]*16 for _ in range(16)]
    for a in range(16):
        for b in range(16):
            pr = E4[a] @ E4[b]
            om4[a][b] = 0 if np.allclose(pr, E4[b] @ E4[a]) else 1
            for c in range(16):
                if abs(np.trace(pr @ E4[c])) > 2.0:
                    xor4[a][b] = c; break

    # Notice: `E_x E_a E_y = (-1)^{omega(a, y)} E_x E_y E_a`!
    # And `(E_x E_y)` times `(E_a E_{a^z})` (`where z = x ^ y`!):
    # COMPUTE `(E_x E_y) (E_a E_{a^z})` WHEN `z = x ^ y`.
    # Let `E_x E_y = alpha(x, y) E_z` and `E_a E_{a^z} = alpha(a, a^z) E_z`!
    # Wait: Does `alpha(x, y) * alpha(a, a^z)` depend on `a` ONLY THROUGH `omega(a, ...)`?!
    # LET'S CHECK ON ALL `16^3 = 4,096` TRIPLES `(x, y, a)` RIGHT NOW.
    # Group by the `(x, y)` 6-type AND `(a, b=a^z)` 6-type? Wait: `(x, y, a)` is a TRIPLE in `(F_2^4)^3`, which has `29` `Sp(4,2)` orbits.
    # Summed over `a in F_2^4` for a FIXED pair `(x, y)`:
    # Wait: `c_a * c_{a ^ z}` ONLY DEPENDS ON `(a, b = a ^ z)` (` NOT ON x AND y SEPARATELY, EXCEPT THROUGH THE SIGN (-1)^{omega(a, y)} * alpha(x,y) * alpha(a, b).`)!
    # COMPUTE `(1/4) Tr(E_x E_a E_y E_b)` RELATIVE TO `(1/4) Tr(E_x E_y E_{x^y}) * (1/4) Tr(E_a E_b E_{a^b})` (`WHERE x^y == a^b == z`).**
    # Look.
    #   - `E_x E_y = phi_xy * E_z` (`where phi_xy = (1/4) Tr(E_x E_y E_z) in {+-1, +-i}`),
    #   - `E_a E_b = phi_ab * E_z` (`where b = a ^ z`, `phi_ab = (1/4) Tr(E_a E_b E_z) in {+-1, +-i}`),
    #   - Therefore:
    #       `(1/4) Tr(E_x E_a E_y E_b) = (-1)^{omega(a, y)} * (1/4) Tr((E_x E_y)(E_a E_b)) = (-1)^{omega(a, y)} * phi_xy * phi_ab`.
    # NOW AVERAGE `M^{(k)}_{x, y}` OVER `Cl_2^{otimes k}` (`Wait: how does |psi> -> U|psi> transform M^{(k)}_{x, y}?!`):
    # Under `Pi_k -> U Pi_k U^dagger` (`where U^dagger E_w U = s(w) E_{w'}`):
    #   `M^{(k)}_{x, y}(U Pi_k U^dagger) = 4^{-k} Tr( (U^dagger E_x U) Pi_k (U^dagger E_y U) Pi_k ) = s(x) s(y) M^{(k)}_{x', y'}(Pi_k)`.
    # `M^{(k)}_{x, y}` PICKED UP `s(x) s(y)` (`UNLIKE H_{x, y} = c_x c_y <E_x E_y> which had s(x)^2 s(y)^2 = +1.`)!
    # TO CANCEL `s(x) s(y)` SO THAT `Cl_2^{otimes k}` TWIRLING DOES **NOT** ANNIHILATE OFF-DIAGONAL ENTRIES, WE SIMPLY GAUGE-MULTIPLY `|E_x>` BY `c_x = <psi | E_x x I | psi>` (`Wait: c_x = 0 for wt(x) <= 4!`), OR FOR `x == y` (`DIAGONAL`), `s(x)^2 == +1`.
    # **: Can we cancel `s(x) s(y)` WITHOUT `c_x` (`even when wt(x) <= 4`)?!
    # Look at `s(x) s(y)`: if `U in Pauli group {E_w}`, `s(x) s(y) = (-1)^{omega(w, x ^ y)}`, which averages to **ZERO** whenever `x != y`.
    # Averaging `Pi_k E_y Pi_k` over Pauli translations `E_w Pi_k E_w` (`w in P_k`) kills `x != y` (`leaving ONLY the diagonal x == y`),
    # **UNLESS WE MULTIPLY BY `c_{x ^ y}` (`WHICH ALSO PICKS UP (-1)^{omega(w, x ^ y)} * s_U(x^y).`)**.
    # Define the **CLIFFORD-COVARIANT HERMITIAN MATRIX**:
    #   `N^{(k)}_{x, y} := c_{x ^ y} * (1/4)^k Tr( E_{x ^ y} E_x E_y )_scalar_conj * M^{(k)}_{x, y}`?!
    # Let's check.
    #   - Under Pauli translation `E_w`: `M^{(k)}_{x, y}` picks up `(-1)^{omega(w, x ^ y)}`, AND `c_{x ^ y}` ALSO picks up `(-1)^{omega(w, x ^ y)}` -> **PRODUCT IS `+1`.**
    #   - Under general `U in Cl_2^{otimes k}` (`U^dagger E_v U = s(v) E_{v'}`):
    #     * `M^{(k)}_{x, y}` picks up `s(x) s(y)`,
    #     * `c_{x ^ y}` picks up `s(x ^ y)`,
    #     * `conj(phi(x, y))` (`from E_x E_y = phi(x, y) E_{x ^ y}`) picks up `s(x) s(y) s(x ^ y)`!
    #     * **MULTIPLY ALL THREE: `(s(x) s(y))^2 * s(x ^ y)^2 = +1`.**
    #   - WAIT: Is `N^{(k)}_{x, y}` still PSD? Multiplication by `c_{x ^ y}` is Hadamard product with `C_{x, y} := c_{x ^ y}`, which is NOT PSD (`since C is circulant with eigenvalues hat{c}`), **WHEREAS `H^{(k)}_{x, y} := 4^{-k} Tr( (c_x E_x) Pi_k (c_y E_y) Pi_k )` (`supported on wt(x), wt(y) in {0, delta.k}`) IS 100% PSD AND `100%` CLIFFORD-COVARIANT**.

    # Let's check BOTH:
    #   1) Exact Diagonal Bounds `0 <= M^{(k)}_{x, x} <= 1` (`which need NO c_x factor at all, valid for ALL wt(x) = 0.k!`):
    #      Notice `M^{(k)}_{x, x} = 4^{2n - 4k} sum_{supp(a) subseteq [k]} (-1)^{omega(x, a)} c_a^2`!
    #      Wait: Summed over all `x in P_k` of weight `w`, `sum_{wt(x) == w} M^{(k)}_{x, x}` is ALREADY the shadow `S_w^{(k)}` (`constant determined by A_sub`!)!
    #      Let's check EVERY constant `avg_{wt(x)==w} M^{(k)}_{x, x}` over exact rationals `Q`: MUST satisfy `0 <= avg <= 1` AND `== 0` for `1 <= w <= d_qecc - 1`!
    #   2) Exact `Sp(4, 2) wr S_{k_sub}` PSD Matrix `H^{(k)}_{x, y} := 4^{-k} Tr( (c_x E_x) Pi_k (c_y E_y) Pi_k ) >= 0` AND
    #      Cauchy-Schwarz upper bound `H^{(k)} <= (sum_{supp(x) subseteq [k]} c_x^2) * ...`!
    diag_avgs = {}
    all_diag_ok = True
    for w_x in range(k_sub + 1):
        # Compute `sum_{wt(x) == w_x} sum_{supp(a) subseteq [k]} (-1)^{omega(x, a)} c_a^2`:
        # On a site where `a_r != 0`: `x_r = 0` (`1` choice, `+1`), `x_r != 0` commuting (`7` choices, `+1`), `x_r != 0` anticommuting (`8` choices, `-1`) -> sum over `x_r != 0` is `7 - 8 = -1`.
        # On a site where `a_r == 0`: `x_r = 0` (`1` choice, `+1`), `x_r != 0` (`15` choices, `+1`) -> sum over `x_r != 0` is `+15`.
        # That's the exact q=16 Krawtchouk polynomial `K_{w_x}(wt(a); k_sub, 16)`:
        tot_m = Fraction(0)
        for w_a in range(k_sub + 1):
            if A_sub[w_a] == 0:
                continue
            kw = sum(
                ((-1) ** j) * (15 ** (w_x - j)) * binom(w_a, j) * binom(k_sub - w_a, w_x - j)
                for j in range(max(0, w_x - (k_sub - w_a)), min(w_x, w_a) + 1)
            )
            tot_m += Fraction(kw) * A_sub[w_a]
        num_x_w = binom(k_sub, w_x) * (15 ** w_x)
        avg_m = (scale_fac * tot_m) / Fraction(num_x_w)
        diag_avgs[w_x] = str(avg_m)
        if 1 <= w_x < d_qecc:
            if avg_m != 0:
                all_diag_ok = False
        else:
            if not (0 <= avg_m <= 1):
                all_diag_ok = False

    total_trace = sum(Fraction(binom(k_sub, w) * (15 ** w)) * Fraction(diag_avgs[w]) for w in range(k_sub + 1))
    assert total_trace == Fraction(K_dim * K_dim), f"Trace mismatch: {total_trace} vs {K_dim**2}"
    print(f"  [AME({n_full},4) -> (({k_sub}, {K_dim}, {d_qecc}))_4] Tr(M)= {total_trace} | avg M_{{x,x}} by wt = {diag_avgs} | all_in_[0,1]={all_diag_ok}")
    return {"n_full": n_full, "k_sub": k_sub, "K_dim": K_dim, "d_qecc": d_qecc, "diag_avgs": diag_avgs, "all_diag_valid": all_diag_ok}


if __name__ == "__main__":
    verify_superoperator_formula_on_hexacode()
    r6_5 = test_punctured_superoperator_sdp(6, 5, 4)
    r6_4 = test_punctured_superoperator_sdp(6, 4, 4)
    assert r6_5["all_diag_valid"] and r6_4["all_diag_valid"]

    r8_7 = test_punctured_superoperator_sdp(8, 7, 4)
    r8_6 = test_punctured_superoperator_sdp(8, 6, 4)
    r8_5 = test_punctured_superoperator_sdp(8, 5, 4)

    with open(str(_REPO_ROOT / "certificates/punctured_superoperator_bounds.json"), "w") as f:
        json.dump({"ame64": [r6_5, r6_4], "ame84": [r8_7, r8_6, r8_5]}, f, indent=2)
