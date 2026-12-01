"""
Exact rational/polynomial computation of Shor-Laflamme quantum weight enumerators A_j, B_j
and Rains / Huber-Gühne-Siewert shadow enumerators S_j for hypothetical AME(8, D) = ((8, 1, 5))_D
pure states across general local dimension D.

Key Reference:
- E. M. Rains, IEEE Trans. Inf. Theory 44, 1388 (1998) & 45, 2361 (1999).
- F. Huber, O. Gühne, J. Siewert, Phys. Rev. Lett. 120, 030501 (2017) [arXiv:1708.06298]:
  For ANY local dimension D >= 2, the shadow enumerator polynomial is related to A(x, y) by:
      S(x, y) = A( ((D - 1)*x + (D + 1)*y) / D,  (y - x) / D ),
  equivalently S_j(rho) = D^{-n} * coeff of x^{n-j} y^j in sum_{i=0}^n A_i ((D-1)x + (D+1)y)^{n-i} (y - x)^i,
  which equals (up to positive factor D^j or D^{-n+...}) sum_{|T|=j} sum_{T' subseteq [n]} (-1)^{|T' cap T^c|} Tr(rho_{T'}^2) >= 0.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import json
import sympy as sp


def krawtchouk(j: int, i: int, n: int, q_minus_1: sp.Expr) -> sp.Expr:
    """K_j(i; n, q) = sum_{a=0}^j (-1)^a (q-1)^{j-a} C(i, a) C(n-i, j-a), where q = D^2."""
    total = sp.Integer(0)
    for a in range(j + 1):
        if a <= i and (j - a) <= (n - i):
            total += ((-1) ** a) * (q_minus_1 ** (j - a)) * sp.binomial(i, a) * sp.binomial(n - i, j - a)
    return sp.expand(total)


def compute_ame_enumerators(n: int = 8) -> dict:
    D = sp.Symbol("D", integer=True, positive=True)
    x, y = sp.symbols("x y")
    q_m1 = D**2 - 1

    # 1. Exact Shor-Laflamme weight enumerator A_j(D) via binomial inversion from marginal purities
    A = []
    for j in range(n + 1):
        val = sp.Integer(0)
        for k in range(j + 1):
            purity_scaled = D ** (k - min(k, n - k))
            val += ((-1) ** (j - k)) * sp.binomial(n - k, j - k) * sp.binomial(n, k) * purity_scaled
        A.append(sp.factor(sp.expand(val)))

    # 2. Verify Quantum MacWilliams Identity B_j(D) == A_j(D) (self-duality of K=1 pure state)
    for j in range(n + 1):
        b_val = sum(krawtchouk(j, i, n, q_m1) * A[i] for i in range(n + 1)) / (D**n)
        assert sp.simplify(b_val - A[j]) == 0, f"MacWilliams mismatch at j={j}"

    # 3. Exact General-D Shadow Enumerator S_j(D) via Huber-Gühne-Siewert polynomial transform:
    #    S(x, y) = A( ((D-1)x + (D+1)y)/D, (y - x)/D )  (simultaneous substitution.)
    u_sub, v_sub = sp.symbols("u_sub v_sub")
    A_poly = sum(A[i] * (u_sub ** (n - i)) * (v_sub**i) for i in range(n + 1))
    S_poly = sp.expand(
        A_poly.subs(
            {
                u_sub: ((D - 1) * x + (D + 1) * y) / D,
                v_sub: (y - x) / D,
            }
        )
    )
    S_poly_xy = sp.Poly(S_poly, x, y)
    S = [sp.factor(sp.simplify(S_poly_xy.coeff_monomial((n - j, j)))) for j in range(n + 1)]

    # 4. Cross-verify S_j(D) directly against Rains' operator-sum definition:
    #    R_j = (1 / D^n) * sum_{|T|=j} D^n * sum_{T' subseteq [n]} (-1)^{|T' \ T|} ...
    #    Specifically, on 1 site:
    #      2 P_- = I - SWAP -> Tr((I - SWAP)(rho x rho)) = 1 - Tr(rho^2) = ((D-1)A_0 - A_1)/D
    #      2 P_+ = I + SWAP -> Tr((I + SWAP)(rho x rho)) = 1 + Tr(rho^2) = ((D+1)A_0 + A_1)/D
    #    Hence S_j(rho) = sum_{|T|=j} Tr( (bigotimes_{r in T} 2 P_+^{(r)} otimes bigotimes_{r notin T} 2 P_-^{(r)}) (rho otimes rho) ) >= 0
    for j in range(n + 1):
        # Sum over k = |T'| from 0.n of Tr(rho_{T'}^2) = D^{-min(k, n-k)}:
        # For fixed |T|=j, sum_{T' subseteq [n]} (-1)^{|T' cap T^c|} Tr(rho_{T'}^2):
        s_direct = sp.Integer(0)
        for k in range(n + 1):
            # Choose a = |T' cap T|, b = |T' cap T^c| with a + b = k
            term_k = sp.Integer(0)
            for a in range(max(0, k - (n - j)), min(j, k) + 1):
                b = k - a
                term_k += ((-1) ** b) * sp.binomial(j, a) * sp.binomial(n - j, b)
            s_direct += term_k * (D ** (-min(k, n - k)))
        s_direct_total = sp.binomial(n, j) * s_direct
        assert sp.simplify(S[j] - s_direct_total) == 0, f"Direct shadow mismatch at j={j}: {S[j]} vs {s_direct_total}"

    evals = {}
    for d_val in range(2, 9):
        a_num = [int(expr.subs(D, d_val)) for expr in A]
        s_rat = [sp.Rational(expr.subs(D, d_val)) for expr in S]
        evals[d_val] = {
            "A": a_num,
            "S_exact": [str(v) for v in s_rat],
            "S_scaled_D4": [int(v * (d_val**4)) for v in s_rat],
            "sum_A": sum(a_num),
            "D_pow_n": d_val**n,
            "all_A_nonneg": all(v >= 0 for v in a_num),
            "all_S_nonneg": all(v >= 0 for v in s_rat),
        }

    return {
        "n": n,
        "A_symbolic": [str(expr) for expr in A],
        "S_symbolic": [str(expr) for expr in S],
        "evaluations": evals,
    }


if __name__ == "__main__":
    res = compute_ame_enumerators(8)
    print("=== Exact Weight Enumerator A_j(D) for AME(8, D) ===")
    for j, expr in enumerate(res["A_symbolic"]):
        print(f"  A_{j}(D) = {expr}")
    print("\n=== Exact Huber-Gühne-Siewert / Rains Shadow Enumerator S_j(D) for AME(8, D) ===")
    for j, expr in enumerate(res["S_symbolic"]):
        print(f"  S_{j}(D) = {expr}")
    print("\n=== Evaluations for D = 2..8 ===")
    for d_val, info in res["evaluations"].items():
        print(f"  D={d_val}: A = {info['A']}")
        print(f"       D^4 * S = {info['S_scaled_D4']}  | LP+Shadow Feasible: {info['all_A_nonneg'] and info['all_S_nonneg']}")
    with open(str(_REPO_ROOT / "certificates/rains_enumerators_ame8D.json"), "w") as f:
        json.dump(res, f, indent=2)
