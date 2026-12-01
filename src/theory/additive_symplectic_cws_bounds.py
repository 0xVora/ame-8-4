r"""
Theorem 9: Exact Classification of Weight >= 5 Abelian Ququart Pauli Subgroups (Symplectic
Self-Orthogonal Additive (8, 2^r, >= 5)_4 Codes) and Universal Exclusion of Low-Codimension
Stabilizer Subspaces & General Multi-Word CWS Codes for AME(8, 4).

Mathematical Core:
  1. Suppose a pure AME(8, 4) state |psi> in (C^4)^{otimes 8} ~= (C^2)^{otimes 16} is stabilized
     by an abelian Pauli subgroup S <= P_16 of rank r (|S| = 2^r, so |psi> lies in a stabilizer
     code subspace V_S of dimension K = 2^{16 - r}, i.e. a [[16, 16 - r]]_2 code).
  2. Since P|psi> = |psi> => <psi|P|psi> = 1 for all P in S, whereas 4-uniformity forces
     <psi|P|psi> = 0 for every non-identity Pauli of ququart weight wt_4(P) <= 4, EVERY non-identity
     element of S MUST have ququart Hamming weight wt_4(P) >= 5!
  3. Modulo phases, S projects injectively onto an F_2-linear symplectically self-orthogonal
     subspace C <= (F_2^2)^8 ~= F_4^8 of F_2-dimension r and minimum F_4-weight >= 5:
       - Weight distribution A_0 = 1, A_1 = A_2 = A_3 = A_4 = 0, A_5, A_6, A_7, A_8 in Z_{>= 0},
         sum_{i=5}^8 A_i = 2^r - 1.
       - Symplectic MacWilliams dual weight distribution B_j = 2^{-r} sum_{i=0}^8 K_j(i; 8, 4) A_i
         satisfies B_j in Z_{>= 0} AND B_j >= A_j for all j = 0..8 (since C <= C^{perp_s})!
  4. Furthermore, for ANY generalized CWS state |psi> = sum_{m=1}^M c_m Z(w_m) |G> (with ARBITRARY
     complex amplitudes c_m in C, ARBITRARY non-group binary words w_1, ..., w_M in F_2^{16}, and
     ANY 16-qubit stabilizer base state |G>), shifting w_1 -> 0 by local Pauli Z(w_1)^dagger leaves
     |psi> fixed by S_common = { s in S_G : <s, w_m>_s = 0 for m = 2.M }, which is an abelian
     Pauli subgroup of rank r >= 16 - (M - 1) = 17 - M!
     Wait: Even better. Span{w'_2, ..., w'_M} has F_2-dimension d_W <= min(M - 1, 16), and if the
     words form an F_2-linear coset/group of size M = 2^k, then d_W = k, so r >= 16 - k!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import json
from typing import Dict, Any, List, Tuple
import z3


def krawtchouk_q4(j: int, i: int, n: int = 8) -> int:
    from math import comb
    s = 0
    for a in range(j + 1):
        if a <= i and (j - a) <= (n - i):
            term = (3 ** (j - a)) * comb(i, a) * comb(n - i, j - a)
            s += -term if (a & 1) else term
    return s


def check_macwilliams_integrality_z3(r: int, require_self_orthogonal: bool = True) -> Dict[str, Any]:
    s = z3.Solver()
    M = 1 << r
    A = [z3.IntVal(1)] + [z3.IntVal(0)] * 4 + [z3.Int(f"A_{i}") for i in range(5, 9)]
    for i in range(5, 9):
        s.add(A[i] >= 0)
    s.add(sum(A[5:]) == M - 1)

    B = [z3.Int(f"B_{j}") for j in range(9)]
    for j in range(9):
        rhs = sum(krawtchouk_q4(j, i, 8) * A[i] for i in range(9))
        s.add(M * B[j] == rhs)
        if require_self_orthogonal:
            s.add(B[j] >= A[j])
        else:
            s.add(B[j] >= 0)

    chk = s.check()
    if chk == z3.unsat:
        return {"r": r, "self_orthogonal": require_self_orthogonal, "macwilliams_feasible": False}
    m = s.model()
    return {
        "r": r,
        "self_orthogonal": require_self_orthogonal,
        "macwilliams_feasible": True,
        "sample_A": [int(m.eval(A[i]).as_long()) for i in range(9)],
        "sample_B": [int(m.eval(B[j]).as_long()) for j in range(9)],
    }


def check_explicit_symplectic_code_z3(r: int, require_isotropic: bool = True, timeout_ms: int = 60000) -> Dict[str, Any]:
    r"""
    Exact Z3 decision procedure for an F_2-linear (r x 16) generator matrix G over (F_2^2)^8
    with minimum ququart weight >= 5 (and optional symplectic self-orthogonality <G_a, G_b>_s == 0):
      Because wt_4(u G) >= 5 for ALL u in F_2^r \ {0}, the restriction of G to the first 4 ququarts
      (bit-columns 0..7) MUST have full F_2-rank r!
      Up to permuting ququarts {0,1,2,3} and applying local Sp(2,2) ~= S_3 on each ququart (which
      preserves BOTH wt_4 AND the symplectic form.), the RREF pivot bit-columns inside 0..7 can
      ONLY be:
        - r = 7: (0, 1, 2, 3, 4, 5, 6)  [1 non-pivot in ququart 3]
        - r = 6: (0, 1, 2, 3, 4, 5)     [both non-pivots in ququart 3]
                 OR (0, 1, 2, 3, 4, 6)  [1 non-pivot in ququart 2, 1 in ququart 3]
        - r = 5: (0, 1, 2, 3, 4)        [ququart 2 has 1 pivot, ququart 3 has 0 pivots]
                 OR (0, 1, 2, 4, 6)     [ququarts 1, 2, 3 each have 1 pivot]
      This eliminates the entire |GL(r, 2)| ~= 10^10 symmetry group with ZERO loss of generality.
    """
    if r == 7:
        pivot_patterns = [(0, 1, 2, 3, 4, 5, 6)]
    elif r == 6:
        pivot_patterns = [(0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 6)]
    elif r == 5:
        pivot_patterns = [(0, 1, 2, 3, 4), (0, 1, 2, 4, 6)]
    else:
        raise ValueError(f"Unsupported r={r}")

    for pivs in pivot_patterns:
        s = z3.Solver()
        s.set("timeout", timeout_ms)

        # Flat 16-bit rows b_var[rw][col] for col in 0..15 (st = col // 2, bt = col % 2)
        b_var = [[z3.Bool(f"b_{rw}_{col}") for col in range(16)] for rw in range(r)]

        # Enforce exact RREF on pivot columns `pivs`:
        piv_set = set(pivs)
        for rw_i, p_col in enumerate(pivs):
            for c_prev in range(p_col):
                if c_prev not in piv_set:
                    s.add(b_var[rw_i][c_prev] == False)
            for rw_j in range(r):
                s.add(b_var[rw_j][p_col] == (rw_j == rw_i))

        if require_isotropic:
            for a in range(r):
                for b in range(a + 1, r):
                    terms = []
                    for st in range(8):
                        terms.append(z3.And(b_var[a][2 * st], b_var[b][2 * st + 1]))
                        terms.append(z3.And(b_var[a][2 * st + 1], b_var[b][2 * st]))
                    acc = terms[0]
                    for t in terms[1:]:
                        acc = z3.Xor(acc, t)
                    s.add(acc == False)

        for mask in range(1, 1 << r):
            active = [rw for rw in range(r) if (mask >> rw) & 1]
            site_nz = []
            for st in range(8):
                x0 = b_var[active[0]][2 * st]
                x1 = b_var[active[0]][2 * st + 1]
                for rw in active[1:]:
                    x0 = z3.Xor(x0, b_var[rw][2 * st])
                    x1 = z3.Xor(x1, b_var[rw][2 * st + 1])
                site_nz.append(z3.Or(x0, x1))
            s.add(z3.AtLeast(*site_nz, 5))

        chk = s.check()
        if chk == z3.sat:
            m = s.model()
            mat = [
                [(int(z3.is_true(m.eval(b_var[rw][2 * st]))) << 1) | int(z3.is_true(m.eval(b_var[rw][2 * st + 1]))) for st in range(8)]
                for rw in range(r)
            ]
            wts = [0] * 9
            for mask in range(1 << r):
                cw = [0] * 8
                for rw in range(r):
                    if (mask >> rw) & 1:
                        for st in range(8):
                            cw[st] ^= mat[rw][st]
                w = sum(1 for x in cw if x != 0)
                wts[w] += 1
                if mask != 0:
                    assert w >= 5
            if require_isotropic:
                for a in range(r):
                    for b in range(a + 1, r):
                        ip = 0
                        for st in range(8):
                            xa0, xa1 = (mat[a][st] >> 1) & 1, mat[a][st] & 1
                            xb0, xb1 = (mat[b][st] >> 1) & 1, mat[b][st] & 1
                            ip ^= (xa0 & xb1) ^ (xa1 & xb0)
                        assert ip == 0
            return {"r": r, "isotropic": require_isotropic, "exists": True, "pivots": list(pivs), "generator_ququarts": mat, "weight_dist": wts}
        elif chk == z3.unknown:
            return {"r": r, "isotropic": require_isotropic, "exists": "unknown_timeout", "failed_pivots": list(pivs)}

    return {"r": r, "isotropic": require_isotropic, "exists": False}


def main():
    print("=== Step A: MacWilliams Integrality & Self-Orthogonality Bounds for (8, 2^r, >=5)_4 ===")
    mw_results = {}
    for r in range(8, 3, -1):
        res_gen = check_macwilliams_integrality_z3(r, require_self_orthogonal=False)
        res_iso = check_macwilliams_integrality_z3(r, require_self_orthogonal=True)
        mw_results[r] = {"general_additive": res_gen, "symplectic_self_orthogonal": res_iso}
        print(f"  r={r} (|S|={1<<r:3d}, dim V_S={1<<(16-r):4d}): general_MW={res_gen['macwilliams_feasible']} | isotropic_MW={res_iso['macwilliams_feasible']}")
        if res_iso["macwilliams_feasible"]:
            print(f"      sample isotropic A = {res_iso['sample_A']}, B = {res_iso['sample_B']}")

    print("\n=== Step B: Exact Z3 Existence / Non-Existence of Symplectic Isotropic (8, 2^r, >=5)_4 Codes ===")
    z3_results = {}
    for r in (7, 6, 5):
        res_iso = check_explicit_symplectic_code_z3(r, require_isotropic=True, timeout_ms=45000)
        res_gen = check_explicit_symplectic_code_z3(r, require_isotropic=False, timeout_ms=45000)
        z3_results[r] = {"isotropic": res_iso, "general_additive": res_gen}
        print(f"  r={r}: isotropic_exists={res_iso['exists']} | general_additive_exists={res_gen['exists']}")
        if res_iso["exists"] is True:
            print(f"      Explicit isotropic (8, 2^{r}, >=5)_4 generator = {res_iso['generator_ququarts']}, A = {res_iso['weight_dist']}")
            break

    out = {"macwilliams_z3": mw_results, "explicit_code_z3": z3_results}
    with open(str(_REPO_ROOT / "certificates/theorem9_symplectic_cws_bounds.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
