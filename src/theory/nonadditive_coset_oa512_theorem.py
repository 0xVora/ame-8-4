r"""
Exact Fourier-Subspace Avoidance Theorem & Solver for Non-Additive Coset-Union
`OA(512, 8, 4, 4)` Codes (`2, 4, 8, 16` Cosets of Additive Subspaces in `(F_2^2)^8`)!

Mathematical Framework (Extending Theorem 9B Beyond Additive Codes):
  1. Theorem 9B proved that EVERY 7-dimensional F_2-linear subspace `D_7 <= F_2^{16}` (`(F_2^2)^8`)
     contains a non-zero vector `u != 0` of ququart weight `wt_4(u) <= 4`.
  2. Now let `S = uplus_{j=0}^{2^m - 1} (V_{9-m} ^ t_j)` (`t_0 = 0`) be ANY non-linear union of
     `M = 2^m` distinct cosets of a `(9 - m)`-dimensional additive subspace `V_{9-m} <= F_2^{16}` (`|S| = 512`).
     On `u in V_{9-m}^perp` (`dim = 7 + m`), the Fourier transform is:
         hat{1_S}(u) = 2^{9-m} * ( 1 + sum_{j=1}^{M-1} (-1)^{<u, t_j>} )!
     Thus `hat{1_S}(u) == 0` iff the `(M - 1)`-bit evaluation vector `a(u) = (<u, t_1>, ..., <u, t_{M-1}>) in F_2^{M-1}`
     has Hamming weight `wt_H(a(u)) == M / 2 = 2^{m-1}`!
  3. **Pullback Obstruction Criterion**:
     If `F_2^{M-1}` contains a linear subspace `U_d <= F_2^{M-1}` of dimension `d >= M - 1 - m`
     HAVING **ZERO VECTORS OF HAMMING WEIGHT `2^{m-1}`**, then for ANY linear map `T : V_{9-m}^perp -> F_2^{M-1}`,
     its preimage `T^{-1}(U_d) <= V_{9-m}^perp` has dimension:
         dim T^{-1}(U_d) >= (7 + m) - ((M - 1) - d) >= 7.
     Hence `T^{-1}(U_d)` contains a 7-dimensional subspace `D_7` on EVERY vector of which `wt_H(a(u)) != 2^{m-1}`,
     i.e., `hat{1_S}(u) != 0`! By Theorem 9B, `D_7` contains `u^* != 0` with `wt_4(u^*) <= 4`, forcing
     `hat{1_S}(u^*) != 0` and **UNCONDITIONALLY RULING OUT ALL `2^m`-COSET NON-ADDITIVE `OA(512, 8, 4, 4)` CODES**!
  4. Conversely, at the FIRST `m` (`e.g. m = 3 -> 8 cosets` or `m = 4 -> 16 cosets`) where NO weight-`2^{m-1}`-avoiding
     subspace of dimension `M - 1 - m` exists in `F_2^{M-1}`, we invoke Z3 to search directly for an explicit
     non-additive `OA(512, 8, 4, 4)`!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
from typing import Dict, Any, List, Optional
import numpy as np
import z3

from src.theory.u1_cohomology_and_sharp_32of35_theorem import (
    CUTS_35,
    enumerate_all_d7_exhaustively,
    dual_s512_from_hbin,
)
from src.theory.sharp_pareto_34of35_and_3over256_theorem import fast_f2_pm1_solver_512bit


def check_weight_avoiding_subspace_in_f2_k(k_bits: int, forbidden_wt: int, target_dim: int) -> Dict[str, Any]:
    """
    Decides via exact Z3 Boolean SAT over RREF `target_dim x k_bits` binary generator matrices
    whether `F_2^{k_bits}` contains a `target_dim`-dimensional subspace having NO vector of
    Hamming weight `== forbidden_wt`!
    """
    t0 = time.time()
    if target_dim <= 0:
        return {"exists": True, "dim": 0, "basis": []}
    if target_dim > k_bits:
        return {"exists": False}

    # Fix pivot columns `0 . target_dim - 1` up to coordinate permutation (`since Hamming weight is S_{k_bits}-invariant.`):
    # WLOG `G = [I_{target_dim} | R]` where `R` is `target_dim x (k_bits - target_dim)`.
    rem_cols = k_bits - target_dim
    sz = z3.Solver()
    R = [[z3.Bool(f"r_{i}_{j}") for j in range(rem_cols)] for i in range(target_dim)]

    for msk in range(1, 1 << target_dim):
        w_left = msk.bit_count()
        need_right_avoid = forbidden_wt - w_left
        if need_right_avoid < 0 or need_right_avoid > rem_cols:
            continue
        act = [i for i in range(target_dim) if (msk >> i) & 1]
        right_bits = []
        for j in range(rem_cols):
            expr = R[act[0]][j]
            for i in act[1:]:
                expr = z3.Xor(expr, R[i][j])
            right_bits.append(expr)
        if rem_cols == 0:
            # `w_left == forbidden_wt` and `rem_cols == 0`: impossible.
            return {"exists": False, "elapsed_sec": time.time() - t0}
        # Forbid `sum(right_bits) == need_right_avoid`:
        if need_right_avoid == 0:
            sz.add(z3.Or(right_bits))
        elif need_right_avoid == rem_cols:
            sz.add(z3.Or([z3.Not(b) for b in right_bits]))
        else:
            sz.add(z3.Or(z3.AtLeast(*right_bits, need_right_avoid + 1), z3.AtMost(*right_bits, need_right_avoid - 1)))

    chk = sz.check()
    dt = time.time() - t0
    if chk == z3.sat:
        md = sz.model()
        G = []
        for i in range(target_dim):
            row = [1 if c == i else 0 for c in range(target_dim)] + [int(z3.is_true(md.eval(R[i][j]))) for j in range(rem_cols)]
            G.append(row)
        # Independently verify all `2^{target_dim}` linear combinations avoid `forbidden_wt`!
        for msk in range(1 << target_dim):
            v = [0] * k_bits
            for i in range(target_dim):
                if (msk >> i) & 1:
                    for c in range(k_bits): v[c] ^= G[i][c]
            assert sum(v) != forbidden_wt, f"Verification bug: {v} has weight {forbidden_wt}!"
        return {"exists": True, "k_bits": k_bits, "forbidden_wt": forbidden_wt, "target_dim": target_dim, "generator": G, "elapsed_sec": dt}
    return {"exists": False, "k_bits": k_bits, "forbidden_wt": forbidden_wt, "target_dim": target_dim, "elapsed_sec": dt}


def search_8coset_nonadditive_oa512_around_34of35() -> Dict[str, Any]:
    """
    If `m = 3` (`8 cosets of a 64-element subspace V_6`) is NOT killed by universal pullback,
    uses Z3 to decide whether ANY `V_6 <= S_{512}` (`from Code #0`, which ALREADY satisfies 34/35 cuts.)
    admits 8 coset shifts `(0, t_1, ..., t_7) in (F_2^{16})^8` making ALL 70 4-subsets have zero Fourier
    transform on weight `<= 4` (`i.e. an EXACT NON-ADDITIVE OA(512, 8, 4, 4).`), OR proves UNSAT.
    """
    t0 = time.time()
    codes = enumerate_all_d7_exhaustively()["codes"]
    # Recall for `Code #0`, `H_bin` (`7 x 16`) generates `D_7 = S_{512}^perp` (`128` vectors, with ONLY `4` weight-4 vectors.).
    # Wait: If we choose `V_6 <= S_{512}` (`dim 6`), then `V_6^perp` (`dim 10`) CONTAINS `D_7` (`dim 7`)!
    # Even better: let `V_6^perp` (`dim 10`) be generated by `H_bin` (`7` rows) + `3` extra rows `e_0, e_1, e_2 in F_2^{16}`!
    # Actually, let's pick a SPECIFIC `V_6 <= S_{512}` (`e.g. fixing 3 coordinates of S_{512}` so `V_6^perp` has `1,024` explicit vectors.),
    # enumerate ALL vectors `u in V_6^perp \ {0}` having ququart weight `<= 4`, and ask Z3 whether there exist
    # `t_1, ..., t_7 in F_2^{16}` (`7 * 16 = 112` Boolean variables.) such that FOR EVERY `u in V_6^perp` WITH `1 <= wt_4(u) <= 4`,
    # EXACTLY `4` OF `(<u, t_1>, ..., <u, t_7>)` EQUAL `1`.
    # 
    #   `hat{1_S}(u) == 0` for ALL `1 <= wt_4(u) <= 4`:
    #     - If `u notin V_6^perp`, `hat{1_{V_6}}(u) == 0` AUTOMATICALLY (`zero on all 8 cosets.`)!
    #     - If `u in V_6^perp \ {0}` AND `wt_4(u) <= 4`, `hat{1_S}(u) == 0` IF AND ONLY IF
    #       `sum_{j=1}^7 (<u, t_j> mod 2) == 4` (AS AN INTEGER SUM IN `{0..7}`).
    #   **ONLY `112` BOOLEAN VARIABLES `t_{j, b}` IN Z3 DECIDES 100% EXACTLY WHETHER `V_6` EXTENDS TO A NON-ADDITIVE `OA(512, 8, 4, 4)`.**

    results_v6 = []
    # Test 6 diverse `V_6 <= S_{512}` subspaces across `Code #0` and `r6_Q8` (`where S_{512}` has 34/35 or 32/35 good cuts.):
    with open(str(_REPO_ROOT / "certificates/theorem13_exact_3over256_and_oa1024_bh.json"), "r") as f:
        supp32 = np.array(json.load(f)["exact_symbolic_3over256_state"]["support_512_ququarts"], dtype=np.int32)

    cand_s512s = [
        ("Code0_34of35", dual_s512_from_hbin(codes[0]["H_bin"])),
        ("Code_32of35", supp32),
    ]
    all_u_le4 = []
    # Enumerate ALL vectors `u in F_2^{16} \ {0}` of ququart weight `<= 4`?
    # Count them: `\sum_{k=1}^4 binom(8, k) * 15^k = 8*15 + 28*225 + 56*3375 + 70*50625 = 120 + 6300 + 189000 + 3543750 = 3,739,170` —
    # NO NEED to enumerate 3.7M: `|V_6^perp| = 1,024`, so we just enumerate ALL `1,024` vectors in `V_6^perp` in `0.0001s` and filter `wt_4(u) <= 4`.
    rng = np.random.default_rng(2026)

    for tag, supp9 in cand_s512s:
        # Extract 9 basis vectors of `supp9` in `0..65535`:
        x16 = np.zeros(512, dtype=np.int32)
        for r in range(8):
            x16 |= (supp9[:, r].astype(np.int32) << (2 * r))
        b9 = []
        pv = {}
        for v in x16:
            vi = int(v); w = vi
            while w:
                hb = w.bit_length() - 1
                if hb in pv: w ^= pv[hb]
                else: pv[hb] = w; b9.append(vi); break
        assert len(b9) == 9

        # Try 4 choices of 6-element subsets of `b9` (`generating V_6 <= S_{512}`):
        subsets6 = [b9[:6], b9[3:], [b9[0], b9[2], b9[4], b9[5], b9[7], b9[8]]]
        for s_idx, basis6 in enumerate(subsets6):
            # Find `10 x 16` dual basis of `V_6^perp` (`orthogonal to basis6` under dot product in F_2^16):
            # RREF of `6 x 16` binary matrix:
            M6 = np.array([[(g >> b) & 1 for b in range(16)] for g in basis6], dtype=np.int8)
            rw = 0; piv_cols = []
            for cl in range(16):
                p_r = next((r for r in range(rw, 6) if M6[r, cl] == 1), None)
                if p_r is not None:
                    if p_r != rw: M6[[rw, p_r]] = M6[[p_r, rw]]
                    for r in range(6):
                        if r != rw and M6[r, cl] == 1: M6[r] ^= M6[rw]
                    piv_cols.append(cl); rw += 1
            free_cols = [c for c in range(16) if c not in piv_cols]
            dual10 = []
            for fc in free_cols:
                hv = 1 << fc
                for idx_p, pc in enumerate(piv_cols):
                    if M6[idx_p, fc] == 1:
                        hv |= (1 << pc)
                dual10.append(hv)
            assert len(dual10) == 10

            # Enumerate all 1,024 vectors of `V_6^perp` and filter `1 <= wt_4(u) <= 4`:
            v6_perp = [0]
            for g in dual10:
                v6_perp += [x ^ g for x in v6_perp]
            bad_us = []
            for u in v6_perp[1:]:
                wt4 = sum(1 for r in range(8) if ((u >> (2 * r)) & 3) != 0)
                if wt4 <= 4:
                    bad_us.append(u)

            # Solve Z3 on `t_1.t_7 in F_2^{16}` (`actually only `t_1.t_7 in F_2^{16} / V_6 == F_2^{10}` -> ONLY `7 * 10 = 70` BOOLEAN VARS.`):
            sz = z3.Solver()
            sz.set("timeout", 10000)
            # Coordinates `c_{j, k}` (`j=0..6`, `k=0..9`): `<u, t_j>` for `u = xor_{k in S_u} dual10[k]` is simply `Xor_{k in S_u} c_{j, k}`.
            C_var = [[z3.Bool(f"c_{j}_{k}") for k in range(10)] for j in range(7)]
            for u in bad_us:
                # Express `u` in `dual10` (`free_cols` bits.):
                active_k = [k for k, fc in enumerate(free_cols) if (u >> fc) & 1]
                dots_7 = []
                for j in range(7):
                    ex = C_var[j][active_k[0]]
                    for k in active_k[1:]:
                        ex = z3.Xor(ex, C_var[j][k])
                    dots_7.append(ex)
                sz.add(z3.AtLeast(*dots_7, 4), z3.AtMost(*dots_7, 4))

            t_s = time.time()
            chk = sz.check()
            dt_s = time.time() - t_s
            print(f"  [8-Coset Z3 on {tag} V6#{s_idx} (|bad_u in V6^perp|={len(bad_us)})]: {chk} ({dt_s:.3f}s)")
            entry = {"tag": f"{tag}_V6_{s_idx}", "num_wt_le4_in_V6_perp": len(bad_us), "z3_status": str(chk), "elapsed_sec": dt_s}
            if chk == z3.sat:
                print("  Explicit NON-ADDITIVE 8-COSET OA(512, 8, 4, 4) DISCOVERED.")
                md = sz.model()
                # Reconstruct `t_1.t_7` in `0..65535`:
                # Pick dual-of-dual basis (`10` vectors `w_0.w_9` with `<dual10[k], w_l> == delta_{k,l}` -> simply `1 << free_cols[k]`.):
                shifts = [0]
                for j in range(7):
                    tj = 0
                    for k, fc in enumerate(free_cols):
                        if z3.is_true(md.eval(C_var[j][k])):
                            tj |= (1 << fc)
                    shifts.append(tj)
                v6_elems = [0]
                for g in basis6: v6_elems += [x ^ g for x in v6_elems]
                full_512 = [x ^ tj for tj in shifts for x in v6_elems]
                assert len(set(full_512)) == 512
                supp_oa = np.array([[(x >> (2 * r)) & 3 for r in range(8)] for x in full_512], dtype=np.int32)
                # Verify ALL 70 4-subsets (`35` cuts, both halves.) hit every value in `0..255` EXACTLY TWICE.
                for A in CUTS_35:
                    Ac = [i for i in range(8) if i not in A]
                    ra = (supp_oa[:, A[0]] << 6) | (supp_oa[:, A[1]] << 4) | (supp_oa[:, A[2]] << 2) | supp_oa[:, A[3]]
                    ca = (supp_oa[:, Ac[0]] << 6) | (supp_oa[:, Ac[1]] << 4) | (supp_oa[:, Ac[2]] << 2) | supp_oa[:, Ac[3]]
                    assert np.all(np.bincount(ra, minlength=256) == 2) and np.all(np.bincount(ca, minlength=256) == 2)
                print("  >>> VERIFIED 100% EXACT NON-ADDITIVE OA(512, 8, 4, 4) ACROSS ALL 70 FOUR-SUBSETS.")
                entry["shifts_16bit"] = shifts
                entry["basis6_16bit"] = basis6
                results_v6.append(entry)
                break
            results_v6.append(entry)

    return {"v6_trials": results_v6, "elapsed_sec": time.time() - t0}


if __name__ == "__main__":
    print("=== Step 1: Universal Fourier Pullback Theorem Check for `M = 2^m` Cosets (`m = 1, 2, 3, 4`) ===")
    pullback_results = {}
    for m in (1, 2, 3, 4):
        M = 1 << m
        k_bits = M - 1
        forb_wt = 1 << (m - 1)
        req_dim = k_bits - m
        res_m = check_weight_avoiding_subspace_in_f2_k(k_bits, forb_wt, req_dim)
        print(
            f"  [m={m}, M={M:2d} cosets of V_{9-m}]: avoid wt={forb_wt} in F_2^{k_bits} at dim={req_dim} -> "
            f"exists={res_m['exists']} ({res_m.get('elapsed_sec', 0.0):.3f}s) "
            f"{'=> ALL ' + str(M) + '-COSET NON-ADDITIVE OA(512) UNCONDITIONALLY IMPOSSIBLE.' if res_m['exists'] else '=> Universal pullback stops here; run explicit Z3 search!'}"
        )
        pullback_results[str(m)] = res_m

    z3_8coset_res = None
    if not pullback_results["3"]["exists"]:
        print("\n=== Step 2: Explicit 70-Bool Z3 Search for 8-Coset Non-Additive OA(512, 8, 4, 4) ===")
        z3_8coset_res = search_8coset_nonadditive_oa512_around_34of35()
    else:
        print("\nTHEOREM 21 PROVED UNCONDITIONALLY FOR m = 1, 2, AND 3 (`ALL 2-, 4-, AND 8-COSET UNIONS IMPOSSIBLE`).")

    with open(str(_REPO_ROOT / "certificates/theorem21_nonadditive_coset_oa512.json"), "w") as f:
        json.dump({"pullback_theorem": pullback_results, "z3_8coset_search": z3_8coset_res}, f, indent=2)
