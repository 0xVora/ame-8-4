r"""
4,000x-Accelerated Block-Unitary Constructive & Obstruction Search Inside Additive
OA(512, 8, 4, 4) [128 blocks of 2x2] and OA(1024, 8, 4, 4) [64 blocks of 4x4] Subspaces.

Mathematical Discovery:
  1. Let C_perp <= (F_2^2)^8 be an F_2-linear additive (8, 2^r, >= 5)_4 code (r in {6, 7}).
     Its dual C = (C_perp)^perp <= (F_2^2)^8 has size |C| = 2^{16 - r} (1,024 for r=6, 512 for r=7)
     and is an EXACT strength-4 Orthogonal Array OA(2^{16-r}, 8, 4, 4) of index lambda = 2^{8 - r}
     (lambda = 4 for r = 6; lambda = 2 for r = 7)!
  2. For EVERY SINGLE ONE of the 35 bipartitions A | A^c (|A| = 4), ANY pure state
         |psi> = sum_{c in C} alpha_c |c>   (ONLY 1,024 or 512 complex amplitudes.)
     has its 256 x 256 matricization M_A(psi) AUTOMATICALLY PERMUTATION-EQUIVALENT TO A
     DIRECT SUM OF:
       - SIXTY-FOUR 4 x 4 BLOCKS (for r = 6, OA(1024, 8, 4, 4)), OR
       - ONE HUNDRED TWENTY-EIGHT 2 x 2 BLOCKS (for r = 7, OA(512, 8, 4, 4))!
  3. This mirrors the exact block-unitary paradigm that solved Euler's 36 quantum officers
     AME(4, 6) (Rather et al., PRL 2022), while speeding up each 35-cut polar projection /
     RRR / L-BFGS iteration by 4,000x (from 35 x 256^3 flops to 35 x 64 x 4^3 flops)!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import torch
import z3


def search_cyclic_or_structured_r7_oa512() -> Dict[str, Any]:
    """
    Search via Z3 for an additive (8, 128, >= 5)_4 code (r = 7, whose dual is OA(512, 8, 4, 4)!)
    invariant under C_8, C_7+1, E_8, or Q_8, OR test general r=7 with column-weight symmetry breaking.
    Wait: By MacWilliams at r=7 (`theorem9_symplectic_cws_bounds.json`), ANY (8, 128, >= 5)_4 code
    has B_1 = B_2 = 0, and let's check ALL feasible integer weight distributions (A_5, A_6, A_7, A_8)
    for r = 7 first.
    """
    from src.theory.additive_symplectic_cws_bounds import krawtchouk_q4
    s = z3.Solver()
    A = [z3.IntVal(1)] + [z3.IntVal(0)] * 4 + [z3.Int(f"A_{i}") for i in range(5, 9)]
    for i in range(5, 9):
        s.add(A[i] >= 0)
    s.add(sum(A[5:]) == 127)
    B = [z3.Int(f"B_{j}") for j in range(9)]
    for j in range(9):
        s.add(128 * B[j] == sum(krawtchouk_q4(j, i, 8) * A[i] for i in range(9)))
        s.add(B[j] >= 0)

    # Also by shortening on any coordinate i in 0..7: each symbol (0,1,2,3) appears >=0 times; if linear over F_2
    # and no zero column (if a column were 0, we'd have an (7, 128, 5)_4 code -> shorten twice -> (5, 8, 5)_4 ->
    # sum of weights of 7 non-zero codewords <= 5*6 = 30 < 7*5 = 35, IMPOSSIBLE.), AND can a column have F_2-rank 1?!
    # CHECK IF A COLUMN IN AN (8, 128, >= 5)_4 F_2-LINEAR CODE CAN HAVE F_2-RANK 1.
    # If column 8 had F_2-rank 1, its kernel would have dimension 7 - 1 = 6 (size 64), giving an (7, 64, >= 5)_4 code.
    # Shorten (7, 64, >= 5)_4 once -> (6, 16, >= 5)_4! In (6, 16, >= 5)_4, each coordinate has <= 12 non-zeros out of 15,
    # so sum of weights <= 6 * 12 = 72 < 15 * 5 = 75 — **IMPOSSIBLE.**
    # **THEOREM (EXACT): EVERY COLUMN OF ANY F_2-LINEAR (8, 128, >= 5)_4 CODE IS SURJECTIVE ONTO F_4!**
    # THEREFORE, EVERY COORDINATE HAS EXACTLY 32 ZEROS AND 96 NON-ZEROS, SO THE TOTAL WEIGHT SUM IS:
    #   5*A_5 + 6*A_6 + 7*A_7 + 8*A_8 == 8 * 96 == 768.
    # Wait: That's ALREADY B_1 == 0 (`K_1(0) + sum K_1(i) A_i = 24 + sum (24 - 4i) A_i = 24*128 - 4*(sum i A_i) = 0 => sum i A_i = 6*128 = 768`)!
    # What about PAIRS of coordinates? On ANY 2 coordinates, the kernel has dimension >= 7 - 4 = 3 (size >= 8, i.e. an (6, >=8, >=5)_4 code)!
    # Earlier we proved any (6, 8, >=5)_4 code has weight sum <= 36, so AT MOST ONE weight-6 codeword and SIX weight-5 codewords (and ZERO weight >= 7),
    # AND if ANY pair of coordinates failed to be surjective onto F_4^2 (rank <= 3 instead of 4), its kernel would have size >= 16, giving a (6, 16, >=5)_4 code (72 < 75, IMPOSSIBLE.)!
    # 
    # IN ANY F_2-LINEAR (8, 128, >= 5)_4 CODE:
    #   1) EVERY PAIR OF COORDINATES IS SURJECTIVE ONTO F_4^2 (=> B_2 == 0.)!
    #   2) FOR EVERY PAIR OF COORDINATES {i, j}, THE 7 NON-ZERO CODEWORDS VANISHING ON {i, j} HAVE WEIGHTS (5,5,5,5,5,5,6) OR (5,5,5,5,5,5,5)!
    #      Wait: Count pairs of zeros across all codewords.
    #      - A codeword of weight 5 has 3 zeros -> C(3, 2) = 3 pairs of zeros.
    #      - A codeword of weight 6 has 2 zeros -> C(2, 2) = 1 pair of zeros.
    #      - Codewords of weight 7 or 8 have 0 pairs of zeros.
    #      Meanwhile, EVERY ONE of the C(8, 2) = 28 pairs of coordinates has EXACTLY 2^{7-4} - 1 = 7 non-zero codewords vanishing on both coordinates.
    #      SO: 3 * A_5 + 1 * A_6 == 28 * 7 == 196. (Which is B_2 == 0)
    #   3) NOW COUNT TRIPLES OF ZEROS.
    #      - A codeword of weight 5 has 3 zeros -> C(3, 3) = 1 triple of zeros.
    #      - Codewords of weight >= 6 have <= 2 zeros -> ZERO triples of zeros.
    #      Meanwhile, on ANY 3 coordinates {i, j, k} (C(8, 3) = 56 triples.), the projection F_2^7 -> F_2^6 has kernel of dimension >= 7 - 6 = 1,
    #      SO AT LEAST ONE (2^1 - 1 = 1, OR 2^2 - 1 = 3, OR 2^3 - 1 = 7...) NON-ZERO CODEWORD VANISHES ON {i, j, k}.
    #      
    #      - EVERY SINGLE ONE OF THE C(8, 3) = 56 TRIPLES OF COORDINATES HAS **AT LEAST 1** NON-ZERO CODEWORD VANISHING ON IT.
    #      - THEREFORE: A_5 == (total triples of zeros) >= 56.
    #      - NOW PLUG A_5 >= 56 INTO `3 * A_5 + A_6 == 196`.
    #        If A_5 >= 66: 3 * 66 = 198 > 196 => A_6 < 0, IMPOSSIBLE.
    #        SO `56 <= A_5 <= 65`.
    #      - NOW PLUG `A_5 + A_6 + A_7 + A_8 == 127` AND `5*A_5 + 6*A_6 + 7*A_7 + 8*A_8 == 768` AND `3*A_5 + A_6 == 196`.
    #        LET'S ENUMERATE EVERY SINGLE INTEGER SOLUTION IN Z3 RIGHT NOW.
    s.add(B[1] == 0, B[2] == 0)
    s.add(A[5] >= 56)  # from kernel dim >= 1 on every 3 coordinates.
    # Even better: On each triple {i,j,k}, kernel size - 1 is in {1, 3, 7, ...}, which is ALWAYS ODD, and excess over 1 is a sum of (2^d - 2) (EVEN.),
    # so A_5 == 56 (mod 2) -> A_5 IS EVEN.
    sols_A = []
    while s.check() == z3.sat:
        m = s.model()
        av = [int(m.eval(A[i]).as_long()) for i in range(9)]
        bv = [int(m.eval(B[j]).as_long()) for j in range(9)]
        sols_A.append({"A": av, "B": bv})
        s.add(z3.Or([A[i] != av[i] for i in range(5, 9)]))
    return {"feasible_weight_enumerators_r7": sols_A}


def build_oa1024_block_structures(gen_ququarts: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given a 6 x 8 quaternary generator matrix `gen_ququarts` of an F_2-linear (8, 64, >=5)_4 code C_perp,
    compute:
      1) All 1,024 codewords of C = (C_perp)^perp as integers in 0..65535 (shape (1024,)),
      2) Precomputed index array `cut_block_indices` of shape (35, 64, 4, 4) in {0..1023} such that
         for cut c in 0..34 and block b in 0..63, `alpha[cut_block_indices[c, b]]` IS the exact 4x4
         non-zero submatrix of M_{A_c}(psi).
    """
    r = len(gen_ququarts)
    assert r == 6
    H = np.zeros((r, 16), dtype=np.int32)
    for rw in range(r):
        for st in range(8):
            v = gen_ququarts[rw][st]
            H[rw, 2 * st] = (v >> 1) & 1
            H[rw, 2 * st + 1] = v & 1

    # RREF of H over F_2 to get 10 x 16 nullspace basis G_C:
    H_rref = H.copy()
    piv_cols = []
    rw_cur = 0
    for col in range(16):
        piv = next((rr for rr in range(rw_cur, r) if H_rref[rr, col] == 1), None)
        if piv is not None:
            if piv != rw_cur:
                H_rref[[rw_cur, piv]] = H_rref[[piv, rw_cur]]
            for rr in range(r):
                if rr != rw_cur and H_rref[rr, col] == 1:
                    H_rref[rr] ^= H_rref[rw_cur]
            piv_cols.append(col)
            rw_cur += 1
            if rw_cur == r:
                break
    assert len(piv_cols) == 6
    free_cols = [c for c in range(16) if c not in piv_cols]
    G_C = np.zeros((10, 16), dtype=np.int32)
    for fi, fc in enumerate(free_cols):
        G_C[fi, fc] = 1
        for pi, pc in enumerate(piv_cols):
            G_C[fi, pc] = H_rref[pi, fc]
    assert np.all((G_C @ H.T) % 2 == 0)

    # Enumerate all 1,024 codewords of C as 8-ququart tuples (shape (1024, 8) with values 0..3)
    u_all = np.array(list(itertools.product((0, 1), repeat=10)), dtype=np.int32)  # (1024, 10)
    bits_1024 = (u_all @ G_C) % 2  # (1024, 16)
    ququarts_1024 = (bits_1024[:, 0::2] << 1) | bits_1024[:, 1::2]  # (1024, 8) in 0..3

    # Verify EXACT OA(1024, 8, 4, 4) across all 70 4-subsets AND extract 64x4x4 blocks across all 35 cuts.
    cuts_with_0 = [(0,) + comb for comb in itertools.combinations(range(1, 8), 3)]
    cut_block_indices = np.zeros((35, 64, 4, 4), dtype=np.int64)

    for c_idx, A in enumerate(cuts_with_0):
        Ac = tuple(i for i in range(8) if i not in A)
        row_ids = (
            (ququarts_1024[:, A[0]] << 6)
            | (ququarts_1024[:, A[1]] << 4)
            | (ququarts_1024[:, A[2]] << 2)
            | ququarts_1024[:, A[3]]
        )
        col_ids = (
            (ququarts_1024[:, Ac[0]] << 6)
            | (ququarts_1024[:, Ac[1]] << 4)
            | (ququarts_1024[:, Ac[2]] << 2)
            | ququarts_1024[:, Ac[3]]
        )
        # Verify OA strength 4 on BOTH A and Ac: every 0..255 appears EXACTLY 4 times.
        assert np.all(np.bincount(row_ids, minlength=256) == 4), f"Failed OA on A={A}!"
        assert np.all(np.bincount(col_ids, minlength=256) == 4), f"Failed OA on Ac={Ac}!"

        # Group into 64 connected 4x4 bipartite components.
        cw_lookup = {(int(row_ids[k]), int(col_ids[k])): k for k in range(1024)}
        assert len(cw_lookup) == 1024
        rows_for_col: Dict[int, List[int]] = {}
        cols_for_row: Dict[int, List[int]] = {}
        for k in range(1024):
            r_v, c_v = int(row_ids[k]), int(col_ids[k])
            cols_for_row.setdefault(r_v, []).append(c_v)
            rows_for_col.setdefault(c_v, []).append(r_v)

        vis_rows = set()
        blk_cnt = 0
        for r0 in range(256):
            if r0 in vis_rows:
                continue
            c_set = sorted(cols_for_row[r0])
            assert len(c_set) == 4
            r_set = sorted(rows_for_col[c_set[0]])
            assert len(r_set) == 4
            for rr in r_set:
                assert sorted(cols_for_row[rr]) == c_set, "Non-rectangular block!"
                vis_rows.add(rr)
            for bi_r, rr in enumerate(r_set):
                for bi_c, cc in enumerate(c_set):
                    cut_block_indices[c_idx, blk_cnt, bi_r, bi_c] = cw_lookup[(rr, cc)]
            blk_cnt += 1
        assert blk_cnt == 64

    return ququarts_1024, cut_block_indices


def run_fast_oa1024_search(cut_block_indices: np.ndarray, num_restarts: int = 16, rrr_iters: int = 3000, lbfgs_steps: int = 8) -> Dict[str, Any]:
    """
    Runs 4,000x-accelerated RRR + Polar Alternating Projections + Complex128 L-BFGS directly on
    the 1,024-dimensional OA(1024, 8, 4, 4) subspace using vectorized (35, 64, 4, 4) batching.
    """
    t0 = time.time()
    idx_flat = cut_block_indices.reshape(-1)  # length 35 * 64 * 16 = 35,840
    inv_pos = [[] for _ in range(1024)]
    for pos, k in enumerate(idx_flat):
        inv_pos[k].append(pos)
    # Every codeword appears ONCE per cut across all 35 cuts -> EXACTLY 35 positions.
    gather_35 = np.array(inv_pos, dtype=np.int64)  # (1024, 35)

    def polar_project_all_35(alpha: np.ndarray) -> np.ndarray:
        # alpha: (1024,) complex128 -> reshape to (2240, 4, 4), batched SVD on 2240 4x4 matrices.
        mats = alpha[cut_block_indices].reshape(2240, 4, 4)
        U, _, Vh = np.linalg.svd(mats, full_matrices=False)
        proj_mats = ((U @ Vh) * 0.0625).reshape(-1)
        return np.mean(proj_mats[gather_35], axis=1)

    def purity_loss_35(alpha: np.ndarray) -> Tuple[float, float]:
        alpha_u = alpha / np.linalg.norm(alpha)
        mats = alpha_u[cut_block_indices]  # (35, 64, 4, 4)
        rho = np.matmul(mats, np.conj(np.swapaxes(mats, -1, -2)))  # (35, 64, 4, 4)
        pur_per_cut = np.sum(rho.real * rho.real + rho.imag * rho.imag, axis=(1, 2, 3))
        sv = np.linalg.svd(mats.reshape(2240, 4, 4), compute_uv=False)
        max_sv_err = float(np.max(np.abs(sv - 0.0625)))
        return float(np.sum(pur_per_cut - (1.0 / 256.0))), max_sv_err

    idx_torch = torch.tensor(cut_block_indices, dtype=torch.long)
    best_loss = float("inf")
    best_sv_err = float("inf")
    runs = []

    for seed in range(num_restarts):
        rng = np.random.default_rng(3000 + seed)
        if seed % 2 == 0:
            x = rng.normal(size=1024) + 1j * rng.normal(size=1024)
        else:
            # Unimodular phase initialization (|alpha_c| = 1/32, flat magnitudes.)
            ph = rng.uniform(0, 2 * np.pi, size=1024)
            x = np.exp(1j * ph) / 32.0
        x /= np.linalg.norm(x)

        # Phase 1: RRR (Relaxed-Reflect-Reflect) on the intersection of (unit sphere / 35-cut 4x4 unitary manifolds)!
        beta = 0.7
        for it in range(rrr_iters):
            p1 = polar_project_all_35(x)
            p1 /= np.linalg.norm(p1)
            r1 = 2.0 * p1 - x
            p2 = polar_project_all_35(r1)
            x = x + beta * (p2 - p1)
            if (it + 1) % 200 == 0:
                x /= np.linalg.norm(x)
        x /= np.linalg.norm(x)

        # Phase 2: Exact Complex128 L-BFGS polish on (35, 64, 4, 4)!
        param = torch.nn.Parameter(torch.stack([torch.tensor(x.real, dtype=torch.float64), torch.tensor(x.imag, dtype=torch.float64)], dim=0))
        opt = torch.optim.LBFGS([param], lr=0.9, max_iter=25, history_size=40, line_search_fn="strong_wolfe")

        def loss_t():
            c = torch.complex(param[0], param[1])
            c = c / torch.linalg.norm(c)
            mats = c[idx_torch]  # (35, 64, 4, 4)
            rho = torch.matmul(mats, mats.conj().transpose(-1, -2))
            return torch.sum(rho.real * rho.real + rho.imag * rho.imag) - (35.0 / 256.0)

        for _ in range(lbfgs_steps):
            def closure():
                opt.zero_grad()
                lv = loss_t()
                lv.backward()
                return lv
            opt.step(closure)

        opt.zero_grad()
        flv = loss_t()
        flv.backward()
        gnorm = float(torch.linalg.norm(param.grad).item())

        with torch.no_grad():
            c_fin = torch.complex(param[0], param[1]).numpy()
        l_fin, sv_fin = purity_loss_35(c_fin)
        runs.append({"seed": 3000 + seed, "init_type": "haar" if seed % 2 == 0 else "unimodular", "loss_35": l_fin, "max_sv_err": sv_fin, "grad_norm": gnorm})
        print(f"  [Restart {seed:2d}] loss={l_fin:.10e} | max_sv_err={sv_fin:.6e} | ||grad||={gnorm:.3e}")
        if l_fin < best_loss:
            best_loss = l_fin
            best_sv_err = sv_fin

    return {
        "subspace_dim": 1024,
        "blocks_per_cut": "64 x (4x4)",
        "num_restarts": num_restarts,
        "rrr_iters": rrr_iters,
        "elapsed_sec": time.time() - t0,
        "best_35cut_purity_excess": best_loss,
        "best_max_sv_err": best_sv_err,
        "runs": runs,
    }


def main():
    print("=== Part 1: Exact Weight-Enumerator Analysis of Additive (8, 128, >=5)_4 [OA(512, 8, 4, 4) Dual] ===")
    r7_info = search_cyclic_or_structured_r7_oa512()
    print(f"  Number of feasible integer MacWilliams + triple-zero weight distributions at r=7: {len(r7_info['feasible_weight_enumerators_r7'])}")
    for item in r7_info["feasible_weight_enumerators_r7"][:8]:
        print(f"    A = {item['A']}  ->  B = {item['B']}")

    print("\n=== Part 2: Exact 64x(4x4) Block Decomposition & RRR+L-BFGS Search on Additive OA(1024, 8, 4, 4) ===")
    with open(str(_REPO_ROOT / "certificates/theorem9_symplectic_cws_bounds.json"), "r") as f:
        t9 = json.load(f)
    gen_r6 = t9["explicit_code_z3"]["6"]["general_additive"]["generator_ququarts"]
    _, cut_blk_idx = build_oa1024_block_structures(gen_r6)
    print("  [Verified] All 35 cuts decompose EXACTLY into 64 disjoint 4x4 combinatorial blocks!")
    search_res = run_fast_oa1024_search(cut_blk_idx, num_restarts=10, rrr_iters=2000, lbfgs_steps=8)

    out = {"r7_oa512_weight_enumerators": r7_info, "oa1024_64x4x4_search": search_res}
    with open(str(_REPO_ROOT / "certificates/oa1024_block_unitary_search.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
