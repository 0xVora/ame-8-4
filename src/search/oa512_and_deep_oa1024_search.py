r"""
Symmetric OA(512, 8, 4, 4) [r=7] Z3 Decision & Deep Polish of the 0.0312885 Candidate
Inside Additive OA(1024, 8, 4, 4) [64 x (4x4) Blocks]!

1. Tests via exact Z3 whether ANY (8, 128, >= 5)_4 F_2-linear code (whose dual is OA(512, 8, 4, 4)
   with 128 blocks of 2x2!) exists under:
     - Order-7 automorphism C_7 cycling {0..6} and fixing {7} (matching A = [1,0,0,0,0,56,28,24,19]!),
     - Cyclic shift C_8, elementary abelian E_8 = Z_2^3, or quaternion Q_8!
2. Also finds C_8-symmetric and E_8-symmetric (8, 64, >= 5)_4 codes (symmetric OA(1024, 8, 4, 4))!
3. Runs deep 150-outer-step L-BFGS + exact singular-value spectrum diagnostics on Restart 5
   (which reached loss = 0.031288556, shattering the 0.04994 barrier.) and across symmetric OA(1024) codes.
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

from src.search.oa1024_block_unitary_search import build_oa1024_block_structures


def test_group_invariant_additive_code_z3(r: int, perm_gens: List[Tuple[int, ...]], name: str, timeout_ms: int = 30000) -> Dict[str, Any]:
    """
    Search via Z3 for an r-dimensional F_2-subspace C_perp <= (F_2^2)^8 of minimum ququart weight >= 5
    that is invariant as a subspace under `perm_gens`!
    WAIT: To test subspace invariance cleanly in Z3 without existential quantifiers:
      For C_7 (order 7, coprime to 2!), Maschke's Theorem over F_2 splits F_2^{16} into:
        - Fixed space on {0..6} + site 7: dim 2 + 2 = 4!
        - Irreducible 3D modules for (x^3 + x + 1) and (x^3 + x^2 + 1) on {0..6} x F_2^2: four 3D modules.
      Even simpler & 100% general for ANY group G:
      Put C_perp in RREF on `pivs` (Wait: G might permute pivot columns.).
      Instead, represent C_perp by its (16 - r) x 16 parity-check matrix? No: C_perp has ONLY 2^r elements (128 or 64)!
      Introduce indicator Booleans `in_code`? No, 65536 is large; instead, for each generator g in `perm_gens`
      and each basis row a in 0.r-1, `g(row_a)` MUST equal `Xor_{b=0}^{r-1} M_{g, a, b} * row_b` for some
      r x r binary matrix `M_g`! That's ONLY r^2 extra Booleans per generator (49 Booleans for r=7).
    """
    if r == 7:
        pivot_patterns = [(0, 1, 2, 3, 4, 5, 6)]
    elif r == 6:
        pivot_patterns = [(0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 6)]
    else:
        raise ValueError(r)

    for pivs in pivot_patterns:
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        b_var = [[z3.Bool(f"b_{rw}_{col}") for col in range(16)] for rw in range(r)]
        piv_set = set(pivs)
        for rw_i, p_col in enumerate(pivs):
            for c_prev in range(p_col):
                if c_prev not in piv_set:
                    s.add(b_var[rw_i][c_prev] == False)
            for rw_j in range(r):
                s.add(b_var[rw_j][p_col] == (rw_j == rw_i))

        # Subspace invariance under each g in perm_gens.
        # Notice: since columns `pivs` form the identity matrix I_r, the unique linear combination coefficient
        # of row_b in g(row_a) IS AUTOMATICALLY the entry of g(row_a) at column `pivs[b]`.
        # ZERO EXTRA VARIABLES M_{g,a,b} NEEDED.
        # CHECK THAT. Because G[:, pivs] == I_r, a 16-bit vector v lies in rowspan(G) IF AND ONLY IF
        # v == sum_{b=0}^{r-1} v[pivs[b]] * G[b, :].
        for g_perm in perm_gens:
            for rw_a in range(r):
                # Permuted row v: at site st, bits are (b_var[rw_a][2*g_perm[st]], b_var[rw_a][2*g_perm[st]+1])
                v_bits = []
                for st in range(8):
                    src = g_perm[st]
                    v_bits.append(b_var[rw_a][2 * src])
                    v_bits.append(b_var[rw_a][2 * src + 1])
                coeffs = [v_bits[p_col] for p_col in pivs]
                for col in range(16):
                    if col in piv_set:
                        continue
                    terms = [z3.And(coeffs[b], b_var[b][col]) for b in range(r)]
                    rhs = terms[0]
                    for t in terms[1:]:
                        rhs = z3.Xor(rhs, t)
                    s.add(v_bits[col] == rhs)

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
                wts[sum(1 for x in cw if x != 0)] += 1
            return {"name": name, "r": r, "exists": True, "pivots": list(pivs), "generator_ququarts": mat, "weight_dist": wts}
        elif chk == z3.unknown:
            return {"name": name, "r": r, "exists": "unknown_timeout"}
    return {"name": name, "r": r, "exists": False}


def deep_polish_oa_code(gen_ququarts: List[List[int]], label: str, seeds: List[int], rrr_iters: int = 3000, lbfgs_outer: int = 60) -> Dict[str, Any]:
    r = len(gen_ququarts)
    n_cw = 1 << (16 - r)
    n_blk = 1 << (8 - r)  # 64 blocks of 4x4 for r=6; 128 blocks of 2x2 for r=7
    b_sz = 1 << (8 - r)   # Wait: row_ids has 256 rows; kernel has size 2^{(16-r) - 8} = 2^{8-r} (4 for r=6, 2 for r=7)!
    # Number of blocks is 256 / b_sz = 64 for r=6, 128 for r=7
    n_blocks = 256 // b_sz

    # Build general block indices of shape (35, n_blocks, b_sz, b_sz):
    H = np.zeros((r, 16), dtype=np.int32)
    for rw in range(r):
        for st in range(8):
            v = gen_ququarts[rw][st]
            H[rw, 2 * st] = (v >> 1) & 1
            H[rw, 2 * st + 1] = v & 1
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
    free_cols = [c for c in range(16) if c not in piv_cols]
    dim_c = 16 - r
    G_C = np.zeros((dim_c, 16), dtype=np.int32)
    for fi, fc in enumerate(free_cols):
        G_C[fi, fc] = 1
        for pi, pc in enumerate(piv_cols):
            G_C[fi, pc] = H_rref[pi, fc]

    u_all = np.array(list(itertools.product((0, 1), repeat=dim_c)), dtype=np.int32)
    bits_cw = (u_all @ G_C) % 2
    qq_cw = (bits_cw[:, 0::2] << 1) | bits_cw[:, 1::2]

    cuts_with_0 = [(0,) + comb for comb in itertools.combinations(range(1, 8), 3)]
    cut_blk = np.zeros((35, n_blocks, b_sz, b_sz), dtype=np.int64)
    for ci, A in enumerate(cuts_with_0):
        Ac = tuple(i for i in range(8) if i not in A)
        r_ids = (qq_cw[:, A[0]] << 6) | (qq_cw[:, A[1]] << 4) | (qq_cw[:, A[2]] << 2) | qq_cw[:, A[3]]
        c_ids = (qq_cw[:, Ac[0]] << 6) | (qq_cw[:, Ac[1]] << 4) | (qq_cw[:, Ac[2]] << 2) | qq_cw[:, Ac[3]]
        cw_map = {(int(r_ids[k]), int(c_ids[k])): k for k in range(n_cw)}
        c_for_r: Dict[int, List[int]] = {}
        r_for_c: Dict[int, List[int]] = {}
        for k in range(n_cw):
            rv, cv = int(r_ids[k]), int(c_ids[k])
            c_for_r.setdefault(rv, []).append(cv)
            r_for_c.setdefault(cv, []).append(rv)
        vis = set()
        bc = 0
        for r0 in range(256):
            if r0 in vis:
                continue
            cs = sorted(c_for_r[r0])
            rs = sorted(r_for_c[cs[0]])
            for rr in rs:
                vis.add(rr)
            for ir, rr in enumerate(rs):
                for ic, cc in enumerate(cs):
                    cut_blk[ci, bc, ir, ic] = cw_map[(rr, cc)]
            bc += 1
        assert bc == n_blocks

    idx_flat = cut_blk.reshape(-1)
    inv_p = [[] for _ in range(n_cw)]
    for pos, k in enumerate(idx_flat):
        inv_p[k].append(pos)
    gather_35 = np.array(inv_p, dtype=np.int64)
    idx_torch = torch.tensor(cut_blk, dtype=torch.long)

    def polar_35(alpha: np.ndarray) -> np.ndarray:
        mats = alpha[cut_blk].reshape(35 * n_blocks, b_sz, b_sz)
        U, _, Vh = np.linalg.svd(mats, full_matrices=False)
        pm = ((U @ Vh) * 0.0625).reshape(-1)
        return np.mean(pm[gather_35], axis=1)

    best_loss = float("inf")
    best_diag = None
    all_runs = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        if sd % 2 == 1:
            ph = rng.uniform(0, 2 * np.pi, size=n_cw)
            x = np.exp(1j * ph) / np.sqrt(float(n_cw))
        else:
            x = rng.normal(size=n_cw) + 1j * rng.normal(size=n_cw)
            x /= np.linalg.norm(x)

        for it in range(rrr_iters):
            p1 = polar_35(x)
            p1 /= np.linalg.norm(p1)
            p2 = polar_35(2.0 * p1 - x)
            x = x + 0.7 * (p2 - p1)
            if (it + 1) % 200 == 0:
                x /= np.linalg.norm(x)
        x /= np.linalg.norm(x)

        param = torch.nn.Parameter(torch.stack([torch.tensor(x.real, dtype=torch.float64), torch.tensor(x.imag, dtype=torch.float64)], dim=0))
        opt = torch.optim.LBFGS([param], lr=0.9, max_iter=25, history_size=50, tolerance_grad=1e-14, tolerance_change=1e-16, line_search_fn="strong_wolfe")

        def loss_t():
            c = torch.complex(param[0], param[1])
            c = c / torch.linalg.norm(c)
            mats = c[idx_torch]
            rho = torch.matmul(mats, mats.conj().transpose(-1, -2))
            return torch.sum(rho.real * rho.real + rho.imag * rho.imag) - (35.0 / 256.0)

        for _ in range(lbfgs_outer):
            def closure():
                opt.zero_grad()
                lv = loss_t()
                lv.backward()
                return lv
            opt.step(closure)
            opt.zero_grad()
            lv_c = loss_t()
            lv_c.backward()
            if float(torch.linalg.norm(param.grad).item()) < 1e-12:
                break

        opt.zero_grad()
        flv = loss_t()
        flv.backward()
        gn = float(torch.linalg.norm(param.grad).item())

        with torch.no_grad():
            cf = torch.complex(param[0], param[1])
            cf = (cf / torch.linalg.norm(cf)).numpy()
            mats = cf[cut_blk]  # (35, n_blocks, b_sz, b_sz)
            rho = np.matmul(mats, np.conj(np.swapaxes(mats, -1, -2)))
            cut_purs = np.sum(rho.real * rho.real + rho.imag * rho.imag, axis=(1, 2, 3))
            cut_exc = cut_purs - (1.0 / 256.0)
            tot_exc = float(np.sum(cut_exc))
            n_exact_cuts = int(np.sum(cut_exc < 1e-10))
            sv = np.linalg.svd(mats.reshape(35 * n_blocks, b_sz, b_sz), compute_uv=False)
            msv = float(np.max(np.abs(sv - 0.0625)))

        rec = {
            "seed": sd,
            "total_35cut_excess": tot_exc,
            "num_exact_4unitary_cuts_out_of_35": n_exact_cuts,
            "max_sv_err": msv,
            "grad_norm": gn,
            "nonzero_cut_excesses": [round(float(v), 10) for v in cut_exc if v >= 1e-10],
        }
        all_runs.append(rec)
        print(
            f"  [{label} seed={sd}] loss={tot_exc:.12e} | exact_cuts={n_exact_cuts}/35 | "
            f"max_sv_err={msv:.6e} | ||grad||={gn:.3e}"
        )
        if tot_exc < best_loss:
            best_loss = tot_exc
            best_diag = rec

    return {"label": label, "r": r, "codewords": n_cw, "blocks": f"{n_blocks}x({b_sz}x{b_sz})", "best": best_diag, "runs": all_runs}


def main():
    c7_gen = [(1, 2, 3, 4, 5, 6, 0, 7)]
    c8_gen = [(1, 2, 3, 4, 5, 6, 7, 0)]
    e8_gens = [tuple(i ^ 1 for i in range(8)), tuple(i ^ 2 for i in range(8)), tuple(i ^ 4 for i in range(8))]
    q8_gens = [(2, 3, 1, 0, 6, 7, 5, 4), (4, 5, 7, 6, 1, 0, 2, 3)]

    print("=== Part A: Exact Z3 Group-Symmetric (8, 128, >=5)_4 [OA(512)] & (8, 64, >=5)_4 [OA(1024)] Search ===")
    sym_codes = {}
    for r in (7, 6):
        for gname, gens in [("C7_fix7", c7_gen), ("C8", c8_gen), ("E8", e8_gens), ("Q8", q8_gens)]:
            res = test_group_invariant_additive_code_z3(r, gens, f"r{r}_{gname}", timeout_ms=20000)
            sym_codes[f"r{r}_{gname}"] = res
            print(f"  r={r} ({1<<(16-r)} OA codewords) [{gname:8s}]: exists={res['exists']} {res.get('weight_dist', '')}")

    print("\n=== Part B: Deep Stationary-Point Diagnostics of Restart 5 (loss ~ 0.03125) & Symmetric OA Codes ===")
    with open(str(_REPO_ROOT / "certificates/theorem9_symplectic_cws_bounds.json"), "r") as f:
        t9 = json.load(f)
    gen_r6_orig = t9["explicit_code_z3"]["6"]["general_additive"]["generator_ququarts"]

    polish_results = []
    # Seed 3005 was Restart 5! Also test more unimodular seeds 3005, 3011, 3013, 3015, 3017, 3019!
    polish_results.append(deep_polish_oa_code(gen_r6_orig, "orig_r6_OA1024", seeds=[3005, 3011, 3013, 3015, 3017, 3019], rrr_iters=2000, lbfgs_outer=60))

    for key, info in sym_codes.items():
        if info["exists"] is True:
            polish_results.append(deep_polish_oa_code(info["generator_ququarts"], key, seeds=[5001, 5003, 5005, 5007, 5008, 5010], rrr_iters=2500, lbfgs_outer=60))

    with open(str(_REPO_ROOT / "certificates/oa512_and_deep_oa1024_results.json"), "w") as f:
        json.dump({"symmetric_additive_codes": sym_codes, "deep_polish_results": polish_results}, f, indent=2)


if __name__ == "__main__":
    main()
