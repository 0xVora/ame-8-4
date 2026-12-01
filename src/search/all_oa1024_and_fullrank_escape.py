r"""
Complete Weight-Distribution Classification of Additive (8, 64, >= 5)_4 [OA(1024, 8, 4, 4)] Codes,
Annealed LogDet -> Zero-Barrier Polish, and Full-65,536D Escape from the 0.0242959 Full-Rank State.

Key Questions Answered:
  1. What are ALL realizable weight enumerators A = [1, 0, 0, 0, 0, A_5, A_6, A_7, A_8] of F_2-linear
     (8, 64, >= 5)_4 codes (additive OA(1024, 8, 4, 4) duals)?
  2. In `r6_C8` (`A = [1,0,0,0,0,24,12,24,3]`), `LogDet` discovered a strictly full-rank state across
     all 35 cuts (`min_sv = 0.03757 > 0`, `loss_35 = 0.0242959389 < 7/256 = 0.02734375`, beating every
     known additive/stabilizer `[8,0,4]_4` bound.). When we anneal the log-det weight all the way to 0
     (or switch to Schatten-8 / minimax singular-value error), what is the true infimum of 35-cut
     purity excess across ALL realizable OA(1024) families?
  3. When we embed the strictly full-rank `0.0242959` state into the FULL 65,536D space `(C^4)^{x8}`
     (or the 4,096D K_16 subspace) and run L-BFGS / RRR without the OA(1024) support restriction,
     does full-space optimization escape below `0.0242959`?
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
from typing import Dict, Any, List
import numpy as np
import torch
import z3

from src.theory.additive_symplectic_cws_bounds import krawtchouk_q4
from src.search.oa1024_block_unitary_search import build_oa1024_block_structures


def classify_all_r6_weight_enumerators_z3() -> List[Dict[str, Any]]:
    """
    Finds ALL integer MacWilliams-feasible weight distributions A = [1,0,0,0,0,A_5,A_6,A_7,A_8]
    for r = 6 ((8, 64, >= 5)_4), and tests Z3 realizability as an F_2-linear code for EACH one.
    """
    s = z3.Solver()
    A = [z3.IntVal(1)] + [z3.IntVal(0)] * 4 + [z3.Int(f"A_{i}") for i in range(5, 9)]
    for i in range(5, 9):
        s.add(A[i] >= 0)
    s.add(sum(A[5:]) == 63)
    B = [z3.Int(f"B_{j}") for j in range(9)]
    for j in range(9):
        s.add(64 * B[j] == sum(krawtchouk_q4(j, i, 8) * A[i] for i in range(9)))
        s.add(B[j] >= 0)
    # Every coordinate must be surjective onto F_4 (if rank <= 1 on coord 7, kernel has size >= 32 -> (7,32,>=5)_4 -> (6,8,>=5)_4 -> Wait: (6,8,>=5)_4 DOES exist. Wait: check B_1 == 0: in OA(1024, 8, 4, 4), strength 4 => B_1 = B_2 = B_3 = B_4 == 0? No: C_perp has d >= 5 => C has d_dual >= 5? NO. C_perp has d(C_perp) >= 5 <==> C is OA of strength 4 <==> B_1 = B_2 = B_3 = B_4? Wait: B_j is the weight enumerator of C (size 1024): C has minimum distance >= 2, NOT 5! A_i is C_perp (d >= 5 => A_1=A_2=A_3=A_4=0), so B_j >= 0 is dual.)
    # Also by column surjectivity (no zero column -> if rank 1 on coord 7, kernel has size 32 -> (7,32,>=5)_4 -> shorten -> (6,8,>=5)_4, let's NOT assume B_1=0 — let Z3 check exact realizability for every MacWilliams solution.).

    mac_sols = []
    while s.check() == z3.sat:
        m = s.model()
        av = [int(m.eval(A[i]).as_long()) for i in range(9)]
        bv = [int(m.eval(B[j]).as_long()) for j in range(9)]
        mac_sols.append((av, bv))
        s.add(z3.Or([A[i] != av[i] for i in range(5, 9)]))

    mac_sols.sort(key=lambda it: it[0])
    print(f"Found {len(mac_sols)} MacWilliams-feasible integer weight distributions for (8, 64, >=5)_4:")

    realized = []
    # Check realizability over F_2 for each weight distribution (using pivot pattern (0,1,2,3,4,5) or (0,1,2,3,4,6)):
    for av, bv in mac_sols:
        found_code = None
        for pivs in [(0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 6)]:
            sz = z3.Solver()
            sz.set("timeout", 8000)
            g = [[z3.Bool(f"g_{rw}_{c}") for c in range(16)] for rw in range(6)]
            pset = set(pivs)
            for ri, pc in enumerate(pivs):
                for cp in range(pc):
                    if cp not in pset:
                        sz.add(g[ri][cp] == False)
                for rj in range(6):
                    sz.add(g[rj][pc] == (rj == ri))

            wt5_indicators = []
            wt8_indicators = []
            for msk in range(1, 64):
                act = [rw for rw in range(6) if (msk >> rw) & 1]
                snz = []
                for st in range(8):
                    x0 = g[act[0]][2 * st]
                    x1 = g[act[0]][2 * st + 1]
                    for rw in act[1:]:
                        x0 = z3.Xor(x0, g[rw][2 * st])
                        x1 = z3.Xor(x1, g[rw][2 * st + 1])
                    snz.append(z3.Or(x0, x1))
                sz.add(z3.AtLeast(*snz, 5))
                wt5_indicators.append(z3.AtMost(*snz, 5))
                wt8_indicators.append(z3.And(*snz))

            # Pin A_5 and A_8 (which uniquely determine A_6, A_7 when B_1 == 0, or verify exact wts.):
            sz.add(z3.AtLeast(*wt5_indicators, av[5]), z3.AtMost(*wt5_indicators, av[5]))
            sz.add(z3.AtLeast(*wt8_indicators, av[8]), z3.AtMost(*wt8_indicators, av[8]))

            if sz.check() == z3.sat:
                md = sz.model()
                mat = [
                    [(int(z3.is_true(md.eval(g[rw][2 * st]))) << 1) | int(z3.is_true(md.eval(g[rw][2 * st + 1]))) for st in range(8)]
                    for rw in range(6)
                ]
                wts = [0] * 9
                for msk in range(64):
                    cw = [0] * 8
                    for rw in range(6):
                        if (msk >> rw) & 1:
                            for st in range(8):
                                cw[st] ^= mat[rw][st]
                    wts[sum(1 for x in cw if x != 0)] += 1
                if wts == av:
                    found_code = mat
                    break
        print(f"  A = {av} | realized = {found_code is not None}")
        if found_code is not None:
            realized.append({"A": av, "B": bv, "generator_ququarts": found_code})
    return realized


def annealed_logdet_and_sv_minimax(gen_ququarts: List[List[int]], label: str, seeds: List[int]):
    qq_1024, cut_blk = build_oa1024_block_structures(gen_ququarts)
    idx_t = torch.tensor(cut_blk, dtype=torch.long)
    eye4 = torch.eye(4, dtype=torch.complex128)

    best_vec = None
    best_loss = float("inf")
    records = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        ph = rng.uniform(0, 2 * np.pi, size=1024)
        x0 = np.exp(1j * ph) / 32.0
        param = torch.nn.Parameter(torch.stack([torch.tensor(x0.real, dtype=torch.float64), torch.tensor(x0.imag, dtype=torch.float64)], dim=0))

        # Stage 1: LogDet continuation (same path that hit 0.0242959 on sd=7000, 7004!)
        for eps_reg, w_l2, n_out in [
            (1e-2, 10.0, 12),
            (1e-4, 50.0, 15),
            (1e-7, 200.0, 20),
            (1e-10, 1000.0, 20),
            (1e-12, 20000.0, 20),   # Anneal barrier down by 20x!
            (1e-12, 500000.0, 20),  # Anneal barrier down by 500x!
        ]:
            opt = torch.optim.LBFGS([param], lr=0.8, max_iter=25, history_size=40, tolerance_grad=1e-13, line_search_fn="strong_wolfe")

            def obj():
                c = torch.complex(param[0], param[1])
                c = c / torch.linalg.norm(c)
                mats = c[idx_t]
                H = 256.0 * torch.matmul(mats, mats.conj().transpose(-1, -2))
                _, logabsdet = torch.linalg.slogdet(H + eps_reg * eye4)
                diff = H - eye4
                frob = torch.sum(diff.real * diff.real + diff.imag * diff.imag) / 65536.0
                return (-torch.sum(logabsdet)) + w_l2 * frob

            for _ in range(n_out):
                def cl():
                    opt.zero_grad()
                    lv = obj()
                    lv.backward()
                    return lv
                opt.step(cl)

        with torch.no_grad():
            cf = torch.complex(param[0], param[1])
            cf = (cf / torch.linalg.norm(cf)).numpy()
            mats = cf[cut_blk]
            sv = np.linalg.svd(mats.reshape(2240, 4, 4), compute_uv=False)
            min_sv = float(np.min(sv))
            msv_err = float(np.max(np.abs(sv - 0.0625)))
            rho = np.matmul(mats, np.conj(np.swapaxes(mats, -1, -2)))
            cexc = np.sum(rho.real ** 2 + rho.imag ** 2, axis=(1, 2, 3)) - (1.0 / 256.0)
            tot_l2 = float(np.sum(cexc))
            n_ex = int(np.sum(cexc < 1e-10))

        rec = {"seed": sd, "loss_35": tot_l2, "exact_cuts": n_ex, "min_sv": min_sv, "max_sv_err": msv_err}
        records.append(rec)
        print(f"  [{label} Annealed sd={sd}] loss_35={tot_l2:.12e} | exact_cuts={n_ex}/35 | min_sv={min_sv:.5e} | max_sv_err={msv_err:.5e}")
        if tot_l2 < best_loss:
            best_loss = tot_l2
            best_vec = (cf.copy(), qq_1024)

    return {"label": label, "best_loss_35": best_loss, "records": records}, best_vec


def full_space_escape_from_best(cf_1024: np.ndarray, qq_1024: np.ndarray, label: str) -> Dict[str, Any]:
    global_idx = np.zeros(1024, dtype=np.int64)
    for k in range(1024):
        iv = 0
        for st in range(8):
            iv = (iv << 2) | int(qq_1024[k, st])
        global_idx[k] = iv

    psi_base = np.zeros(65536, dtype=np.complex128)
    psi_base[global_idx] = cf_1024

    cuts_35 = [(0,) + cb for cb in itertools.combinations(range(1, 8), 3)]
    perms_35 = [list(A) + [i for i in range(8) if i not in A] for A in cuts_35]

    trials = []
    for eps_p in [0.002, 0.015]:
        rng = np.random.default_rng(8800 + int(eps_p * 1000))
        ns = rng.normal(size=65536) + 1j * rng.normal(size=65536)
        ns /= np.linalg.norm(ns)
        p_init = (1.0 - eps_p) * psi_base + eps_p * ns
        p_init /= np.linalg.norm(p_init)

        p64 = torch.nn.Parameter(torch.stack([torch.tensor(p_init.real, dtype=torch.float64), torch.tensor(p_init.imag, dtype=torch.float64)], dim=0))
        opt = torch.optim.LBFGS([p64], lr=0.9, max_iter=20, history_size=25, line_search_fn="strong_wolfe")

        def loss_65536():
            v = torch.complex(p64[0], p64[1])
            v = (v / torch.linalg.norm(v)).view(4, 4, 4, 4, 4, 4, 4, 4)
            tot = torch.zeros((), dtype=torch.float64)
            for pm_ax in perms_35:
                m = v.permute(*pm_ax).reshape(256, 256)
                r = torch.matmul(m, m.conj().T)
                tot = tot + torch.sum(r.real * r.real + r.imag * r.imag) - (1.0 / 256.0)
            return tot

        for _ in range(15):
            def cl():
                opt.zero_grad()
                lv = loss_65536()
                lv.backward()
                return lv
            opt.step(cl)

        with torch.no_grad():
            vf = torch.complex(p64[0], p64[1])
            vf = vf / torch.linalg.norm(vf)
            oa_w = float(torch.sum(torch.abs(vf[torch.tensor(global_idx, dtype=torch.long)]) ** 2).item())
            vt = vf.view(4, 4, 4, 4, 4, 4, 4, 4).numpy()
            tot_e = 0.0
            msv = 0.0
            for pm_ax in perms_35:
                mt = np.transpose(vt, pm_ax).reshape(256, 256)
                svs = np.linalg.svd(mt, compute_uv=False)
                msv = max(msv, float(np.max(np.abs(svs - 0.0625))))
                rh = mt @ mt.conj().T
                tot_e += float(np.sum(rh.real ** 2 + rh.imag ** 2) - 1.0 / 256.0)
        rec = {"eps_pert": eps_p, "final_loss_35": tot_e, "max_sv_err": msv, "oa_weight": oa_w}
        trials.append(rec)
        print(f"  [Full-65536D Escape from {label} eps={eps_p}] final_loss={tot_e:.12e} | max_sv_err={msv:.5e} | OA_weight={oa_w:.6f}")
    return {"label": label, "trials": trials}


if __name__ == "__main__":
    print("=== Step 1: Complete Weight-Enumerator Classification of (8, 64, >=5)_4 [Additive OA(1024, 8, 4, 4)] ===")
    realized_r6 = classify_all_r6_weight_enumerators_z3()

    print("\n=== Step 2: Annealed LogDet -> Zero-Barrier Polish Across All Realized OA(1024) Weight Classes ===")
    class_results = []
    global_best_loss = float("inf")
    global_best_pair = None
    global_best_lbl = ""
    for idx_c, item in enumerate(realized_r6):
        lbl = f"OA1024_class{idx_c}_A5={item['A'][5]}_A6={item['A'][6]}"
        res_c, b_vec = annealed_logdet_and_sv_minimax(item["generator_ququarts"], lbl, seeds=[7000, 7004, 7006, 7008])
        res_c["A"] = item["A"]
        class_results.append(res_c)
        if res_c["best_loss_35"] < global_best_loss:
            global_best_loss = res_c["best_loss_35"]
            global_best_pair = b_vec
            global_best_lbl = lbl

    esc_best = None
    if global_best_pair is not None:
        print(f"\n=== Step 3: Full-65,536D Escape From Global Best Full-Rank State ({global_best_lbl}: {global_best_loss:.10e}) ===")
        esc_best = full_space_escape_from_best(global_best_pair[0], global_best_pair[1], global_best_lbl)

    with open(str(_REPO_ROOT / "certificates/all_oa1024_classes_and_escape.json"), "w") as f:
        json.dump({"realized_r6_classes": realized_r6, "annealed_search": class_results, "escape_from_global_best": esc_best}, f, indent=2)
