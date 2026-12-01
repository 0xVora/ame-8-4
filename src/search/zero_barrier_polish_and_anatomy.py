r"""
LogDet-to-Zero-Barrier Exact Polish & Algebraic Anatomy of Sub-7/256 Quantum Interference States
in `r6_C8`, `r6_Q8`, and `OA1024_class4`!

Breakthrough Context:
  1. Theorem 12A proved unconditionally (via MacWilliams min A_4 == 14 + Cauchy-Schwarz rank bound)
     that NO pure state supported on ANY 256-element additive code S <= (F_2^2)^8 (even with arbitrary
     nonlinear complex amplitudes and phases.) can achieve 35-cut purity excess below 7/256 = 0.02734375.
  2. Yet `LogDet` on `r6_C8` (`0.0242959`) and `OA1024_class4` (`5/256 = 0.01953125`) shattered the
     7/256 barrier. In `task-1232`, `r6_C8` (`0.0242959`) was NEVER polished with `logdet_weight = 0`!
  3. Here we run two-stage `LogDet Warmup -> Exact Zero-Barrier Complex128 L-BFGS Polish` across
     `r6_C8`, `r6_Q8`, `OA1024_class4`, and `OA1024_class7/8`, and extract the EXACT algebraic
     support size, amplitude quantization, phase group, and per-cut spectrum of the optimal states.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import json
import time
from typing import Dict, Any, List
import numpy as np
import torch

from src.search.oa1024_block_unitary_search import build_oa1024_block_structures


def logdet_then_exact_l2_polish(gen_ququarts: List[List[int]], label: str, seeds: List[int]) -> Dict[str, Any]:
    qq_1024, cut_blk = build_oa1024_block_structures(gen_ququarts)
    idx_t = torch.tensor(cut_blk, dtype=torch.long)
    eye4 = torch.eye(4, dtype=torch.complex128)

    best_loss = float("inf")
    best_anatomy = None
    runs = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        ph = rng.uniform(0, 2 * np.pi, size=1024)
        x0 = np.exp(1j * ph) / 32.0
        param = torch.nn.Parameter(
            torch.stack([torch.tensor(x0.real, dtype=torch.float64), torch.tensor(x0.imag, dtype=torch.float64)], dim=0)
        )

        # Stage 1: LogDet continuation (guides state away from 256-support traps into 512/1024-support basins.)
        for eps_r, w_l2, n_out in [(1e-2, 10.0, 10), (1e-4, 50.0, 12), (1e-7, 250.0, 15)]:
            opt = torch.optim.LBFGS([param], lr=0.85, max_iter=25, history_size=40, tolerance_grad=1e-13, line_search_fn="strong_wolfe")

            def obj_ld():
                c = torch.complex(param[0], param[1])
                c = c / torch.linalg.norm(c)
                mats = c[idx_t]
                H = 256.0 * torch.matmul(mats, mats.conj().transpose(-1, -2))
                _, logabs = torch.linalg.slogdet(H + eps_r * eye4)
                diff = H - eye4
                frob = torch.sum(diff.real ** 2 + diff.imag ** 2) / 65536.0
                return (-torch.sum(logabs)) + w_l2 * frob

            for _ in range(n_out):
                def cl1():
                    opt.zero_grad()
                    lv = obj_ld()
                    lv.backward()
                    return lv
                opt.step(cl1)

        with torch.no_grad():
            c_mid = torch.complex(param[0], param[1])
            c_mid = (c_mid / torch.linalg.norm(c_mid)).numpy()
            m_mid = c_mid[cut_blk]
            r_mid = np.matmul(m_mid, np.conj(np.swapaxes(m_mid, -1, -2)))
            loss_mid = float(np.sum(r_mid.real ** 2 + r_mid.imag ** 2) - 35.0 / 256.0)

        # Stage 2: EXACT ZERO-BARRIER PURE L2 POLISH (`logdet_weight == 0.0`, `tolerance_grad = 1e-14`)!
        opt_pure = torch.optim.LBFGS(
            [param], lr=0.9, max_iter=30, history_size=50, tolerance_grad=1e-14, tolerance_change=1e-16, line_search_fn="strong_wolfe"
        )

        def obj_pure():
            c = torch.complex(param[0], param[1])
            c = c / torch.linalg.norm(c)
            mats = c[idx_t]
            rho = torch.matmul(mats, mats.conj().transpose(-1, -2))
            return torch.sum(rho.real ** 2 + rho.imag ** 2) - (35.0 / 256.0)

        for _ in range(45):
            def cl2():
                opt_pure.zero_grad()
                lv = obj_pure()
                lv.backward()
                return lv
            opt_pure.step(cl2)
            opt_pure.zero_grad()
            lchk = obj_pure()
            lchk.backward()
            if float(torch.linalg.norm(param.grad).item()) < 1e-13:
                break

        opt_pure.zero_grad()
        lf = obj_pure()
        lf.backward()
        gnorm = float(torch.linalg.norm(param.grad).item())

        with torch.no_grad():
            cf = torch.complex(param[0], param[1])
            cf = (cf / torch.linalg.norm(cf)).numpy()
            mats = cf[cut_blk]
            rho = np.matmul(mats, np.conj(np.swapaxes(mats, -1, -2)))
            cexc = np.sum(rho.real ** 2 + rho.imag ** 2, axis=(1, 2, 3)) - (1.0 / 256.0)
            tot_l = float(np.sum(cexc))
            n_ex = int(np.sum(cexc < 1e-10))
            sv = np.linalg.svd(mats.reshape(2240, 4, 4), compute_uv=False)
            min_sv = float(np.min(sv))
            msv_err = float(np.max(np.abs(sv - 0.0625)))
            mags = np.abs(cf)
            supp_sz = int(np.sum(mags > 1e-5))

        rec = {
            "seed": sd,
            "loss_after_logdet": loss_mid,
            "final_loss_35": tot_l,
            "loss_times_256": tot_l * 256.0,
            "exact_cuts_out_of_35": n_ex,
            "support_size": supp_sz,
            "min_sv": min_sv,
            "max_sv_err": msv_err,
            "grad_norm": gnorm,
        }
        runs.append(rec)
        print(
            f"  [{label} sd={sd}] mid={loss_mid:.7f} -> FINAL={tot_l:.12e} ({tot_l*256:.6f}/256) | "
            f"exact_cuts={n_ex}/35 | supp={supp_sz}/1024 | min_sv={min_sv:.4e} | ||grad||={gnorm:.2e}"
        )

        if tot_l < best_loss:
            best_loss = tot_l
            nz_idx = np.flatnonzero(mags > 1e-5)
            # Normalize phase so first non-zero amplitude has phase 0:
            c_norm = cf[nz_idx] * np.exp(-1j * np.angle(cf[nz_idx[0]]))
            mag_buckets = sorted({round(float(v), 6) for v in np.abs(c_norm)})
            phase_over_pi = sorted({round(float(np.angle(z) / np.pi), 4) for z in c_norm})
            # Check if support `qq_1024[nz_idx]` is a single coset / affine subspace over F_2!
            supp_qq = qq_1024[nz_idx]
            shift0 = supp_qq[0]
            shifted_supp = supp_qq ^ shift0
            # Check closure under XOR:
            set_rows = {tuple(rw.tolist()) for rw in shifted_supp}
            rng_sub = np.random.default_rng(1)
            is_affine_f2 = True
            for _ in range(min(200, len(shifted_supp))):
                i1, i2 = rng_sub.integers(0, len(shifted_supp), size=2)
                if tuple((shifted_supp[i1] ^ shifted_supp[i2]).tolist()) not in set_rows:
                    is_affine_f2 = False
                    break

            best_anatomy = {
                "seed": sd,
                "final_loss_35": tot_l,
                "loss_times_256": tot_l * 256.0,
                "exact_cuts": n_ex,
                "nonzero_cut_excesses_times_256": [round(float(v * 256.0), 6) for v in cexc if v >= 1e-10],
                "support_size": supp_sz,
                "is_f2_affine_subspace": is_affine_f2,
                "distinct_magnitudes": mag_buckets[:12],
                "distinct_phases_over_pi": phase_over_pi[:24],
                "support_codewords_ququarts": supp_qq.tolist() if supp_sz <= 512 else "size>512",
                "amplitudes_real_imag": [[float(z.real), float(z.imag)] for z in c_norm] if supp_sz <= 512 else "size>512",
            }

    return {"label": label, "best_loss_35": best_loss, "best_anatomy": best_anatomy, "runs": runs}


def main():
    with open(str(_REPO_ROOT / "certificates/oa512_and_deep_oa1024_results.json"), "r") as f:
        sym_d = json.load(f)
    gen_c8 = sym_d["symmetric_additive_codes"]["r6_C8"]["generator_ququarts"]
    gen_q8 = sym_d["symmetric_additive_codes"]["r6_Q8"]["generator_ququarts"]

    with open(str(_REPO_ROOT / "certificates/all_oa1024_classes_and_escape.json"), "r") as f:
        cls_d = json.load(f)
    gen_cls4 = cls_d["realized_r6_classes"][4]["generator_ququarts"]  # A = [1,0,0,0,0,21,25,7,10]
    gen_cls7 = cls_d["realized_r6_classes"][7]["generator_ququarts"]  # A = [1,0,0,0,0,23,19,13,8]

    print("=== Stage A: LogDet -> Exact Zero-Barrier L2 Polish on r6_C8 (where LogDet hit 0.0242959!) ===")
    res_c8 = logdet_then_exact_l2_polish(gen_c8, "r6_C8", seeds=[7000, 7004, 7006, 7008, 7010, 7012, 7014, 7016])

    print("\n=== Stage B: LogDet -> Exact Zero-Barrier L2 Polish on r6_Q8 ===")
    res_q8 = logdet_then_exact_l2_polish(gen_q8, "r6_Q8", seeds=[7000, 7002, 7004, 7006])

    print("\n=== Stage C: LogDet -> Exact Zero-Barrier L2 Polish on OA1024_class4 (where 5/256 was discovered!) ===")
    res_c4 = logdet_then_exact_l2_polish(gen_cls4, "OA1024_class4_A5=21", seeds=[7000, 7002, 7004, 7006, 7010, 7012, 7014, 7016])

    print("\n=== Stage D: LogDet -> Exact Zero-Barrier L2 Polish on OA1024_class7 ===")
    res_c7 = logdet_then_exact_l2_polish(gen_cls7, "OA1024_class7_A5=23", seeds=[7000, 7004, 7006, 7008])

    for nm, r in [("r6_C8", res_c8), ("r6_Q8", res_q8), ("Class4", res_c4), ("Class7", res_c7)]:
        ba = r["best_anatomy"]
        print(
            f"\n[Summary {nm}] best={ba['final_loss_35']:.12e} ({ba['loss_times_256']:.6f}/256) | "
            f"exact_cuts={ba['exact_cuts']}/35 | supp={ba['support_size']} | F2_affine={ba['is_f2_affine_subspace']} | "
            f"mags={ba['distinct_magnitudes'][:5]} | cut_exc*256={ba['nonzero_cut_excesses_times_256']}"
        )

    out = {"r6_C8": res_c8, "r6_Q8": res_q8, "OA1024_class4": res_c4, "OA1024_class7": res_c7}
    with open(str(_REPO_ROOT / "certificates/sub_7over256_quantum_states_anatomy.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
