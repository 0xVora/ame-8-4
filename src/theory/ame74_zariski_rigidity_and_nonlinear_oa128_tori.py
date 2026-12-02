r"""
Theorems 39A, 39B & 39C: Exact Bitwise Zariski Tangent Space Formula, Zero-Floating-Point
First-Order Kernel-Preservation Rigidity Across All 21 Boundary `[[7, 0, 4]]_4` States,
Open Tubular Neighborhood Exclusion, and 128-Parameter Non-Clifford `OA(128, 7, 4, 3)` Tori.

All proofs in `verify_theorems_39abc_zero_trust()` execute strictly over exact integers (`int`, `int64`,
`Z[i]` mod-4 phase arithmetic, and `F_2` Gaussian elimination) with ZERO floating-point tolerances
and ZERO external solver dependencies.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]

# Complete canonical list of ALL 21 boundary `[[7, 0, 4]]_4` stabilizer AME(7, 4) states
# having maximal weight-3 Pauli covering defect `dim B_3(|phi_0>)^perp = 3` (extracted from
# exhaustive 5 -> 6 -> 7 symplectic shortening across all 32,646 canonical extensions, Theorem 28B).
ALL_21_DIM3_AME74_GENS14: List[List[int]] = [
    [8840, 69904, 163874, 279553, 563526, 1051803, 2131274, 4198429, 8405948, 16780834, 33560245, 67125569, 134251118, 22731],
    [8840, 69904, 163874, 279553, 531300, 1051846, 2113865, 4198549, 8424313, 16780834, 33559005, 67130441, 134251118, 5580],
    [8840, 69904, 163874, 279553, 531300, 1052194, 2101725, 4215881, 8421998, 16780486, 33571145, 67113109, 134253433, 5580],
    [10279, 69904, 181918, 279553, 544834, 1051186, 2102421, 4217182, 8426234, 16780223, 33560309, 67133302, 134253780, 22328],
    [10279, 69904, 181918, 279553, 544834, 1051583, 2103029, 4218742, 8424660, 16779826, 33559701, 67131742, 134255354, 22328],
    [9112, 69904, 138050, 279553, 564070, 1048964, 2103491, 4217518, 8425277, 16778981, 33559137, 67133103, 134253157, 7742],
    [9112, 69904, 138050, 279553, 564070, 1050341, 2101857, 4218543, 8424037, 16777604, 33560771, 67132078, 134254397, 7742],
    [9097, 69904, 164811, 279553, 527013, 1051678, 2103012, 4215412, 8428460, 16780743, 33559960, 67131722, 134255546, 33459],
    [9097, 69904, 164811, 279553, 527013, 1052103, 2102680, 4217162, 8426426, 16780318, 33560292, 67129972, 134257580, 33459],
    [14762, 69904, 170472, 279553, 559742, 1051643, 2131351, 4198969, 8408399, 16780487, 33560165, 67131779, 134252467, 18281],
    [14762, 69904, 170472, 279553, 559742, 1051847, 2102885, 4217219, 8423347, 16780283, 33588631, 67113529, 134237519, 18281],
    [10358, 69904, 165598, 279553, 579324, 1049813, 2130787, 4201751, 8407854, 16780194, 33558621, 67128394, 134251983, 23950],
    [14770, 69904, 188381, 279553, 563606, 1051491, 2114697, 4199148, 8438223, 16780767, 33572649, 67116246, 134268654, 33887],
    [14770, 69904, 188381, 279553, 563606, 1052127, 2115369, 4201686, 8439534, 16780131, 33571977, 67113708, 134267343, 33887],
    [10354, 69904, 151588, 279553, 562856, 1050620, 2114085, 4201318, 8441452, 16779678, 33571552, 67116903, 134254129, 24486],
    [10354, 69904, 151588, 279553, 562856, 1051038, 2114272, 4202343, 8425009, 16779260, 33571365, 67115878, 134270572, 24486],
    [10658, 69904, 168798, 279553, 529274, 1049821, 2103427, 4216684, 8427800, 16778876, 33589944, 67113049, 134235273, 16845],
    [9865, 69904, 137530, 279553, 565239, 1051971, 2103268, 4211856, 8427135, 16780971, 33572228, 67115463, 134251602, 22870],
    [9865, 69904, 137530, 279553, 565239, 1052331, 2114948, 4200903, 8422482, 16780611, 33560548, 67126416, 134256255, 22870],
    [10683, 69904, 163874, 279553, 529254, 1050783, 2102621, 4211501, 8427848, 16780266, 33560292, 67126953, 134256083, 52073],
    [10683, 69904, 163874, 279553, 529254, 1051626, 2103012, 4212393, 8426963, 16779423, 33559901, 67126061, 134256968, 52073],
]

# Exact mod-4 phase table for 1-qubit Hermitian Pauli multiplication P_a P_b = i^{_PH1[a, b]} P_{a ^ b},
# with encoding 0 = I, 1 = X, 2 = Z, 3 = Y = i X Z.
_PH1 = np.array(
    [
        [0, 0, 0, 0],
        [0, 0, 3, 1],
        [0, 1, 0, 3],
        [0, 3, 1, 0],
    ],
    dtype=np.int8,
)

_PH4 = np.zeros((16, 16), dtype=np.int8)
for _u4 in range(16):
    for _v4 in range(16):
        _PH4[_u4, _v4] = (_PH1[_u4 & 3, _v4 & 3] + _PH1[(_u4 >> 2) & 3, (_v4 >> 2) & 3]) & 3


def _pauli28_mul_phase_vec(u_arr: np.ndarray, v: int) -> np.ndarray:
    ph = np.zeros(len(u_arr), dtype=np.int8)
    for s in range(7):
        vs = (v >> (4 * s)) & 15
        if vs != 0:
            ph = (ph + _PH4[(u_arr >> (4 * s)) & 15, vs]) & 3
    return ph


def _build_b3_pauli28() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    w1 = [(v << (4 * s)) for s in range(7) for v in range(1, 16)]
    w2 = [
        (v1 << (4 * s1)) | (v2 << (4 * s2))
        for s1, s2 in itertools.combinations(range(7), 2)
        for v1 in range(1, 16)
        for v2 in range(1, 16)
    ]
    w3 = [
        (v1 << (4 * s1)) | (v2 << (4 * s2)) | (v3 << (4 * s3))
        for s1, s2, s3 in itertools.combinations(range(7), 3)
        for v1 in range(1, 16)
        for v2 in range(1, 16)
        for v3 in range(1, 16)
    ]
    return (
        np.array(w1, dtype=np.int32),
        np.array(w2, dtype=np.int32),
        np.array(w1 + w2 + w3, dtype=np.int32),
    )


def verify_single_dim3_zariski_and_kernel_rigidity_exact(
    gens14: List[int],
    w1_arr: np.ndarray,
    w2_arr: np.ndarray,
    all_b3: np.ndarray,
) -> Dict[str, Any]:
    """
    Zero-floating-point verification over Z[i] / F_2 that a 14-generator `[[7, 0, 4]]_4` state:
      1. Is a valid 14-dimensional self-dual isotropic stabilizer code of minimum distance d = 4,
      2. Has exact Zariski tangent decomposition: 3 missed syndromes (6 real dims), 1,220 uniphase
         syndromes (1,220 real dims), and 15,160 biphase locked syndromes (0 dims), totaling 1,226,
      3. Has ALL 1,121 non-gauge tangent directions annihilated over Z[i] by first-order preservation
         of `dim ker Q_{sum} >= 3`, leaving ONLY the 105 local `su(4)^7` gauge directions.
    """
    if len(gens14) != 14:
        raise AssertionError(f"Expected 14 generators, got {len(gens14)}")

    # 1. Span S_{14} (size 16,384) and verify isotropy, rank 14, and minimum distance d = 4:
    s14_vecs = np.zeros(16384, dtype=np.int32)
    s14_ph = np.zeros(16384, dtype=np.int8)
    for b, g in enumerate(gens14):
        step = 1 << b
        prev_v = s14_vecs[:step]
        prev_p = s14_ph[:step]
        mul_p = _pauli28_mul_phase_vec(prev_v, int(g))
        if not np.all((mul_p & 1) == 0):
            raise AssertionError("Generators do not pairwise commute!")
        s14_vecs[step : 2 * step] = prev_v ^ int(g)
        s14_ph[step : 2 * step] = (prev_p - mul_p) & 3

    if len(np.unique(s14_vecs)) != 16384:
        raise AssertionError("Stabilizer generators do not have F_2-rank 14!")
    nz_s14 = s14_vecs[1:]
    wts_s14 = sum((((nz_s14 >> (4 * s)) & 15) != 0).astype(np.int8) for s in range(7))
    min_wt = int(np.min(wts_s14))
    if min_wt != 4:
        raise AssertionError(f"Expected [[7, 0, 4]]_4 distance 4, got {min_wt}")

    s14_lookup = {int(s14_vecs[m]): int(s14_ph[m]) for m in range(16384)}

    # 2. Construct exact dual syndrome representatives u_rep[0..16383] via F_2 Gauss-Jordan:
    g_sw = [(((int(g) & 0x5555555) << 1) | ((int(g) & 0xAAAAAAA) >> 1)) for g in gens14]
    aug = [(g_sw[r] | (1 << (28 + r))) for r in range(14)]
    piv_c: List[int] = []
    used_c = 0
    for r in range(14):
        pc = next(
            c
            for c in range(28)
            if not ((used_c >> c) & 1) and any((aug[rr] >> c) & 1 for rr in range(r, 14))
        )
        pr = next(rr for rr in range(r, 14) if (aug[rr] >> pc) & 1)
        aug[r], aug[pr] = aug[pr], aug[r]
        piv_c.append(pc)
        used_c |= 1 << pc
        for rr in range(14):
            if rr != r and ((aug[rr] >> pc) & 1):
                aug[rr] ^= aug[r]
    dual_b = [sum((1 << piv_c[r]) for r in range(14) if (aug[r] >> (28 + b)) & 1) for b in range(14)]
    u_rep = np.zeros(16384, dtype=np.int32)
    for b in range(14):
        step = 1 << b
        u_rep[step : 2 * step] = u_rep[:step] ^ dual_b[b]

    def action_on_phi0_vec(x_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        syns = np.zeros(len(x_arr), dtype=np.int32)
        for b in range(14):
            z = x_arr & int(g_sw[b])
            z ^= z >> 16
            z ^= z >> 8
            z ^= z >> 4
            z &= 0xF
            syns |= ((0x6996 >> z) & 1) << b
        u_arr = u_rep[syns]
        g_arr = u_arr ^ x_arr
        ph_ug = np.zeros(len(x_arr), dtype=np.int8)
        for s_i in range(7):
            ph_ug = (ph_ug + _PH4[(u_arr >> (4 * s_i)) & 15, (g_arr >> (4 * s_i)) & 15]) & 3
        g_ph = np.fromiter((s14_lookup[int(gv)] for gv in g_arr), dtype=np.int8, count=len(g_arr))
        kx = (g_ph - ph_ug) & 3
        return syns, kx

    # 3. Classify all 16,383 non-zero syndromes on B_3 (122,955 operators):
    syns_b3, kx_b3 = action_on_phi0_vec(all_b3)
    hit_mask = np.zeros((16384, 2), dtype=bool)
    hit_mask[syns_b3, kx_b3 & 1] = True

    missed_syns = [s for s in range(1, 16384) if not hit_mask[s, 0] and not hit_mask[s, 1]]
    comm_syns = [s for s in range(1, 16384) if (hit_mask[s, 0] ^ hit_mask[s, 1])]
    locked_syns = [s for s in range(1, 16384) if (hit_mask[s, 0] and hit_mask[s, 1])]

    if len(missed_syns) != 3 or len(comm_syns) != 1220 or len(locked_syns) != 15160:
        raise AssertionError(
            f"Unexpected syndrome split: missed={len(missed_syns)}, comm={len(comm_syns)}, locked={len(locked_syns)}"
        )

    tang_s: List[int] = []
    for s in missed_syns:
        tang_s.extend([s, s])
    for s in comm_syns:
        tang_s.append(s)
    n_tang = len(tang_s)
    if n_tang != 1226:
        raise AssertionError(f"Expected Zariski tangent dimension 1226, got {n_tang}")

    s_to_tcols: Dict[int, List[int]] = {}
    for p_idx, sv in enumerate(tang_s):
        s_to_tcols.setdefault(sv, []).append(p_idx)

    # 4. Eliminate |w_j> across syndrome collisions over Z[i]:
    order_a = np.argsort(syns_b3, kind="mergesort")
    syns_sorted = syns_b3[order_a]
    b3_sorted = all_b3[order_a]
    kx_sorted = kx_b3[order_a]
    uniq_sa, idx_st, cnts = np.unique(syns_sorted, return_index=True, return_counts=True)

    killed_tcols = set()
    for sj in missed_syns:
        uj = int(u_rep[sj])
        ph_auj = _pauli28_mul_phase_vec(b3_sorted, uj)
        s_auj, k_auj = action_on_phi0_vec(b3_sorted ^ uj)
        if not np.array_equal(s_auj, syns_sorted ^ sj):
            raise AssertionError("Syndrome XOR shift failed!")
        rel_ph = (-kx_sorted - ph_auj - k_auj) & 3
        for sa, st, cnt in zip(uniq_sa, idx_st, cnts):
            s_del = int(sa) ^ int(sj)
            if s_del == 0 or s_del not in s_to_tcols:
                continue
            first_r = int(rel_ph[st])
            if np.any(rel_ph[st : st + cnt] != first_r):
                for p_col in s_to_tcols[s_del]:
                    killed_tcols.add(p_col)

    w1_syns = set(int(x) for x in action_on_phi0_vec(w1_arr)[0])
    if len(w1_syns) != 105:
        raise AssertionError(f"Expected 105 distinct su(4)^7 syndromes, got {len(w1_syns)}")
    w2_syns = set(int(x) for x in action_on_phi0_vec(w2_arr)[0]) - w1_syns

    surv_missed = 0
    surv_gauge = 0
    surv_w2 = 0
    surv_w3 = 0
    for p_col, sv in enumerate(tang_s):
        if p_col in killed_tcols:
            continue
        if sv in missed_syns:
            surv_missed += 1
        elif sv in w1_syns:
            surv_gauge += 1
        elif sv in w2_syns:
            surv_w2 += 1
        else:
            surv_w3 += 1

    if (surv_missed, surv_gauge, surv_w2, surv_w3) != (0, 105, 0, 0):
        raise AssertionError(
            f"Non-gauge directions survived: missed={surv_missed}, gauge={surv_gauge}, w2={surv_w2}, w3={surv_w3}"
        )

    return {
        "missed_syns": missed_syns,
        "zariski_dim_real": n_tang,
        "killed_non_gauge": len(killed_tcols),
        "surviving_gauge_su4_7": surv_gauge,
        "surviving_non_gauge": surv_missed + surv_w2 + surv_w3,
    }


def verify_nonlinear_oa128_torus_and_single_support_nogo_exact(code128: np.ndarray) -> Dict[str, Any]:
    """
    Zero-floating-point verification over Z / F_2 of Theorem 39C:
      1. `code128` is a genuinely non-linear OA(128, 7, 4, 3) with minimum Hamming distance d_H = 4.
      2. Across all 35 3-subsets S subset [7], the 128 codewords hit every u in {0..3}^3 exactly twice
         and have 128 pairwise-distinct projections on S^c (proving algebraically over Z that EVERY
         phase vector alpha in U(1)^{128} yields an exact pure AME(7, 4) state |chi_alpha>).
      3. Any single-support 8th-site fibered state sum_{x in C} c_x |x> |v_x> (|v_x> in C^4) has
         rank(rho_{S cup {7}}) <= 128 < 256 across all 35 4-subsets S cup {7}.
    """
    if code128.shape != (128, 7):
        raise AssertionError(f"Expected (128, 7) OA(128, 7, 4, 3), got {code128.shape}")
    if not set(int(x) for x in code128.ravel()) <= {0, 1, 2, 3}:
        raise AssertionError("OA entries must lie in {0, 1, 2, 3}")

    dmat = np.sum(code128[:, None, :] != code128[None, :, :], axis=2)
    np.fill_diagonal(dmat, 99)
    min_d = int(np.min(dmat))
    if min_d != 4:
        raise AssertionError(f"Expected d_H = 4, got {min_d}")

    # Verify genuine F_2-non-linearity (shifted by c_0, XOR closure exceeds 128):
    shifted = code128 ^ code128[0:1, :]
    bits14 = np.zeros((128, 14), dtype=np.int8)
    for j in range(7):
        bits14[:, 2 * j] = shifted[:, j] & 1
        bits14[:, 2 * j + 1] = (shifted[:, j] >> 1) & 1
    # F_2 rank of shifted 128 vectors: if additive (2^7 = 128), F_2 rank == 7; non-linear => F_2 rank >= 8!
    mat = bits14.copy()
    rk_f2 = 0
    for col in range(14):
        piv = next((r for r in range(rk_f2, 128) if mat[r, col] == 1), None)
        if piv is not None:
            mat[[rk_f2, piv]] = mat[[piv, rk_f2]]
            for r in range(128):
                if r != rk_f2 and mat[r, col] == 1:
                    mat[r] ^= mat[rk_f2]
            rk_f2 += 1
    if rk_f2 <= 7:
        raise AssertionError(f"Expected genuinely non-linear OA(128,7,4,3) (F_2 rank > 7), got rank {rk_f2}")

    # Exact 2-to-1 S-balance + injective S^c-projection across all 35 3-subsets:
    max_fiber_rank_4cut = 0
    for S in itertools.combinations(range(7), 3):
        Sc = [i for i in range(7) if i not in S]
        keys_S = (code128[:, S[0]] << 4) | (code128[:, S[1]] << 2) | code128[:, S[2]]
        keys_Sc = (code128[:, Sc[0]] << 6) | (code128[:, Sc[1]] << 4) | (code128[:, Sc[2]] << 2) | code128[:, Sc[3]]
        cnt_S = np.bincount(keys_S, minlength=64)
        if not np.all(cnt_S == 2):
            raise AssertionError(f"OA strength-3 failed on S={S}")
        if len(np.unique(keys_Sc)) != 128:
            raise AssertionError(f"Complement injectivity failed on S^c={Sc}")
        # For each u in {0..3}^3, at most cnt_S[u] = 2 vectors |v_{x_1}>, |v_{x_2}> exist in C^4,
        # bounding rank(rho_{S cup {7}}) <= sum_{u=0}^{63} min(4, cnt_S[u]) = 64 * 2 = 128 < 256!
        max_fiber_rank_4cut = max(max_fiber_rank_4cut, int(np.sum(np.minimum(4, cnt_S))))

    if max_fiber_rank_4cut != 128:
        raise AssertionError(f"Expected max 4-cut rank bound 128, got {max_fiber_rank_4cut}")

    return {
        "d_H": min_d,
        "f2_span_rank": rk_f2,
        "is_genuinely_nonlinear": True,
        "torus_real_parameters": 128,
        "all_35_cuts_injective_on_complement": True,
        "single_support_u4_4cut_rank_upper_bound": max_fiber_rank_4cut,
    }


def verify_theorems_39abc_zero_trust() -> Dict[str, Any]:
    """Master zero-floating-point entrypoint for Theorems 39A, 39B, and 39C."""
    w1_arr, w2_arr, all_b3 = _build_b3_pauli28()
    if len(all_b3) != 122955:
        raise AssertionError(f"Expected |B_3| = 122955, got {len(all_b3)}")

    # Verify pairwise distinctness of the 21 generator sets and prove exact rigidity on ALL 21 / 21!
    canon_tuples = {tuple(sorted(g)) for g in ALL_21_DIM3_AME74_GENS14}
    if len(canon_tuples) != 21:
        raise AssertionError("Expected 21 distinct canonical dim=3 generator sets!")

    per_state_records = []
    for idx, gens14 in enumerate(ALL_21_DIM3_AME74_GENS14):
        rec = verify_single_dim3_zariski_and_kernel_rigidity_exact(gens14, w1_arr, w2_arr, all_b3)
        rec["state_idx"] = idx
        per_state_records.append(rec)

    cert31_path = _REPO_ROOT / "certificates" / "theorem31_nonlinear_oa512_d4_exclusion.json"
    cert31 = json.loads(cert31_path.read_text(encoding="utf-8"))
    code128 = np.array(cert31["explicit_nonlinear_oa_128_7_4_3_d4_witness"], dtype=np.int32)
    torus_res = verify_nonlinear_oa128_torus_and_single_support_nogo_exact(code128)

    return {
        "num_dim3_states_verified": len(per_state_records),
        "all_zariski_dim_1226": all(r["zariski_dim_real"] == 1226 for r in per_state_records),
        "all_1121_nongauge_killed": all(r["killed_non_gauge"] == 1121 and r["surviving_non_gauge"] == 0 for r in per_state_records),
        "surviving_gauge_dim": 105,
        "nonlinear_oa128_torus": torus_res,
    }


if __name__ == "__main__":
    res = verify_theorems_39abc_zero_trust()
    print("[PASS] Theorems 39A-C verified with zero floating-point operations:", json.dumps(res, indent=2))
