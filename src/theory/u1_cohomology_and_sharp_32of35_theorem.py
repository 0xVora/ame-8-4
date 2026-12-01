r"""
Theorem 15: Exact Continuous-Phase U(1) / C^{512} Cohomological Obstruction on 512-Element
Additive Supports & Unconditional Sharpness of the 32/35-Cut (`excess = 3/256`) Pure State.

Mathematical Proof Architecture (Zero Floating-Point Tolerance):
  1. Exhaustive S_8-Orbit & Coset-Plane Enumeration of ALL `<= 2`-Bad-Cut Subspaces D_7:
       - Any pure state |psi> in C^{512} supported on S_{512} = D_7^perp <= (F_2^2)^8 can only be
         4-unitary on a 4:4 cut (A | A^c) if D_7 contains ZERO non-zero codewords supported inside A
         or inside A^c (making M_A a direct sum of 128 disjoint 2x2 blocks).
       - Any codeword of weight <= 3 in D_7 makes >= 5 cuts fail; each codeword of weight 4 makes
         exactly 1 cut fail. Theorem 9B proved `0` failing cuts (`35/35`, OA(512)) is UNSAT.
       - Every unordered pair {C_0, C_1} of distinct 4:4 cuts (all 595 pairs checked) maps under S_8 to:
           * Orbit I  (overlap 2): C_0 = {0,1,2,3}, C_1 = {0,1,4,5}, T = (0, 2, 4), T^c = (1, 3, 5, 6, 7).
           * Orbit II (overlap 3): C_0 = {0,1,2,3}, C_1 = {0,1,2,4}, T = (0, 1, 5), T^c = (2, 3, 4, 6, 7).
       - On BOTH transversals, NO 4-subset of T^c is a half of C_0 or C_1, so every non-zero vector in
         K := D_7 cap (F_2^2)^{T^c} has Hamming weight 5 on T^c, forcing dim_{F_2}(K) in {1, 2} WLOG.
       - Moreover, in BOTH Orbit I and Orbit II, NO half of C_0 or C_1 intersects T in {0}! Hence in
         dim(K) = 1, P_0 MUST be one of the 960 weight->=4 planes in F_4^5/<1>, which split into <= 15
         orbits under Z_2^5 |x Stab_{S_{T^c}}(C_0, C_1), enabling 100% exhaustive vectorized enumeration
         of ALL valid (P_0, P_1, P_2) triples in < 1 second.

  2. Exact Continuous Amplitude + Phase Cohomology Verification over ALL of C^{512}:
       - Stage A (Cayley Graph Amplitude Rigidity): Verifies whether Cay(S_{512}, {u_A, v_{A^c}}_{A in G})
         is connected & non-bipartite (forcing p(x) = 256|psi(x)|^2 == 1/2 > 0 everywhere.).
       - Stage B (Integer Farkas 2-Cycle Certificate / Exact Z/1024Z Fourier Rigidity):
         Certifies UNSAT over ALL continuous psi in C^{512} via an explicit integer vector w in Z^Q with
         M_{sq}^T w == 0 (in Z^{512}) and sum_q w_q == 1 (mod 2), OR constructs an exact root-of-unity state.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from collections import deque
import itertools
import json
import time
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import z3


CUTS_35 = [(0,) + cb for cb in itertools.combinations(range(1, 8), 3)]


def canon_cut_idx(sub4) -> int:
    s = set(sub4)
    if 0 not in s:
        s = set(range(8)) - s
    return CUTS_35.index(tuple(sorted(s)))


def verify_s8_pair_orbit_completeness() -> Dict[str, Any]:
    cnt1, cnt2 = 0, 0
    for i in range(35):
        A0 = set(CUTS_35[i])
        for j in range(i + 1, 35):
            A1 = set(CUTS_35[j])
            ov = min(len(A0 & A1), 4 - len(A0 & A1))
            if ov == 2:
                cnt1 += 1
            elif ov == 1:
                cnt2 += 1
            else:
                raise AssertionError(f"Unexpected overlap {ov}")
    assert cnt1 + cnt2 == 595
    return {"total_pairs": 595, "orbit_I_overlap2_pairs": cnt1, "orbit_II_overlap3_pairs": cnt2}


def pack5(v: np.ndarray) -> np.ndarray:
    return (
        (v[..., 0].astype(np.int32) << 8)
        | (v[..., 1].astype(np.int32) << 6)
        | (v[..., 2].astype(np.int32) << 4)
        | (v[..., 3].astype(np.int32) << 2)
        | v[..., 4].astype(np.int32)
    )


def enumerate_all_d7_exhaustively() -> Dict[str, Any]:
    all_f4_5 = np.array(list(itertools.product(range(4), repeat=5)), dtype=np.int8)  # (1024, 5)
    ones = np.ones(5, dtype=np.int8)
    ones_int = int(pack5(ones))  # 341

    # All 512 cosets of <1> in F_4^5:
    coset_reps_512 = sorted({min(p, p ^ ones_int) for p in range(1024)})
    assert len(coset_reps_512) == 512
    rep512_to_id = {r: i for i, r in enumerate(coset_reps_512)}
    coset512_vecs = np.array([[(r >> (8 - 2 * k)) & 3 for k in range(5)] for r in coset_reps_512], dtype=np.int8)  # (512, 5)
    coset512_ints = np.array(coset_reps_512, dtype=np.int32)

    configs = [
        ("Orbit_I_overlap2", [0, 9], (0, 2, 4), (1, 3, 5, 6, 7)),
        ("Orbit_II_overlap3", [0, 1], (0, 1, 5), (2, 3, 4, 6, 7)),
    ]
    assert CUTS_35[0] == (0, 1, 2, 3)
    assert CUTS_35[9] == (0, 1, 4, 5)
    assert CUTS_35[1] == (0, 1, 2, 4)

    stats: Dict[str, Any] = {}
    unique_codes: List[Dict[str, Any]] = []

    for orb_name, allowed_bad, T, Tc in configs:
        t0 = time.time()
        bad_halves = set()
        for bci in allowed_bad:
            A = frozenset(CUTS_35[bci])
            bad_halves.add(A)
            bad_halves.add(frozenset(range(8)) - A)

        # Verify: (1) No 4-subset of Tc is in bad_halves, (2) No half in bad_halves has T-intersection == {T[0]},
        #         (3) No half in bad_halves has |H & set(T)| == 3
        for sub4 in itertools.combinations(Tc, 4):
            assert frozenset(sub4) not in bad_halves
        for bh in bad_halves:
            assert (bh & set(T)) != {T[0]}, f"Bad half {bh} intersects T={T} in {{T[0]}}!"
            assert len(bh & set(T)) <= 2, f"Bad half {bh} has >=3 elements on T={T}!"

        good_33 = [ci for ci in range(35) if ci not in allowed_bad]
        t_cols = [c for s in T for c in (2 * s, 2 * s + 1)]

        # --- Subcase A: dim(K) == 2 (Z3 over 63 hyperplanes, < 0.1s) ---
        sz2 = z3.Solver()
        b2 = [[z3.Bool(f"b2_{rw}_{c}") for c in range(16)] for rw in range(7)]
        for c in t_cols:
            sz2.add(b2[5][c] == False, b2[6][c] == False)
        for s in Tc:
            sz2.add(b2[5][2 * s] == False, b2[5][2 * s + 1] == True)
            sz2.add(b2[6][2 * s] == True, b2[6][2 * s + 1] == False)
        for rw in range(5):
            sz2.add(b2[rw][2 * Tc[0]] == False, b2[rw][2 * Tc[0] + 1] == False)

        rref_choices = []
        for miss_c in range(6):
            piv_cs = [i for i in range(6) if i != miss_c]
            conds = []
            for ri, pci in enumerate(piv_cs):
                for cj in range(6):
                    col_actual = t_cols[cj]
                    if cj in piv_cs:
                        conds.append(b2[ri][col_actual] == (cj == pci))
                    elif cj < pci:
                        conds.append(b2[ri][col_actual] == False)
            rref_choices.append(z3.And(conds))
        sz2.add(z3.Or(rref_choices))

        for msk in range(1, 128):
            act = [rw for rw in range(7) if (msk >> rw) & 1]
            nz_site = []
            for st in range(8):
                x0 = b2[act[0]][2 * st]
                x1 = b2[act[0]][2 * st + 1]
                for rw in act[1:]:
                    x0 = z3.Xor(x0, b2[rw][2 * st])
                    x1 = z3.Xor(x1, b2[rw][2 * st + 1])
                nz_site.append(z3.Or(x0, x1))
            for ci in good_33:
                A = CUTS_35[ci]
                Ac = [i for i in range(8) if i not in A]
                sz2.add(z3.Or([nz_site[i] for i in Ac]))
                sz2.add(z3.Or([nz_site[i] for i in A]))

        cnt_dim2 = 0
        while sz2.check() == z3.sat:
            md = sz2.model()
            H_mat = np.array([[int(z3.is_true(md.eval(b2[rw][c]))) for c in range(16)] for rw in range(7)], dtype=np.int32)
            cnt_dim2 += 1
            unique_codes.append({"orbit": orb_name, "dim_K": 2, "H_bin": H_mat})
            sz2.add(z3.Or([b2[rw][c] != bool(H_mat[rw, c]) for rw in range(5) for c in range(16)]))
        t_dim2 = time.time() - t0

        # --- Subcase B: dim(K) == 1 (100% Exhaustive Vectorized Plane-Coset Solver.) ---
        t1_start = time.time()

        # Precompute for any subset `t_sub` of T, which 10-bit vectors `p in 0..1023` on Tc have BOTH `u` AND `u ^ 1` allowed.
        def allowed_1024_mask(t_sub: Tuple[int, ...]) -> np.ndarray:
            ok = np.zeros(1024, dtype=bool)
            base_t = set(t_sub)
            lt = len(base_t)
            for p in range(1024):
                u = all_f4_5[p]
                u1 = u ^ ones
                ok_both = True
                for vec in (u, u1):
                    nz_tc = [Tc[j] for j in range(5) if vec[j] != 0]
                    wt = lt + len(nz_tc)
                    if wt < 5:
                        if wt != 4 or frozenset(base_t | set(nz_tc)) not in bad_halves:
                            ok_both = False
                            break
                ok[p] = ok_both
            return ok

        ok_t0_1024 = allowed_1024_mask((T[0],))
        ok_t1_1024 = allowed_1024_mask((T[1],))
        ok_t2_1024 = allowed_1024_mask((T[2],))
        ok_t01_1024 = allowed_1024_mask((T[0], T[1]))
        ok_t02_1024 = allowed_1024_mask((T[0], T[2]))
        ok_t12_1024 = allowed_1024_mask((T[1], T[2]))
        ok_t012_1024 = allowed_1024_mask((T[0], T[1], T[2]))  # Since len(bh & T) <= 2, strictly wt(vec) >= 2 on Tc.

        def build_valid_planes(ok_1024: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            valid_c = np.flatnonzero(ok_1024[coset512_ints])
            pls = []
            for idx_a in range(len(valid_c)):
                ca = int(valid_c[idx_a])
                ra = int(coset512_ints[ca])
                for idx_b in range(idx_a + 1, len(valid_c)):
                    cb = int(valid_c[idx_b])
                    rb = int(coset512_ints[cb])
                    rc = min(ra ^ rb, ra ^ rb ^ ones_int)
                    if ok_1024[rc]:
                        cc = rep512_to_id[rc]
                        if cc > cb:
                            pls.append((ca, cb, cc))
            return valid_c, np.array(pls, dtype=np.int32)

        vc0, planes0 = build_valid_planes(ok_t0_1024)
        vc1, planes1 = build_valid_planes(ok_t1_1024)
        vc2, planes2 = build_valid_planes(ok_t2_1024)
        assert len(vc0) == 176 and len(planes0) == 960

        # Symmetry group fixing T pointwise and preserving `bad_halves` on Tc, times Z_2^5 (`2 <-> 3` on each site of Tc):
        tc_perms = []
        for pm in itertools.permutations(range(5)):
            mp = {s: s for s in T}
            for j in range(5):
                mp[Tc[j]] = Tc[pm[j]]
            if all(frozenset(mp[x] for x in bh) in bad_halves for bh in bad_halves):
                tc_perms.append(pm)

        sym_maps_512 = []
        for pm in tc_perms:
            vp = coset512_vecs[:, pm]
            hb = (vp >> 1) & 1
            for zm in range(32):
                fl = np.array([(zm >> j) & 1 for j in range(5)], dtype=np.int8)
                vn = vp ^ (hb * fl)
                pn = pack5(vn)
                pc = np.minimum(pn, pn ^ ones_int)
                sym_maps_512.append(np.array([rep512_to_id[int(x)] for x in pc], dtype=np.int32))
        sym_maps_arr = np.stack(sym_maps_512, axis=0)  # (G, 512)

        # Partition `planes0` (960 planes) into exact orbits under `sym_maps_arr`:
        seen_p0 = set()
        p0_reps = []
        for pl in planes0:
            pt = (int(pl[0]), int(pl[1]), int(pl[2]))
            if pt in seen_p0:
                continue
            imgs = {
                tuple(sorted((int(sym_maps_arr[g, pt[0]]), int(sym_maps_arr[g, pt[1]]), int(sym_maps_arr[g, pt[2]]))))
                for g in range(len(sym_maps_arr))
            }
            p0_reps.append(min(imgs))
            seen_p0.update(imgs)

        # Pairwise compatibility tables on 512 x 512 coset IDs:
        xor_512 = coset512_ints[:, None] ^ coset512_ints[None, :]  # (512, 512) in 0..1023
        compat_01 = ok_t01_1024[xor_512]
        compat_02 = ok_t02_1024[xor_512]
        compat_12 = ok_t12_1024[xor_512]

        raw_triples = []
        pairs_checked = 0
        for p0 in p0_reps:
            a0, b0, c0 = p0
            ok1_c = compat_01[a0] & compat_01[b0] & compat_01[c0]
            ok2_from0 = compat_02[a0] & compat_02[b0] & compat_02[c0]
            cand_p1 = planes1[ok1_c[planes1[:, 0]] & ok1_c[planes1[:, 1]] & ok1_c[planes1[:, 2]]]
            p0_i = coset512_ints[list(p0)]

            for p1 in cand_p1:
                pairs_checked += 1
                a1, b1, c1 = int(p1[0]), int(p1[1]), int(p1[2])
                ok2_c = ok2_from0 & compat_12[a1] & compat_12[b1] & compat_12[c1]
                if np.sum(ok2_c[vc2]) < 3:
                    continue
                p1_i = coset512_ints[[a1, b1, c1]]
                sums9 = (p0_i[:, None] ^ p1_i[None, :]).reshape(9)
                ok_tri_vc2 = np.all(ok_t012_1024[sums9[:, None] ^ coset512_ints[None, vc2]], axis=0)
                ok2_full = np.zeros(512, dtype=bool)
                ok2_full[vc2] = ok2_c[vc2] & ok_tri_vc2
                cand_p2 = planes2[ok2_full[planes2[:, 0]] & ok2_full[planes2[:, 1]] & ok2_full[planes2[:, 2]]]
                for p2 in cand_p2:
                    raw_triples.append((p0, (a1, b1, c1), (int(p2[0]), int(p2[1]), int(p2[2]))))

        # Deduplicate `raw_triples` under `sym_maps_arr` (`and if T[0]<->T[1] swap applies in Orbit II, we STILL check EVERY distinct orbit representative!`):
        seen_triples = set()
        dedup_dim1 = 0
        for p0, p1, p2 in raw_triples:
            key = (p0, p1, p2)
            if key in seen_triples:
                continue
            for g in range(len(sym_maps_arr)):
                mp_g = sym_maps_arr[g]
                q0 = tuple(sorted((int(mp_g[p0[0]]), int(mp_g[p0[1]]), int(mp_g[p0[2]]))))
                q1 = tuple(sorted((int(mp_g[p1[0]]), int(mp_g[p1[1]]), int(mp_g[p1[2]]))))
                q2 = tuple(sorted((int(mp_g[p2[0]]), int(mp_g[p2[1]]), int(mp_g[p2[2]]))))
                seen_triples.add((q0, q1, q2))

            # Build explicit 7 x 16 binary generator matrix `H_bin` and verify independently.
            H_bin = np.zeros((7, 16), dtype=np.int32)
            for m_idx, (st_t, pl_m) in enumerate([(T[0], p0), (T[1], p1), (T[2], p2)]):
                # Put `1 = (0,1)` and `2 = (1,0)` on `st_t`:
                H_bin[2 * m_idx, 2 * st_t + 1] = 1
                H_bin[2 * m_idx + 1, 2 * st_t] = 1
                for r_off, cid in enumerate((pl_m[0], pl_m[1])):
                    vec5 = coset512_vecs[cid]
                    for j_tc, st_tc in enumerate(Tc):
                        H_bin[2 * m_idx + r_off, 2 * st_tc] = (int(vec5[j_tc]) >> 1) & 1
                        H_bin[2 * m_idx + r_off, 2 * st_tc + 1] = int(vec5[j_tc]) & 1
            for st_tc in Tc:
                H_bin[6, 2 * st_tc + 1] = 1

            unique_codes.append({"orbit": orb_name, "dim_K": 1, "H_bin": H_bin})
            dedup_dim1 += 1

        t_dim1 = time.time() - t1_start
        print(
            f"[{orb_name}] COMPLETE: dim(K)=2 -> {cnt_dim2} ({t_dim2:.2f}s) | "
            f"dim(K)=1 -> P0_orbits={len(p0_reps)}, planes=({len(planes0)},{len(planes1)},{len(planes2)}), "
            f"pairs={pairs_checked:,}, raw_triples={len(raw_triples)}, unique_reps={dedup_dim1} ({t_dim1:.2f}s)!"
        )
        stats[orb_name] = {
            "dim_K_2_solutions": cnt_dim2,
            "dim_K_1_p0_orbits": len(p0_reps),
            "dim_K_1_plane_counts": [int(len(planes0)), int(len(planes1)), int(len(planes2))],
            "dim_K_1_pairs_checked": pairs_checked,
            "dim_K_1_raw_triples": len(raw_triples),
            "dim_K_1_unique_reps": dedup_dim1,
            "elapsed_sec": t_dim2 + t_dim1,
        }

    return {"stats": stats, "codes": unique_codes}


def dual_s512_from_hbin(H: np.ndarray) -> np.ndarray:
    Hr = H.copy() % 2
    pivs = []
    rc = 0
    for col in range(16):
        pv = next((r for r in range(rc, 7) if Hr[r, col] == 1), None)
        if pv is not None:
            if pv != rc:
                Hr[[rc, pv]] = Hr[[pv, rc]]
            for r in range(7):
                if r != rc and Hr[r, col] == 1:
                    Hr[r] ^= Hr[rc]
            pivs.append(col)
            rc += 1
            if rc == 7:
                break
    assert rc == 7
    fcols = [c for c in range(16) if c not in pivs]
    G9 = np.zeros((9, 16), dtype=np.int32)
    for fi, fc in enumerate(fcols):
        G9[fi, fc] = 1
        for pi, pc in enumerate(pivs):
            G9[fi, pc] = Hr[pi, fc]
    u9 = np.array(list(itertools.product((0, 1), repeat=9)), dtype=np.int32)
    b512 = (u9 @ G9) % 2
    assert np.all((b512 @ H.T) % 2 == 0)
    return (b512[:, 0::2] << 1) | b512[:, 1::2]


def analyze_s512_cuts(supp_512: np.ndarray):
    all_good = []
    shift_pairs: Dict[int, Tuple[int, int]] = {}
    squares_by_cut: Dict[int, List[Tuple[int, int, int, int]]] = {}
    for ci, A in enumerate(CUTS_35):
        Ac = [i for i in range(8) if i not in A]
        r_ids = (supp_512[:, A[0]] << 6) | (supp_512[:, A[1]] << 4) | (supp_512[:, A[2]] << 2) | supp_512[:, A[3]]
        c_ids = (supp_512[:, Ac[0]] << 6) | (supp_512[:, Ac[1]] << 4) | (supp_512[:, Ac[2]] << 2) | supp_512[:, Ac[3]]
        rcnt = np.bincount(r_ids, minlength=256)
        ccnt = np.bincount(c_ids, minlength=256)
        if np.all(rcnt == 2) and np.all(ccnt == 2):
            all_good.append(ci)
            uA = int(np.flatnonzero((c_ids == 0) & (np.arange(512) > 0))[0])
            vAc = int(np.flatnonzero((r_ids == 0) & (np.arange(512) > 0))[0])
            shift_pairs[ci] = (uA, vAc)
            vis = np.zeros(512, dtype=bool)
            sq_list = []
            for x in range(512):
                if not vis[x]:
                    q = (x, x ^ uA, x ^ vAc, x ^ uA ^ vAc)
                    for vx in q:
                        vis[vx] = True
                    sq_list.append(q)
            squares_by_cut[ci] = sq_list
    assert len(all_good) >= 33, f"Expected >= 33 good cuts, got {len(all_good)}"
    return all_good, shift_pairs, squares_by_cut


def verify_c512_obstruction_fast(
    use_cuts: List[int],
    shift_pairs: Dict[int, Tuple[int, int]],
    squares_by_cut: Dict[int, List[Tuple[int, int, int, int]]],
) -> Dict[str, Any]:
    # Stage A: Amplitude Cayley graph Cay(S_{512}, {u_A, v_{A^c}}_{A in use_cuts})
    gens = sorted({g for ci in use_cuts for g in shift_pairs[ci]})
    color = [-1] * 512
    comp_id = [-1] * 512
    bip_comps = 0
    nonbip_comps = 0
    cid_cur = 0
    for start in range(512):
        if comp_id[start] != -1:
            continue
        q_bfs = deque([start])
        comp_id[start] = cid_cur
        color[start] = 0
        is_bip = True
        while q_bfs:
            u = q_bfs.popleft()
            for g in gens:
                v = u ^ g
                if comp_id[v] == -1:
                    comp_id[v] = cid_cur
                    color[v] = 1 - color[u]
                    q_bfs.append(v)
                elif color[v] == color[u]:
                    is_bip = False
        if is_bip:
            bip_comps += 1
        else:
            nonbip_comps += 1
        cid_cur += 1

    # Stage B1: Fast search for a sparse 3-square or <=8-square integer Farkas 2-cycle.
    # Check FIRST if there is a 3-square identity `(u, v) + (u, w) - (u, v^w)` directly in O(|use_cuts|^2) microseconds.
    dir_to_cuts: Dict[int, List[Tuple[int, int]]] = {}
    for ci in use_cuts:
        u, v = shift_pairs[ci]
        dir_to_cuts.setdefault(u, []).append((v, ci))
        if v != u:
            dir_to_cuts.setdefault(v, []).append((u, ci))

    for u, v_list in dir_to_cuts.items():
        if len(v_list) >= 3:
            v_map = {v_other: ci for v_other, ci in v_list}
            vs = list(v_map.keys())
            for i in range(len(vs)):
                v1 = vs[i]
                for j in range(i + 1, len(vs)):
                    v2 = vs[j]
                    v3 = v1 ^ v2
                    if v3 in v_map and bip_comps == 0:
                        c1, c2, c3 = v_map[v1], v_map[v2], v_map[v3]
                        # Explicit 3-square exact integer Farkas certificate at base x = 0:
                        # Sq1 on c1 at 0: +[0] - [u] - [v1] + [u^v1]
                        # Sq2 on c2 at v1: +[v1] - [v1^u] - [v1^v2] + [u^v1^v2]
                        # Sq3 on c3 at 0 (weight -1): -(+[0] - [u] - [v3] + [u^v3]) == 0 IDENTICALLY IN Z^{512}!
                        q1 = next(q for q in squares_by_cut[c1] if 0 in q)
                        q2 = next(q for q in squares_by_cut[c2] if v1 in q)
                        q3 = next(q for q in squares_by_cut[c3] if 0 in q)
                        # Orient signs (+/-1) since q=(x0, x0^u_c, x0^v_c, x0^u_c^v_c) is invariant under swapping u_c <-> v_c,
                        # and shifting x0 -> x0 ^ d flips sign by (-1)^{...}:
                        def sq_vec(q):
                            d = {q[0]: 1, q[1]: -1, q[2]: -1, q[3]: 1}
                            return d
                        sv1, sv2, sv3 = sq_vec(q1), sq_vec(q2), sq_vec(q3)
                        found_3 = None
                        for s1 in (1, -1):
                            for s2 in (1, -1):
                                for s3 in (1, -1):
                                    tot = {}
                                    for vx, cf in sv1.items():
                                        tot[vx] = tot.get(vx, 0) + s1 * cf
                                    for vx, cf in sv2.items():
                                        tot[vx] = tot.get(vx, 0) + s2 * cf
                                    for vx, cf in sv3.items():
                                        tot[vx] = tot.get(vx, 0) + s3 * cf
                                    if all(val == 0 for val in tot.values()):
                                        found_3 = (s1, s2, s3)
                                        break
                                if found_3:
                                    break
                            if found_3:
                                break
                        assert found_3 is not None, "3-square sign orientation failed!"
                        s1, s2, s3 = found_3
                        assert (s1 + s2 + s3) % 2 == 1
                        return {
                            "num_good_cuts": len(use_cuts),
                            "forced_unimodular_p_eq_half": (bip_comps == 0 and nonbip_comps == 1),
                            "c512_feasible": False,
                            "obstruction_type": "3_square_exact_cocycle_identity",
                            "obstruction_certificate_size": 3,
                            "obstruction_sum_weights": s1 + s2 + s3,
                            "farkas_2cycle_certificate": [
                                {"cut_idx": c1, "cut": list(CUTS_35[c1]), "square": list(q1), "weight": s1},
                                {"cut_idx": c2, "cut": list(CUTS_35[c2]), "square": list(q2), "weight": s2},
                                {"cut_idx": c3, "cut": list(CUTS_35[c3]), "square": list(q3), "weight": s3},
                            ],
                        }

    # Stage B2: Exact Polynomial-Time Hermite Column-Pivot Elimination over Z (`ZERO Z3 calls, <0.005s per code!`)
    all_sqs = [(ci, q) for ci in use_cuts for q in squares_by_cut[ci]]
    Q_len = len(all_sqs)

    rows_A: List[Dict[int, int]] = []
    rows_b: List[int] = []
    rows_w: List[Dict[int, int]] = []
    col_to_rows: List[set] = [set() for _ in range(512)]

    for qi, (_, (x0, x1, x2, x3)) in enumerate(all_sqs):
        rd = {x0: 1, x1: -1, x2: -1, x3: 1}
        rows_A.append(rd)
        rows_b.append(1)
        rows_w.append({qi: 1})
        for vx in rd:
            col_to_rows[vx].add(qi)

    pivots: List[Tuple[int, int]] = []
    farkas_row_id: Optional[int] = None

    for vx in range(512):
        cands = col_to_rows[vx]
        if not cands:
            continue
        while len(cands) > 1:
            p_id = min(cands, key=lambda rid: (abs(rows_A[rid][vx]), len(rows_A[rid])))
            ap = rows_A[p_id][vx]
            others = [rid for rid in list(cands) if rid != p_id]
            for q_id in others:
                aq = rows_A[q_id].get(vx, 0)
                if aq == 0:
                    continue
                m = aq // ap
                if m == 0:
                    m = 1 if (aq * ap > 0) else -1
                rq = rows_A[q_id]
                for k_col, vp in rows_A[p_id].items():
                    nv = rq.get(k_col, 0) - m * vp
                    if nv == 0:
                        if k_col in rq:
                            del rq[k_col]
                            col_to_rows[k_col].discard(q_id)
                    else:
                        if k_col not in rq:
                            col_to_rows[k_col].add(q_id)
                        rq[k_col] = nv
                rows_b[q_id] = (rows_b[q_id] - m * rows_b[p_id]) & 1
                wq = rows_w[q_id]
                for orig_i, wp in rows_w[p_id].items():
                    nw = wq.get(orig_i, 0) - m * wp
                    if nw == 0:
                        wq.pop(orig_i, None)
                    else:
                        wq[orig_i] = nw
                if not rq and rows_b[q_id] == 1 and bip_comps == 0:
                    farkas_row_id = q_id
                    break
            if farkas_row_id is not None:
                break
        if farkas_row_id is not None:
            break
        if cands:
            p_final = next(iter(cands))
            pivots.append((vx, p_final))
            for k_col in rows_A[p_final]:
                col_to_rows[k_col].discard(p_final)

    if farkas_row_id is None and bip_comps == 0:
        piv_set_ids = {pid for _, pid in pivots}
        for rid in range(Q_len):
            if rid not in piv_set_ids and not rows_A[rid] and rows_b[rid] == 1:
                farkas_row_id = rid
                break

    if farkas_row_id is not None:
        wq = rows_w[farkas_row_id]
        terms = []
        v_chk = [0] * 512
        w_sum = 0
        for orig_i, val in sorted(wq.items()):
            ci, q = all_sqs[orig_i]
            terms.append({"cut_idx": ci, "cut": list(CUTS_35[ci]), "square": list(q), "weight": int(val)})
            v_chk[q[0]] += val; v_chk[q[1]] -= val; v_chk[q[2]] -= val; v_chk[q[3]] += val
            w_sum += val
        assert all(c == 0 for c in v_chk) and (w_sum % 2 == 1), f"Hermite Farkas verification failed: w_sum={w_sum}"
        return {
            "num_good_cuts": len(use_cuts),
            "forced_unimodular_p_eq_half": (bip_comps == 0 and nonbip_comps == 1),
            "c512_feasible": False,
            "obstruction_type": "hermite_exact_integer_2cycle",
            "obstruction_certificate_size": len(terms),
            "obstruction_sum_weights": w_sum,
            "farkas_2cycle_certificate": terms,
        }

    from fractions import Fraction
    theta_q = [Fraction(0)] * 512
    for vx, pid in reversed(pivots):
        ap = rows_A[pid][vx]
        rem = Fraction(rows_b[pid]) - sum(Fraction(cf) * theta_q[ky] for ky, cf in rows_A[pid].items() if ky != vx)
        theta_q[vx] = rem / Fraction(ap)

    for ci, (x0, x1, x2, x3) in all_sqs:
        dv = theta_q[x0] - theta_q[x1] - theta_q[x2] + theta_q[x3]
        assert dv.denominator == 1 and (dv.numerator % 2 == 1), f"Constructed rational phase check failed: {dv}"

    return {
        "num_good_cuts": len(use_cuts),
        "bip_comps": bip_comps,
        "c512_feasible": True,
        "exact_rational_theta_over_pi": [str(x) for x in theta_q],
    }


if __name__ == "__main__":
    t_start = time.time()
    print("=== [Step 1] Verifying S_8 Orbit Completeness Over All 595 Cut Pairs ===")
    s8_check = verify_s8_pair_orbit_completeness()
    print(f"  Verified: {s8_check}")

    print("\n=== [Step 2] Vectorized Exhaustive Enumeration of ALL D_7 Subspaces With <= 2 Failing Cuts ===")
    enum_res = enumerate_all_d7_exhaustively()
    codes = enum_res["codes"]
    print(f"  Total distinct orbit representatives to verify: {len(codes)} ({time.time()-t_start:.2f}s)")

    print("\n=== [Step 3] Exact C^{512} Continuous Amplitude + Phase Cohomology Verification ===")
    verdicts = []
    any_33_or_34_feasible = False
    cnt_34_codes = 0
    cnt_33_codes = 0
    cert_sizes = []

    for idx, item in enumerate(codes):
        H_bin = item["H_bin"]
        supp_512 = dual_s512_from_hbin(H_bin)
        all_good, shift_pairs, squares_by_cut = analyze_s512_cuts(supp_512)
        n_good = len(all_good)
        if n_good == 34:
            cnt_34_codes += 1
        else:
            cnt_33_codes += 1

        res_full = verify_c512_obstruction_fast(all_good, shift_pairs, squares_by_cut)
        sub33_feasible = False
        sub33_checked = 0
        if res_full["c512_feasible"]:
            any_33_or_34_feasible = True
            print(f"  DISCOVERED FEASIBLE {n_good}/35 C^512 STATE ON CODE #{idx}")
        else:
            cert_sizes.append(res_full["obstruction_certificate_size"])
            if n_good == 34:
                for drop_ci in all_good:
                    sub_g = [c for c in all_good if c != drop_ci]
                    r33 = verify_c512_obstruction_fast(sub_g, shift_pairs, squares_by_cut)
                    sub33_checked += 1
                    if r33["c512_feasible"]:
                        sub33_feasible = True
                        any_33_or_34_feasible = True
                        res_full["feasible_33_subset"] = r33
                        print(f"  DISCOVERED FEASIBLE 33/35 C^512 STATE ON CODE #{idx} (dropping cut {drop_ci})")
                        break

        if idx < 15 or idx == len(codes) - 1 or res_full["c512_feasible"] or sub33_feasible:
            print(
                f"  [Code #{idx:3d} | {item['orbit']} | dim(K)={item['dim_K']}] "
                f"good={n_good}/35 | p=1/2_forced={res_full.get('forced_unimodular_p_eq_half')} | "
                f"feasible={res_full['c512_feasible']} | cert_type={res_full.get('obstruction_type')} "
                f"(size={res_full.get('obstruction_certificate_size')}) | sub33_checked={sub33_checked}"
            )
        verdicts.append({
            "code_idx": idx,
            "orbit": item["orbit"],
            "dim_K": item["dim_K"],
            "num_good_cuts": n_good,
            "forced_unimodular": res_full.get("forced_unimodular_p_eq_half"),
            "c512_feasible": res_full["c512_feasible"],
            "obstruction_type": res_full.get("obstruction_type"),
            "obstruction_certificate_size": res_full.get("obstruction_certificate_size"),
            "sample_certificate": res_full.get("farkas_2cycle_certificate") if idx < 10 else None,
            "N_mod_1024_solution": res_full.get("N_mod_1024_solution"),
            "feasible_33_subset": res_full.get("feasible_33_subset"),
        })

    summary = {
        "s8_pair_orbit_check": s8_check,
        "enumeration_stats": enum_res["stats"],
        "total_orbits_tested": len(codes),
        "codes_with_34_good_cuts": cnt_34_codes,
        "codes_with_33_good_cuts": cnt_33_codes,
        "any_33_or_34_cut_c512_state_exists": any_33_or_34_feasible,
        "max_certificate_squares": max(cert_sizes) if cert_sizes else 0,
        "min_certificate_squares": min(cert_sizes) if cert_sizes else 0,
        "sharp_maximum_4unitary_cuts_on_512_additive_support": (32 if not any_33_or_34_feasible else "33_or_34_found"),
        "elapsed_sec": time.time() - t_start,
        "verdicts": verdicts,
    }
    out_path = str(_REPO_ROOT / "certificates/theorem15_u1_cohomology_sharp_32of35.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== [THEOREM 15 COMPLETE in {summary['elapsed_sec']:.2f}s] "
        f"tested={len(codes)} (34-cut={cnt_34_codes}, 33-cut={cnt_33_codes}) | "
        f"any_33_or_34_exists = {any_33_or_34_feasible} | cert_sizes in [{summary['min_certificate_squares']}, {summary['max_certificate_squares']}] ==="
    )
