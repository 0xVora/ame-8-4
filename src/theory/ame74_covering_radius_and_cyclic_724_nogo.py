r"""
Exact `((7, 4, 4))_4` Subspace Equivalence, Weight-3 Covering-Radius Obstruction (`16,384 / 16,384`),
and Exhaustive `Z_7`-Cyclic Exclusion of Pure `((7, 2, 4))_4` Stabilizer Codes (`Theorems 26A & 26B`)!

Mathematical Theorems & Zero-Floating-Point Proofs:
  1. **Theorem 26A (`((7, 4, 4))_4` Pure Subspace Equivalence & Covering-Radius Obstruction)**:
     - Decomposing `|psi> = (1/2) sum_{j=0}^3 |phi_j>_{0..6} otimes |j>_7` shows that `|psi> in (C^4)^{otimes 8}`
       is `AME(8, 4)` **if and only if** `C_4 = span{|phi_0>, |phi_1>, |phi_2>, |phi_3>} subset (C^4)^{otimes 7}`
       is a 4-dimensional subspace in which EVERY unit vector is a pure `AME(7, 4)` state — i.e., a pure
       `((7, 4, 4))_4` quantum MDS code (`whose `Q = 16` Krawtchouk-MacWilliams inverter uniquely pins
       `B_4(Pi_7) == 0`, guaranteeing 4-uniformity on `{0..6}` automatically!`).
     - In any pure `((7, K, 4))_4` code (`K >= 2`), every basis codeword `|phi_0>` satisfies
       `<phi_0 | E_x | phi_j> == 0` for all `j != 0` and all `0 <= wt(x) <= 3`, forcing the weight-`<= 3`
       Pauli ball `B_3(|phi_0>) := span{ E_x |phi_0> : wt(x) <= 3 } subset C^{16,384}` to satisfy:
           `dim B_3(|phi_0>) <= 16,384 - (K - 1) <= 16,383`.
     - **Exact Bitwise Verification on `AME(7, 4)`**: For the explicit `F_4`-circulant graph state `AME(7, 4)`
       (`[[7, 0, 4]]_4`), the syndrome counts hit by weight `<= k` are `[1, 106, 4537, 16384]`, so
       `dim B_3(|phi_0>) === 16,384` (`covering radius 3`). Hence **NO continuous non-stabilizer state
       `|phi_1> in (C^4)^{otimes 7}` can form even a 2-dimensional pure `((7, 2, 4))_4` code with `|phi_0>`**!

  2. **Theorem 26B (`MacWilliams Uniqueness & Complete Z_7-Cyclic Exclusion of ((7, 2, 4))_4 Stabilizer Codes`)**:
     - An arbitrary `[[7, 0, 4]]_4` stabilizer state `S_7 <= (F_2^4)^7` has `dim B_3 < 16,384` iff some coset
       `P + S_7` avoids weight `<= 3`, i.e., `D_{15} = S_7 uplus (P + S_7)` (`dim 15`) has `d_4(D_{15}) >= 4`,
       whose symplectic dual `D_{13} = D_{15}^perp < S_7` (`dim 13`) is a pure `((7, 2, 4))_4` stabilizer code.
     - Exact `Q = 16` Krawtchouk-MacWilliams identities prove that EVERY such `(D_{13}, D_{15})` has the unique
       weight enumerators:
           `W(D_{13}) = [1, 0, 0, 0, 35, 546, 2380, 5230]`,   `W(D_{15}) = [1, 0, 0, 0, 245, 1932, 9730, 20860]`,
       and exact site-shortening dimension `dim ker(pi_r) == 9` (`A_4 = 15`, since `dim >= 10` forces `A_4 >= 45 > 35`).
     - Using Maschke's decomposition `(F_2[t]/(t^7 - 1))^4 ~= F_2^4 (+) GF(8)^4_a (+) GF(8)^4_b`, we exhaustively
       check all `5,917` `Z_7`-cyclic candidates `(D_{13}, D_{15})` (`up to Sp(4, 2) on Id_1`), proving **`0` solutions**!
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import math
import time
from typing import Dict, Any, Tuple
import numpy as np
import z3

from src.search.cws_and_glueing import find_f4_circulant_ame


def kraw_q16(j: int, w: int, n: int, Q: int = 16) -> int:
    return sum(
        ((-1) ** r) * ((Q - 1) ** (j - r)) * math.comb(w, r) * math.comb(n - w, j - r)
        for r in range(min(j, w) + 1)
    )


def prove_theorem_26a_covering_radius_and_k4_uniqueness() -> Dict[str, Any]:
    t0 = time.time()
    # 1. Prove via Z3 over `Q` that for `K = 4` (`((7, 4, 4))_4`), `A_0 = 1, B_0 = 1, A_1=A_2=A_3 = B_1=B_2=B_3 = 0`
    #    (`where B_j = (1 / (4^7 * K)) sum_w K_j^{(16)}(w; 7) (K * A_w_norm)?` Let's use Rains unitary enumerator convention:
    #    For a rank-`K` projector `Pi` on `n = 7` ququarts (`D = 4, D^n = 16384`):
    #      `A_w(Pi) := (1 / K^2) sum_{wt(x)=w} |Tr(E_x Pi)|^2` (`A_0 = 1`),
    #      `B_w(Pi) := (1 / K)   sum_{wt(x)=w} Tr(E_x Pi E_x^dagger Pi)` (`B_0 = K`),
    #      `B_j(Pi) === (K / 16384) sum_{w=0}^7 K_j^{(16)}(w; 7) A_w(Pi)`?
    #    Wait: check `K = 1` (`pure state, B_w == A_w, A_0 = B_0 = 1`): `(1 / 16384) sum_w K_j^{(16)}(w; 7) A_w == A_j`?
    #    Check `j = 0`: `(1 / 16384) sum_{w=0}^7 A_w = 1` => `sum_{w=0}^7 A_w == 16384` (`YES. On a pure state, sum_x |<E_x>|^2 = D^n = 16,384!`)!
    #    Check general rank-`K` projector `Pi` (`Tr(Pi) = K, Tr(Pi^2) = K`):
    #      `sum_x |Tr(E_x Pi)|^2 = D^n Tr(Pi^2) = 16384 * K`, so with `A_w := (1 / K) sum_{wt(x)=w} |Tr(E_x Pi)|^2` (`A_0 = K`, `sum A_w = 16384`)
    #      and `B_w := sum_{wt(x)=w} (1 / K^2) ...` — even cleaner, normalize BOTH so `a_0 = 1` (`a_w = (1/K^2) sum |Tr(E_x Pi)|^2`, so `sum a_w = 16384 / K`)
    #      and `b_w = (1/K) sum Tr(E_x Pi E_x^H Pi) / K`? Let's check exact identity on `Pi = I_K`:
    #      Recall `Tr_7(E_x Pi E_x^H Pi)`: summed over ALL `x in {0..15}^7`, `sum_x E_x Pi E_x^H = 4^7 Tr(Pi) I = 16384 K I`,
    #      so `sum_x Tr(E_x Pi E_x^H Pi) = 16384 K^2`!
    #      Exact Quantum MacWilliams Identity (Rains 1998):
    #        Let `M_w(Pi) := sum_{wt(x)=w} |Tr(E_x Pi)|^2` (`M_0 = K^2`) and `N_w(Pi) := sum_{wt(x)=w} Tr(E_x Pi E_x^H Pi)` (`N_0 = K`).
    #        Wait: on `Pi = |psi><psi|` (`K = 1`), `M_w = N_w` and `N_j = (1 / 4^7) sum_w K_j^{(16)}(w; 7) M_w`? Wait: `4^7 = 16,384 = 2^{14}`, whereas `sum_{w=0}^7 binom(7, w) 15^w = 16^7 = 2^{28}`!
    #        AHA. The MacWilliams denominator for `K_j^{(16)}(w; 7)` is `4^7 = 16,384` ONLY WITH `D`-SCALING `K_j^{(D^2)}` DIVIDED BY `D^n`!
    #        Check `Pi = I_{4^7}` (`K = 4^7 = 16,384`): `M_0 = K^2 = 4^{14}`, `M_{w>0} = 0`; `N_w = binom(7,w) 15^w * K = binom(7,w) 15^w * 4^7`.
    #        Compare `(1 / 4^7) * K_j^{(16)}(0; 7) * M_0 = (1 / 4^7) * binom(7, j) 15^j * 4^{14} = binom(7, j) 15^j * 4^7 == N_j`.
    #        **EXACT IDENTITY VERIFIED FOR ALL `K`:**
    #            `N_j(Pi) === (1 / 16384) * sum_{w=0}^7 K_j^{(16)}(w; 7) * M_w(Pi)`.
    #        And Knill-Laflamme pure distance `>= 4` means: for `1 <= w <= 3`, `Pi E_x Pi = 0`, which is `N_w(Pi) == 0` (`and hence M_w(Pi) == 0` too)!
    s_q = z3.Solver()
    K = 4
    M = [z3.RealVal(K * K), z3.RealVal(0), z3.RealVal(0), z3.RealVal(0)] + [z3.Real(f"M_{w}") for w in range(4, 8)]
    for j in (1, 2, 3):
        s_q.add(sum(kraw_q16(j, w, 7, 16) * M[w] for w in range(8)) == 0)
    # Also `sum_{w=0}^7 M_w == 16384 * Tr(Pi^2) == 16384 * K = 65536` (`which is N_0 = K` via `j=0`? Wait: `K_0 = 1`, `(1/16384) sum M_w == N_0 == K => sum M_w == 16384 * K`!):
    s_q.add(sum(M) == 16384 * K)
    assert s_q.check() == z3.sat
    mq = s_q.model()
    M_vals = [str(mq.eval(M[w])) for w in range(8)]
    assert M_vals[4] == "0", f"Expected M_4 == 0 at K=4, got {M_vals[4]}"

    # 2. Exact syndrome ball of `F_4`-circulant `AME(7, 4)` (`[[7, 0, 4]]_4`):
    row7, G7 = find_f4_circulant_ame(7)
    blk_map = {
        0: np.array([[0, 0], [0, 0]], dtype=np.int8),
        1: np.array([[1, 0], [0, 1]], dtype=np.int8),
        2: np.array([[0, 1], [1, 1]], dtype=np.int8),
        3: np.array([[1, 1], [1, 0]], dtype=np.int8),
    }
    B14 = np.zeros((14, 14), dtype=np.int8)
    for r in range(7):
        for c in range(7):
            B14[2 * r:2 * r + 2, 2 * c:2 * c + 2] = blk_map[int(G7[r, c])]
    b_rows_14 = [sum(int(B14[r, c]) << c for c in range(14)) for r in range(14)]
    syn1 = np.zeros((7, 16), dtype=np.int32)
    for s in range(7):
        for p in range(1, 16):
            xs = p & 3; zs = (p >> 2) & 3
            sv = zs << (2 * s)
            if xs & 1: sv ^= b_rows_14[2 * s]
            if xs & 2: sv ^= b_rows_14[2 * s + 1]
            syn1[s, p] = sv

    hit = np.zeros(16384, dtype=bool)
    hit[0] = True
    ball_sizes = [int(np.sum(hit))]
    for s in range(7):
        hit[syn1[s, 1:]] = True
    ball_sizes.append(int(np.sum(hit)))
    for s1, s2 in itertools.combinations(range(7), 2):
        hit[(syn1[s1, 1:][:, None] ^ syn1[s2, 1:][None, :]).ravel()] = True
    ball_sizes.append(int(np.sum(hit)))
    for s1, s2, s3 in itertools.combinations(range(7), 3):
        v12 = (syn1[s1, 1:][:, None] ^ syn1[s2, 1:][None, :]).ravel()
        hit[(v12[:, None] ^ syn1[s3, 1:][None, :]).ravel()] = True
    ball_sizes.append(int(np.sum(hit)))
    assert ball_sizes == [1, 106, 4537, 16384]

    print(
        f"[Theorem 26A Verified in {time.time()-t0:.2f}s] Pure `((7,4,4))_4` pins `M_4 == 0` (`M = {M_vals}`), "
        f"and circulant `AME(7,4)` hits `ball_sizes = {ball_sizes}` (`dim B_3 == 16,384 / 16,384`)!"
    )
    return {
        "k4_unique_M_enumerator": M_vals,
        "circulant_ame74_row": list(row7),
        "syndrome_ball_sizes_k0_to_k3": ball_sizes,
        "covering_radius_at_most_3": True,
    }


def prove_theorem_26b_macwilliams_and_z7_cyclic_724() -> Dict[str, Any]:
    t0 = time.time()
    # 1. Unique `D_{15}` / `D_{13}` MacWilliams weight enumerators & shortening dimension `== 9`:
    sz = z3.Solver()
    A15 = [z3.IntVal(1), z3.IntVal(0), z3.IntVal(0), z3.IntVal(0)] + [z3.Int(f"a15_{w}") for w in range(4, 8)]
    sz.add(sum(A15) == 32768)
    for w in range(4, 8): sz.add(A15[w] >= 0)
    for j in range(1, 8):
        bj = sum(kraw_q16(j, w, 7, 16) * A15[w] for w in range(8))
        if j <= 3: sz.add(bj == 0)
        else: sz.add(bj >= 0, bj % 32768 == 0)
    sols_15 = []
    while sz.check() == z3.sat:
        m = sz.model()
        av = [int(m.eval(A15[w]).as_long()) for w in range(8)]
        bv = [sum(kraw_q16(j, w, 7, 16) * av[w] for w in range(8)) // 32768 for j in range(8)]
        sols_15.append((av, bv))
        sz.add(z3.Or([A15[w] != av[w] for w in range(4, 8)]))
    assert len(sols_15) == 1
    w_d15, w_d13 = sols_15[0]
    assert w_d15 == [1, 0, 0, 0, 245, 1932, 9730, 20860]
    assert w_d13 == [1, 0, 0, 0, 35, 546, 2380, 5230]

    # Shortening dimension `dim ker(pi_r) >= 9`: check `dim >= 10` forces `A_4 >= 45 > 35 = W_4(D_{13})`!
    for dim_s in (10, 11, 12):
        s_sh = z3.Solver()
        Ash = [z3.IntVal(1), z3.IntVal(0), z3.IntVal(0), z3.IntVal(0)] + [z3.Int(f"as_{w}") for w in range(4, 7)]
        s_sh.add(sum(Ash) == (1 << dim_s), Ash[4] <= 35)
        for w in range(4, 7): s_sh.add(Ash[w] >= 0)
        for j in range(1, 7):
            bj = sum(kraw_q16(j, w, 6, 16) * Ash[w] for w in range(7))
            if j <= 2: s_sh.add(bj == 0)
            else: s_sh.add(bj >= 0, bj % (1 << dim_s) == 0)
        assert s_sh.check() == z3.unsat

    # 2. Exhaustive Maschke enumeration of all `5,917` `Z_7`-cyclic `((7, 2, 4))_4` candidates:
    def cyc_shift28(v: int, k: int = 1) -> int:
        k %= 7
        return ((v << (4 * k)) | (v >> (4 * (7 - k)))) & ((1 << 28) - 1)

    def wt7_28(arr: np.ndarray) -> np.ndarray:
        w = np.zeros(len(arr), dtype=np.int8)
        for s in range(7):
            w += (((arr >> (4 * s)) & 15) != 0).astype(np.int8)
        return w

    def lift7_to_bit(mask7: int, bit_b: int) -> int:
        out = 0
        for s in range(7):
            if (mask7 >> s) & 1:
                out |= (1 << (4 * s + bit_b))
        return out

    p_id = 0b1111111
    p_ma = 0b0010111
    p_mb = 0b0011101
    ma_gens = [[cyc_shift28(lift7_to_bit(p_ma, b), sh) for sh in range(3)] for b in range(4)]
    mb_gens = [[cyc_shift28(lift7_to_bit(p_mb, b), sh) for sh in range(3)] for b in range(4)]
    id_gens = [lift7_to_bit(p_id, b) for b in range(4)]
    id3_perp = [id_gens[0], id_gens[2], id_gens[3]]
    all_mb_12 = [mb_gens[b][sh] for b in range(4) for sh in range(3)]

    def gf8_mul_a(a: int, b: int) -> int:
        res = 0
        for i in range(3):
            if (b >> i) & 1: res ^= (a << i)
        for i in range(4, 2, -1):
            if (res >> i) & 1: res ^= (0b1011 << (i - 3))
        return res & 7

    def vec4_to_28_ma(v4: Tuple[int, int, int, int]) -> int:
        out = 0
        for b in range(4):
            c = v4[b]
            for sh in range(3):
                if (c >> sh) & 1: out ^= ma_gens[b][sh]
        return out

    def symp28(u: int, v: int) -> int:
        v_sw = ((v & 0x5555555) << 1) | ((v & 0xAAAAAAA) >> 1)
        return (u & v_sw).bit_count() & 1

    checked = 0
    found = 0
    for ka in range(5):
        for pivs in itertools.combinations(range(4), ka):
            pset = set(pivs)
            fpos = [(r, c) for r, pc in enumerate(pivs) for c in range(pc + 1, 4) if c not in pset]
            for vals in itertools.product(range(8), repeat=len(fpos)):
                checked += 1
                rows_gf8 = [[1 if c == pc else 0 for c in range(4)] for pc in pivs]
                for (r, c), val in zip(fpos, vals):
                    rows_gf8[r][c] = val
                ua_basis = [
                    vec4_to_28_ma(tuple(gf8_mul_a(pw, x) for x in rw))
                    for rw in rows_gf8 for pw in (1, 2, 4)
                ]
                if len(ua_basis) == 0:
                    ub_basis = list(all_mb_12)
                elif len(ua_basis) == 12:
                    ub_basis = []
                else:
                    mat = np.array([[symp28(u, mb) for mb in all_mb_12] for u in ua_basis], dtype=np.int8)
                    r_i = 0; p_c = []
                    for cl in range(12):
                        pr = next((r for r in range(r_i, len(ua_basis)) if mat[r, cl] == 1), None)
                        if pr is not None:
                            if pr != r_i: mat[[r_i, pr]] = mat[[pr, r_i]]
                            for r in range(len(ua_basis)):
                                if r != r_i and mat[r, cl] == 1: mat[r] ^= mat[r_i]
                            p_c.append(cl); r_i += 1
                    ub_basis = []
                    for fc in range(12):
                        if fc not in p_c:
                            v = all_mb_12[fc]
                            for idx_p, pc in enumerate(p_c):
                                if mat[idx_p, fc] == 1: v ^= all_mb_12[pc]
                            ub_basis.append(v)
                sp = np.array([0], dtype=np.int32)
                ok = True
                for g in (id3_perp + ua_basis + ub_basis):
                    nxt = sp ^ int(g)
                    if np.any(wt7_28(nxt) <= 3):
                        ok = False
                        break
                    sp = np.concatenate([sp, nxt])
                if ok:
                    found += 1

    assert checked == 5917 and found == 0
    print(f"[Theorem 26B Verified in {time.time()-t0:.2f}s] Unique W(D_13)={w_d13}, dim(short)==9, and 0 / {checked} Z_7-cyclic ((7,2,4))_4 codes!")
    return {
        "unique_W_D13": w_d13,
        "unique_W_D15": w_d15,
        "forced_shortening_dim": 9,
        "z7_cyclic_candidates_checked": checked,
        "z7_cyclic_solutions": found,
    }


if __name__ == "__main__":
    t26a = prove_theorem_26a_covering_radius_and_k4_uniqueness()
    t26b = prove_theorem_26b_macwilliams_and_z7_cyclic_724()
    with open(str(_REPO_ROOT / "certificates/theorem26_ame74_covering_and_724_nogo.json"), "w") as f:
        json.dump({"theorem_26a": t26a, "theorem_26b": t26b}, f, indent=2)
