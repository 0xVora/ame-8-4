"""
Theorems 38A-C: Zero-Floating-Point Representation-Duality Rank Barriers (`Sp(4,3)` Rank <= 86,
Pure Diagonal `2.A_7` Rank <= 226) and Characteristic-Zero Cyclotomic Semidefinite Farkas (`LDL^dagger`)
Exclusion of Covariant `2.A_7`, Primitive Blichfeldt Couplings, and Non-Clifford `C_3`/Dita-Hadamard Subspaces
==============================================================================================================

Strict Zero-Floating-Point Proof Standard (`run_all_verifications.py`):
  - Zero floating-point operations and zero external solver dependencies at verification time.
  - All subspace dimensions, invariant bases, rank barriers, and Hermitian `LDL^dagger` positive-definite
    Farkas certificates are verified strictly over `Z`, `Q`, `F_{839}[i]`, `Q(zeta_7, sqrt(2))`,
    and `Q(zeta_24, sqrt(5))` with polynomial/isqrt-certified rational interval arithmetic.
"""
from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from src.theory.clifford_twisted_subspaces import (
    CONJ_Z24,
    QZ24_ONE,
    QZ24_ZERO,
    ZETA24_POWS,
    qz24_add,
    qz24_conj,
    qz24_inv,
    qz24_mul,
    qz24_sub,
    z24_mul_vec,
)

P_MOD = 839  # Prime: 839 == 3 (mod 4) and 839 + 1 = 840 = lcm(4, 8, 3, 5, 7, 15, 24)
CUTS_35 = [(0,) + cb for cb in itertools.combinations(range(1, 8), 3)]


# ============================================================================
# 1. Exact Arithmetic in F_{839}[i] (`*-ring homomorphism` from Z[zeta_840, 1/420])
# ============================================================================

def f2_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return ((a[0] * b[0] - a[1] * b[1]) % P_MOD, (a[0] * b[1] + a[1] * b[0]) % P_MOD)


def f2_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return ((a[0] + b[0]) % P_MOD, (a[1] + b[1]) % P_MOD)


def f2_sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return ((a[0] - b[0]) % P_MOD, (a[1] - b[1]) % P_MOD)


def f2_conj(a: tuple[int, int]) -> tuple[int, int]:
    return (a[0] % P_MOD, (-a[1]) % P_MOD)


def f2_pow(a: tuple[int, int], e: int) -> tuple[int, int]:
    res = (1, 0)
    cur = a
    while e > 0:
        if e & 1:
            res = f2_mul(res, cur)
        cur = f2_mul(cur, cur)
        e >>= 1
    return res


def f2_inv(a: tuple[int, int]) -> tuple[int, int]:
    nrm = (a[0] * a[0] + a[1] * a[1]) % P_MOD
    if nrm == 0:
        raise AssertionError("Division by zero in F_{839}[i]")
    inv_n = pow(nrm, P_MOD - 2, P_MOD)
    return ((a[0] * inv_n) % P_MOD, ((-a[1]) * inv_n) % P_MOD)


def mat_mul_f2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    re = (A[0] @ B[0] - A[1] @ B[1]) % P_MOD
    im = (A[0] @ B[1] + A[1] * 0 + A[1] @ B[0]) % P_MOD
    return np.stack([re, im], axis=0)


def rank_f2_rows(R_in: np.ndarray, I_in: np.ndarray) -> int:
    """Exact Gaussian elimination rank over F_{839}[i] in pure `int64`."""
    if R_in.size == 0:
        return 0
    R = (R_in.copy() % P_MOD).astype(np.int64)
    I = (I_in.copy() % P_MOD).astype(np.int64)
    nrows, ncols = R.shape
    rk = 0
    cand_cols = np.where(np.any((R != 0) | (I != 0), axis=0))[0]
    for col in cand_cols:
        if rk >= nrows:
            break
        col = int(col)
        nz = np.where((R[rk:, col] != 0) | (I[rk:, col] != 0))[0]
        if len(nz) == 0:
            continue
        piv = rk + int(nz[0])
        if piv != rk:
            R[[rk, piv]] = R[[piv, rk]]
            I[[rk, piv]] = I[[piv, rk]]
        iv_re, iv_im = f2_inv((int(R[rk, col]), int(I[rk, col])))
        r_re = (iv_re * R[rk] - iv_im * I[rk]) % P_MOD
        r_im = (iv_re * I[rk] + iv_im * R[rk]) % P_MOD
        R[rk], I[rk] = r_re, r_im
        mask = np.where((np.arange(nrows) != rk) & ((R[:, col] != 0) | (I[:, col] != 0)))[0]
        if len(mask) > 0:
            f_re = R[mask, col : col + 1]
            f_im = I[mask, col : col + 1]
            R[mask] = (R[mask] - f_re * r_re[None, :] + f_im * r_im[None, :]) % P_MOD
            I[mask] = (I[mask] - f_re * r_im[None, :] - f_im * r_re[None, :]) % P_MOD
        rk += 1
    return rk


# ============================================================================
# 2. Certified Rational Intervals & Exact Fields `Q(zeta_7, sqrt(2))` and `Q(zeta_24, sqrt(5))`
# ============================================================================

_BRACKET_CACHE: dict[int, dict[str, tuple[Fraction, Fraction]]] = {}


def _get_certified_brackets(prec_bits: int = 128) -> dict[str, tuple[Fraction, Fraction]]:
    """Computes and certifies `2^{-prec_bits}` rational brackets via `isqrt` and polynomial sign changes (`zero floats`)."""
    if prec_bits in _BRACKET_CACHE:
        return _BRACKET_CACHE[prec_bits]
    S = 1 << prec_bits
    S2 = S * S
    S3 = S2 * S

    def sqrt_iv(n: int) -> tuple[Fraction, Fraction]:
        lo = math.isqrt(n * S2)
        hi = lo + 1
        assert lo * lo < n * S2 < hi * hi
        return (Fraction(lo, S), Fraction(hi, S))

    s2 = sqrt_iv(2)
    s3 = sqrt_iv(3)
    s5 = sqrt_iv(5)

    def F_cos7_int(m: int) -> int:
        return m * m * m + S * m * m - 2 * S2 * m - S3

    # Root `c1 = 2*cos(2*pi/7)` in `(1, 2)` (`f'(x) = 3x^2 + 2x - 2 >= 3 > 0` on `[1, 2]`):
    lo1, hi1 = S, 2 * S
    assert F_cos7_int(lo1) < 0 < F_cos7_int(hi1)
    while hi1 - lo1 > 1:
        mid = (lo1 + hi1) >> 1
        if F_cos7_int(mid) < 0:
            lo1 = mid
        else:
            hi1 = mid
    assert F_cos7_int(lo1) < 0 < F_cos7_int(hi1)
    c1 = (Fraction(lo1, S), Fraction(hi1, S))

    # Root `c2 = 2*cos(4*pi/7)` in `(-1, 0)` (`f'(x) = 3x^2 + 2x - 2 <= -1 < 0` on `[-1, 0]`):
    lo2, hi2 = -S, 0
    assert F_cos7_int(lo2) > 0 > F_cos7_int(hi2)
    while hi2 - lo2 > 1:
        mid = (lo2 + hi2) >> 1
        if F_cos7_int(mid) > 0:
            lo2 = mid
        else:
            hi2 = mid
    assert F_cos7_int(lo2) > 0 > F_cos7_int(hi2)
    c2 = (Fraction(lo2, S), Fraction(hi2, S))

    res = {"s2": s2, "s3": s3, "s5": s5, "c1": c1, "c2": c2}
    _BRACKET_CACHE[prec_bits] = res
    return res


BRACKETS = _get_certified_brackets(128)


def iv_add(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] + b[0], a[1] + b[1])


def iv_scale(q: Fraction, iv: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    if q >= 0:
        return (q * iv[0], q * iv[1])
    return (q * iv[1], q * iv[0])


def iv_mul(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    prods = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (min(prods), max(prods))


# --- Field A: Q(zeta_7, sqrt(2)) (`12`-tuple: `a_0..a_5` for `1, z..z^5` + `b_0..b_5` for `sqrt(2)*(1, z..z^5)`) ---
Z7_POWS = np.zeros((7, 6), dtype=np.int64)
for _k in range(6):
    Z7_POWS[_k, _k] = 1
Z7_POWS[6] = -1  # z^6 = -1 - z - z^2 - z^3 - z^4 - z^5

CONJ_Z7 = np.zeros((6, 6), dtype=np.int64)
for _k in range(6):
    CONJ_Z7[_k] = Z7_POWS[(7 - _k) % 7]

QZ7S2_ZERO = tuple(Fraction(0) for _ in range(12))
QZ7S2_ONE = (Fraction(1),) + tuple(Fraction(0) for _ in range(11))


def _q6_mul(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> list[Fraction]:
    conv = [Fraction(0)] * 11
    for i in range(6):
        if a[i] == 0:
            continue
        for j in range(6):
            if b[j] != 0:
                conv[i + j] += a[i] * b[j]
    # Reduce mod z^7 - 1 (`deg 7..10 -> deg - 7`), then reduce deg 6 via z^6 = -1 - z - ... - z^5:
    for d in range(10, 6, -1):
        conv[d - 7] += conv[d]
    c6 = conv[6]
    return [conv[k] - c6 for k in range(6)]


def qz7s2_add(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(a[i] + b[i] for i in range(12))


def qz7s2_sub(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(a[i] - b[i] for i in range(12))


def qz7s2_conj(a: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    out0 = [Fraction(0)] * 6
    out1 = [Fraction(0)] * 6
    for m in range(6):
        if a[m] != 0:
            for k in range(6):
                out0[k] += a[m] * int(CONJ_Z7[m, k])
        if a[6 + m] != 0:
            for k in range(6):
                out1[k] += a[6 + m] * int(CONJ_Z7[m, k])
    return tuple(out0 + out1)


def qz7s2_mul(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    a0, a1 = a[:6], a[6:]
    b0, b1 = b[:6], b[6:]
    p00 = _q6_mul(a0, b0)
    p11 = _q6_mul(a1, b1)
    p01 = _q6_mul(a0, b1)
    p10 = _q6_mul(a1, b0)
    return tuple([p00[k] + 2 * p11[k] for k in range(6)] + [p01[k] + p10[k] for k in range(6)])


def qz7s2_inv(a: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    if not any(x != 0 for x in a):
        raise AssertionError("Division by zero in Q(zeta_7, sqrt(2))")
    # Fast path when `a` lies in `Q(zeta_7)` (`sqrt(2)` components all zero):
    dim_sys = 6 if not any(x != 0 for x in a[6:]) else 12
    M = [[Fraction(0)] * (dim_sys + 1) for _ in range(dim_sys)]
    for j in range(dim_sys):
        ej = tuple(Fraction(1 if m == j else 0) for m in range(12))
        prod = qz7s2_mul(a, ej)
        for i in range(dim_sys):
            M[i][j] = prod[i]
    M[0][dim_sys] = Fraction(1)
    for col in range(dim_sys):
        piv = next((r for r in range(col, dim_sys) if M[r][col] != 0), None)
        if piv is None:
            raise AssertionError("Singular element in Q(zeta_7, sqrt(2))")
        M[col], M[piv] = M[piv], M[col]
        inv_p = Fraction(1) / M[col][col]
        for c in range(col, dim_sys + 1):
            M[col][c] *= inv_p
        for r in range(dim_sys):
            if r != col and M[r][col] != 0:
                fc = M[r][col]
                for c in range(col, dim_sys + 1):
                    M[r][c] -= fc * M[col][c]
    res = tuple(M[i][dim_sys] for i in range(dim_sys)) + tuple(Fraction(0) for _ in range(12 - dim_sys))
    assert qz7s2_mul(a, res) == QZ7S2_ONE
    return res


def qz7s2_real_is_positive(a: tuple[Fraction, ...]) -> tuple[bool, Fraction]:
    if a != qz7s2_conj(a):
        return False, Fraction(-1)
    if not any(x != 0 for x in a):
        return False, Fraction(0)

    def eval_z7_real_iv(u: tuple[Fraction, ...], br: dict[str, tuple[Fraction, Fraction]]) -> tuple[Fraction, Fraction]:
        assert u[1] == 0 and u[2] == u[5] and u[3] == u[4]
        q0 = u[0] - u[3]
        q1 = -u[3]
        q2 = u[2] - u[3]
        iv = (q0, q0)
        if q1 != 0:
            iv = iv_add(iv, iv_scale(q1, br["c1"]))
        if q2 != 0:
            iv = iv_add(iv, iv_scale(q2, br["c2"]))
        return iv

    has_s2 = any(x != 0 for x in a[6:])
    last_lo = Fraction(0)
    for prec_bits in (128, 256, 512, 1024, 2048, 4096, 8192):
        br = _get_certified_brackets(prec_bits)
        tot = eval_z7_real_iv(a[:6], br)
        if has_s2:
            tot = iv_add(tot, iv_mul(eval_z7_real_iv(a[6:], br), br["s2"]))
        last_lo = tot[0]
        if tot[0] > 0:
            return True, tot[0]
        if tot[1] <= 0:
            return False, tot[0]
    return (last_lo > 0), last_lo


# --- Field B: Q(zeta_24, sqrt(5)) (`16`-tuple: `a_0..a_7` in Q(zeta_24) + `b_0..b_7` * sqrt(5)) ---
QZ24S5_ZERO = tuple(Fraction(0) for _ in range(16))
QZ24S5_ONE = QZ24_ONE + QZ24_ZERO


def qz24s5_add(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(a[i] + b[i] for i in range(16))


def qz24s5_sub(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(a[i] - b[i] for i in range(16))


def qz24s5_conj(a: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return qz24_conj(a[:8]) + qz24_conj(a[8:])


def qz24s5_mul(a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    a0, a1 = a[:8], a[8:]
    b0, b1 = b[:8], b[8:]
    p00 = qz24_mul(a0, b0)
    p11 = qz24_mul(a1, b1)
    p01 = qz24_mul(a0, b1)
    p10 = qz24_mul(a1, b0)
    return tuple(p00[k] + 5 * p11[k] for k in range(8)) + qz24_add(p01, p10)


def qz24s5_inv(a: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    # Fast path when `a` lies in `Q(zeta_24)` (`sqrt(5)` components all zero):
    if not any(x != 0 for x in a[8:]):
        res0 = qz24_inv(a[:8])
        res = res0 + QZ24_ZERO
        assert qz24s5_mul(a, res) == QZ24S5_ONE
        return res
    a0, a1 = a[:8], a[8:]
    nrm = qz24_sub(qz24_mul(a0, a0), tuple(5 * x for x in qz24_mul(a1, a1)))
    inv_nrm = qz24_inv(nrm)
    res = qz24_mul(a0, inv_nrm) + tuple(-x for x in qz24_mul(a1, inv_nrm))
    assert qz24s5_mul(a, res) == QZ24S5_ONE
    return res


def _qz24_real_iv(u: tuple[Fraction, ...], br: dict[str, tuple[Fraction, Fraction]]) -> tuple[Fraction, Fraction]:
    assert u == qz24_conj(u)
    q1 = u[0] + Fraction(1, 2) * u[4]
    q2 = Fraction(1, 2) * (u[3] + u[5])
    q3 = Fraction(1, 2) * u[2]
    q6 = Fraction(1, 4) * (u[1] + u[7])
    iv = (q1, q1)
    if q2 != 0:
        iv = iv_add(iv, iv_scale(q2, br["s2"]))
    if q3 != 0:
        iv = iv_add(iv, iv_scale(q3, br["s3"]))
    if q6 != 0:
        iv = iv_add(iv, iv_scale(q6, iv_mul(br["s2"], br["s3"])))
    return iv


def qz24s5_real_is_positive(a: tuple[Fraction, ...]) -> tuple[bool, Fraction]:
    if a != qz24s5_conj(a):
        return False, Fraction(-1)
    if not any(x != 0 for x in a):
        return False, Fraction(0)
    has_s5 = any(x != 0 for x in a[8:])
    last_lo = Fraction(0)
    for prec_bits in (128, 256, 512, 1024, 2048, 4096, 8192):
        br = _get_certified_brackets(prec_bits)
        tot = _qz24_real_iv(a[:8], br)
        if has_s5:
            tot = iv_add(tot, iv_mul(_qz24_real_iv(a[8:], br), br["s5"]))
        last_lo = tot[0]
        if tot[0] > 0:
            return True, tot[0]
        if tot[1] <= 0:
            return False, tot[0]
    return (last_lo > 0), last_lo


def _z7_mul_int(a: tuple[int, ...], b: tuple[int, ...]) -> list[int]:
    conv = [0] * 11
    for i in range(6):
        ai = a[i]
        if ai:
            for j in range(6):
                bj = b[j]
                if bj:
                    conv[i + j] += ai * bj
    for dg in range(10, 6, -1):
        conv[dg - 7] += conv[dg]
    c6 = conv[6]
    return [conv[k] - c6 for k in range(6)]


def _z7s2_mul_int(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not any(a[6:]) and not any(b[6:]):
        return tuple(_z7_mul_int(a[:6], b[:6])) + (0, 0, 0, 0, 0, 0)
    a0, a1 = a[:6], a[6:]
    b0, b1 = b[:6], b[6:]
    p00 = _z7_mul_int(a0, b0)
    p11 = _z7_mul_int(a1, b1)
    p01 = _z7_mul_int(a0, b1)
    p10 = _z7_mul_int(a1, b0)
    return tuple(p00[k] + 2 * p11[k] for k in range(6)) + tuple(p01[k] + p10[k] for k in range(6))


def _z7s2_conj_int(a: tuple[int, ...]) -> tuple[int, ...]:
    out0 = [0] * 6
    out1 = [0] * 6
    for m in range(6):
        am = a[m]
        if am:
            for k in range(6):
                out0[k] += am * int(CONJ_Z7[m, k])
        bm = a[6 + m]
        if bm:
            for k in range(6):
                out1[k] += bm * int(CONJ_Z7[m, k])
    return tuple(out0 + out1)


def _z24_mul_int(a: tuple[int, ...], b: tuple[int, ...]) -> list[int]:
    conv = [0] * 15
    for i in range(8):
        ai = a[i]
        if ai:
            for j in range(8):
                bj = b[j]
                if bj:
                    conv[i + j] += ai * bj
    for dg in range(14, 7, -1):
        c = conv[dg]
        if c:
            conv[dg - 4] += c
            conv[dg - 8] -= c
    return conv[:8]


def _z24s5_mul_int(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not any(a[8:]) and not any(b[8:]):
        return tuple(_z24_mul_int(a[:8], b[:8])) + (0, 0, 0, 0, 0, 0, 0, 0)
    a0, a1 = a[:8], a[8:]
    b0, b1 = b[:8], b[8:]
    p00 = _z24_mul_int(a0, b0)
    p11 = _z24_mul_int(a1, b1)
    p01 = _z24_mul_int(a0, b1)
    p10 = _z24_mul_int(a1, b0)
    return tuple(p00[k] + 5 * p11[k] for k in range(8)) + tuple(p01[k] + p10[k] for k in range(8))


def _z24_conj_int(a: tuple[int, ...]) -> list[int]:
    out = [0] * 8
    for m in range(8):
        am = a[m]
        if am:
            for k in range(8):
                ck = int(CONJ_Z24[m, k])
                if ck:
                    out[k] += am * ck
    return out


def _z24s5_conj_int(a: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(_z24_conj_int(a[:8]) + _z24_conj_int(a[8:]))


def exact_hermitian_ldl_positive(S: list[list[tuple[Fraction, ...]]], field_ops: dict[str, Any]) -> Fraction:
    """
    Exact characteristic-zero Hermitian positive-definiteness certificate (`Sylvester / LDL^dagger`)
    over `Z[zeta_7, sqrt(2)]` or `Z[zeta_24, sqrt(5)]` via fraction-free Bareiss minor condensation (`zero floats`).
    """
    d = len(S)
    deg = int(field_ops["deg"])
    f_inv = field_ops["inv"]
    f_conj = field_ops["conj"]
    f_pos = field_ops["is_pos"]
    mul_int = field_ops["mul_int"]
    conj_int = field_ops["conj_int"]

    L_den = 1
    for i in range(d):
        for j in range(d):
            if S[i][j] != f_conj(S[j][i]):
                raise AssertionError(f"Non-Hermitian Farkas matrix at ({i}, {j})")
            for c in S[i][j]:
                if c.denominator != 1:
                    L_den = math.lcm(L_den, c.denominator)

    A: list[list[tuple[int, ...]]] = [
        [tuple(int(c * L_den) for c in S[i][j]) for j in range(d)] for i in range(d)
    ]
    prev_piv: tuple[int, ...] = (1,) + (0,) * (deg - 1)
    min_minor_lb: Fraction | None = None

    for k in range(d):
        piv = A[k][k]
        piv_q = tuple(Fraction(x, 1) for x in piv)
        ok, lo_q = f_pos(piv_q)
        if not ok:
            raise AssertionError(f"Leading principal minor {k + 1} not positive (lower bound {lo_q})")
        scaled_lb = lo_q / Fraction(L_den ** (k + 1), 1)
        min_minor_lb = scaled_lb if min_minor_lb is None else min(min_minor_lb, scaled_lb)
        if k == d - 1:
            break

        if k > 0:
            inv_prev_q = f_inv(tuple(Fraction(x, 1) for x in prev_piv))
            M_den = 1
            for c in inv_prev_q:
                if c.denominator != 1:
                    M_den = math.lcm(M_den, c.denominator)
            inv_prev_int = tuple(int(c * M_den) for c in inv_prev_q)

        for i in range(k + 1, d):
            aik = A[i][k]
            for j in range(i, d):
                p1 = mul_int(piv, A[i][j])
                p2 = mul_int(aik, A[k][j])
                num_ij = tuple(p1[m] - p2[m] for m in range(deg))
                if k == 0:
                    q_ij = num_ij
                else:
                    prod_ij = mul_int(num_ij, inv_prev_int)
                    q_list = []
                    for x in prod_ij:
                        quo, rem = divmod(x, M_den)
                        assert rem == 0, "Bareiss exact divisibility invariant violated"
                        q_list.append(quo)
                    q_ij = tuple(q_list)
                    assert mul_int(prev_piv, q_ij) == num_ij
                A[i][j] = q_ij
                if i != j:
                    A[j][i] = conj_int(q_ij)
        prev_piv = piv

    return min_minor_lb if min_minor_lb is not None else Fraction(0)


FIELD_Z7S2 = {
    "deg": 12,
    "zero": QZ7S2_ZERO,
    "one": QZ7S2_ONE,
    "add": qz7s2_add,
    "sub": qz7s2_sub,
    "mul": qz7s2_mul,
    "inv": qz7s2_inv,
    "conj": qz7s2_conj,
    "is_pos": qz7s2_real_is_positive,
    "mul_int": _z7s2_mul_int,
    "conj_int": _z7s2_conj_int,
}

FIELD_Z24S5 = {
    "deg": 16,
    "zero": QZ24S5_ZERO,
    "one": QZ24S5_ONE,
    "add": qz24s5_add,
    "sub": qz24s5_sub,
    "mul": qz24s5_mul,
    "inv": qz24s5_inv,
    "conj": qz24s5_conj,
    "is_pos": qz24s5_real_is_positive,
    "mul_int": _z24s5_mul_int,
    "conj_int": _z24s5_conj_int,
}


# ============================================================================
# 3. Vectorized Exact Ring Array Operations (`int64` / `object` for `V` & `V^H W V`)
# ============================================================================

def z7s2_mul_arr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized exact multiplication of `(..., 12)` integer arrays in `Z[zeta_7, sqrt(2)]`."""
    sh = np.broadcast_shapes(A.shape[:-1], B.shape[:-1])
    A2 = np.broadcast_to(A, sh + (12,))
    B2 = np.broadcast_to(B, sh + (12,))

    def m6(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        c = np.zeros(sh + (11,), dtype=np.int64)
        for i in range(6):
            if not np.any(X[..., i]):
                continue
            for j in range(6):
                if np.any(Y[..., j]):
                    c[..., i + j] += X[..., i] * Y[..., j]
        for d in range(10, 6, -1):
            c[..., d - 7] += c[..., d]
        c6 = c[..., 6:7]
        return c[..., :6] - c6

    p00 = m6(A2[..., :6], B2[..., :6])
    p11 = m6(A2[..., 6:], B2[..., 6:])
    p01 = m6(A2[..., :6], B2[..., 6:])
    p10 = m6(A2[..., 6:], B2[..., :6])
    return np.concatenate([p00 + 2 * p11, p01 + p10], axis=-1)


def z7s2_conj_arr(A: np.ndarray) -> np.ndarray:
    return np.concatenate([A[..., :6] @ CONJ_Z7, A[..., 6:] @ CONJ_Z7], axis=-1)


def z24s5_mul_arr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized exact multiplication of `(..., 16)` integer arrays in `Z[zeta_24, sqrt(5)]`."""
    p00 = z24_mul_vec(A[..., :8], B[..., :8])
    p11 = z24_mul_vec(A[..., 8:], B[..., 8:])
    p01 = z24_mul_vec(A[..., :8], B[..., 8:])
    p10 = z24_mul_vec(A[..., 8:], B[..., :8])
    return np.concatenate([p00 + 5 * p11, p01 + p10], axis=-1)


def z24s5_conj_arr(A: np.ndarray) -> np.ndarray:
    return np.concatenate([A[..., :8] @ CONJ_Z24, A[..., 8:] @ CONJ_Z24], axis=-1)


def apply_8site_local_gate_arr(V: np.ndarray, U4: np.ndarray, mul_fn, perm8: tuple[int, ...] | None = None, U4_last: np.ndarray | None = None) -> np.ndarray:
    """Applies `(U4^{x7} x U4_last) o P_{perm8}` to `V` (`shape (d, 65536, D)`) in exact integer ring arithmetic."""
    d, _, D = V.shape
    Vt = V.reshape((d,) + (4,) * 8 + (D,))
    if perm8 is not None and perm8 != tuple(range(8)):
        Vt = np.transpose(Vt, (0,) + tuple(x + 1 for x in perm8) + (9,)).copy()
    else:
        Vt = Vt.copy()
    for site in range(8):
        G = U4_last if (U4_last is not None and site == 7) else U4
        mv = np.moveaxis(Vt, site + 1, 0)  # (4, d, ..., D)
        out = np.zeros_like(mv)
        for r in range(4):
            acc = None
            for c in range(4):
                if np.any(G[r, c]):
                    term = mul_fn(G[r, c], mv[c])
                    acc = term if acc is None else (acc + term)
            if acc is not None:
                out[r] = acc
        Vt = np.moveaxis(out, 0, site + 1)
    return Vt.reshape(d, 65536, D)


# ============================================================================
# 4. Exact Group Builders, `2.A_7` Coset Projector & `(Perm x Torus)` Orbits
# ============================================================================

def close_perm8(gens: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    id8 = tuple(range(8))
    el = [id8]
    sn = {id8}
    qi = 0
    while qi < len(el):
        cur = el[qi]
        qi += 1
        for g in gens:
            nx = tuple(cur[g[r]] for r in range(8))
            if nx not in sn:
                sn.add(nx)
                el.append(nx)
    return el


def build_f839_roots() -> dict[str, Any]:
    g840 = (542, 345)
    assert f2_mul(g840, f2_conj(g840)) == (1, 0) and f2_pow(g840, 210) == (0, 1)
    for pr in (2, 3, 5, 7):
        assert f2_pow(g840, 840 // pr) != (1, 0)
    z8 = f2_pow(g840, 105)
    s2 = f2_add(z8, f2_conj(z8))[0]
    w3 = f2_pow(g840, 280)
    s3 = f2_mul((0, P_MOD - 1), f2_sub(w3, f2_conj(w3)))[0]
    z5 = f2_pow(g840, 168)
    s5 = f2_sub(f2_add(z5, f2_pow(z5, 4)), f2_add(f2_pow(z5, 2), f2_pow(z5, 3)))[0]
    b7 = f2_pow(g840, 120)
    p7 = f2_add(f2_add(b7, f2_pow(b7, 2)), f2_pow(b7, 4))
    q7 = f2_conj(p7)
    s7i = f2_sub(p7, q7)
    # z24 in F_839[i] matching exp(i pi / 12): z24^6 == +i, z24^3 - z24^9 == +sqrt(2), z24^2 - z24^10 == +sqrt(3)!
    z24 = f2_pow(g840, 35)
    if f2_sub(f2_pow(z24, 3), f2_pow(z24, 9)) != (s2, 0):
        z24 = f2_pow(z24, 13)
    if f2_sub(f2_pow(z24, 2), f2_pow(z24, 10)) != (s3, 0):
        z24 = f2_pow(z24, 7)
    assert f2_pow(z24, 6) == (0, 1)
    assert f2_sub(f2_pow(z24, 3), f2_pow(z24, 9)) == (s2, 0)
    assert f2_sub(f2_pow(z24, 2), f2_pow(z24, 10)) == (s3, 0)
    return {
        "g840": g840, "z8": z8, "z24": z24, "s2": s2, "w3": w3, "s3": s3,
        "z5": z5, "s5": s5, "b7": b7, "p7": p7, "q7": q7, "s7i": s7i,
    }


def build_perm_torus_orbit_kets(torus_weights_mod: list[tuple[list[int], int]], perms8: list[tuple[int, ...]]) -> list[list[int]]:
    """Deterministic sorted list of `(perm x torus)` surviving ket orbits (`sorted kets per orbit, sorted by min ket`)."""
    kets = np.arange(65536, dtype=np.int32)
    q_digits = [(kets >> (2 * (7 - s))) & 3 for s in range(8)]
    mask = np.ones(65536, dtype=bool)
    for w4, mod_m in torus_weights_mod:
        wa = np.array(w4, dtype=np.int32)
        mask &= (sum(wa[q_digits[s]] for s in range(8)) % mod_m == 0)
    perm_maps = [sum(q_digits[p[s]] << (2 * (7 - s)) for s in range(8)) for p in perms8]
    rem = set(np.where(mask)[0].tolist())
    orbits = []
    while rem:
        x = min(rem)
        orb = sorted({int(pm[x]) for pm in perm_maps})
        for y in orb:
            rem.remove(y)
        orbits.append(orb)
    return orbits


def build_exact_z7s2_and_z24s5_gates() -> dict[str, np.ndarray]:
    """Constructs integer-scaled `4 x 4` local gates in `Z[zeta_7, sqrt(2)]` (`D=12`) and `Z[zeta_24, sqrt(5)]` (`D=16`)."""
    gates = {}
    # --- Z7S2 (`D = 12`) ---
    # S_a7 = diag(1, z, z^4, z^2), scale = 1:
    S_a7 = np.zeros((4, 4, 12), dtype=np.int64)
    S_a7[0, 0, 0] = 1
    S_a7[1, 1, 1] = 1
    S_a7[2, 2, 4] = 1
    S_a7[3, 3, 2] = 1
    gates["S_a7"] = S_a7

    T_a7 = np.zeros((4, 4, 12), dtype=np.int64)
    T_a7[0, 0, 0] = 1
    T_a7[1, 2, 0] = 1
    T_a7[2, 3, 0] = 1
    T_a7[3, 1, 0] = 1
    gates["T_a7"] = T_a7

    # M_raw for W_a7 = M_raw / (p7 - q7) (`8-site scale = +2401` on 4a, `-2401` on 4b!):
    # p7 = z + z^2 + z^4; q7 = -1 - p7; p7^2 = -2 - p7!
    p7_v = np.zeros(12, dtype=np.int64)
    p7_v[[1, 2, 4]] = 1
    one_v = np.zeros(12, dtype=np.int64)
    one_v[0] = 1
    q7_v = -one_v - p7_v
    p7_sq = -2 * one_v - p7_v
    M_w = np.zeros((4, 4, 12), dtype=np.int64)
    M_w[0, 0] = p7_sq
    for r in range(1, 4):
        M_w[0, r] = one_v
        M_w[r, 0] = one_v
        for c in range(1, 4):
            M_w[r, c] = -q7_v if r == c else -p7_v
    gates["W_a7_raw"] = M_w
    gates["W_a7_raw_conj"] = z7s2_conj_arr(M_w)

    # T_sl = diag(1, z^4, z^2, z), scale = 1:
    T_sl = np.zeros((4, 4, 12), dtype=np.int64)
    T_sl[0, 0, 0] = 1
    T_sl[1, 1, 4] = 1
    T_sl[2, 2, 2] = 1
    T_sl[3, 3, 1] = 1
    gates["T_sl"] = T_sl

    # S_sl_raw = (p7 - q7) * S_sl (`8-site scale = +2401`!):
    s2_v = np.zeros(12, dtype=np.int64)
    s2_v[6] = 1  # 1 * sqrt(2)
    S_sl = np.zeros((4, 4, 12), dtype=np.int64)
    S_sl[0, 0] = one_v
    vals124 = [1, 2, 4]
    for ia, a in enumerate(vals124):
        S_sl[0, 1 + ia] = s2_v
        S_sl[1 + ia, 0] = s2_v
        for ib, b in enumerate(vals124):
            e1 = (a * b) % 7
            e2 = (-a * b) % 7
            v_ab = np.zeros(12, dtype=np.int64)
            v_ab[:6] = Z7_POWS[e1] + Z7_POWS[e2]
            S_sl[1 + ia, 1 + ib] = v_ab
    gates["S_sl_raw"] = S_sl

    # --- Z24S5 (`D = 16`) ---
    def z24_elem(exp_list: list[tuple[int, int]], s5_part: bool = False) -> np.ndarray:
        v = np.zeros(16, dtype=np.int64)
        off = 8 if s5_part else 0
        for coeff, e in exp_list:
            v[off : off + 8] += coeff * ZETA24_POWS[e % 24]
        return v

    z_one = z24_elem([(1, 0)])
    z_s2 = z24_elem([(1, 3), (-1, 9)])   # zeta_24^3 - zeta_24^9 = sqrt(2)
    z_s3 = z24_elem([(1, 2), (-1, 10)])  # zeta_24^2 - zeta_24^10 = sqrt(3)
    z_s15 = z24_elem([(1, 2), (-1, 10)], s5_part=True)  # sqrt(3) * sqrt(5) = sqrt(15)

    # F1 (`8-site scale = 1`):
    F1 = np.zeros((4, 4, 16), dtype=np.int64)
    F1[0, 0] = z_one
    F1[1, 1] = z_one
    F1[2, 2] = z24_elem([(1, 8)])
    F1[3, 3] = z24_elem([(1, 16)])
    gates["F1"] = F1

    # sqrt(3) * F2 (`8-site scale = 3^4 = 81`):
    F2 = np.zeros((4, 4, 16), dtype=np.int64)
    F2[0, 0], F2[0, 3] = z_one, z_s2
    F2[1, 1], F2[1, 2] = -z_one, z_s2
    F2[2, 1], F2[2, 2] = z_s2, z_one
    F2[3, 0], F2[3, 3] = z_s2, -z_one
    gates["F2_s3"] = F2

    # 2 * F3 (`8-site scale = 2^8 = 256`):
    F3 = np.zeros((4, 4, 16), dtype=np.int64)
    F3[0, 0], F3[0, 1] = z_s3, z_one
    F3[1, 0], F3[1, 1] = z_one, -z_s3
    F3[2, 3], F3[3, 2] = 2 * z_one, 2 * z_one
    gates["F3_2"] = F3

    # 3 * F2p (`8-site scale = 3^8 = 6561`):
    F2p = np.zeros((4, 4, 16), dtype=np.int64)
    F2p[0, 0] = 3 * z_one
    for r in range(1, 4):
        for c in range(1, 4):
            F2p[r, c] = (-z_one) if r == c else (2 * z_one)
    gates["F2p_3"] = F2p

    # 4 * F3p (`8-site scale = 4^8 = 65536`):
    F3p = np.zeros((4, 4, 16), dtype=np.int64)
    F3p[0, 0], F3p[0, 1] = -z_one, z_s15
    F3p[1, 0], F3p[1, 1] = z_s15, z_one
    F3p[2, 3], F3p[3, 2] = 4 * z_one, 4 * z_one
    gates["F3p_4"] = F3p

    # SU(2) x I_2 and I_2 x SU(2) gates:
    def kron2_z24s5(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return z24s5_mul_arr(A[:, None, :, None, :], B[None, :, None, :, :]).reshape(4, 4, 16)

    I2 = np.zeros((2, 2, 16), dtype=np.int64)
    I2[0, 0] = z_one
    I2[1, 1] = z_one

    # 2 * S_su2 (`8-site scale = 256`):
    S2 = np.zeros((2, 2, 16), dtype=np.int64)
    S2[0, 0] = z24_elem([(-1, 0), (1, 6)])
    S2[0, 1] = z24_elem([(-1, 0), (1, 6)])
    S2[1, 0] = z24_elem([(1, 0), (1, 6)])
    S2[1, 1] = z24_elem([(-1, 0), (-1, 6)])

    # U_su2 = diag(zeta_24^3, zeta_24^21) (`8-site scale = 1`):
    U2 = np.zeros((2, 2, 16), dtype=np.int64)
    U2[0, 0] = z24_elem([(1, 3)])
    U2[1, 1] = z24_elem([(1, 21)])
    U2_sq = np.zeros((2, 2, 16), dtype=np.int64)
    U2_sq[0, 0] = z24_elem([(1, 6)])
    U2_sq[1, 1] = z24_elem([(-1, 6)])

    # 4 * V_su2 (`8-site scale = 65536`):
    # `[[2i, (1 - s5) - i(1 + s5)], [-(1 - s5) - i(1 + s5), -2i]]`
    V2 = np.zeros((2, 2, 16), dtype=np.int64)
    V2[0, 0] = z24_elem([(2, 6)])
    V2[1, 1] = z24_elem([(-2, 6)])
    V2[0, 1] = z24_elem([(1, 0), (-1, 6)]) + z24_elem([(-1, 0), (-1, 6)], s5_part=True)
    V2[1, 0] = z24_elem([(-1, 0), (-1, 6)]) + z24_elem([(1, 0), (-1, 6)], s5_part=True)

    gates["S_q0_2"] = kron2_z24s5(S2, I2)
    gates["S_q1_2"] = kron2_z24s5(I2, S2)
    gates["U_q0"] = kron2_z24s5(U2, I2)
    gates["U2_q0"] = kron2_z24s5(U2_sq, I2)
    gates["U2_q1"] = kron2_z24s5(I2, U2_sq)
    gates["V_q1_4"] = kron2_z24s5(I2, V2)
    return gates


def build_2a7_group_and_words() -> dict[str, Any]:
    """Builds exact `2.A_7` (`order 5,040`) in `F_{839}[i]`, its `A_7` homomorphism, and shortest words in `(S, T, W)`."""
    rt = build_f839_roots()
    b7, p7, q7, s7i = rt["b7"], rt["p7"], rt["q7"], rt["s7i"]

    def mk4(grid):
        M = np.zeros((2, 4, 4), dtype=np.int64)
        for r in range(4):
            for c in range(4):
                v = grid[r][c]
                if isinstance(v, int):
                    M[0, r, c] = v % P_MOD
                else:
                    M[0, r, c], M[1, r, c] = v[0] % P_MOD, v[1] % P_MOD
        return M

    S = mk4([[1, 0, 0, 0], [0, b7, 0, 0], [0, 0, f2_pow(b7, 4), 0], [0, 0, 0, f2_pow(b7, 2)]])
    T = mk4([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]])
    np7, nq7 = f2_sub((0, 0), p7), f2_sub((0, 0), q7)
    iv = f2_inv(s7i)
    W_raw = mk4([[f2_mul(p7, p7), 1, 1, 1], [1, nq7, np7, np7], [1, np7, nq7, np7], [1, np7, np7, nq7]])
    W = np.stack([(iv[0] * W_raw[0] - iv[1] * W_raw[1]) % P_MOD, (iv[0] * W_raw[1] + iv[1] * W_raw[0]) % P_MOD], axis=0)

    I4 = mk4([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    gens = [S, T, W]
    elems = [I4]
    words: dict[tuple[int, ...], tuple[int, ...]] = {tuple(I4.ravel().tolist()): ()}
    qi = 0
    while qi < len(elems):
        cur = elems[qi]
        cw = words[tuple(cur.ravel().tolist())]
        qi += 1
        for gi, g in enumerate(gens):
            nx = mat_mul_f2(g, cur)
            k = tuple(nx.ravel().tolist())
            if k not in words:
                words[k] = (gi,) + cw
                elems.append(nx)
    assert len(elems) == 5040

    # Find index-7 subgroup `H_720 = 2.A_6`:
    H_720 = None
    for i in range(1, 80):
        for j in range(i + 1, 150):
            sub = [I4]
            sn = {tuple(I4.ravel().tolist())}
            q2 = 0
            ok = True
            while q2 < len(sub):
                u = sub[q2]
                q2 += 1
                for h_g in (elems[i], elems[j]):
                    nx = mat_mul_f2(h_g, u)
                    kn = tuple(nx.ravel().tolist())
                    if kn not in sn:
                        sn.add(kn)
                        sub.append(nx)
                        if len(sub) > 720:
                            ok = False
                            break
                if not ok:
                    break
            if ok and len(sub) == 720:
                H_720 = sub
                break
        if H_720 is not None:
            break
    assert H_720 is not None

    coset_of = {}
    reps7 = []
    for U in elems:
        ku = tuple(U.ravel().tolist())
        if ku in coset_of:
            continue
        cid = len(reps7)
        reps7.append(U)
        for h in H_720:
            coset_of[tuple(mat_mul_f2(U, h).ravel().tolist())] = cid
    perms = []
    for U in elems:
        fwd = [coset_of[tuple(mat_mul_f2(U, reps7[i]).ravel().tolist())] for i in range(7)] + [7]
        inv_p = [0] * 8
        for idx_i, fi in enumerate(fwd):
            inv_p[fi] = idx_i
        perms.append(tuple(inv_p))

    # Build 3-layer tower: `G_5040 > H_336 = <S, W> (2.PSL(2,7), order 336) > H_42 = <S, T, -I> (order 42)`:
    def close_sub(sub_gens, cap: int = 6000):
        sub = [I4]
        sn = {tuple(I4.ravel().tolist())}
        q2 = 0
        while q2 < len(sub):
            u = sub[q2]
            q2 += 1
            for g in sub_gens:
                nx = mat_mul_f2(g, u)
                kn = tuple(nx.ravel().tolist())
                if kn not in sn:
                    sn.add(kn)
                    sub.append(nx)
                    if len(sub) > cap:
                        raise RuntimeError
        return sub

    def left_transversal(big, sub):
        cov = set()
        reps = []
        big_sorted = sorted(big, key=lambda u: sum(1 for x in words[tuple(u.ravel().tolist())] if x == 2))
        for g in big_sorted:
            gk = tuple(g.ravel().tolist())
            if gk in cov:
                continue
            reps.append(g)
            for h in sub:
                cov.add(tuple(mat_mul_f2(g, h).ravel().tolist()))
        assert len(reps) * len(sub) == len(big)
        return reps

    # Build exact descending subgroup tower `G_5040 > H_720 > H_120 > H_24 > ... > {I_4}` (`28` total coset reps!):
    tower = [elems, H_720]
    while len(tower[-1]) > 1:
        cur = tower[-1]
        if len(cur) <= 12:
            tower.append([I4])
            break
        best_s = None
        for i in range(1, min(len(cur), 35)):
            try:
                c1 = close_sub([cur[i]], cap=len(cur) - 1)
                if best_s is None or len(c1) > len(best_s):
                    best_s = c1
            except RuntimeError:
                pass
        for i in range(1, min(len(cur), 28)):
            for j in range(i + 1, min(len(cur), 42)):
                try:
                    c2 = close_sub([cur[i], cur[j]], cap=len(cur) - 1)
                    if best_s is None or len(c2) > len(best_s):
                        best_s = c2
                        if len(cur) // len(best_s) <= 6:
                            break
                except RuntimeError:
                    pass
            if best_s is not None and len(cur) // len(best_s) <= 6:
                break
        tower.append(best_s if best_s is not None else [I4])

    coset_layers = []
    for t_i in range(len(tower) - 1, 0, -1):
        coset_layers.append(left_transversal(tower[t_i - 1], tower[t_i]))

    p_map = {tuple(U.ravel().tolist()): perms[i] for i, U in enumerate(elems)}
    return {
        "S": S, "T": T, "W": W, "elems": elems, "perms": perms, "p_map": p_map,
        "words": words, "coset_layers": coset_layers,
    }


def project_2a7_seeds_exact_z7(seed_kets: list[int], conj_last: bool, a7_data: dict[str, Any], gates: dict[str, np.ndarray]) -> np.ndarray:
    """
    Reconstructs the exact `Z[zeta_7]` basis `X` (`shape (24, 65536, 12)`) from `seed_kets` (`len == 24`)
    via scalar `F_Q` Galois Vandermonde interpolation (`Q = 99,999,481 === 1 mod 840`, `~2.5s` in pure `int64`),
    followed by unconditional characteristic-zero `int64` generator-invariance verification on `(S, T, W)`!
    """
    Q_SP = 99_999_481
    G840_SP = 74_436_030
    r7_base = pow(G840_SP, 120, Q_SP)
    roots6 = [pow(r7_base, m, Q_SP) for m in range(1, 7)]

    # Exact 6x6 inverse Vandermonde matrix `V_inv` mod `Q_SP` (`V_{m, k} = roots6[m]^k`):
    aug = np.zeros((6, 12), dtype=np.int64)
    for m in range(6):
        for k in range(6):
            aug[m, k] = pow(roots6[m], k, Q_SP)
        aug[m, 6 + m] = 1
    for col in range(6):
        piv = next(r for r in range(col, 6) if aug[r, col] != 0)
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        iv = pow(int(aug[col, col]), Q_SP - 2, Q_SP)
        aug[col] = (aug[col] * iv) % Q_SP
        for r in range(6):
            if r != col and aug[r, col] != 0:
                aug[r] = (aug[r] - int(aug[r, col]) * aug[col]) % Q_SP
    V_van_inv = aug[:, 6:].copy()

    d = len(seed_kets)
    p_map = a7_data["p_map"]
    words = a7_data["words"]
    pS = p_map[tuple(a7_data["S"].ravel().tolist())]
    pT = p_map[tuple(a7_data["T"].ravel().tolist())]
    pW = p_map[tuple(a7_data["W"].ravel().tolist())]

    kets = np.arange(65536, dtype=np.int32)
    q_dig = [(kets >> (2 * (7 - s))) & 3 for s in range(8)]
    s_exp4 = np.array([0, 1, 4, 2], dtype=np.int32)
    inv_pS = [0] * 8
    inv_pT = [0] * 8
    for k in range(8):
        inv_pS[pS[k]] = k
        inv_pT[pT[k]] = k
    src_S = sum(q_dig[inv_pS[s]] << (2 * (7 - s)) for s in range(8))
    ph_S = sum(
        ((-s_exp4[q_dig[s]]) if (conj_last and s == 7) else s_exp4[q_dig[s]])
        for s in range(8)
    ) % 7
    t_map4 = np.array([0, 2, 3, 1], dtype=np.int32)
    src_T = sum(t_map4[q_dig[inv_pT[s]]] << (2 * (7 - s)) for s in range(8))

    evals_6 = np.empty((6, d * 65536), dtype=np.int64)
    for m_idx, z_q in enumerate(roots6):
        z_pows_q = np.array([pow(z_q, e, Q_SP) for e in range(7)], dtype=np.int64)
        ph_S_vec = z_pows_q[ph_S]
        p7_q = (z_pows_q[1] + z_pows_q[2] + z_pows_q[4]) % Q_SP
        q7_q = (z_pows_q[3] + z_pows_q[5] + z_pows_q[6]) % Q_SP
        iv_s7 = pow(int((p7_q - q7_q) % Q_SP), Q_SP - 2, Q_SP)
        # Exploiting exact symmetry of `W_q = iv_s7 * [[p7^2, 1, 1, 1], [1, -q7, -p7, -p7], ...]` (`7` SIMD ops instead of `int64 @`!):
        w_a = (iv_s7 * ((p7_q * p7_q) % Q_SP)) % Q_SP
        w_1 = iv_s7 % Q_SP
        w_d = (iv_s7 * ((-p7_q) % Q_SP)) % Q_SP
        w_bd = (iv_s7 * ((p7_q - q7_q) % Q_SP)) % Q_SP  # == 1!
        wc_inv = (-iv_s7) % Q_SP
        wc_a = (wc_inv * ((q7_q * q7_q) % Q_SP)) % Q_SP
        wc_1 = wc_inv
        wc_d = (wc_inv * ((-q7_q) % Q_SP)) % Q_SP
        wc_bd = (wc_inv * ((q7_q - p7_q) % Q_SP)) % Q_SP  # == 1!

        Xm = np.zeros((d, 65536), dtype=np.int64)
        for r, k in enumerate(seed_kets):
            Xm[r, int(k)] = 1

        for layer_reps in a7_data["coset_layers"]:
            acc_m = np.zeros_like(Xm)
            for u in layer_reps:
                w_seq = words[tuple(u.ravel().tolist())]
                cur = Xm
                for g_i in reversed(w_seq):
                    if g_i == 0:
                        cur = (cur[:, src_S] * ph_S_vec[None, :]) % Q_SP
                    elif g_i == 1:
                        cur = cur[:, src_T]
                    else:
                        Vt = np.transpose(cur.reshape((d,) + (4,) * 8), (0,) + tuple(x + 1 for x in pW)).copy()
                        for site in range(8):
                            mv = np.moveaxis(Vt, site + 1, 0)
                            s123 = mv[1] + mv[2] + mv[3]
                            if conj_last and site == 7:
                                r0 = (wc_a * mv[0] + wc_1 * s123) % Q_SP
                                base = wc_1 * mv[0] + wc_d * s123
                                r1 = (base + wc_bd * mv[1]) % Q_SP
                                r2 = (base + wc_bd * mv[2]) % Q_SP
                                r3 = (base + wc_bd * mv[3]) % Q_SP
                            else:
                                r0 = (w_a * mv[0] + w_1 * s123) % Q_SP
                                base = w_1 * mv[0] + w_d * s123
                                r1 = (base + w_bd * mv[1]) % Q_SP
                                r2 = (base + w_bd * mv[2]) % Q_SP
                                r3 = (base + w_bd * mv[3]) % Q_SP
                            Vt = np.moveaxis(np.stack([r0, r1, r2, r3], axis=0), 0, site + 1)
                        cur = Vt.reshape(d, 65536)
                acc_m = (acc_m + cur) % Q_SP
            Xm = acc_m

        # Multiply by `2401` (`= 7^4`) so every entry lies in `Z[zeta_7]` with `|coeff| <= 24,202,080 < Q_SP // 2`!
        evals_6[m_idx] = ((2401 * Xm) % Q_SP).ravel()

    coeffs_mod = (V_van_inv @ evals_6) % Q_SP  # (6, d * 65536)
    half_q = Q_SP // 2
    coeffs_signed = np.where(coeffs_mod > half_q, coeffs_mod - Q_SP, coeffs_mod)
    X = np.transpose(coeffs_signed.reshape(6, d, 65536), (1, 2, 0)).copy()
    for r in range(d):
        g = int(np.gcd.reduce(X[r].ravel()))
        if g > 1:
            X[r] //= g

    # Unconditional characteristic-zero `int64` generator-invariance verification on `(S, T, W)`:
    z7_mul_mats = [np.zeros((6, 6), dtype=np.int64) for _ in range(7)]
    for e in range(7):
        for m in range(6):
            z7_mul_mats[e][m] = Z7_POWS[(m + e) % 7]
    gS = X[:, src_S, :]
    chk_S = np.empty_like(gS)
    for e in range(7):
        mk = (ph_S == e)
        if np.any(mk):
            chk_S[:, mk, :] = gS[:, mk, :] @ z7_mul_mats[e]
    assert np.array_equal(chk_S, X), "2.A_7 exact S invariance failed!"
    assert np.array_equal(X[:, src_T, :], X), "2.A_7 exact T invariance failed!"
    X12 = np.concatenate([X, np.zeros_like(X)], axis=-1)
    Wc_last = gates["W_a7_raw_conj"] if conj_last else gates["W_a7_raw"]
    TW12 = apply_8site_local_gate_arr(X12, gates["W_a7_raw"], z7s2_mul_arr, perm8=pW, U4_last=Wc_last)
    sgn_w = -2401 if conj_last else 2401
    assert np.array_equal(TW12, sgn_w * X12), "2.A_7 exact W invariance failed!"
    return X12


# ============================================================================
# 5. Exact Marginal Assembly & Master Zero-Trust Verifier (`Theorems 38A-C`)
# ============================================================================

def eval_sparse_farkas_terms_exact(
    V: np.ndarray,
    terms: list[dict[str, Any]],
    field_kind: str,
) -> tuple[list[list[tuple[Fraction, ...]]], Fraction]:
    """
    Constructs exact Hermitian matrix `S = sum_k w_k V^H (E_k x I) V` over `Q(zeta_7, sqrt(2))` or `Q(zeta_24, sqrt(5))`
    from sparse trace-zero marginal terms (`diag`: `256|r><r| - I_256`; `re`: `|r><c| + |c><r|`; `im`: `i(|r><c| - |c><r|)`
    or for Z7 `(p7 - q7)*(|r><c| - |c><r|)` which is ALSO skew-Hermitian * pure-imaginary = Hermitian trace-zero!),
    and certifies `S >> 0` via exact Hermitian `LDL^dagger`!
    """
    d, _, D = V.shape
    if field_kind == "Z7S2":
        f_ops = FIELD_Z7S2
        mul_arr = z7s2_mul_arr
        conj_arr = z7s2_conj_arr
        # Pure imaginary multiplier `i_mult`: in `Q(zeta_7)` we use `p7 - q7 = i*sqrt(7)` (`exact in Z[zeta_7]!`):
        i_mult = np.zeros(12, dtype=np.int64)
        i_mult[0] = 1
        i_mult[[1, 2, 4]] = 2  # p7 - q7 = 1 + 2*p7 (`since q7 = -1 - p7 => p7 - q7 = 2*p7 + 1`, conj = `2*q7 + 1 = -2*p7 - 1 = -(p7 - q7)`!)
    else:
        f_ops = FIELD_Z24S5
        mul_arr = z24s5_mul_arr
        conj_arr = z24s5_conj_arr
        i_mult = np.zeros(16, dtype=np.int64)
        i_mult[6] = 1  # +i = zeta_24^6 (`conj = -zeta_24^6`)!

    Vc = conj_arr(V)
    V_obj = V.astype(np.int64)
    Vc_obj = Vc.astype(np.int64)

    def _exact_int_gram(A_i: np.ndarray, B_j: np.ndarray) -> list[list[int]]:
        ma = int(np.max(np.abs(A_i)))
        mb = int(np.max(np.abs(B_j)))
        if ma == 0 or mb == 0:
            return [[0] * d for _ in range(d)]
        K_len = A_i.shape[1]
        prod_ab = ma * mb
        if prod_ab <= 4_000_000_000_000_000_000 // K_len:
            return (A_i @ B_j.T).tolist()
        chunk = max(1, 4_000_000_000_000_000_000 // prod_ab)
        if chunk >= 16:
            acc = [[0] * d for _ in range(d)]
            for s0 in range(0, K_len, chunk):
                blk = (A_i[:, s0 : s0 + chunk] @ B_j[:, s0 : s0 + chunk].T).tolist()
                for r_a in range(d):
                    row_acc = acc[r_a]
                    row_blk = blk[r_a]
                    for r_b in range(d):
                        row_acc[r_b] += row_blk[r_b]
            return acc
        M_obj = A_i.astype(object) @ B_j.astype(object).T
        return [[int(M_obj[r_a, r_b]) for r_b in range(d)] for r_a in range(d)]

    def dot_ket_slices(Ua_conj: np.ndarray, Ub: np.ndarray) -> list[list[tuple[Fraction, ...]]]:
        if field_kind == "Z7S2":
            has_s2 = bool(np.any(Ub[..., 6:] != 0) or np.any(Ua_conj[..., 6:] != 0))
            active_m = 12 if has_s2 else 6
            M_out = [[f_ops["zero"] for _ in range(d)] for _ in range(d)]
            P_ij = {}
            for i in range(active_m):
                A_i = Ua_conj[:, :, i]
                for j in range(active_m):
                    P_ij[(i, j)] = _exact_int_gram(A_i, Ub[:, :, j])
            for a in range(d):
                for b in range(d):
                    conv00 = [0] * 11
                    for i in range(6):
                        for j in range(6):
                            conv00[i + j] += P_ij[(i, j)][a][b]
                    for dg in range(10, 6, -1):
                        conv00[dg - 7] += conv00[dg]
                    p00 = [conv00[k] - conv00[6] for k in range(6)]
                    if not has_s2:
                        M_out[a][b] = tuple(Fraction(p00[k], 1) for k in range(6)) + tuple(Fraction(0) for _ in range(6))
                    else:
                        conv11 = [0] * 11
                        conv01 = [0] * 11
                        for i in range(6):
                            for j in range(6):
                                conv11[i + j] += P_ij[(6 + i, 6 + j)][a][b]
                                conv01[i + j] += P_ij[(i, 6 + j)][a][b] + P_ij[(6 + i, j)][a][b]
                        for dg in range(10, 6, -1):
                            conv11[dg - 7] += conv11[dg]
                            conv01[dg - 7] += conv01[dg]
                        p11 = [conv11[k] - conv11[6] for k in range(6)]
                        p01 = [conv01[k] - conv01[6] for k in range(6)]
                        M_out[a][b] = tuple(Fraction(p00[k] + 2 * p11[k], 1) for k in range(6)) + tuple(Fraction(p01[k], 1) for k in range(6))
            return M_out
        else:
            has_s5 = bool(np.any(Ub[..., 8:] != 0) or np.any(Ua_conj[..., 8:] != 0))
            active_m = 16 if has_s5 else 8
            P_ij = {}
            for i in range(active_m):
                A_i = Ua_conj[:, :, i]
                for j in range(active_m):
                    P_ij[(i, j)] = _exact_int_gram(A_i, Ub[:, :, j])
            M_out = [[f_ops["zero"] for _ in range(d)] for _ in range(d)]
            for a in range(d):
                for b in range(d):
                    conv00 = [0] * 15
                    for i in range(8):
                        for j in range(8):
                            conv00[i + j] += P_ij[(i, j)][a][b]
                    for dg in range(14, 7, -1):
                        conv00[dg - 4] += conv00[dg]
                        conv00[dg - 8] -= conv00[dg]
                    if not has_s5:
                        M_out[a][b] = tuple(Fraction(conv00[k], 1) for k in range(8)) + QZ24_ZERO
                    else:
                        conv11 = [0] * 15
                        conv01 = [0] * 15
                        for i in range(8):
                            for j in range(8):
                                conv11[i + j] += P_ij[(8 + i, 8 + j)][a][b]
                                conv01[i + j] += P_ij[(i, 8 + j)][a][b] + P_ij[(8 + i, j)][a][b]
                        for dg in range(14, 7, -1):
                            conv11[dg - 4] += conv11[dg]
                            conv11[dg - 8] -= conv11[dg]
                            conv01[dg - 4] += conv01[dg]
                            conv01[dg - 8] -= conv01[dg]
                        M_out[a][b] = (
                            tuple(Fraction(conv00[k] + 5 * conv11[k], 1) for k in range(8))
                            + tuple(Fraction(conv01[k], 1) for k in range(8))
                        )
            return M_out

    Gram = dot_ket_slices(Vc_obj, V_obj)
    Vt_obj = V_obj.reshape((d,) + (4,) * 8 + (D,))
    Vct_obj = Vc_obj.reshape((d,) + (4,) * 8 + (D,))
    cut_cache = {}
    S_mat = [[f_ops["zero"] for _ in range(d)] for _ in range(d)]
    im_q = tuple(Fraction(int(x), 1) for x in i_mult)

    for tm in terms:
        ci = int(tm["cut_idx"])
        side = int(tm["side"])
        kind = tm["kind"]
        ri = int(tm["r_i"])
        cj = int(tm.get("c_j", 0))
        wq = Fraction(tm["weight_q"])
        if wq == 0:
            continue
        if ci not in cut_cache:
            A = CUTS_35[ci]
            Ac = tuple(x for x in range(8) if x not in A)
            ax = (0,) + tuple(x + 1 for x in A) + tuple(x + 1 for x in Ac) + (9,)
            cut_cache[ci] = (
                np.transpose(Vct_obj, ax).reshape(d, 256, 256, D),
                np.transpose(Vt_obj, ax).reshape(d, 256, 256, D),
            )
        Mc_conj, Mc = cut_cache[ci]
        if side == 0:
            ui_c, vi = Mc_conj[:, ri, :, :], Mc[:, ri, :, :]
            uj_c, vj = Mc_conj[:, cj, :, :], Mc[:, cj, :, :]
        else:
            ui_c, vi = Mc_conj[:, :, ri, :], Mc[:, :, ri, :]
            uj_c, vj = Mc_conj[:, :, cj, :], Mc[:, :, cj, :]

        if kind == "diag":
            # `256 |ri><ri| - I_256`:
            R_ii = dot_ket_slices(ui_c, vi)
            for a in range(d):
                for b in range(d):
                    term_ab = f_ops["sub"](tuple(256 * x for x in R_ii[a][b]), Gram[a][b])
                    S_mat[a][b] = f_ops["add"](S_mat[a][b], tuple(wq * x for x in term_ab))
        else:
            assert ri != cj
            R_ij = dot_ket_slices(ui_c, vj)
            for a in range(d):
                for b in range(d):
                    # Note `R_ji[a][b] == conj(R_ij[b][a])`!
                    r_ji_ab = f_ops["conj"](R_ij[b][a])
                    if kind == "re":
                        term_ab = f_ops["add"](R_ij[a][b], r_ji_ab)
                    elif kind == "im":
                        # `i_mult * (R_ij - R_ji)` (`Hermitian since conj(i_mult) == -i_mult`!):
                        term_ab = f_ops["mul"](im_q, f_ops["sub"](R_ij[a][b], r_ji_ab))
                    else:
                        raise AssertionError(f"Unknown term kind {kind}")
                    S_mat[a][b] = f_ops["add"](S_mat[a][b], tuple(wq * x for x in term_ab))

    min_piv = exact_hermitian_ldl_positive(S_mat, f_ops)
    return S_mat, min_piv


def verify_theorems_38abc_zero_trust(cert: dict[str, Any] | None = None) -> dict[str, Any]:
    """Master zero-floating-point verifier for Theorems 38A, 38B, and 38C."""
    repo_root = Path(__file__).resolve().parents[2]
    if cert is None:
        cert = json.loads((repo_root / "certificates" / "theorem38_blichfeldt_and_nonclifford_subspaces.json").read_text())

    # -------------------------------------------------------------------------
    # 1. Theorem 38A(i): Exact Schur-Weyl Littlewood-Richardson Rank <= 86 < 256 for Sp(4, 3) (and VII*-IX*)
    # -------------------------------------------------------------------------
    # Every U in Sp(4, 3) <= Sp(4, C) <= SL(4, C) fixes S^{(2,2,2,2)} (`dim 14`), and on any 4:4 cut `(C^4)^{x4}`,
    # only Young diagrams `mu |- 4` contained in `(2,2,2,2)` (`mu_1 <= 2`) can couple: `mu in {(2,2), (2,1,1), (1,1,1,1)}`.
    # Compute exact GL(4) Weyl dimension & S_4 hook-length dimensions over Z:
    def s4_dim_and_gl4_dim(mu: tuple[int, ...]) -> tuple[int, int]:
        mu_pad = mu + (0,) * (4 - len(mu))
        # Hook-length formula for S_4:
        prod_h = 1
        for r, row_len in enumerate(mu):
            for c in range(row_len):
                arm = row_len - c - 1
                leg = sum(1 for r2 in range(r + 1, len(mu)) if mu[r2] > c)
                prod_h *= arm + leg + 1
        d_s4 = 24 // prod_h
        # Weyl dimension formula for GL(4): prod_{0<=i<j<4} (mu_i - mu_j + j - i) / (j - i):
        num_w, den_w = 1, 1
        for i in range(4):
            for j in range(i + 1, 4):
                num_w *= mu_pad[i] - mu_pad[j] + (j - i)
                den_w *= j - i
        return d_s4, num_w // den_w

    sp43_rk_cap = sum(math.prod(s4_dim_and_gl4_dim(mu)) for mu in ((2, 2), (2, 1, 1), (1, 1, 1, 1)))
    assert sp43_rk_cap == 86 and sp43_rk_cap < 256

    # -------------------------------------------------------------------------
    # 2. Theorem 38A(ii): Exact F_{839}[i] *-Ring Rank 226 < 256 for Pure Diagonal 2.A_7 (`dim 29`, Id_8)
    # -------------------------------------------------------------------------
    a7_data = build_2a7_group_and_words()
    elems_2a7 = a7_data["elems"]
    assert len(elems_2a7) == 5040

    def kron4_f2(U: np.ndarray) -> np.ndarray:
        def k2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            re = (np.kron(A[0], B[0]) - np.kron(A[1], B[1])) % P_MOD
            im = (np.kron(A[0], B[1]) + np.kron(A[1], B[0])) % P_MOD
            return np.stack([re, im], axis=0)
        U2 = k2(U, U)
        return k2(U2, U2)

    P_dual_re = np.zeros((256, 256), dtype=np.int64)
    P_dual_im = np.zeros((256, 256), dtype=np.int64)
    inv_5040 = pow(5040 % P_MOD, P_MOD - 2, P_MOD)
    tr8_sum = (0, 0)
    for U in elems_2a7:
        tr_u = (int(np.trace(U[0])) % P_MOD, int(np.trace(U[1])) % P_MOD)
        tr4 = f2_pow(tr_u, 4)
        tr8_sum = f2_add(tr8_sum, f2_mul(tr4, tr4))
        if tr4 == (0, 0):
            continue
        U4 = kron4_f2(U)
        P_dual_re = (P_dual_re + tr4[0] * U4[0] - tr4[1] * U4[1]) % P_MOD
        P_dual_im = (P_dual_im + tr4[0] * U4[1] + tr4[1] * U4[0]) % P_MOD
    P_dual_re = (P_dual_re * inv_5040) % P_MOD
    P_dual_im = (P_dual_im * inv_5040) % P_MOD
    diag_2a7_dim_mod = (tr8_sum[0] * inv_5040) % P_MOD
    assert tr8_sum[1] == 0 and diag_2a7_dim_mod == 29
    rk_pdual_2a7 = rank_f2_rows(P_dual_re, P_dual_im)
    assert rk_pdual_2a7 == 226 and rk_pdual_2a7 < 256

    # -------------------------------------------------------------------------
    # 3. Theorem 38B: Exact Characteristic-Zero Cyclotomic Bases & Hermitian LDL^dagger Farkas Proofs
    #    for All 10 Covariant 2.A_7 & Primitive Blichfeldt Couplings
    # -------------------------------------------------------------------------
    gates = build_exact_z7s2_and_z24s5_gates()
    rt = build_f839_roots()
    z24_f2_pows = [f2_pow(rt["z24"], k) for k in range(8)]
    b7_f2_pows = [f2_pow(rt["b7"], k) for k in range(6)]
    s2_f2 = (rt["s2"], 0)
    s5_f2 = (rt["s5"], 0)

    def map_z7s2_to_f2(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = np.zeros(V.shape[:-1], dtype=np.int64)
        I = np.zeros(V.shape[:-1], dtype=np.int64)
        for k in range(6):
            br, bi = b7_f2_pows[k]
            if np.any(V[..., k]):
                R = (R + br * V[..., k]) % P_MOD
                I = (I + bi * V[..., k]) % P_MOD
            if np.any(V[..., 6 + k]):
                sr, si = f2_mul(s2_f2, (br, bi))
                R = (R + sr * V[..., 6 + k]) % P_MOD
                I = (I + si * V[..., 6 + k]) % P_MOD
        return R, I

    def map_z24s5_to_f2(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = np.zeros(V.shape[:-1], dtype=np.int64)
        I = np.zeros(V.shape[:-1], dtype=np.int64)
        for k in range(8):
            zr, zi = z24_f2_pows[k]
            if np.any(V[..., k]):
                R = (R + zr * V[..., k]) % P_MOD
                I = (I + zi * V[..., k]) % P_MOD
            if np.any(V[..., 8 + k]):
                sr, si = f2_mul(s5_f2, (zr, zi))
                R = (R + sr * V[..., 8 + k]) % P_MOD
                I = (I + si * V[..., 8 + k]) % P_MOD
        return R, I

    def f8_mul(a: int, b: int) -> int:
        r = 0
        for bt in range(3):
            if (b >> bt) & 1:
                r ^= a << bt
        for dg in (4, 3):
            if (r >> dg) & 1:
                r ^= 0b1011 << (dg - 3)
        return r

    agl_add = tuple(x ^ 1 for x in range(8))
    agl_mul = tuple(f8_mul(2, x) for x in range(8))
    frob8 = tuple(f8_mul(x, x) for x in range(8))
    psl_T = (1, 2, 3, 4, 5, 6, 0, 7)
    inv7_d = {1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 6}
    psl_S = tuple(7 if x == 0 else (0 if x == 7 else (-inv7_d[x]) % 7) for x in range(8))

    P_AGL = close_perm8([agl_add, agl_mul])
    P_AGam = close_perm8([agl_add, agl_mul, frob8])
    P_PSL = close_perm8([psl_T, psl_S])
    assert (len(P_AGL), len(P_AGam), len(P_PSL)) == (56, 168, 168)

    # Verify exact cycle-trace dimension mod 839 + deterministic upper bound < 839 on 2.A7_Covariant:
    for cj_last in (True, False):
        tr_acc = (0, 0)
        for U, p8 in zip(elems_2a7, a7_data["perms"]):
            vis = [False] * 8
            prod_c = (1, 0)
            for st in range(8):
                if vis[st]:
                    continue
                cur = st
                M = np.zeros((2, 4, 4), dtype=np.int64)
                M[0] = np.eye(4, dtype=np.int64)
                while not vis[cur]:
                    vis[cur] = True
                    U_use = np.stack([U[0], (-U[1]) % P_MOD], axis=0) if (cj_last and cur == 7) else U
                    M = mat_mul_f2(M, U_use)
                    cur = p8[cur]
                prod_c = f2_mul(prod_c, (int(np.trace(M[0])) % P_MOD, int(np.trace(M[1])) % P_MOD))
            tr_acc = f2_add(tr_acc, prod_c)
        assert tr_acc[1] == 0 and (tr_acc[0] * inv_5040) % P_MOD == 24
        # Unitary cycle bound: 2*4^8 + 350*4^6 + 4688*4^4 = 2,764,800 < 5040 * 839 => dim_C == 24!
        assert 2 * (4**8) + 350 * (4**6) + 4688 * (4**4) < 5040 * P_MOD

    perm_torus_specs = {
        "I*_LiftA5_x_AGammaL18": (15, "Z24S5", [([0, 0, 1, 2], 3)], P_AGam, [("F2_s3", 81), ("F3_2", 256)]),
        "II*_RealA5_x_AGammaL18": (15, "Z24S5", [([0, 0, 1, 2], 3)], P_AGam, [("F2p_3", 6561), ("F3p_4", 65536)]),
        "V_SL27_x_AGL18": (12, "Z7S2", [([0, 4, 2, 1], 7)], P_AGL, [("S_sl_raw", 2401)]),
        "V_SL27_x_PSL27": (11, "Z7S2", [([0, 4, 2, 1], 7)], P_PSL, [("S_sl_raw", 2401)]),
        "XIII*_E6xE8_x_AGL18": (10, "Z24S5", [([1, 1, 3, 3], 4), ([1, 3, 1, 3], 4)], P_AGL, [("S_q0_2", 256), ("S_q1_2", 256), ("V_q1_4", 65536)]),
        "XV*_E7xE8_x_AGL18": (9, "Z24S5", [([1, 1, 3, 3], 4), ([1, 3, 1, 3], 4)], P_AGL, [("S_q0_2", 256), ("U_q0", 1), ("S_q1_2", 256), ("V_q1_4", 65536)]),
        "XVI*_E8xE8_x_AGL18": (8, "Z24S5", [([1, 1, 3, 3], 4), ([1, 3, 1, 3], 4)], P_AGL, [("S_q0_2", 256), ("V_q1_4", 65536), ("S_q1_2", 256)]),
        "XVI*_E8xE8_x_PSL27": (8, "Z24S5", [([1, 1, 3, 3], 4), ([1, 3, 1, 3], 4)], P_PSL, [("S_q0_2", 256), ("V_q1_4", 65536), ("S_q1_2", 256)]),
    }
    # Note for XVI*_E8xE8: also include V_q0_4! Let's add V_q0_4 right here:
    V2_4 = gates["V_q1_4"].reshape(2, 2, 2, 2, 16).transpose(1, 0, 3, 2, 4).reshape(4, 4, 16)
    gates["V_q0_4"] = V2_4
    perm_torus_specs["XVI*_E8xE8_x_AGL18"] = (8, "Z24S5", [([1, 1, 3, 3], 4), ([1, 3, 1, 3], 4)], P_AGL, [("S_q0_2", 256), ("V_q0_4", 65536), ("S_q1_2", 256), ("V_q1_4", 65536)])
    perm_torus_specs["XVI*_E8xE8_x_PSL27"] = (8, "Z24S5", [([1, 1, 3, 3], 4), ([1, 3, 1, 3], 4)], P_PSL, [("S_q0_2", 256), ("V_q0_4", 65536), ("S_q1_2", 256), ("V_q1_4", 65536)])

    blich_certs = cert["blichfeldt_farkas_certificates"]
    verified_blich = 0

    for nm_a7, cj_last in (("2.A7_Covariant_7x4a_1x4b", True), ("2.A7_Covariant_7x4a_1x4a", False)):
        gc = blich_certs[nm_a7]
        assert int(gc["exact_dim_C"]) == 24
        V_a7 = project_2a7_seeds_exact_z7(gc["seed_kets_24"], cj_last, a7_data, gates)
        Vr_f2, Vi_f2 = map_z7s2_to_f2(V_a7)
        assert rank_f2_rows(Vr_f2, Vi_f2) == 24, f"{nm_a7}: F_839[i] rank != 24"
        _, min_piv = eval_sparse_farkas_terms_exact(V_a7, gc["farkas_marginal_terms"], "Z7S2")
        assert min_piv > 0
        verified_blich += 1

    for nm, (exp_d, fkind, tw_list, p_grp, dense_glist) in perm_torus_specs.items():
        gc = blich_certs[nm]
        assert int(gc["exact_dim_C"]) == exp_d
        orbs = build_perm_torus_orbit_kets(tw_list, p_grp)
        M_orb = len(orbs)
        assert M_orb == int(gc["perm_torus_orbits"]) and M_orb < P_MOD

        # Verify upper bound `dim_C <= exp_d` via exact F_839[i] witness rows on the `M_orb` orbit basis:
        D_len = 12 if fkind == "Z7S2" else 16
        mul_fn = z7s2_mul_arr if fkind == "Z7S2" else z24s5_mul_arr
        map_f2 = map_z7s2_to_f2 if fkind == "Z7S2" else map_z24s5_to_f2

        E_re = np.zeros((M_orb, 65536), dtype=np.int64)
        E_im = np.zeros((M_orb, 65536), dtype=np.int64)
        for m_i, okets in enumerate(orbs):
            E_re[m_i, okets] = 1

        wit_eqs = gc["witness_eqs_f839"]
        used_gis = sorted({int(gi) for gi, _ in wit_eqs})
        diffs_re, diffs_im = {}, {}
        for gi in used_gis:
            g_name, g_scale8 = dense_glist[gi]
            G_z = gates[g_name][None, :, :, :]  # (1, 4, 4, D)
            Gr, Gi = map_f2(G_z[0])
            U_f2 = np.stack([Gr, Gi], axis=0)
            sc_inv = pow(g_scale8 % P_MOD, P_MOD - 2, P_MOD)
            # Apply 8-site U_f2 to E_re, E_im:
            cur_r = E_re.reshape((M_orb,) + (4,) * 8).copy()
            cur_i = E_im.reshape((M_orb,) + (4,) * 8).copy()
            for st in range(8):
                mvr = np.moveaxis(cur_r, st + 1, 0).reshape(4, -1)
                mvi = np.moveaxis(cur_i, st + 1, 0).reshape(4, -1)
                nr = (U_f2[0] @ mvr - U_f2[1] @ mvi) % P_MOD
                ni = (U_f2[0] @ mvi + U_f2[1] @ mvr) % P_MOD
                cur_r = np.moveaxis(nr.reshape((4, M_orb) + (4,) * 7), 0, st + 1)
                cur_i = np.moveaxis(ni.reshape((4, M_orb) + (4,) * 7), 0, st + 1)
            diffs_re[gi] = (cur_r.reshape(M_orb, 65536) * sc_inv - E_re) % P_MOD
            diffs_im[gi] = (cur_i.reshape(M_orb, 65536) * sc_inv - E_im) % P_MOD

        W_sub_re = np.stack([diffs_re[int(gi)][:, int(kt)] for gi, kt in wit_eqs], axis=0)
        W_sub_im = np.stack([diffs_im[int(gi)][:, int(kt)] for gi, kt in wit_eqs], axis=0)
        assert M_orb - rank_f2_rows(W_sub_re, W_sub_im) == exp_d, f"{nm}: F_839[i] upper-bound dimension mismatch"

        # Reconstruct exact characteristic-zero basis `V` (`shape (exp_d, 65536, D_len)`):
        C_arr = np.array(gc["basis_C"], dtype=np.int64)
        assert C_arr.shape == (exp_d, M_orb, D_len)
        V = np.zeros((exp_d, 65536, D_len), dtype=np.int64)
        for m_i, okets in enumerate(orbs):
            V[:, okets, :] = C_arr[:, m_i : m_i + 1, :]
        Vr_f2, Vi_f2 = map_f2(V)
        assert rank_f2_rows(Vr_f2, Vi_f2) == exp_d, f"{nm}: basis V not full rank {exp_d}"

        # Verify exact characteristic-zero generator invariance (`torus + perm` holds by construction of `orbs`; check dense gates!):
        for g_name, g_scale8 in dense_glist:
            TV = apply_8site_local_gate_arr(V, gates[g_name], mul_fn)
            assert np.array_equal(TV, g_scale8 * V), f"{nm}: exact characteristic-zero invariance failed on {g_name}"

        _, min_piv = eval_sparse_farkas_terms_exact(V, gc["farkas_marginal_terms"], fkind)
        assert min_piv > 0
        verified_blich += 1

    # -------------------------------------------------------------------------
    # 4. Theorem 38C: Non-Clifford C_3 (`T_8`, `T_8^{x2}`) & Dita-Hadamard (`zeta_8`, `zeta_5`) Twisted Subspaces
    # -------------------------------------------------------------------------
    c3_certs = cert["c3_and_dita_hadamard_certificates"]
    assert len(c3_certs) == 7
    verified_c3 = _verify_c3_and_dita_zero_trust(c3_certs, rt, P_AGam, P_PSL)

    return {
        "zero_float_verified": True,
        "sp43_schur_weyl_max_rank": sp43_rk_cap,
        "diag_2a7_f839_exact_rank": rk_pdual_2a7,
        "blichfeldt_farkas_groups_verified": verified_blich,
        "c3_dita_groups_verified": verified_c3,
    }


def _verify_c3_and_dita_zero_trust(c3_certs: dict[str, Any], rt: dict[str, Any], P_AGam: list[tuple[int, ...]], P_PSL: list[tuple[int, ...]]) -> int:
    """Verifies all 7 non-Clifford `C_3` / Dita-Hadamard twisted subspaces over `F_{839}[i]` and `Z[zeta_8]` (`zero floats`)."""
    z8 = rt["z8"]
    z5 = rt["z5"]
    inv2 = pow(2, P_MOD - 2, P_MOD)

    def mk4_f2(grid):
        M = np.zeros((2, 4, 4), dtype=np.int64)
        for r in range(4):
            for c in range(4):
                v = grid[r][c]
                if isinstance(v, int):
                    M[0, r, c] = v % P_MOD
                else:
                    M[0, r, c], M[1, r, c] = v[0] % P_MOD, v[1] % P_MOD
        return M

    I4 = mk4_f2([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    Frob_g = mk4_f2([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    X1 = mk4_f2([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    Xw = mk4_f2([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    Z1 = mk4_f2([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]])
    Zw = mk4_f2([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    T8_cs = mk4_f2([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, z8]])
    T8_qq = mk4_f2([[1, 0, 0, 0], [0, z8, 0, 0], [0, 0, z8, 0], [0, 0, 0, (0, 1)]])
    nz8 = f2_sub((0, 0), z8)
    nz5 = f2_sub((0, 0), z5)
    Dita_z8 = np.stack([(inv2 * M) % P_MOD for M in mk4_f2([[1, 1, 1, 1], [1, z8, -1, nz8], [1, -1, 1, -1], [1, nz8, -1, z8]])], axis=0)
    Dita_z5 = np.stack([(inv2 * M) % P_MOD for M in mk4_f2([[1, 1, 1, 1], [1, z5, -1, nz5], [1, -1, 1, -1], [1, nz5, -1, z5]])], axis=0)

    id8 = tuple(range(8))
    pgl_D = tuple(7 if x == 7 else (3 * x) % 7 for x in range(8))
    c8_g = (1, 2, 3, 4, 5, 6, 7, 0)
    d8_r = (7, 6, 5, 4, 3, 2, 1, 0)
    psl_T = (1, 2, 3, 4, 5, 6, 0, 7)
    inv7_d = {1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 6}
    psl_S = tuple(7 if x == 0 else (0 if x == 7 else (-inv7_d[x]) % 7) for x in range(8))
    def f8_m(a, b):
        r = 0
        for bt in range(3):
            if (b >> bt) & 1:
                r ^= a << bt
        for dg in (4, 3):
            if (r >> dg) & 1:
                r ^= 0b1011 << (dg - 3)
        return r
    agl_a = tuple(x ^ 1 for x in range(8))
    agl_m = tuple(f8_m(2, x) for x in range(8))
    fr8 = tuple(f8_m(x, x) for x in range(8))

    K16_mon = [(id8, G) for G in (X1, Xw, Z1, Zw)]
    specs = {
        "PGL27_FrobTw_x_K16_DitaZ8": (0, [(psl_T, I4), (psl_S, I4), (pgl_D, Frob_g)] + K16_mon, [(id8, Dita_z8)]),
        "AGammaL18_x_K16_DitaZ8": (1, [(agl_a, I4), (agl_m, I4), (fr8, I4)] + K16_mon, [(id8, Dita_z8)]),
        "AGammaL18_x_K16_DitaZ5": (0, [(agl_a, I4), (agl_m, I4), (fr8, I4)] + K16_mon, [(id8, Dita_z5)]),
        "PSL27_x_K16_T8qq_DitaZ8": (0, [(psl_T, I4), (psl_S, I4), (id8, T8_qq)] + K16_mon, [(id8, Dita_z8)]),
        "AGammaL18_x_T8cs_DitaZ8": (1, [(agl_a, I4), (agl_m, I4), (fr8, I4), (id8, T8_cs)], [(id8, Dita_z8)]),
        "PGL27_DitaZ8Tw_x_K16": (1, [(psl_T, I4), (psl_S, I4)] + K16_mon, [(pgl_D, Dita_z8)]),
        "D8_FrobTw_x_K16_DitaZ8_T8qq": (0, [(c8_g, I4), (d8_r, Frob_g), (id8, T8_qq)] + K16_mon, [(id8, Dita_z8)]),
    }

    kets = np.arange(65536, dtype=np.int32)
    q_dig = [(kets >> (2 * (7 - s))) & 3 for s in range(8)]
    cnt = 0
    for nm, (exp_d, mon_gens, dense_gens) in specs.items():
        gc = c3_certs[nm]
        assert int(gc["dim_C"]) == exp_d
        # Build exact monomial BFS orbits in F_{839}[i] (`monomial entries are 8th roots of unity z8^e`!):
        z8_pows = [f2_pow(z8, e) for e in range(8)]
        z8_lookup = {z8_pows[e]: e for e in range(8)}
        mon_maps = []
        for p8, Gm in mon_gens:
            inv_p = [0] * 8
            for k in range(8):
                inv_p[p8[k]] = k
            # For output ket `y`, `Gm` has 1 nonzero per row `r`: `Gm[r, c_of_r] = z8^{e_of_r}`!
            c_of_r = np.zeros(4, dtype=np.int32)
            e_of_r = np.zeros(4, dtype=np.int32)
            for r in range(4):
                nz = [c for c in range(4) if Gm[0, r, c] != 0 or Gm[1, r, c] != 0]
                assert len(nz) == 1
                c_of_r[r] = nz[0]
                e_of_r[r] = z8_lookup[(int(Gm[0, r, nz[0]]), int(Gm[1, r, nz[0]]))]
            # `(T_g psi)[y] = prod_s Gm[y_s, x_{p8[s]}] psi[x]` -> `x_{p8[s]} = c_of_r[y_s] => x_k = c_of_r[y_{inv_p[k]}]`!
            # Invariance `T_g psi == psi` means `psi[y] == ph[y] * psi[src[y]]`, i.e., `psi[src[y]] == z8^{-ph[y]} * psi[y]`!
            src_y = sum(c_of_r[q_dig[inv_p[s]]] << (2 * (7 - s)) for s in range(8))
            ph_y = sum(e_of_r[q_dig[s]] for s in range(8)) % 8
            mon_maps.append((src_y, (-ph_y) % 8))

        vis = np.zeros(65536, dtype=bool)
        orbs = []
        for start in range(65536):
            if vis[start]:
                continue
            vis[start] = True
            comp = {start: 0}
            q_bfs = [start]
            consistent = True
            qi = 0
            while qi < len(q_bfs):
                u = q_bfs[qi]
                eu = comp[u]
                qi += 1
                for src_y, d_e in mon_maps:
                    v = int(src_y[u])
                    ev = (eu + int(d_e[u])) % 8
                    if v not in comp:
                        vis[v] = True
                        comp[v] = ev
                        q_bfs.append(v)
                    elif comp[v] != ev:
                        consistent = False
            if consistent:
                ks = sorted(comp.keys())
                e0 = comp[ks[0]]
                orbs.append((ks, [(comp[k] - e0) % 8 for k in ks]))

        M_orb = len(orbs)
        assert M_orb == int(gc["monomial_orbits"])
        E_re = np.zeros((M_orb, 65536), dtype=np.int64)
        E_im = np.zeros((M_orb, 65536), dtype=np.int64)
        for m_i, (ks, exs) in enumerate(orbs):
            E_re[m_i, ks] = [z8_pows[e][0] for e in exs]
            E_im[m_i, ks] = [z8_pows[e][1] for e in exs]

        # Apply dense_gens[0] on E_re, E_im:
        p8_d, Ud = dense_gens[0]
        cur_r = E_re.reshape((M_orb,) + (4,) * 8)
        cur_i = E_im.reshape((M_orb,) + (4,) * 8)
        if p8_d != id8:
            cur_r = np.transpose(cur_r, (0,) + tuple(x + 1 for x in p8_d)).copy()
            cur_i = np.transpose(cur_i, (0,) + tuple(x + 1 for x in p8_d)).copy()
        else:
            cur_r, cur_i = cur_r.copy(), cur_i.copy()
        for st in range(8):
            mvr = np.moveaxis(cur_r, st + 1, 0).reshape(4, -1)
            mvi = np.moveaxis(cur_i, st + 1, 0).reshape(4, -1)
            nr = (Ud[0] @ mvr - Ud[1] @ mvi) % P_MOD
            ni = (Ud[0] @ mvi + Ud[1] @ mvr) % P_MOD
            cur_r = np.moveaxis(nr.reshape((4, M_orb) + (4,) * 7), 0, st + 1)
            cur_i = np.moveaxis(ni.reshape((4, M_orb) + (4,) * 7), 0, st + 1)
        df_r = (cur_r.reshape(M_orb, 65536) - E_re) % P_MOD
        df_i = (cur_i.reshape(M_orb, 65536) - E_im) % P_MOD
        weqs = gc["witness_kets_f839"]
        W_r = df_r[:, weqs].T
        W_i = df_i[:, weqs].T
        rk_w = rank_f2_rows(W_r, W_i)
        assert M_orb - rk_w == exp_d, f"{nm}: expected dim <= {exp_d}, got {M_orb - rk_w}"

        if exp_d == 1:
            # Verify explicit `Z[zeta_8]` 1D invariant state AND exact tensor rank `<= 4 < 256` on Cut 0!
            # `Z[zeta_8]` has basis `{1, z8, z8^2, z8^3}` (`z8^4 = -1`, i.e., even powers `0, 6, 12, 18` of `zeta_24` -> reuse Z24!):
            C_z24 = np.array(gc["basis_1d_z24"], dtype=np.int64)  # shape `(M_orb, 8)`
            psi_z24 = np.zeros((1, 65536, 8), dtype=np.int64)
            z8_in_z24 = [ZETA24_POWS[(3 * e) % 24] for e in range(8)]
            for m_i, (ks, exs) in enumerate(orbs):
                c_m = C_z24[m_i]
                if np.any(c_m != 0):
                    z_orb = np.array([z8_in_z24[e] for e in exs], dtype=np.int64)
                    psi_z24[0, ks] += z24_mul_vec(c_m[None, :], z_orb)
            assert np.any(psi_z24 != 0)
            # Verify dense generator `2 * Dita_z8` (`8-site scale = 256`) in exact `Z[zeta_24]`!
            Dita2_z24 = np.zeros((4, 4, 8), dtype=np.int64)
            one8 = ZETA24_POWS[0]
            z8_1 = ZETA24_POWS[3]
            Dita2_z24[0] = [one8, one8, one8, one8]
            Dita2_z24[1] = [one8, z8_1, -one8, -z8_1]
            Dita2_z24[2] = [one8, -one8, one8, -one8]
            Dita2_z24[3] = [one8, -z8_1, -one8, z8_1]
            psi_16 = np.concatenate([psi_z24, np.zeros_like(psi_z24)], axis=-1)
            Dita2_16 = np.concatenate([Dita2_z24, np.zeros_like(Dita2_z24)], axis=-1)
            T_psi = apply_8site_local_gate_arr(psi_16, Dita2_16, z24s5_mul_arr, perm8=p8_d)
            assert np.array_equal(T_psi, 256 * psi_16), f"{nm}: exact Z[zeta_8] 1D state invariance failed!"

            # Verify exact tensor rank `<= 4 < 256` across Cut 0 `(0,1,2,3) | (4,5,6,7)` via explicit rank-r factorization `sum_{t=0}^{r-1} u_t x v_t`!
            rk_cap = int(gc["max_4cut_rank"])
            assert rk_cap in (1, 4)
            U_fac = np.array(gc["cut0_left_factors_z24"], dtype=np.int64)   # (rk_cap, 256, 8)
            V_fac = np.array(gc["cut0_right_factors_z24"], dtype=np.int64)  # (rk_cap, 256, 8)
            scale_fac = int(gc["cut0_factor_scale"])
            assert U_fac.shape == (rk_cap, 256, 8) and V_fac.shape == (rk_cap, 256, 8) and scale_fac != 0
            recon = np.zeros((256, 256, 8), dtype=np.int64)
            for t in range(rk_cap):
                recon += z24_mul_vec(U_fac[t, :, None, :], V_fac[t, None, :, :])
            assert np.array_equal(recon.reshape(65536, 8), scale_fac * psi_z24[0]), f"{nm}: explicit rank-{rk_cap} factorization mismatch!"
        cnt += 1
    return cnt


if __name__ == "__main__":
    out = verify_theorems_38abc_zero_trust()
    print(json.dumps(out, indent=2))
