"""
Exact symbolic/rational and numerical verifier for AME(n, d) pure states,
specifically 35-bipartition 4-unitarity for AME(8, 4).

For n = 8, d = 4:
A state tensor T of shape (4,)*8 is AME(8, 4) (up to normalization ||T||_2 = 1)
if and only if for all 35 unordered bipartitions {A, A^c} of {0,...,7} with |A|=4
(canonicalized by 0 in A, of which there are C(7, 3) = 35),
the 256 x 256 matricization M_A satisfies:
    M_A @ M_A^dagger = (1 / 256) * ||T||_2^2 * I_{256}.
"""

from __future__ import annotations
import itertools
from typing import Sequence, Tuple, Dict, Any
import numpy as np
import sympy as sp


PARTITIONS_8_4: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = tuple(
    ((0,) + comb, tuple(i for i in range(8) if i != 0 and i not in comb))
    for comb in itertools.combinations(range(1, 8), 3)
)
assert len(PARTITIONS_8_4) == 35


def get_half_partitions(n: int) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]:
    """Return canonical bipartitions (A, B) of {0,...,n-1} with |A| = floor(n/2)."""
    k = n // 2
    if n % 2 == 0:
        return tuple(
            ((0,) + comb, tuple(i for i in range(n) if i != 0 and i not in comb))
            for comb in itertools.combinations(range(1, n), k - 1)
        )
    return tuple(
        (comb, tuple(i for i in range(n) if i not in comb))
        for comb in itertools.combinations(range(n), k)
    )


def verify_ame_numerical(tensor: np.ndarray, n: int = 8, d: int = 4, tol: float = 1e-12) -> Dict[str, Any]:
    """Verify AME(n, d) numerically across all canonical floor(n/2) bipartitions."""
    assert tensor.shape == (d,) * n, f"Expected shape {(d,)*n}, got {tensor.shape}"
    norm_sq = float(np.vdot(tensor, tensor).real)
    if norm_sq == 0.0:
        return {"is_ame": False, "reason": "zero_tensor", "max_fro_error": float("inf")}

    k = n // 2
    dim_a = d ** k
    dim_b = d ** (n - k)
    target_diag = norm_sq / dim_a
    partitions = get_half_partitions(n)

    max_err = 0.0
    total_loss = 0.0
    worst_part = None
    min_sv = float("inf")

    for part_a, part_b in partitions:
        mat = np.transpose(tensor, part_a + part_b).reshape(dim_a, dim_b)
        gram = mat @ mat.conj().T
        diff = gram - target_diag * np.eye(dim_a, dtype=gram.dtype)
        frob = float(np.linalg.norm(diff, ord="fro")) / norm_sq
        total_loss += frob * frob
        if frob > max_err:
            max_err = frob
            worst_part = part_a
        svs = np.linalg.svd(mat / np.sqrt(norm_sq), compute_uv=False)
        min_sv = min(min_sv, float(svs.min()) * np.sqrt(dim_a))

    return {
        "is_ame": max_err <= tol,
        "num_partitions": len(partitions),
        "max_fro_error": max_err,
        "sum_sq_fro_error": total_loss,
        "min_normalized_singular_value": min_sv,
        "worst_partition": worst_part,
    }


def verify_ame_symbolic_exact(
    entries: Dict[Tuple[int, ...], sp.Expr],
    n: int = 8,
    d: int = 4,
) -> Dict[str, Any]:
    """
    Zero-tolerance symbolic verification over SymPy algebraic expressions.
    `entries` maps nonzero multi-indices (i_0,...,i_{n-1}) -> exact SymPy Expr.
    Verifies M_A M_A^dagger == (norm_sq / d^k) I_{d^k} across ALL canonical partitions
    using exact algebraic simplification (sp.simplify / sp.expand).
    """
    norm_sq = sp.Integer(0)
    for val in entries.values():
        norm_sq += sp.expand(val * sp.conjugate(val))
    norm_sq = sp.simplify(norm_sq)
    if norm_sq == 0:
        return {"is_ame_exact": False, "reason": "zero_norm"}

    k = n // 2
    dim_a = d ** k
    target = sp.simplify(norm_sq / sp.Integer(dim_a))
    partitions = get_half_partitions(n)

    # Pre-encode multi-indices as integers for fast exact sparse row grouping
    powers = [d ** (k - 1 - idx) for idx in range(k)]
    powers_b = [d ** (n - k - 1 - idx) for idx in range(n - k)]

    for p_idx, (part_a, part_b) in enumerate(partitions):
        rows: Dict[int, Dict[int, sp.Expr]] = {}
        for multi_idx, val in entries.items():
            ra = sum(multi_idx[part_a[j]] * powers[j] for j in range(k))
            cb = sum(multi_idx[part_b[j]] * powers_b[j] for j in range(n - k))
            row = rows.setdefault(ra, {})
            row[cb] = row.get(cb, sp.Integer(0)) + val

        if len(rows) != dim_a:
            return {
                "is_ame_exact": False,
                "failed_partition": part_a,
                "reason": f"rank_deficient_missing_rows ({len(rows)}/{dim_a})",
            }

        for r1 in range(dim_a):
            row1 = rows[r1]
            # Diagonal check
            diag_val = sp.simplify(sum(v * sp.conjugate(v) for v in row1.values()) - target)
            if diag_val != 0:
                return {
                    "is_ame_exact": False,
                    "failed_partition": part_a,
                    "failed_entry": (r1, r1),
                    "residual": str(diag_val),
                }
            # Off-diagonal check (Hermitian symmetry: r2 > r1)
            for r2 in range(r1 + 1, dim_a):
                row2 = rows[r2]
                # Intersect keys
                common = set(row1.keys()) & set(row2.keys())
                if not common:
                    continue
                ip = sp.expand(sum(row1[c] * sp.conjugate(row2[c]) for c in common))
                if ip != 0 and sp.simplify(ip) != 0:
                    return {
                        "is_ame_exact": False,
                        "failed_partition": part_a,
                        "failed_entry": (r1, r2),
                        "residual": str(sp.simplify(ip)),
                    }

    return {
        "is_ame_exact": True,
        "n": n,
        "d": d,
        "num_partitions_checked": len(partitions),
        "support_size": len(entries),
        "norm_sq": str(norm_sq),
    }


def construct_exact_ame_4_4() -> Tuple[np.ndarray, Dict[Tuple[int, ...], sp.Expr]]:
    """
    Construct the classical OA(16, 4, 4, 2) / Reed-Solomon [4, 2, 3]_4 AME(4, 4) state
    over GF(4) = {0, 1, alpha, alpha^2} with alpha^2 = alpha + 1.
    """
    # GF(4) addition and multiplication tables: 0, 1, 2=w, 3=w^2
    add = [
        [0, 1, 2, 3],
        [1, 0, 3, 2],
        [2, 3, 0, 1],
        [3, 2, 1, 0],
    ]
    mul = [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ]
    # [4, 2, 3]_4 MDS generator matrix: (a, b) -> (a, b, a+b, a + w*b)
    tensor = np.zeros((4, 4, 4, 4), dtype=np.complex128)
    sym_entries: Dict[Tuple[int, ...], sp.Expr] = {}
    for a in range(4):
        for b in range(4):
            c = add[a][b]
            d_val = add[a][mul[2][b]]
            idx = (a, b, c, d_val)
            tensor[idx] = 0.25
            sym_entries[idx] = sp.Rational(1, 4)
    return tensor, sym_entries


def construct_exact_ame_6_4() -> Tuple[np.ndarray, Dict[Tuple[int, ...], sp.Expr]]:
    """
    Construct exact AME(6, 4) = [[6, 0, 4]]_4 from the Hexacode [6, 3, 4]_4?
    Wait: An OA(64, 6, 4, 3) = classical [6, 3, 4]_4 MDS code does NOT give AME(6,4) directly
    without quantum phases (since classical MDS over F_4 has max length q+1=5 for k=3: [5,3,3]_4,
    while Hexacode [6, 3, 4]_4 IS an MDS code. Wait: 6 - 3 + 1 = 4! Hexacode IS [6, 3, 4]_4 MDS.).
    WAIT: Does an [6, 3, 4]_4 MDS code give OA(64, 6, 4, 3), which gives AME(6, 4)?
    CHECK: In OA(64, 6, 4, 3), every 3 columns take all 4^3 = 64 values once.
    Therefore every 3-party marginal is (1/64) I_{64} -> YES. A classical [6, 3, 4]_4 MDS code IS
    an OA(64, 6, 4, 3), which IS ALREADY an exact real non-negative AME(6, 4) state of support 64
    Wait: Let's check the MDS bound over GF(4): for k=2, max length is q+2=6 ([6,2,5]_4? No, d<=5 -> 6-2+1=5, max length q+1=5);
    for k=3 over GF(4), Hexacode is [6, 3, 4]_4! Wait: is Hexacode MDS? 6 - 3 + 1 = 4 -> YES.
    Wait: Over GF(4), q+2 = 6 is EVEN, so [6, 2, 5]_4 (hyperoval dual [6, 4, 3]_4 -> dual is [6, 2, 5]_4!)
    exists for k=2 and k=4, while for k=3, max d of [6, 3]_4 is 4 (Hexacode IS [6, 3, 4]_4 MDS.)!
    Let's verify directly with our exact verifier.
    """
    add = [
        [0, 1, 2, 3],
        [1, 0, 3, 2],
        [2, 3, 0, 1],
        [3, 2, 1, 0],
    ]
    mul = [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ]
    # Hexacode generator matrix over GF(4) (0, 1, w=2, w^2=3):
    # G = [[1, 0, 0, 1, w, w],
    #      [0, 1, 0, w, 1, w],
    #      [0, 0, 1, w, w, 1]]
    G = [
        [1, 0, 0, 1, 2, 2],
        [0, 1, 0, 2, 1, 2],
        [0, 0, 1, 2, 2, 1],
    ]
    tensor = np.zeros((4,) * 6, dtype=np.complex128)
    sym_entries: Dict[Tuple[int, ...], sp.Expr] = {}
    for x0 in range(4):
        for x1 in range(4):
            for x2 in range(4):
                vec = [x0, x1, x2]
                cw = []
                for col in range(6):
                    s = 0
                    for row in range(3):
                        s = add[s][mul[vec[row]][G[row][col]]]
                    cw.append(s)
                idx = tuple(cw)
                tensor[idx] = 1.0 / 8.0
                sym_entries[idx] = sp.Rational(1, 8)
    return tensor, sym_entries


def construct_exact_ame_7_4() -> np.ndarray:
    """
    Construct an explicit exact GF(4)-linear graph state for AME(7, 4) = [[7, 0, 4]]_4!
    Over GF(4) = {0, 1, w, w^2}, a symmetric 7x7 adjacency matrix Gamma over GF(4) with zero diagonal
    defines a stabilizer graph state |G> = (1/4^{7/2}) sum_{x in GF(4)^7} (-1)^{Tr(sum_{i<j} Gamma_{ij} x_i x_j)} |x>.
    |G> is AME(7, 4) iff for every non-empty subset S of {0,...,6} of size |S| <= 3,
    or equivalently every vector (a | Gamma a) with a != 0 has symplectic weight >= 4:
        wt(a) + wt(Gamma a|_{supp(a)^c}) >= 4 for all a in GF(4)^7 \\ {0},
    which is equivalent to:
      - wt(a) = 1: column of Gamma has >= 3 nonzeros
      - wt(a) = 2: submatrix on V\\supp(a) (5x2) has all nonzero linear combinations of weight >= 2
      - wt(a) = 3: 4x3 submatrix between V\\supp(a) and supp(a) is injective on GF(4)^3 \\ {0}? Wait:
        for wt(a) = 3, wt(a) + wt(...) >= 4 means Gamma a cannot vanish on ALL 4 outside vertices.
        That means EVERY 4 x 3 off-diagonal block Gamma_{S^c, S} (|S|=3, |S^c|=4) has rank 3 over GF(4)
        (or rank 6 over GF(2) if general additive)!
    Let's search circulant 7x7 symmetric matrices over GF(4): first row (0, c1, c2, c3, c3, c2, c1)!
    There are only 4^3 = 64 circulant candidates.
    """
    add = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]], dtype=np.int8)
    mul = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.int8)
    # Trace Tr_{GF(4)/GF(2)}: Tr(0)=0, Tr(1)=0, Tr(w)=1, Tr(w^2)=1
    tr = np.array([0, 0, 1, 1], dtype=np.int8)

    for c1 in range(1, 4):
        for c2 in range(4):
            for c3 in range(4):
                row0 = [0, c1, c2, c3, c3, c2, c1]
                adj = np.array([[row0[(j - i) % 7] for j in range(7)] for i in range(7)], dtype=np.int8)
                # Check minimum symplectic weight of (a | adj @ a) over GF(4)^7 \ {0}
                ok = True
                # Only need to check wt(a) in {1, 2, 3}
                for w in (1, 2, 3):
                    for cols in itertools.combinations(range(7), w):
                        for vals in itertools.product((1, 2, 3), repeat=w):
                            # compute b_i = sum_{k} adj[i, cols[k]] * vals[k] for i not in cols
                            extra_nz = 0
                            for i in range(7):
                                if i in cols:
                                    continue
                                s = 0
                                for col, val in zip(cols, vals):
                                    s = int(add[s, mul[adj[i, col], val]])
                                if s != 0:
                                    extra_nz += 1
                            if w + extra_nz < 4:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if ok:
                    # Build exact graph state tensor of shape (4,)*7
                    grid = np.indices((4,) * 7, dtype=np.int8)
                    phase_parity = np.zeros((4,) * 7, dtype=np.int8)
                    for i in range(7):
                        for j in range(i + 1, 7):
                            if adj[i, j] != 0:
                                prod = mul[adj[i, j], mul[grid[i], grid[j]]]
                                phase_parity ^= tr[prod]
                    tensor = np.where(phase_parity == 0, 1.0, -1.0).astype(np.complex128) / (4.0 ** 3.5)
                    return tensor, adj
    raise RuntimeError("No GF(4)-circulant AME(7,4) graph state found; need general GF(2)-symmetric.")


if __name__ == "__main__":
    t4, sym4 = construct_exact_ame_4_4()
    print("AME(4,4) numerical:", verify_ame_numerical(t4, 4, 4))
    print("AME(4,4) exact:", verify_ame_symbolic_exact(sym4, 4, 4))

    t6, sym6 = construct_exact_ame_6_4()
    print("AME(6,4) numerical:", verify_ame_numerical(t6, 6, 4))
    print("AME(6,4) exact:", verify_ame_symbolic_exact(sym6, 6, 4))

    t7, adj7 = construct_exact_ame_7_4()
    print("AME(7,4) circulant graph adjacency row0:", adj7[0].tolist())
    print("AME(7,4) numerical:", verify_ame_numerical(t7, 7, 4))
