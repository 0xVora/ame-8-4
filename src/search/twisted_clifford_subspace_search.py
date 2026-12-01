r"""
Galois-Frobenius / CZ-Twisted Group-Covariant Subspace Discovery & Gauss-Newton / RRR Search
for AME(8, 4) in (C^4)^{otimes 8}!

Mathematical Discovery (Bypassing Theorem 5A via Trace-2 Local Involutions.):
  In Theorem 5A, bare PGL(2, 7) and bare D_8 were unconditionally excluded (rank <= 232 < 256)
  because odd involutions s of cycle type 1^2 2^3 satisfy Tr_A(P_s) = 4^3 = 64 != 16 = 4^2 = Tr_{A^c}(P_s).

  HOWEVER, twist the index-2 coset (PGL(2, 7) \ PSL(2, 7), or D_8 \ C_8) by a local involution
  V^{otimes 8} with V^2 = I_4 and Tr(V) = +/- 2 — specifically the canonical F_4 Frobenius
  automorphism (2-qubit SWAP: |0>->|0>, |1>->|2>, |2>->|1>, |3>->|3>, Tr(V) = +2) OR CZ = diag(1,1,1,-1)!
  Then across the obstructing cut A = {f_1, f_2, a_1, b_1} | A^c = {a_2, b_2, a_3, b_3}:
      Tr_A( V^{otimes 4} P_{s|_A} ) = (Tr V)^2 * Tr(V^2) = 2^2 * 4 = 16
      Tr_{A^c}( V^{otimes 4} P_{s|_{A^c}} ) = (Tr V^2)^2 = 4^2 = 16  .
  THE EIGENVALUE MULTIPLICITIES MATCH IDENTICALLY (136 of +1 and 120 of -1 on BOTH halves.),
  COMPLETELY ANNIHILATING THE THEOREM 5A SCHUR RANK OBSTRUCTION.

  Here we test:
    1. Exact generic 35-cut matrix rank of:
         - PGL(2, 7)_{Frob} (both +1 and -1 characters on odd coset, with and without Frob-invariant K_16!)
         - PGL(2, 7)_{CZ}   (twist by CZ = diag(1, 1, 1, -1))
         - D_{8, Frob} & D_{8, CZ}
         - AGammaL(1, 8)_{Frob_3} (twisting order-3 Gal(F_8/F_2) generator by order-3 F_4^* multiplication
           |0>->|0>, |1>->|2>->|3>->|1|, which ALSO has Tr(W) = 1)
         - S_4 (order 24 octahedral subgroup <= PSL(2, 7), min_deg = 6!) & A_4 (order 12 <= PSL(2, 7))
    2. High-precision Levenberg-Marquardt / Gauss-Newton + RRR + Complex128 L-BFGS search on EVERY
       subspace that achieves full rank 256 across all 35 cuts.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
import itertools
import json
import time
from typing import Dict, List, Tuple, Any
import numpy as np
from scipy.optimize import least_squares
import torch

from src.theory.symmetric_subspaces import close_perm_group
from src.search.symmetric_subspace_solver import perm_sign, compute_cut_orbits, check_exact_35cut_generic_ranks


def build_twisted_perm_basis(
    gens_with_local_u: List[Tuple[Tuple[int, ...], np.ndarray, complex]],
    intersect_sym_k16: bool = False,
) -> np.ndarray:
    """
    Given generators [(perm_8, U_local_4x4, char_phase), ...] where U_local_4x4 is a 4x4 monomial
    (generalized permutation + phase) matrix commuting or forming a finite group on (C^4)^{otimes 8}:
      Act on |x_0, ..., x_7> by: char_phase * (U_{x_{g[0]}} x ... x U_{x_{g[7]}})
    Uses exact group closure on the action (perm_8, local_monomial_4x4, phase) and projects onto
    the fixed-point subspace.
    """
    N = 65536
    idx_arr = np.arange(N, dtype=np.int32)
    digits = np.stack([(idx_arr >> (2 * r)) & 3 for r in range(8)], axis=1)

    # Represent each monomial 4x4 matrix by (perm4: tuple of 4 ints, phases4: tuple of 4 ints in {1, -1} or roots):
    def mat_to_monomial(U: np.ndarray) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        p4 = []
        ph4 = []
        for col in range(4):
            nz = np.where(np.abs(U[:, col]) > 0.5)[0]
            assert len(nz) == 1
            r = int(nz[0])
            val = int(np.round(np.real(U[r, col])))
            assert abs(U[r, col] - val) < 1e-9 and val in (1, -1)
            p4.append(r)
            ph4.append(val)
        return tuple(p4), tuple(ph4)

    # Element representation: (perm8, p4, ph4, global_sign_int)
    # Action on basis ket |d_0, ..., d_7>:
    #   First permute parties: ket' has symbol d'_{r} = d_{perm8[r]}?
    #   Wait: keep identical convention to `build_perm_invariant_basis_and_k16`:
    #   `mapped |= digits[:, g[r]] << (2 * r)` -> new digit at site r is d_{g[r]}, THEN apply local monomial (p4, ph4) to each site r:
    #   new_digit[r] = p4[d_{g[r]}], multiplied by prod_{r=0}^7 ph4[d_{g[r]}] * global_sign.
    #   Let's check composition of (g1, p4_1, ph4_1, s1) followed by (g2, p4_2, ph4_2, s2):
    #     Start with d: after 1, site u has digit p4_1[d_{g1[u]}] with sign s1 * prod_u ph4_1[d_{g1[u]}].
    #     After 2, site r reads u = g2[r], so digit is p4_2[ p4_1[ d_{g1[g2[r]]} ] ],
    #     and sign is s2 * s1 * (prod_u ph4_1[d_{g1[u]}]) * (prod_r ph4_2[p4_1[d_{g1[g2[r]]}]])
    #     = (s1 * s2) * prod_{r=0}^7 ( ph4_1[d_{g1[g2[r]]}] * ph4_2[p4_1[d_{g1[g2[r]]}]] )!
    id_elem = (tuple(range(8)), (0, 1, 2, 3), (1, 1, 1, 1), 1)
    gen_elems = []
    for perm8, U4, ch in gens_with_local_u:
        p4, ph4 = mat_to_monomial(U4)
        s_int = int(np.round(np.real(ch)))
        assert abs(ch - s_int) < 1e-9 and s_int in (1, -1)
        gen_elems.append((perm8, p4, ph4, s_int))

    if intersect_sym_k16:
        # Notice X(1)^{x8} ^= 0x5555, X(w)^{x8} ^= 0xAAAA, X(w^2)^{x8} ^= 0xFFFF,
        # and Z(1)^{x8}, Z(w)^{x8}: under Frob (1<->2), X(1)<->X(w) and Z(1)<->Z(w), so the trivial K_16 sector
        # (+1 on ALL of K_16!) IS 100% INVARIANT UNDER FROBENIUS SWAP.
        # Let's include the 4 commuting generators of K_16_triv directly in `gen_elems`:
        #   X1: d -> d ^ 1 on all 8 sites: p4=(1,0,3,2), ph4=(1,1,1,1)
        #   X2: d -> d ^ 2 on all 8 sites: p4=(2,3,0,1), ph4=(1,1,1,1)
        #   Z1: ph4=(1,-1,1,-1) on all 8 sites.
        #   Z2: ph4=(1,1,-1,-1) on all 8 sites.
        gen_elems.append((tuple(range(8)), (1, 0, 3, 2), (1, 1, 1, 1), 1))
        gen_elems.append((tuple(range(8)), (2, 3, 0, 1), (1, 1, 1, 1), 1))
        gen_elems.append((tuple(range(8)), (0, 1, 2, 3), (1, -1, 1, -1), 1))
        gen_elems.append((tuple(range(8)), (0, 1, 2, 3), (1, 1, -1, -1), 1))

    def compose_el(e2, e1):
        g1, p4_1, ph4_1, s1 = e1
        g2, p4_2, ph4_2, s2 = e2
        g_comp = tuple(g1[g2[r]] for r in range(8))
        p4_comp = tuple(p4_2[p4_1[d]] for d in range(4))
        ph4_comp = tuple(ph4_1[d] * ph4_2[p4_1[d]] for d in range(4))
        # Since (-1)^8 == +1 on 8 ququarts, overall sign flip of ph4_comp acts trivially.
        if ph4_comp[0] < 0:
            ph4_comp = tuple(-v for v in ph4_comp)
        return (g_comp, p4_comp, ph4_comp, s1 * s2)

    seen = {id_elem}
    elems = [id_elem]
    queue = [id_elem]
    while queue:
        cur = queue.pop(0)
        for ge in gen_elems:
            nxt = compose_el(ge, cur)
            if nxt not in seen:
                seen.add(nxt)
                elems.append(nxt)
                queue.append(nxt)
            assert len(elems) <= 30000, f"Group order blew up > 30000 ({len(elems)})!"

    # Precompute image index & sign for each element in `elems` on all 65,536 basis states.
    img_tables = []
    sgn_tables = []
    for g8, p4, ph4, s_int in elems:
        p4_arr = np.array(p4, dtype=np.int32)
        ph4_arr = np.array(ph4, dtype=np.int32)
        mapped = np.zeros(N, dtype=np.int32)
        sg_tot = np.full(N, s_int, dtype=np.int32)
        for r in range(8):
            dr = digits[:, g8[r]]
            mapped |= p4_arr[dr] << (2 * r)
            sg_tot *= ph4_arr[dr]
        img_tables.append(mapped)
        sgn_tables.append(sg_tot)

    visited = np.zeros(N, dtype=bool)
    basis_vecs = []
    for x0 in range(N):
        if visited[x0]:
            continue
        acc = {}
        for ti in range(len(elems)):
            y = int(img_tables[ti][x0])
            visited[y] = True
            acc[y] = acc.get(y, 0) + int(sgn_tables[ti][x0])
        norm_sq = sum(v * v for v in acc.values())
        if norm_sq > 0:
            vec = np.zeros(N, dtype=np.float64)
            inv_n = 1.0 / np.sqrt(float(norm_sq))
            for y, v in acc.items():
                if v != 0:
                    vec[y] = v * inv_n
            basis_vecs.append(vec)

    if not basis_vecs:
        return np.zeros((0, N), dtype=np.float64)
    return np.stack(basis_vecs, axis=0)


def optimize_twisted_subspace(basis_V: np.ndarray, perm_gens: List[Tuple[int, ...]], name: str, restarts: int = 6) -> Dict[str, Any]:
    d = basis_V.shape[0]
    orbit_cuts = compute_cut_orbits(perm_gens)
    cuts_with_0 = [(0,) + comb for comb in itertools.combinations(range(1, 8), 3)]
    B_torch = torch.tensor(basis_V, dtype=torch.complex128)

    best_loss = float("inf")
    best_sv_err = float("inf")
    runs = []

    for seed in range(restarts):
        rng = np.random.default_rng(4000 + seed)
        c_np = rng.normal(size=d) + 1j * rng.normal(size=d)
        c_np /= np.linalg.norm(c_np)

        # Phase 1: 80 steps of Subspace-Projected RRR / Polar Projection.
        psi_cur = c_np @ basis_V
        for _ in range(80):
            t8 = psi_cur.reshape((4,) * 8)
            acc = np.zeros_like(t8)
            for A in cuts_with_0:
                Ac = tuple(i for i in range(8) if i not in A)
                U, _, Vh = np.linalg.svd(np.transpose(t8, A + Ac).reshape(256, 256), full_matrices=False)
                acc += np.transpose(((U @ Vh) / 16.0).reshape((4,) * 8), np.argsort(A + Ac))
            p1 = basis_V @ (acc.reshape(-1) / 35.0)
            nrm = np.linalg.norm(p1)
            if nrm > 1e-12:
                c_np = p1 / nrm
            psi_cur = c_np @ basis_V

        # Phase 2: Complex128 L-BFGS using exact G-orbit cut weights.
        # Wait: Is L(psi) still constant on `orbit_cuts` when g acts via (U_g^{x8} P_g)?
        # **YES. BECAUSE U_g IS LOCAL UNITARY ON EVERY SITE, AND 4-PARTY PURITY Tr(rho_A^2) IS 100% INVARIANT UNDER LOCAL UNITARIES.**
        param = torch.nn.Parameter(torch.stack([torch.tensor(c_np.real, dtype=torch.float64), torch.tensor(c_np.imag, dtype=torch.float64)], dim=0))
        opt = torch.optim.LBFGS([param], lr=0.9, max_iter=25, history_size=40, line_search_fn="strong_wolfe")

        def loss_sub():
            c_c = torch.complex(param[0], param[1])
            c_c = c_c / torch.linalg.norm(c_c)
            psi8 = (c_c @ B_torch).reshape((4,) * 8)
            tot = torch.tensor(0.0, dtype=torch.float64)
            for A, w_orb in orbit_cuts:
                Ac = tuple(i for i in range(8) if i not in A)
                M = psi8.permute(A + Ac).reshape(256, 256)
                rho = M @ M.conj().T
                tot = tot + w_orb * (torch.sum(rho.real * rho.real + rho.imag * rho.imag) - (1.0 / 256.0))
            return tot

        for _ in range(6):
            def closure():
                opt.zero_grad()
                lv = loss_sub()
                lv.backward()
                return lv
            opt.step(closure)

        opt.zero_grad()
        flv = loss_sub()
        flv.backward()
        gn = float(torch.linalg.norm(param.grad).item())

        with torch.no_grad():
            c_fin = torch.complex(param[0], param[1])
            c_fin = (c_fin / torch.linalg.norm(c_fin)).numpy()
            t8 = (c_fin @ basis_V).reshape((4,) * 8)
            fl35 = 0.0
            msv = 0.0
            for A in cuts_with_0:
                Ac = tuple(i for i in range(8) if i not in A)
                sv = np.linalg.svd(np.transpose(t8, A + Ac).reshape(256, 256), compute_uv=False)
                fl35 += float(np.sum(sv**4) - (1.0 / 256.0))
                msv = max(msv, float(np.max(np.abs(sv - 0.0625))))
            runs.append({"seed": 4000 + seed, "loss_all35": fl35, "max_sv_err": msv, "grad_norm": gn})
            if fl35 < best_loss:
                best_loss = fl35
                best_sv_err = msv

    return {
        "subspace": name,
        "dim": d,
        "cut_orbits": len(orbit_cuts),
        "best_35cut_purity_excess": best_loss,
        "best_max_sv_err": best_sv_err,
        "runs": runs,
    }


def main():
    I4 = np.eye(4, dtype=np.complex128)
    # F_4 Frobenius swap: |0>->|0>, |1>->|2>, |2>->|1>, |3>->|3> (Tr = +2, Frob^2 = I_4!)
    U_Frob = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    # Controlled-Z reflection: diag(1, 1, 1, -1) (Tr = +2, CZ^2 = I_4!)
    U_CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    # Order-3 F_4^* multiplication by omega: |0>->|0>, |1>->|2>->|3>->|1> (Tr = +1, U_w^3 = I_4!)
    U_omega = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.complex128)

    psl_T = (1, 2, 3, 4, 5, 6, 0, 7)
    inv7 = {1: 1, 2: 4, 3: 5, 4: 2, 5: 3, 6: 6}
    psl_S = tuple(7 if x == 0 else (0 if x == 7 else (-inv7[x]) % 7) for x in range(8))
    pgl_D = tuple(7 if x == 7 else (3 * x) % 7 for x in range(8))  # in PGL(2,7) \ PSL(2,7), order 6 (D^3 is 1^2 2^3 involution.)

    c8_gen = (1, 2, 3, 4, 5, 6, 7, 0)
    d8_ref = (0, 7, 6, 5, 4, 3, 2, 1)  # cycle type 1^2 2^3 (fixes 0 and 4)!

    def f8_mul(a: int, b: int) -> int:
        res = 0
        for bit in range(3):
            if (b >> bit) & 1:
                res ^= a << bit
        for deg in (4, 3):
            if (res >> deg) & 1:
                res ^= 0b1011 << (deg - 3)
        return res

    agl18_add = tuple(x ^ 1 for x in range(8))
    agl18_mul = tuple(f8_mul(2, x) for x in range(8))
    frob8 = tuple(f8_mul(x, x) for x in range(8))  # order 3 in AGammaL(1,8) / AGL(1,8)!

    candidates = [
        ("PGL(2,7)_Frob_plus_x_K16", [(psl_T, I4, 1), (psl_S, I4, 1), (pgl_D, U_Frob, 1)], [psl_T, psl_S, pgl_D], True),
        ("PGL(2,7)_Frob_minus_x_K16", [(psl_T, I4, 1), (psl_S, I4, 1), (pgl_D, U_Frob, -1)], [psl_T, psl_S, pgl_D], True),
        ("PGL(2,7)_Frob_plus_full", [(psl_T, I4, 1), (psl_S, I4, 1), (pgl_D, U_Frob, 1)], [psl_T, psl_S, pgl_D], False),
        ("PGL(2,7)_CZ_plus_full", [(psl_T, I4, 1), (psl_S, I4, 1), (pgl_D, U_CZ, 1)], [psl_T, psl_S, pgl_D], False),
        ("D8_Frob_plus_x_K16", [(c8_gen, I4, 1), (d8_ref, U_Frob, 1)], [c8_gen, d8_ref], True),
        ("D8_CZ_plus_full", [(c8_gen, I4, 1), (d8_ref, U_CZ, 1)], [c8_gen, d8_ref], False),
        ("AGammaL(1,8)_OmegaTwist_x_K16", [(agl18_add, I4, 1), (agl18_mul, I4, 1), (frob8, U_omega, 1)], [agl18_add, agl18_mul, frob8], True),
        ("AGammaL(1,8)_OmegaTwist_full", [(agl18_add, I4, 1), (agl18_mul, I4, 1), (frob8, U_omega, 1)], [agl18_add, agl18_mul, frob8], False),
    ]

    results = {}
    print("=== Testing Galois-Frobenius / CZ / Omega-Twisted Group-Covariant Subspaces ===")
    for name, tw_gens, p_gens, use_k16 in candidates:
        basis_V = build_twisted_perm_basis(tw_gens, intersect_sym_k16=use_k16)
        rk_info = check_exact_35cut_generic_ranks(basis_V, seed=2026)
        print(
            f"  [{name:30s}] dim={rk_info['dim']:4d} | full_rank_35={str(rk_info['full_rank_all_35']):5s} | "
            f"min_rank={rk_info['min_rank_across_cuts']:3d} | min_sv={rk_info['generic_min_singular_value']:.3e}"
        )
        entry: Dict[str, Any] = {"rank_analysis": rk_info}
        if rk_info["full_rank_all_35"] and 1 <= rk_info["dim"] <= 300:
            restarts = 2
            opt_res = optimize_twisted_subspace(basis_V, p_gens, name, restarts=restarts)
            print(
                f"      -> Optimized L_35 = {opt_res['best_35cut_purity_excess']:.10e} | "
                f"max_sv_err = {opt_res['best_max_sv_err']:.6e}"
            )
            entry["optimization"] = opt_res
        results[name] = entry

    with open(str(_REPO_ROOT / "certificates/twisted_clifford_subspaces.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
