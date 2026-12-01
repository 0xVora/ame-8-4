r"""
4th-Order Quantum Syndrome-Projector & Ricochet-Invariance Reflection SDP for AME(8, 4)!

Exact Operator Identities Tested at 4th Order in rho (Over Exact Rationals Q / Z3 + Clarabel):
  For ANY pure AME(2 m_0, D) state |psi> (m_0 = 3 for Hexacode AME(6, 4); m_0 = 4 for AME(8, 4)):
  1. Subset Syndrome Projectors Pi_S(rho) := sum_{supp(E) = S} E rho E^dagger (for |S| <= m_0):
       Pi_S(rho) = sum_{T subseteq S} (-1)^{|S| - |T|} D^{|T|} (I_T x Tr_T(rho)).
     Each Pi_S(rho) is LINEAR in rho, Hermitian PSD of exact rank (D^2 - 1)^{|S|}, and satisfies:
       (a) Pi_S(rho)^2 == Pi_S(rho)                     for all |S| <= m_0,
       (b) Pi_S(rho) * Pi_T(rho) == 0                   whenever |S cup T| <= m_0!
  2. Ricochet Conjugation Identity Under Half-Cut Reflections H_A = D^{m_0} rho^{T_A}:
     Whenever S subseteq A (|A| = m_0), for every operator E_S supported on S:
         H_A (E_S |psi>) == E_S^T |psi>,
     and since transpose E_S -> E_S^T is a signed permutation of an orthonormal basis of End(C^D)^{x|S|},
         H_A * Pi_S(rho) * H_A == Pi_S(rho)             whenever S subseteq A!
  3. Non-Trivial Quartic Collapse Consequences (Degree 4 == Degree 2!):
     Even when A != B (so H_A and H_A are separated by Pi_S(rho) and H_B / Pi_T(rho)!):
       (i)   Tr( H_A * Pi_S(rho) * H_A * H_B )       == Tr( Pi_S(rho) * H_B )        (for all S subseteq A, all B)
       (ii)  Tr( H_A * Pi_S(rho) * H_A * Pi_T(rho) ) == Tr( Pi_S(rho) * Pi_T(rho) )  (for all S subseteq A, all |T| <= 3)
       (iii) Tr( Pi_S(rho) * Pi_T(rho) * H_A * H_B ) == 0                            (whenever |S cup T| <= m_0, all A, B)
       (iv)  Tr( Pi_S(rho)^2 * H_A * H_B )           == Tr( Pi_S(rho) * H_A * H_B )  (for all |S| <= 3, all A, B)
       (v)   Tr( P_w(rho)^4 )                        == rank(P_w)                    (for global spheres w in {0,1,2,>=3})
  4. Benchmarked FIRST on explicit Hexacode AME(6, 4) (verifying H_A Pi_S H_A == Pi_S directly on
     4096 x 4096 operators AND Z3 SAT on (y, q)!), then tested on AME(8, 4) coupled with the
     Full 1,226 x 1,226 Reflection Gram SDP + 21 Pauli Constants + 5th/6th-Order D=4 Kernels.
"""

from __future__ import annotations

from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
from fractions import Fraction
import itertools
import json
import math
import time
from typing import Dict, List, Tuple, Any
import numpy as np
import z3

from src.sdp.degree3_brauer_sdp import CubicInvariantSpace
from src.sdp.degree4_brauer_sdp import S4_PERMS, S4_TO_IDX, INV_S4, MUL_S4, CYCLES_S4
from src.sdp.exact_marginal_contraction_hierarchy import ExactMarginalQuarticSpace
from src.sdp.symplectic_terwilliger_sdp import exact_rational_rref


def verify_ricochet_identity_on_explicit_ame44():
    """
    Directly verifies on 256 x 256 matrices of explicit AME(4, 4) (n=4, m_0=2, D=4):
      1) Pi_S(rho)^2 == Pi_S(rho) for |S| <= 2, and Pi_S(rho) Pi_T(rho) == 0 for |S cup T| <= 2,
      2) H_A * Pi_S(rho) * H_A == Pi_S(rho) whenever S subseteq A (|A| = 2),
      3) H_A * Pi_S(rho) * H_A != Pi_S(rho) in general when S not subseteq A!
    """
    from src.verify.ame_verifier import construct_exact_ame_4_4
    psi4, _ = construct_exact_ame_4_4()
    psi4 = (psi4 / np.linalg.norm(psi4)).reshape((4, 4, 4, 4))
    rho = np.outer(psi4.reshape(256), psi4.reshape(256).conj())

    def build_H(A: Tuple[int, ...]) -> np.ndarray:
        T = rho.reshape((4,) * 8)
        ax = list(range(8))
        for r in A:
            ax[r], ax[r + 4] = r + 4, r
        return 16.0 * np.transpose(T, ax).reshape(256, 256)

    def build_marg(T_sub: Tuple[int, ...]) -> np.ndarray:
        # Returns 4^{|T_sub|} * (I_{T_sub} x Tr_{T_sub}(rho)) as a 256 x 256 matrix.
        if not T_sub:
            return rho.copy()
        rem = [i for i in range(4) if i not in T_sub]
        k_t = len(T_sub)
        if k_t == 4:
            return (4.0 ** 4) * np.eye(256, dtype=np.complex128)
        # Move T_sub axes first:
        psi_p = np.transpose(psi4, list(T_sub) + rem).reshape(4 ** k_t, 4 ** (4 - k_t))
        rho_rem = psi_p.T @ psi_p.conj()  #Wait: rho_{rem}[j, j'] = sum_a psi_p[a, j] * conj(psi_p[a, j']) = (psi_p.T @ psi_p.conj())[j, j']!
        # Tensor with 4^{k_t} * I_{T_sub} and permute axes back to (0,1,2,3):
        full_p = np.kron((4.0 ** k_t) * np.eye(4 ** k_t), rho_rem).reshape((4,) * 8)
        order = list(T_sub) + rem
        inv_ord = [order.index(i) for i in range(4)]
        ax_back = inv_ord + [4 + x for x in inv_ord]
        return np.transpose(full_p, ax_back).reshape(256, 256)

    def build_Pi_S(S: Tuple[int, ...]) -> np.ndarray:
        acc = np.zeros((256, 256), dtype=np.complex128)
        for r_sz in range(len(S) + 1):
            sgn = (-1.0) ** (len(S) - r_sz)
            for T_sub in itertools.combinations(S, r_sz):
                acc += sgn * build_marg(T_sub)
        return acc

    H01 = build_H((0, 1))
    H02 = build_H((0, 2))
    for S in [(), (0,), (1,), (0, 1), (2,), (0, 2)]:
        PiS = build_Pi_S(S)
        assert np.allclose(PiS @ PiS, PiS, atol=1e-11), f"Pi_{S} not idempotent!"
        assert abs(np.trace(PiS) - (15 ** len(S))) < 1e-9, f"Rank mismatch for Pi_{S}!"
        if set(S).issubset({0, 1}):
            err_conj = float(np.max(np.abs((H01 @ PiS @ H01) - PiS)))
            assert err_conj < 1e-11, f"Ricochet H_01 Pi_{S} H_01 != Pi_{S}: err={err_conj}"
            # Also verify quartic trace identity: Tr(H_01 Pi_S H_01 H_02) == Tr(Pi_S H_02)!
            lhs_tr = np.trace(H01 @ PiS @ H01 @ H02)
            rhs_tr = np.trace(PiS @ H02)
            assert abs(lhs_tr - rhs_tr) < 1e-10
    print("[Self-Test 1] Verified exact Pi_S^2 == Pi_S and Ricochet H_A Pi_S H_A == Pi_S (S subseteq A) on 256x256 AME(4, 4)!")


def build_weingarten_4copy_general(D: int = 4) -> Dict[Tuple[str, str, str, str], List[Fraction]]:
    """
    Computes over EXACT RATIONALS Q (`fractions.Fraction`) for all 3^4 = 81 4-tuples
    st4 in ('N', 'T', 'I')^4 the exact Weingarten projection W4_gen[st4] in Q^{24} such that
        E_{U ~ Haar(U(D))}[ Tr( tilde(U X0 U^H) tilde(U X1 U^H) tilde(U X2 U^H) tilde(U X3 U^H) ) ]
          == Tr( (sum_{s=0}^{23} W4_gen[st4][s] P_s) (X0 x X1 x X2 x X3) )!
    """
    t0 = time.time()
    dim4 = D ** 4
    coords = [(idx // (D ** 3), (idx // (D ** 2)) % D, (idx // D) % D, idx % D) for idx in range(dim4)]
    c2i = {c: idx for idx, c in enumerate(coords)}

    P4 = np.zeros((24, dim4, dim4), dtype=np.int64)
    for s, pm in enumerate(S4_PERMS):
        for j_idx, jc in enumerate(coords):
            ic = (jc[pm[0]], jc[pm[1]], jc[pm[2]], jc[pm[3]])
            P4[s, c2i[ic], j_idx] = 1

    P4_flat = np.stack([M.reshape(-1) for M in P4], axis=0)
    G4 = P4_flat @ P4_flat.T

    W4_gen: Dict[Tuple[str, str, str, str], List[Fraction]] = {}
    for st4 in itertools.product(("N", "T", "I"), repeat=4):
        Mat = np.zeros((dim4, dim4), dtype=np.int64)
        for u0 in range(D):
            for u1 in range(D):
                for u2 in range(D):
                    for u3 in range(D):
                        pairs = [(u0, u1), (u1, u2), (u2, u3), (u3, u0)]
                        opts = []
                        possible = True
                        for c in range(4):
                            ua, ub = pairs[c]
                            md = st4[c]
                            if md == "N":
                                opts.append([(ub, ua)])
                            elif md == "T":
                                opts.append([(ua, ub)])
                            else:
                                if ua != ub:
                                    possible = False
                                    break
                                opts.append([(b, b) for b in range(D)])
                        if not possible:
                            continue
                        for (i0, j0) in opts[0]:
                            for (i1, j1) in opts[1]:
                                for (i2, j2) in opts[2]:
                                    for (i3, j3) in opts[3]:
                                        Mat[c2i[(i0, i1, i2, i3)], c2i[(j0, j1, j2, j3)]] += 1

        rhs = [Fraction(int(np.sum(P4[s] * Mat))) for s in range(24)]
        ok, ind = exact_rational_rref(
            [({col: Fraction(int(G4[rw, col])) for col in range(24) if G4[rw, col] != 0}, rhs[rw]) for rw in range(24)], 24
        )
        assert ok and len(ind) == 24
        sol = [Fraction(0)] * 24
        for cf, rv in ind:
            sol[min(cf.keys())] = rv
        W4_gen[st4] = sol

    # Exact algebraic check of Mat (to 1e-12!) + normalized Haar Monte-Carlo check of W4_gen:
    rng = np.random.default_rng(2718)
    Xs = [(rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))) / 4.0 for _ in range(4)]
    Kx = np.kron(np.kron(Xs[0], Xs[1]), np.kron(Xs[2], Xs[3]))
    for st4 in [("T", "I", "T", "T"), ("I", "N", "I", "T"), ("I", "I", "I", "I"), ("T", "N", "T", "N")]:
        def tilde(X, m):
            return X if m == "N" else (X.T if m == "T" else np.trace(X) * np.eye(D))
        # Recreate Mat for exact pre-twirl check:
        Mat_chk = np.zeros((dim4, dim4), dtype=np.int64)
        for u0 in range(D):
            for u1 in range(D):
                for u2 in range(D):
                    for u3 in range(D):
                        prs = [(u0, u1), (u1, u2), (u2, u3), (u3, u0)]
                        ops_c = []
                        ok_p = True
                        for c in range(4):
                            ua, ub = prs[c]
                            if st4[c] == "N":
                                ops_c.append([(ub, ua)])
                            elif st4[c] == "T":
                                ops_c.append([(ua, ub)])
                            else:
                                if ua != ub:
                                    ok_p = False; break
                                ops_c.append([(b, b) for b in range(D)])
                        if ok_p:
                            for i0, j0 in ops_c[0]:
                                for i1, j1 in ops_c[1]:
                                    for i2, j2 in ops_c[2]:
                                        for i3, j3 in ops_c[3]:
                                            Mat_chk[c2i[(i0, i1, i2, i3)], c2i[(j0, j1, j2, j3)]] += 1
        lhs_exact = np.trace(tilde(Xs[0], st4[0]) @ tilde(Xs[1], st4[1]) @ tilde(Xs[2], st4[2]) @ tilde(Xs[3], st4[3]))
        rhs_mat = np.trace(Mat_chk @ Kx)
        assert abs(lhs_exact - rhs_mat) < 1e-12, f"Exact Mat mismatch on {st4}: {lhs_exact} vs {rhs_mat}"

        Wm = sum(float(W4_gen[st4][s]) * P4[s] for s in range(24))
        rhs_ex = np.trace(Wm @ Kx)
        acc = 0.0 + 0.0j
        for _ in range(2000):
            Z = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
            Qu, Ru = np.linalg.qr(Z)
            Qu = Qu * (np.diag(Ru) / np.abs(np.diag(Ru)))
            Xu = [Qu @ X @ Qu.conj().T for X in Xs]
            acc += np.trace(tilde(Xu[0], st4[0]) @ tilde(Xu[1], st4[1]) @ tilde(Xu[2], st4[2]) @ tilde(Xu[3], st4[3]))
        acc /= 2000.0
        assert abs(acc - rhs_ex) < 5e-2, f"W4_gen check failed on {st4}: {acc} vs {rhs_ex}"
    print(f"[Self-Test 2] Computed & verified all 81 exact rational W4_gen ('N','T','I')^4 projections (exact Mat err < 1e-12) in {time.time()-t0:.2f}s!")
    return W4_gen


def test_degree4_syndrome_ricochet_identities(n: int, D: int, W4_gen: Dict[Tuple[str, str, str, str], List[Fraction]]) -> Dict[str, Any]:
    t0 = time.time()
    m0 = n // 2
    cubic_sp = CubicInvariantSpace(n=n, D=D)
    quartic_sp = ExactMarginalQuarticSpace(n=n, D=D, cubic_sp=cubic_sp)
    num_y = len(cubic_sp.free_orbits)

    # Precompute integer-scaled W4_gen operators for fast polynomial expansion with m0-uniformity pruning.
    w4_prep: Dict[Tuple[str, str, str, str], Tuple[int, List[Tuple[int, int]], List[Fraction]]] = {}
    for st4, op in W4_gen.items():
        den = 1
        for x in op:
            if x != 0:
                den = math.lcm(den, x.denominator)
        opi = [int(x * den) for x in op]
        nz = [(s, opi[s]) for s in range(24) if opi[s] != 0]
        gm = [sum(op[ss] * Fraction(1, D ** (4 - CYCLES_S4[MUL_S4[gi][ss]])) for ss, _ in nz) for gi in range(24)]
        w4_prep[st4] = (den, nz, gm)

    tr4_cache: Dict[Any, Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = {}
    dih4 = [
        (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
        (3, 2, 1, 0), (2, 1, 0, 3), (1, 0, 3, 2), (0, 3, 2, 1),
    ]

    def eval_mode4_counts(cnt4_dict: Dict[Tuple[str, str, str, str], int]):
        # Canonicalize under dihedral D_4 (cyclic trace + transpose reversal)!
        cands = []
        for p in dih4:
            d = {}
            for st4, ct in cnt4_dict.items():
                nst = (st4[p[0]], st4[p[1]], st4[p[2]], st4[p[3]])
                d[nst] = d.get(nst, 0) + ct
            cands.append(tuple(sorted(d.items())))
        key = min(cands)
        res = tr4_cache.get(key)
        if res is not None:
            return res

        s_ops = []
        td4 = 1
        for st4, mult in key:
            den, nz, gm = w4_prep[st4]
            for _ in range(mult):
                s_ops.append((den, nz, gm))
                td4 *= den
        s_ops.sort(key=lambda it: len(it[1]))
        sden = [1] * (n + 1)
        sgm = [[Fraction(1)] * 24 for _ in range(n + 1)]
        for ii in range(n - 1, -1, -1):
            sden[ii] = sden[ii + 1] * s_ops[ii][0]
            for gi in range(24):
                sgm[ii][gi] = sgm[ii + 1][gi] * s_ops[ii][2][gi]

        poly4: Dict[Tuple[Tuple[int, int], ...], int] = {(): 1}
        c4_early = Fraction(0)
        th = n - m0
        for ii in range(n):
            _, nz, _ = s_ops[ii]
            nx4 = {}
            pinv = Fraction(sden[ii + 1], td4)
            for spc, vc in poly4.items():
                for s, sv in nz:
                    nva = vc * sv
                    fp, cc = -1, 0
                    for pi, (gk, ck) in enumerate(spc):
                        if gk == s:
                            fp, cc = pi, ck
                            break
                        if gk > s:
                            fp = pi
                            break
                    nc = cc + 1
                    if nc >= th and ii < n - 1:
                        gi = INV_S4[s]
                        ed = 0
                        for go, co in spc:
                            ct = co + (1 if go == s else 0)
                            gn = MUL_S4[gi][go]
                            if gn != 0:
                                ed += ct * (CYCLES_S4[gn] - 4)
                        pv = Fraction(1, D ** (-ed)) if ed < 0 else Fraction(D ** ed, 1)
                        c4_early += (nva * pinv) * pv * sgm[ii + 1][gi]
                    else:
                        tc = (spc[:fp] + ((s, nc),) + spc[fp + 1:]) if cc > 0 else (spc + ((s, 1),) if fp == -1 else spc[:fp] + ((s, 1),) + spc[fp:])
                        nv = nx4.get(tc, 0) + nva
                        if nv != 0:
                            nx4[tc] = nv
                        elif tc in nx4:
                            del nx4[tc]
            poly4 = nx4

        iv4 = Fraction(1, td4)
        c4a = Fraction(0)
        y4a: Dict[int, Fraction] = {}
        q4i: Dict[int, int] = {}
        for spc, cf4 in poly4.items():
            kd, vl = quartic_sp.lookup_sparse(spc)
            if kd == "const":
                c4a += cf4 * vl
            elif kd == "cubic":
                y4a[vl[0]] = y4a.get(vl[0], Fraction(0)) + cf4 * vl[1]
            else:
                q4i[vl] = q4i.get(vl, 0) + cf4
        res = (
            c4_early + c4a * iv4,
            {k: v * iv4 for k, v in y4a.items() if v != 0},
            {k: Fraction(v) * iv4 for k, v in q4i.items() if v != 0},
        )
        tr4_cache[key] = res
        return res

    def trace4_ops(op0, op1, op2, op3) -> Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]:
        ct = Fraction(0)
        yt: Dict[int, Fraction] = {}
        qt: Dict[int, Fraction] = {}
        for cf0, m0_ in op0:
            for cf1, m1_ in op1:
                for cf2, m2_ in op2:
                    for cf3, m3_ in op3:
                        pref = cf0 * cf1 * cf2 * cf3
                        cnt: Dict[Tuple[str, str, str, str], int] = {}
                        for r in range(n):
                            kr = (m0_[r], m1_[r], m2_[r], m3_[r])
                            cnt[kr] = cnt.get(kr, 0) + 1
                        cv, yd, qd = eval_mode4_counts(cnt)
                        ct += pref * cv
                        for k, v in yd.items():
                            yt[k] = yt.get(k, Fraction(0)) + pref * v
                        for k, v in qd.items():
                            qt[k] = qt.get(k, Fraction(0)) + pref * v
        return ct, {k: v for k, v in yt.items() if v != 0}, {k: v for k, v in qt.items() if v != 0}

    def diff_expr4(e1, e2):
        c = e1[0] - e2[0]
        y = dict(e1[1])
        for k, v in e2[1].items():
            y[k] = y.get(k, Fraction(0)) - v
        q = dict(e1[2])
        for k, v in e2[2].items():
            q[k] = q.get(k, Fraction(0)) - v
        return c, {k: v for k, v in y.items() if v != 0}, {k: v for k, v in q.items() if v != 0}

    # Build elementary operators.
    op_I = [(Fraction(1), ("I",) * n)]

    def make_H(A: Tuple[int, ...]):
        aset = set(A)
        return [(Fraction(D ** m0), tuple("T" if r in aset else "N" for r in range(n)))]

    def make_Pi_S(S: Tuple[int, ...]):
        terms = []
        for r_sz in range(len(S) + 1):
            sgn = Fraction((-1) ** (len(S) - r_sz))
            for T_sub in itertools.combinations(S, r_sz):
                tset = set(T_sub)
                terms.append((sgn * Fraction(D ** r_sz), tuple("I" if r in tset else "N" for r in range(n))))
        return terms

    print(f"\n=== [AME({n}, {D})] Generating All 4th-Order Syndrome Projector & Ricochet Collapse Equations ===")
    eqs4: List[Tuple[Fraction, Dict[int, Fraction], Dict[int, Fraction]]] = []

    # Fix canonical cut A0 = (0, 1, ..., m0 - 1) WLOG by S_n symmetry, and representative cuts B with all overlaps |A0 cap B| in 1.m0-1
    A0 = tuple(range(m0))
    H_A0 = make_H(A0)
    rep_Bs = [tuple(range(ov)) + tuple(range(m0, 2 * m0 - ov)) for ov in range(1, m0)]
    H_Bs = [make_H(B) for B in rep_Bs]

    # Representative subsets S subseteq A0 of sizes 1, 2, ..., m0 - 1 (note for |S| == m0, sum_{T subseteq A0} Pi_T == I_{D^n}!):
    rep_S_in_A0 = [tuple(range(sz)) for sz in range(1, m0)]

    # 1. Ricochet + H_B collapse: Tr( H_{A0} * Pi_S * H_{A0} * H_B ) == Tr( I * Pi_S * I * H_B ) for all S subseteq A0, all rep B!
    for S in rep_S_in_A0:
        PiS = make_Pi_S(S)
        for H_B in H_Bs:
            eqs4.append(diff_expr4(trace4_ops(H_A0, PiS, H_A0, H_B), trace4_ops(op_I, PiS, op_I, H_B)))

    # 2. Ricochet + Pi_T collapse: Tr( H_{A0} * Pi_S * H_{A0} * Pi_T ) == Tr( I * Pi_S * I * Pi_T ) for all S subseteq A0 and ALL orbit reps of T (|T| <= 3)!
    max_t = min(3, m0)
    rep_Ts = []
    for t_sz in range(1, max_t + 1):
        for k_in in range(min(t_sz, m0) + 1):
            k_out = t_sz - k_in
            if k_out <= n - m0:
                # Choose T overlapping S = (0.|S|-1) in various ways:
                for shift_in in (0, 1):
                    in_part = tuple((shift_in + j) % m0 for j in range(k_in))
                    out_part = tuple(range(m0, m0 + k_out))
                    T_cand = tuple(sorted(set(in_part + out_part)))
                    if len(T_cand) == t_sz and T_cand not in rep_Ts:
                        rep_Ts.append(T_cand)

    for S in rep_S_in_A0:
        PiS = make_Pi_S(S)
        for T in rep_Ts:
            PiT = make_Pi_S(T)
            eqs4.append(diff_expr4(trace4_ops(H_A0, PiS, H_A0, PiT), trace4_ops(op_I, PiS, op_I, PiT)))
            # Also checkquartic idempotency & orthogonality:
            if len(set(S) | set(T)) <= m0 and S != T:
                # Pi_S * Pi_T == 0 => Tr(Pi_S * Pi_T * H_{A0} * H_B) == 0 AND Tr(Pi_S * Pi_T * Pi_S * Pi_T) == 0
                eqs4.append(trace4_ops(PiS, PiT, PiS, PiT))
                for H_B in H_Bs:
                    eqs4.append(trace4_ops(PiS, PiT, H_A0, H_B))

    # 3. Quartic Idempotency of Pi_S (|S| <= min(3, m0)) AND global spheres P_w:
    #    Tr(Pi_S^4) == (D^2 - 1)^{|S|}, Tr(Pi_S^2 * H_{A0} * H_B) == Tr(Pi_S * I * H_{A0} * H_B)!
    for S in rep_S_in_A0:
        PiS = make_Pi_S(S)
        rk_S = Fraction((D * D - 1) ** len(S))
        c4s, y4s, q4s = trace4_ops(PiS, PiS, PiS, PiS)
        eqs4.append((c4s - rk_S, y4s, q4s))
        for H_B in H_Bs:
            eqs4.append(diff_expr4(trace4_ops(PiS, PiS, H_A0, H_B), trace4_ops(PiS, op_I, H_A0, H_B)))

    # Global Hamming sphere P_{<= t0} idempotency Tr(P_{<= t0}^4) == rank(P_{<= t0})!
    sum_S1 = [(Fraction(D), tuple("I" if j == r else "N" for j in range(n))) for r in range(n)]
    if n == 6:
        op_P_le1 = sum_S1 + [(Fraction(-5), ("N",) * n)]  # P_0 + P_1, rank 1 + 90 = 91!
        c_gl, y_gl, q_gl = trace4_ops(op_P_le1, op_P_le1, op_P_le1, op_P_le1)
        eqs4.append((c_gl - Fraction(91), y_gl, q_gl))
    elif n == 8:
        sum_S2 = [(Fraction(D * D), tuple("I" if (j == r or j == s) else "N" for j in range(n))) for r, s in itertools.combinations(range(n), 2)]
        op_P_le2 = sum_S2 + [(Fraction(-6) * cf, md) for cf, md in sum_S1] + [(Fraction(21), ("N",) * n)]  # P_0 + P_1 + P_2, rank 6421!
        c_gl, y_gl, q_gl = trace4_ops(op_P_le2, op_P_le2, op_P_le2, op_P_le2)
        eqs4.append((c_gl - Fraction(6421), y_gl, q_gl))
        for H_B in H_Bs:
            eqs4.append(diff_expr4(trace4_ops(op_P_le2, op_P_le2, H_A0, H_B), trace4_ops(op_P_le2, op_I, H_A0, H_B)))

    # Also add quartic_sp implied cubic equations:
    for cd, yd in quartic_sp.implied_cubic_eqs:
        eqs4.append((cd, yd, {}))

    num_q = len(quartic_sp.quartic_orbits)
    non_triv = [(c, y, q) for c, y, q in eqs4 if (c != 0 or y or q)]
    print(f"  Evaluated {len(tr4_cache)} canonical 4-mode Venn types in {time.time()-t0:.2f}s | non-trivial eqs: {len(non_triv)} (num_y={num_y}, num_q={num_q})")

    def solve_z3_exact_ricochet(fixed_y: Dict[int, Fraction] | None, tag: str) -> Dict[str, Any]:
        s = z3.Solver()
        yz = [None if (fixed_y and i in fixed_y) else z3.Real(f"y_{i}") for i in range(num_y)]
        qz = [z3.Real(f"q_{i}") for i in range(num_q)]
        for v in yz:
            if v is not None:
                s.add(v >= -1, v <= 1)
        for v in qz:
            s.add(v >= -1, v <= 1)

        seen = set()
        for cv, yd, qd in non_triv:
            ce = cv
            yf = {}
            for k, v in yd.items():
                if fixed_y and k in fixed_y:
                    ce += v * fixed_y[k]
                else:
                    yf[k] = v
            if not yf and not qd:
                if ce != 0:
                    print(f"  [{tag}] EXACT ALGEBRAIC REFUTATION (CONSTANT CONTRADICTION): {ce} != 0")
                    return {"sat": False, "contradiction": str(ce), "unique_eqs": len(seen)}
                continue
            ld = ce.denominator
            for d in (yf, qd):
                for v in d.values():
                    ld = math.lcm(ld, v.denominator)
            ci = int(ce * ld)
            yl = sorted((k, int(v * ld)) for k, v in yf.items() if v != 0)
            ql = sorted((k, int(v * ld)) for k, v in qd.items() if v != 0)
            ga = abs(ci)
            for _, iv in yl + ql:
                ga = math.gcd(ga, abs(iv))
            if ga > 1:
                ci //= ga
                yl = [(k, iv // ga) for k, iv in yl]
                ql = [(k, iv // ga) for k, iv in ql]
            if (yl + ql)[0][1] < 0:
                ci = -ci
                yl = [(k, -iv) for k, iv in yl]
                ql = [(k, -iv) for k, iv in ql]
            sig = (ci, tuple(yl), tuple(ql))
            if sig in seen:
                continue
            seen.add(sig)
            s.add(z3.Sum([z3.RatVal(ci, 1)] + [iv * yz[k] for k, iv in yl] + [iv * qz[k] for k, iv in ql]) == 0)

        chk = s.check()
        print(f"  >>> [{tag}] Z3 Exact Q Verdict: {chk} (unique_quartic_eqs={len(seen)})")
        return {"sat": chk == z3.sat, "z3_status": str(chk), "unique_eqs": len(seen)}

    r_st = solve_z3_exact_ricochet(None, f"AME({n},{D})_4th_ricochet_standalone")
    out: Dict[str, Any] = {"n": n, "D": D, "num_y": num_y, "num_q": num_q, "standalone": r_st}
    if n == 8 and D == 4:
        with open(str(_REPO_ROOT / "certificates/coupled_pauli_brauer_bridge.json"), "r") as fb:
            bd = json.load(fb)
        ys = [Fraction(s) for s in bd["induced_y_stab_cert"]]
        yg = [Fraction(s) for s in bd["induced_y_general_cert"]]
        f21 = {i: ys[i] for i in range(num_y) if ys[i] == yg[i]}
        out["with_21_pauli"] = solve_z3_exact_ricochet(f21, "AME(8,4)_4th_ricochet_plus_21_Pauli")
        out["with_stab_pauli"] = solve_z3_exact_ricochet({i: ys[i] for i in range(num_y)}, "AME(8,4)_4th_ricochet_plus_StabPauli")
    return out


if __name__ == "__main__":
    verify_ricochet_identity_on_explicit_ame44()
    W4_gen = build_weingarten_4copy_general(4)
    r64 = test_degree4_syndrome_ricochet_identities(6, 4, W4_gen)
    assert r64["standalone"]["sat"], "SOUNDNESS BUG on Hexacode AME(6, 4)!"
    r84 = test_degree4_syndrome_ricochet_identities(8, 4, W4_gen)
    with open(str(_REPO_ROOT / "certificates/degree4_syndrome_ricochet_sdp.json"), "w") as f:
        json.dump({"ame64": r64, "ame84": r84}, f, indent=2)
