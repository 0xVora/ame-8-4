// High-Performance Native C++17 + Apple Accelerate LAPACK + GCD Multithreaded
// 35-Cut 4-Unitary Tensor Solver (AP, Product-Space Douglas-Rachford / RRR, and
// Unimodular Diagonal-Phase RRR) for AME(6, 4) Control & AME(8, 4) Investigation.
//
// Compile on macOS (Apple Silicon):
//   clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK src/cpp/ame84_accel.cpp -framework Accelerate -o build/ame84_accel

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using cplx = std::complex<double>;

struct CutMap {
    std::vector<int> fwd; // size N: flat tensor idx -> matricized (row * D_half + col) idx?
    // Store fwd[mat_idx] = tensor_idx so M[mat_idx] = psi[fwd[mat_idx]] and psi_out[fwd[mat_idx]] = M[mat_idx]!
};

static std::vector<CutMap> build_cuts(int n, int D) {
    int m0 = n / 2;
    int N = 1;
    for (int i = 0; i < n; ++i) N *= D;

    // Enumerate all subsets A of {0.n-1} of size m0 containing 0
    std::vector<std::vector<int>> subsets;
    int max_mask = 1 << n;
    for (int mask = 1; mask < max_mask; ++mask) {
        if ((mask & 1) == 0) continue;
        if (__builtin_popcount(mask) != m0) continue;
        std::vector<int> A, Ac;
        for (int i = 0; i < n; ++i) {
            if ((mask >> i) & 1) A.push_back(i);
            else Ac.push_back(i);
        }
        std::vector<int> perm = A;
        perm.insert(perm.end(), Ac.begin(), Ac.end());
        subsets.push_back(perm);
    }

    std::vector<CutMap> maps(subsets.size());
    std::vector<int> strides(n, 1);
    for (int i = n - 2; i >= 0; --i) strides[i] = strides[i + 1] * D;

    for (size_t c = 0; c < subsets.size(); ++c) {
        maps[c].fwd.resize(N);
        const auto& perm = subsets[c];
        std::vector<int> coords(n, 0);
        for (int mat_idx = 0; mat_idx < N; ++mat_idx) {
            int tmp = mat_idx;
            for (int p = n - 1; p >= 0; --p) {
                coords[perm[p]] = tmp % D;
                tmp /= D;
            }
            int ten_idx = 0;
            for (int i = 0; i < n; ++i) ten_idx += coords[i] * strides[i];
            maps[c].fwd[mat_idx] = ten_idx;
        }
    }
    return maps;
}

// Ultra-fast Polar Projection of an m x m complex matrix M onto (1/sqrt(m)) * U(m)
// via CBLAS Hermitian Gram matrix H = M^H M + LAPACK Divide-and-Conquer zheevd_ (with zgesdd_ fallback).
static std::pair<double, double> polar_project_square(int m, cplx* M_inout) {
    double target_sv = 1.0 / std::sqrt(static_cast<double>(m));
    std::vector<cplx> H(m * m);
    cplx one(1.0, 0.0), zero_c(0.0, 0.0);
    cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                m, m, m, &one, M_inout, m, M_inout, m, &zero_c, H.data(), m);

    __CLPK_integer mm = m, lda = m, info = 0;
    __CLPK_integer lwork = 2 * m + m * m + 32;
    __CLPK_integer lrwork = 1 + 5 * m + 2 * m * m + 32;
    __CLPK_integer liwork = 3 + 5 * m + 16;
    std::vector<double> evals(m);
    std::vector<cplx> work(lwork);
    std::vector<double> rwork(lrwork);
    std::vector<__CLPK_integer> iwork(liwork);
    char jobz = 'V', uplo = 'U';

    zheevd_(&jobz, &uplo, &mm,
            reinterpret_cast<__CLPK_doublecomplex*>(H.data()), &lda,
            evals.data(),
            reinterpret_cast<__CLPK_doublecomplex*>(work.data()), &lwork,
            rwork.data(), &lrwork, iwork.data(), &liwork, &info);

    if (info == 0 && evals[0] > 1e-22) {
        double sum_s2 = 0.0;
        for (int i = 0; i < m; ++i) sum_s2 += evals[i];
        double scale_norm = (sum_s2 > 0.0) ? (1.0 / std::sqrt(sum_s2)) : 1.0;

        double sum_s4 = 0.0, max_err = 0.0;
        // H now holds eigenvectors V in columns. Build V_scaled = V * diag(target_sv / sqrt(evals[i]))
        std::vector<cplx> V_sc(m * m);
        for (int col = 0; col < m; ++col) {
            double sv = std::sqrt(evals[col]);
            double sn = sv * scale_norm;
            sum_s4 += sn * sn * sn * sn;
            double e = std::abs(sn - target_sv);
            if (e > max_err) max_err = e;
            double inv_sv = target_sv / sv;
            for (int row = 0; row < m; ++row) {
                V_sc[col * m + row] = H[col * m + row] * inv_sv;
            }
        }
        // H_inv_sqrt = V_sc * V^H
        std::vector<cplx> H_isqrt(m * m);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, m, m, &one, V_sc.data(), m, H.data(), m, &zero_c, H_isqrt.data(), m);
        // M_out = M_in * H_inv_sqrt
        std::vector<cplx> M_orig(M_inout, M_inout + m * m);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, m, m, &one, M_orig.data(), m, H_isqrt.data(), m, &zero_c, M_inout, m);
        return {sum_s4 - (1.0 / static_cast<double>(m)), max_err};
    }

    // Fallback for rank-deficient / near-singular matrices: Divide-and-Conquer SVD zgesdd_
    __CLPK_integer ldu = m, ldvt = m, sdd_lwork = m * m + 4 * m + 64;
    std::vector<double> s(m), sdd_rwork(5 * m * m + 7 * m + 64);
    std::vector<__CLPK_integer> sdd_iwork(8 * m + 16);
    std::vector<cplx> U(m * m), VT(m * m), sdd_work(sdd_lwork);
    char job_s = 'S';
    zgesdd_(&job_s, &mm, &mm,
            reinterpret_cast<__CLPK_doublecomplex*>(M_inout), &lda,
            s.data(),
            reinterpret_cast<__CLPK_doublecomplex*>(U.data()), &ldu,
            reinterpret_cast<__CLPK_doublecomplex*>(VT.data()), &ldvt,
            reinterpret_cast<__CLPK_doublecomplex*>(sdd_work.data()), &sdd_lwork,
            sdd_rwork.data(), sdd_iwork.data(), &info);
    cplx alpha(target_sv, 0.0);
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                m, m, m, &alpha, U.data(), m, VT.data(), m, &zero_c, M_inout, m);
    return {0.0, 0.0};
}

struct EvalMetrics {
    double total_purity_excess;
    double max_sv_err;
    double min_sv;
};

static EvalMetrics evaluate_state(int N, int m_dim, const std::vector<CutMap>& cuts, const std::vector<cplx>& psi_raw) {
    double nrm2 = 0.0;
    for (int i = 0; i < N; ++i) nrm2 += std::norm(psi_raw[i]);
    double inv_nrm = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 1.0;
    std::vector<cplx> psi(N);
    for (int i = 0; i < N; ++i) psi[i] = psi_raw[i] * inv_nrm;

    int C = static_cast<int>(cuts.size());
    std::vector<double> p_exc(C, 0.0), sv_err(C, 0.0), sv_min(C, 1.0);
    double* p_exc_ptr = p_exc.data();
    double* sv_err_ptr = sv_err.data();
    double* sv_min_ptr = sv_min.data();
    const CutMap* cuts_ptr = cuts.data();
    const cplx* psi_ptr = psi.data();

    dispatch_apply(C, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        std::vector<cplx> M(N), H(m_dim * m_dim);
        const auto& fwd = cuts_ptr[c].fwd;
        for (int idx = 0; idx < N; ++idx) M[idx] = psi_ptr[fwd[idx]];

        cplx one(1.0, 0.0), zero_c(0.0, 0.0);
        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    m_dim, m_dim, m_dim, &one, M.data(), m_dim, M.data(), m_dim, &zero_c, H.data(), m_dim);

        __CLPK_integer mm = m_dim, lda = m_dim, info = 0;
        __CLPK_integer lwork = 2 * m_dim + 32, lrwork = 3 * m_dim + 32, liwork = 8;
        std::vector<double> evals(m_dim), rwork(lrwork);
        std::vector<cplx> work(lwork);
        std::vector<__CLPK_integer> iwork(liwork);
        char jobn = 'N', uplo = 'U';
        zheevd_(&jobn, &uplo, &mm,
                reinterpret_cast<__CLPK_doublecomplex*>(H.data()), &lda,
                evals.data(),
                reinterpret_cast<__CLPK_doublecomplex*>(work.data()), &lwork,
                rwork.data(), &lrwork, iwork.data(), &liwork, &info);

        double target = 1.0 / std::sqrt(static_cast<double>(m_dim));
        double s4 = 0.0, me = 0.0;
        for (int i = 0; i < m_dim; ++i) {
            double ev = (evals[i] > 0.0) ? evals[i] : 0.0;
            double sv = std::sqrt(ev);
            s4 += ev * ev;
            double e = std::abs(sv - target);
            if (e > me) me = e;
        }
        p_exc_ptr[c] = s4 - (1.0 / static_cast<double>(m_dim));
        sv_err_ptr[c] = me;
        sv_min_ptr[c] = (evals[0] > 0.0) ? std::sqrt(evals[0]) : 0.0;
    });

    EvalMetrics out{0.0, 0.0, 1.0};
    for (int c = 0; c < C; ++c) {
        out.total_purity_excess += p_exc[c];
        if (sv_err[c] > out.max_sv_err) out.max_sv_err = sv_err[c];
        if (sv_min[c] < out.min_sv) out.min_sv = sv_min[c];
    }
    return out;
}

// Product-Space Relaxed Reflect-Reflect (RRR / Douglas-Rachford) + AP Polish.
// mode_constraint: 0 = general complex, 1 = real orthogonal, 2 = unimodular diagonal-phase (|psi_x| == 1/sqrt(N)), 3 = K_16 trivial subspace
static EvalMetrics run_rrr_and_ap(
    int n, int D, int seed, int rrr_iters, int ap_iters, double beta, int mode_constraint,
    std::vector<cplx>& best_psi_out
) {
    int m0 = n / 2;
    int m_dim = 1;
    for (int i = 0; i < m0; ++i) m_dim *= D;
    int N = m_dim * m_dim;
    auto cuts = build_cuts(n, D);
    int C = static_cast<int>(cuts.size());

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);

    auto project_global_ansatz = [&](std::vector<cplx>& v, bool normalize_sphere) {
        if (mode_constraint == 1) {
            for (int i = 0; i < N; ++i) v[i] = cplx(v[i].real(), 0.0);
        } else if (mode_constraint == 2) {
            double amp = 1.0 / std::sqrt(static_cast<double>(N));
            for (int i = 0; i < N; ++i) {
                double a = std::abs(v[i]);
                v[i] = (a > 1e-15) ? (v[i] * (amp / a)) : cplx(amp, 0.0);
            }
            return;
        } else if (mode_constraint == 3 && n == 8 && D == 4) {
            for (int x = 0; x < N; ++x) {
                int xr = 0;
                for (int r = 0; r < 8; ++r) xr ^= (x >> (2 * r)) & 3;
                if (xr != 0) v[x] = cplx(0.0, 0.0);
            }
            std::vector<cplx> v_sym(N, cplx(0.0, 0.0));
            for (int x = 0; x < N; ++x) {
                if (v[x] == cplx(0.0, 0.0)) continue;
                cplx avg = 0.25 * (v[x] + v[x ^ 0x5555] + v[x ^ 0xAAAA] + v[x ^ 0xFFFF]);
                v_sym[x] = avg;
            }
            v.swap(v_sym);
        }
        if (normalize_sphere) {
            double nrm2 = 0.0;
            for (int i = 0; i < N; ++i) nrm2 += std::norm(v[i]);
            double inv = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 1.0;
            for (int i = 0; i < N; ++i) v[i] *= inv;
        }
    };

    std::vector<cplx> psi_init(N);
    for (int i = 0; i < N; ++i) {
        psi_init[i] = (mode_constraint == 1) ? cplx(gauss(rng), 0.0) : cplx(gauss(rng), gauss(rng));
    }
    project_global_ansatz(psi_init, true);

    // Product-space copies X[c * N + idx] for c = 0.C-1
    std::vector<cplx> X(static_cast<size_t>(C) * N);
    for (int c = 0; c < C; ++c) {
        std::copy(psi_init.begin(), psi_init.end(), X.begin() + static_cast<size_t>(c) * N);
    }

    std::vector<cplx> consensus(N);
    std::vector<cplx> PA_refl(static_cast<size_t>(C) * N);

    EvalMetrics best_metrics = evaluate_state(N, m_dim, cuts, psi_init);
    best_psi_out = psi_init;

    for (int it = 0; it < rrr_iters; ++it) {
        // 1. TRUE LINEAR Consensus projection Pi_B(X) = project_linear_subspace( (1/C) sum_c X_c )
        double invC = 1.0 / static_cast<double>(C);
        for (int i = 0; i < N; ++i) {
            cplx s(0.0, 0.0);
            for (int c = 0; c < C; ++c) s += X[static_cast<size_t>(c) * N + i];
            consensus[i] = s * invC;
        }
        project_global_ansatz(consensus, false);

        // 2. Reflect 2 * consensus - X_c and apply 35-cut polar projection Pi_A in parallel.
        cplx* X_ptr = X.data();
        cplx* cons_ptr = consensus.data();
        cplx* PA_ptr = PA_refl.data();

        dispatch_apply(C, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            std::vector<cplx> M(N);
            const auto& fwd = cuts[c].fwd;
            size_t base = c * N;
            for (int mat_idx = 0; mat_idx < N; ++mat_idx) {
                int tidx = fwd[mat_idx];
                M[mat_idx] = 2.0 * cons_ptr[tidx] - X_ptr[base + tidx];
            }
            polar_project_square(m_dim, M.data());
            for (int mat_idx = 0; mat_idx < N; ++mat_idx) {
                PA_ptr[base + fwd[mat_idx]] = M[mat_idx];
            }
        });

        // 3. RRR update: X_c <- X_c + beta * (PA_refl_c - consensus)
        for (int c = 0; c < C; ++c) {
            size_t base = static_cast<size_t>(c) * N;
            for (int i = 0; i < N; ++i) {
                X[base + i] += beta * (PA_refl[base + i] - consensus[i]);
            }
        }

        if ((it + 1) % 50 == 0 || it == rrr_iters - 1) {
            EvalMetrics cur = evaluate_state(N, m_dim, cuts, consensus);
            if (cur.total_purity_excess < best_metrics.total_purity_excess) {
                best_metrics = cur;
                best_psi_out = consensus;
            }
            if (cur.total_purity_excess < 1e-26) break;
        }
    }

    // Polish best consensus state with Rather-Zyczkowski Sequential Polar Composition (Sinkhorn-Polar map K_psi)!
    std::vector<cplx> cur_psi = best_psi_out;
    project_global_ansatz(cur_psi, true);
    std::vector<int> order(C);
    for (int c = 0; c < C; ++c) order[c] = c;
    std::vector<cplx> M_seq(N);

    for (int it = 0; it < ap_iters; ++it) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int idx_c = 0; idx_c < C; ++idx_c) {
            const auto& fwd = cuts[order[idx_c]].fwd;
            for (int mat_idx = 0; mat_idx < N; ++mat_idx) M_seq[mat_idx] = cur_psi[fwd[mat_idx]];
            polar_project_square(m_dim, M_seq.data());
            for (int mat_idx = 0; mat_idx < N; ++mat_idx) cur_psi[fwd[mat_idx]] = M_seq[mat_idx];
        }
        project_global_ansatz(cur_psi, true);

        if ((it + 1) % 50 == 0 || it == ap_iters - 1) {
            EvalMetrics cur = evaluate_state(N, m_dim, cuts, cur_psi);
            if (cur.total_purity_excess < best_metrics.total_purity_excess) {
                best_metrics = cur;
                best_psi_out = cur_psi;
            }
            if (cur.total_purity_excess < 1e-28) break;
        }
    }

    return best_metrics;
}

int main(int argc, char** argv) {
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    std::string out_json = (argc > 1) ? argv[1] : "certificates/cpp_accel_4unitary_search.json";
    auto t_start = std::chrono::high_resolution_clock::now();

    std::cout << "=== 1. Control Verifications: Blind Haar-Random RRR + Sequential Sinkhorn-Polar on AME(4, 4) & AME(6, 4) ===" << std::endl;
    std::vector<cplx> best44, best64;
    EvalMetrics m44 = run_rrr_and_ap(4, 4, 42, 400, 600, 0.85, 0, best44);
    std::cout << "  AME(4, 4) from blind Haar random -> total_purity_excess = " << std::scientific << std::setprecision(6)
              << m44.total_purity_excess << " | max_sv_err = " << m44.max_sv_err << std::endl;
    EvalMetrics m64 = run_rrr_and_ap(6, 4, 42, 600, 800, 0.85, 0, best64);
    std::cout << "  AME(6, 4) from blind Haar random -> total_purity_excess = " << std::scientific << std::setprecision(6)
              << m64.total_purity_excess << " | max_sv_err = " << m64.max_sv_err << std::endl;

    struct Campaign {
        std::string name;
        int mode;
        int seeds;
        int rrr_iters;
        int ap_iters;
        double beta;
    };

    std::vector<Campaign> campaigns = {
        {"General_Complex_Haar_RRR_SeqPolar", 0, 6, 200, 45, 0.85},
        {"Real_Orthogonal_R4x8_RRR_SeqPolar", 1, 4, 150, 40, 0.85},
        {"Unimodular_Diagonal_Phase_RRR_SeqPolar", 2, 4, 150, 40, 0.80},
        {"Global_K16_Invariant_4096D_RRR_SeqPolar", 3, 6, 200, 45, 0.85},
    };

    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"control_ame44_blind_rrr_seqpolar\": {\n"
       << "    \"total_purity_excess\": " << std::scientific << std::setprecision(12) << m44.total_purity_excess << ",\n"
       << "    \"max_sv_err\": " << m44.max_sv_err << ",\n"
       << "    \"min_sv\": " << m44.min_sv << "\n"
       << "  },\n";
    jf << "  \"control_ame64_blind_rrr_seqpolar\": {\n"
       << "    \"total_purity_excess\": " << std::scientific << std::setprecision(12) << m64.total_purity_excess << ",\n"
       << "    \"max_sv_err\": " << m64.max_sv_err << ",\n"
       << "    \"min_sv\": " << m64.min_sv << "\n"
       << "  },\n";
    jf << "  \"ame84_campaigns\": {\n";

    std::cout << "\n=== 2. Multi-Core Apple Accelerate 35-Cut 4-Unitary Campaigns on AME(8, 4) ===" << std::endl;
    for (size_t ci = 0; ci < campaigns.size(); ++ci) {
        const auto& camp = campaigns[ci];
        double best_exc = 1e99, best_sv = 1e99, best_min_sv = 0.0;
        jf << "    \"" << camp.name << "\": {\n      \"runs\": [\n";
        int c_mode = camp.mode, c_rrr = camp.rrr_iters, c_ap = camp.ap_iters, base_seed = 5000 + static_cast<int>(ci) * 100;
        double c_beta = camp.beta;

        for (int s = 0; s < camp.seeds; ++s) {
            int seed = base_seed + s;
            std::vector<cplx> bpsi;
            EvalMetrics m = run_rrr_and_ap(8, 4, seed, c_rrr, c_ap, c_beta, c_mode, bpsi);
            if (m.total_purity_excess < best_exc) {
                best_exc = m.total_purity_excess;
                best_sv = m.max_sv_err;
                best_min_sv = m.min_sv;
                if (ci == 0) {
                    std::ofstream bf("certificates/best_ame84_candidate.bin", std::ios::binary);
                    bf.write(reinterpret_cast<const char*>(bpsi.data()), bpsi.size() * sizeof(cplx));
                }
            }
            std::cout << "  [" << camp.name << " | seed=" << seed << "] purity_excess=" << std::scientific << std::setprecision(8)
                      << m.total_purity_excess << " | max_sv_err=" << m.max_sv_err << " | min_sv=" << m.min_sv << std::endl;
            jf << "        {\"seed\": " << seed << ", \"purity_excess\": " << std::setprecision(12) << m.total_purity_excess
               << ", \"max_sv_err\": " << m.max_sv_err << ", \"min_sv\": " << m.min_sv << "}"
               << ((s + 1 < camp.seeds) ? "," : "") << "\n";
        }
        jf << "      ],\n"
           << "      \"best_purity_excess\": " << best_exc << ",\n"
           << "      \"best_max_sv_err\": " << best_sv << ",\n"
           << "      \"best_min_sv\": " << best_min_sv << "\n"
           << "    }" << ((ci + 1 < campaigns.size()) ? "," : "") << "\n";
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    jf << "  },\n  \"elapsed_seconds\": " << std::fixed << std::setprecision(3) << elapsed_sec << "\n}\n";
    jf.close();
    std::cout << "\nCompleted all C++/Accelerate campaigns in " << std::fixed << std::setprecision(2) << elapsed_sec
              << " s -> saved " << out_json << std::endl;
    return 0;
}
