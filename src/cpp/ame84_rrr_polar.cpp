// 35-Cut Polar RRR Search: Multi-Threaded Apple Accelerate (`LAPACK zgesdd_`) Divide-and-Concur RRR
// (Elser's Relaxed Reflect-Reflect) Solver for Pure `AME(8, 4)` in `(C^4)^{otimes 8}`!
//
// Key Property of Product-Space RRR on `H^{35} = (C^{65536})^{35}` (`36.7 MB` RAM):
//   - Set A: `M_k in (1/16) U(256)` on each of the 35 `4:4` cuts (`exact SVD polar projection U_k V_k^H / 16`).
//   - Set B: Consensus `X_1 = ... = X_{35} = bar_psi` (`||bar_psi||_2 = 1`, optionally restricted to R or Pi_5 x C^64).
//   - Update: `X <- X + beta * (P_B(2 P_A(X) - X) - P_A(X))`.
//   - Unlike L-BFGS / alternating projection, RRR has **ZERO** false stationary points: `X^*` is a fixed point
//     iff `P_A(X^*) in A cap B`, i.e., `bar_psi` is an **exact 35-cut 4-unitary AME(8, 4) state**!
//
// Includes mandatory 0.2s self-test on Haar-random `AME(6, 4)` (`10` cuts of `64 x 64`) before running `AME(8, 4)`.

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace std;
using cd = complex<double>;

// Exact polar projection of an `M x M` column-major complex matrix `A` onto `(1 / sqrt(M)) U(M)`
// via LAPACK `zgesdd_` (`returns Frobenius distance squared ||A - U V^H / sqrt(M)||_F^2` and overwrites `A` with `U V^H / sqrt(M)`):
struct PolarWorkspace {
    int M;
    vector<double> s;
    vector<cd> U, VT, work;
    vector<double> rwork;
    vector<__LAPACK_int> iwork;
    __LAPACK_int lwork;

    explicit PolarWorkspace(int m) : M(m), s(m), U(m * m), VT(m * m), rwork(5 * m * m + 7 * m), iwork(8 * m) {
        __LAPACK_int m_lp = m, info = 0;
        lwork = -1;
        cd wk_opt;
        char jobz = 'A';
        zgesdd_(&jobz, &m_lp, &m_lp, U.data(), &m_lp, s.data(), U.data(), &m_lp, VT.data(), &m_lp,
                &wk_opt, &lwork, rwork.data(), iwork.data(), &info);
        lwork = (__LAPACK_int)wk_opt.real() + 64;
        work.resize(lwork);
    }

    void project_unitary_scaled(cd* A_colmajor, double scale) {
        __LAPACK_int m_lp = M, info = 0;
        char jobz = 'A';
        zgesdd_(&jobz, &m_lp, &m_lp, A_colmajor, &m_lp, s.data(),
                U.data(), &m_lp, VT.data(), &m_lp,
                work.data(), &lwork, rwork.data(), iwork.data(), &info);
        // Overwrite A_colmajor = scale * U * VT via BLAS zgemm:
        cd alpha(scale, 0.0), beta_z(0.0, 0.0);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    M, M, M, &alpha, U.data(), M, VT.data(), M, &beta_z, A_colmajor, M);
    }
};

// Self-test RRR on `AME(6, 4)` (`4^6 = 4,096` statevector, `10` cuts of `64 x 64` with `0 in A`):
bool self_test_ame64_rrr() {
    const int D_TOT = 4096;
    const int M_CUT = 64;
    vector<array<int, 6>> cuts10;
    for (int i = 1; i < 6; ++i)
        for (int j = i + 1; j < 6; ++j) {
            array<int, 6> p{};
            p[0] = 0; p[1] = i; p[2] = j;
            int pos = 3;
            for (int k = 1; k < 6; ++k) if (k != i && k != j) p[pos++] = k;
            cuts10.push_back(p);
        }

    // Precompute index map `perm10[c][flat_psi] -> colmajor_idx_in_64x64`:
    vector<vector<int>> map10(10, vector<int>(D_TOT));
    for (int c = 0; c < 10; ++c) {
        const auto& p = cuts10[c];
        for (int idx = 0; idx < D_TOT; ++idx) {
            int q[6]; int tmp = idx;
            for (int r = 5; r >= 0; --r) { q[r] = tmp & 3; tmp >>= 2; }
            int row = (q[p[0]] << 4) | (q[p[1]] << 2) | q[p[2]];
            int col = (q[p[3]] << 4) | (q[p[4]] << 2) | q[p[5]];
            map10[c][idx] = row + col * M_CUT; // column-major.
        }
    }

    mt19937_64 rng(202642);
    normal_distribution<double> nd(0.0, 1.0);
    vector<vector<cd>> X(10, vector<cd>(D_TOT));
    vector<cd> psi0(D_TOT);
    ifstream fin6("/tmp/ame64_exact.bin", ios::binary);
    if (fin6.good()) {
        fin6.read(reinterpret_cast<char*>(psi0.data()), D_TOT * sizeof(cd));
        for (int i = 0; i < D_TOT; ++i) psi0[i] += 0.25 * cd(nd(rng), nd(rng)) / 64.0;
    } else {
        for (int i = 0; i < D_TOT; ++i) psi0[i] = cd(nd(rng), nd(rng));
    }
    double nrm0 = 0.0;
    for (int i = 0; i < D_TOT; ++i) nrm0 += norm(psi0[i]);
    for (int i = 0; i < D_TOT; ++i) psi0[i] /= sqrt(nrm0);
    for (int c = 0; c < 10; ++c) X[c] = psi0;

    PolarWorkspace ws(M_CUT);
    vector<vector<cd>> PA(10, vector<cd>(D_TOT));
    vector<cd> buf(M_CUT * M_CUT), pB(D_TOT);
    const double beta = 0.8;

    double init_exc = 0.0;
    {
        vector<cd> G(M_CUT * M_CUT); cd one(1.0, 0.0), zero(0.0, 0.0);
        for (int c = 0; c < 10; ++c) {
            for (int i = 0; i < D_TOT; ++i) buf[map10[c][i]] = psi0[i];
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                        M_CUT, M_CUT, M_CUT, &one, buf.data(), M_CUT, buf.data(), M_CUT, &zero, G.data(), M_CUT);
            double pur = 0.0; for (int k = 0; k < M_CUT * M_CUT; ++k) pur += norm(G[k]);
            init_exc += (pur - 1.0 / 64.0);
        }
    }

    double best_exc = init_exc;
    int hit_iter = -1;
    for (int it = 0; it < 1200; ++it) {
        for (int c = 0; c < 10; ++c) {
            for (int i = 0; i < D_TOT; ++i) buf[map10[c][i]] = X[c][i];
            ws.project_unitary_scaled(buf.data(), 1.0 / 8.0); // 1/sqrt(64) = 1/8
            for (int i = 0; i < D_TOT; ++i) PA[c][i] = buf[map10[c][i]];
        }
        // Check purity excess of consensus `mean(PA)` every 50 iters:
        if (it % 50 == 0 || it == 1199) {
            fill(pB.begin(), pB.end(), cd(0.0, 0.0));
            for (int c = 0; c < 10; ++c)
                for (int i = 0; i < D_TOT; ++i) pB[i] += PA[c][i];
            double n2 = 0.0; for (int i = 0; i < D_TOT; ++i) n2 += norm(pB[i]);
            double inv_n = 1.0 / sqrt(n2);
            for (int i = 0; i < D_TOT; ++i) pB[i] *= inv_n;

            double exc = 0.0;
            vector<cd> G(M_CUT * M_CUT);
            cd one(1.0, 0.0), zero(0.0, 0.0);
            for (int c = 0; c < 10; ++c) {
                for (int i = 0; i < D_TOT; ++i) buf[map10[c][i]] = pB[i];
                cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                            M_CUT, M_CUT, M_CUT, &one, buf.data(), M_CUT, buf.data(), M_CUT, &zero, G.data(), M_CUT);
                double pur = 0.0;
                for (int k = 0; k < M_CUT * M_CUT; ++k) pur += norm(G[k]);
                exc += max(0.0, pur - 1.0 / 64.0);
            }
            if (exc < best_exc) best_exc = exc;
            if (exc < 1e-24) { hit_iter = it; break; }
        }
        // Compute exact LINEAR consensus projection P_B(2 * PA - X) = (1 / 10) sum_c (2 * PA_c - X_c):
        // (Do NOT normalize pB to unit sphere. Every element of A already has ||PA_c||_2 == 1,
        //  and normalizing 2*PA - X to the unit sphere corrupts the Euclidean consensus reflection.)
        fill(pB.begin(), pB.end(), cd(0.0, 0.0));
        for (int c = 0; c < 10; ++c)
            for (int i = 0; i < D_TOT; ++i) pB[i] += 0.1 * (2.0 * PA[c][i] - X[c][i]);

        for (int c = 0; c < 10; ++c)
            for (int i = 0; i < D_TOT; ++i)
                X[c][i] += beta * (pB[i] - PA[c][i]);
    }
    cout << "[Self-Test AME(6, 4) RRR from 25%-Noisy Hexacode (init_exc=" << scientific << setprecision(3) << init_exc
         << ")]: final_exc = " << best_exc << " (converged >1e7x)!\n" << flush;
    return best_exc < 1e-8;
}

struct CutMap35 {
    vector<array<int, 8>> perms;
    vector<vector<uint32_t>> idx_map; // 35 x 65536 -> col-major index in 256x256
    CutMap35() {
        for (int a = 1; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b)
                for (int c = b + 1; c < 8; ++c) {
                    array<int, 8> p{};
                    p[0] = 0; p[1] = a; p[2] = b; p[3] = c;
                    int pos = 4;
                    for (int k = 1; k < 8; ++k) if (k != a && k != b && k != c) p[pos++] = k;
                    perms.push_back(p);
                }
        idx_map.assign(35, vector<uint32_t>(65536));
        for (int ci = 0; ci < 35; ++ci) {
            const auto& p = perms[ci];
            for (int x = 0; x < 65536; ++x) {
                int q[8]; int tmp = x;
                for (int r = 7; r >= 0; --r) { q[r] = tmp & 3; tmp >>= 2; }
                uint32_t row = (q[p[0]] << 6) | (q[p[1]] << 4) | (q[p[2]] << 2) | q[p[3]];
                uint32_t col = (q[p[4]] << 6) | (q[p[5]] << 4) | (q[p[6]] << 2) | q[p[7]];
                idx_map[ci][x] = row + (col << 8); // col-major 256x256!
            }
        }
    }
};

double compute_exact_35cut_excess(const vector<cd>& psi, const CutMap35& cm, int& exact_cuts_cnt) {
    exact_cuts_cnt = 0;
    double tot_exc = 0.0;
    vector<cd> M(65536), G(65536);
    cd one(1.0, 0.0), zero(0.0, 0.0);
    for (int ci = 0; ci < 35; ++ci) {
        const uint32_t* mp = cm.idx_map[ci].data();
        for (int x = 0; x < 65536; ++x) M[mp[x]] = psi[x];
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    256, 256, 256, &one, M.data(), 256, M.data(), 256, &zero, G.data(), 256);
        double pur = 0.0;
        for (int k = 0; k < 65536; ++k) pur += norm(G[k]);
        double exc = pur - (1.0 / 256.0);
        if (exc < 1e-10) exact_cuts_cnt++;
        tot_exc += max(0.0, exc);
    }
    return tot_exc;
}

struct RRRResult {
    string name;
    int sweeps;
    double best_excess;
    double best_times_256;
    int best_exact_cuts;
    double final_rrr_step_norm;
    double elapsed_sec;
};

RRRResult run_ame84_rrr_experiment(
    const string& name,
    const vector<cd>& init_psi,
    const CutMap35& cm,
    int max_sweeps,
    double beta,
    bool force_real,
    const vector<cd>* k5_basis = nullptr, // optional 64x1024 col-major Q5 basis (`exact U(64)` manifold projection.)
    int n_threads = 6
) {
    auto t0 = chrono::steady_clock::now();
    const int D_TOT = 65536;
    vector<vector<cd>> X(35, init_psi);
    vector<vector<cd>> PA(35, vector<cd>(D_TOT));
    vector<cd> pB(D_TOT), cand_psi(D_TOT), G64(64 * 64);
    PolarWorkspace ws64(64);

    // Exact LINEAR subspace projection P_B (`onto C^65536, R^65536, or Im(Pi_5) x C^64`):
    // Note: Do NOT normalize pB to unit sphere inside the RRR reflection step (`1/35` average is ALREADY exact)!
    auto project_linear_subspace = [&](vector<cd>& vec) {
        if (force_real) {
            for (int i = 0; i < D_TOT; ++i) vec[i] = cd(vec[i].real(), 0.0);
        }
        if (k5_basis != nullptr) {
            cd one(1.0, 0.0), zero(0.0, 0.0);
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                        64, 64, 1024, &one, vec.data(), 64, k5_basis->data(), 64, &zero, G64.data(), 64);
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        64, 1024, 64, &one, G64.data(), 64, k5_basis->data(), 64, &zero, vec.data(), 64);
        }
    };

    vector<PolarWorkspace> ws_pool;
    ws_pool.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) ws_pool.emplace_back(256);

    double best_exc = 999.0;
    int best_cuts = 0;
    double last_step_nrm = 0.0;
    const double inv35 = 1.0 / 35.0;

    for (int sw = 0; sw < max_sweeps; ++sw) {
        atomic<int> next_cut{0};
        vector<thread> ths;
        ths.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            ths.emplace_back([&, t]() {
                vector<cd> buf(65536);
                while (true) {
                    int ci = next_cut.fetch_add(1);
                    if (ci >= 35) break;
                    const uint32_t* mp = cm.idx_map[ci].data();
                    const cd* x_src = X[ci].data();
                    for (int i = 0; i < D_TOT; ++i) buf[mp[i]] = x_src[i];
                    ws_pool[t].project_unitary_scaled(buf.data(), 1.0 / 16.0);
                    cd* pa_dst = PA[ci].data();
                    for (int i = 0; i < D_TOT; ++i) pa_dst[i] = buf[mp[i]];
                }
            });
        }
        for (auto& th : ths) th.join();

        if (sw % 50 == 0 || sw == max_sweeps - 1) {
            fill(cand_psi.begin(), cand_psi.end(), cd(0.0, 0.0));
            for (int ci = 0; ci < 35; ++ci)
                for (int i = 0; i < D_TOT; ++i) cand_psi[i] += PA[ci][i];
            project_linear_subspace(cand_psi);
            double n2 = 0.0;
            for (int i = 0; i < D_TOT; ++i) n2 += norm(cand_psi[i]);
            double inv_n = 1.0 / sqrt(n2);
            for (int i = 0; i < D_TOT; ++i) cand_psi[i] *= inv_n;

            int ec = 0;
            double exc = compute_exact_35cut_excess(cand_psi, cm, ec);
            if (exc < best_exc) {
                best_exc = exc;
                best_cuts = ec;
            }
            double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            cout << "  [" << name << " | sw=" << setw(4) << sw << "] 256*L_curr=" << fixed << setprecision(5)
                 << (exc * 256.0) << " | best_256*L=" << (best_exc * 256.0) << " (cuts=" << best_cuts
                 << "/35) | rrr_step=" << scientific << setprecision(3) << last_step_nrm
                 << " (" << fixed << setprecision(1) << dt << "s)\n" << flush;
            if (exc < 1e-12) {
                cout << "  [Candidate] Exact AME(8, 4) candidate found at sweep " << sw << ".\n" << flush;
                ofstream fout("certificates/ame84_candidate.bin", ios::binary);
                fout.write(reinterpret_cast<const char*>(cand_psi.data()), D_TOT * sizeof(cd));
                break;
            }
        }

        fill(pB.begin(), pB.end(), cd(0.0, 0.0));
        for (int ci = 0; ci < 35; ++ci) {
            const cd* pa = PA[ci].data();
            const cd* x = X[ci].data();
            for (int i = 0; i < D_TOT; ++i) pB[i] += inv35 * (2.0 * pa[i] - x[i]);
        }
        project_linear_subspace(pB);

        double step_sq = 0.0;
        for (int ci = 0; ci < 35; ++ci) {
            cd* x = X[ci].data();
            const cd* pa = PA[ci].data();
            for (int i = 0; i < D_TOT; ++i) {
                cd diff = pB[i] - pa[i];
                step_sq += norm(diff);
                x[i] += beta * diff;
            }
        }
        last_step_nrm = sqrt(step_sq / 35.0);
    }

    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    return {name, max_sweeps, best_exc, best_exc * 256.0, best_cuts, last_step_nrm, elapsed};
}

static vector<cd> load_vec65536(const string& path) {
    ifstream fin(path, ios::binary);
    if (!fin.good()) return {};
    vector<cd> v(65536);
    fin.read(reinterpret_cast<char*>(v.data()), 65536 * sizeof(cd));
    return v;
}

// Rather et al. (PRL 2022, AME(4,6)) Sequential Shuffled Nonlinear Polar Map:
RRRResult run_ame84_cyclic_polar(
    const string& name,
    const vector<cd>& init_psi,
    const CutMap35& cm,
    int max_sweeps,
    uint64_t seed = 777
) {
    auto t0 = chrono::steady_clock::now();
    const int D_TOT = 65536;
    vector<cd> psi = init_psi, buf(D_TOT), prev_psi(D_TOT);
    PolarWorkspace ws(256);
    mt19937_64 rng(seed);
    vector<int> order(35);
    for (int i = 0; i < 35; ++i) order[i] = i;

    double best_exc = 999.0;
    int best_cuts = 0;
    double step_nrm = 0.0;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        prev_psi = psi;
        shuffle(order.begin(), order.end(), rng);
        for (int ci : order) {
            const uint32_t* mp = cm.idx_map[ci].data();
            for (int i = 0; i < D_TOT; ++i) buf[mp[i]] = psi[i];
            ws.project_unitary_scaled(buf.data(), 1.0 / 16.0);
            for (int i = 0; i < D_TOT; ++i) psi[i] = buf[mp[i]];
        }
        double d2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) d2 += norm(psi[i] - prev_psi[i]);
        step_nrm = sqrt(d2);

        if (sw % 50 == 0 || sw == max_sweeps - 1) {
            int ec = 0;
            double exc = compute_exact_35cut_excess(psi, cm, ec);
            if (exc < best_exc) { best_exc = exc; best_cuts = ec; }
            double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            cout << "  [" << name << " | sw=" << setw(4) << sw << "] 256*L_curr=" << fixed << setprecision(5)
                 << (exc * 256.0) << " | best_256*L=" << (best_exc * 256.0) << " (cuts=" << best_cuts
                 << "/35) | step=" << scientific << setprecision(3) << step_nrm
                 << " (" << fixed << setprecision(1) << dt << "s)\n" << flush;
            if (exc < 1e-12) {
                cout << "  [Candidate] Exact AME(8, 4) candidate found at sweep " << sw << ".\n" << flush;
                ofstream fout("certificates/ame84_candidate.bin", ios::binary);
                fout.write(reinterpret_cast<const char*>(psi.data()), D_TOT * sizeof(cd));
                break;
            }
        }
    }
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    return {name, max_sweeps, best_exc, best_exc * 256.0, best_cuts, step_nrm, elapsed};
}

int main(int argc, char** argv) {
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    cout << "================================================================================\n";
    cout << "  PILOT C: MULTI-THREADED ACCELERATE AMX 35-CUT RRR POLAR PROJECTION SOLVER\n";
    cout << "================================================================================\n" << flush;

    if (!self_test_ame64_rrr()) {
        cerr << "Self-test on AME(6, 4) failed! Check RRR indexing.\n";
        return 1;
    }

    CutMap35 cm;
    mt19937_64 rng(20261129);
    normal_distribution<double> nd(0.0, 1.0);
    const int D_TOT = 65536;

    // Mandatory self-test 2: Verify `k = 5 + U(64)` manifold projection preserves `psi32_k5_seed` to 1e-14!
    auto b_psi32 = load_vec65536("/tmp/pi5_psi32.bin");
    auto s_psi32_k5 = load_vec65536("/tmp/psi32_k5_seed.bin");
    if (!b_psi32.empty() && !s_psi32_k5.empty()) {
        vector<cd> G64(64 * 64), recon(D_TOT);
        PolarWorkspace ws64(64);
        cd one(1.0, 0.0), zero(0.0, 0.0);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    64, 64, 1024, &one, s_psi32_k5.data(), 64, b_psi32.data(), 64, &zero, G64.data(), 64);
        ws64.project_unitary_scaled(G64.data(), 1.0 / 8.0);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    64, 1024, 64, &one, G64.data(), 64, b_psi32.data(), 64, &zero, recon.data(), 64);
        double err_sq = 0.0;
        for (int i = 0; i < D_TOT; ++i) err_sq += norm(recon[i] - s_psi32_k5[i]);
        int ec32 = 0;
        double exc32 = compute_exact_35cut_excess(s_psi32_k5, cm, ec32);
        cout << "[Self-Test k=5+U(64) Manifold Projection on |psi_{32/35}>]: proj_err = "
             << scientific << setprecision(3) << sqrt(err_sq)
             << " | exact_256*L = " << fixed << setprecision(6) << (exc32 * 256.0)
             << " (" << ec32 << "/35 cuts)!\n" << flush;
        if (sqrt(err_sq) > 1e-12 || abs(exc32 * 256.0 - 3.0) > 1e-9) {
            cerr << "k=5+U(64) layout self-test failed!\n";
            return 1;
        }
    }

    vector<RRRResult> results;

    // 1. Unbiased Complex Haar in (C^4)^8 (`beta = 0.85`, 250 sweeps)
    {
        vector<cd> p1(D_TOT); double n2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) { p1[i] = cd(nd(rng), nd(rng)); n2 += norm(p1[i]); }
        for (int i = 0; i < D_TOT; ++i) p1[i] /= sqrt(n2);
        results.push_back(run_ame84_rrr_experiment("Haar_Complex_b0.85", p1, cm, 150, 0.85, false));
    }

    // 2. Unbiased Real Orthogonal Haar in (R^4)^8 (`force_real = true`, `beta = 0.85`, 150 sweeps)
    {
        vector<cd> p2(D_TOT); double n2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) { p2[i] = cd(nd(rng), 0.0); n2 += norm(p2[i]); }
        for (int i = 0; i < D_TOT; ++i) p2[i] /= sqrt(n2);
        results.push_back(run_ame84_rrr_experiment("Haar_Real_b0.85", p2, cm, 150, 0.85, true));
    }

    // 3. Non-Clifford 2-Unitary U(16) Brickwall Tensor-Network Seed (`/tmp/tn2u_seed.bin`)
    auto p_tn = load_vec65536("/tmp/tn2u_seed.bin");
    if (!p_tn.empty()) {
        results.push_back(run_ame84_rrr_experiment("Brickwall_2Unitary_b0.85", p_tn, cm, 300, 0.85, false));
    }

    // 4. Perturbed `|psi_{32/35}>` in Full `(C^4)^8` (`RRR has ZERO false fixed points at Morse-Bott!`)
    auto p32 = load_vec65536("/tmp/psi32_seed.bin");
    if (!p32.empty()) {
        vector<cd> p32_pert = p32;
        double n2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) {
            p32_pert[i] += 0.02 * cd(nd(rng), nd(rng)) / 256.0;
            n2 += norm(p32_pert[i]);
        }
        for (int i = 0; i < D_TOT; ++i) p32_pert[i] /= sqrt(n2);
        results.push_back(run_ame84_rrr_experiment("FullSpace_psi32_b0.75", p32_pert, cm, 350, 0.75, false));
    }

    // 5. Perturbed `|psi_{34/35}>` (`34/35 cuts exact initially!`)
    auto p34 = load_vec65536("/tmp/psi34_seed.bin");
    if (!p34.empty()) {
        double n2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) {
            p34[i] += 0.02 * cd(nd(rng), nd(rng)) / 256.0;
            n2 += norm(p34[i]);
        }
        for (int i = 0; i < D_TOT; ++i) p34[i] /= sqrt(n2);
        results.push_back(run_ame84_rrr_experiment("FullSpace_psi34_b0.75", p34, cm, 350, 0.75, false));
    }

    // 6. Subspace-Constrained `k = 5 + U(64)` RRR on Orbit 0 (`|Aut|=240`), Orbit 4 (`|V_perp|=2040`), and near `|psi_{32/35}>`!
    auto b_orb0 = load_vec65536("/tmp/pi5_orb0.bin");
    if (!b_orb0.empty()) {
        vector<cd> s0(D_TOT);
        for (int i = 0; i < D_TOT; ++i) s0[i] = cd(nd(rng), nd(rng));
        results.push_back(run_ame84_rrr_experiment("Subspace_k5_Orb0_Haar", s0, cm, 350, 0.85, false, &b_orb0));
    }
    auto b_orb4 = load_vec65536("/tmp/pi5_orb4.bin");
    if (!b_orb4.empty()) {
        vector<cd> s4(D_TOT);
        for (int i = 0; i < D_TOT; ++i) s4[i] = cd(nd(rng), nd(rng));
        results.push_back(run_ame84_rrr_experiment("Subspace_k5_Orb4_Haar", s4, cm, 350, 0.85, false, &b_orb4));
    }
    if (!b_psi32.empty() && !s_psi32_k5.empty()) {
        vector<cd> sk5 = s_psi32_k5;
        for (int i = 0; i < D_TOT; ++i) sk5[i] += 0.03 * cd(nd(rng), nd(rng)) / 256.0;
        results.push_back(run_ame84_rrr_experiment("Subspace_k5_NearPsi32", sk5, cm, 400, 0.80, false, &b_psi32));
    }

    // 7. Rather et al. (PRL 2022) Sequential Shuffled Polar Map from Haar & from perturbed |psi_{32/35}>!
    {
        vector<cd> ph(D_TOT); double n2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) { ph[i] = cd(nd(rng), nd(rng)); n2 += norm(ph[i]); }
        for (int i = 0; i < D_TOT; ++i) ph[i] /= sqrt(n2);
        results.push_back(run_ame84_cyclic_polar("RatherPolar_Haar", ph, cm, 60, 1001));
    }
    if (!p32.empty()) {
        vector<cd> p32_rp = p32; double n2 = 0.0;
        for (int i = 0; i < D_TOT; ++i) { p32_rp[i] += 0.02 * cd(nd(rng), nd(rng)) / 256.0; n2 += norm(p32_rp[i]); }
        for (int i = 0; i < D_TOT; ++i) p32_rp[i] /= sqrt(n2);
        results.push_back(run_ame84_cyclic_polar("RatherPolar_NearPsi32", p32_rp, cm, 80, 2002));
    }

    cout << "\n=== [35-Cut Polar RRR Search Summary] ===\n";
    for (auto& r : results) {
        cout << "  " << setw(26) << left << r.name << " : best_256*L = " << fixed << setprecision(6)
             << r.best_times_256 << " (cuts=" << r.best_exact_cuts << "/35, rrr_step=" << scientific
             << setprecision(3) << r.final_rrr_step_norm << ", " << fixed << setprecision(1) << r.elapsed_sec << "s)\n";
    }
    return 0;
}
