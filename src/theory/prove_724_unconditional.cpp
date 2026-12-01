#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cassert>
#include <chrono>
#include <set>
#include <map>

static inline int symp4(int u, int v) {
    int v_sw = ((uint32_t)(v & 0x5) << 1) | ((uint32_t)(v & 0xA) >> 1);
    return __builtin_popcount(u & v_sw) & 1;
}

static inline int symp20(int u, int v) {
    int v_sw = ((uint32_t)(v & 0x55555) << 1) | ((uint32_t)(v & 0xAAAAA) >> 1);
    return __builtin_popcount(u & v_sw) & 1;
}

static inline int wt5_20(int u) {
    return ((u & 15) != 0) + (((u >> 4) & 15) != 0) + (((u >> 8) & 15) != 0)
         + (((u >> 12) & 15) != 0) + (((u >> 16) & 15) != 0);
}

static std::array<int, 10> fast_basis_10(const std::array<int, 32>& c5) {
    int b5[5], bc = 0;
    int span32[32] = {0};
    for (int x : c5) {
        bool in_sp = false;
        for (int m = 0; m < (1 << bc); ++m) if (span32[m] == x) { in_sp = true; break; }
        if (!in_sp) {
            int cur_sz = 1 << bc;
            for (int m = 0; m < cur_sz; ++m) span32[cur_sz + m] = span32[m] ^ x;
            b5[bc++] = x;
        }
    }
    assert(bc == 5);
    int h_rows[5];
    for (int r = 0; r < 5; ++r) {
        uint32_t v = b5[r];
        h_rows[r] = (int)(((v & 0x55555u) << 1) | ((v & 0xAAAAA) >> 1));
    }
    int piv_col[5];
    uint32_t is_piv = 0;
    for (int r = 0; r < 5; ++r) {
        int pc = -1;
        for (int c = 0; c < 20; ++c) {
            if (!((is_piv >> c) & 1)) {
                int pr = -1;
                for (int rr = r; rr < 5; ++rr) if ((h_rows[rr] >> c) & 1) { pr = rr; break; }
                if (pr != -1) { std::swap(h_rows[r], h_rows[pr]); pc = c; break; }
            }
        }
        assert(pc != -1);
        piv_col[r] = pc;
        is_piv |= (1u << pc);
        for (int rr = 0; rr < 5; ++rr) if (rr != r && ((h_rows[rr] >> pc) & 1)) h_rows[rr] ^= h_rows[r];
    }
    int null15[15], ni = 0;
    for (int fc = 0; fc < 20; ++fc) {
        if ((is_piv >> fc) & 1) continue;
        int vec = (1 << fc);
        for (int r = 0; r < 5; ++r) if ((h_rows[r] >> fc) & 1) vec |= (1 << piv_col[r]);
        null15[ni++] = vec;
    }
    int rref[15] = {0}, rk = 0;
    auto try_insert = [&](int v) -> bool {
        int x = v;
        for (int i = 0; i < rk; ++i) {
            int msb = 31 - __builtin_clz(rref[i]);
            if ((x >> msb) & 1) x ^= rref[i];
        }
        if (x == 0) return false;
        rref[rk++] = x;
        for (int i = rk - 1; i > 0; --i) if (rref[i] > rref[i - 1]) std::swap(rref[i], rref[i - 1]);
        return true;
    };
    for (int r = 0; r < 5; ++r) assert(try_insert(b5[r]));
    std::array<int, 10> out10{};
    int oi = 0;
    for (int i = 0; i < 15; ++i) if (try_insert(null15[i])) out10[oi++] = null15[i];
    assert(oi == 10);
    return out10;
}

// Compute missed S_14 syndromes (dim B_3(|phi_0>)^perp) for a 14-generator [[7, 0, 4]]_4 code.
static int count_missed_s14_cosets(const uint32_t gens14[14]) {
    uint32_t g_sw[14];
    for (int b = 0; b < 14; ++b) {
        uint32_t g = gens14[b];
        g_sw[b] = ((g & 0x5555555u) << 1) | ((g & 0xAAAAAAAu) >> 1);
    }
    int syn1[7][16] = {{0}};
    for (int s = 0; s < 7; ++s) {
        for (int v = 1; v < 16; ++v) {
            uint32_t u28 = (uint32_t)v << (4 * s);
            int sd = 0;
            for (int b = 0; b < 14; ++b) {
                if (__builtin_popcount(u28 & g_sw[b]) & 1) sd |= (1 << b);
            }
            syn1[s][v] = sd;
        }
    }
    uint64_t hit[256] = {0}; // 256 * 64 = 16,384 bits.
    hit[0] |= 1ULL;
    int total_hit = 1;
    // Weight 1:
    for (int s = 0; s < 7; ++s)
        for (int v = 1; v < 16; ++v) {
            int sd = syn1[s][v];
            uint64_t bit = 1ULL << (sd & 63);
            if (!(hit[sd >> 6] & bit)) { hit[sd >> 6] |= bit; total_hit++; }
        }
    // Weight 2:
    for (int s1 = 0; s1 < 7; ++s1)
      for (int s2 = s1 + 1; s2 < 7; ++s2)
        for (int v1 = 1; v1 < 16; ++v1) {
            int a = syn1[s1][v1];
            for (int v2 = 1; v2 < 16; ++v2) {
                int sd = a ^ syn1[s2][v2];
                uint64_t bit = 1ULL << (sd & 63);
                if (!(hit[sd >> 6] & bit)) { hit[sd >> 6] |= bit; total_hit++; }
            }
        }
    // Weight 3 (early-exit the instant total_hit == 16383, since 1 coset in D_15 \ S_14 is guaranteed missed.):
    for (int s1 = 0; s1 < 7; ++s1)
      for (int s2 = s1 + 1; s2 < 7; ++s2)
        for (int s3 = s2 + 1; s3 < 7; ++s3) {
          for (int v1 = 1; v1 < 16; ++v1) {
              int a = syn1[s1][v1];
              for (int v2 = 1; v2 < 16; ++v2) {
                  int ab = a ^ syn1[s2][v2];
                  for (int v3 = 1; v3 < 16; ++v3) {
                      int sd = ab ^ syn1[s3][v3];
                      uint64_t bit = 1ULL << (sd & 63);
                      if (!(hit[sd >> 6] & bit)) {
                          hit[sd >> 6] |= bit;
                          if (++total_hit == 16383) return 1;
                      }
                  }
              }
          }
        }
    return 16384 - total_hit;
}

int main() {
    std::cout << std::unitbuf;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<std::array<int, 16>> sp4_all;
    std::set<std::array<int, 16>> sp4_set;
    for (int im1 = 1; im1 < 16; ++im1)
      for (int im2 = 1; im2 < 16; ++im2) {
          if (symp4(im1, im2) != 1) continue;
          for (int im4 = 1; im4 < 16; ++im4) {
              if (symp4(im1, im4) != 0 || symp4(im2, im4) != 0) continue;
              for (int im8 = 1; im8 < 16; ++im8) {
                  if (symp4(im1, im8) != 0 || symp4(im2, im8) != 0 || symp4(im4, im8) != 1) continue;
                  std::array<int, 16> tbl{};
                  for (int x = 0; x < 16; ++x)
                      tbl[x] = ((x & 1) ? im1 : 0) ^ ((x & 2) ? im2 : 0) ^ ((x & 4) ? im4 : 0) ^ ((x & 8) ? im8 : 0);
                  sp4_all.push_back(tbl);
                  sp4_set.insert(tbl);
              }
          }
      }

    const int z0 = (1 << 4) | (1 << 8) | (1 << 12) | (1 << 16);
    std::vector<int> z1_reps = {
        1 | (4 << 8) | (4 << 12) | (4 << 16),
        1 | (2 << 8) | (2 << 12) | (4 << 16),
        1 | (1 << 8) | (4 << 12) | (4 << 16),
        1 | (1 << 8) | (2 << 12) | (2 << 16),
    };

    std::vector<int8_t> wt20(1 << 20);
    for (int u = 0; u < (1 << 20); ++u) wt20[u] = wt5_20(u);

    std::vector<int> Z_site_raw[5];
    for (int r = 2; r <= 4; ++r)
        for (int u = 1; u < (1 << 20); ++u)
            if (((u >> (4 * r)) & 15) == 0 && wt20[u] == 4 && symp20(u, z0) == 0 && wt20[u ^ z0] >= 4)
                Z_site_raw[r].push_back(u);

    std::set<std::array<int, 32>> raw_c5_set;
    auto record_c5 = [&](const int B[5]) {
        for (int i = 0; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j)
                if (symp20(B[i], B[j]) != 0) return;
        std::array<int, 32> sp{};
        int w4 = 0, w5 = 0;
        uint16_t site_hit[5] = {0, 0, 0, 0, 0};
        for (int m = 1; m < 32; ++m) {
            int x = 0;
            for (int i = 0; i < 5; ++i) if (m & (1 << i)) x ^= B[i];
            if (x == 0) return;
            int w = wt20[x];
            if (w < 4) return;
            if (w == 4) w4++; else w5++;
            for (int r = 0; r < 5; ++r) site_hit[r] |= (1 << ((x >> (4 * r)) & 15));
            sp[m] = x;
        }
        if (w4 != 5 || w5 != 26) return;
        for (int r = 0; r < 5; ++r) if (site_hit[r] != 0xFFFF) return;
        std::sort(sp.begin(), sp.end());
        raw_c5_set.insert(sp);
    };

    auto quotient_by_basis_stab = [&](const std::vector<int>& cands, const int B[5], int dim) -> std::vector<int> {
        if (cands.size() <= 1) return cands;
        std::vector<int> stab_idx[5];
        for (int s = 0; s < 5; ++s)
            for (int gi = 0; gi < 720; ++gi) {
                const auto& tbl = sp4_all[gi];
                bool ok = true;
                for (int i = 0; i < dim; ++i) if (tbl[(B[i] >> (4 * s)) & 15] != ((B[i] >> (4 * s)) & 15)) { ok = false; break; }
                if (ok) stab_idx[s].push_back(gi);
            }
        int min_site[5][16];
        for (int s = 0; s < 5; ++s)
            for (int v = 0; v < 16; ++v) {
                int bv = 16;
                for (int gi : stab_idx[s]) bv = std::min(bv, sp4_all[gi][v]);
                min_site[s][v] = bv;
            }
        std::vector<int> reps;
        std::set<int> seen;
        for (int u : cands) {
            int can = min_site[0][u & 15] | (min_site[1][(u >> 4) & 15] << 4)
                    | (min_site[2][(u >> 8) & 15] << 8) | (min_site[3][(u >> 12) & 15] << 12)
                    | (min_site[4][(u >> 16) & 15] << 16);
            if (seen.insert(can).second) reps.push_back(u);
        }
        return reps;
    };

    for (size_t z1_idx = 0; z1_idx < z1_reps.size(); ++z1_idx) {
        int z1 = z1_reps[z1_idx], z01 = z0 ^ z1;
        std::vector<int> Z_compat[5];
        for (int r = 2; r <= 4; ++r)
            for (int u : Z_site_raw[r])
                if (symp20(u, z1) == 0 && wt20[u ^ z1] >= 4 && wt20[u ^ z01] >= 4) Z_compat[r].push_back(u);

        std::vector<int> pool_x0[9];
        for (int tx0 : {2, 4, 8})
            for (int y = 0; y < 65536; ++y) {
                if ((y >> 4) & 1) continue;
                int cand = tx0 | (y << 4);
                if (symp20(cand, z0) == 0 && symp20(cand, z1) == 0
                    && wt20[cand] >= 4 && wt20[cand ^ z0] >= 4 && wt20[cand ^ z1] >= 4 && wt20[cand ^ z01] >= 4)
                    pool_x0[tx0].push_back(cand);
            }
        int B[5] = {z0, z1, 0, 0, 0};

        auto complete_c5 = [&](auto& self_c, int dim) -> void {
            if (dim == 5) { record_c5(B); return; }
            uint16_t s0_seen = 0;
            int span_cur[16], nsp = 1 << dim;
            for (int m = 0; m < nsp; ++m) {
                int x = 0;
                for (int i = 0; i < dim; ++i) if (m & (1 << i)) x ^= B[i];
                span_cur[m] = x;
                s0_seen |= (1 << (x & 15));
            }
            int target_x0 = 0;
            for (int t : {2, 4, 8}) if (!(s0_seen & (1 << t))) { target_x0 = t; break; }
            std::vector<int> valid_cands;
            for (int cand : pool_x0[target_x0]) {
                bool ok = true;
                for (int i = 2; i < dim; ++i) if (symp20(cand, B[i]) != 0) { ok = false; break; }
                if (!ok) continue;
                for (int m = 4; m < nsp; ++m) if (wt20[cand ^ span_cur[m]] < 4) { ok = false; break; }
                if (ok) valid_cands.push_back(cand);
            }
            for (int cand : quotient_by_basis_stab(valid_cands, B, dim)) { B[dim] = cand; self_c(self_c, dim + 1); }
        };

        auto dfs_z = [&](auto& self, int r, int dim) -> void {
            if (r == 5) { complete_c5(complete_c5, dim); return; }
            int nsp = 1 << dim, span_cur[32], hit_r = 0;
            for (int m = 0; m < nsp; ++m) {
                int x = 0;
                for (int i = 0; i < dim; ++i) if (m & (1 << i)) x ^= B[i];
                span_cur[m] = x;
                if (m > 0 && ((x >> (4 * r)) & 15) == 0 && wt20[x] == 4) hit_r++;
            }
            if (hit_r > 1) return;
            if (hit_r == 1) { self(self, r + 1, dim); return; }
            if (dim == 5) return;
            std::vector<int> valid_cands;
            for (int cand : Z_compat[r]) {
                bool ok = true;
                for (int i = 2; i < dim; ++i) if (symp20(cand, B[i]) != 0) { ok = false; break; }
                if (!ok) continue;
                for (int m = 4; m < nsp; ++m) if (wt20[cand ^ span_cur[m]] < 4) { ok = false; break; }
                if (ok) valid_cands.push_back(cand);
            }
            for (int cand : quotient_by_basis_stab(valid_cands, B, dim)) { B[dim] = cand; self(self, r + 1, dim + 1); }
        };
        dfs_z(dfs_z, 2, 2);
    }

    std::vector<std::array<int, 32>> c5_list(raw_c5_set.begin(), raw_c5_set.end());
    std::vector<std::array<int, 10>> all_b10(c5_list.size());
    std::map<std::vector<uint32_t>, std::vector<int>> buckets;
    for (size_t i = 0; i < c5_list.size(); ++i) {
        all_b10[i] = fast_basis_10(c5_list[i]);
        int c10[1024]; c10[0] = 0;
        for (int b = 0; b < 10; ++b) {
            int step = 1 << b, bv = all_b10[i][b];
            for (int j = 0; j < step; ++j) c10[step + j] = c10[j] ^ bv;
        }
        std::vector<uint32_t> sig(1023);
        const auto& c5 = c5_list[i];
        for (int x = 1; x < 1024; ++x) {
            int u = c10[x], c2 = 0, c3 = 0, c4 = 0;
            for (int c : c5) {
                int w = wt20[u ^ c];
                if (w == 2) c2++; else if (w == 3) c3++; else if (w == 4) c4++;
            }
            sig[x - 1] = (uint32_t)((c2 << 12) | (c3 << 6) | c4);
        }
        std::sort(sig.begin(), sig.end());
        buckets[sig].push_back((int)i);
    }

    auto get_z5 = [&](const std::array<int, 32>& sp) {
        std::array<int, 5> zs{};
        for (int x : sp) if (x != 0 && wt20[x] == 4) for (int r = 0; r < 5; ++r) if (((x >> (4 * r)) & 15) == 0) zs[r] = x;
        return zs;
    };
    std::array<int, 5> perm5 = {0, 1, 2, 3, 4};
    std::vector<std::array<int, 5>> all_perms5;
    do { all_perms5.push_back(perm5); } while (std::next_permutation(perm5.begin(), perm5.end()));

    // Also build full Aut(C_5) <= S_5 x Sp(4,2)^5 for a single C_5 so we quotient W_2 by Aut(C_5).
    struct Sym5 {
        std::array<int, 5> pi;
        std::array<int, 5> g; // indices in sp4_all
    };
    auto get_aut_c5 = [&](const std::array<int, 32>& A) -> std::vector<Sym5> {
        std::vector<Sym5> auts;
        auto zA = get_z5(A);
        int A_lift[16];
        for (int x : A) A_lift[x & 15] = x;
        for (const auto& pi : all_perms5) {
            int p0 = pi[0];
            std::vector<int> cand_g0;
            for (int gi = 0; gi < 720; ++gi) {
                const auto& tbl = sp4_all[gi];
                bool ok = true;
                for (int s = 1; s < 5; ++s) if (tbl[(zA[pi[s]] >> (4 * p0)) & 15] != (zA[s] & 15)) { ok = false; break; }
                if (ok) cand_g0.push_back(gi);
            }
            if (cand_g0.empty()) continue;
            int A_basis[4];
            for (int b = 0; b < 4; ++b) {
                int target = 1 << b;
                for (int x : A) if (((x >> (4 * p0)) & 15) == target) { A_basis[b] = x; break; }
            }
            for (int g0 : cand_g0) {
                const auto& tbl0 = sp4_all[g0];
                for (int mask4 = 0; mask4 < 16; ++mask4) {
                    int dst_basis[4];
                    for (int b = 0; b < 4; ++b) dst_basis[b] = A_lift[tbl0[1 << b]] ^ (((mask4 >> b) & 1) ? zA[0] : 0);
                    std::array<int, 5> gs{}; gs[0] = g0;
                    bool all_r_sp4 = true;
                    for (int r = 1; r < 5; ++r) {
                        int pr = pi[r];
                        int src5[5] = {(zA[p0]>>(4*pr))&15, (A_basis[0]>>(4*pr))&15, (A_basis[1]>>(4*pr))&15, (A_basis[2]>>(4*pr))&15, (A_basis[3]>>(4*pr))&15};
                        int dst5[5] = {(zA[0]>>(4*r))&15, (dst_basis[0]>>(4*r))&15, (dst_basis[1]>>(4*r))&15, (dst_basis[2]>>(4*r))&15, (dst_basis[3]>>(4*r))&15};
                        std::array<int, 16> gr{}; std::array<int8_t, 16> def{}; def[0] = 1; gr[0] = 0;
                        bool consistent = true;
                        for (int m = 1; m < 32; ++m) {
                            int sv = 0, dv = 0;
                            for (int k = 0; k < 5; ++k) if (m & (1 << k)) { sv ^= src5[k]; dv ^= dst5[k]; }
                            if (def[sv]) { if (gr[sv] != dv) { consistent = false; break; } }
                            else { def[sv] = 1; gr[sv] = dv; }
                        }
                        if (!consistent) { all_r_sp4 = false; break; }
                        auto it = std::lower_bound(sp4_all.begin(), sp4_all.end(), gr); // sp4_all is sorted.
                        if (it == sp4_all.end() || *it != gr) { all_r_sp4 = false; break; }
                        gs[r] = (int)(it - sp4_all.begin());
                    }
                    if (all_r_sp4) auts.push_back({pi, gs});
                }
            }
        }
        return auts;
    };

    auto are_equiv_c5 = [&](int i, int j) -> bool {
        const auto& A = c5_list[i]; const auto& B = c5_list[j];
        auto zA = get_z5(A); auto zB = get_z5(B);
        int B_lift[16];
        for (int x : B) B_lift[x & 15] = x;
        for (const auto& pi : all_perms5) {
            int p0 = pi[0];
            std::vector<int> cand_g0;
            for (int gi = 0; gi < 720; ++gi) {
                const auto& tbl = sp4_all[gi];
                bool ok = true;
                for (int s = 1; s < 5; ++s) if (tbl[(zA[pi[s]] >> (4 * p0)) & 15] != (zB[s] & 15)) { ok = false; break; }
                if (ok) cand_g0.push_back(gi);
            }
            if (cand_g0.empty()) continue;
            int A_basis[4];
            for (int b = 0; b < 4; ++b) {
                int target = 1 << b;
                for (int x : A) if (((x >> (4 * p0)) & 15) == target) { A_basis[b] = x; break; }
            }
            for (int g0 : cand_g0) {
                const auto& tbl0 = sp4_all[g0];
                for (int mask4 = 0; mask4 < 16; ++mask4) {
                    int dst_basis[4];
                    for (int b = 0; b < 4; ++b) dst_basis[b] = B_lift[tbl0[1 << b]] ^ (((mask4 >> b) & 1) ? zB[0] : 0);
                    bool all_r_sp4 = true;
                    for (int r = 1; r < 5; ++r) {
                        int pr = pi[r];
                        int src5[5] = {(zA[p0]>>(4*pr))&15, (A_basis[0]>>(4*pr))&15, (A_basis[1]>>(4*pr))&15, (A_basis[2]>>(4*pr))&15, (A_basis[3]>>(4*pr))&15};
                        int dst5[5] = {(zB[0]>>(4*r))&15, (dst_basis[0]>>(4*r))&15, (dst_basis[1]>>(4*r))&15, (dst_basis[2]>>(4*r))&15, (dst_basis[3]>>(4*r))&15};
                        std::array<int, 16> gr{}; std::array<int8_t, 16> def{}; def[0] = 1; gr[0] = 0;
                        bool consistent = true;
                        for (int m = 1; m < 32; ++m) {
                            int sv = 0, dv = 0;
                            for (int k = 0; k < 5; ++k) if (m & (1 << k)) { sv ^= src5[k]; dv ^= dst5[k]; }
                            if (def[sv]) { if (gr[sv] != dv) { consistent = false; break; } }
                            else { def[sv] = 1; gr[sv] = dv; }
                        }
                        if (!consistent || sp4_set.find(gr) == sp4_set.end()) { all_r_sp4 = false; break; }
                    }
                    if (all_r_sp4) return true;
                }
            }
        }
        return false;
    };

    std::vector<int> orbit_reps_idx;
    for (const auto& kv : buckets) {
        std::vector<int> b_reps;
        for (int idx : kv.second) {
            bool eq = false;
            for (int rep : b_reps) if (are_equiv_c5(idx, rep)) { eq = true; break; }
            if (!eq) { b_reps.push_back(idx); orbit_reps_idx.push_back(idx); }
        }
    }

    auto t_can = std::chrono::high_resolution_clock::now();
    std::cout << "[Step A Orbits] " << raw_c5_set.size() << " raw -> " << orbit_reps_idx.size()
              << " exact S_5 x Sp(4,2)^5 orbits of C_5 (" << std::chrono::duration<double>(t_can - t0).count() << "s)" << std::endl;

    long long total_w2_orbits = 0;
    long long total_d13_found = 0;
    long long orbits_with_d13 = 0;
    int max_missed_s14_across_all = 0;
    std::map<int, long long> missed_hist;

    for (size_t oi = 0; oi < orbit_reps_idx.size(); ++oi) {
        int rep_i = orbit_reps_idx[oi];
        const auto& c5 = c5_list[rep_i];
        const auto& basis_10 = all_b10[rep_i];
        auto auts = get_aut_c5(c5);

        // Map every 20-bit vector in C_5^perp to its 10-bit C_10 coset index 0..1023!
        int c10[1024]; c10[0] = 0;
        for (int b = 0; b < 10; ++b) {
            int step = 1 << b, bv = basis_10[b];
            for (int j = 0; j < step; ++j) c10[step + j] = c10[j] ^ bv;
        }
        std::vector<int16_t> vec20_to_c10(1 << 20, -1);
        for (int idx10 = 0; idx10 < 1024; ++idx10) {
            int base = c10[idx10];
            for (int c : c5) vec20_to_c10[base ^ c] = (int16_t)idx10;
        }

        // Precompute action of Aut(C_5) on 0..1023!
        std::vector<std::array<uint16_t, 1024>> aut_c10(auts.size());
        for (size_t ai = 0; ai < auts.size(); ++ai) {
            const auto& sym = auts[ai];
            for (int x = 0; x < 1024; ++x) {
                int u = c10[x], img = 0;
                for (int r = 0; r < 5; ++r) {
                    int v = (u >> (4 * sym.pi[r])) & 15;
                    img |= (sp4_all[sym.g[r]][v] << (4 * r));
                }
                int mapped_idx = vec20_to_c10[img];
                assert(mapped_idx >= 0);
                aut_c10[ai][x] = (uint16_t)mapped_idx;
            }
        }

        uint8_t symp_c10[1024][1024];
        for (int i = 0; i < 1024; ++i)
            for (int j = 0; j < 1024; ++j)
                symp_c10[i][j] = (uint8_t)symp20(c10[i], c10[j]);

        uint8_t good3[1024] = {0}, good4[1024] = {0};
        std::vector<int> g4_elems;
        std::vector<int> bad3_elems;
        for (int x = 1; x < 1024; ++x) {
            int mw = 99, u = c10[x];
            for (int c : c5) { int w = wt20[u ^ c]; if (w < mw) mw = w; }
            if (mw >= 3) good3[x] = 1;
            else bad3_elems.push_back(x);
            if (mw >= 4) { good4[x] = 1; g4_elems.push_back(x); }
        }
        assert(bad3_elems.size() <= 128);
        uint64_t orth_bad0[1024] = {0}, orth_bad1[1024] = {0};
        for (int x = 1; x < 1024; ++x) {
            for (size_t bi = 0; bi < bad3_elems.size(); ++bi) {
                if (symp_c10[x][bad3_elems[bi]] == 0) {
                    if (bi < 64) orth_bad0[x] |= (1ULL << bi);
                    else orth_bad1[x] |= (1ULL << (bi - 64));
                }
            }
        }

        // Quotient W_2 = {p, q, p^q} subset good4 by Aut(C_5).
        std::set<std::array<uint16_t, 3>> seen_w2;
        std::vector<std::array<int, 3>> w2_reps;
        for (size_t ip = 0; ip < g4_elems.size(); ++ip) {
            int p = g4_elems[ip];
            for (size_t iq = ip + 1; iq < g4_elems.size(); ++iq) {
                int q = g4_elems[iq], pq = p ^ q;
                if (pq < q || symp_c10[p][q] != 1 || !good4[pq]) continue;
                std::array<uint16_t, 3> cur = {(uint16_t)p, (uint16_t)q, (uint16_t)pq};
                if (seen_w2.count(cur)) continue;
                for (const auto& mp : aut_c10) {
                    std::array<uint16_t, 3> im = {mp[p], mp[q], mp[pq]};
                    std::sort(im.begin(), im.end());
                    seen_w2.insert(im);
                }
                w2_reps.push_back({p, q, pq});
            }
        }
        total_w2_orbits += w2_reps.size();

        long long orb_d13 = 0;
        for (const auto& w2 : w2_reps) {
            int p = w2[0], q = w2[1], pq = w2[2];
            // Stabilizer of W_2 in Aut(C_5) to also quotient U_4!
            std::vector<int> w2_stab_ai;
            for (size_t ai = 0; ai < aut_c10.size(); ++ai) {
                const auto& mp = aut_c10[ai];
                if ((mp[p]==p || mp[p]==q || mp[p]==pq) && (mp[q]==p || mp[q]==q || mp[q]==pq)) w2_stab_ai.push_back((int)ai);
            }

            std::vector<int> pool8;
            uint8_t in_pool8[1024] = {0};
            for (int x = 1; x < 1024; ++x) {
                if (symp_c10[x][p] == 0 && symp_c10[x][q] == 0
                    && good3[x] && good3[x ^ p] && good3[x ^ q] && good3[x ^ pq]) {
                    pool8.push_back(x);
                    in_pool8[x] = 1;
                }
            }
            if (pool8.size() < 15) continue;

            std::set<std::array<uint16_t, 15>> seen_u4;
            // Extract 5 basis vectors of C_5 once:
            uint32_t b5_28[5];
            {
                int bc = 0, sp32[32] = {0};
                for (int x : c5) {
                    bool ins = false;
                    for (int m = 0; m < (1 << bc); ++m) if (sp32[m] == x) { ins = true; break; }
                    if (!ins) {
                        int cs = 1 << bc;
                        for (int m = 0; m < cs; ++m) sp32[cs + m] = sp32[m] ^ x;
                        b5_28[bc++] = (uint32_t)x;
                    }
                }
            }

            for (size_t ia0 = 0; ia0 < pool8.size(); ++ia0) {
                int a0 = pool8[ia0];
                for (size_t ia1 = ia0 + 1; ia1 < pool8.size(); ++ia1) {
                    int a1 = pool8[ia1], a01 = a0 ^ a1;
                    if (a01 < a1 || symp_c10[a0][a1] != 1 || !in_pool8[a01]) continue;

                    std::vector<int> sub4;
                    uint8_t in_sub4[1024] = {0};
                    for (size_t ic = ia0 + 1; ic < pool8.size(); ++ic) {
                        int c = pool8[ic];
                        if (symp_c10[a0][c] == 0 && symp_c10[a1][c] == 0
                            && in_pool8[c ^ a0] && in_pool8[c ^ a1] && in_pool8[c ^ a01]) {
                            sub4.push_back(c);
                            in_sub4[c] = 1;
                        }
                    }
                    for (size_t ip2 = 0; ip2 < sub4.size(); ++ip2) {
                        int a2 = sub4[ip2];
                        for (size_t ip3 = ip2 + 1; ip3 < sub4.size(); ++ip3) {
                            int a3 = sub4[ip3];
                            if ((a2 ^ a3) < a3 || symp_c10[a2][a3] != 1 || !in_sub4[a2 ^ a3]) continue;
                            if ((orth_bad0[a0] & orth_bad0[a1] & orth_bad0[a2] & orth_bad0[a3]) != 0ULL) continue;
                            if ((orth_bad1[a0] & orth_bad1[a1] & orth_bad1[a2] & orth_bad1[a3]) != 0ULL) continue;

                            std::array<uint16_t, 15> u4_arr;
                            int idx = 0, B4[4] = {a0, a1, a2, a3};
                            for (int m = 1; m < 16; ++m) {
                                int v = ((m&1)?B4[0]:0) ^ ((m&2)?B4[1]:0) ^ ((m&4)?B4[2]:0) ^ ((m&8)?B4[3]:0);
                                u4_arr[idx++] = (uint16_t)v;
                            }
                            std::sort(u4_arr.begin(), u4_arr.end());
                            if (seen_u4.count(u4_arr)) continue;
                            for (int ai : w2_stab_ai) {
                                const auto& mp = aut_c10[ai];
                                std::array<uint16_t, 15> im;
                                for (int e = 0; e < 15; ++e) im[e] = mp[u4_arr[e]];
                                std::sort(im.begin(), im.end());
                                seen_u4.insert(im);
                            }

                            orb_d13++;
                            total_d13_found++;

                            // Build the 13 generators of D_13 AND check ALL THREE [[7, 0, 4]]_4 extensions S_14 = D_13 (+) <w2_elem>.
                            std::vector<int> w4_elems;
                            for (int z = 1; z < 1024; ++z) {
                                if (symp_c10[z][a0]==0 && symp_c10[z][a1]==0 && symp_c10[z][a2]==0 && symp_c10[z][a3]==0
                                    && symp_c10[z][p]==0 && symp_c10[z][q]==0) w4_elems.push_back(z);
                            }
                            int wb0 = w4_elems[0], wb1 = 0, wb2 = 0, wb3 = 0;
                            for (int v : w4_elems) if (symp_c10[wb0][v] == 1) { wb1 = v; break; }
                            for (int v : w4_elems) if (symp_c10[wb0][v] == 0 && symp_c10[wb1][v] == 0) { wb2 = v; break; }
                            for (int v : w4_elems) if (symp_c10[wb0][v] == 0 && symp_c10[wb1][v] == 0 && symp_c10[wb2][v] == 1) { wb3 = v; break; }

                            uint32_t gens14[14];
                            for (int i = 0; i < 5; ++i) gens14[i] = b5_28[i];
                            gens14[5]  = (uint32_t)c10[a0] | (1u << 20);
                            gens14[6]  = (uint32_t)c10[a1] | (2u << 20);
                            gens14[7]  = (uint32_t)c10[a2] | (4u << 20);
                            gens14[8]  = (uint32_t)c10[a3] | (8u << 20);
                            gens14[9]  = (uint32_t)c10[wb0] | (1u << 24);
                            gens14[10] = (uint32_t)c10[wb1] | (2u << 24);
                            gens14[11] = (uint32_t)c10[wb2] | (4u << 24);
                            gens14[12] = (uint32_t)c10[wb3] | (8u << 24);

                            for (int w_choice : {p, q, pq}) {
                                gens14[13] = (uint32_t)c10[w_choice];
                                int missed = count_missed_s14_cosets(gens14);
                                missed_hist[missed]++;
                                if (missed > max_missed_s14_across_all) max_missed_s14_across_all = missed;
                            }
                        }
                    }
                }
            }
        }
        if (orb_d13 > 0) orbits_with_d13++;
        if ((oi + 1) % 50 == 0 || oi + 1 == orbit_reps_idx.size()) {
            auto t_now = std::chrono::high_resolution_clock::now();
            std::cout << "  [Progress " << (oi + 1) << "/" << orbit_reps_idx.size() << "] d13_checked=" << total_d13_found
                      << ", max_missed=" << max_missed_s14_across_all
                      << " (" << std::chrono::duration<double>(t_now - t0).count() << "s)" << std::endl;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    std::cout << "==================================================================" << std::endl;
    std::cout << "EXACT S_5 x Sp(4,2)^5 ORBITS OF C_5               : " << orbit_reps_idx.size() << std::endl;
    std::cout << "C_5 ORBITS EXTENDING TO ((7, 2, 4))_4             : " << orbits_with_d13 << " / " << orbit_reps_idx.size() << std::endl;
    std::cout << "TOTAL Aut(C_5)-QUOTIENTED W_2 PAIRS TESTED        : " << total_w2_orbits << std::endl;
    std::cout << "TOTAL QUOTIENTED ((7, 2, 4))_4 EXTENSIONS CHECKED : " << total_d13_found << std::endl;
    std::cout << "MAX dim B_3(|phi_0>)^perp OVER ALL [[7, 0, 4]]_4  : " << max_missed_s14_across_all << " (NEED >= 3 FOR AME(8,4)!)" << std::endl;
    std::cout << "HISTOGRAM OF dim B_3(|phi_0>)^perp ON [[7, 0, 4]] :";
    for (const auto& kv : missed_hist) std::cout << " [dim=" << kv.first << ": " << kv.second << "]";
    std::cout << std::endl;
    std::cout << "TOTAL ELAPSED TIME                                : " << std::chrono::duration<double>(t_end - t0).count() << "s" << std::endl;
    return 0;
}
