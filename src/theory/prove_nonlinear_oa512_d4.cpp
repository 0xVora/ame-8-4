// Exact Zero-Floating-Point 5 -> 6 -> 7 -> 8 Bit-Parallel Exhaustive Prover (`Theorem 31A`):
// Proves unconditionally that ZERO classical `OA(512, 8, 4, 4)` orthogonal arrays (even completely unstructured
// non-linear codes.) exist with minimum pairwise Hamming distance `d_H(C) >= 4`:
//   - Stage 1 (`n = 5`): 2,880 gauge-fixed `OA(8, 5, 4, 1)` (`d_H >= 4`) -> EXACT 19 `S_5 |x S_4^5` orbits.
//   - Stage 2 (`n = 6`): 742 unordered slice completions -> EXACT 24 `S_6 |x S_4^6` orbits of `OA(32, 6, 4, 2)` (`d_H >= 4`).
//   - Stage 3 (`n = 7`): 18 / 24 orbits extend to 45 `OA(128, 7, 4, 3)` (`d_H >= 4`) codes (including genuinely non-linear codes.).
//   - Stage 4 (`n = 8`): 0 / 45 `OA(128, 7, 4, 3)` codes extend to `OA(512, 8, 4, 4)` (`d_H >= 4`).
// Combined with Theorem 27A (`d_H(C) >= 3`), every hypothetical `OA(512, 8, 4, 4)` must satisfy `d_H(C) === 3`.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;

struct Word5 {
    uint8_t c[5];
    bool operator<(const Word5& o) const {
        for (int i = 0; i < 5; ++i) if (c[i] != o.c[i]) return c[i] < o.c[i];
        return false;
    }
    bool operator==(const Word5& o) const {
        for (int i = 0; i < 5; ++i) if (c[i] != o.c[i]) return false;
        return true;
    }
};
struct Word6 {
    uint8_t c[6];
    bool operator<(const Word6& o) const {
        for (int i = 0; i < 6; ++i) if (c[i] != o.c[i]) return c[i] < o.c[i];
        return false;
    }
    bool operator==(const Word6& o) const {
        for (int i = 0; i < 6; ++i) if (c[i] != o.c[i]) return false;
        return true;
    }
};
struct Word7 {
    uint8_t c[7];
    bool operator<(const Word7& o) const {
        for (int i = 0; i < 7; ++i) if (c[i] != o.c[i]) return c[i] < o.c[i];
        return false;
    }
    bool operator==(const Word7& o) const {
        for (int i = 0; i < 7; ++i) if (c[i] != o.c[i]) return false;
        return true;
    }
};

static inline int dist5(const Word5& a, const Word5& b) {
    int d = 0; for (int i = 0; i < 5; ++i) d += (a.c[i] != b.c[i]); return d;
}
static inline int dist6(const Word6& a, const Word6& b) {
    int d = 0; for (int i = 0; i < 6; ++i) d += (a.c[i] != b.c[i]); return d;
}
static inline int dist7(const Word7& a, const Word7& b) {
    int d = 0; for (int i = 0; i < 7; ++i) d += (a.c[i] != b.c[i]); return d;
}

using Code8x5 = array<Word5, 8>;
using Code32x6 = array<Word6, 32>;
using Code128x7 = array<Word7, 128>;

template <size_t K>
struct MaskHash {
    size_t operator()(const array<uint64_t, K>& a) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < K; ++i) {
            h ^= a[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return (size_t)h;
    }
};

Code8x5 canonicalize_8x5(const Code8x5& C, const vector<array<int, 5>>& perms5) {
    Code8x5 best{};
    bool first = true;
    for (int r0 = 0; r0 < 8; ++r0) {
        for (const auto& pm : perms5) {
            Word5 Cp[8];
            for (int r = 0; r < 8; ++r)
                for (int j = 0; j < 5; ++j) Cp[r].c[j] = C[r].c[pm[j]];
            int wt5_rows[2], wcnt = 0;
            for (int r = 0; r < 8; ++r) {
                if (r == r0) continue;
                bool eq_any = false;
                for (int j = 0; j < 5; ++j) if (Cp[r].c[j] == Cp[r0].c[j]) eq_any = true;
                if (!eq_any) wt5_rows[wcnt++] = r;
            }
            for (int ord = 0; ord < 2; ++ord) {
                int ui = wt5_rows[ord], vi = wt5_rows[1 - ord];
                vector<array<uint8_t, 4>> col_maps[5];
                for (int j = 0; j < 5; ++j) {
                    uint8_t z0 = Cp[r0].c[j], z1 = Cp[ui].c[j], zv = Cp[vi].c[j];
                    uint8_t rem[2]; int rc = 0;
                    for (uint8_t s = 0; s < 4; ++s) if (s != z0 && s != z1) rem[rc++] = s;
                    if (zv != z1) {
                        uint8_t z2 = zv, z3 = (rem[0] == z2) ? rem[1] : rem[0];
                        array<uint8_t, 4> mp{};
                        mp[z0] = 0; mp[z1] = 1; mp[z2] = 2; mp[z3] = 3;
                        col_maps[j].push_back(mp);
                    } else {
                        array<uint8_t, 4> mpA{}, mpB{};
                        mpA[z0] = 0; mpA[z1] = 1; mpA[rem[0]] = 2; mpA[rem[1]] = 3;
                        mpB[z0] = 0; mpB[z1] = 1; mpB[rem[1]] = 2; mpB[rem[0]] = 3;
                        col_maps[j].push_back(mpA);
                        col_maps[j].push_back(mpB);
                    }
                }
                for (auto& m0 : col_maps[0])
                for (auto& m1 : col_maps[1])
                for (auto& m2 : col_maps[2])
                for (auto& m3 : col_maps[3])
                for (auto& m4 : col_maps[4]) {
                    const array<uint8_t, 4>* ms[5] = {&m0, &m1, &m2, &m3, &m4};
                    Code8x5 cand;
                    for (int r = 0; r < 8; ++r)
                        for (int j = 0; j < 5; ++j) cand[r].c[j] = (*ms[j])[Cp[r].c[j]];
                    sort(cand.begin(), cand.end());
                    if (first || cand < best) { best = cand; first = false; }
                }
            }
        }
    }
    return best;
}

Code32x6 canonicalize_32x6(const Code32x6& C, const vector<array<int, 6>>& perms6) {
    Code32x6 best{};
    bool first = true;
    for (int r0 = 0; r0 < 32; ++r0) {
        for (const auto& pm : perms6) {
            Word6 Cp[32];
            uint8_t z0_col0 = C[r0].c[pm[0]];
            int s0_rows[8], scnt = 0;
            for (int r = 0; r < 32; ++r) {
                for (int j = 0; j < 6; ++j) Cp[r].c[j] = C[r].c[pm[j]];
                if (Cp[r].c[0] == z0_col0) s0_rows[scnt++] = r;
            }
            int wt5[2], wcnt = 0;
            for (int k = 0; k < 8; ++k) {
                int rr = s0_rows[k];
                if (rr == r0) continue;
                bool eq_any = false;
                for (int j = 1; j < 6; ++j) if (Cp[rr].c[j] == Cp[r0].c[j]) eq_any = true;
                if (!eq_any) wt5[wcnt++] = rr;
            }
            uint8_t rem0[3]; int r0c = 0;
            for (uint8_t s = 0; s < 4; ++s) if (s != z0_col0) rem0[r0c++] = s;

            for (int ord = 0; ord < 2; ++ord) {
                int ui = wt5[ord], vi = wt5[1 - ord];
                vector<array<uint8_t, 4>> col_maps[6];
                for (int j = 1; j < 6; ++j) {
                    uint8_t z0 = Cp[r0].c[j], z1 = Cp[ui].c[j], zv = Cp[vi].c[j];
                    uint8_t rem[2]; int rc = 0;
                    for (uint8_t s = 0; s < 4; ++s) if (s != z0 && s != z1) rem[rc++] = s;
                    if (zv != z1) {
                        uint8_t z2 = zv, z3 = (rem[0] == z2) ? rem[1] : rem[0];
                        array<uint8_t, 4> mp{};
                        mp[z0] = 0; mp[z1] = 1; mp[z2] = 2; mp[z3] = 3;
                        col_maps[j].push_back(mp);
                    } else {
                        array<uint8_t, 4> mpA{}, mpB{};
                        mpA[z0] = 0; mpA[z1] = 1; mpA[rem[0]] = 2; mpA[rem[1]] = 3;
                        mpB[z0] = 0; mpB[z1] = 1; mpB[rem[1]] = 2; mpB[rem[0]] = 3;
                        col_maps[j].push_back(mpA);
                        col_maps[j].push_back(mpB);
                    }
                }
                for (auto& m1 : col_maps[1])
                for (auto& m2 : col_maps[2])
                for (auto& m3 : col_maps[3])
                for (auto& m4 : col_maps[4])
                for (auto& m5 : col_maps[5]) {
                    array<Word5, 8> bucket5[4];
                    int bsz[4] = {0,0,0,0};
                    for (int r = 0; r < 32; ++r) {
                        uint8_t c0v = Cp[r].c[0];
                        int b_id = (c0v == z0_col0) ? 0 : (c0v == rem0[0] ? 1 : (c0v == rem0[1] ? 2 : 3));
                        Word5 w5 = {{m1[Cp[r].c[1]], m2[Cp[r].c[2]], m3[Cp[r].c[3]], m4[Cp[r].c[4]], m5[Cp[r].c[5]]}};
                        bucket5[b_id][bsz[b_id]++] = w5;
                    }
                    for (int b = 0; b < 4; ++b) sort(bucket5[b].begin(), bucket5[b].end());
                    int order123[3] = {1, 2, 3};
                    sort(order123, order123 + 3, [&](int a, int b) { return bucket5[a] < bucket5[b]; });
                    Code32x6 cand;
                    int pos = 0;
                    for (int r = 0; r < 8; ++r) cand[pos++] = {{0, bucket5[0][r].c[0], bucket5[0][r].c[1], bucket5[0][r].c[2], bucket5[0][r].c[3], bucket5[0][r].c[4]}};
                    for (int idx_b = 0; idx_b < 3; ++idx_b) {
                        int b = order123[idx_b];
                        uint8_t sym0 = (uint8_t)(idx_b + 1);
                        for (int r = 0; r < 8; ++r) cand[pos++] = {{sym0, bucket5[b][r].c[0], bucket5[b][r].c[1], bucket5[b][r].c[2], bucket5[b][r].c[3], bucket5[b][r].c[4]}};
                    }
                    if (first || cand < best) { best = cand; first = false; }
                }
            }
        }
    }
    return best;
}

vector<array<Word5, 8>> enumerate_valid_8x5_slices(const vector<Word5>& surv) {
    int N = (int)surv.size();
    if (N < 8) return {};
    int NW = (N + 63) / 64;
    vector<vector<uint64_t>> compat4(N, vector<uint64_t>(NW, 0));
    vector<int> bkt[4];
    for (int i = 0; i < N; ++i) bkt[surv[i].c[0]].push_back(i);
    for (int b = 0; b < 4; ++b) if (bkt[b].size() < 2) return {};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (dist5(surv[i], surv[j]) >= 4) compat4[i][j >> 6] |= (1ULL << (j & 63));

    vector<uint64_t> bmask[4];
    for (int b = 0; b < 4; ++b) {
        bmask[b].assign(NW, 0);
        for (int idx : bkt[b]) bmask[b][idx >> 6] |= (1ULL << (idx & 63));
    }

    vector<array<Word5, 8>> out;
    int cnt_col[5][4] = {};
    auto add_w = [&](int idx, int d) { for (int j = 1; j < 5; ++j) cnt_col[j][surv[idx].c[j]] += d; };
    auto ok_add = [&](int idx) {
        for (int j = 1; j < 5; ++j) if (cnt_col[j][surv[idx].c[j]] >= 2) return false;
        return true;
    };

    vector<uint64_t> m01(NW), m03(NW), m05(NW);
    for (size_t a0 = 0; a0 < bkt[0].size(); ++a0) {
        int i0 = bkt[0][a0]; add_w(i0, 1);
        for (size_t b0 = a0 + 1; b0 < bkt[0].size(); ++b0) {
            int i1 = bkt[0][b0];
            if (!((compat4[i0][i1>>6] >> (i1&63)) & 1) || !ok_add(i1)) continue;
            add_w(i1, 1);
            for (int w = 0; w < NW; ++w) m01[w] = compat4[i0][w] & compat4[i1][w];

            for (int w1 = 0; w1 < NW; ++w1) {
                uint64_t mk1 = m01[w1] & bmask[1][w1];
                while (mk1) {
                    int i2 = (w1 << 6) | __builtin_ctzll(mk1);
                    mk1 &= mk1 - 1;
                    if (!ok_add(i2)) continue;
                    add_w(i2, 1);
                    for (int w2 = w1; w2 < NW; ++w2) {
                        uint64_t mk2 = m01[w2] & bmask[1][w2] & compat4[i2][w2];
                        if (w2 == w1) mk2 &= ((i2 & 63) == 63) ? 0ULL : (~0ULL << ((i2 & 63) + 1));
                        while (mk2) {
                            int i3 = (w2 << 6) | __builtin_ctzll(mk2);
                            mk2 &= mk2 - 1;
                            if (!ok_add(i3)) continue;
                            add_w(i3, 1);
                            for (int w = 0; w < NW; ++w) m03[w] = m01[w] & compat4[i2][w] & compat4[i3][w];

                            for (int w3 = 0; w3 < NW; ++w3) {
                                uint64_t mk3 = m03[w3] & bmask[2][w3];
                                while (mk3) {
                                    int i4 = (w3 << 6) | __builtin_ctzll(mk3);
                                    mk3 &= mk3 - 1;
                                    if (!ok_add(i4)) continue;
                                    add_w(i4, 1);
                                    for (int w4 = w3; w4 < NW; ++w4) {
                                        uint64_t mk4 = m03[w4] & bmask[2][w4] & compat4[i4][w4];
                                        if (w4 == w3) mk4 &= ((i4 & 63) == 63) ? 0ULL : (~0ULL << ((i4 & 63) + 1));
                                        while (mk4) {
                                            int i5 = (w4 << 6) | __builtin_ctzll(mk4);
                                            mk4 &= mk4 - 1;
                                            if (!ok_add(i5)) continue;
                                            add_w(i5, 1);
                                            for (int w = 0; w < NW; ++w) m05[w] = m03[w] & compat4[i4][w] & compat4[i5][w];

                                            for (int w5 = 0; w5 < NW; ++w5) {
                                                uint64_t mk5 = m05[w5] & bmask[3][w5];
                                                while (mk5) {
                                                    int i6 = (w5 << 6) | __builtin_ctzll(mk5);
                                                    mk5 &= mk5 - 1;
                                                    if (!ok_add(i6)) continue;
                                                    add_w(i6, 1);
                                                    for (int w6 = w5; w6 < NW; ++w6) {
                                                        uint64_t mk6 = m05[w6] & bmask[3][w6] & compat4[i6][w6];
                                                        if (w6 == w5) mk6 &= ((i6 & 63) == 63) ? 0ULL : (~0ULL << ((i6 & 63) + 1));
                                                        while (mk6) {
                                                            int i7 = (w6 << 6) | __builtin_ctzll(mk6);
                                                            mk6 &= mk6 - 1;
                                                            if (!ok_add(i7)) continue;
                                                            out.push_back({surv[i0], surv[i1], surv[i2], surv[i3], surv[i4], surv[i5], surv[i6], surv[i7]});
                                                        }
                                                    }
                                                    add_w(i6, -1);
                                                }
                                            }
                                            add_w(i5, -1);
                                        }
                                    }
                                    add_w(i4, -1);
                                }
                            }
                            add_w(i3, -1);
                        }
                    }
                    add_w(i2, -1);
                }
            }
            add_w(i1, -1);
        }
        add_w(i0, -1);
    }
    return out;
}

static inline array<uint64_t, 3> mask160_8x5(const array<Word5, 8>& W8) {
    array<uint64_t, 3> mk = {0, 0, 0};
    int pidx = 0;
    for (int c1 = 0; c1 < 5; ++c1)
        for (int c2 = c1 + 1; c2 < 5; ++c2) {
            for (int r = 0; r < 8; ++r) {
                int bit = pidx * 16 + (W8[r].c[c1] * 4 + W8[r].c[c2]);
                mk[bit >> 6] |= (1ULL << (bit & 63));
            }
            pidx++;
        }
    return mk;
}

static inline array<uint64_t, 20> mask1280_32x6(const Code32x6& W32) {
    array<uint64_t, 20> mk{};
    int tidx = 0;
    for (int c1 = 0; c1 < 6; ++c1)
        for (int c2 = c1 + 1; c2 < 6; ++c2)
            for (int c3 = c2 + 1; c3 < 6; ++c3) {
                for (int r = 0; r < 32; ++r) {
                    int bit = tidx * 64 + (W32[r].c[c1] * 16 + W32[r].c[c2] * 4 + W32[r].c[c3]);
                    mk[bit >> 6] |= (1ULL << (bit & 63));
                }
                tidx++;
            }
    return mk;
}

static inline array<uint64_t, 140> mask8960_128x7(const Code128x7& W128) {
    array<uint64_t, 140> mk{};
    int qidx = 0;
    for (int c1 = 0; c1 < 7; ++c1)
        for (int c2 = c1 + 1; c2 < 7; ++c2)
            for (int c3 = c2 + 1; c3 < 7; ++c3)
                for (int c4 = c3 + 1; c4 < 7; ++c4) {
                    for (int r = 0; r < 128; ++r) {
                        int bit = qidx * 256 + (W128[r].c[c1] * 64 + W128[r].c[c2] * 16 + W128[r].c[c3] * 4 + W128[r].c[c4]);
                        mk[bit >> 6] |= (1ULL << (bit & 63));
                    }
                    qidx++;
                }
    return mk;
}

vector<Code32x6> glue_4_buckets_to_32x6(const vector<array<Word5, 8>> P[4]) {
    const uint64_t FULL2 = (1ULL << 32) - 1ULL;
    vector<array<uint64_t, 3>> m_pool[4];
    for (int b = 0; b < 4; ++b) {
        m_pool[b].resize(P[b].size());
        for (size_t i = 0; i < P[b].size(); ++i) m_pool[b][i] = mask160_8x5(P[b][i]);
    }
    unordered_map<array<uint64_t, 3>, vector<int>, MaskHash<3>> map3;
    for (size_t i = 0; i < P[3].size(); ++i) map3[m_pool[3][i]].push_back((int)i);

    auto slice_ok3 = [](const array<Word5, 8>& A, const array<Word5, 8>& B) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                if (dist5(A[i], B[j]) < 3) return false;
        return true;
    };

    vector<Code32x6> res;
    for (size_t i0 = 0; i0 < P[0].size(); ++i0) {
        const auto& m0 = m_pool[0][i0];
        vector<int> v1, v2;
        for (size_t i1 = 0; i1 < P[1].size(); ++i1) if (slice_ok3(P[0][i0], P[1][i1])) v1.push_back((int)i1);
        for (size_t i2 = 0; i2 < P[2].size(); ++i2) if (slice_ok3(P[0][i0], P[2][i2])) v2.push_back((int)i2);

        for (int i1 : v1) {
            const auto& m1 = m_pool[1][i1];
            for (int i2 : v2) {
                const auto& m2 = m_pool[2][i2];
                if (((m0[0] | m1[0] | m2[0]) != ~0ULL) || ((m0[0] & m1[0] & m2[0]) != 0ULL)) continue;
                if (((m0[1] | m1[1] | m2[1]) != ~0ULL) || ((m0[1] & m1[1] & m2[1]) != 0ULL)) continue;
                if ((((m0[2] | m1[2] | m2[2]) & FULL2) != FULL2) || (((m0[2] & m1[2] & m2[2]) & FULL2) != 0ULL)) continue;
                if (!slice_ok3(P[1][i1], P[2][i2])) continue;
                array<uint64_t, 3> req3 = {m0[0]^m1[0]^m2[0], m0[1]^m1[1]^m2[1], (m0[2]^m1[2]^m2[2]) & FULL2};
                auto it = map3.find(req3);
                if (it == map3.end()) continue;
                for (int i3 : it->second) {
                    if (slice_ok3(P[0][i0], P[3][i3]) && slice_ok3(P[1][i1], P[3][i3]) && slice_ok3(P[2][i2], P[3][i3])) {
                        Code32x6 C{};
                        int pos = 0;
                        const array<Word5, 8>* blks[4] = {&P[0][i0], &P[1][i1], &P[2][i2], &P[3][i3]};
                        for (uint8_t b = 0; b < 4; ++b)
                            for (int r = 0; r < 8; ++r)
                                C[pos++] = {{b, (*blks[b])[r].c[0], (*blks[b])[r].c[1], (*blks[b])[r].c[2], (*blks[b])[r].c[3], (*blks[b])[r].c[4]}};
                        res.push_back(C);
                    }
                }
            }
        }
    }
    return res;
}

static bool is_f2_2_coset_linear_128x7(const Code128x7& C) {
    set<Word7> S;
    for (int r = 0; r < 128; ++r) {
        Word7 d{};
        for (int j = 0; j < 7; ++j) d.c[j] = C[r].c[j] ^ C[0].c[j];
        S.insert(d);
    }
    for (auto& a : S)
        for (auto& b : S) {
            Word7 x{};
            for (int j = 0; j < 7; ++j) x.c[j] = a.c[j] ^ b.c[j];
            if (S.find(x) == S.end()) return false;
        }
    return true;
}

int main(int argc, char** argv) {
    string out_json = (argc > 1) ? argv[1] : "certificates/theorem31_nonlinear_oa512_d4_exclusion.json";
    auto t0 = chrono::steady_clock::now();
    vector<array<int, 5>> perms5;
    { array<int, 5> p = {0,1,2,3,4}; do { perms5.push_back(p); } while (next_permutation(p.begin(), p.end())); }
    vector<array<int, 6>> perms6;
    { array<int, 6> p = {0,1,2,3,4,5}; do { perms6.push_back(p); } while (next_permutation(p.begin(), p.end())); }

    map<Code8x5, int> orb5_map;
    int raw_8x5_cnt = 0;
    Word5 r7s[2] = {{{2,2,2,2,2}}, {{1,2,2,2,2}}};
    Word5 r6 = {{1,1,1,1,1}};
    for (int ci = 0; ci < 2; ++ci) {
        Word5 r7 = r7s[ci];
        vector<array<uint8_t, 5>> col_opts[5];
        for (int c = 0; c < 5; ++c) {
            vector<uint8_t> pool = {1,1,2,2,3,3};
            pool.erase(find(pool.begin(), pool.end(), r6.c[c]));
            pool.erase(find(pool.begin(), pool.end(), r7.c[c]));
            sort(pool.begin(), pool.end());
            do {
                array<uint8_t, 5> cv{}; int idx = 0;
                for (int r = 0; r < 5; ++r) if (r != c) cv[r] = pool[idx++];
                col_opts[c].push_back(cv);
            } while (next_permutation(pool.begin(), pool.end()));
        }
        for (auto& c0 : col_opts[0])
        for (auto& c1 : col_opts[1])
        for (auto& c2 : col_opts[2]) {
            uint8_t m3[8][3] = {{0,0,0}, {1,1,1}, {r7.c[0], r7.c[1], r7.c[2]}};
            for (int j = 0; j < 5; ++j) { m3[3+j][0] = c0[j]; m3[3+j][1] = c1[j]; m3[3+j][2] = c2[j]; }
            bool ok3 = true;
            for (int i = 0; i < 8 && ok3; ++i)
                for (int k = i+1; k < 8; ++k)
                    if ((m3[i][0]==m3[k][0]) + (m3[i][1]==m3[k][1]) + (m3[i][2]==m3[k][2]) > 1) { ok3 = false; break; }
            if (!ok3) continue;
            for (auto& c3 : col_opts[3]) {
                uint8_t col3[8] = {0, 1, r7.c[3], c3[0], c3[1], c3[2], c3[3], c3[4]};
                bool ok4 = true;
                for (int i = 0; i < 8 && ok4; ++i)
                    for (int k = i+1; k < 8; ++k)
                        if ((m3[i][0]==m3[k][0]) + (m3[i][1]==m3[k][1]) + (m3[i][2]==m3[k][2]) + (col3[i]==col3[k]) > 1) { ok4 = false; break; }
                if (!ok4) continue;
                for (auto& c4 : col_opts[4]) {
                    Code8x5 C{}; C[0] = {{0,0,0,0,0}}; C[1] = r6; C[2] = r7;
                    for (int j = 0; j < 5; ++j) C[3+j] = {{c0[j], c1[j], c2[j], c3[j], c4[j]}};
                    bool ok5 = true;
                    for (int i = 0; i < 8 && ok5; ++i)
                        for (int k = i+1; k < 8; ++k)
                            if (dist5(C[i], C[k]) < 4) { ok5 = false; break; }
                    if (ok5) { raw_8x5_cnt++; sort(C.begin(), C.end()); orb5_map[canonicalize_8x5(C, perms5)]++; }
                }
            }
        }
    }
    vector<Code8x5> orbs19;
    for (auto& kv : orb5_map) orbs19.push_back(kv.first);

    vector<Word5> all1024(1024);
    for (int m = 0; m < 1024; ++m) {
        int tmp = m; for (int j = 4; j >= 0; --j) { all1024[m].c[j] = tmp & 3; tmp >>= 2; }
    }

    mutex mtx6;
    vector<Code32x6> raw_c6;
    atomic<int> next_oi{0};
    auto worker6 = [&]() {
        const uint64_t FULL2 = (1ULL << 32) - 1ULL;
        while (true) {
            int oi = next_oi.fetch_add(1);
            if (oi >= (int)orbs19.size()) break;
            const auto& S0 = orbs19[oi];
            vector<Word5> surv;
            for (int m = 0; m < 1024; ++m) {
                bool ok = true;
                for (int r = 0; r < 8; ++r) if (dist5(all1024[m], S0[r]) < 3) { ok = false; break; }
                if (ok) surv.push_back(all1024[m]);
            }
            auto slices = enumerate_valid_8x5_slices(surv);
            int M_sl = (int)slices.size();
            vector<array<uint64_t, 3>> sl_m(M_sl);
            unordered_map<array<uint64_t, 3>, vector<int>, MaskHash<3>> m_to_sl;
            for (int i = 0; i < M_sl; ++i) {
                sl_m[i] = mask160_8x5(slices[i]);
                m_to_sl[sl_m[i]].push_back(i);
            }
            auto m0 = mask160_8x5(S0);
            auto sl_ok = [](const array<Word5, 8>& A, const array<Word5, 8>& B) {
                for (int i = 0; i < 8; ++i)
                    for (int j = 0; j < 8; ++j)
                        if (dist5(A[i], B[j]) < 3) return false;
                return true;
            };
            vector<Code32x6> loc;
            for (int s1 = 0; s1 < M_sl; ++s1) {
                const auto& m1 = sl_m[s1];
                for (int s2 = s1 + 1; s2 < M_sl; ++s2) {
                    const auto& m2 = sl_m[s2];
                    if (((m0[0] | m1[0] | m2[0]) != ~0ULL) || ((m0[0] & m1[0] & m2[0]) != 0ULL)) continue;
                    if (((m0[1] | m1[1] | m2[1]) != ~0ULL) || ((m0[1] & m1[1] & m2[1]) != 0ULL)) continue;
                    if ((((m0[2] | m1[2] | m2[2]) & FULL2) != FULL2) || (((m0[2] & m1[2] & m2[2]) & FULL2) != 0ULL)) continue;
                    if (!sl_ok(slices[s1], slices[s2])) continue;
                    array<uint64_t, 3> req3 = {m0[0]^m1[0]^m2[0], m0[1]^m1[1]^m2[1], (m0[2]^m1[2]^m2[2]) & FULL2};
                    auto it = m_to_sl.find(req3);
                    if (it == m_to_sl.end()) continue;
                    for (int s3 : it->second) {
                        if (s3 <= s2) continue;
                        if (sl_ok(slices[s1], slices[s3]) && sl_ok(slices[s2], slices[s3])) {
                            Code32x6 C{};
                            int pos = 0;
                            const array<Word5, 8>* blks[4] = {&S0, &slices[s1], &slices[s2], &slices[s3]};
                            for (uint8_t b = 0; b < 4; ++b)
                                for (int r = 0; r < 8; ++r)
                                    C[pos++] = {{b, (*blks[b])[r].c[0], (*blks[b])[r].c[1], (*blks[b])[r].c[2], (*blks[b])[r].c[3], (*blks[b])[r].c[4]}};
                            loc.push_back(C);
                        }
                    }
                }
            }
            lock_guard<mutex> lk(mtx6);
            for (auto& c : loc) raw_c6.push_back(c);
        }
    };
    { vector<thread> ths; for (int t = 0; t < 6; ++t) ths.emplace_back(worker6); for (auto& th : ths) th.join(); }

    map<Code32x6, int> orb6_map;
    {
        atomic<int> next_c{0};
        vector<Code32x6> can6(raw_c6.size());
        vector<thread> ths;
        for (int t = 0; t < 6; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    int idx = next_c.fetch_add(1);
                    if (idx >= (int)raw_c6.size()) break;
                    can6[idx] = canonicalize_32x6(raw_c6[idx], perms6);
                }
            });
        }
        for (auto& th : ths) th.join();
        for (auto& c : can6) orb6_map[c]++;
    }
    vector<Code32x6> orbs6;
    for (auto& kv : orb6_map) orbs6.push_back(kv.first);

    vector<Code128x7> raw_c7;
    int orbits6_extending = 0;
    for (size_t o6 = 0; o6 < orbs6.size(); ++o6) {
        const auto& R0 = orbs6[o6];
        vector<Word5> surv_b[4];
        for (uint8_t b = 0; b < 4; ++b) {
            for (int m = 0; m < 1024; ++m) {
                Word6 w6 = {{b, all1024[m].c[0], all1024[m].c[1], all1024[m].c[2], all1024[m].c[3], all1024[m].c[4]}};
                bool ok = true;
                for (int r = 0; r < 32; ++r) if (dist6(w6, R0[r]) < 3) { ok = false; break; }
                if (ok) surv_b[b].push_back(all1024[m]);
            }
        }
        vector<array<Word5, 8>> P8[4];
        for (int b = 0; b < 4; ++b) P8[b] = enumerate_valid_8x5_slices(surv_b[b]);
        auto slices32 = glue_4_buckets_to_32x6(P8);
        int M32 = (int)slices32.size();

        vector<array<uint64_t, 20>> m32(M32);
        unordered_map<array<uint64_t, 20>, vector<int>, MaskHash<20>> map32;
        for (int i = 0; i < M32; ++i) { m32[i] = mask1280_32x6(slices32[i]); map32[m32[i]].push_back(i); }
        auto m0 = mask1280_32x6(R0);
        auto ok32 = [](const Code32x6& A, const Code32x6& B) {
            for (int i = 0; i < 32; ++i)
                for (int j = 0; j < 32; ++j)
                    if (dist6(A[i], B[j]) < 3) return false;
            return true;
        };

        long long c7_cnt = 0;
        for (int s1 = 0; s1 < M32; ++s1) {
            const auto& m1 = m32[s1];
            for (int s2 = s1 + 1; s2 < M32; ++s2) {
                const auto& m2 = m32[s2];
                bool ok_m = true;
                for (int w = 0; w < 20; ++w)
                    if (((m0[w] | m1[w] | m2[w]) != ~0ULL) || ((m0[w] & m1[w] & m2[w]) != 0ULL)) { ok_m = false; break; }
                if (!ok_m || !ok32(slices32[s1], slices32[s2])) continue;
                array<uint64_t, 20> req3{};
                for (int w = 0; w < 20; ++w) req3[w] = m0[w] ^ m1[w] ^ m2[w];
                auto it = map32.find(req3);
                if (it == map32.end()) continue;
                for (int s3 : it->second) {
                    if (s3 <= s2) continue;
                    if (ok32(slices32[s1], slices32[s3]) && ok32(slices32[s2], slices32[s3])) {
                        c7_cnt++;
                        Code128x7 C7{}; int pos = 0;
                        const Code32x6* blks[4] = {&R0, &slices32[s1], &slices32[s2], &slices32[s3]};
                        for (uint8_t a = 0; a < 4; ++a)
                            for (int r = 0; r < 32; ++r)
                                C7[pos++] = {{a, (*blks[a])[r].c[0], (*blks[a])[r].c[1], (*blks[a])[r].c[2], (*blks[a])[r].c[3], (*blks[a])[r].c[4], (*blks[a])[r].c[5]}};
                        raw_c7.push_back(C7);
                    }
                }
            }
        }
        if (c7_cnt > 0) orbits6_extending++;
    }

    int f2_linear_c7_cnt = 0, nonlinear_c7_cnt = 0;
    int first_nonlin_idx = -1, first_lin_idx = -1;
    for (size_t i = 0; i < raw_c7.size(); ++i) {
        if (is_f2_2_coset_linear_128x7(raw_c7[i])) {
            f2_linear_c7_cnt++;
            if (first_lin_idx == -1) first_lin_idx = (int)i;
        } else {
            nonlinear_c7_cnt++;
            if (first_nonlin_idx == -1) first_nonlin_idx = (int)i;
        }
    }

    long long total_c8 = 0;
    int max_slices128 = 0;
    for (size_t idx7 = 0; idx7 < raw_c7.size(); ++idx7) {
        const auto& Q0 = raw_c7[idx7];
        vector<Word5> surv_ab[4][4];
        for (uint8_t a = 0; a < 4; ++a)
            for (uint8_t b = 0; b < 4; ++b)
                for (int m = 0; m < 1024; ++m) {
                    Word7 w7 = {{a, b, all1024[m].c[0], all1024[m].c[1], all1024[m].c[2], all1024[m].c[3], all1024[m].c[4]}};
                    bool ok = true;
                    for (int r = 0; r < 128; ++r) if (dist7(w7, Q0[r]) < 3) { ok = false; break; }
                    if (ok) surv_ab[a][b].push_back(all1024[m]);
                }
        vector<Code32x6> P32[4];
        for (int a = 0; a < 4; ++a) {
            vector<array<Word5, 8>> P8[4];
            for (int b = 0; b < 4; ++b) P8[b] = enumerate_valid_8x5_slices(surv_ab[a][b]);
            P32[a] = glue_4_buckets_to_32x6(P8);
        }
        unordered_map<array<uint64_t, 20>, vector<int>, MaskHash<20>> map32_3;
        vector<array<uint64_t, 20>> mp32[4];
        for (int a = 0; a < 4; ++a) {
            mp32[a].resize(P32[a].size());
            for (size_t i = 0; i < P32[a].size(); ++i) mp32[a][i] = mask1280_32x6(P32[a][i]);
        }
        for (size_t i = 0; i < P32[3].size(); ++i) map32_3[mp32[3][i]].push_back((int)i);
        auto ok32 = [](const Code32x6& A, const Code32x6& B) {
            for (int i = 0; i < 32; ++i)
                for (int j = 0; j < 32; ++j)
                    if (dist6(A[i], B[j]) < 3) return false;
            return true;
        };

        vector<Code128x7> slices128;
        for (size_t i0 = 0; i0 < P32[0].size(); ++i0) {
            const auto& m0 = mp32[0][i0];
            vector<int> v1, v2;
            for (size_t i1 = 0; i1 < P32[1].size(); ++i1) if (ok32(P32[0][i0], P32[1][i1])) v1.push_back((int)i1);
            for (size_t i2 = 0; i2 < P32[2].size(); ++i2) if (ok32(P32[0][i0], P32[2][i2])) v2.push_back((int)i2);
            for (int i1 : v1) {
                const auto& m1 = mp32[1][i1];
                for (int i2 : v2) {
                    const auto& m2 = mp32[2][i2];
                    bool ok_m = true;
                    for (int w = 0; w < 20; ++w)
                        if (((m0[w] | m1[w] | m2[w]) != ~0ULL) || ((m0[w] & m1[w] & m2[w]) != 0ULL)) { ok_m = false; break; }
                    if (!ok_m || !ok32(P32[1][i1], P32[2][i2])) continue;
                    array<uint64_t, 20> req3{};
                    for (int w = 0; w < 20; ++w) req3[w] = m0[w] ^ m1[w] ^ m2[w];
                    auto it = map32_3.find(req3);
                    if (it == map32_3.end()) continue;
                    for (int i3 : it->second) {
                        if (ok32(P32[0][i0], P32[3][i3]) && ok32(P32[1][i1], P32[3][i3]) && ok32(P32[2][i2], P32[3][i3])) {
                            Code128x7 Q{}; int pos = 0;
                            const Code32x6* blks[4] = {&P32[0][i0], &P32[1][i1], &P32[2][i2], &P32[3][i3]};
                            for (uint8_t a = 0; a < 4; ++a)
                                for (int r = 0; r < 32; ++r)
                                    Q[pos++] = {{a, (*blks[a])[r].c[0], (*blks[a])[r].c[1], (*blks[a])[r].c[2], (*blks[a])[r].c[3], (*blks[a])[r].c[4], (*blks[a])[r].c[5]}};
                            slices128.push_back(Q);
                        }
                    }
                }
            }
        }

        int M128 = (int)slices128.size();
        if (M128 > max_slices128) max_slices128 = M128;
        vector<array<uint64_t, 140>> m128(M128);
        unordered_map<array<uint64_t, 140>, vector<int>, MaskHash<140>> map128;
        for (int i = 0; i < M128; ++i) { m128[i] = mask8960_128x7(slices128[i]); map128[m128[i]].push_back(i); }
        auto mq0 = mask8960_128x7(Q0);
        auto ok128 = [](const Code128x7& A, const Code128x7& B) {
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j)
                    if (dist7(A[i], B[j]) < 3) return false;
            return true;
        };
        for (int s1 = 0; s1 < M128; ++s1) {
            const auto& m1 = m128[s1];
            for (int s2 = s1 + 1; s2 < M128; ++s2) {
                const auto& m2 = m128[s2];
                bool ok_m = true;
                for (int w = 0; w < 140; ++w)
                    if (((mq0[w] | m1[w] | m2[w]) != ~0ULL) || ((mq0[w] & m1[w] & m2[w]) != 0ULL)) { ok_m = false; break; }
                if (!ok_m || !ok128(slices128[s1], slices128[s2])) continue;
                array<uint64_t, 140> req3{};
                for (int w = 0; w < 140; ++w) req3[w] = mq0[w] ^ m1[w] ^ m2[w];
                auto it = map128.find(req3);
                if (it == map128.end()) continue;
                for (int s3 : it->second) {
                    if (s3 <= s2) continue;
                    if (ok128(slices128[s1], slices128[s3]) && ok128(slices128[s2], slices128[s3])) total_c8++;
                }
            }
        }
    }

    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "[Theorem 31A Complete in " << elapsed << "s] 8x5_orbits=" << orbs19.size()
         << " | 32x6_raw=" << raw_c6.size() << " -> 32x6_orbits=" << orbs6.size()
         << " | 128x7_completions=" << raw_c7.size() << " (F2_linear=" << f2_linear_c7_cnt
         << ", genuinely_nonlinear=" << nonlinear_c7_cnt << ") | 512x8_d4_solutions=" << total_c8 << "!\n";

    ofstream out(out_json);
    out << "{\n";
    out << "  \"theorem_31a_exhaustive_cpp_classification\": {\n";
    out << "    \"gauge_fixed_oa_8_5_4_1_d4_count\": " << raw_8x5_cnt << ",\n";
    out << "    \"exact_oa_8_5_4_1_d4_orbits_S5_wr_S4\": " << orbs19.size() << ",\n";
    out << "    \"raw_oa_32_6_4_2_d4_completions\": " << raw_c6.size() << ",\n";
    out << "    \"exact_oa_32_6_4_2_d4_orbits_S6_wr_S4\": " << orbs6.size() << ",\n";
    out << "    \"orbits6_extending_to_oa_128_7_4_3\": " << orbits6_extending << ",\n";
    out << "    \"oa_128_7_4_3_d4_completions\": " << raw_c7.size() << ",\n";
    out << "    \"oa_128_7_4_3_f2_linear_count\": " << f2_linear_c7_cnt << ",\n";
    out << "    \"oa_128_7_4_3_genuinely_nonlinear_count\": " << nonlinear_c7_cnt << ",\n";
    out << "    \"max_candidate_128_slices_at_n8\": " << max_slices128 << ",\n";
    out << "    \"oa_512_8_4_4_d4_solutions\": " << total_c8 << ",\n";
    out << "    \"exists_nonlinear_oa_512_8_4_4_with_d_H_ge_4\": " << (total_c8 > 0 ? "true" : "false") << ",\n";
    out << "    \"elapsed_sec\": " << elapsed << "\n";
    out << "  },\n";

    auto dump_c7 = [&](const string& key, int idx, bool comma) {
        out << "  \"" << key << "\": [\n";
        if (idx >= 0) {
            for (int r = 0; r < 128; ++r) {
                out << "    [";
                for (int j = 0; j < 7; ++j) out << (int)raw_c7[idx][r].c[j] << (j < 6 ? ", " : "");
                out << "]" << (r < 127 ? "," : "") << "\n";
            }
        }
        out << "  ]" << (comma ? "," : "") << "\n";
    };
    dump_c7("explicit_nonlinear_oa_128_7_4_3_d4_witness", first_nonlin_idx, true);
    dump_c7("explicit_f2_linear_oa_128_7_4_3_d4_witness", first_lin_idx, false);
    out << "}\n";
    return 0;
}
