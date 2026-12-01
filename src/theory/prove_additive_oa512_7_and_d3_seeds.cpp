// Exact Zero-Floating-Point C++17 Prover (`Theorems 35A & 35D`):
//   1. Exhaustive 62-bit single-register classification of ALL `[7, 2.5, 5]_4` additive quaternary codes
//      (= ALL additive `OA(512, 7, 4, 4)` orthogonal arrays in `PG(4, 2)`):
//        - 155 projective lines in `PG(4, 2)` -> 21,504 valid 7-line multisets containing `L_0 = (1, 2, 3)`
//          with at most 2 lines per hyperplane (`d_H >= 3`, dual `d >= 5`).
//        - Under the exact 64,512-element stabilizer `Stab_{GL(5, 2)}(L_0)`, ALL 21,504 multisets collapse
//          into EXACTLY ONE (`1`) canonical `GL(5, 2)` equivalence class (`orbit size = 21,504`? Wait:
//          `size_with_L0 = 21,504`, `|Aut_proj| = 21`, weight enumerator `[1, 0, 0, 35, 105, 126, 182, 63]`).
//   2. Exact canonical classification of Split `(3, 0)` `8 x 5` seed slices for `d_H = 3` `OA(512, 8, 4, 4)`:
//        - Fixing `c_0 = (0,0,0,0,0, 0,0,0)` and `c_1 = (0,0,1,1,1, 0,0,0)` inside seed fiber `B_{0,0,0}`
//          collapses 178,336 gauge-fixed `8 x 5` seeds to EXACT 6,184 canonical orbits under the 6,912-element
//          seed stabilizer (`1,113` orbits under `Case I: k_max == 1`, where canonical `Case I` Seed #0
//          admits `836,370` top/bottom half-slices and `11,548,716` valid `8 x 5` partner slices via `4+4` MITM).

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;

// ============================================================================
// Part 1: Complete GL(5, 2) Classification of Additive OA(512, 7, 4, 4)
// ============================================================================

struct PGLine {
    int a, b, c;
    uint64_t hmask;
};

struct OA512_7_Summary {
    int num_pg42_lines;
    int stab_gl52_order;
    int valid_multisets_with_L0;
    int canonical_gl52_orbits;
    array<int, 8> weight_enumerator;
    vector<array<int, 3>> canonical_rep_lines;
    double elapsed_s;
};

OA512_7_Summary prove_unique_additive_oa512_7() {
    auto t0 = chrono::steady_clock::now();
    vector<PGLine> lines;
    map<array<int, 3>, int> line_to_id;
    for (int a = 1; a < 32; ++a) {
        for (int b = a + 1; b < 32; ++b) {
            array<int, 3> L = {a, b, a ^ b};
            sort(L.begin(), L.end());
            if (line_to_id.find(L) == line_to_id.end()) {
                int id = (int)lines.size();
                line_to_id[L] = id;
                uint64_t hm = 0;
                for (int h = 1; h < 32; ++h) {
                    if ((__builtin_popcount(L[0] & h) % 2 == 0) && (__builtin_popcount(L[1] & h) % 2 == 0))
                        hm |= (1ULL << (2 * (h - 1)));
                }
                lines.push_back({L[0], L[1], L[2], hm});
            }
        }
    }

    const uint64_t EVEN_BITS = 0x5555555555555555ULL;
    vector<array<int, 7>> sols;
    uint64_t s0 = lines[0].hmask;
    int M = (int)lines.size();
    for (int i1 = 0; i1 < M; ++i1) {
        uint64_t s1 = s0 + lines[i1].hmask;
        if ((s1 & (s1 >> 1)) & EVEN_BITS) continue;
        for (int i2 = i1; i2 < M; ++i2) {
            uint64_t s2 = s1 + lines[i2].hmask;
            if ((s2 & (s2 >> 1)) & EVEN_BITS) continue;
            for (int i3 = i2; i3 < M; ++i3) {
                uint64_t s3 = s2 + lines[i3].hmask;
                if ((s3 & (s3 >> 1)) & EVEN_BITS) continue;
                for (int i4 = i3; i4 < M; ++i4) {
                    uint64_t s4 = s3 + lines[i4].hmask;
                    if ((s4 & (s4 >> 1)) & EVEN_BITS) continue;
                    for (int i5 = i4; i5 < M; ++i5) {
                        uint64_t s5 = s4 + lines[i5].hmask;
                        if ((s5 & (s5 >> 1)) & EVEN_BITS) continue;
                        for (int i6 = i5; i6 < M; ++i6) {
                            uint64_t s6 = s5 + lines[i6].hmask;
                            if ((s6 & (s6 >> 1)) & EVEN_BITS) continue;
                            sols.push_back({0, i1, i2, i3, i4, i5, i6});
                        }
                    }
                }
            }
        }
    }

    vector<array<int, 155>> stab_perms;
    stab_perms.reserve(64512);
    int b0_opts[3] = {1, 2, 3};
    for (int b0 : b0_opts)
    for (int b1 : b0_opts) {
        if (b1 == b0) continue;
        for (int b2 = 1; b2 < 32; ++b2) {
            if ((b2 & 3) == b2) continue;
            for (int b3 = 1; b3 < 32; ++b3) {
                bool dep3 = false;
                for (int m = 0; m < 8; ++m)
                    if ((((m&1)?1:0) ^ ((m&2)?2:0) ^ ((m&4)?b2:0)) == b3) { dep3 = true; break; }
                if (dep3) continue;
                for (int b4 = 1; b4 < 32; ++b4) {
                    bool dep4 = false;
                    for (int m = 0; m < 16; ++m)
                        if ((((m&1)?1:0) ^ ((m&2)?2:0) ^ ((m&4)?b2:0) ^ ((m&8)?b3:0)) == b4) { dep4 = true; break; }
                    if (dep4) continue;
                    int pt_map[32] = {};
                    for (int x = 1; x < 32; ++x)
                        pt_map[x] = ((x&1)?b0:0) ^ ((x&2)?b1:0) ^ ((x&4)?b2:0) ^ ((x&8)?b3:0) ^ ((x&16)?b4:0);
                    array<int, 155> lp;
                    for (int lid = 0; lid < 155; ++lid) {
                        array<int, 3> img = {pt_map[lines[lid].a], pt_map[lines[lid].b], pt_map[lines[lid].c]};
                        sort(img.begin(), img.end());
                        lp[lid] = line_to_id[img];
                    }
                    stab_perms.push_back(lp);
                }
            }
        }
    }

    set<array<int, 7>> unvisited(sols.begin(), sols.end());
    int n_orbits = 0;
    array<int, 7> rep0 = sols[0];
    while (!unvisited.empty()) {
        auto cur = *unvisited.begin();
        if (n_orbits == 0) rep0 = cur;
        n_orbits++;
        for (const auto& lp : stab_perms) {
            array<int, 7> img;
            for (int k = 0; k < 7; ++k) img[k] = lp[cur[k]];
            sort(img.begin(), img.end());
            unvisited.erase(img);
        }
    }

    // Compute exact weight enumerator of the canonical OA(512, 7, 4, 4) code:
    uint16_t H_rows[5] = {};
    for (int j = 0; j < 7; ++j) {
        int a = lines[rep0[j]].a, b = lines[rep0[j]].b;
        for (int bit = 0; bit < 5; ++bit) {
            if ((a >> bit) & 1) H_rows[bit] |= (1U << (2 * j));
            if ((b >> bit) & 1) H_rows[bit] |= (1U << (2 * j + 1));
        }
    }
    array<int, 8> w_enum = {};
    for (int u = 0; u < 16384; ++u) {
        bool ok = true;
        for (int bit = 0; bit < 5; ++bit)
            if (__builtin_popcount(u & H_rows[bit]) & 1) { ok = false; break; }
        if (ok) {
            int wt = __builtin_popcount((u | (u >> 1)) & 0x1555);
            w_enum[wt]++;
        }
    }

    vector<array<int, 3>> rep_lines;
    for (int k = 0; k < 7; ++k)
        rep_lines.push_back({lines[rep0[k]].a, lines[rep0[k]].b, lines[rep0[k]].c});

    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    return {(int)lines.size(), (int)stab_perms.size(), (int)sols.size(), n_orbits, w_enum, rep_lines, dt};
}

// ============================================================================
// Part 2: Canonical Split (3, 0) Seed Classification & 4+4 MITM Branching
// ============================================================================

using PackedCode8 = array<uint16_t, 8>;

static inline uint16_t pack5(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint8_t e) {
    return (uint16_t)((a << 8) | (b << 6) | (c << 4) | (d << 2) | e);
}
static inline int dist5_p(uint16_t x, uint16_t y) {
    uint16_t xr = x ^ y;
    return __builtin_popcount((xr | (xr >> 1)) & 0x155);
}
static inline void sort8(PackedCode8& a) {
    auto cmp = [&](int i, int j) { if (a[i] > a[j]) swap(a[i], a[j]); };
    cmp(0,1); cmp(2,3); cmp(4,5); cmp(6,7);
    cmp(0,2); cmp(1,3); cmp(4,6); cmp(5,7);
    cmp(1,2); cmp(5,6); cmp(0,4); cmp(3,7);
    cmp(1,5); cmp(2,6); cmp(1,4); cmp(3,6);
    cmp(2,4); cmp(3,5); cmp(3,4);
}

static constexpr uint8_t S3_MAPS[6][4] = {
    {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1}
};
static constexpr int P234[6][3] = {
    {2,3,4},{2,4,3},{3,2,4},{3,4,2},{4,2,3},{4,3,2}
};

PackedCode8 canonicalize_seed_30(const uint8_t C[8][5]) {
    PackedCode8 best; best.fill(0xFFFF);
    static constexpr int p01[2][2] = {{0, 1}, {1, 0}};
    for (int c01 = 0; c01 < 2; ++c01)
    for (int im0 = 0; im0 < 6; ++im0)
    for (int im1 = 0; im1 < 6; ++im1) {
        uint8_t u0[8], u1[8];
        for (int r = 0; r < 8; ++r) {
            u0[r] = S3_MAPS[im0][C[r][p01[c01][0]]];
            u1[r] = S3_MAPS[im1][C[r][p01[c01][1]]];
        }
        for (int ipc = 0; ipc < 6; ++ipc) {
            const auto& pc = P234[ipc];
            for (int sw01 = 0; sw01 < 2; ++sw01)
            for (int sw23 = 0; sw23 < 8; ++sw23) {
                PackedCode8 cand;
                for (int r = 0; r < 8; ++r) {
                    uint8_t v2 = C[r][pc[0]], v3 = C[r][pc[1]], v4 = C[r][pc[2]];
                    if (sw01) { if (v2<2) v2^=1; if (v3<2) v3^=1; if (v4<2) v4^=1; }
                    if ((sw23&1) && v2>=2) v2^=1;
                    if ((sw23&2) && v3>=2) v3^=1;
                    if ((sw23&4) && v4>=2) v4^=1;
                    cand[r] = pack5(u0[r], u1[r], v2, v3, v4);
                }
                sort8(cand);
                if (cand < best) best = cand;
            }
        }
    }
    return best;
}

struct HalfSlice {
    uint16_t idx[4];
    uint8_t deg[4];
    uint32_t col_key;
    uint64_t hit1;
};

tuple<long long, long long, long long> count_partner_slices_mitm(const PackedCode8& S0, int k_max) {
    static constexpr int C1[10] = {0,0,0,0,1,1,1,2,2,3};
    static constexpr int C2[10] = {1,2,3,4,2,3,4,3,4,4};
    int d3_deg[8] = {};
    for (int i=0;i<8;++i) for (int k=i+1;k<8;++k) if (dist5_p(S0[i], S0[k]) == 3) { d3_deg[i]++; d3_deg[k]++; }
    int p0[10][16] = {};
    for (int r=0;r<8;++r) {
        uint8_t d[5]; for(int j=0;j<5;++j) d[j]=(S0[r]>>(8-2*j))&3;
        for(int p=0;p<10;++p) p0[p][(d[C1[p]]<<2)|d[C2[p]]]++;
    }
    vector<pair<int, int>> ones_tuples;
    for (int p=0;p<10;++p) for (int v=0;v<16;++v) if (p0[p][v] == 1 && ones_tuples.size() < 64) ones_tuples.push_back({p, v});
    int K1 = (int)ones_tuples.size();

    vector<uint16_t> surv;
    vector<uint8_t> surv_d2_S0;
    vector<uint64_t> surv_hit1;
    vector<uint32_t> surv_col_inc;
    for (uint16_t m = 0; m < 1024; ++m) {
        bool ok = true; int d2_to_S0 = 0;
        for (int r = 0; r < 8; ++r) {
            int dd = dist5_p(m, S0[r]);
            if (dd < ((d3_deg[r] >= k_max) ? 3 : 2)) { ok = false; break; }
            if (dd == 2) d2_to_S0++;
        }
        if (!ok || d2_to_S0 > k_max) continue;
        uint8_t d[5]; for(int j=0;j<5;++j) d[j]=(m>>(8-2*j))&3;
        for(int p=0;p<10;++p) if (p0[p][(d[C1[p]]<<2)|d[C2[p]]] >= 2) { ok = false; break; }
        if (!ok) continue;
        uint64_t h1 = 0;
        for (int b=0;b<K1;++b) if (((d[C1[ones_tuples[b].first]]<<2)|d[C2[ones_tuples[b].first]]) == ones_tuples[b].second) h1 |= (1ULL << b);
        uint32_t cinc = 0;
        for (int j=1;j<5;++j) cinc |= (1U << (2 * ((j - 1) * 4 + d[j])));
        surv.push_back(m); surv_d2_S0.push_back((uint8_t)d2_to_S0); surv_hit1.push_back(h1); surv_col_inc.push_back(cinc);
    }

    int N = (int)surv.size(), NW = (N + 63) / 64;
    vector<vector<uint64_t>> compat(N, vector<uint64_t>(NW, 0)), is_d3(N, vector<uint64_t>(NW, 0));
    vector<int> bkt[4];
    for (int i=0;i<N;++i) bkt[(surv[i] >> 8) & 3].push_back(i);
    for (int i=0;i<N;++i) for (int j=i+1;j<N;++j) {
        int dd = dist5_p(surv[i], surv[j]);
        if (dd < 3 || (surv_hit1[i] & surv_hit1[j])) continue;
        if (dd == 3) {
            if (surv_d2_S0[i] >= k_max || surv_d2_S0[j] >= k_max) continue;
            is_d3[i][j>>6] |= (1ULL << (j&63)); is_d3[j][i>>6] |= (1ULL << (i&63));
        }
        compat[i][j>>6] |= (1ULL << (j&63)); compat[j][i>>6] |= (1ULL << (i&63));
    }
    vector<uint64_t> bmask[4];
    for (int b=0;b<4;++b) { bmask[b].assign(NW, 0); for (int idx : bkt[b]) bmask[b][idx>>6] |= (1ULL << (idx&63)); }

    auto build_halves = [&](int bA, int bB) {
        vector<HalfSlice> out;
        const uint32_t EVEN32 = 0x55555555U;
        vector<uint64_t> m01(NW);
        for (size_t a=0; a<bkt[bA].size(); ++a) {
            int i0 = bkt[bA][a];
            for (size_t b=a+1; b<bkt[bA].size(); ++b) {
                int i1 = bkt[bA][b];
                if (!((compat[i0][i1>>6] >> (i1&63)) & 1)) continue;
                int e01 = (is_d3[i0][i1>>6] >> (i1&63)) & 1;
                int d0 = surv_d2_S0[i0] + e01, d1 = surv_d2_S0[i1] + e01;
                if (d0 > k_max || d1 > k_max) continue;
                uint32_t ck01 = surv_col_inc[i0] + surv_col_inc[i1];
                uint64_t h01 = surv_hit1[i0] | surv_hit1[i1];
                for (int w=0;w<NW;++w) {
                    uint64_t v = bmask[bB][w] & compat[i0][w] & compat[i1][w];
                    if (d0 == k_max) v &= ~is_d3[i0][w];
                    if (d1 == k_max) v &= ~is_d3[i1][w];
                    m01[w] = v;
                }
                for (int w2=0; w2<NW; ++w2) {
                    uint64_t mk2 = m01[w2];
                    while (mk2) {
                        int i2 = (w2<<6) | __builtin_ctzll(mk2); mk2 &= mk2 - 1;
                        uint32_t ck012 = ck01 + surv_col_inc[i2];
                        if (((ck012 & (ck012 >> 1)) & EVEN32) || (h01 & surv_hit1[i2])) continue;
                        int e02=(is_d3[i0][i2>>6]>>(i2&63))&1, e12=(is_d3[i1][i2>>6]>>(i2&63))&1;
                        int nd0=d0+e02, nd1=d1+e12, d2=surv_d2_S0[i2]+e02+e12;
                        if (nd0 > k_max || nd1 > k_max || d2 > k_max) continue;
                        uint64_t h012 = h01 | surv_hit1[i2];
                        for (int w3=w2; w3<NW; ++w3) {
                            uint64_t mk3 = m01[w3] & compat[i2][w3];
                            if (w3 == w2) mk3 &= ((i2&63)==63) ? 0ULL : (~0ULL << ((i2&63)+1));
                            if (nd0 == k_max) mk3 &= ~is_d3[i0][w3];
                            if (nd1 == k_max) mk3 &= ~is_d3[i1][w3];
                            if (d2 == k_max) mk3 &= ~is_d3[i2][w3];
                            while (mk3) {
                                int i3 = (w3<<6) | __builtin_ctzll(mk3); mk3 &= mk3 - 1;
                                uint32_t ck = ck012 + surv_col_inc[i3];
                                if (((ck & (ck >> 1)) & EVEN32) || (h012 & surv_hit1[i3])) continue;
                                int e03=(is_d3[i0][i3>>6]>>(i3&63))&1, e13=(is_d3[i1][i3>>6]>>(i3&63))&1, e23=(is_d3[i2][i3>>6]>>(i3&63))&1;
                                int f0=nd0+e03, f1=nd1+e13, f2=d2+e23, f3=surv_d2_S0[i3]+e03+e13+e23;
                                if (f0 > k_max || f1 > k_max || f2 > k_max || f3 > k_max) continue;
                                HalfSlice hs;
                                hs.idx[0]=(uint16_t)i0; hs.idx[1]=(uint16_t)i1; hs.idx[2]=(uint16_t)i2; hs.idx[3]=(uint16_t)i3;
                                hs.deg[0]=(uint8_t)f0; hs.deg[1]=(uint8_t)f1; hs.deg[2]=(uint8_t)f2; hs.deg[3]=(uint8_t)f3;
                                hs.col_key = ck; hs.hit1 = h012 | surv_hit1[i3];
                                out.push_back(hs);
                            }
                        }
                    }
                }
            }
        }
        return out;
    };

    auto tops = build_halves(0, 1);
    auto bots = build_halves(2, 3);
    sort(bots.begin(), bots.end(), [](const HalfSlice& a, const HalfSlice& b) { return a.col_key < b.col_key; });
    unordered_map<uint32_t, pair<int, int>> bot_range;
    bot_range.reserve(16384);
    for (int i=0; i<(int)bots.size(); ) {
        int j = i + 1;
        while (j < (int)bots.size() && bots[j].col_key == bots[i].col_key) ++j;
        bot_range[bots[i].col_key] = {i, j};
        i = j;
    }

    long long m_slices = 0;
    const uint32_t TARGET_COL = 0xAAAAAAAAU;
    for (const auto& tp : tops) {
        auto it = bot_range.find(TARGET_COL - tp.col_key);
        if (it == bot_range.end()) continue;
        auto [lo, hi] = it->second;
        int t0i=tp.idx[0], t1i=tp.idx[1], t2i=tp.idx[2], t3i=tp.idx[3];
        for (int bi = lo; bi < hi; ++bi) {
            const auto& bt = bots[bi];
            if (tp.hit1 & bt.hit1) continue;
            int b0i=bt.idx[0], b1i=bt.idx[1], b2i=bt.idx[2], b3i=bt.idx[3];
            if (!((compat[t0i][b0i>>6]>>(b0i&63))&1) || !((compat[t0i][b1i>>6]>>(b1i&63))&1) || !((compat[t0i][b2i>>6]>>(b2i&63))&1) || !((compat[t0i][b3i>>6]>>(b3i&63))&1)) continue;
            if (!((compat[t1i][b0i>>6]>>(b0i&63))&1) || !((compat[t1i][b1i>>6]>>(b1i&63))&1) || !((compat[t1i][b2i>>6]>>(b2i&63))&1) || !((compat[t1i][b3i>>6]>>(b3i&63))&1)) continue;
            if (!((compat[t2i][b0i>>6]>>(b0i&63))&1) || !((compat[t2i][b1i>>6]>>(b1i&63))&1) || !((compat[t2i][b2i>>6]>>(b2i&63))&1) || !((compat[t2i][b3i>>6]>>(b3i&63))&1)) continue;
            if (!((compat[t3i][b0i>>6]>>(b0i&63))&1) || !((compat[t3i][b1i>>6]>>(b1i&63))&1) || !((compat[t3i][b2i>>6]>>(b2i&63))&1) || !((compat[t3i][b3i>>6]>>(b3i&63))&1)) continue;
            int dt[4]={tp.deg[0],tp.deg[1],tp.deg[2],tp.deg[3]}, db[4]={bt.deg[0],bt.deg[1],bt.deg[2],bt.deg[3]};
            bool deg_ok = true;
            for (int a=0;a<4&&deg_ok;++a) for (int b=0;b<4;++b)
                if ((is_d3[tp.idx[a]][bt.idx[b]>>6]>>(bt.idx[b]&63))&1)
                    if (++dt[a] > k_max || ++db[b] > k_max) { deg_ok = false; break; }
            if (deg_ok) m_slices++;
        }
    }
    return {(long long)N, (long long)tops.size(), m_slices};
}

int main(int argc, char** argv) {
    string json_out_path = "";
    for (int i = 1; i + 1 < argc; ++i) {
        if (string(argv[i]) == "--json") json_out_path = argv[i + 1];
    }

    auto oa7 = prove_unique_additive_oa512_7();
    cout << "[Part 1: Additive OA(512, 7, 4, 4) Classification in " << oa7.elapsed_s << "s]\n";
    cout << "  PG(4,2) lines=" << oa7.num_pg42_lines << ", |Stab_{GL(5,2)}(L_0)|=" << oa7.stab_gl52_order
         << ", valid multisets=" << oa7.valid_multisets_with_L0 << " -> canonical GL(5,2) orbits=" << oa7.canonical_gl52_orbits << "\n";

    auto t1 = chrono::steady_clock::now();
    vector<array<uint8_t, 6>> col1_opts = {{{1,1,2,2,3,3}}, {{1,1,2,3,2,3}}, {{1,2,2,3,3,1}}};
    // Dynamically verify exact S_3-relabeling multiplicities of the 3 canonical col1 patterns across all 90 permutations of {1,1,2,2,3,3}:
    // Note: row pairs (0,1), (2,3), (4,5) have col0 = (1,1), (2,2), (3,3); permuting symbols {1,2,3} on col1 & swapping within each of the 3 row-pairs:
    //   - {1,1}, {2,2}, {3,3} (3 two-cycles): 6 perms of {1,2,3} * 1 = 6
    //   - one {a,a} and two {b,c},{b,c} (2-cycle + 4-cycle): 3 choices of fixed * 2 choices of img * 2^2 swaps = 24? Wait: count directly!
    int c1_mults[3] = {0, 0, 0};
    {
        array<uint8_t, 6> p = {1,1,2,2,3,3};
        do {
            // Count unordered pairs {{p[0],p[1]}, {p[2],p[3]}, {p[4],p[5]}}:
            int same_pairs = (p[0] == p[1]) + (p[2] == p[3]) + (p[4] == p[5]);
            if (same_pairs == 3) c1_mults[0]++;
            else if (same_pairs == 1) c1_mults[1]++;
            else c1_mults[2]++;
        } while (next_permutation(p.begin(), p.end()));
    }
    vector<array<uint8_t, 6>> colR_canon;
    {
        array<uint8_t, 6> p = {0,1,2,2,3,3};
        do {
            int f = 0; for (int i=0;i<6;++i) if (p[i]>=2) { f=p[i]; break; }
            if (f == 2) colR_canon.push_back(p);
        } while (next_permutation(p.begin(), p.end()));
    }

    uint8_t col0_fixed[6] = {1,1,2,2,3,3};
    long long raw_seeds_gauge = 0;
    map<PackedCode8, long long> orbs_all, orbs_caseI;

    for (size_t idx1 = 0; idx1 < col1_opts.size(); ++idx1) {
        const auto& c1 = col1_opts[idx1];
        long long w1 = c1_mults[idx1];
        for (size_t i2 = 0; i2 < colR_canon.size(); ++i2) {
            const auto& c2 = colR_canon[i2];
            uint8_t m3[8][3] = {{0,0,0},{0,0,1}};
            for (int r=0;r<6;++r){m3[2+r][0]=col0_fixed[r];m3[2+r][1]=c1[r];m3[2+r][2]=c2[r];}
            bool ok3 = true;
            for (int i=0;i<8&&ok3;++i) for(int k=i+1;k<8;++k)
                if ((m3[i][0]==m3[k][0])+(m3[i][1]==m3[k][1])+(m3[i][2]==m3[k][2])>2){ok3=false;break;}
            if (!ok3) continue;
            for (size_t i3 = i2; i3 < colR_canon.size(); ++i3) {
                const auto& c3 = colR_canon[i3];
                uint8_t col3[8] = {0,1,c3[0],c3[1],c3[2],c3[3],c3[4],c3[5]};
                bool ok4 = true;
                for (int i=0;i<8&&ok4;++i) for(int k=i+1;k<8;++k)
                    if ((m3[i][0]==m3[k][0])+(m3[i][1]==m3[k][1])+(m3[i][2]==m3[k][2])+(col3[i]==col3[k])>2){ok4=false;break;}
                if (!ok4) continue;
                for (size_t i4 = i3; i4 < colR_canon.size(); ++i4) {
                    const auto& c4 = colR_canon[i4];
                    uint8_t C[8][5] = {{0,0,0,0,0},{0,0,1,1,1}};
                    for(int r=0;r<6;++r){C[2+r][0]=col0_fixed[r];C[2+r][1]=c1[r];C[2+r][2]=c2[r];C[2+r][3]=c3[r];C[2+r][4]=c4[r];}
                    bool ok5 = true; int d3_deg[8] = {};
                    for(int i=0;i<8&&ok5;++i) for(int k=i+1;k<8;++k){
                        int d=0; for(int j=0;j<5;++j) d+=(C[i][j]!=C[k][j]);
                        if (d<3){ok5=false;break;}
                        if (d==3){d3_deg[i]++;d3_deg[k]++;}
                    }
                    if (ok5) {
                        long long mult_perm = (i2 == i3 && i3 == i4) ? 1 : ((i2 == i3 || i3 == i4) ? 3 : 6);
                        long long wt = w1 * mult_perm;
                        raw_seeds_gauge += wt;
                        auto can = canonicalize_seed_30(C);
                        orbs_all[can] += wt;
                        bool le1 = true; for (int r=0;r<8;++r) if (d3_deg[r] > 1) le1 = false;
                        if (le1) orbs_caseI[can] += wt;
                    }
                }
            }
        }
    }
    double dt_seeds = chrono::duration<double>(chrono::steady_clock::now() - t1).count();

    auto t2 = chrono::steady_clock::now();
    auto [n_surv0, n_top0, n_sl0] = count_partner_slices_mitm(orbs_caseI.begin()->first, 1);
    double dt_mitm = chrono::duration<double>(chrono::steady_clock::now() - t2).count();

    cout << "[Part 2: Split (3,0) Seed Orbits in " << dt_seeds << "s]\n";
    cout << "  Gauge-fixed raw seeds=" << raw_seeds_gauge << " -> Canonical orbits=" << orbs_all.size()
         << " | Case I (k_max==1) orbits=" << orbs_caseI.size() << "\n";
    cout << "  Case I Seed #0 MITM (" << dt_mitm << "s): surv=" << n_surv0 << ", half_slices=" << n_top0
         << ", valid_8x5_partner_slices=" << n_sl0 << "\n";

    if (!json_out_path.empty()) {
        ofstream out(json_out_path);
        out << "{\n";
        out << "  \"additive_oa512_7_classification\": {\n";
        out << "    \"pg42_lines\": " << oa7.num_pg42_lines << ",\n";
        out << "    \"stab_gl52_L0_order\": " << oa7.stab_gl52_order << ",\n";
        out << "    \"valid_7line_multisets_with_L0\": " << oa7.valid_multisets_with_L0 << ",\n";
        out << "    \"canonical_gl52_orbits\": " << oa7.canonical_gl52_orbits << ",\n";
        out << "    \"weight_enumerator\": [";
        for (int i = 0; i < 8; ++i) out << oa7.weight_enumerator[i] << (i < 7 ? ", " : "");
        out << "]\n";
        out << "  },\n";
        out << "  \"split_3_0_d3_seed_classification\": {\n";
        out << "    \"gauge_fixed_raw_seeds\": " << raw_seeds_gauge << ",\n";
        out << "    \"canonical_seed_orbits\": " << orbs_all.size() << ",\n";
        out << "    \"case_I_kmax1_orbits\": " << orbs_caseI.size() << ",\n";
        out << "    \"case_I_seed0_surviving_words\": " << n_surv0 << ",\n";
        out << "    \"case_I_seed0_half_slices\": " << n_top0 << ",\n";
        out << "    \"case_I_seed0_partner_8x5_slices\": " << n_sl0 << "\n";
        out << "  }\n";
        out << "}\n";
    }
    return 0;
}
