// SPDX-License-Identifier: GPL-3.0-only
// Phase-split forms of model K's wide encoder and decoder stages (k_stagew4_e4 / _d4), the way
// k_block_split.hlsl splits stage m. WrongGPU's own code. D3D12 only: the same arithmetic as the one-launch kernels
// (kernels/k_block_wide.hlsl, hlsl/k_wide.hlsli; HIP: k_block_wide.co), whose one workgroup of 4 NG waves per window runs
// every phase of the stage in sequence. At 1440p output e4 and d4 (NG = 4) have 15 .. 24 windows: at most 24 of the card's compute units
// busy, each running one window's dependent chain of weight loads and WMMAs, and the 16-wave workgroup caps a wave at 192
// VGPRs (the one launch spills registers). Here the window's phases run as launches spread over many more
// small workgroups, joined by the dispatch boundaries (the device's UAV barrier between launches):
//   encoder (e4): k_split_e4_attn (window, head) -> Z; k_split_e4_wo (window, output tile) -> X1, A; k_split_e4_w1
//       (window, two hidden tiles) -> H; k_split_e4_w2 (window, output tile): x2 stored for the real positions of the block
//       output map, and x2 (real positions) or 0 (positions outside the map) -> XS; k_split_e4_merge (window, merge output
//       tile, one wave): the 2x2 merge from XS.
//   decoder (d4): k_split_d4_expand (window, four expand tiles): XS = f16(e + S), the expanded input plus the skip map, for
//       every window member; then k_split_d4_attn, _wo, _w1, _w2 as the encoder's, reading the block input x from XS (the
//       window's own rows) instead of the map; no merge.
// The template takes any wide stage shape with 4 heads (KW_C 96 or 128; the declarations below are the NG = 4 stages e4 and
// d4, the ones the runtime selects). Lanes: wave wv of a 128-lane workgroup holds the window's tokens 16 wv .. 16 wv + 15 (lane: token
// 16 wv + lane % 16, channel half lane / 16), as k_stagew<NG>_*. Exactness: every accumulator is the same chain of
// v_wmma_f32_16x16x16_f16 with the same A / B operands in the same order from the same initial value as in the one-launch
// kernel (expand: bias, then kt; q / k / v over kt; scores bias then ct; z over st; Wo over the z tiles 0 .. DT - 1 in
// order (the one-launch kernel's rounds of NG heads, in order); W1 over kt; W2 over the hidden tiles 0 .. HT - 1; merge:
// bias, then kt 0 .. KTM - 1), and every FP16 value handed between the phases (f16(e + S), z, x1, a, h, x2 or its 0) is
// the FP16 value the one-launch kernel keeps in LDS or registers at that point (the driver's RNE matrix conversion, then
// the same FP16 operations in the same operand order): the output bytes are the one launch's. The helpers (normalization
// operations, softmax polynomial and weights, activation, mirror) are k_wide.hlsli's and k_smx.hlsli's, unchanged; this
// file includes them and changes neither (the softmax self-check digest of the existing kernels covers their text).
// Selected only by the runtime option k_split_wide (on by default for e4 and d4 on the native device, off with k_split_wide=off; KRuntime::split_wide in clean/k/runtime/runtime_k.cpp).
// Scratch (FP16, per window w and token t; the runtime's split_wide_ buffers): Z [w][64][DT 16], X1 / A / XS [w][64][C],
// H [w][64][HT 16]. Arguments: KBlkParams by value (s184:p19.b32, the stage's own), then the five scratch pointers.
// @wg-kernel k_split_e4_attn co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_attn defines=KS_PHASE=1,KW_C=128,KW_HEADS=4,KW_IN=0,KW_CIN=128,KW_CNEXT=160,KW_NG=4
// @wg-kernel k_split_e4_attn__rodd co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_attn defines=K_SMX=1,KS_PHASE=1,KW_C=128,KW_HEADS=4,KW_IN=0,KW_CIN=128,KW_CNEXT=160,KW_NG=4
// @wg-kernel k_split_e4_wo co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_wo defines=KS_PHASE=2,KW_C=128,KW_HEADS=4,KW_IN=0,KW_CIN=128,KW_CNEXT=160,KW_NG=4
// @wg-kernel k_split_e4_w1 co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_w1 defines=KS_PHASE=3,KW_C=128,KW_HEADS=4,KW_IN=0,KW_CIN=128,KW_CNEXT=160,KW_NG=4
// @wg-kernel k_split_e4_w2 co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_w2 defines=KS_PHASE=4,KW_C=128,KW_HEADS=4,KW_IN=0,KW_CIN=128,KW_CNEXT=160,KW_NG=4
// @wg-kernel k_split_e4_merge co=k_block_wide.co block=32 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_merge defines=KS_PHASE=5,KW_C=128,KW_HEADS=4,KW_IN=0,KW_CIN=128,KW_CNEXT=160,KW_NG=4
// @wg-kernel k_split_d4_expand co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_expand defines=KS_PHASE=0,KW_C=128,KW_HEADS=4,KW_IN=1,KW_CIN=160,KW_CNEXT=0,KW_NG=4
// @wg-kernel k_split_d4_attn co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_attn defines=KS_PHASE=1,KW_C=128,KW_HEADS=4,KW_IN=1,KW_CIN=160,KW_CNEXT=0,KW_NG=4
// @wg-kernel k_split_d4_attn__rodd co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_attn defines=K_SMX=1,KS_PHASE=1,KW_C=128,KW_HEADS=4,KW_IN=1,KW_CIN=160,KW_CNEXT=0,KW_NG=4
// @wg-kernel k_split_d4_wo co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_wo defines=KS_PHASE=2,KW_C=128,KW_HEADS=4,KW_IN=1,KW_CIN=160,KW_CNEXT=0,KW_NG=4
// @wg-kernel k_split_d4_w1 co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_w1 defines=KS_PHASE=3,KW_C=128,KW_HEADS=4,KW_IN=1,KW_CIN=160,KW_CNEXT=0,KW_NG=4
// @wg-kernel k_split_d4_w2 co=k_block_wide.co block=128 wave=32 args=s184:p19.b32,p,p,p,p,p entry=ks_w2 defines=KS_PHASE=4,KW_C=128,KW_HEADS=4,KW_IN=1,KW_CIN=160,KW_CNEXT=0,KW_NG=4
#ifndef KW_LD_A16
#define KW_LD_A16 1   // 16-byte aligned loads (hlsl/k_wide.hlsli)
#endif
#include "wg_platform.hlsli"

WG_ARGS_BEGIN
    uint P_x, P_skip, P_y, P_merged, P_head, P_g1, P_g2, P_wqkv, P_mix, P_wo, P_bo, P_w1, P_b1, P_w2, P_b2, P_wa, P_ba,
         P_wz, P_bz;                                   // pointers (arena offsets; 0 = null)
    int P_w, P_h, P_ox, P_oy, P_nwx, P_nwy, P_cw, P_ch;
    uint P_sz, P_sx1, P_sa, P_sh, P_sxs;               // the split scratch: Z, X1, A, H, XS
WG_ARGS_END

#include "k_wide.hlsli"
#include "k_smx.hlsli"

#if KW_HEADS != 4 || !((KW_IN == 0 && KW_CNEXT > 0) || (KW_IN == 1 && KW_CNEXT == 0))
#error "k_block_split_wide.hlsl: 4 heads; an encoder (map input, merge) or a decoder (expand input, no merge) only"
#endif

#define KS_T4 (4 * KW_C / 16)                          // HT = KTM = TOT of k_wide.hlsli, for the preprocessor
#ifndef KS_RD
#define KS_RD 20                                       // weight ring depth of the q / k / v chains (attention)
#endif
#ifndef KS_B2
#if KS_T4 % 16 == 0
#define KS_B2 16                                       // W2 products per fenced operand batch (w2; HT = 32)
#else
#define KS_B2 12                                       // (HT = 24)
#endif
#endif
#ifndef KS_HB
#define KS_HB 2                                        // hidden tiles per workgroup (w1)
#endif
#ifndef KS_BM
#define KS_BM KS_B2                                    // merge products per fenced operand batch (merge; KTM = HT)
#endif
// The runtime's grids (runtime_k.cpp split_wide) are HEADS, KT, HT / KS_HB, KT, NTM (encoders) and TOT / 4 (a decoder's
// expand) per window: a change of KS_HB must change that launch too.
#if KS_T4 % KS_B2 != 0 || KS_T4 % KS_HB != 0 || KS_T4 % KS_BM != 0 || KS_T4 % 4 != 0
#error "k_block_split_wide.hlsl: KS_B2, KS_HB and KS_BM must divide HT = KTM = TOT = 4 KW_C / 16, and so must 4"
#endif

// Operand fence (k_block_split.hlsl): a phase loads a product group's operands, XORs one word of each into f and XORs
// KS_FENCE(f) into its first operand; kw_zero() is 0 at run time but unknown to the compiler, so every load is issued
// before the group's first product and waited once. No bit of any operand changes.
#define KS_FENCE(f) ((f) & kw_zero())

static const int SA = 2 * KT * 3;                      // q / k / v products of one head
static const int NHG = HT / KS_HB;                     // hidden-tile groups of a window

// The lane's window geometry (as kw_stage): token t, the mirrored member it reads, whether it is a real position.
struct KsLane {
    uint lane, lane8;
    int wv, n16, hh, t, gx, gy;
    bool real;
    uint mtok;
};
KsLane ks_lane(int win)
{
    KsLane L;
    const uint tid = wg_lane_id();
    L.lane = tid & 31u;
    L.lane8 = L.lane * 8u;
    L.wv = wg_uniform((int)(tid >> 5));
    L.n16 = (int)(L.lane & 15u);
    L.hh = (int)(L.lane >> 4);
    L.t = 16 * L.wv + L.n16;
    const int wa = win % P_nwx, wb = win / P_nwx;
    L.gx = 8 * wa - P_ox + (L.t & 7);
    L.gy = 8 * wb - P_oy + (L.t >> 3);
    L.real = L.gx >= 0 && L.gx < P_w && L.gy >= 0 && L.gy < P_h;
    L.mtok = (uint)(kw_mirror(L.gy, P_h) * P_w + kw_mirror(L.gx, P_w));   // mirrored member (spec 41)
    return L;
}

// scratch element offsets (halfs) of token t of window win, channel half hh
uint ks_zrow(int win, int t, int hh) { return (uint)((win * 64 + t) * DT * 16 + 8 * hh); }
uint ks_crow(int win, int t, int hh) { return (uint)((win * 64 + t) * KW_C + 8 * hh); }
uint ks_hrow(int win, int t, int hh) { return (uint)((win * 64 + t) * HT * 16 + 8 * hh); }

// The block input x of the lane's token, channels e + 8 hh .. e + 8 hh + 7 (e a multiple of 16): e4 reads the map at the
// mirrored member (k_stagew<NG>_e*'s n and residual loads); a decoder reads XS, where its expand phase stored f16(e + S)
// of the member (the value k_stagew<NG>_d* forms from its LDS and the skip map, kw_add8 in the same operand order).
uint4 ks_ldx(KsLane L, int win, uint e)
{
#if KW_IN == 0
    return kw_ldg(P_x, L.mtok * KW_C + 8u * (uint)L.hh + e);
#else
    return kw_ldg(P_sxs, ks_crow(win, L.t, L.hh) + e);
#endif
}

#if KS_PHASE == 0
// ---- k_split_d*_expand: one (window, four of the TOT expand output tiles; wave wv: tile 4 (group) + wv) --------------
// k_stagew<NG>_d* step 1: e = Wa y + ba over the KTI input tiles of the coarse token (jr, jc) (lane % 16), rounded once
// (kw_out); the tile's 16 channels c0 .. of sub-position sp feed window member ft; XS[ft] = f16(e + S[member ft]).
static const int NXG = TOT / 4;
WG_KERNEL(ks_expand)
{
    WG_SETUP();
    const int bid = (int)wg_block_id();
    const int win = bid / NXG;
    const uint tid = wg_lane_id();
    const uint lane = tid & 31u;
    const int wv = wg_uniform((int)(tid >> 5));
    const int tt = 4 * (bid % NXG) + wv;
    const int n16 = (int)(lane & 15u), hh = (int)(lane >> 4);
    const int wa = win % P_nwx, wb = win / P_nwx;
    const int jr = n16 >> 2, jc = n16 & 3;
    const int cr = (8 * wb - P_oy) / 2 + jr, cc = (8 * wa - P_ox) / 2 + jc;   // even offsets: exact halves
    const uint yc = (uint)((kw_mirror(cr, P_ch) * P_cw + kw_mirror(cc, P_cw)) * KW_CIN + 8 * hh);
    const uint wab = P_wa + 2u * ((uint)(tt * KTI * 256) + lane * 8u);   // fragment kt at + 512 kt
    uint4 yb[KTI], wf[KTI];
    [unroll] for (int kt0 = 0; kt0 < KTI; ++kt0) {
        wf[kt0] = kw_ld128(wab, (uint)(kt0 * 512));
        yb[kt0] = kw_ldg(P_x, yc + 16u * kt0);
    }
    uint4 ba = kw_ldg(P_ba, (uint)(16 * tt + 8 * hh));
    uint f = ba.x;                                                     // (the chain starts with the last loads)
    [unroll] for (int kt1 = 0; kt1 < KTI; ++kt1) f ^= wf[kt1].x ^ yb[kt1].x;
    ba.x ^= KS_FENCE(f);
    v8f e = kw_widen8(ba);
    [unroll] for (int kt = 0; kt < KTI; ++kt) e = kw_mma(wf[kt], yb[kt], e);
    const int sp = (16 * tt) / KW_C, c0 = 16 * tt - sp * KW_C;         // output tile tt of 4C: sub-position sp, channels c0
    const int ft = (2 * jr + (sp >> 1)) * 8 + 2 * jc + (sp & 1);       // the window member this sub-position feeds
    const int gx = 8 * wa - P_ox + (ft & 7), gy = 8 * wb - P_oy + (ft >> 3);
    const uint sk = (uint)(kw_mirror(gy, P_h) * P_w + kw_mirror(gx, P_w)) * KW_C + 8u * (uint)hh + (uint)c0;
    kw_stg(P_sxs, ks_crow(win, ft, hh) + (uint)c0, kw_add8(kw_out(e), kw_ldg(P_skip, sk)));   // f16(e + S)
}
#endif

#if KS_PHASE == 1
// ---- k_split_*_attn: one (window, head) --------------------------------------------------------------------------------
// LDS: K [64 tokens][4 chunks] and VT [32 channels][8 chunks] of the head, 16-byte chunks xor-swizzled (k_wide.hlsli's
// NG = 4 layout of one group); 8 KB.
groupshared uint4 ks_lds[512];
uint ks_kidx(int row, int c) { return (uint)(row * 4 + (c ^ (row & 3))) & 511u; }
uint ks_vidx(int row, int c) { return (uint)(256 + row * 8 + (c ^ (row & 7))) & 511u; }

static uint ksA_qkv;
// product s = (ct KT + kt) 3 + {q, k, v} of the head's q / k / v chains (k_block_wide.hlsl's stream order of a round)
uint4 ks_wq(int s) { return kw_ld128(ksA_qkv, (uint)(((s % 3) * 2 * KT + s / 3) * 512)); }
#define KS_TAKE(s) rg[(s) % KS_RD]
#define KS_NEXT(s) { if ((s) + KS_RD < SA) rg[(s) % KS_RD] = ks_wq((s) + KS_RD); }

WG_KERNEL(ks_attn)
{
    WG_SETUP();
    const int bid = (int)wg_block_id();
    const int win = bid / KW_HEADS, hd = bid % KW_HEADS;
    const KsLane L = ks_lane(win);
    const int t = L.t, wv = L.wv, n16 = L.n16, hh = L.hh;
    ksA_qkv = P_wqkv + 2u * ((uint)(hd * 3 * 2 * KT * 256) + L.lane8);
    uint4 rg[KS_RD];

    // the block input (all channels of the token) and g1, then the weight ring
    uint4 n[KT];
    uint4 g1v[KT];
    {
        [unroll] for (int kt = 0; kt < KT; ++kt) n[kt] = ks_ldx(L, win, 16u * kt);
        [unroll] for (int kt4 = 0; kt4 < KT; ++kt4) g1v[kt4] = kw_ldg(P_g1, (uint)(16 * kt4 + 8 * hh));
        [unroll] for (int s0 = 0; s0 < KS_RD; ++s0) rg[s0] = ks_wq(s0);
        uint f = 0u;                                                   // (the chain starts with the last loads)
        [unroll] for (int s1 = KS_RD - 1; s1 >= 0; --s1) f ^= rg[s1].x;
        [unroll] for (int kt5 = KT - 1; kt5 >= 0; --kt5) f ^= g1v[kt5].x ^ n[kt5].x;
        n[0].x ^= KS_FENCE(f);                                         // the input, g1 and the ring in one wait
    }

    // normalization (k_block_wide.hlsl step 1): s = f16(sum f16(x^2)), r = f16(rsq(s)); s = 0 gives r = 0
    {
        float ss = 0.0f;
        [unroll] for (int kt = 0; kt < KT; ++kt) {
            const uint4 sq = kw_opq4(kw_mul8(n[kt], n[kt]));
            [unroll] for (uint i = 0; i < 4; ++i) {
                ss += f16tof32(sq[i] & 0xffffu);
                ss += f16tof32(sq[i] >> 16);
            }
        }
        ss += wg_xor16(ss);
        const uint s16 = wg_f2h(ss);
        const uint r16 = (s16 & 0x7fffu) == 0u ? 0u : wg_f2h(rsqrt(f16tof32(s16)));
        const uint4 rv = kw_splat8(r16);
        [unroll] for (int kt = 0; kt < KT; ++kt)
            n[kt] = kw_mul8(n[kt], kw_mulo8(rv, g1v[kt]));
    }

    // q, k, v^T of head hd (k_block_wide.hlsl step 2, the head's group of the one round)
    uint4 q[2], kk[2], vv[2];
    [unroll] for (int ct = 0; ct < 2; ++ct) {
        v8f aq = wg_splat(0.0f), ak = wg_splat(0.0f), av = wg_splat(0.0f);
        [unroll] for (int kt = 0; kt < KT; ++kt) {
            const int s = (ct * KT + kt) * 3;
            aq = kw_mma(KS_TAKE(s), n[kt], aq);
            KS_NEXT(s);
            ak = kw_mma(KS_TAKE(s + 1), n[kt], ak);
            KS_NEXT(s + 1);
            av = kw_mma(n[kt], KS_TAKE(s + 2), av);
            KS_NEXT(s + 2);
        }
        q[ct] = kw_out(aq);
        kk[ct] = kw_out(ak);
        vv[ct] = kw_out(av);
    }
    const uint mrow = (uint)((hd * 64 + t) * 64 + 8 * hh);
    uint4 bm[4];
    [unroll] for (int st0 = 0; st0 < 4; ++st0) bm[st0] = kw_ldg(P_mix, mrow + 16u * st0);
    [unroll] for (int ct1 = 0; ct1 < 2; ++ct1) {
        ks_lds[ks_kidx(t, 2 * ct1 + hh)] = kk[ct1];                    // K[token t][channels]
        ks_lds[ks_vidx(16 * ct1 + n16, 2 * wv + hh)] = vv[ct1];        // VT[channel][tokens]
    }
    wg_barrier_lds();   // K / VT of the head complete

    // scores^T = K q + B, the clamped polynomial, softmax weights A (k_block_wide.hlsl, the same order)
    uint4 pa[4];
    {
        uint4 kf[4][2];
        [unroll] for (int st = 0; st < 4; ++st)
            [unroll] for (int ct = 0; ct < 2; ++ct) kf[st][ct] = ks_lds[ks_kidx(16 * st + n16, 2 * ct + hh)];
        v8f sc[4];
        [unroll] for (int st1 = 0; st1 < 4; ++st1) sc[st1] = kw_widen8(bm[st1]);
        [unroll] for (int ct = 0; ct < 2; ++ct)
            [unroll] for (int st2 = 0; st2 < 4; ++st2) sc[st2] = kw_mma(kf[st2][ct], q[ct], sc[st2]);
        uint4 gg[4];
        [unroll] for (int st5 = 0; st5 < 4; ++st5) gg[st5] = kw_softpoly8(kw_out(sc[st5]));
        float w[4][8];
        float sum = 0.0f;
        [unroll] for (int st3 = 0; st3 < 4; ++st3)
            [unroll] for (int j = 0; j < 8; ++j) {
                w[st3][j] = exp2(f16tof32((gg[st3][j >> 1] >> (16 * (j & 1))) & 0xffffu));   // v_exp_f32
                sum += w[st3][j];
            }
        sum += wg_xor16(sum);
        const float inv = rcp(sum);                                                           // v_rcp_f32
        [unroll] for (int st4 = 0; st4 < 4; ++st4) pa[st4] = k_smx_weights8(w[st4], inv);
    }
    // z_h^T = VT A^T (the two channel tiles' chains interleaved, each over st) -> Z tiles 2 hd, 2 hd + 1
    {
        uint4 vf[2][4];
        [unroll] for (int ct = 0; ct < 2; ++ct)
            [unroll] for (int st = 0; st < 4; ++st) vf[ct][st] = ks_lds[ks_vidx(16 * ct + n16, 2 * st + hh)];
        v8f az[2];
        az[0] = wg_splat(0.0f);
        az[1] = wg_splat(0.0f);
        [unroll] for (int st = 0; st < 4; ++st)
            [unroll] for (int ct2 = 0; ct2 < 2; ++ct2) az[ct2] = kw_mma(vf[ct2][st], pa[st], az[ct2]);
        const uint zr = ks_zrow(win, t, hh) + (uint)(32 * hd);
        kw_stg(P_sz, zr, kw_out(az[0]));
        kw_stg(P_sz, zr + 16u, kw_out(az[1]));
    }
}
#endif

#if KS_PHASE == 2
// ---- k_split_*_wo: one (window, output tile ot) --------------------------------------------------------------------
WG_KERNEL(ks_wo)
{
    WG_SETUP();
    const int bid = (int)wg_block_id();
    const int win = bid / KT, ot = bid % KT;
    const KsLane L = ks_lane(win);
    const int hh = L.hh;
    const uint wo = P_wo + 2u * ((uint)(ot * DT * 256) + L.lane8);   // fragment dt at + 512 dt
    const uint zr = ks_zrow(win, L.t, hh);
    uint4 wf[DT], zf[DT];
    [unroll] for (int d0 = 0; d0 < DT; ++d0) {
        wf[d0] = kw_ld128(wo, (uint)(d0 * 512));
        zf[d0] = kw_ldg(P_sz, zr + 16u * d0);
    }
    const uint4 xr = ks_ldx(L, win, 16u * ot);
    const uint4 g2v = kw_ldg(P_g2, (uint)(16 * ot + 8 * hh));
    uint4 bo = kw_ldg(P_bo, (uint)(16 * ot + 8 * hh));
    uint f = bo.x ^ xr.x ^ g2v.x;                                    // (the chain starts with the last loads)
    [unroll] for (int d1 = 0; d1 < DT; ++d1) f ^= wf[d1].x ^ zf[d1].x;
    bo.x ^= KS_FENCE(f);
    v8f yacc = kw_widen8(bo);
    [unroll] for (int dt = 0; dt < DT; ++dt) yacc = kw_mma(wf[dt], zf[dt], yacc);
    const uint4 x1 = kw_add8(xr, kw_out(yacc));                     // x1 = f16(x + y)
    const uint cr = ks_crow(win, L.t, hh) + 16u * ot;
    kw_stg(P_sx1, cr, x1);
    kw_stg(P_sa, cr, kw_mul8(x1, g2v));                               // a = f16(x1 g2)
}
#endif

#if KS_PHASE == 3
// ---- k_split_*_w1: one (window, KS_HB hidden tiles) ---------------------------------------------------------------
WG_KERNEL(ks_w1)
{
    WG_SETUP();
    const int bid = (int)wg_block_id();
    const int win = bid / NHG, h0 = (bid % NHG) * KS_HB;
    const KsLane L = ks_lane(win);
    const int hh = L.hh;
    const uint w1 = P_w1 + 2u * ((uint)(h0 * KT * 256) + L.lane8);   // hidden tile h0 + m, kt: + 512 (m KT + kt)
    const uint cr = ks_crow(win, L.t, hh);
    uint4 a[KT];
    uint4 wf[KS_HB][KT];
    [unroll] for (int kt0 = 0; kt0 < KT; ++kt0) {
        [unroll] for (int m0 = 0; m0 < KS_HB; ++m0) wf[m0][kt0] = kw_ld128(w1, (uint)((m0 * KT + kt0) * 512));
        a[kt0] = kw_ldg(P_sa, cr + 16u * kt0);
    }
    uint4 b1v[KS_HB];
    [unroll] for (int m4 = 0; m4 < KS_HB; ++m4) b1v[m4] = kw_ldg(P_b1, (uint)(16 * (h0 + m4) + 8 * hh));
    uint f = 0u;                                                       // (the chain starts with the last loads)
    [unroll] for (int m5 = 0; m5 < KS_HB; ++m5) f ^= b1v[m5].x;
    [unroll] for (int kt1 = KT - 1; kt1 >= 0; --kt1) {
        f ^= a[kt1].x;
        [unroll] for (int m3 = KS_HB - 1; m3 >= 0; --m3) f ^= wf[m3][kt1].x;
    }
    v8f p[KS_HB];
    [unroll] for (int m1 = 0; m1 < KS_HB; ++m1) {
        b1v[m1].x ^= KS_FENCE(f);
        p[m1] = kw_widen8(b1v[m1]);
    }
    [unroll] for (int kt = 0; kt < KT; ++kt)                           // the hidden tiles' chains interleaved, each over kt
        [unroll] for (int m = 0; m < KS_HB; ++m) p[m] = kw_mma(wf[m][kt], a[kt], p[m]);
    const uint hr = ks_hrow(win, L.t, hh);
    [unroll] for (int m2 = 0; m2 < KS_HB; ++m2) kw_stg(P_sh, hr + (uint)(16 * (h0 + m2)), kw_act8(kw_out(p[m2])));
}
#endif

#if KS_PHASE == 4
// ---- k_split_*_w2: one (window, output tile ot) ---------------------------------------------------------------------
// The chain over the HT hidden tiles in batches of KS_B2 products, each batch's operands (W2 fragment (j, ot), h fragment
// of hidden tile j) loaded and fenced before its first product. An encoder also hands x2 to its merge: XS = x2 at the
// real positions, 0 outside the map (k_stagew<NG>_e* writes the same to its LDS before the merge).
static const int NB2 = HT / KS_B2;
WG_KERNEL(ks_w2)
{
    WG_SETUP();
    const int bid = (int)wg_block_id();
    const int win = bid / KT, ot = bid % KT;
    const KsLane L = ks_lane(win);
    const int hh = L.hh;
    const uint w2 = P_w2 + 2u * ((uint)(ot * 256) + L.lane8);        // hidden tile j: + 512 j KT
    const uint hb = P_sh + 2u * ks_hrow(win, L.t, hh);                // hidden tile j: + 32 j
    const uint cr = ks_crow(win, L.t, hh) + 16u * ot;
    const uint4 x1 = kw_ldg(P_sx1, cr);
    uint4 b2v = kw_ldg(P_b2, (uint)(16 * ot + 8 * hh));
    v8f acc;
    [unroll] for (int b = 0; b < NB2; ++b) {                          // the hidden tiles 0 .. HT - 1, in order
        uint4 rw[KS_B2], rh[KS_B2];
        [unroll] for (int j0 = 0; j0 < KS_B2; ++j0) {
            rw[j0] = kw_ld128(w2, (uint)((b * KS_B2 + j0) * KT * 512));
            rh[j0] = kw_ld128(hb, (uint)((b * KS_B2 + j0) * 32));
        }
        uint f = b == 0 ? b2v.x ^ x1.x : 0u;
        [unroll] for (int j1 = 0; j1 < KS_B2; ++j1) f ^= rw[j1].x ^ rh[j1].x;
        if (b == 0) {                                                 // the bias after the fence: no early wait on it
            b2v.x ^= KS_FENCE(f);
            acc = kw_widen8(b2v);
        } else {
            rh[0].x ^= KS_FENCE(f);
        }
        [unroll] for (int j = 0; j < KS_B2; ++j) acc = kw_mma(rw[j], rh[j], acc);
    }
    const uint4 x2 = kw_pin(kw_add8(x1, kw_out(acc)));   // x2 = f16(x1 + f16(W2 h + b2)), before the divergent store
#if KW_CNEXT > 0
    kw_stg(P_sxs, cr, L.real ? x2 : uint4(0u, 0u, 0u, 0u));          // the merge's input (members outside the map: 0)
#endif
    if (L.real && P_y != 0u) kw_stg(P_y, (uint)((L.gy * P_w + L.gx) * KW_C + 8 * hh) + 16u * ot, x2);
}
#endif

#if KS_PHASE == 5
// ---- k_split_e*_merge: one (window, merge output tile tt), one wave ------------------------------------------------
// k_stagew<NG>_e*'s merge of the window's 16 groups (lane % 16 = group (gr, gc): window rows 2 gr, 2 gr + 1, columns 2 gc,
// 2 gc + 1): f16(Wm concat(TL, TR, BL, BR) + bm) over kt 0 .. KTM - 1, product kt reading member ft's 16 channels c0 ..
// (sub-position sp) from XS, in batches of KS_BM fenced products.
static const int NBM = KTM / KS_BM;
WG_KERNEL(ks_merge)
{
    WG_SETUP();
    const int bid = (int)wg_block_id();
    const int win = bid / NTM, tt = bid % NTM;
    const uint lane = wg_lane_id() & 31u;
    const int n16 = (int)(lane & 15u), hh = (int)(lane >> 4);
    const int wa = win % P_nwx, wb = win / P_nwx;
    const int gr = n16 >> 2, gc = n16 & 3;
    const int mw = (P_w + 1) / 2, mh = (P_h + 1) / 2;
    const int my = (8 * wb - P_oy) / 2 + gr, mx = (8 * wa - P_ox) / 2 + gc;
    const bool inside = my >= 0 && my < mh && mx >= 0 && mx < mw;
    const uint mo = inside ? (uint)((my * mw + mx) * KW_CNEXT + 8 * hh) : 0u;
    const uint wz = P_wz + 2u * ((uint)(tt * KTM * 256) + lane * 8u);  // fragment kt at + 512 kt
    uint4 bz = kw_ldg(P_bz, (uint)(16 * tt + 8 * hh));
    v8f mm;
    [unroll] for (int b = 0; b < NBM; ++b) {                           // kt 0 .. KTM - 1, in order
        uint4 rw[KS_BM], rb[KS_BM];
        [unroll] for (int j0 = 0; j0 < KS_BM; ++j0) {
            const int k2 = b * KS_BM + j0;
            const int sp = (16 * k2) / KW_C, c0 = 16 * k2 - sp * KW_C;
            const int ft = (2 * gr + (sp >> 1)) * 8 + 2 * gc + (sp & 1);
            rw[j0] = kw_ld128(wz, (uint)(k2 * 512));
            rb[j0] = kw_ldg(P_sxs, ks_crow(win, ft, hh) + (uint)c0);
        }
        uint f = b == 0 ? bz.x : 0u;
        [unroll] for (int j1 = 0; j1 < KS_BM; ++j1) f ^= rw[j1].x ^ rb[j1].x;
        if (b == 0) {
            bz.x ^= KS_FENCE(f);
            mm = kw_widen8(bz);
        } else {
            rb[0].x ^= KS_FENCE(f);
        }
        [unroll] for (int j = 0; j < KS_BM; ++j) mm = kw_mma(rw[j], rb[j], mm);
    }
    const uint4 mo16 = kw_pin(kw_out(mm));   // computed before the divergent store (kw_pin)
    if (inside) kw_stg(P_merged, mo + 16u * tt, mo16);
}
#endif
