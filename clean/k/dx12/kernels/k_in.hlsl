// SPDX-License-Identifier: GPL-3.0-only
// D3D12 port of model K's exact tiled input-stage kernels (clean/k/kernels/k_io.hip ki_tiled_body, HIP build
// k_io_exact.co = WGK_IN_EXACT, wave64; spec 42 sections 3-8). WrongGPU's own code.
//
// One workgroup of 256 lanes per 8 x 8 base positions: lane 4 b + k is display position k of base position b. The
// workgroup first stages the 24 x 24 render-colour footprint of its tile in LDS (Y, Co, Cg, phi(Y) and the HDR weight
// omega per render pixel), then each lane does its display position's 4 fine positions (reprojected colour history,
// motion with the nearest-depth rule, hidden-history position), the 3 x 3 colour neighbourhood (mean, box, phi), the
// disagreement score, the own sample's luma channel, and the hidden-history sample; the 4 display positions of a base
// position exchange their hidden-history samples by two lane swaps (xor 1, xor 2: within groups of 4 lanes, so the
// wave size does not matter; wave64 as the HIP build) and add them in HIP's order. Writes x0 [Bh][Bw][16] FP16.
// Reset frames: only the own sample's channel 0 (channels 1 = 0 's, 2 and 3 zero), no LDS.
//
// Arithmetic: exactly the HIP kernel's operations in its order (k_io.hip has contraction off and every fma written
// out), with the exact path of WGK_IN_EXACT: log2 / 2^x correctly rounded (kf_log2 / kf_exp2, k_fp.hlsli, with their
// binary64 fallback: extended doubles), every division and reciprocal correctly rounded (wg_div; HIP's a / b and
// 1.0f / x), FP16 rounding to nearest even (wg_f2h; never the driver's (half), which rounds toward zero). Where the
// D3D12 compiler could merge two of HIP's roundings (a product by the uniform kappa or rho, a constant chain), the
// intermediate goes through kf_opq (k_fp.hlsli). FP32 denormals are flushed here (HIP keeps them): none occur in the
// port checks' frames (clean/k/dx12/k_port_check.py).
//
// Kernels (the names the runtime launches; runtime_k.cpp selects k_in_tiled_uniform when input_uniforms_safe accepts
// the frame's FP32 values, else k_in_tiled, which computes the same KiHost on the GPU):
//   kx/k_in_tiled_uniform   KInUniformParams (KInParams + KiHost)
//   kx/k_in_tiled           KInParams
//   kx/k_in_tiled_direct    the same kernel for the native executor (rs=direct, model K's direct I/O: colour / depth /
//                           motion from the game's textures t0 / t1 / t2, k_frame.hlsli kio_texel / kio_motion /
//                           kio_depth; WG_DIRECT_TEXTURES); the uniform form has no direct form (the native executor has
//                           no host frame values)
// The exact D3D12 tiled launches use KInParams.cpre for the packed S transfer table.
// @wg-kernel kx/k_in_tiled_uniform co=k_io_exact.co block=256 wave=64 args=s248:p4.b128.p5.b48 defines=K_UNIFORM=1
// @wg-kernel kx/k_in_tiled co=k_io_exact.co block=256 wave=64 args=s200:p4.b128.p5
// @wg-kernel kx/k_in_tiled_direct co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s200:p4.b128.p5 rs=direct defines=WG_DIRECT_TEXTURES=1
// The _color forms (HIP k_in_tiled_color[_uniform]) also write the output colour taps (stored tap and filter-tap value T of
// spec 43 4.2 / 5.3: k_out_color's results) for the render pixels the workgroup owns, from the colour texels the tile
// stage loads anyway: the runtime then skips the separate k_out_color launch. K_COLOR; same bits as k_out_color (below).
// @wg-kernel kx/k_in_tiled_color_uniform co=k_io_exact.co entry=k_in_tiled_uniform block=256 wave=64 args=s264:p4.b128.p7.b48 defines=K_UNIFORM=1,K_COLOR=1
// @wg-kernel kx/k_in_tiled_color co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 defines=K_COLOR=1
// @wg-kernel kx/k_in_tiled_color_direct co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 rs=direct defines=WG_DIRECT_TEXTURES=1,K_COLOR=1
// The kxs tag is the pre-breakpoint exact S fallback. Its HIP forms are identical to those under kx.
// @wg-kernel kxs/k_in_tiled_uniform co=k_io_exact.co block=256 wave=64 args=s248:p4.b128.p5.b48 defines=K_UNIFORM=1,KI_EXACT_S=1
// @wg-kernel kxs/k_in_tiled co=k_io_exact.co block=256 wave=64 args=s200:p4.b128.p5 defines=KI_EXACT_S=1
// @wg-kernel kxs/k_in_tiled_direct co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s200:p4.b128.p5 rs=direct defines=WG_DIRECT_TEXTURES=1,KI_EXACT_S=1
// The __a1 forms: the opt-in close approximation a1 (runtime option k_approx=a1, never the default): log2 / 2^x /
// divisions on the transcendental unit (hlsl/k_in_common.hlsli KI_HWMATH); not byte-identical to HIP.
// @wg-kernel kx/k_in_tiled_uniform__a1 co=k_io_exact.co entry=k_in_tiled_uniform block=256 wave=64 args=s248:p4.b128.p5.b48 defines=K_UNIFORM=1,KI_HWMATH=1
// @wg-kernel kx/k_in_tiled__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s200:p4.b128.p5 defines=KI_HWMATH=1
// @wg-kernel kx/k_in_tiled_direct__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s200:p4.b128.p5 rs=direct defines=WG_DIRECT_TEXTURES=1,KI_HWMATH=1
// @wg-kernel kx/k_in_tiled_color_uniform__a1 co=k_io_exact.co entry=k_in_tiled_uniform block=256 wave=64 args=s264:p4.b128.p7.b48 defines=K_UNIFORM=1,K_COLOR=1,KI_HWMATH=1
// @wg-kernel kx/k_in_tiled_color__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 defines=K_COLOR=1,KI_HWMATH=1
// @wg-kernel kx/k_in_tiled_color_direct__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 rs=direct defines=WG_DIRECT_TEXTURES=1,K_COLOR=1,KI_HWMATH=1
// The tiled28 and tiled33 forms: the _color__a1 kernels with a 28 x 28 tile (a render size up to 0.80 x the output) or a
// 33 x 33 tile (up to 1.0), the largest footprints there (tests/test_k_tile_footprint.py). A reset frame reads no tile and
// runs the 24 x 24 forms above at every size.
// @wg-kernel kx/k_in_tiled28_color_uniform__a1 co=k_io_exact.co entry=k_in_tiled_uniform block=256 wave=64 args=s264:p4.b128.p7.b48 defines=K_UNIFORM=1,K_COLOR=1,KI_HWMATH=1,KI_TILE=28
// @wg-kernel kx/k_in_tiled28_color__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 defines=K_COLOR=1,KI_HWMATH=1,KI_TILE=28
// @wg-kernel kx/k_in_tiled28_color_direct__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 rs=direct defines=WG_DIRECT_TEXTURES=1,K_COLOR=1,KI_HWMATH=1,KI_TILE=28
// @wg-kernel kx/k_in_tiled33_color_uniform__a1 co=k_io_exact.co entry=k_in_tiled_uniform block=256 wave=64 args=s264:p4.b128.p7.b48 defines=K_UNIFORM=1,K_COLOR=1,KI_HWMATH=1,KI_TILE=33
// @wg-kernel kx/k_in_tiled33_color__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 defines=K_COLOR=1,KI_HWMATH=1,KI_TILE=33
// @wg-kernel kx/k_in_tiled33_color_direct__a1 co=k_io_exact.co entry=k_in_tiled block=256 wave=64 args=s216:p4.b128.p7 rs=direct defines=WG_DIRECT_TEXTURES=1,K_COLOR=1,KI_HWMATH=1,KI_TILE=33
#include "wg_platform.hlsli"
#ifndef K_UNIFORM
#define K_UNIFORM 0
#endif
#ifndef WG_DIRECT_TEXTURES
#define WG_DIRECT_TEXTURES 0
#endif
#ifndef K_COLOR
#define K_COLOR 0
#endif
#if WG_DIRECT_TEXTURES
#include "native_direct.hlsli"
#endif
#ifndef KI_HWMATH
#define KI_HWMATH 0
#endif
#ifndef KI_TILE
#define KI_TILE 24   // the tile's side in render pixels
#endif
// KI_SGPR: hoist frame-uniform motion factors (sp_x, sp_y, of_x, of_y) once per wave in SGPRs instead of
// recomputing dfold (KIO_M16 / direct) 4x inside ki_fine.
#define KI_SGPR (!KI_HWMATH)
#include "k_fp.hlsli"
#include "k_frame.hlsli"

WG_ARGS_BEGIN
    K_ARGS_FRAME_IN
    K_ARGS_IN_PTRS
#if K_COLOR
    uint P_ctap, P_ctapT;   // KInColorParams: the output colour taps (stored tap [rh][rw] x 8 bytes, T [rh][rw] x 2 bytes)
#endif
#if K_UNIFORM
    K_ARGS_HOST
#endif
WG_ARGS_END

float3 kf_opq3(float3 x) { return asfloat(asuint(x) ^ kf_opq_z_); }

#if !KI_HWMATH && !defined(KI_EXACT_S)
#define KI_TILED_PACKED_S 1
#define KI_TILED_PHI_LOG2 1
#endif
#include "k_in_common.hlsli"

#if defined(KI_TILED_PACKED_S)
#define KI_TILED_CHANNEL uint
#define KI_TILED_S(z, table) ki_tiled_S_bits(z, table)
#define KI_TILED_STORE ki_store_tiled_x0
#else
#define KI_TILED_CHANNEL float
#define KI_TILED_S(z, table) ki_S(z)
#define KI_TILED_STORE ki_store_x0
#endif

struct KiTiledTap {
    float4 cv;  // Y, Co, Cg, phi(Y)
    float om;   // HDR weight max(1 / (Y + 1), 1e-4); 1 for LDR (A = fma(1, v, A) is HIP's A + v, one rounding of the sum)
};
KiTiledTap ki_tiled_tap_from_raw(KFrameIn F, float4 c)
{
    const float3 rgb = ki_rgb(F, c);
    float Y, Co, Cg;
    kio_ycocg(rgb.x, rgb.y, rgb.z, Y, Co, Cg);
    const bool hdr = (F.flags & KIO_HDR) != 0;
    KiTiledTap r;
    r.cv = float4(Y, Co, Cg, ki_phi(Y, hdr));
    r.om = hdr ? kf_max(ki_rcp(Y + 1.0f), kf_bits(0x38D1B717u)) : 1.0f;
    return r;
}
KiTiledTap ki_tiled_tap(KFrameIn F, int rx, int ry) { return ki_tiled_tap_from_raw(F, kio_color(F, rx, ry)); }
#if K_COLOR
// The colour texel of the tile stage with its alpha: the buffer forms' kio_color already holds it; the direct form's
// kio_texel returns alpha 0 (the input stage reads RGB only), the output colour taps need the texel's own alpha
// (k_out.hlsl: k_out_color_direct's Load, a missing alpha channel reads 1). Same texel as kio_color (rx, ry: render coordinates).
float4 ki_color_texel(KFrameIn F, int rx, int ry)
{
#if WG_DIRECT_TEXTURES
    return native_direct_color_tex.Load(int3((int)nd_rx + kio_tap(rx, 0, F.cbx, F.rw), (int)nd_ry + kio_tap(ry, 0, F.cby, F.rh), 0));
#else
    return kio_color(F, rx, ry);
#endif
}
// k_out.hlsli ko_color_tap (k_out_color) on a raw colour texel, operation for operation: the stored tap (Y, Co, Cg, A) as
// 2 x 2 FP16 bits and the filter-tap value T. The FP32 products by the uniform kappa and the encode factor e keep their
// opaque barriers (kf_opq: so the shared factors are not regrouped), every FP32 -> FP16 step is the hardware conversion
// (ki_f2h, nearest even; k_out.hlsli ko_f2h): outside every divergent branch, as the driver channel requires. A wave
// runs it on all its lanes or not at all (the tile loop and the wave's ownership test are uniform), the store alone is
// predicated.
void ki_color_tap(KFrameIn F, float4 c, out uint2 tap, out uint tT)
{
    const bool hdr = (F.flags & KIO_HDR) != 0;
    float Y, Co, Cg;
    kio_ycocg(max(c.x, 0.0f), max(c.y, 0.0f), max(c.z, 0.0f), Y, Co, Cg);
    const float kY = kf_pm(F.kappa, Y), kCo = kf_pm(F.kappa, Co), kCg = kf_pm(F.kappa, Cg);
    uint hY, hCo, hCg;
    [branch] if (hdr) {
        const float e = kio_encode(kY);
        hY = ki_f2h(kY * e);
        hCo = ki_f2h(kCo * e);
        hCg = ki_f2h(kCg * e);
    } else {
        hY = ki_f2h(kY);
        hCo = ki_f2h(kCo);
        hCg = ki_f2h(kCg);
    }
    tap = uint2(hY | (hCo << 16), hCg | (ki_f2h(c.w) << 16));
    const float kL = kf_pm(F.kappa, kio_luma_fma(max(c.x, 0.0f), max(c.y, 0.0f), max(c.z, 0.0f)));
    float vT = kL;
    [branch] if (hdr) vT = kL * kio_encode(kL);
    tT = ki_f2h(vT);
}
#endif
KI_TILED_CHANNEL ki_tiled_ch0(KFrameIn F, int rx, int ry, uint table)
{
    const float3 rgb = ki_rgb(F, kio_color(F, rx, ry));
    const bool hdr = (F.flags & KIO_HDR) != 0;
    const float Yc = kio_luma_fma(rgb.x, rgb.y, rgb.z);
    return KI_TILED_S(ki_T(F.lam * ki_L(Yc, hdr)), table);
}
// HIP ki_tiled_transpose: lane bit 0 / bit 1 swaps through ds_bpermute (wg_xor = WaveReadLaneAt(lane ^ d))
float4 ki_tiled_transpose(float4 v, int lane)
{
    const bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0;
    const float x = wg_xor(b0 ? v.x : v.y, 1u), y = wg_xor(b0 ? v.z : v.w, 1u);
    const float4 a = float4(b0 ? x : v.x, b0 ? v.y : x, b0 ? y : v.z, b0 ? v.w : y);
    const float z = wg_xor(b1 ? a.x : a.z, 2u), w = wg_xor(b1 ? a.y : a.w, 2u);
    return float4(b1 ? z : a.x, b1 ? w : a.y, b1 ? a.z : z, b1 ? a.w : w);
}

#if KI_SGPR
// Wave-uniform motion factors folded once per wave and held in SGPRs (same operations & order as ki_fine).
KiHost ki_host_fold_sgpr(KFrameIn F, KiHost k)
{
#if WG_DIRECT_TEXTURES
    const bool mvlo = (F.flags & KIO_MVLO) != 0;
    k.sp_x = ki_dsp(F.sx, nd_msx, F.W, mvlo ? F.rw : F.W);
    k.sp_y = ki_dsp(F.sy, nd_msy, F.H, mvlo ? F.rh : F.H);
    k.of_x = ki_dmo(F.mox, nd_mox, nd_msx);
    k.of_y = ki_dmo(F.moy, nd_moy, nd_msy);
#else
    k.of_x = F.mox;
    k.of_y = F.moy;
    [branch] if ((F.flags & KIO_M16) != 0) {
        const bool mvlo = (F.flags & KIO_MVLO) != 0;
        k.sp_x = ki_dsp(F.sx, F.rmsx, F.W, mvlo ? F.rw : F.W);
        k.sp_y = ki_dsp(F.sy, F.rmsy, F.H, mvlo ? F.rh : F.H);
        k.of_x = ki_dmo(F.mox, F.rmox, F.rmsx);
        k.of_y = ki_dmo(F.moy, F.rmoy, F.rmsy);
    }
#endif
    k.xi_x = WaveReadLaneFirst(k.xi_x);
    k.xi_y = WaveReadLaneFirst(k.xi_y);
    k.a_x = WaveReadLaneFirst(k.a_x);
    k.a_y = WaveReadLaneFirst(k.a_y);
    k.h_x = WaveReadLaneFirst(k.h_x);
    k.h_y = WaveReadLaneFirst(k.h_y);
    k.g_x = WaveReadLaneFirst(k.g_x);
    k.g_y = WaveReadLaneFirst(k.g_y);
    k.sp_x = WaveReadLaneFirst(k.sp_x);
    k.sp_y = WaveReadLaneFirst(k.sp_y);
    k.mp_x = WaveReadLaneFirst(k.mp_x);
    k.mp_y = WaveReadLaneFirst(k.mp_y);
    k.of_x = WaveReadLaneFirst(k.of_x);
    k.of_y = WaveReadLaneFirst(k.of_y);
    return k;
}
#endif

groupshared float4 tile_cv[KI_TILE * KI_TILE];
groupshared float tile_om[KI_TILE * KI_TILE];

#if K_UNIFORM
WG_KERNEL(k_in_tiled_uniform)
#else
WG_KERNEL(k_in_tiled)
#endif
{
    WG_SETUP();
    KF_SETUP();
    KInParams P0;
    K_LOAD_IN_PARAMS(P0)
    const KInParams P = ki_params(P0);
    KFrameIn F = P.f;
    F.kappa = WaveReadLaneFirst(F.kappa);
    F.rho = WaveReadLaneFirst(F.rho);
    F.lam = WaveReadLaneFirst(F.lam);
#if K_UNIFORM
    KiHost hk0;
    K_LOAD_HOST(hk0)
#if KI_SGPR
    const KiHost hk = ki_host_fold_sgpr(F, hk0);
#else
    const KiHost hk = hk0;
#endif
#elif KI_SGPR
    const KiHost hk = ki_host_fold_sgpr(F, ki_host(F));
#else
    const KiHost hk = ki_host(F);
#endif
    const int lane = (int)wg_lane_id();
    const int tiles_x = (F.Bw + 7) / 8, tile = (int)wg_block_id();
    const int bx0 = WaveReadLaneFirst((tile % tiles_x) * 8), by0 = WaveReadLaneFirst((tile / tiles_x) * 8);
    const int bx = bx0 + ((lane >> 2) & 7), by = by0 + (lane >> 5);
    const int id = by * F.Bw + bx;
    const bool active = bx < F.Bw && by < F.Bh;
    const bool hdr = (F.flags & KIO_HDR) != 0;
    const float c1e4 = kf_bits(0x38D1B717u);
    KI_TILED_CHANNEL ch0 = 0, ch1 = 0;
    float ch3 = 0.0f;
    float4 hid = 0.0f;
    if ((F.flags & KIO_RESET) != 0) {
        if (active) {
            const int k = lane & 3;
            const int u = 2 * bx + (k & 1), v = 2 * by + (k >> 1);
            const int ofx = 2 * u + 1 - (v & 1), ofy = 2 * v + (u & 1);
            const int rx = (int)kf_R(F.jx + kf_fma((float)ofx + 0.5f, hk.a_x, -0.5f));
            const int ry = (int)kf_R(F.jy + kf_fma((float)ofy + 0.5f, hk.a_y, -0.5f));
            const KI_TILED_CHANNEL h = ki_tiled_ch0(F, rx, ry, P.cpre);
            KI_TILED_STORE(P.x0, id, k, h, h, 0.0f, 0.0f);
        }
        return;
    }
    const int tx0 = WaveReadLaneFirst(ki_max(ki_min((int)kf_R(F.jx + kf_fma((float)(4 * bx0 + 1), hk.a_x, -0.5f)) - 1, F.rw - 1), 0));
    const int ty0 = WaveReadLaneFirst(ki_max(ki_min((int)kf_R(F.jy + kf_fma((float)(4 * by0 + 1), hk.a_y, -0.5f)) - 1, F.rh - 1), 0));
#if K_COLOR
    // HIP ki_tiled_body<true>: the render pixels this workgroup owns are those below the next workgroup's tile origin
    // (consecutive origins partition the render image); the raw producer coordinates are tested, so the replicated clamp
    // loads never store twice
    const int own_x1 = WaveReadLaneFirst(bx0 + 8 < F.Bw ? ki_max(ki_min((int)kf_R(F.jx + kf_fma((float)(4 * (bx0 + 8) + 1), hk.a_x, -0.5f)) - 1, F.rw - 1), 0) : F.rw);
    const int own_y1 = WaveReadLaneFirst(by0 + 8 < F.Bh ? ki_max(ki_min((int)kf_R(F.jy + kf_fma((float)(4 * (by0 + 8) + 1), hk.a_y, -0.5f)) - 1, F.rh - 1), 0) : F.rh);
#endif
    // The part of the KI_TILE x KI_TILE tile this workgroup reads: up to the right / lower neighbour of its last colour centre
    // (cx of u = 2 (bx0 + 7) + 1, the largest 2 u + 1 = 4 bx0 + 31; cx and cy grow with u and v), and in the _color forms
    // at least every render pixel it owns. About 30 a_x + 4 columns: 33 at native, 24 at Quality, ~19 at Performance,
    // ~14 at Ultra Performance. A tap outside it takes the consumer's uncached form (ki_tiled_tap, the same value), so the extent
    // decides speed only, never a result.
    int tw = ki_max(ki_min((int)kf_R(F.jx + kf_fma((float)(4 * bx0 + 31), hk.a_x, -0.5f)) + 2 - tx0, KI_TILE), 1);
    int th = ki_max(ki_min((int)kf_R(F.jy + kf_fma((float)(4 * by0 + 31), hk.a_y, -0.5f)) + 2 - ty0, KI_TILE), 1);
#if K_COLOR
    tw = ki_max(tw, ki_min(own_x1 - tx0, KI_TILE));
    th = ki_max(th, ki_min(own_y1 - ty0, KI_TILE));
#endif
    tw = WaveReadLaneFirst(tw);
    th = WaveReadLaneFirst(th);
    // row = floor(q / tw) as ((q + 0.5) / tw) in FP32: (q + 0.5) / tw lies at least 1 / 66 from an integer for q < 1152
    // and tw <= 33, far above the product's rounding error, so the truncation is exact
    const float rtw = WaveReadLaneFirst(1.0f / (float)tw);
    // the loop runs whole waves (tw * th rounded up to 64) so a wave calls ki_color_tap on all its lanes or none, as
    // ki_color_tap requires; lanes past tw * th compute a clamped texel and store nothing (the tiles of 24, 28
    // and 33 round up to 576, 832 and 1152, the row formula's bound above)
    const int tn = tw * th, tn64 = (tn + 63) & ~63;
    [loop] for (int q = lane; q < tn64 + (int)kf_opq_z_; q += 256) {
        const int qy = (int)(((float)q + 0.5f) * rtw), qx = q - qy * tw;
        const int raw_x = tx0 + qx, raw_y = ty0 + qy;
        const int rx = ki_min(raw_x, F.rw - 1), ry = ki_min(raw_y, F.rh - 1);
#if K_COLOR
        const float4 craw = ki_color_texel(F, rx, ry);
        const KiTiledTap value = ki_tiled_tap_from_raw(F, craw);
        // the stored taps only in waves that own a pixel of this pass (a wave of halo pixels alone computed them and
        // dropped them all); the test is wave-uniform, so ki_color_tap's conversions stay outside divergent branches
        const bool own = q < tn && raw_x < own_x1 && raw_y < own_y1;
        [branch] if (WaveActiveAnyTrue(own)) {
            uint2 ctap;
            uint ctT;
            ki_color_tap(F, craw, ctap, ctT);
            if (own) {
                const uint cid = (uint)(raw_y * F.rw + raw_x);
                wg_mem.Store2(((P_ctap >> 3) + cid) << 3, ctap);
                wg_st16(P_ctapT, cid * 2u, ctT);
            }
        }
#else
        const KiTiledTap value = ki_tiled_tap_from_raw(F, kio_color(F, rx, ry));
#endif
        if (q < tn) {
            tile_cv[qy * KI_TILE + qx] = value.cv;   // the KI_TILE-wide layout the readers index
            tile_om[qy * KI_TILE + qx] = value.om;
        }
    }
    wg_barrier_lds();
    if (active) {
        const int u = 2 * bx + (lane & 1), v = 2 * by + ((lane >> 1) & 1);
        // colour neighbourhood first, then each fine position scored as it is produced (the same per-position
        // operations and the same order of the D sum as HIP; nothing of a fine position stays live but the own
        // sample's Yh, nx, ny)
        const int cx = (int)kf_R(F.jx + kf_fma((float)(2 * u + 1), hk.a_x, -0.5f));
        const int cy = (int)kf_R(F.jy + kf_fma((float)(2 * v + 1), hk.a_y, -0.5f));
        float3 A = 0.0f, lo = 0.0f, hi = 0.0f;
        const bool all_cached = tw >= 3 && th >= 3 && (uint)(cx - 1 - tx0) < (uint)(tw - 2) && (uint)(cy - 1 - ty0) < (uint)(th - 2) &&
                                cx >= 1 && cx <= F.rw - 2 && cy >= 1 && cy <= F.rh - 2;
        [branch] if (all_cached) {
            const int l0 = (cy - ty0) * KI_TILE + (cx - tx0);
            [unroll] for (int ddy = -1; ddy <= 1; ++ddy) {
                [unroll] for (int ddx = -1; ddx <= 1; ++ddx) {
                    const int idx_l = l0 + ddy * KI_TILE + ddx;
                    const float4 cv = tile_cv[idx_l];
                    const float om = tile_om[idx_l];
                    A = float3(kf_fma(om, cv.x, A.x), kf_fma(om, cv.y, A.y), kf_fma(om, cv.z, A.z));
                    const float3 val = cv.xyz * cv.w;
                    const bool first = ddx == -1 && ddy == -1;
                    lo = first ? val : min(lo, val);
                    hi = first ? val : max(hi, val);
                }
            }
        } else {
            [loop] for (int ddy = -1; ddy <= 1 + (int)kf_opq_z_; ++ddy) {
                [loop] for (int ddx = -1; ddx <= 1 + (int)kf_opq_z_; ++ddx) {
                    const int rx = kio_tap(cx, ddx, 0, F.rw), ry = kio_tap(cy, ddy, 0, F.rh);
                    const int lx = rx - tx0, ly = ry - ty0;
                    const bool cached = (uint)lx < (uint)tw && (uint)ly < (uint)th;
                    float4 cv;
                    float om;
                    [branch] if (cached) {
                        cv = tile_cv[ly * KI_TILE + lx];
                        om = tile_om[ly * KI_TILE + lx];
                    } else {  // defensive, as HIP: a footprint wider than the tile (the runtime's guard prevents it)
                        const KiTiledTap fb = ki_tiled_tap(F, rx, ry);
                        cv = fb.cv;
                        om = fb.om;
                    }
                    A = float3(kf_fma(om, cv.x, A.x), kf_fma(om, cv.y, A.y), kf_fma(om, cv.z, A.z));   // LDR: om = 1
                    const float3 val = cv.xyz * cv.w;
                    const bool first = ddx == -1 && ddy == -1;
                    lo = first ? val : min(lo, val);
                    hi = first ? val : max(hi, val);
                }
            }
        }
        float3 mu = A * kf_bits(0x3DE38E39u);   // rounded before 1 - mu (the ISA keeps the products: no kf_opq)
        if (hdr) {
            const float den = kf_max(1.0f - mu.x, c1e4);
            const KfDivPrep den_p = kf_div_prep(den);
            mu = float3(kf_div_prepared(mu.x, den_p), kf_div_prepared(mu.y, den_p), kf_div_prepared(mu.z, den_p));
        }
        const float pm = ki_phi(mu.x, hdr);
        const float3 mp = kf_pm3(mu, (float3)pm);
        const float3 eta = 0.5f * (hi - lo);
        const float3 nu = float3(kf_fma(hi.x - lo.x, 8.0f, 1.0f), kf_fma(hi.y - lo.y, 8.0f, 1.0f), kf_fma(hi.z - lo.z, 8.0f, 1.0f));
        const bool nu_pos_fin = (((asuint(nu.x) >> 23) & 255u) - 1u < 254u) &&
                                (((asuint(nu.y) >> 23) & 255u) - 1u < 254u) &&
                                (((asuint(nu.z) >> 23) & 255u) - 1u < 254u) &&
                                nu.x > 0.0f && nu.y > 0.0f && nu.z > 0.0f;
        const int oq = (1 - (v & 1)) + 2 * (u & 1);  // (2u + 1 - (v mod 2), 2v + (u mod 2)) as a fine position index
        // fine positions of the display position, in the order (2u, 2v), (2u+1, 2v), (2u, 2v+1), (2u+1, 2v+1)
        bool valid = true;
        float D = 0.0f, own_hx = 0.0f, own_nx = 0.0f, own_ny = 0.0f;
        [loop] for (int q = 0; q < 4 + (int)kf_opq_z_; ++q) {
            const KiFine fq = ki_fine(P, hk, 2 * u + (q & 1), 2 * v + (q >> 1));
            valid = valid && fq.valid;
            const float ph = ki_phi(fq.h.x, hdr);
            const float3 g = max(abs(mp - kf_pm3(fq.h, (float3)ph)) - eta, 0.0f);
            float score = 0.0f;
            [branch] if (!(g.x == 0.0f && g.y == 0.0f && g.z == 0.0f && nu_pos_fin)) {
                const float dx = (g.x == 0.0f && nu_pos_fin) ? g.x : ki_div(g.x, nu.x);
                const float dy = (g.y == 0.0f && nu_pos_fin) ? g.y : ki_div(g.y, nu.y);
                const float dz = (g.z == 0.0f && nu_pos_fin) ? g.z : ki_div(g.z, nu.z);
                score = kf_min(kf_fma(dz, 0.5f, kf_fma(dx, 2.0f, 0.5f * dy)), 1.0f);
            }
            D = D + score;
            if (q == oq) {
                own_hx = fq.h.x;
                own_nx = fq.nx;
                own_ny = fq.ny;
            }
        }
        D = D * 0.25f;
        // own sample
        const int ofx = 2 * u + 1 - (v & 1), ofy = 2 * v + (u & 1);
        const int rx = (int)kf_R(F.jx + kf_fma((float)ofx + 0.5f, hk.a_x, -0.5f));
        const int ry = (int)kf_R(F.jy + kf_fma((float)ofy + 0.5f, hk.a_y, -0.5f));
        ch0 = ki_tiled_ch0(F, rx, ry, P.cpre);
        const float4 hs = kio_bilinear4(P.Hh, F.Bw, F.Bh, own_nx, own_ny);
        hid = valid ? hs : 0.0f;
        // channel 1 is channel 0's function of Yh, and Yh = Yc without a valid history: then it equals channel 0
        ch1 = valid ? KI_TILED_S(ki_T(F.lam * ki_L(own_hx, hdr)), P.cpre) : ch0;
        const float d3 = valid ? D : 0.0f;
        ch3 = kf_finite(d3) ? d3 : 0.0f;
    }
    const float4 hs = ki_tiled_transpose(hid, lane);
    if (!active) return;
    float hsum = (hs.x + hs.w) + (hs.y + hs.z);
    hsum = hsum * 0.25f;
    const int k_out = lane & 3;
    KI_TILED_STORE(P.x0, id, k_out, ch0, ch1, kf_finite(hsum) ? hsum : 0.0f, ch3);
}
