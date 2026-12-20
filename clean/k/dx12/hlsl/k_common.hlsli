// SPDX-License-Identifier: GPL-3.0-only
// Model K network helpers for the D3D12 ports: the HLSL counterpart of clean/k/kernels/k_common.h (WrongGPU's own code),
// with the same names (wgk_*) and the same bits as the HIP kernels built from it (gfx1201, k_block.co: WGK_PAIR_CVT = 1,
// WGK_ASM_CLAMP = 1, FP32 accumulation; KAcc<true>'s FP16-accumulating product is wgk_mma16, for the Fast __h kernels).
//
// Include AFTER the kernel's WG_ARGS_END: the opaque zero below reads the runtime constant wg_grid_.
//
// Types: a fragment of 8 FP16 values (HIP v8h) is a uint4, element i in dword i / 2, low half first; an FP32
// accumulator (HIP v8f) is the platform's v8f. WMMA layout and lane mapping as in k_common.h: weights = A operand
// (rows = output channels), tokens = B operand (columns = tokens); lane l holds column l % 16 and the 8 contiguous
// K elements 8 (l / 16) + 0..7; the gfx12 accumulator rows d_row(l / 16, 0..7) = 8 (l / 16) + 0..7 (the packer
// absorbs any other order, k_pack.py; the v^T product with swapped operands relies on this gfx12 layout as in HIP).
//
// Exactness on this driver (clean/dx12/hlsl/wg_math.hlsli, clean/dx12/README.md "Driver exceptions"):
//  * FP16 elementwise operations are native half2 operations (v_pk_mul_f16 / v_pk_add_f16 / v_pk_max_num_f16 ...,
//    each one IEEE FP16 operation rounded to nearest even, FP16 denormals kept), exactly the packed operations of the
//    HIP kernels (k_common.h: contraction off, one rounding per operation). The driver may fuse an FP16 multiply with a
//    following add (v_fma_mix) or regroup multiplication chains even under -Gis, so every FP16 result that feeds
//    another floating-point operation goes through an opaque zero (wgk_opq: x ^ (wg_grid_ >> 31), 0 at run time and
//    not provable by the compiler): the next operation sees an integer result and cannot fuse with or regroup it.
//  * FP32 -> FP16 of whole accumulator fragments (wgk_round8, HIP v_cvt_f16_f32 + v_fma_mixhi_f16 x * 1 + -0, round to
//    nearest even) is the driver's matrix conversion (op 0x32, RNE; the plain f32tof16 / (half) casts round toward
//    zero on this driver). Its input is always a WMMA result or an integer-made value (nothing to fold into it).
//    Scalars: wg_f2h (software RNE).
//  * Driver channel calls (WMMA, conversion) only in wave-uniform control flow, with branchless neighbours.
#pragma once

#include "k_smx.hlsli"

// ---- the opaque zero and half2 views ---------------------------------------------------------------------------------
// wgk_zero() is 0 at run time (grids < 2^31) and unknown to the compiler; wgk_opq xors it into BOTH halves of a packed
// pair (x 0x10001): with the plain 0 / 1 value the driver proved the high half's xor zero and dropped it (then fused
// that half's multiply and add into v_pk_fma_f16).
uint wgk_zero() { return wg_grid_ >> 31; }
#if defined(KB_F16) && KB_F16
// the Fast FP16-accumulating forms (KB_F16; never Exact) round as the driver chooses: no barriers there (vkd3d-proton /
// ACO keeps the operations apart anyway: the same Fast output, measured, with fewer instructions)
uint wgk_opq(uint v) { return v; }
uint4 wgk_opq4(uint4 v) { return v; }
#else
uint wgk_opq(uint v) { return v ^ (wgk_zero() * 0x10001u); }
uint4 wgk_opq4(uint4 v) { return v ^ (wgk_zero() * 0x10001u); }
#endif
half2 wgk_h2(uint u) { return asfloat16(uint16_t2((uint16_t)(u & 0xffffu), (uint16_t)(u >> 16))); }
uint wgk_u(half2 h) { uint16_t2 v = asuint16(h); return (uint)v.x | ((uint)v.y << 16); }
half2 wgk_c2(uint h) { return wgk_h2((h & 0xffffu) * 0x10001u); }   // splatted FP16 constant (bits; no cast rounding)
// The exact FP16 product behind the opaque barrier in ONE instruction: fma(a, b, -0.0 ^ zero) per half. At run time the
// addend is -0.0 in both halves (the opaque zero is 0), and fma(a, b, -0) = RN(a b) for every input: the exact product
// is rounded once as the multiply rounds it, a zero product keeps its sign (+0 + -0 = +0, -0 + -0 = -0), NaN, infinities
// and denormals are the multiply's. The compiler cannot see the addend: it can neither turn the instruction back into a
// multiply nor fuse it into a following add or multiply (the barrier the xor of wgk_opq gave, without the xor). Never
// feed its result straight into an FP16 -> FP32 conversion: the driver folds an FP16 fma followed by the conversion into
// one v_fma_mix_f32 with no FP16 rounding in between (that is why wgk_sumsq8 keeps the multiply + xor).
half2 wgk_nz2() { return wgk_h2(0x80008000u ^ (wgk_zero() * 0x10001u)); }
#if WGK_FUSE
// Fast __h forms: a plain product, so the driver may fuse it into the next add (Fast is judged on image quality, not bytes)
half2 wgk_fm(half2 a, half2 b) { return a * b; }
#else
half2 wgk_fm(half2 a, half2 b) { return mad(a, b, wgk_nz2()); }
#endif
// FP16 element i (0..7) of a fragment, as bits / as FP32 (exact)
uint wgk_el(uint4 v, uint i) { return (v[i >> 1] >> ((i & 1u) * 16u)) & 0xffffu; }
float wgk_elf(uint4 v, uint i) { return f16tof32(wgk_el(v, i)); }

// Pin: 0 at run time, a wave-wide reduction of v (WaveActiveBitOr of v & the opaque zero). Added to the base pointer of
// a predicated store, it keeps the matrix products that feed the stored values in wave-uniform control flow: without it
// the driver sank a whole GEMM (its v_wmma included) into the store's exec-masked branch, where lanes outside the map
// were off and the products of the other lanes came out wrong (k_stage_e2's merge at the map border). A reduction
// over the wave cannot be moved into divergent control flow, so everything it reads is computed before the branch.
uint wgk_pin(uint v) { return WaveActiveBitOr(v & wgk_zero()); }

// ---- 16-byte fragments -----------------------------------------------------------------------------------------------
// Global: base pointer (arena byte offset) + offset in halfs; 16-byte aligned. LDS: kb_lds (the kernel file declares
// groupshared uint4 kb_lds[]) indexed in halfs (multiples of 8).
// KB_LD_A16 (k_block.hlsl): the 16-byte loads of the narrow stage kernels with their alignment made visible to the driver
// (Load4 is known 4-byte aligned only and compiles to four dword loads). Every base is a 256-byte aligned runtime
// allocation (k_pack.cpp kAlign, the arena's own alignment) and every offset a multiple of 16 bytes, so clearing the
// address's low 4 bits changes no address.
#ifndef KB_LD_A16
#define KB_LD_A16 0
#endif
// KB_LD_A16 = 1 (the kernels' default): the whole address is masked, (base + off) & ~15: RADV's ACO takes the 128-bit
// alignment from exactly this mask on each load address. 2: the low 4 bits are cleared on the scalar base only ((base & ~15)
// + off: the same addresses): RGA gfx1201 then shows no per-lane v_and_b32 -16 (-40 .. -100 of them per stage kernel), but
// DXC writes base + (lane << 4) + c as (base & ~15) + (lane << 4 | c), and ACO does not take that as 16-byte aligned
// (RADV, measured: +6 .. +16 % instructions in k_stage2_d1 / e1 / e0 / d0_hp and k_stage_e2 / d2, the loads split).
// ((base & ~15) + (off & ~15) is no remedy: DXC folds the second mask away, the DXIL is that of 2.) 0: none.
// KB_LD16 (the weight and bias loads of k_block.hlsli, wgk_ld8w / wgk_ld16c): 1 = as a 16-byte index (wgk_ld16); 0 = the
// form above. Only these loads: the operand loads as well measured no faster on RADV.
#ifndef KB_LD16
#define KB_LD16 0
#endif
#if KB_LD_A16 == 2
uint4 wgk_ld128_a16(uint base, uint off) { return wg_mem.Load4((base & ~15u) + off); }
#else
uint4 wgk_ld128_a16(uint base, uint off) { return wg_mem.Load4((base + off) & (KB_LD_A16 ? ~15u : ~0u)); }
#endif
uint4 wgk_ld8(uint base, uint off_h) { return wgk_ld128_a16(base, off_h * 2u); }

// The index form (KB_LD16): base and the runtime part of the offset as 16-byte indices, shifted up last, and the
// compile-time part (a multiple of 16 bytes) added after the shift: one add of an aligned address and a constant per
// load instead of add, mask and shift on the byte address. wgk_zero() hides the base's index; with the plain base the
// driver folds (x >> 4) << 4 back into a mask.
uint4 wgk_ld16(uint base, uint dyn_b, uint lit_b)
{
    return wg_mem.Load4(((((base >> 4) + wgk_zero()) + (dyn_b >> 4)) << 4) + lit_b);
}

// wgk_ld128_a16 with its byte offset split into the runtime part and the compile-time part (both multiples of 16 bytes).
uint4 wgk_ld16c(uint base, uint dyn_b, uint lit_b)
{
#if KB_LD16
    return wgk_ld16(base, dyn_b, lit_b);
#else
    return wgk_ld128_a16(base, dyn_b + lit_b);
#endif
}

// wgk_ld8 with its offset split the same way (in halfs, both multiples of 8).
uint4 wgk_ld8w(uint base, uint dyn_h, uint lit_h)
{
#if KB_LD16
    return wgk_ld16(base, dyn_h * 2u, lit_h * 2u);
#else
    return wgk_ld8(base, dyn_h + lit_h);
#endif
}

void wgk_st8(uint base, uint off_h, uint4 v) { wg_mem.Store4((base + off_h * 2u) & (KB_LD_A16 ? ~15u : ~0u), v); }
uint4 wgk_zero8() { return uint4(0u, 0u, 0u, 0u); }
v8f wgk_zero8f() { return wg_splat(0.0f); }

// Value of v in lane (lane ^ 16): the other half of the wave (the other 8 channels of the same token).
float wgk_xor16(float v) { return wg_xor16(v); }
uint wgk_xor16_u(uint v) { return wg_xor16_u(v); }

// FP32 accumulators -> FP16, round to nearest even (the driver's matrix conversion; HIP wgk_round8).
uint4 wgk_round8(v8f d) { return wg_to_f16_ags(d); }

// FP16 fragment -> FP32 accumulator (exact), e.g. a bias that a matrix product starts from (HIP wgk_widen8).
v8f wgk_widen8(uint4 a)
{
    v8f r;
    [unroll] for (uint i = 0; i < 8u; ++i) r.v[i] = wgk_elf(a, i);
    return r;
}

// D = A x B + C, 16x16x16, FP16 A / B, FP32 accumulation (v_wmma_f32_16x16x16_f16; HIP KAcc<false>::mma).
v8f wgk_mma(uint4 a, uint4 b, v8f c) { return wg_wmma_f16(a, b, c); }
// D = A x B + C with an FP16 accumulator (v_wmma_f16_16x16x16_f16; HIP KAcc<true>::mma, wgk_wmma16): the FP16-accumulating
// product classes of the Fast stage forms (k_block.hlsli KB_F16). Not bit-exact to the FP32 form.
uint4 wgk_mma16(uint4 a, uint4 b, uint4 c) { return wg_wmma_f16f16(a, b, c); }

// ---- exact FP16 elementwise operations (one IEEE FP16 operation each; result through the opaque zero) ----------------
uint4 wgk_add8(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_opq(wgk_u(wgk_h2(a[i]) + wgk_h2(b[i])));
    return r;
}
uint4 wgk_sub8(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_opq(wgk_u(wgk_h2(a[i]) - wgk_h2(b[i])));
    return r;
}
uint4 wgk_mul8(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_u(wgk_fm(wgk_h2(a[i]), wgk_h2(b[i])));
    return r;
}
// the multiply behind the opaque xor, for a product converted to FP32 straight away (wgk_sumsq8: no fma form there)
uint4 wgk_mul8x(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_opq(wgk_u(wgk_h2(a[i]) * wgk_h2(b[i])));
    return r;
}
uint4 wgk_splat8h(uint h)   // h: FP16 bits
{
    const uint d = (h & 0xffffu) * 0x10001u;
    return uint4(d, d, d, d);
}
// min(max(x, lo), hi) and max(x, lo) per element with FP16 constants (v_pk_max_num_f16 / v_pk_min_num_f16: IEEE
// maxNum / minNum, a NaN operand gives the other; HIP wgk_clamp8c / wgk_maxc8 with WGK_ASM_CLAMP)
uint4 wgk_clamp8c(uint4 x, uint lo, uint hi)   // lo / hi: FP16 bits
{
    const half2 l = wgk_c2(lo), h = wgk_c2(hi);
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_opq(wgk_u(min(max(wgk_h2(x[i]), l), h)));
    return r;
}
uint4 wgk_maxc8(uint4 x, uint lo)   // lo: FP16 bits
{
    const half2 l = wgk_c2(lo);
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_opq(wgk_u(max(wgk_h2(x[i]), l)));
    return r;
}

// The same operations WITHOUT the opaque zero, for results whose only consumers cannot fuse with or regroup them: a
// matrix-product operand (WMMA), a store, a min / max. The FP16 operation itself is the same IEEE operation, so the
// bits are the same; the opaque zero only matters where a multiply feeds an add (fma contraction) or another multiply
// (regrouping). Every use is checked in the ISA: no v_pk_fma_f16 / v_fma_f16, every v_fma_mix_f32 is x * 1.0 + y.
uint4 wgk_add8n(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_u(wgk_h2(a[i]) + wgk_h2(b[i]));
    return r;
}
uint4 wgk_sub8n(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_u(wgk_h2(a[i]) - wgk_h2(b[i]));
    return r;
}
uint4 wgk_mul8n(uint4 a, uint4 b)
{
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_u(wgk_h2(a[i]) * wgk_h2(b[i]));
    return r;
}
uint4 wgk_clamp8cn(uint4 x, uint lo, uint hi)
{
    const half2 l = wgk_c2(lo), h = wgk_c2(hi);
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_u(min(max(wgk_h2(x[i]), l), h));
    return r;
}
uint4 wgk_maxc8n(uint4 x, uint lo)
{
    const half2 l = wgk_c2(lo);
    uint4 r;
    [unroll] for (uint i = 0; i < 4u; ++i) r[i] = wgk_u(max(wgk_h2(x[i]), l));
    return r;
}

// ---- the activation of spec 40 (exact; HIP wgk_act2 / wgk_act8) -----------------------------------------------------
//   t = min(max(x, -2), 2), p = f16(a - f16(b |t|)), q = f16(0.5 + f16(t p)), act(x) = f16(x q)
//   a = 0.412109375 (0x3698), b = 0.0810546875 (0x2d30); packed FP16, one rounding per operation.
#define WGK_ACT_A 0x3698u   // 0.412109375
#define WGK_ACT_B 0x2d30u   // 0.0810546875
#define WGK_H_M2 0xc000u    // -2
#define WGK_H_2 0x4000u     // 2
#define WGK_H_HALF 0x3800u  // 0.5
#define WGK_H_ONE 0x3c00u   // 1
uint wgk_act2(uint xu)
{
    const half2 x = wgk_h2(xu);
    const half2 t = min(max(x, wgk_c2(WGK_H_M2)), wgk_c2(WGK_H_2));
#if WGK_FUSE
    const half2 p = mad(wgk_c2(WGK_ACT_B | 0x8000u), abs(t), wgk_c2(WGK_ACT_A));
    const half2 q = mad(t, p, wgk_c2(WGK_H_HALF));
#else
    const half2 at = abs(t);
    const half2 bt = wgk_fm(wgk_c2(WGK_ACT_B), at);   // the two products that feed an addition, and the result: the
    const half2 p = wgk_c2(WGK_ACT_A) - bt;           // exact fma form; a - b|t| feeds a multiply and 0.5 + t p the last
    const half2 tp = wgk_fm(t, p);                    // multiply: an addition cannot be fused into those (as wgk_act2n)
    const half2 q = wgk_c2(WGK_H_HALF) + tp;
#endif
    return wgk_u(wgk_fm(x, q));
}
uint4 wgk_act8(uint4 x)
{
    return uint4(wgk_act2(x.x), wgk_act2(x.y), wgk_act2(x.z), wgk_act2(x.w));
}
// act for a matrix-product operand (the MLP's hidden tile): the opaque zero only on the two products that feed an
// addition (b |t| -> a - b |t|, t p -> 0.5 + t p); a - b|t| feeds a multiply, 0.5 + t p the last multiply, whose result
// goes to the WMMA: nothing there to fuse or regroup.
uint wgk_act2n(uint xu)
{
    const half2 x = wgk_h2(xu);
    const half2 t = min(max(x, wgk_c2(WGK_H_M2)), wgk_c2(WGK_H_2));
#if WGK_FUSE
    const half2 p = mad(wgk_c2(WGK_ACT_B | 0x8000u), abs(t), wgk_c2(WGK_ACT_A));
    const half2 q = mad(t, p, wgk_c2(WGK_H_HALF));
#else
    const half2 at = abs(t);
    const half2 bt = wgk_fm(wgk_c2(WGK_ACT_B), at);
    const half2 p = wgk_c2(WGK_ACT_A) - bt;
    const half2 tp = wgk_fm(t, p);
    const half2 q = wgk_c2(WGK_H_HALF) + tp;
#endif
    return wgk_u(x * q);
}
uint4 wgk_act8n(uint4 x)
{
    return uint4(wgk_act2n(x.x), wgk_act2n(x.y), wgk_act2n(x.z), wgk_act2n(x.w));
}

// ---- softmax weights (HIP wgk_softmax_weights<false>: FP32 weights, the network's default) ---------------------------
// gg: one query's 4 fragments of 8 keys (lane = query, the clamped polynomial g of spec 41 applied). w = 2^g in FP32
// (v_exp_f32, every 2^g first, then the sum in fragment / element order), the sum over 64 keys = 32 per lane plus one
// lane exchange, inv = v_rcp_f32, A = f16(w inv) rounded ONCE from the exact product (HIP: v_fma_mixlo_f16 /
// v_fma_mixhi_f16 w * inv + 0): k_smx.hlsli (the mix form, or round to odd in the __rodd ports).
void wgk_softmax_weights(uint4 gg[4], out uint4 pa[4])
{
    float w[4][8];
    float sum = 0.0f;
    [unroll] for (uint st = 0; st < 4u; ++st)
        [unroll] for (uint j = 0; j < 8u; ++j) w[st][j] = wg_exp2(wgk_elf(gg[st], j));
    [unroll] for (uint s1 = 0; s1 < 4u; ++s1)
        [unroll] for (uint j = 0; j < 8u; ++j) sum = sum + w[s1][j];
    sum = sum + wgk_xor16(sum);
    const float inv = wg_rcp(sum);
    [unroll] for (uint s2 = 0; s2 < 4u; ++s2) pa[s2] = k_smx_weights8(w[s2], inv);
}

// ss + the sum of f16(x_c^2) over the 8 channels of x, in channel order, each addition in FP32 (HIP wgk_sumsq8: packed
// FP16 squares, then v_fma_mix_f32 x2_half * 1 + ss = the FP32 addition of the exact FP16 value).
float wgk_sumsq8(uint4 x, float ss)
{
#if WGK_FUSE
    // Fast __h forms: the FP32 square of each FP16 channel (exact) fused into the sum
    [unroll] for (uint j = 0; j < 8u; ++j) { const float c = wgk_elf(x, j); ss = mad(c, c, ss); }
#else
    const uint4 q = wgk_mul8x(x, x);
    [unroll] for (uint j = 0; j < 8u; ++j) ss = ss + wgk_elf(q, j);
#endif
    return ss;
}

// Mirror about the edge token, edge not repeated (spec 41): -1 -> 1, n -> n - 2; repeated for far positions (HIP
// wgk_mirror; branchless: for 0 <= p < n the general formula gives p, and n = 1 gives 0).
// The Fast forms (KB_F16) take a remainder-free form for maps of 9 or more tokens, where the block callers stay within
// -(n - 1) <= p <= 2(n - 1) (window overhang at most 7 fine / 3 coarse tokens) and it gives the same token. n is
// uniform, so it is a scalar branch. Exact keeps one form: there the branch did not pay on the card.
int wgk_mirror(int p, int n)
{
#if defined(KB_F16) && KB_F16
    [branch] if (n >= 9)
        return p < 0 ? -p : (p < n ? p : 2 * (n - 1) - p);
#endif
    const int per = max(2 * (n - 1), 1);
    int r = p % per;
    r = select(r < 0, r + per, r);
    return select(n == 1, 0, select(r < n, r, per - r));
}
