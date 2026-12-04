// SPDX-License-Identifier: GPL-3.0-only
// Probe of the FP16-accumulating matrix product of the Fast stage forms (wgk_mma16, hlsl/k_common.hlsli) on the D3D12
// driver: L products chained through the accumulator from C, D = the final accumulator, one 16 x 16 tile per wave. The
// host compares D with a bit-exact CPU model of v_wmma_f16_16x16x16_f16 (rdna4-study src/study/arith_model.h
// model_acc16; measurements/matrix-arithmetic.md section 8) and with the HIP builtin on the same inputs.
//   k_mma16_probe     wgk_mma16 (the driver channel's F16 -> F16 format)
//   k_mma16_probe_c   the control: the FP32-accumulating product rounded to FP16 after every instruction
//                     (wgk_round8(wgk_mma(a, b, wgk_widen8(c))), the form the CPU emulators use for the FP16 one)
// Memory: fragments in lane order, 16 bytes per lane: A and B [tile][l][lane], C and D [tile][lane]. Lane l of a tile
// holds the WMMA operands of k_common.hlsli (A: row l % 16, K elements 8 (l / 16) + 0..7; B: column l % 16, the same K
// elements; C / D: column l % 16, rows 8 (l / 16) + 0..7). Built only when --only names it (probe=1).
//
// @wg-kernel k_mma16_probe co=k_mma16_probe.co block=128 wave=32 args=p,p,p,p,u,u defines=K_MMA16_PROBE_FORM=16 probe=1
// @wg-kernel k_mma16_probe_c co=k_mma16_probe.co block=128 wave=32 args=p,p,p,p,u,u defines=K_MMA16_PROBE_FORM=32 probe=1
#include "wg_platform.hlsli"

WG_ARGS_BEGIN
    uint A, B, C, D;  // pointers (arena byte offsets)
    int tiles;
    int L;
WG_ARGS_END
#include "k_common.hlsli"

#if K_MMA16_PROBE_FORM == 16
WG_KERNEL(k_mma16_probe)
#else
WG_KERNEL(k_mma16_probe_c)
#endif
{
    WG_SETUP();
    const uint lane = wg_lane_id() & 31u;
    const uint t = wg_block_id() * 4u + (uint)wg_uniform((int)(wg_lane_id() >> 5));
    if (t >= (uint)tiles) return;   // wave-uniform
    uint4 acc = wg_ld128(C, (t * 32u + lane) * 16u);
    for (uint l = 0; l < (uint)L; ++l) {
        const uint off = ((t * (uint)L + l) * 32u + lane) * 16u;
        const uint4 a = wg_ld128(A, off), b = wg_ld128(B, off);
#if K_MMA16_PROBE_FORM == 16
        acc = wgk_mma16(a, b, acc);
#else
        acc = wgk_round8(wgk_mma(a, b, wgk_widen8(acc)));
#endif
    }
    wg_st128(D, (t * 32u + lane) * 16u, acc);
}
