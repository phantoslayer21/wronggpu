<!-- SPDX-License-Identifier: GPL-3.0-only -->
# Model K on Direct3D 12

The D3D12 ports of Model K's HIP kernels (issue #15). Each port reproduces one HIP kernel of `clean/k/kernels` bit for
bit; the HIP kernel stays the reference. The ports are built only with `--model-k`
(`python clean/dx12/build_dx12.py --out <dir> --model-k`), so a build without it is Model M's kernel set, and
`--model-l` Model L's, unchanged (`clean/dx12/kernel_sets.json`, `clean/dx12/tests/test_kernel_sets.py`).

| Path | What |
|---|---|
| `kernels/*.hlsl` | the ports, declared with `// @wg-kernel` header lines like the other D3D12 kernels (`co=` names the HIP code object whose kernel the port reproduces) |
| `hlsl/*.hlsli` | headers shared by the K ports (included with `clean/dx12/hlsl`) |
| `k_port_check.py` | the byte-for-byte check of a family of ports against HIP, below |

On native D3D12, `k_mode=fast` defaults to `k_h16=e1,e0,d0,d1,e2,d2,e3,d3` and `k_f8=e1,e0,d0,d1,e2,d2,e3,d3`. Use
`k_h16=<stages>` or `k_f8=<stages>` to replace a list, or `none` / empty to disable.
The `__h` kernels accumulate the matrix product classes of HIP's `network=fused16` in FP16. The merge keeps FP32.
The softmax stages keep the driver-selected softmax weights form, and `e3` and `d3` keep two wave groups.

`k_f8=<stages>` selects the `__q` forms for stages also selected by `k_h16`. In `e1,e0,d0`,
FP8 covers token mixing and the MLP. In `d1,e2,d2,e3,d3`, FP8 covers the MLP only. The FP8 kernels use the runtime's
`KF8Params` for weights, FP32 biases, and scales. Their FP8 residuals round in FP32 before conversion to FP16.
The runtime requires both softmax forms of each selected precision and falls back for that stage if a form is absent.
The create note gives the effective stage lists. The port checks and the create-time softmax self-check use the
original kernels.

A HIP kernel that takes a struct with pointers inside by value declares that argument as `s<N>:<fields>`
(`clean/runtime/struct_args.h`): the hybrid and the native device turn each pointer into an arena offset and pass the
other bytes as they are.

## The port check

```bat
python clean\k\dx12\k_port_check.py --build <dir> --rocm "%ROCM_PATH%" --prepare --family expo,warm
python clean\k\dx12\k_port_check.py --build <dir> --rocm "%ROCM_PATH%" --run --family expo,warm --json out.json
```

`--prepare` (CPU) builds the HIP code objects the families need, the D3D12 ports and `kernel_replay.exe`; `--run` (GPU,
under the machine's GPU lock) runs every case on HIP in the process and on D3D12 through `kernel_replay` on the same
input bytes, and compares the raw bytes. Rules, as for the Model L checks: every output buffer has 64 bytes of slack
and starts filled with its run's own sentinel (HIP `0xA5`, D3D12 `0x5A`); the defined bytes must be identical and the
slack must keep its sentinel; special values are among the inputs; a negative control (the port given another input
than HIP) must be caught; Model M's `scale_rgb` runs through the same replay as a control. Output: counts and verdicts.

Families: `output` (the output stage of `k_io.co`: `k_out_color` followed by `k_out_pixel_c` or `k_out_pixel`, the
three game-output formats (RGBA32F, RGBA16F rows, RGB32F), colour alphas that are negative, above 1 or out of the FP16
range, special values in the colour, depth, motion and head map; the stored colour taps and the filter-tap values of
`k_out_color` are compared as well as the image and the histories; the raw bytes are identical in every case; the `_f`
kernels of `k_fast` and `k_out_hidden` are not ported); `input` (the exact tiled input stage `kx/k_in_tiled` of `k_io_exact.co`: 16 flag sets of HDR, low-resolution
motion, inverted depth and reset, odd and tiny base grids down to 1 x 1, the exposure scalars from a device buffer as the
runtime passes them, infinity, huge values, zero and -0 in the colour, depth, motion and histories, NaN in a third of
the cases; the raw bytes are identical in every case; the port needs the adapter's binary64 fma and division (manifest
`fp64: ext`, dropped on an adapter without them), and flushes FP32 denormals); `narrow` (the narrow network stages of `k_block.co`: `k_stage_e2`, `k_stage_e0`, `k_stage_e1`, `k_stage_d2`,
`k_stage_d1`, `k_stage2_e0`, `k_stage2_e1`, `k_stage2_d1`, `k_stage2_d0_hp`, `k_stage2_d0_hidden`) on random stage weights
and inputs, the stage runner's launch plans run on HIP and replayed on D3D12 (`k_plan_bridge.py`); the inputs of every
third case carry special values (infinity, +-65504, zero, -0, subnormals) and of every third case NaN as well; the
half-grid control launches a stage with half its workgroups. `wide` (the wide stages of `k_block_wide.co`:
`k_stagew2_e3`, `k_stagew4_e4`, `k_stagew2_e4`, `k_stagew4_m`, `k_stagew4_d4`, `k_stagew2_d4`, `k_stagew2_d3`: one window
per 128 NG lanes) is checked the same way. Not ported, because no context can reach them: the NG = 4 forms of `e3` and `d3` (`k_stagew4_e3`, `k_stagew4_d3`), which the HIP build has. `wide_ng` in `clean/k/runtime/runtime_k.cpp` gives `e3` and `d3` NG = 2 on the exact network whatever the window count, the sizes or the options (only `e4` and `d4` look at the window count), and the FP16 networks, which take other kernels, are refused on the native device; `clean/k/tests/test_k_wide_ng.py` pins the rule, the two places that build the kernel names and the declared kernel set. A replay of `k_stagew4_d3` on D3D12 was reported to differ from the HIP capture; if a change ever makes the form reachable, that test fails until the form is ported and checked. `expo` (`k_expo_scalars`) against `k_io.co`; `warm`
(`k_warm`, a cache warm-up with no HIP kernel: checked against its definition, through the struct argument path).

`legacy` (the legacy exact input kernels of `k_io_exact.co`, `kx/k_in_color`, `kx/k_in_reset`, `kx/k_in_base`, in
`kernels/k_in_legacy.hlsl`; the runtime takes them where the tiled kernel does not apply: a jitter outside [-0.5, 0.5],
`input_tiled=0`, and on the exact path a render size above 0.68 x the output up to 1.0 (native AA, DLAA)): the same flag
sets as `input`, every fourth case at render size = output size or with a jitter outside the guard; the inputs, the intermediates `cpre`
and `cpre2` and the output `x0` are compared raw; the half-grid control launches `k_in_base` with half its workgroups).
`direct` (the forms for the native executor, which read the game's colour, depth, motion and exposure textures and write
the output texture: `kx/k_in_tiled_direct`, `kx/k_in_color_direct`, `kx/k_in_base_direct`, `k_out_color_direct`,
`k_out_pixel_c_direct`, `k_out_pixel_direct`, `k_expo_scalars_direct`, `exposure_auto_diet_direct`): the check binds
real textures (RGBA16F colour, R32F depth, RG16F motion, exposure, an RGBA16F output) through `kernel_replay`'s direct
mode and compares the output texture and the buffers with the HIP kernels' run on the raw buffer route
(`KIO_C16` / `KIO_M16`, with the motion scale and offset folded as the interop passes them).

`mixprobe` (D3D12 only, no HIP kernel: checked against the exact rounding): the softmax weight rounding of every
softmax stage port, A = f16(w inv) rounded once from the exact product (`hlsl/k_smx.hlsli`). The ports write it as the
FP32 product plus its exact residual fed into the driver's round-to-nearest-even fragment conversion, which the gfx1201
compiler folds into one `v_fma_mixlo/hi_f16` (the mix form); the `__rodd` ports round the product to odd first (the
form the ports had before; the same bits). `kernels/k_mix_probe.hlsl` runs the same helper on the records of
`k_mix_cases.py`: products whose FP32 rounding is an FP16 midpoint with a residual of either sign (normal and subnormal
FP16), exact midpoints (ties to even) and ordinary products; every result must equal the exact single rounding
(Fraction arithmetic), for `k_mix_probe` and `k_mix_probe__rodd`, and the records must tell a second rounding through
FP32 apart (the residual-dropped control `K_SMX_MUT=1` fails this family). The build's ISA check
(`clean/dx12/isa_checks.json`: one `v_fma_mix*_f16` per weight in every mix-form port, none in the `__rodd` ports) keeps
the fold in the shipped DXIL as RGA compiles it.

The player's driver compiles every stage shader on its own, so neither form is taken on trust there: at create the native
D3D12 runtime checks the shaders that will run (`clean/k/runtime/runtime_k.cpp`, "create-time self-check"). It runs
`k_mix_probe` and `k_mix_probe__rodd` on the records of `clean/k/runtime/k_mix_probe.h`, and every softmax stage kernel it
can select, in both forms, at the window offsets this model's frames use: `k_stage_e2`, `k_stagew2_e3`, `k_stagew2_d3`,
`k_stage_d2`, `k_stage2_d1` at (4, 4) and `k_stagew4_e4`, `k_stagew4_d4` (8 data sets) at a 512 x 384 base map;
`k_stagew2_e4`, `k_stagew2_d4` and `k_stagew4_m` at 1536 x 1280; e4 / d4 and m at the offsets the model's window table
gives them (`k_stage_offsets` over its eight entries). The cases run on the runtime's own synthetic inputs and weights,
and their outputs' hashes must equal the HIP reference's (`clean/k/runtime/k_smx_selfcheck.h`, written by
`gen_k_smx_selfcheck.py` for every offset any window table can give). The mix form is used when its probe and all its
cases match, else the `__rodd` ports when theirs all do (kernels line `smx=rodd(...)` and one note of create,
`wg_rt_notes`, which the executor logs), else create fails and names the first case that differs.

Before that, native create prepares every kernel the context can select (`Device::prepare`: the shader loaded, its
SHA-256 checked against the manifest, its pipeline compiled), the fixed-weight stages e0, e1 and d0 included: a missing
or corrupt shader fails create in one line naming it, not the first frame. Two defaults fall back instead (`k_split_wide`'s
phase kernels and `k_stage2_e0_mr`, below): a kernel the manifest lacks still fails create, but a pipeline of theirs that fails
to prepare (refused, or its shader file missing or damaged) gives the one-launch kernel, with a note.

The reference is bound to its sources: `k_smx_selfcheck.h` records `kSourceDigest`, the SHA-256 of the self-check
kernels' `@wg-kernel` lines, their sources' include closure, the runtime regions marked `SMX-SELFCHECK-SOURCE` (the cases,
the synthetic data, the block parameters, the kernel-name and window-offset rules) and a build's extra defines
(`smx_selfcheck_digest.py`). `build_dx12.py` (building a self-check kernel) and `build.py` (the runtime with model K)
refuse a header whose digest differs; `WG_DX12_SMX_DIGEST=0` lets a negative-control DXIL build through only with
`--test-only`, into a test-only output (the manifest says `test_only` and the entries `smx_bypass`;
`clean/k/tests/test_k_smx_selfcheck_digest.py`). Every manifest entry records its `source_digest` and extra `defines`;
`build.py` never embeds a test-only, bypassed, define-built, unprovenanced or stale entry, and the payload packager
refuses a library whose build manifest does not record that check (`clean/tests/test_dev_diagnostics_off.py`).

The test hook `k_smx_test` (`mix_fail`, `both_fail`, `rodd_unchecked`, `split_fail`, `report`) exists only in runtime libraries built
with `build.py --dev-diagnostics`; a release build refuses it (`test_k_runtime_d3d12.py`:
`test_native_softmax_switch_is_logged`, `test_native_softmax_refusals`, `test_native_fallback_frames_*`). Negative
controls, never shipped: `K_SMX_MUT=1` (the mix form's residual dropped), `K_SMX_MUT4=1` (dropped only at window offset
4), `K_SMX_RODD_MUT=1` (the `__rodd` ports' inexact bit dropped).

NaN: IEEE 754 does not define the sign of a NaN that a stage generates or propagates, and where the input holds NaN the
two devices can differ in it (the decoder stages). For the cases with NaN in the input the check compares the raw bytes
and, where they differ, accepts only the elements that are NaN on both sides and differ in the sign bit alone (the
exponent, the quiet bit and the payload equal), counted separately; every other differing byte, a NaN with another
payload included, fails the case (`clean/k/tests/test_k_port_check_nan.py`). Without NaN in the input the raw bytes are
identical.

Known limit, shared with Model M's ports: D3D12 flushes FP32 denormals (inputs and results) to zero and HIP keeps them.
`k_expo_scalars` only meets one with a pre-exposure above about 8.5e37, so the check's inputs keep clear of them.

## Phase-split stage m (runtime option `k_split`, native D3D12 device)

`kernels/k_block_split.hlsl` runs stage m (`k_stagew4_m`: 6 to 24 windows at 1080p/1440p output (more at 4K and in the self-check), one 512-lane workgroup each) as four launches
spread over many more workgroups: `k_split_m_attn` (one per window and head: normalization, q / k / v, softmax, z;
`__rodd` twin), `k_split_m_wo` (one per window and output tile: Wo, x1, a), `k_split_m_w1` (one per window and two hidden
tiles: W1, activation) and `k_split_m_w2` (one per window and output tile: W2, x2, the block output), joined by the
dispatch boundaries. Every accumulator is the same WMMA chain (operands, order, initial value) as in `k_stagew4_m` and every
FP16 value handed between the launches is the one `k_stagew4_m` keeps at that point, so the output bytes are the same.
Default on the native D3D12 device (`k_split=m`; `k_split=off`: the one launch; other devices: the one launch). The runtime
redirects `k_stagew4_m[__rodd]` in `KRuntime::launch`, so the create-time self-check runs the split form for its m case
against the unchanged HIP reference hashes (kernels line `split=m`). The self-check digest (`smx_selfcheck_digest.py`)
covers the phase kernels and the runtime's `k_split` option, redirect and phase launches. `k_split` is parsed on every
device: a value other than `m` or `off` fails create there too.

If the create-time self-check fails on the split form of stage m, create does not refuse: stage m takes the one launch,
the self-check runs again on that path, and one note of create says so (the output is the same). Create refuses only
when the one-launch path fails the self-check too. The developer hook `k_smx_test=split_fail` forces the first failure.

## Phase-split stages e4 and d4 (runtime option `k_split_wide`, native D3D12 device)

`kernels/k_block_split_wide.hlsl` splits the NG = 4 wide stages e4 and d4 (`k_stagew4_e4`, `k_stagew4_d4`: 15 to 24 windows at
1440p output, one 16-wave workgroup each) into launches over many more small workgroups: attention (one per window and head;
`__rodd` twin), Wo (window and output tile), W1 (window and two hidden tiles), W2 (window and output tile) and, in e4, the
2x2 merge (window and merge tile, one wave); d4 starts with its expand (window and four expand tiles). Every accumulator is
the same WMMA chain as in the one launch and every FP16 value handed between the launches is the one it keeps in LDS or
registers, so the output bytes are the same. Default on the native D3D12 device (`k_split_wide=e4,d4`; `k_split_wide=off`: the
one launches; `e4` or `d4` alone: that stage; other devices: the one launch). The runtime redirects `k_stagew4_e4` and
`k_stagew4_d4` (+ `__rodd`) in `KRuntime::launch`, so the create-time self-check runs the split form for its NG = 4 cases
against the unchanged HIP reference hashes (kernels line `split_wide=e4,d4`); a stage with more than 24 windows
(`k_stagew2_e4`, `k_stagew2_d4`: 4K output and some ultrawide frames) keeps its one launch. If the self-check fails on the split
form, create retries it with the stages on their one launches (then, as for `k_split`, without the stage m split) and, when a
retry passes, keeps that form and says so in one note of create; when every retry fails, create refuses. With
`k_split_wide` unset, a phase kernel that fails to prepare (the driver rejects its pipeline, or its shader file is missing or
damaged) sends only its stage back to the one launch, with a note; with the
option set it refuses create. Also with it unset, a phase port with another argument signature refuses create before any
kernel is prepared (as a phase port the manifest lacks does, set or unset). A split scratch that cannot be allocated refuses create (`k_split_wide=off` is the way back).
The scratch (3 MiB per context) is allocated at create. `k_split_wide_test=order` (developer builds) launches W2 before W1 so a card run can show the
split ran.

## Close approximations (runtime option `k_approx`, opt-in)

Every port above is exact, and nothing set is the exact path. `k_approx` selects close approximations of two stages on
the native D3D12 device (HIP and the hybrid device refuse the option); they are judged by image quality against the
exact path, not byte for byte, and taking one adds a note of create.

- `a1`, the tiled input stage (`kx/k_in_tiled*__a1`, `hlsl/k_in_common.hlsli` `KI_HWMATH`): its correctly rounded log2,
  2^x and divisions (FP32 double-word arithmetic with a Ziv test and a binary64 fallback) become `v_log_f32`,
  `v_exp_f32` (about 1 FP32 ulp) and `v_rcp_f32` times the dividend (scaled for |b| >= 2^126). Above a render size of
  0.68 x the output the same kernel runs with a larger tile: `kx/k_in_tiled28_color*__a1` (28 x 28) up to 0.80 and
  `kx/k_in_tiled33_color*__a1` (33 x 33) up to 1.0, the largest footprints there
  (`clean/k/tests/test_k_tile_footprint.py`). Fast-close where the stage supports it: frames that take the legacy input
  kernels (a jitter outside [-0.5, 0.5], `input_tiled=0`) run the exact input stage (never refused: exact is always within
  quality); the first such frame of a context logs one line (`wg_rt_take_frame_note`, logged by the D3D12 executor).
- `a2`, the output stage (`k_out_color*__a2`, `k_out_pixel_c*__a2`, `hlsl/k_out.hlsli` `KO_APPROX`): its exact divisions
  become `v_rcp_f32` times the dividend plus one correction of the quotient from its exact residual, and two refined
  reciprocals drop their Newton step; every opaque barrier stays. It needs the compact head (`k_head=compact`, the
  default): the full head's `k_out_pixel` has no `a2` form.

`k_approx=a1,a2` takes both. Create refuses, in one line, an empty value or list item, an unknown tag, `a1` without the
exact input kernels, and `a2` with `k_fast=1` or `k_head=full`. It prepares the `__a1` / `__a2` forms (and checks their
manifest digests) only when they are selected, and the D3D12 executor runs no warm-up of its own for model K, so an
unusable approximate shader cannot affect a context that does not select it. `test_k_runtime_d3d12.py`
(`test_k_approx_*`, `test_native_k_approx_frames`) checks the refusals, the notes, the per-frame kernel selection and
loose closeness bounds on the synthetic model; `test_k_approx_executor.py` checks the executor with a changed
approximate shader, selected and not.
