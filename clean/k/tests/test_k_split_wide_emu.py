# SPDX-License-Identifier: GPL-3.0-only
"""Model K's phase-split forms of the wide stages e4 and d4 (clean/k/dx12/kernels/k_block_split_wide.hlsl, runtime
option k_split_wide) on the CPU: the kernel text run by the emulation of clean/dx12/emu, against the one-launch kernels
the runtime replaces (k_stagew4_e4 / _d4 of k_block_wide.hlsl) run the same way, and against the NumPy reference.

The split runs every accumulator as the same chain of products in the same order from the same start, and hands the
FP16 values the one-launch kernel keeps in LDS or registers between the phases, so the two must give the same bytes
for every output (block, merged), size and window offset, in both softmax forms (mix and __rodd). The emulation sums
each matrix product exactly (the gfx12 model of the lane emulator), so a difference is a wrong operand,
order, index or scratch layout of the split form. Against NumPy the limits are spec 49's stage limits. Negative controls: the phases launched out of order (w2 before w1: it reads the H scratch
before it is written) and a wrong window offset must both differ.

Needs Linux and clang++.
"""
import ctypes
import os
import sys
import tempfile
import unittest

import numpy as np

from clean.k.reference import network as N
from clean.k.reference.f16 import f16
from clean.k.reference.layout import STAGE, SYNTHETIC_OFFSETS, base_size, cdiv, level_size, stage_offsets

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "clean", "dx12"))
from emu import hlsl_emu as H  # noqa: E402

WIDE = os.path.join(ROOT, "clean", "k", "dx12", "kernels", "k_block_wide.hlsl")
SPLIT = os.path.join(ROOT, "clean", "k", "dx12", "kernels", "k_block_split_wide.hlsl")
NG = {"e4": 4, "d4": 4}   # the one launch the runtime splits: k_stagew<NG>_<stage> (NG = 4: at most 24 windows)
ONE = [f"k_stagew{NG[s]}_{s}{r}" for s in NG for r in ("", "__rodd")]
PHASES = {s: (["attn", "wo", "w1", "w2", "merge"] if s[0] == "e" else ["expand", "attn", "wo", "w1", "w2"]) for s in NG}
LIMITS = dict(mean=2.5e-3, max=3e-2)
_DEV = {}


def groups_by_defines(src, names):
    """`names` split into the sets the emulator can compile as one library (same group, wave and defines)."""
    decls = {d["name"]: d for d in H.B.kernel_decls(src)}
    groups = {}
    for n in names:
        d = decls[n]
        groups.setdefault((d["group"], d["wave"], tuple(sorted(d["defines"].items()))), []).append(n)
    return list(groups.values())


def _device(extra=None):
    """The emulated device with the one-launch kernels and every split phase (one library per set of defines)."""
    key = tuple(sorted((extra or {}).items()))
    if key not in _DEV:
        if not sys.platform.startswith("linux"):
            raise unittest.SkipTest("the lane emulator needs Linux (ucontext)")
        try:
            H.compiler()
        except RuntimeError as e:
            raise unittest.SkipTest(str(e))
        out = tempfile.mkdtemp(prefix="wg_k_split_wide_", dir=os.environ.get("WG_TEST_TMP"))
        kernels = {}
        for src, names in ((WIDE, ONE), (SPLIT, [f"k_split_{s}_{p}" for s in PHASES for p in PHASES[s]] +
                                                [f"k_split_{s}_attn__rodd" for s in PHASES])):
            for group in groups_by_defines(src, names):
                lib, ent = H.build(src, group, out, gfx=12, extra_defines=extra)
                kernels.update({n: (lib, ent[n]) for n in group})
        _DEV[key] = H.HlslEmu(kernels)
    return _DEV[key]


def _runner(dev):
    from clean.runner.stage_runner import Runner
    r = Runner.__new__(Runner)   # the spec 90 Runner's model K plans on the emulated device (no build folder)
    r.model, r.backend, r.d_row, r.dev, r.module, r._funcs, r._extra_modules = "K", "hlsl", "gfx12", dev, None, {}, {}
    r.build_dir, r.variant = "", "base"
    return r


def stage_inputs(st, lv, rng):
    if st["kind"] == "dec":
        x = f16(rng.standard_normal((cdiv(lv[1], 2), cdiv(lv[0], 2), st["C_prev"])) * 2)
        return x, f16(rng.standard_normal((lv[1], lv[0], st["C"])))
    return f16(rng.standard_normal((lv[1], lv[0], st["C"]))), None


def split_launches(name, rodd, prm, scratch, order=None):
    """The phase launches of k_split_wide for stage `name` (runtime_k.cpp KRuntime::split_wide: grids per window HEADS, KT,
    HT / 2, KT, NTM (encoders) / TOT / 4 (a decoder's expand) workgroups)."""
    st = STAGE[name]
    nwin = prm.nwx * prm.nwy
    kt, ht = st["C"] // 16, 4 * st["C"] // 16
    grid = {"expand": (nwin * ht // 4, 128), "attn": (nwin * st["heads"], 128), "wo": (nwin * kt, 128),
            "w1": (nwin * ht // 2, 128), "w2": (nwin * kt, 128),
            "merge": (nwin * (st.get("C_next") or 0) // 16, 32)}
    out = []
    for p in order or PHASES[name]:
        k = f"k_split_{name}_{p}" + ("__rodd" if rodd and p == "attn" else "")
        out.append((k, grid[p][0], grid[p][1], [prm] + [ctypes.c_void_p(s) for s in scratch]))
    return out


def run(dev, name, P, x, off, skip, split, rodd=False, order=None):
    """Stage `name` on the emulated device: the one launch k_stagew<NG>_<name>[__rodd] (split False) or its phase launches
    (split True; scratch filled with 0x7F first, so a read of an unwritten scratch byte shows)."""
    dev.reset()
    r = _runner(dev)
    plan = r._prepare(f"{name}@wide{NG[name]}", r.pack_weights(name, P), x, off, skip)
    kern, grid, threads, args = plan["launches"][0]
    assert kern == f"k_stagew{NG[name]}_{name}", kern
    if not split:
        plan = dict(plan, launches=[(kern + ("__rodd" if rodd else ""), grid, threads, args)])
        return r._run_plan(plan)
    prm = args[0]
    st = STAGE[name]
    tok = prm.nwx * prm.nwy * 64
    sizes = [tok * st["heads"] * 32 * 2, tok * st["C"] * 2, tok * st["C"] * 2, tok * 4 * st["C"] * 2, tok * st["C"] * 2]
    scratch = []
    for nb in sizes:
        p = dev.malloc(nb)
        dev.memset(p, 0x7F, nb)
        scratch.append(p)
    plan = dict(plan, launches=split_launches(name, rodd, prm, scratch, order))
    return r._run_plan(plan)


def level4(ow, oh):
    """The e4 / d4 map (tokens) of an output size: level 4 of the base size (spec 44, s = 1 / 2)."""
    return level_size(*base_size(ow, oh), 4)


CAP = 24   # windows the runtime's scratch holds (KRuntime::split_wide_alloc): NG = 4 means at most 24 windows
CANARY = 0xA5


def scratch_bytes(cap=CAP):
    """The five scratch sizes of KRuntime::split_wide_alloc for e4 / d4 (4 heads, C = 128), `cap` windows."""
    tok, C = cap * 64, 128
    return [tok * 4 * 32 * 2, tok * C * 2, tok * C * 2, tok * 4 * C * 2, tok * C * 2]


def run_frames(dev, frames, cap=CAP):
    """Stages run one after another on ONE set of scratch buffers of `cap` windows (sentinel 0x7F once, a canary of 256
    bytes behind each buffer), as consecutive frames and stages of one context use the runtime's scratch: frames is a list
    of (name, params, x, offset, skip, rodd). Returns the list of the stages' outputs and the canaries' bytes."""
    dev.reset()
    r = _runner(dev)
    scratch, tails = [], []
    for nb in scratch_bytes(cap):
        p = dev.malloc(nb + 256)
        dev.memset(p, 0x7F, nb)
        dev.memset(p + nb, CANARY, 256)
        scratch.append(p)
        tails.append((p + nb, 256))
    outs = []
    for name, P, x, off, skip, rodd in frames:
        plan = r._prepare(f"{name}@wide{NG[name]}", r.pack_weights(name, P), x, off, skip)
        prm = plan["launches"][0][3][0]
        assert prm.nwx * prm.nwy <= cap, (name, off, prm.nwx * prm.nwy)
        outs.append(r._run_plan(dict(plan, launches=split_launches(name, rodd, prm, scratch))))
    return outs, [dev.download(p, n) for p, n in tails]


# block-level maps (W, H) and window offsets (the wide stages use even offsets): partial windows, a map smaller than one
# window, and 24 windows (40 x 24 at offset (4, 4): 6 x 4), the most an NG = 4 launch takes
CASES = [((21, 13), (2, 4)), ((5, 3), (6, 0)), ((40, 24), (4, 4)), ((17, 9), (0, 6))]


class TestSplitWide(unittest.TestCase):
    def assert_close(self, got, ref, what):
        got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
        self.assertEqual(got.shape, ref.shape, what)
        self.assertTrue(np.all(np.isfinite(got)), f"{what}: non-finite outputs")
        rms = np.sqrt(np.mean(ref ** 2))
        d = np.abs(got - ref)
        self.assertLessEqual(d.mean() / rms, LIMITS["mean"], what)
        self.assertLessEqual(d.max() / rms, LIMITS["max"], what)

    def test_split_equals_one_launch(self):
        """e4, d4, four map sizes and offsets: the split's block (and an encoder's merged) bytes are the one
        launch's, and both are within spec 49's limits of NumPy."""
        P = N.random_network_params(21)
        dev = _device()
        n = 0
        for name in NG:
            st = STAGE[name]
            for ci, (lv, off) in enumerate(CASES):
                x, skip = stage_inputs(st, lv, np.random.default_rng(300 + 10 * ci + len(name)))
                one = run(dev, name, P[name], x, off, skip, split=False)
                got = run(dev, name, P[name], x, off, skip, split=True)
                ref = N.run_stage(st, P[name], x, off, skip, lv) if skip is not None else N.run_stage(st, P[name], x, off)
                self.assertEqual(sorted(got), sorted(one))
                for k in got:
                    what = f"{name} {lv} {off} {k}"
                    np.testing.assert_array_equal(got[k].view(np.uint32), one[k].view(np.uint32), what)
                    self.assert_close(got[k], ref[k], what)
                    n += 1
        self.assertEqual(n, len(CASES) * 3)   # e4: block, merged; d4: block

    def test_round_to_odd_forms(self):
        """The __rodd attention phases against the __rodd one-launch kernels."""
        P = N.random_network_params(22)
        dev = _device()
        for name in NG:
            st = STAGE[name]
            lv, off = CASES[0]
            x, skip = stage_inputs(st, lv, np.random.default_rng(41))
            one = run(dev, name, P[name], x, off, skip, split=False, rodd=True)
            got = run(dev, name, P[name], x, off, skip, split=True, rodd=True)
            for k in got:
                np.testing.assert_array_equal(got[k].view(np.uint32), one[k].view(np.uint32), f"{name} rodd {k}")

    def test_negative_controls(self):
        """The compare can fail: w2 before w1 (H not yet written) and a wrong window offset both change the bytes."""
        P = N.random_network_params(23)
        dev = _device()
        for name in NG:
            st = STAGE[name]
            lv, off = CASES[0]
            x, skip = stage_inputs(st, lv, np.random.default_rng(42))
            one = run(dev, name, P[name], x, off, skip, split=False)
            order = list(PHASES[name])
            i1, i2 = order.index("w1"), order.index("w2")
            order[i1], order[i2] = order[i2], order[i1]
            bad = run(dev, name, P[name], x, off, skip, split=True, order=order)
            self.assertNotEqual(bad["block"].tobytes(), one["block"].tobytes(), f"{name}: phases out of order not caught")
            moved = run(dev, name, P[name], x, (off[0], (off[1] + 2) % 8), skip, split=True)
            self.assertNotEqual(moved["block"].tobytes(), one["block"].tobytes(), f"{name}: wrong offset not caught")

    def test_runtime_offsets(self):
        """e4 and d4 at the offsets the runtime's eight frames use (model_k.cpp k_stage_offsets: (2 t - 4) mod 8 of the
        eight-entry table, so even offsets), on the level-4 maps of the 1920 x 1080, 2560 x 1440 and 3440 x 1440 outputs (30 x 18, 40 x 24 and 54 x 24
        tokens: 12 or 15, 15 .. 24 and 21 .. 32 windows). Every
        frame whose map has at most 24 windows is split (the runtime's wide_ng); the split bytes are the one launch's."""
        P = N.random_network_params(31)
        dev = _device()
        split_n = skipped = 0
        for lv in (level4(1920, 1080), level4(2560, 1440), level4(3440, 1440)):
            self.assertIn(lv, ((30, 18), (40, 24), (54, 24)))
            seen = set()   # the synthetic table has four distinct e4 / d4 offsets, each used by two frames
            for f in range(8):
                offs = stage_offsets(f, SYNTHETIC_OFFSETS)
                self.assertEqual(offs["e4"], offs["d4"])
                if offs["e4"] in seen:
                    continue
                seen.add(offs["e4"])
                self.assertTrue(all(o % 2 == 0 for o in offs["e4"]))
                nwin = cdiv(lv[0] + offs["e4"][0], 8) * cdiv(lv[1] + offs["e4"][1], 8)
                if nwin > CAP:   # NG = 2 in the runtime: the one launch stays
                    skipped += 1
                    continue
                for name in NG:
                    st = STAGE[name]
                    x, skip = stage_inputs(st, lv, np.random.default_rng(500 + 8 * f + len(name)))
                    one = run(dev, name, P[name], x, offs[name], skip, split=False)
                    got = run(dev, name, P[name], x, offs[name], skip, split=True)
                    for k in got:
                        np.testing.assert_array_equal(got[k].view(np.uint32), one[k].view(np.uint32),
                                                      f"{name} {lv} frame {f} {offs[name]} {k}")
                    split_n += 1
        self.assertEqual(skipped, 3)   # 3440 x 1440: offsets (4, 2), (0, 6), (2, 4) give 32, 28, 28 windows: NG = 2
        self.assertEqual(split_n, 2 * (4 + 4 + 1))   # 1080p 4, 1440p 4, 3440 x 1440 1 (offset (6, 0): 24 windows)

    def test_24_window_edge_and_scratch_bounds(self):
        """A map of exactly 24 windows (40 x 24 tokens at offset (4, 2), the runtime's frame 0 and 4; and (6, 6)): the
        scratch buffers hold exactly 24 windows, no byte behind them is written (canary) and the output is the one
        launch's. A window count of 25 does not fit the scratch (the runtime's wide_ng gives it NG = 2)."""
        P = N.random_network_params(32)
        dev = _device()
        for off in ((4, 2), (6, 6)):
            self.assertEqual(cdiv(40 + off[0], 8) * cdiv(24 + off[1], 8), CAP)
            frames, one = [], []
            for name in NG:
                x, skip = stage_inputs(STAGE[name], (40, 24), np.random.default_rng(600 + len(name)))
                frames.append((name, P[name], x, off, skip, False))
                one.append(run(dev, name, P[name], x, off, skip, split=False))
            got, tails = run_frames(dev, frames)
            for (name, *_), g, o in zip(frames, got, one):
                for k in g:
                    np.testing.assert_array_equal(g[k].view(np.uint32), o[k].view(np.uint32), f"{name} {off} {k}")
            for t in tails:
                self.assertEqual(t, bytes([CANARY]) * 256, "a phase wrote behind its scratch buffer")
        with self.assertRaises(AssertionError):   # 45 x 25 at (6, 6): 7 x 4 = 28 windows
            x, skip = stage_inputs(STAGE["e4"], (45, 25), np.random.default_rng(1))
            run_frames(dev, [("e4", P["e4"], x, (6, 6), skip, False)])

    def test_frames_share_scratch(self):
        """Eight consecutive frames (the runtime's eight offsets) of 1440p and 1080p maps, each running e4 and then d4 on the
        same scratch, never cleared in between: window counts 12 .. 24 and the encoder's XS (the merge input) read as the
        decoder's block input by the next stage, so a phase that reads a slot it did not write this launch sees the
        previous stage's or frame's values; then an odd map and a map smaller than one window. Every output is the one
        launch's."""
        P = N.random_network_params(33)
        dev = _device()
        frames, one = [], []
        for lv in (level4(2560, 1440), level4(1920, 1080)):
            for f in range(8):
                offs = stage_offsets(f, SYNTHETIC_OFFSETS)
                if cdiv(lv[0] + offs["e4"][0], 8) * cdiv(lv[1] + offs["e4"][1], 8) > CAP:
                    continue
                for name in NG:
                    x, skip = stage_inputs(STAGE[name], lv, np.random.default_rng(700 + 8 * f + len(name) + lv[0]))
                    rodd = f == 3   # one frame in the round-to-odd form
                    frames.append((name, P[name], x, offs[name], skip, rodd))
                    one.append(run(dev, name, P[name], x, offs[name], skip, split=False, rodd=rodd))
        # then maps the runtime never has but the scratch must survive after full frames: an odd map (the merge's zero outside the
        # map matters there) and a map smaller than one window, each over the previous frames' leftovers
        for lv, off in (((37, 21), (6, 6)), ((5, 3), (4, 2))):
            for name in NG:
                x, skip = stage_inputs(STAGE[name], lv, np.random.default_rng(800 + len(name) + lv[0]))
                frames.append((name, P[name], x, off, skip, False))
                one.append(run(dev, name, P[name], x, off, skip, split=False))
        self.assertGreaterEqual(len(frames), 28)
        got, tails = run_frames(dev, frames)
        for i, (g, o) in enumerate(zip(got, one)):
            for k in g:
                np.testing.assert_array_equal(g[k].view(np.uint32), o[k].view(np.uint32), f"stage {i} {frames[i][0]} {k}")
        for t in tails:
            self.assertEqual(t, bytes([CANARY]) * 256)

    def test_runtime_pins(self):
        """The runtime's own numbers this file's cases rest on: the NG = 4 threshold of e4 / d4, the scratch's window cap,
        the default list, and the redirect's name rule (a source pin, as the repo's other runtime pins)."""
        with open(os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.cpp")) as f:
            src = f.read()
        self.assertIn('if (s == "e4" || s == "d4") return nwin <= 24 ? 4 : 2;', src)
        self.assertIn("split_wide_cap_ = 24;", src)
        self.assertIn('std::string list = "e4,d4";', src)
        self.assertIn('std::strncmp(kernel, "k_stagew4_", 10) == 0', src)
        # k_fill: the scratch the self-check's split launches wrote is filled again before the first frame (create's tail)
        self.assertRegex(src, r"fill_ >= 0 && split_wide_\[0\]\) \{\s*for \(int i = 0; i < 5; \+\+i\)\s*if \(split_wide_\[i\] && !dev_->memset\(split_wide_\[i\], fill_")
        # a scratch that cannot be allocated refuses create, as k_split's (a rejected phase pipeline: test_k_split_wide_create.py)
        self.assertIn("if (!split_wide_list_.empty() && !split_wide_alloc()) return false;", src)
        self.assertEqual(sorted(scratch_bytes()), sorted([24 * 64 * 4 * 32 * 2, 24 * 64 * 128 * 2, 24 * 64 * 128 * 2,
                                                          24 * 64 * 512 * 2, 24 * 64 * 128 * 2]))


if __name__ == "__main__":
    unittest.main()
