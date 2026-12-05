# SPDX-License-Identifier: GPL-3.0-only
"""Model K's narrow stage e0 with the merge's K loop kept as a loop (k_stage2_e0_mr: KB_MERGE_ROLL = 1, KB_MERGE_STEP = 1,
hlsl/k_block.hlsli), on the CPU: the kernel text run by the emulation of clean/dx12/emu against k_stage2_e0 on the same inputs, bytewise.

The rolled loop runs the same products on the same operands in the same order (k7 ascending), so the bytes must be equal for every size and
window offset, including maps smaller than a window and partial windows. The emulation sums each product exactly, so a difference is a wrong
operand, order or index. Negative control: a build whose merge reads input tile kt ^ 1 must differ.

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
from clean.k.reference.layout import STAGE, cdiv
from clean.k.tests import test_k_split_wide_emu as W

H = W.H
ROOT = W.ROOT
SRC = os.path.join(ROOT, "clean", "k", "dx12", "kernels", "k_block.hlsl")
KERNELS = ["k_stage2_e0", "k_stage2_e0_mr"]
_DEV = {}


def _build(names, mutate=None):
    """An emulated device with `names`; mutate = {header file name: (old, new)} applied to a temporary copy of the headers."""
    if not sys.platform.startswith("linux"):
        raise unittest.SkipTest("the lane emulator needs Linux (ucontext)")
    try:
        H.compiler()
    except RuntimeError as e:
        raise unittest.SkipTest(str(e))
    out = tempfile.mkdtemp(prefix="wg_k_e0_", dir=os.environ.get("WG_TEST_TMP"))
    saved = H.HEADER_DIRS
    if mutate:
        dirs = []
        for i, d in enumerate(saved):
            dd = os.path.join(out, f"h{i}")
            os.makedirs(dd)
            for fn in os.listdir(d):
                if fn.endswith((".hlsli", ".inc")):
                    with open(os.path.join(d, fn)) as f:
                        t = f.read()
                    if fn in mutate:
                        old, new = mutate[fn]
                        assert t.count(old) == 1, (fn, old)
                        t = t.replace(old, new)
                    with open(os.path.join(dd, fn), "w") as f:
                        f.write(t)
            dirs.append(dd)
        H.HEADER_DIRS = dirs
    try:
        kernels = {}
        for group in W.groups_by_defines(SRC, names):
            lib, ent = H.build(SRC, group, out, gfx=12)
            kernels.update({n: (lib, ent[n]) for n in group})
    finally:
        H.HEADER_DIRS = saved
    return H.HlslEmu(kernels)


def device():
    if "all" not in _DEV:
        _DEV["all"] = _build(KERNELS)
    return _DEV["all"]


def run(dev, stage, kernel, P, x, off, skip):
    """Stage e0 / d0 (two windows per workgroup) as `kernel`: the FP32 bias plane (and for d0 the hidden history and the compact head)."""
    from clean.k.dx12 import k_plan_bridge as PB
    dev.reset()
    r = W._runner(dev)
    st = STAGE[stage]
    blob = r.pack_weights(stage, P)
    plan = r._prepare(f"{stage}@w2", blob, x, off, skip)
    k, grid, block, args = plan["launches"][0]
    pdev = PB.PlanDev(dev)
    if stage == "d0":
        assert k == "k_stage2_d0", k
        h, w = skip.shape[0], skip.shape[1]
        hid = pdev.malloc(h * w * 8)
        plan["bufs"]["hidden"], plan["sizes"]["hidden"] = hid, h * w * 8
        plan["outputs"] = [("hidden", (h, w, 4)), ("head", (2 * h, 2 * w, 4))]
        args = args + [ctypes.c_void_p(hid)]
        # the hidden history (FP32) and the compact pixel head (FP16) are compared as raw bytes
        plan["decoders"] = {n: (lambda raw, shape: np.frombuffer(bytes(raw), dtype=np.uint8).copy()) for n in ("hidden", "head")}
    else:
        assert k == "k_stage2_e0", k
    args = args + PB.narrow_d3d12_args(plan, pdev, st, blob)
    return r._run_plan(dict(plan, launches=[(kernel, grid, block, args)]))


# (map in tokens, window offset): partial windows, a map smaller than one window, several windows per workgroup pair, odd sizes
CASES = [((8, 8), (0, 0)), ((24, 16), (2, 2)), ((17, 13), (4, 0)), ((9, 33), (0, 6)), ((40, 24), (6, 4))]


def inputs(stage, lv, seed):
    rng = np.random.default_rng(seed)
    if stage == "e0":
        return f16(rng.standard_normal((lv[1], lv[0], 16))), None
    return W.stage_inputs(STAGE[stage], lv, rng)


class TestE0Options(unittest.TestCase):
    def same(self, dev, stage, a, b, P, cases=CASES, seed=0):
        n = 0
        for i, (lv, off) in enumerate(cases):
            x, skip = inputs(stage, lv, seed + i)
            ra, rb = run(dev, stage, a, P, x, off, skip), run(dev, stage, b, P, x, off, skip)
            self.assertEqual(sorted(ra), sorted(rb))
            for k in ra:
                self.assertTrue(np.any(ra[k]), f"{stage} {lv} {off} {k}: all zero")
                # the plans pre-fill outputs with 0x7F (NaN): an output nobody wrote would compare equal, so require finite values
                self.assertTrue(np.all(np.isfinite(ra[k])) and np.all(np.isfinite(rb[k])), f"{stage} {lv} {off} {k}: not finite")
                np.testing.assert_array_equal(ra[k].view(np.uint32), rb[k].view(np.uint32), f"{b} {lv} {off} {k}")
                n += 1
        return n

    def test_e0_merge_roll(self):
        self.assertGreater(self.same(device(), "e0", "k_stage2_e0", "k_stage2_e0_mr", N.random_network_params(61)["e0"], seed=100), 0)

    def test_negative_controls(self):
        """A merge that reads input tile kt ^ 1 is caught by the same comparison."""
        P = N.random_network_params(64)["e0"]
        lv, off = CASES[1]
        x, skip = inputs("e0", lv, 7)
        good = run(device(), "e0", "k_stage2_e0", P, x, off, skip)
        bad = _build(["k_stage2_e0_mr"], {"k_block.hlsli": ("wm[i] = kb_weight128(wb_wz, (uint)((tt * KTM + kt) * 512));",
                                                          "wm[i] = kb_weight128(wb_wz, (uint)((tt * KTM + (kt ^ 1)) * 512));")})
        got = run(bad, "e0", "k_stage2_e0_mr", P, x, off, skip)
        self.assertTrue(any(good[k].tobytes() != got[k].tobytes() for k in good), "merge mutant not caught")

    def test_declared(self):
        with open(SRC) as f:
            src = f.read()
        for k, d in (("k_stage2_e0_mr", "KB_MERGE_ROLL=1,KB_MERGE_STEP=1"),):
            line = next(l for l in src.splitlines() if l.startswith(f"// @wg-kernel {k} "))
            self.assertIn(d, line)

    def test_runtime_pins(self):
        """The launch redirects of the option k_e0_mr (a source pin, as the repo's other runtime pins)."""
        with open(os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.cpp")) as f:
            rt = f.read()
        for text in ('if (e0_mr_ && std::strcmp(kernel, "k_stage2_e0") == 0) kernel = "k_stage2_e0_mr";',):
            self.assertIn(text, rt)


if __name__ == "__main__":
    unittest.main()
