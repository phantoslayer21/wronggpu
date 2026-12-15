# SPDX-License-Identifier: GPL-3.0-only
"""The Fast FP16-accumulating stage kernels (*__h, runtime option k_h16; host check, no GPU, nothing compiled).

Each __h kernel of clean/k/dx12/kernels/k_block.hlsl is its exact twin (the name without __h) built with one more define,
KB_F16: the same entry, code object, block, wave and arguments (the runtime passes the twin's arguments) and every other
define equal. The runtime's list of stages that k_h16 accepts (k_h16_list_ok) names exactly the stages that have such a
kernel. Run: python -m unittest clean.k.tests.test_k_h16_kernels
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "clean", "dx12"))
import build_dx12 as B  # noqa: E402

KBLOCK = os.path.join(ROOT, "clean", "k", "dx12", "kernels", "k_block.hlsl")
KWIDE = os.path.join(ROOT, "clean", "k", "dx12", "kernels", "k_block_wide.hlsl")
RUNTIME = os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.cpp")


KBLOCK_HLSLI = os.path.join(ROOT, "clean", "k", "dx12", "hlsl", "k_block.hlsli")
# The product classes every __h kernel accumulates in FP16: HIP's default mask (k_common.h KF_DEFAULT, network=fused16)
# without the merge (FP32 there too) and the FP16 softmax weights (not ported). Values from k_block.hlsli's KBF_*.
H16_CLASSES = ("IN", "QKV", "SC", "Z", "WO", "W1", "W2", "HEAD")


def class_bits():
    with open(KBLOCK_HLSLI, encoding="utf-8") as f:
        return {m.group(1): int(m.group(2)) for m in re.finditer(r"^#define KBF_(\w+) (\d+)$", f.read(), re.M)}


def mask_error(decl):
    """None when the kernel's KB_F16 is exactly the H16_CLASSES mask, else what is wrong."""
    bits = class_bits()
    want = sum(bits[c] for c in H16_CLASSES)
    got = int(decl["defines"].get("KB_F16", "0"))
    if got != want:
        return "%s: KB_F16=%d, want %d (classes %s; missing %s)" % (
            decl["name"], got, want, ",".join(H16_CLASSES), ",".join(c for c in H16_CLASSES if not got & bits[c]))
    return None


class TestKH16Kernels(unittest.TestCase):
    def test_classes_are_the_hip_default_without_merge_and_softmax(self):
        bits = class_bits()
        self.assertEqual(sorted(bits), sorted(H16_CLASSES))   # KBF_MERGE / KBF_SM have no FP16 form here
        self.assertEqual(sum(bits[c] for c in H16_CLASSES), 639)
        self.assertEqual(bits, {"IN": 1, "QKV": 2, "SC": 4, "Z": 8, "WO": 16, "W1": 32, "W2": 64, "HEAD": 512})  # HIP KF_*

    def test_mask_check_sees_a_dropped_class(self):
        """Negative control: each __h kernel with any one class dropped (and the 639 -> 1 mutation) fails the mask check."""
        bits = class_bits()
        for d in (d for d in B.kernel_decls(KBLOCK) if d["name"].endswith("__h")):
            for c in H16_CLASSES:
                m = dict(d, defines=dict(d["defines"], KB_F16=str(639 & ~bits[c])))
                self.assertIsNotNone(mask_error(m), "%s without %s passed" % (d["name"], c))
            self.assertIsNotNone(mask_error(dict(d, defines=dict(d["defines"], KB_F16="1"))))

    def test_twins(self):
        decls = {d["name"]: d for d in B.kernel_decls(KBLOCK)}
        h = [n for n in decls if n.endswith("__h")]
        self.assertTrue(h)
        for n in h:
            d, base = decls[n], decls[n[:-3]]
            for key in ("entry", "co", "block", "wave", "args"):
                self.assertEqual(d[key], base[key], "%s: %s differs from %s" % (n, key, base["name"]))
            self.assertEqual(mask_error(d), None)
            self.assertNotIn("KB_F16", base["defines"])
            rest = {k: v for k, v in d["defines"].items() if k != "KB_F16"}
            self.assertEqual(rest, base["defines"], n + ": defines other than KB_F16 differ from the exact twin")

    def test_wide_twins_keep_two_wave_groups(self):
        decls = {d["name"]: d for d in B.kernel_decls(KWIDE)}
        for stage in ("e3", "d3"):
            for form in ("", "__rodd"):
                name = "k_stagew2_" + stage + form
                with self.subTest(kernel=name):
                    base, h = decls[name], decls[name + "__h"]
                    for field in ("entry", "co", "block", "wave"):
                        self.assertEqual(h[field], base[field])
                    self.assertEqual(h["defines"]["KW_NG"], "2")
                    self.assertEqual(h["args"], base["args"])
                    self.assertEqual(h["defines"], dict(base["defines"], KW_F16="1"))
                    self.assertNotIn(name + "__q", decls)

    def test_runtime_stage_list(self):
        with open(RUNTIME, encoding="utf-8") as f:
            src = f.read()
        m = re.search(r"kFastStages\[\] = \{(.*?)\n\};", src, re.S)
        self.assertIsNotNone(m, "kFastStages not found")
        listed = set(re.findall(r'\{"(\w+)",', m.group(1)))
        have = {re.sub(r"^k_stage(?:2|w2)?_", "", n[:-3]).split("_")[0] for n in
                (d["name"] for path in (KBLOCK, KWIDE) for d in B.kernel_decls(path)) if n.endswith("__h")}
        self.assertEqual(listed, have)


if __name__ == "__main__":
    unittest.main()
