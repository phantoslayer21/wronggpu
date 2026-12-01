# SPDX-License-Identifier: GPL-3.0-only
"""The Fast FP16-accumulating stage kernels (*__h, runtime option k_h16; host checks, no GPU).

Each __h kernel of clean/k/dx12/kernels/k_block.hlsl is its exact twin (the name without __h) built with one more define,
KB_F16: the same entry, code object, block, wave and arguments (the runtime passes the twin's arguments) and every other
define equal. The runtime's list of stages that k_h16 accepts (k_h16_list_ok) names exactly the stages that have such a
kernel. Run: python -m unittest clean.k.tests.test_k_h16_kernels
"""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from clean.k.tests import test_k_runtime_tables as T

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

    def test_fp8_twins(self):
        """The narrow FP8 kernels use KB_F8=3 for fixed mixing and KB_F8=2 for softmax stages."""
        decls = {d["name"]: d for d in B.kernel_decls(KBLOCK)}
        q = sorted(n for n in decls if n.endswith("__q"))
        self.assertEqual(q, sorted(n[:-3] + "__q" for n in decls if n.endswith("__h")))
        for n in q:
            d, h = decls[n], decls[n[:-3] + "__h"]
            for key in ("entry", "co", "block", "wave"):
                self.assertEqual(d[key], h[key], "%s: %s differs from %s" % (n, key, h["name"]))
            self.assertEqual(d["args"], h["args"] + ",s104:p8.b40", n)
            self.assertEqual(d["defines"].get("KB_F8"), "3" if n.startswith("k_stage2_") else "2", n)
            self.assertEqual({k: v for k, v in d["defines"].items() if k != "KB_F8"}, h["defines"], n)
        with open(KBLOCK_HLSLI, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("#define KBF8_ATT 1", src)
        self.assertIn("#define KBF8_MLP 2", src)

    def test_fp8_conversion_saturates_and_normalization_keeps_small_inputs(self):
        # Compile the shader's conversion and clamp on the CPU, with the shader's software E4M3 encoder
        # standing in for the AGS hardware instruction.
        dx12 = Path(ROOT) / "clean" / "dx12" / "hlsl"
        math = (dx12 / "wg_math.hlsli").read_text(encoding="utf-8")
        platform = (dx12 / "wg_platform.hlsli").read_text(encoding="utf-8")
        block = Path(KBLOCK_HLSLI).read_text(encoding="utf-8")
        source = Path(T.build_dir()) / "k_fp8_cvt.cpp"
        exe = source.with_name("k_fp8_cvt" + T.EXE)
        source.write_text(r'''#include <cstdio>
#include "fpconv.h"
using uint = uint32_t;
using wgrt::f32_bits;
using wgrt::bits_f32;
using std::isnan;
using std::nearbyint;
float min(float a, float b) { return std::fmin(a, b); }
float max(float a, float b) { return std::fmax(a, b); }
#define asuint f32_bits
#define asfloat bits_f32
#define round nearbyint
struct v8f { float v[8]; };
struct uint2 { uint x, y; };
struct uint4 { uint v[4]; };
float wgk_elf(uint4 v, uint i) { return wgrt::f16_to_f32(uint16_t(v.v[i / 2] >> (16 * (i % 2)))); }
using wgrt::f16_to_f32;
#define wg_h2f f16_to_f32
using wgrt::f32_to_f16;
#define wg_f2h f32_to_f16
using std::abs;
''' + re.search(r"uint wg_e4m3_hw\(.*?\n}", math, re.S)[0]
            + re.search(r"float wg_sat448\(.*?}", platform)[0] + r'''
uint2 wg_pack_q8_nc_ags(v8f d) {
    uint2 p = {};
    for (uint i = 0; i < 8; ++i)
        (i < 4 ? p.x : p.y) |= wg_e4m3_hw(d.v[i]) << (8 * (i % 4));
    return p;
}
''' + re.search(r"uint2 wg_pack_q8_ags\(.*?\n}", platform, re.S)[0].replace("[unroll] ", "")
            + re.search(r"v8f kb8_norm\(.*?\n}", block, re.S)[0].replace("[unroll] ", "")
            + re.search(r"uint2 kb8_cvt\(.*?}", block)[0] + r'''
void report(v8f d) {
    const uint2 p = kb8_cvt(d);
    for (uint i = 0; i < 8; ++i)
        std::printf("%02x ", ((i < 4 ? p.x : p.y) >> (8 * (i % 4))) & 255u);
}
int main() {
    const auto qp = [](float x) { return wgrt::e4m3_value(wg_e4m3_hw(x)); };
    const float vt = float(qp(1.44140625f) * qp(256.0f * 1.19140625f));
    report({447.0f, 448.0f, 449.0f, 464.0f, 480.0f, 1e30f, -480.0f, INFINITY});
    report({NAN, -NAN, -INFINITY, vt, 1.0f, -1.0f, 0.0f, -0.0f});
    const uint4 x = {{0x0cb8u, 0x8cb8u, 0, 0}}, g = {{0x50005000u, 0x50005000u, 0, 0}};
    report(kb8_norm(x, g, 4096.0f));
}
''', encoding="utf-8")
        T.compiler()[1]([str(source)], str(exe), [T.RUNTIME])
        got = subprocess.check_output([str(exe)], text=True).split()
        self.assertEqual(got[:16], ["7e"] * 6 + ["fe", "7e", "ff", "ff", "fe", "7e", "38", "b8", "00", "80"])
        self.assertEqual(got[16:], ["61", "00", "e1", "00", "00", "00", "00", "00"])

    def test_kf8params_layout(self):
        """The HLSL argument block of the __q kernels lays out KF8Params as runtime_k.h does: 8 pointers, then 10 floats."""
        with open(os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.h"), encoding="utf-8") as f:
            hdr = f.read()
        body = re.search(r"struct KF8Params \{(.*?)\};", hdr, re.S).group(1)
        ptrs = re.findall(r"DevPtr\s+([\w, ]+);", body)
        floats = re.findall(r"float\s+([\w, ]+);", body)
        hp = [x.strip() for g in ptrs for x in g.split(",")]
        hf = [x.strip() for g in floats for x in g.split(",")]
        for path, flag in ((KBLOCK, "KB_F8"), (KWIDE, "KW_F8")):
            k = Path(path).read_text(encoding="utf-8")
            m = re.search(r"#if " + flag + r"\n\s*uint (Q_[\w, ]+);.*?\n\s*float (Q_[\w, ]+);", k, re.S)
            self.assertIsNotNone(m, path)
            kp = [x.strip()[2:] for x in m.group(1).split(",")]
            kf = [x.strip()[2:] for x in m.group(2).split(",")]
            self.assertEqual((kp, kf), (hp, hf), path)
            self.assertEqual((len(kp), len(kf)), (8, 10), path)

    def test_wide_twins_keep_two_wave_groups(self):
        decls = {d["name"]: d for d in B.kernel_decls(KWIDE)}
        for stage in ("e3", "d3"):
            for form in ("", "__rodd"):
                name = "k_stagew2_" + stage + form
                with self.subTest(kernel=name):
                    base, h, q = (decls[name + suffix] for suffix in ("", "__h", "__q"))
                    for twin in (h, q):
                        for field in ("entry", "co", "block", "wave"):
                            self.assertEqual(twin[field], base[field])
                        self.assertEqual(twin["defines"]["KW_NG"], "2")
                    self.assertEqual(h["args"], base["args"])
                    self.assertEqual(q["args"], h["args"] + ",s104:p8.b40")
                    self.assertEqual(h["defines"], dict(base["defines"], KW_F16="1"))
                    self.assertEqual(q["defines"], dict(h["defines"], KW_F8="1"))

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
