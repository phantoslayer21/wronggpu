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


KCOMMON_HLSLI = os.path.join(ROOT, "clean", "k", "dx12", "hlsl", "k_common.hlsli")
OPQ_DEFS = re.compile(r"^uint4? wgk_opq4?\(uint4? v\) \{ return (.*?); \}$", re.M)


def opq_forms(text):
    """(Fast forms, exact forms) of wgk_opq / wgk_opq4: the definitions inside the KB_F16 branch and inside its #else;
    None when the file does not hold exactly that one KB_F16 / #else pair with all four definitions."""
    m = re.search(r"^#if defined\(KB_F16\) && KB_F16\n(.*?)^#else\n(.*?)^#endif", text, re.M | re.S)
    if not m or len(OPQ_DEFS.findall(text)) != 4:
        return None
    return OPQ_DEFS.findall(m.group(1)), OPQ_DEFS.findall(m.group(2))


class TestKH16Kernels(unittest.TestCase):
    def test_rounding_barriers_dropped_in_fast_forms_only(self):
        """The __h forms (KB_F16) take wgk_opq / wgk_opq4 as the identity; every other kernel keeps the opaque zero."""
        with open(KCOMMON_HLSLI, encoding="utf-8") as f:
            forms = opq_forms(f.read())
        self.assertIsNotNone(forms)
        self.assertEqual(forms[0], ["v", "v"])
        self.assertEqual(forms[1], ["v ^ (wgk_zero() * 0x10001u)"] * 2)

    def test_barrier_check_sees_an_ungated_identity(self):
        """Negative control: an identity outside the KB_F16 branch, or an exact form without the xor, fails."""
        with open(KCOMMON_HLSLI, encoding="utf-8") as f:
            text = f.read()
        ungated = re.sub(r"^#if defined\(KB_F16\) && KB_F16\n.*?^#else\n(.*?)^#endif\n", r"\1", text, flags=re.M | re.S)
        self.assertIsNone(opq_forms(ungated))
        no_xor = text.replace("v ^ (wgk_zero() * 0x10001u)", "v")
        self.assertNotEqual(opq_forms(no_xor)[1], ["v ^ (wgk_zero() * 0x10001u)"] * 2)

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
        # the rolled e0 __h form has no twin: e0 on FP8 launches k_stage2_e0__q
        twinned = [n for n in decls if n.endswith("__h") and n != "k_stage2_e0_mr__h"]
        self.assertEqual(q, sorted(n[:-3] + "__q" for n in twinned))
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
        # Compile the shader's conversion, clamp, norm and activation helpers on the CPU, with wg_e4m3_hw standing in
        # for the AGS hardware instruction.
        dx12 = Path(ROOT) / "clean" / "dx12" / "hlsl"
        math = (dx12 / "wg_math.hlsli").read_text(encoding="utf-8")
        block = Path(KBLOCK_HLSLI).read_text(encoding="utf-8")
        wide = Path(KWIDE).read_text(encoding="utf-8")
        self.assertNotIn("wg_pack_q8_ags", block)
        self.assertNotIn("wg_pack_q8_ags", wide)
        kb8_norm_src = re.search(r"v8f kb8_norm\(.*?\n}", block, re.S)[0]
        self.assertNotIn("wg_f2h", kb8_norm_src)
        source = Path(T.build_dir()) / "k_fp8_cvt.cpp"
        exe = source.with_name("k_fp8_cvt" + T.EXE)
        source.write_text(r'''#include <cmath>
#include <cstdio>
#include "fpconv.h"
using uint = uint32_t;
using wgrt::f32_bits;
using wgrt::bits_f32;
using std::isnan;
using std::nearbyint;
float min(float a, float b) { return std::fmin(a, b); }
float max(float a, float b) { return std::fmax(a, b); }
float mad(float a, float b, float c) { return std::fma(a, b, c); }
#define asuint f32_bits
#define asfloat bits_f32
#define round nearbyint
struct v8f { float v[8]; };
struct uint2 { uint x, y; };
struct uint4 { uint v[4]; };
float wgk_elf(uint4 v, uint i) { return wgrt::f16_to_f32(uint16_t(v.v[i / 2] >> (16 * (i % 2)))); }
using std::abs;
static float Q_L = 4.0f, Q_Hs = 440.0f, Q_A2 = 0.412109375f, Q_B2 = 0.0810546875f, Q_c0 = 0.5f;
''' + re.search(r"uint wg_e4m3_hw\(.*?\n}", math, re.S)[0] + r'''
uint2 wg_pack_q8_nc_ags(v8f d) {
    uint2 p = {};
    for (uint i = 0; i < 8; ++i)
        (i < 4 ? p.x : p.y) |= wg_e4m3_hw(d.v[i]) << (8 * (i % 4));
    return p;
}
''' + kb8_norm_src.replace("[unroll] ", "")
            + re.search(r"float kb8_sat448\(.*?\n}", block, re.S)[0]
            + re.search(r"uint2 kb8_cvt_sat\(.*?\n}", block, re.S)[0].replace("[unroll] ", "")
            + re.search(r"uint2 kb8_cvt\(.*?}", block)[0]
            + re.search(r"float kw_fp8_sat448\(.*?\n}", wide, re.S)[0]
            + re.search(r"uint2 kw_fp8_cvt_sat\(.*?\n}", wide, re.S)[0].replace("[unroll] ", "")
            + re.search(r"uint2 kw_fp8_activation\(.*?\n}", wide, re.S)[0].replace("[unroll] ", "") + r'''
void dump(uint2 p) {
    for (uint i = 0; i < 8; ++i)
        std::printf("%02x ", ((i < 4 ? p.x : p.y) >> (8 * (i % 4))) & 255u);
}
int main() {
    const float snan = bits_f32(0x7f800001u);
    const v8f hi = {447.0f, 448.0f, 449.0f, 464.0f, 480.0f, 1e30f, -480.0f, INFINITY};
    const v8f sp = {NAN, -NAN, -INFINITY, snan, 1.0f, -1.0f, 0.0f, -0.0f};
    dump(kb8_cvt_sat(hi));
    dump(kb8_cvt_sat(sp));
    dump(kw_fp8_cvt_sat(hi));
    dump(kw_fp8_cvt_sat(sp));
    const uint4 x = {{0x0cb8u, 0x8cb8u, 0, 0}}, g = {{0x50005000u, 0x50005000u, 0, 0}};
    dump(kb8_cvt(kb8_norm(x, g, 4096.0f)));
    const int k1 = 3, m = 1 - k1;
    Q_L = std::ldexp(1.0f, k1 + 1);
    Q_Hs = std::ldexp(440.0f, -m);
    Q_A2 = std::ldexp(0.412109375f, m - k1);
    Q_B2 = std::ldexp(0.0810546875f, m - 2 * k1);
    Q_c0 = std::ldexp(1.0f, m - 1);
    dump(kw_fp8_activation({-1e30f, -Q_L, -1.0f, 0.0f, Q_Hs, 1e30f, INFINITY, NAN}));
}
''', encoding="utf-8")
        T.compiler()[1]([str(source)], str(exe), [T.RUNTIME])
        got = subprocess.check_output([str(exe)], text=True).split()
        want_sat = ["7e"] * 6 + ["fe", "7e", "ff", "ff", "fe", "ff", "38", "b8", "00", "80"]
        want_act = ["80", "80", "9e", "00", "7e", "7e", "7e", "00"]
        self.assertEqual(got[:16], want_sat)
        self.assertEqual(got[16:32], want_sat)
        self.assertEqual(got[32:40], ["61", "00", "e1", "00", "00", "00", "00", "00"])
        self.assertEqual(got[40:48], want_act)

    def test_fp8_stage_quantized_bounds_prevent_e4m3_overflow(self):
        # Compile fp8_stage from runtime_k.cpp on synthetic fixed-mixing stage blobs where unquantized bounds
        # overshoot 464 after E4M3 quantization of both operands (v and z) or subnormal norm gain (1.225).
        rt_src = Path(RUNTIME).read_text(encoding="utf-8")
        math_src = (Path(ROOT) / "clean" / "dx12" / "hlsl" / "wg_math.hlsli").read_text(encoding="utf-8")
        m_sec = re.search(r"(size_t al256\(.*?^StageSec stage_sections\(.*?^\})", rt_src, re.S | re.M)
        m_f8 = re.search(r"(float blob_h\(.*?^F8Stage fp8_stage\(.*?^\})", rt_src, re.S | re.M)
        self.assertIsNotNone(m_sec, "stage_sections not found in runtime_k.cpp")
        self.assertIsNotNone(m_f8, "fp8_stage not found in runtime_k.cpp")
        source = Path(T.build_dir()) / "k_fp8_stage_bounds.cpp"
        exe = source.with_name("k_fp8_stage_bounds" + T.EXE)
        source.write_text(r'''#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "fpconv.h"
#include "k_pack.h"
#include "model_k.h"
#include "runtime_k.h"
using uint = uint32_t;
using wgrt::f32_bits;
using wgrt::bits_f32;
using std::nearbyint;
float min(float a, float b) { return std::fmin(a, b); }
#define asuint f32_bits
#define asfloat bits_f32
#define round nearbyint
''' + re.search(r"uint wg_e4m3_hw\(.*?\n}", math_src, re.S)[0] + r'''
namespace wgrt {
''' + m_sec.group(1) + "\n" + m_f8.group(1) + r'''
}  // namespace wgrt

static void set_h(std::vector<uint8_t>& blob, size_t off, size_t i, float v) {
    uint16_t h = wgrt::f32_to_f16(v);
    std::memcpy(&blob[off + 2 * i], &h, 2);
}

static std::vector<uint8_t> make_blob(const wgrt::KStageInfo& s, float g1v, float wvv, float mv) {
    const auto sec = wgrt::stage_sections(s);
    const auto bs = wgrt::block_sections(s);
    std::vector<uint8_t> blob(sec.block + bs.size, 0);
    set_h(blob, sec.block + bs.g1, 0, g1v);
    set_h(blob, sec.block + bs.qkv, 0, wvv);
    set_h(blob, sec.block + bs.mix, 0, mv);
    set_h(blob, sec.block + bs.wo, 0, 1.0f);
    set_h(blob, sec.block + bs.w1, 0, 1.0f);
    set_h(blob, sec.block + bs.w2, 0, 1.0f);
    return blob;
}

int main() {
    const wgrt::KStageInfo& s = *wgrt::k_stage("e0");
    // Case 1: unquantized bv = 1.225 * 1.1875 * 1.19140625 = 1.733 < 1.75 -> kv = 8 -> e4m3(1.5) * e4m3(320) = 480 > 464.
    {
        auto blob = make_blob(s, 1.1875f, 1.19140625f, 1.0f);
        auto r = wgrt::fp8_stage(s, blob);
        if (!r.why.empty()) { std::printf("case1_rejected %s\n", r.why.c_str()); return 1; }
        const float n8 = (float)wgrt::e4m3_value(wg_e4m3_hw(1.22461f * 1.1875f));
        const float w8 = (float)wgrt::e4m3_value(r.bytes[r.q.wqkv]);
        const float av = n8 * w8;
        const uint av_code = wg_e4m3_hw(av);
        const float vf = (float)wgrt::e4m3_value(av_code);
        const float m8 = (float)wgrt::e4m3_value(r.bytes[r.q.mix]);
        const float z = (vf * m8) * r.q.sz;
        const uint z_code = wg_e4m3_hw(z);
        std::printf("case1 av=%.3f code=%02x z=%.3f code=%02x\n", av, av_code, z, z_code);
        if (av > 448.0f || av_code == 0x7fu || av_code == 0xffu) return 2;
        if (z > 448.0f || z_code == 0x7fu || z_code == 0xffu) return 3;
    }
    // Case 2: unquantized rm * bv = 76.25 * 1.4547 = 110.9 < 112 -> old kz = 2 -> 384 * 20480 * 2^-14 = 480 > 464.
    {
        const auto sec = wgrt::stage_sections(s);
        const auto bs = wgrt::block_sections(s);
        auto blob = make_blob(s, 1.1875f, 1.0f, 1.19140625f);
        for (size_t k = 0; k < 64; ++k) set_h(blob, sec.block + bs.mix, k, 1.19140625f);
        auto r = wgrt::fp8_stage(s, blob);
        if (!r.why.empty()) { std::printf("case2_rejected %s\n", r.why.c_str()); return 4; }
        const float n8 = (float)wgrt::e4m3_value(wg_e4m3_hw(1.22461f * 1.1875f));
        const float w8 = (float)wgrt::e4m3_value(r.bytes[r.q.wqkv]);
        const float vf = (float)wgrt::e4m3_value(wg_e4m3_hw(n8 * w8));
        float az = 0.0f;
        for (size_t k = 0; k < 64; ++k) az += vf * (float)wgrt::e4m3_value(r.bytes[r.q.mix + k]);
        const float z = az * r.q.sz;
        const uint z_code = wg_e4m3_hw(z);
        std::printf("case2 z=%.3f code=%02x\n", z, z_code);
        if (z > 448.0f || z_code == 0x7fu || z_code == 0xffu) return 5;
    }
    // Case 3: subnormal norm bound rejects g1max = 400 (1.01*400 < 448, but 1.225*400 = 490 >= 448).
    {
        auto blob = make_blob(s, 400.0f, 1.0f, 1.0f);
        auto r = wgrt::fp8_stage(s, blob);
        std::printf("case3 why=%s\n", r.why.c_str());
        if (r.why != "|g1| >= 448") return 6;
    }
    return 0;
}
''', encoding="utf-8")
        srcs = [str(source), os.path.join(T.RUNTIME_K, "model_k.cpp"), os.path.join(T.RUNTIME_K, "k_pack.cpp")]
        T.compiler()[1](srcs, str(exe), [T.RUNTIME, T.RUNTIME_K])
        out = subprocess.check_output([str(exe)], text=True)
        self.assertIn("case1 av=", out)
        self.assertIn("case2 z=", out)
        self.assertIn("case3 why=|g1| >= 448", out)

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
