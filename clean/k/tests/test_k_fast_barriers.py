# SPDX-License-Identifier: GPL-3.0-only
"""The Fast input and output forms (k_approx a1: KI_HWMATH; a2: KO_APPROX) drop the rounding barriers (kf_pm included); every other
kernel keeps them (host check, no GPU, nothing compiled).

The barriers are opaque zeros that keep the driver from fusing or regrouping a product HIP rounds on its own. Each one
that Fast may drop is defined twice, inside one `#if <switch>` / `#else` pair: the identity (or a literal 0) for Fast, the
opaque form otherwise. Only the __a1 kernels set KI_HWMATH, only the __a2 / __a5 kernels set KO_APPROX and only the __a5
kernels set KO_FAST_VALU. kod, ko_zero and the double-word routines' products (kf_pmx) stay opaque in every form.
Run: python -m unittest clean.k.tests.test_k_fast_barriers
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "clean", "dx12"))
import build_dx12 as B  # noqa: E402

KDX = os.path.join(ROOT, "clean", "k", "dx12")
K_IN = os.path.join(KDX, "kernels", "k_in.hlsl")
K_OUT = os.path.join(KDX, "kernels", "k_out.hlsl")

# (file, switch line, definition pattern, Fast bodies, exact bodies)
GATES = (
    (os.path.join(KDX, "hlsl", "k_out.hlsli"), "#if KO_APPROX", r"^#define ko_z (.*)$", ["0u"], ["ko_zo"]),
    (os.path.join(KDX, "hlsl", "k_fp.hlsli"), "#if defined(KI_HWMATH) && KI_HWMATH",
     r"^float4? kf_rb4?\(float4? x\) \{ return (.*?); \}$", ["x", "x"], ["kf_opq(x)", "kf_opq4(x)"]),
    (K_IN, "#if KI_HWMATH", r"^float3 kf_opq3\(float3 x\) \{ return (.*?); \}", ["x"],
     ["asfloat(asuint(x) ^ kf_opq_z_)"]),
    (os.path.join(KDX, "hlsl", "k_fp.hlsli"), "#if defined(KI_HWMATH) && KI_HWMATH  // a1 (Fast): plain products, the driver may fuse and regroup them",
     r"^float[34]? kf_pm[34]?\(float[34]? a, float[34]? b\) \{ return (.*?); \}$", ["a * b"] * 3,
     ["mad(a, b, kf_nz_)", "mad(a, b, (float3)kf_nz_)", "mad(a, b, (float4)kf_nz_)", "kf_opq(a * b)",
      "asfloat(asuint(a * b) ^ kf_opq_z_)", "kf_opq4(a * b)"]),
)
# (kernel file, define, name suffixes of the forms that set it)
SWITCHES = ((K_IN, "KI_HWMATH", ("__a1",)), (K_OUT, "KO_APPROX", ("__a2", "__a5")), (K_OUT, "KO_FAST_VALU", ("__a5",)))
K_FP = GATES[1][0]
K_OUT_H = GATES[0][0]
# (file, pattern that must match once: a barrier that stays opaque in every form, or a switch's default of 0)
ALWAYS = (
    (K_OUT_H, r"(?m)^double kod\(double x\) \{ uint lo, hi; asuint\(x, lo, hi\); return asdouble\(lo \^ ko_zo, hi\); \}$"),
    (K_OUT_H, r"(?m)^    Co = mad\(R, 0\.5f, ko_zero\(\) \* G\) - 0\.5f \* B;"),
    (K_OUT, r"G = Cgg \+ mad\(Cog, ko_zero\(\), Yg\)"),
    (K_OUT_H, r"(?m)^#ifndef KO_APPROX\n#define KO_APPROX 0\n#endif$"),
    (K_IN, r"(?m)^#ifndef KI_HWMATH\n#define KI_HWMATH 0\n#endif$"),
)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def gate_block(text, switch, pattern):
    """(Fast text, exact text) of the one `switch` / #else / #endif block that defines `pattern`; None unless there is
    exactly one."""
    blocks = [b for b in re.findall(r"^" + re.escape(switch) + r"\n(.*?)^#else\n(.*?)^#endif", text, re.M | re.S)
              if re.search(pattern, b[0] + b[1], re.M)]
    return blocks[0] if len(blocks) == 1 else None


def gate_bodies(text, switch, pattern):
    """(Fast bodies, exact bodies) of `pattern`'s definitions inside their `switch` / #else / #endif block; None when
    there is not exactly one such block or the pattern is defined anywhere outside it."""
    block = gate_block(text, switch, pattern)
    if block is None:
        return None
    fast = re.findall(pattern, block[0], re.M)
    exact = re.findall(pattern, block[1], re.M)
    if len(re.findall(pattern, text, re.M)) != len(fast) + len(exact):
        return None
    return fast, exact


def double_word_errors(text):
    """Lines of the correctly rounded double-word routines (from kf2's definition on) that use the Fast-gated kf_pm
    instead of the always-opaque kf_pmx."""
    tail = text[text.index("struct kf2 {"):]
    return [line for line in tail.splitlines() if re.search(r"\bkf_pm\d?\(", line)]


def switch_errors(decls, define, suffixes):
    """Kernels whose name and setting of `define` disagree: the forms named with one of `suffixes` must set it to 1,
    every other form must not set it."""
    bad = []
    for d in decls:
        want = "1" if d["name"].endswith(suffixes) else None
        if d["defines"].get(define) != want:
            bad.append(d["name"])
    return bad


class TestKFastBarriers(unittest.TestCase):
    def test_barriers_dropped_in_fast_forms_only(self):
        for path, switch, pattern, fast, exact in GATES:
            with self.subTest(file=os.path.basename(path)):
                self.assertEqual(gate_bodies(read(path), switch, pattern), (fast, exact))

    def test_output_zero_stays_opaque(self):
        """0 x in the colour transform keeps NaN for inf x in every form: ko_zero reads the always-opaque ko_zo."""
        text = read(GATES[0][0])
        self.assertRegex(text, r"(?m)^#define ko_zo \(wg_grid_ >> 31\)$")
        self.assertRegex(text, r"(?m)^float ko_zero\(\) \{ return asfloat\(ko_zo\); \}$")

    def test_switch_set_only_in_fast_forms(self):
        for path, define, suffixes in SWITCHES:
            decls = B.kernel_decls(path)
            with self.subTest(define=define):
                self.assertTrue(any(d["name"].endswith(suffixes) for d in decls))
                self.assertEqual(switch_errors(decls, define, suffixes), [])

    def test_opaque_in_every_form(self):
        """kod (kd_exp2's rint step), ko_zero's two uses and the switches' defaults of 0 are in place."""
        for path, pattern in ALWAYS:
            with self.subTest(pattern=pattern):
                self.assertEqual(len(re.findall(pattern, read(path))), 1)

    def test_double_word_products_stay_opaque(self):
        """The error-free product and the Ziv-tested terms use kf_pmx, which a1 does not touch."""
        text = read(K_FP)
        self.assertTrue(double_word_errors(text) == [] and "kf_pmx(a, b)" in text)
        self.assertRegex(text, r"(?m)^#if KF_PM\nfloat kf_pmx\(float a, float b\) \{ return mad\(a, b, kf_nz_\); \}$")

    def test_checks_see_an_ungated_identity(self):
        """Negative controls: an identity outside its block, an exact form without its barrier, and an exact kernel
        that sets a Fast switch each fail."""
        for path, switch, pattern, fast, exact in GATES:
            text = read(path)
            with self.subTest(file=os.path.basename(path)):
                fast_text, exact_text = gate_block(text, switch, pattern)
                ungated = text + re.search(pattern, fast_text, re.M).group(0) + "\n"
                self.assertIsNone(gate_bodies(ungated, switch, pattern))
                exact_line = re.search(pattern, exact_text, re.M).group(0)
                stripped = text.replace(exact_line, exact_line.replace(exact[0], fast[0]), 1)
                self.assertNotEqual(gate_bodies(stripped, switch, pattern), (fast, exact))
        for path, define, suffixes in SWITCHES:
            decls = B.kernel_decls(path)
            exact_one = next(d for d in decls if not d["name"].endswith(suffixes))
            leaked = [dict(d, defines=dict(d["defines"], **{define: "1"})) if d is exact_one else d for d in decls]
            self.assertEqual(switch_errors(leaked, define, suffixes), [exact_one["name"]])

    def test_new_checks_see_a_violation(self):
        """Negative controls: kod on the Fast-gated ko_z, a plain zero in the colour transform, a default of 1, and the
        two-product on kf_pm each fail."""
        for (path, pattern), (old, new) in zip(ALWAYS, (("lo ^ ko_zo, hi", "lo ^ ko_z, hi"), ("ko_zero() * G", "kof(0.0f) * G"),
                                                        ("mad(Cog, ko_zero(), Yg)", "mad(Cog, kof(0.0f), Yg)"),
                                                        ("#define KO_APPROX 0", "#define KO_APPROX 1"),
                                                        ("#define KI_HWMATH 0", "#define KI_HWMATH 1"))):
            with self.subTest(pattern=pattern):
                text = read(path)
                self.assertIn(old, text)
                self.assertEqual(len(re.findall(pattern, text.replace(old, new))), 0)
        text = read(K_FP)
        broken = text.replace("const float p = kf_pmx(a, b);", "const float p = kf_pm(a, b);")
        self.assertNotEqual(broken, text)
        self.assertEqual(len(double_word_errors(broken)), 1)


if __name__ == "__main__":
    unittest.main()
