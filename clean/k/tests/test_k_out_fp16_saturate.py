# SPDX-License-Identifier: GPL-3.0-only
"""Model K's output kernels never store infinity into an FP16 target for a finite colour (host checks, no GPU).

The text of ko_fb (clean/k/dx12/hlsl/k_out.hlsli), of ko_store_out, the direct forms' texture store, and of the buffer
forms' output-mode branches (clean/k/dx12/kernels/k_out.hlsl) is compiled as C++, in the exact and the KO_APPROX build,
and run on colours around and beyond the FP16 maximum. Expected values follow from the requirement: an FP16 store holds
v rounded to nearest even, saturated at +-65504; NaN stays NaN; FP32 stores hold v itself.
Run: python -m unittest clean.k.tests.test_k_out_fp16_saturate
"""
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
KERNEL = os.path.join(ROOT, "clean", "k", "dx12", "kernels", "k_out.hlsl")
HLSLI = os.path.join(ROOT, "clean", "k", "dx12", "hlsl", "k_out.hlsli")

INF, NAN = float("inf"), float("nan")
VALUES = [0.0, -0.0, 1.5, 0.1, 6.0e-8, 65472.0, 65503.0, 65504.0, 65519.0, 65520.0, 72763.0, 3.0e38, INF,
          -65504.0, -65519.0, -65520.0, -1.0e30, -INF, NAN]

SHIM = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
typedef unsigned int uint;
typedef _Float16 half;
struct uint2 { uint x, y; uint2(uint a, uint b) : x(a), y(b) {} };
struct uint4 { uint x, y, z, w; };
struct float3 { float x, y, z; float3(float a, float b, float c) : x(a), y(b), z(c) {} };
struct float4 {
    float x, y, z, w;
    float4() {}
    float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
    float4(float3 v, float a) : x(v.x), y(v.y), z(v.z), w(a) {}
};
uint asuint(float f) { uint u; std::memcpy(&u, &f, 4); return u; }
uint4 asuint(float4 v) { return {asuint(v.x), asuint(v.y), asuint(v.z), asuint(v.w)}; }
uint ko_f2h(float x) { _Float16 h = (_Float16)x; unsigned short b; std::memcpy(&b, &h, 2); return b; }
float f16tof32(uint u) { unsigned short b = (unsigned short)u; _Float16 h; std::memcpy(&h, &b, 2); return (float)h; }
uint kh_u(half h) { return ko_f2h((float)h); }
struct Tex { float4 v; float4 &operator[](uint2) { return v; } } native_direct_output;
uint nd_output_rne16;
enum { KIO_OUT_RGBA32F = 0, KIO_OUT_RGBA16F = 1, KIO_OUT_RGB32F = 2 };
uint st[4];   // the stored R, G, B as FP32 bits
void wg_st64(int, uint, uint2 v) { st[0] = asuint(f16tof32(v.x & 0xffff)); st[1] = asuint(f16tof32(v.x >> 16)); st[2] = asuint(f16tof32(v.y & 0xffff)); }
void wg_stf(int, uint o, float v) { st[o / 4] = asuint(v); }
void wg_st128(int, uint, uint4 v) { st[0] = v.x; st[1] = v.y; st[2] = v.z; }
"""
MAIN = r"""
static void show(const char *route, uint in)
{
    printf("%s %08x %08x %08x %08x\n", route, in, st[0], st[1], st[2]);
}
int main(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i) {
        const uint in = (uint)strtoul(argv[i], nullptr, 16);
        float v;
        std::memcpy(&v, &in, 4);
        for (uint rne = 0; rne < 2; ++rne) {
            nd_output_rne16 = rne;
            ko_store_out(0, 0, v, v, v, (half)1);
            const float4 o = native_direct_output.v;
            st[0] = asuint(o.x), st[1] = asuint(o.y), st[2] = asuint(o.z);
            show(rne ? "tex16" : "tex32", in);
        }
        rows(KIO_OUT_RGBA16F, v, v, v);
        show("rgba16f", in);
        rows(KIO_OUT_RGB32F, v, v, v);
        show("rgb32f", in);
        rows(KIO_OUT_RGBA32F, v, v, v);
        show("rgba32f", in);
    }
}
"""


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def function(text, head):
    """The text of the function whose definition starts with `head`, up to its closing brace in column 0."""
    at = text.index("\n" + head) + 1
    return text[at:text.index("\n}\n", at) + 3]


def program():
    hlsli, kernel = read(HLSLI), read(KERNEL)
    parts = [SHIM]
    parts += [line for line in hlsli.splitlines() if line.startswith("float ko_fb(float v)")]
    parts.append(function(kernel, "void ko_store_out("))
    at = kernel.index("if (p_omode == KIO_OUT_RGBA16F) {")
    branches = kernel[at:kernel.index("#endif", at)]
    parts.append("void rows(uint p_omode, float R, float G, float B)\n{\n"
                 "    const int p_out = 0, x = 0, y = 0, p_opitch = 1;\n    const half cbar3 = (half)1;\n"
                 f"    {branches}}}\n")
    return "\n".join(parts + [MAIN])


def bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def value(u):
    return struct.unpack("<f", struct.pack("<I", u))[0]


def fp16_saturated(v):
    """v as an FP16 target must hold it, as FP32 bits."""
    v = max(-65504.0, min(65504.0, v))
    return bits(struct.unpack("<e", struct.pack("<e", v))[0])


def run(approx):
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        raise unittest.SkipTest("needs a C++ compiler with _Float16")
    with tempfile.TemporaryDirectory(dir=os.environ.get("WG_TEST_TMP")) as d:
        src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
        with open(src, "w", encoding="utf-8") as f:
            f.write(program())
        env = dict(os.environ, TMPDIR=d)
        subprocess.run([cxx, "-std=c++17", "-O0", f"-DKO_APPROX={approx}", src, "-o", exe], check=True, env=env)
        args = [f"{bits(v):08x}" for v in VALUES]
        out = subprocess.run([exe, *args], check=True, capture_output=True, text=True).stdout
    rows = [line.split() for line in out.splitlines()]
    return [(r[0], int(r[1], 16), [int(c, 16) for c in r[2:]]) for r in rows]


class TestFp16Store(unittest.TestCase):
    def check(self, approx):
        rows = run(approx)
        self.assertEqual(len(rows), 5 * len(VALUES))
        for route, in_bits, stored in rows:
            v = value(in_bits)
            fp16 = route in ("tex16", "rgba16f")
            for got in stored:
                with self.subTest(route=route, v=v):
                    if v != v:
                        self.assertNotEqual(value(got), value(got), "NaN stays NaN")
                    else:
                        self.assertEqual(f"{got:08x}", f"{fp16_saturated(v) if fp16 else in_bits:08x}")

    def test_exact(self):
        self.check(0)

    def test_approx(self):
        self.check(1)


if __name__ == "__main__":
    unittest.main()
