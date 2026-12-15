# SPDX-License-Identifier: GPL-3.0-only
"""Model K's output kernels saturate FP16 stores only in the KO_APPROX build (host checks, no GPU).

The text of ko_fb (clean/k/dx12/hlsl/k_out.hlsli), of ko_store_out, the direct forms' texture store, and of the buffer
forms' output-mode branches (clean/k/dx12/kernels/k_out.hlsl) is compiled as C++, in the exact and the KO_APPROX build,
and run on colours around and beyond the FP16 maximum. Expected values follow from the requirement. An FP16 store holds
v rounded to nearest even. The exact build keeps FP16 overflow: |v| >= 65520 and +-inf store +-inf. The KO_APPROX build
saturates at +-65504. NaN stays NaN, and FP32 stores hold v itself. The C++ converts FP16 by bit manipulation, without
_Float16 or __fp16, so the test also builds with MSVC's clang++, which has no __truncsfhf2 or __extendhfsf2.
Run: python -m unittest clean.k.tests.test_k_out_fp16_saturate
"""
import math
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
uint ko_f2h(float x) {
    unsigned int bits;
    std::memcpy(&bits, &x, sizeof(bits));
    unsigned int sign = (bits >> 16) & 0x8000u;
    unsigned int abs = bits & 0x7fffffffu;
    if (abs >= 0x7f800000u) {
        unsigned int mant = bits & 0x7fffffu;
        if (mant == 0) return sign | 0x7c00u;
        unsigned int nan = (mant >> 13) & 0x3ffu;
        return sign | 0x7c00u | nan | 0x0200u;
    }
    if (abs > 0x477fefffu) return sign | 0x7c00u;
    if (abs < 0x38800000u) {
        if (abs < 0x33000001u) return sign;
        unsigned int mant = (bits & 0x7fffffu) | 0x800000u;
        int shift = 126 - (int)((bits >> 23) & 0xffu);
        unsigned int half = mant >> shift;
        unsigned int mask = (1u << shift) - 1u;
        unsigned int rem = mant & mask;
        unsigned int mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) half++;
        return sign | half;
    }
    unsigned int mant = bits & 0x7fffffu;
    unsigned int exp = (bits >> 23) & 0xffu;
    unsigned int half = (exp - 112u) << 10;
    unsigned int rem = mant & 0x1fffu;
    half |= mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    if ((half & 0x7c00u) == 0x7c00u) return sign | 0x7c00u;
    return sign | half;
}
float f16tof32(uint u) {
    unsigned int h = u & 0xffffu;
    unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exp = (h >> 10) & 0x1fu;
    unsigned int mant = h & 0x3ffu;
    unsigned int bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
struct half {
    unsigned short b;
    half() : b(0) {}
    half(float f) : b((unsigned short)ko_f2h(f)) {}
    operator float() const { return f16tof32(b); }
};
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
uint kh_u(half h) { return h.b; }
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
    parts.append(function(hlsli, "float ko_fb("))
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


def fp16_stored(v, approx):
    """The FP32 bits an FP16 target must hold for v: KO_APPROX saturates at +-65504, exact overflows to +-inf."""
    if approx:
        v = max(-65504.0, min(65504.0, v))
    try:
        return bits(struct.unpack("<e", struct.pack("<e", v))[0])
    except OverflowError:  # finite |v| >= 65520 rounds past the FP16 maximum
        return bits(math.copysign(INF, v))


def run(approx):
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        raise unittest.SkipTest("needs a C++ compiler")
    with tempfile.TemporaryDirectory(dir=os.environ.get("WG_TEST_TMP")) as d:
        src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t.exe" if os.name == "nt" else "t")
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
                        self.assertEqual(f"{got:08x}", f"{fp16_stored(v, approx) if fp16 else in_bits:08x}")

    def test_no_compiler_fp16_types(self):
        # MSVC's clang++ lacks __truncsfhf2 / __extendhfsf2, which these types would need; Linux links them fine.
        text = program()
        self.assertNotIn("_Float16", text)
        self.assertNotIn("__fp16", text)

    def test_exact(self):
        self.check(0)

    def test_approx(self):
        self.check(1)


if __name__ == "__main__":
    unittest.main()
