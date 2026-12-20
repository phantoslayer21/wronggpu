// SPDX-License-Identifier: GPL-3.0-only
// Test aid for clean/k/tests/test_k_filter_table_tuned.py: checks k_filter_table_preset and k_filter_table_tuned
// across all named presets and all 8 filter levels (0..7). CPU only.
#include <cstdio>
#include <cstring>
#include <vector>

#include "k_filter_table.h"

using namespace wgrt;

static bool is_f16_finite(uint16_t h) { return (h & 0x7C00u) != 0x7C00u; }

static int fail(const char* msg) {
  std::fprintf(stderr, "k_filter_table_tuned_test FAIL: %s\n", msg);
  return 1;
}

int main() {
  const size_t n = (size_t)kFilterEntries * kFilterValues;
  std::vector<uint16_t> ref1(n), ref0(n), got(n), ref_wlo24(n);
  KFilterTableParams p;

  // 1. Unknown / empty names must be rejected
  if (k_filter_table_preset(nullptr, &p)) return fail("nullptr accepted");
  if (k_filter_table_preset("", &p)) return fail("empty name accepted");
  if (k_filter_table_preset("none", &p)) return fail("none accepted as preset");
  if (k_filter_table_preset("bogus", &p)) return fail("bogus accepted");

  // 2. "base" must be bit-identical to k_filter_table(l, 1) for all 8 levels
  if (!k_filter_table_preset("base", &p)) return fail("base rejected");
  if (p.level_offset != 0) return fail("base level_offset != 0");
  for (int l = 0; l < 8; ++l) {
    k_filter_table(l, 1, ref1.data());
    k_filter_table_tuned(l, p, got.data());
    if (std::memcmp(ref1.data(), got.data(), n * 2) != 0) return fail("base != k_filter_table(l, 1)");
  }

  // 3. "th0" must be bit-identical to k_filter_table(l, 0) for all 8 levels
  if (!k_filter_table_preset("th0", &p)) return fail("th0 rejected");
  for (int l = 0; l < 8; ++l) {
    k_filter_table(l, 0, ref0.data());
    k_filter_table_tuned(l, p, got.data());
    if (std::memcmp(ref0.data(), got.data(), n * 2) != 0) return fail("th0 != k_filter_table(l, 0)");
  }

  // 4. Every non-base preset must produce finite entries and differ from base (in table bytes or level_offset)
  const char* presets[] = {
      "th0", "th15", "wlo24", "wlo30", "wlo12", "nsharp", "nsoft",
      "f2lo25", "f2off", "lm1", "lm2", "lp1", "wlo24_lp1",
      "f2off_nsharp", "f2lo25_wlo24", "f2lo25_lm1"};
  k_filter_table(5, 1, ref1.data());
  if (!k_filter_table_preset("wlo24", &p)) return fail("wlo24 rejected");
  k_filter_table_tuned(5, p, ref_wlo24.data());
  for (const char* name : presets) {
    if (!k_filter_table_preset(name, &p)) return fail(name);
    k_filter_table_tuned(5, p, got.data());
    for (size_t i = 0; i < n; ++i) {
      if ((i % 8) != 4 && (i % 8) != 7 && !is_f16_finite(got[i])) return fail("non-finite entry");
    }
    const bool bytes_diff = std::memcmp(ref1.data(), got.data(), n * 2) != 0;
    if (!bytes_diff && p.level_offset == 0) return fail("preset identical to base");
    // f2off must give identical widths for F2=0 and F2=1 on F1=1,F0=0 entries (indices 512..767 vs 1536..1791)
    if (std::strcmp(name, "f2off") == 0) {
      for (int k = 0; k < 256; ++k) {
        const size_t a = (size_t)(2 * 256 + k) * 8;
        const size_t b = (size_t)(6 * 256 + k) * 8;
        if (std::memcmp(&got[a], &got[b], 8 * 2) != 0) return fail("f2off F2=0 != F2=1");
      }
    }
    // wlo24_lp1 must combine wlo24's table with level_offset == +1
    if (std::strcmp(name, "wlo24_lp1") == 0) {
      if (p.level_offset != 1) return fail("wlo24_lp1 level_offset != 1");
      if (std::memcmp(ref_wlo24.data(), got.data(), n * 2) != 0) return fail("wlo24_lp1 bytes != wlo24");
    }
  }
  std::printf("PASS 17 presets\n");
  return 0;
}
