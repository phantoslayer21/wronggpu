# SPDX-License-Identifier: GPL-3.0-only
"""Tuned filter-shape table presets and runtime option k_ft (Model K Fast, CPU only).

Compiles and runs k_filter_table_tuned_test.cpp against clean/k/runtime/k_filter_table.cpp (skipped without a C++
compiler, as test_k_runtime_tables.py) and exercises k_ft through the fake D3D12 create harness.
"""
import os
import re
import subprocess
import unittest

from clean.k.tests import test_k_fast_create as FC
from clean.k.tests import test_k_runtime_tables as T

HERE = os.path.dirname(os.path.abspath(__file__))
SRCS = [os.path.join(HERE, "k_filter_table_tuned_test.cpp"), os.path.join(T.RUNTIME_K, "k_filter_table.cpp")]
_EXE = {}


def exe():
    if "path" not in _EXE:
        out = os.path.join(T.build_dir(), "k_filter_table_tuned_test" + T.EXE)
        T.compiler()[1](SRCS, out, [T.RUNTIME_K])
        _EXE["path"] = out
    return _EXE["path"]


class TestKFilterTableTuned(unittest.TestCase):
    def setUp(self):
        T.compiler()

    def test_presets_and_tables(self):
        r = subprocess.run([exe()], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS 17 presets", r.stdout)

    def test_k_ft_option_in_fast_and_exact(self):
        base = FC.create("k_mode=fast;k_ft=none", frame=True)
        self.assertEqual((base["created"], base.get("frame")), ("1", "1"), base["error"])
        self.assertNotIn("k_ft=", base["notes"])
        m_base = re.search(r"\bfilter_level=(\d+)\b", base["kernels"])
        self.assertIsNotNone(m_base, base["kernels"])
        base_lvl = int(m_base.group(1))

        # Empty k_ft= turns it off too
        off_empty = FC.create("k_mode=fast;k_ft=", frame=True)
        self.assertEqual((off_empty["created"], off_empty.get("frame")), ("1", "1"), off_empty["error"])
        self.assertNotIn("k_ft=", off_empty["notes"])

        # Named preset wlo24_lp1 (and default k_mode=fast) shifts filter_level by +1 (clamped to 0..7) and records note
        for opts in ("k_mode=fast", "k_mode=fast;k_ft=wlo24_lp1"):
            with self.subTest(opts=opts):
                tuned = FC.create(opts, frame=True)
                self.assertEqual((tuned["created"], tuned.get("frame")), ("1", "1"), tuned["error"])
                self.assertIn("; k_ft=wlo24_lp1 (tuned filter table)", tuned["notes"])
                m_tuned = re.search(r"\bfilter_level=(\d+)\b", tuned["kernels"])
                self.assertIsNotNone(m_tuned, tuned["kernels"])
                self.assertEqual(int(m_tuned.group(1)), min(7, base_lvl + 1))

        # Unknown preset fails create in Fast
        bad = FC.create("k_mode=fast;k_ft=not_a_preset")
        self.assertEqual(bad["created"], "0")
        self.assertIn("unknown k_ft not_a_preset", bad["error"])

        # Exact and overriding k_approx ignore k_ft completely (even an unknown name)
        for opts in ("k_mode=exact;k_ft=wlo24_lp1", "k_mode=exact;k_ft=not_a_preset",
                     "k_ft=wlo24_lp1", "k_mode=fast;k_ft=wlo24_lp1;k_approx=a2"):
            with self.subTest(opts=opts):
                got = FC.create(opts, frame=True)
                self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
                self.assertNotIn("k_ft=", got["notes"])
                m = re.search(r"\bfilter_level=(\d+)\b", got["kernels"])
                self.assertEqual(int(m.group(1)), base_lvl)


if __name__ == "__main__":
    unittest.main()
