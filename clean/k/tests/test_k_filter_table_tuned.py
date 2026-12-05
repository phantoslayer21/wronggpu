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

    def level(self, got):
        m = re.search(r"\bfilter_level=(\d+)\b", got["kernels"])
        self.assertIsNotNone(m, got["kernels"])
        return int(m.group(1))

    def run_frame(self, opts):
        got = FC.create(opts, frame=True)
        self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
        return got

    def test_k_ft_option_with_k_approx(self):
        base = self.run_frame(FC.FAST + ";k_ft=none")
        self.assertNotIn("k_ft", base["notes"])
        base_lvl = self.level(base)

        # Empty k_ft= turns it off too
        self.assertNotIn("k_ft", self.run_frame(FC.FAST + ";k_ft=")["notes"])

        # wlo24_lp1, named, shifts filter_level by +1 (clamped to 0..7) and records a note
        tuned = self.run_frame(FC.FAST + ";k_ft=wlo24_lp1")
        self.assertIn("; k_ft=wlo24_lp1 (tuned filter table)", tuned["notes"])
        self.assertEqual(self.level(tuned), min(7, base_lvl + 1))

        # A tuned table is not a close approximation, so the first sentence names it; the "base" preset is the standard
        lead = "model K: k_approx=a1,a2, Fast options on: %s; they change the output beyond the close approximation"
        self.assertIn(lead % "k_h16, k_ft", tuned["notes"])
        self.assertNotIn("close approximation k_approx", tuned["notes"])
        alone = self.run_frame(FC.FAST + ";k_h16=none;k_ft=wlo24_lp1")
        self.assertIn(lead % "k_ft", alone["notes"])
        every = self.run_frame(FC.FAST + ";k_h16=e1;k_f8=e1;k_ft=wlo24_lp1")
        self.assertIn(lead % "k_h16, k_f8, k_ft", every["notes"])
        for table in ("none", "base"):
            got = self.run_frame(FC.FAST + ";k_h16=none;k_ft=" + table)
            self.assertIn("model K: close approximation k_approx=a1,a2 (opt-in faster approximation; ", got["notes"])

        # An unknown preset is ignored with a note and the table stays the standard one
        bad = self.run_frame(FC.FAST + ";k_ft=not_a_preset")
        self.assertIn("; k_ft ignored (unknown preset not_a_preset)", bad["notes"])
        self.assertNotIn("k_ft=", bad["notes"])
        self.assertEqual(self.level(bad), base_lvl)

    def test_k_ft_without_k_approx(self):
        base_lvl = self.level(self.run_frame(""))
        # not read (even an unknown name), said in a note
        for opts in ("k_ft=wlo24_lp1", "k_ft=not_a_preset"):
            with self.subTest(opts=opts):
                got = self.run_frame(opts)
                self.assertIn("model K: k_ft ignored (read only with k_approx)", got["notes"])
                self.assertEqual(self.level(got), base_lvl)
        refused = FC.create("k_ft=wlo24_lp1", backend=2)
        self.assertEqual(refused["created"], "0", refused)
        self.assertIn("model K: k_ft runs on the native D3D12 device only", refused["error"])

if __name__ == "__main__":
    unittest.main()
