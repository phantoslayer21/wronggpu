# SPDX-License-Identifier: MIT
"""Model K's player-visible option text (host check, no GPU).

The create note of the opt-in k_approx option (clean/k/runtime/runtime_k.cpp, approx_note_), its a1 legacy-input line
and the front end's K mode line (clean/runtime/interop/backend.cpp) reach the player's log. They name the option as a
faster approximation and the default as the standard path (input stage); they make no claim of exactness (the project's
wording rule). The note itself is checked on a device by
clean/k/tests/test_k_runtime_d3d12.py test_k_approx_each_tag.

Run: python -m unittest clean.k.tests.test_k_option_text
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class TestKOptionText(unittest.TestCase):
    def test_k_approx_note_wording(self):
        with open(os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.cpp"), encoding="utf-8") as f:
            src = f.read()
        m = re.search(r"std::string k_approx_lead\(.*?\n}\n", src, re.S)
        self.assertIsNotNone(m, "k_approx_lead not found")
        lead = m.group(0)   # the sentence every k_approx note starts with
        self.assertIn('" (opt-in faster approximation; the default is the standard path)"', lead)
        self.assertIn("they change the output beyond the close approximation", lead)
        self.assertIn("k_approx is opt-in and turns on k_h16 by default", lead)
        self.assertNotIn("exact", lead)
        self.assertNotIn("default path is exact", src)
        m = re.search(r"approx_note_ = approx_a1_ \? std::string\((.*?);\n", src, re.S)
        self.assertIsNotNone(m, "the a1 part of the note not found")
        a1 = m.group(1)
        self.assertIn("run the standard input stage", a1)
        self.assertNotIn("exact", a1)
        m = re.search(r'frame_note_ = "(model K: k_approx=a1 [^"]*)";', src)
        self.assertIsNotNone(m, "the a1 legacy-input line not found")
        self.assertIn("run the standard input stage", m.group(1))
        self.assertNotIn("exact", m.group(1))

    def test_k_h16_option(self):
        """k_h16 (the FP16-accumulating __h stage kernels): read with k_approx only, one assignment, off by default."""
        with open(os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.cpp"), encoding="utf-8") as f:
            src = f.read()
        m = re.search(r'if \(option_given\(c, "k_approx"\)\) \{(.*?)\n  \} else \{', src, re.S)
        self.assertIsNotNone(m, "the k_approx branch not found")
        # k_h16 defaults with k_approx only and distinguishes an absent option from an explicit empty value
        self.assertIn('h16_default_ = !option_given(c, "k_h16");', m.group(1))
        self.assertIn('h16_default_ ? "e1,e0,d0,d1,e2,d2,e3,d3" : option(c, "k_h16")', m.group(1))
        self.assertIn('"; k_h16 ignored (none or a comma list of the stages ', m.group(1))
        self.assertEqual(src.count('option(c, "k_h16")'), 1)
        self.assertEqual(src.count("h16_ = kh;"), 1)
        self.assertEqual(re.findall(r'approx_note_ \+= std::string\("; (k_h16|k_f8)="\)', src), ["k_h16", "k_f8"])
        # k_f8 (the FP8 __q stage kernels) is opt-in
        self.assertIn('const std::string kf8 = option(c, "k_f8");', m.group(1))
        self.assertIn('"; k_f8 ignored (none or a comma list of the stages ', m.group(1))
        self.assertEqual(src.count('option(c, "k_f8")'), 1)
        self.assertEqual(src.count("f8d_ = kf8;"), 1)
        # k_ft (the tuned filter-shape table) is opt-in
        self.assertIn('kft = option(c, "k_ft");', m.group(1))
        self.assertEqual(src.count('option(c, "k_ft")'), 1)
        with open(os.path.join(ROOT, "clean", "k", "runtime", "runtime_k.h"), encoding="utf-8") as f:
            hdr = f.read()
        self.assertIn("std::string h16_;", hdr)
        self.assertIn("std::string f8d_;", hdr)

    def test_k_mode_line_wording(self):
        """The front end's K mode line (clean/runtime/interop/backend.cpp) names the default as the standard path and an
        opt-in mode as an approximation, with no claim of exactness."""
        with open(os.path.join(ROOT, "clean", "runtime", "interop", "backend.cpp"), encoding="utf-8") as f:
            src = f.read()
        m = re.search(r'network model K mode: network=.*?\(exact \? "([^"]*)" : "([^"]*)"\)', src, re.S)
        self.assertIsNotNone(m, "the K mode line not found")
        self.assertEqual(m.groups(), (", the standard path", ", an approximation (opt-in)"))


if __name__ == "__main__":
    unittest.main()
