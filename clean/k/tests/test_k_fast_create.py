# SPDX-License-Identifier: GPL-3.0-only
"""KRuntime::create on the native D3D12 backend for Model K Fast (k_approx) options against a fake device
(clean/k/tests/k_fast_create_test.cpp: no memory, no arithmetic, pipeline-preparation or signature failures forced for
named kernels). CPU only; compiled with the first available C++ compiler (as test_k_runtime_tables.py), skipped without
one.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from clean.k.reference.network import random_network_params
from clean.k.tests import test_k_runtime_tables as T
from clean.k.tests.test_k_runtime_gpu import write_k_model

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = T.CLEAN
SRCS = [os.path.join(HERE, "k_fast_create_test.cpp"), os.path.join(T.RUNTIME_K, "runtime_k.cpp"),
        os.path.join(T.RUNTIME_K, "k_filter_table.cpp"), os.path.join(T.RUNTIME_K, "model_k_load.cpp"),
        os.path.join(T.RUNTIME_K, "model_k.cpp"), os.path.join(T.RUNTIME_K, "k_pack.cpp"),
        os.path.join(T.RUNTIME, "embedded.cpp"), os.path.join(T.CONV, "src", "sha256.cpp"),
        os.path.join(T.CONV, "src", "json.cpp")]
_S = {}
# Fast on this tree: both close approximations (clean/k/dx12/README.md)
FAST = "k_approx=a1,a2"
# the create note's first sentence for FAST with the given Fast options in effect
LEAD = ("model K: k_approx=a1,a2, Fast options on: {}; they change the output beyond the close "
        "approximation (k_approx is opt-in and turns on k_h16 by default; the other Fast options are opt-in; ")
DEFAULT_LEAD = LEAD.format("k_h16")


def exe():
    if "exe" not in _S:
        out = os.path.join(T.build_dir(), "k_fast_create_test" + T.EXE)
        T.compiler()[1](SRCS, out, [T.RUNTIME_K, T.RUNTIME], defines=["WG_DEV_DIAGNOSTICS"])
        _S["exe"] = out
    return _S["exe"]


def fixture(drop=()):
    """build dir with dx12/manifest.json naming every port of the model K set (less drop), and a synthetic model dir."""
    key = ("fx", tuple(sorted(drop)))
    if key not in _S:
        root = tempfile.mkdtemp(prefix="wg_fast_create_", dir=os.environ.get("WG_TEST_TMP"))
        sets = os.path.join(CLEAN, "dx12", "kernel_sets.json")
        with open(sets) as f:
            ks = json.load(f)
        drop_set = set(drop)
        names = {n: co for k in ks for n, co in ks[k] if n not in drop_set}
        os.makedirs(os.path.join(root, "build", "dx12"))
        with open(os.path.join(root, "build", "dx12", "manifest.json"), "w") as f:
            json.dump({"kernels": [{"name": n, "co": co} for n, co in sorted(names.items())]}, f)
        _, mp = write_k_model(os.path.join(root, "model"), random_network_params(11))
        _S[key] = (root, os.path.join(root, "build"), os.path.join(root, "model"), mp)
    return _S[key]


def create(options="", fails=(), badsig=(), drop=(), frame=False, direct=False, backend=3, mix=False):
    root, build, model, mp = fixture(drop)
    options = "model_k_map=" + mp + (";" + options if options else "")
    args = [exe(), build, model, mp, options]
    args += ["fail:" + f for f in fails] + ["badsig:" + b for b in badsig] + ["backend:%d" % backend]
    smx = "mix_unchecked" if mix else "rodd_unchecked"
    if direct:
        args[4] += ";k_smx_test=" + smx
        args.append("--direct-frame")
    elif frame:
        args[4] += ";k_smx_test=" + smx
        args.append("--frame")
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = {"prepared": [], "launched": {}}
    for ln in r.stdout.splitlines():
        key, _, rest = ln.partition(" ")
        if key == "prepared":
            out["prepared"].append(rest)
        elif key == "launched":
            k, n = rest.rsplit(" ", 1)
            out["launched"][k] = int(n)
        else:
            out[key] = rest
    return out


def tearDownModule():
    for k, v in list(_S.items()):
        if isinstance(k, tuple) and k[0] == "fx":
            shutil.rmtree(v[0], ignore_errors=True)
    _S.clear()


class TestFastCreate(unittest.TestCase):
    def setUp(self):
        T.compiler()

    def test_exact_create_prepares_standard_kernels(self):
        got = create()
        self.assertIn("k_stage2_e0", got["prepared"])
        self.assertIn("k_stage2_e1", got["prepared"])

    def test_k_out_selects_a_fast_pixel_pipeline(self):
        taken = "k_out=a5 (opt-in output approximation)"
        cases = (
            (FAST + ";k_out=a5", "a5", taken),
            ("k_approx=a2;k_out=a5", "a5", taken),
            (FAST, "a2", None),
            (FAST + ";k_out=off", "a2", None),
            (FAST + ";k_out=a2", "a2", "k_out ignored (off or a5)"),
            (FAST + ";k_out=a3", "a2", "k_out ignored (off or a5)"),
            (FAST + ";k_out=a4", "a2", "k_out ignored (off or a5)"),
            ("k_approx=a1;k_out=a5", None, "k_out ignored (requires the a2 compact output path)"),
            ("k_approx=a1;k_head=full;k_out=a5", None, "k_out ignored (requires the a2 compact output path)"),
            ("k_out=a5", None, "k_out ignored (read only with k_approx)"),
        )
        for direct in (False, True):
            for opts, suffix, note in cases:
                with self.subTest(direct=direct, opts=opts):
                    got = create(opts + ";k_smx_test=rodd_unchecked", frame=True, direct=direct)
                    self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
                    kernel = "k_out_pixel" + ("" if "k_head=full" in opts else "_c")
                    if direct:
                        kernel += "_direct"
                    if suffix:
                        kernel += "__" + suffix
                    self.assertIn(kernel, got["prepared"])
                    self.assertEqual({k: n for k, n in got["launched"].items() if k.startswith("k_out_pixel")},
                                     {kernel: 1})
                    if note:
                        self.assertIn(note, got["notes"])
                    else:
                        self.assertNotIn("k_out", got["notes"])

    def test_k_out_is_refused_off_the_native_device(self):
        got = create("k_out=a5", backend=2)
        self.assertEqual(got["created"], "0", got)
        self.assertIn("model K: k_out runs on the native D3D12 device only", got["error"])

    def test_k_out_pipeline_is_required_only_when_selected(self):
        victim = "k_out_pixel_c__a5"
        stock = create(FAST, fails=[victim], drop=[victim], frame=True)
        self.assertEqual(stock["created"], "1", stock)
        for got in (create(FAST + ";k_out=a5", drop=[victim], frame=True),
                    create(FAST + ";k_out=a5", fails=[victim], frame=True)):
            self.assertEqual(got["created"], "0", got)
            self.assertIn(victim, got["error"])

    def test_fast_defaults_to_all_eight_fp16_stages(self):
        all8_h = {
            "k_stage2_e1__h", "k_stage2_e0__h", "k_stage2_d0_hp__h",
            "k_stage2_d1__rodd__h", "k_stage_e2__rodd__h", "k_stage_d2__rodd__h",
            "k_stagew2_e3__rodd__h", "k_stagew2_d3__rodd__h",
        }
        got = create(FAST, frame=True)
        self.assertEqual(got["frame"], "1", got["error"])
        self.assertEqual({k for k in got["launched"] if k.endswith(("__h", "__q"))}, all8_h)
        self.assertIn("; k_h16=e1,e0,d0,d1,e2,d2,e3,d3 (FP16-accumulating network stages", got["notes"])
        self.assertNotIn("; k_f8=", got["notes"])
        self.assertNotIn("; k_ft=", got["notes"])
        self.assertIn(DEFAULT_LEAD, got["notes"])

        for opt in ("k_h16=", "k_h16=none", "k_h16=e1;k_h16="):
            with self.subTest(opt=opt):
                got = create(FAST + ";" + opt, frame=True)
                self.assertEqual(got["frame"], "1", got["error"])
                self.assertFalse([k for k in got["launched"] if k.endswith(("__h", "__q"))])
                self.assertIn("; k_h16=none (FP16-accumulating network stages", got["notes"])
                self.assertIn("k_h16=none", got["kernels"].split())

        got = create(FAST + ";k_f8=e1", frame=True)
        self.assertEqual(got["frame"], "1", got["error"])
        self.assertEqual({k for k in got["launched"] if k.endswith("__q")}, {"k_stage2_e1__q"})

        got = create(FAST + ";k_ft=wlo24_lp1", frame=True)
        self.assertEqual(got["frame"], "1", got["error"])
        self.assertIn("; k_ft=wlo24_lp1 (tuned filter table)", got["notes"])

        # each tag alone brings the h16 default; without k_approx there are none
        for approx in ("k_approx=a1", "k_approx=a2"):
            with self.subTest(approx=approx):
                got = create(approx, frame=True)
                self.assertEqual({k for k in got["launched"] if k.endswith(("__h", "__q"))}, all8_h)
                self.assertNotIn("; k_ft=", got["notes"])
        got = create(frame=True)
        self.assertFalse([k for k in got["prepared"] if k.endswith(("__h", "__q", "__a5"))])
        self.assertNotIn("k_ft", got["notes"])

    FAST_SOFTMAX_STAGES = {"d1": "k_stage2_d1", "e2": "k_stage_e2", "d2": "k_stage_d2",
                           "e3": "k_stagew2_e3", "d3": "k_stagew2_d3"}

    def test_fast_softmax_stage_precision_follows_the_manifest(self):
        for stage, kernel in self.FAST_SOFTMAX_STAGES.items():
            opts = FAST + ";k_h16=" + stage + ";k_f8=none"
            for form in ("", "__rodd"):
                port = kernel + form + "__h"
                with self.subTest(stage=stage, form=form):
                    got = create(opts, frame=True, mix=not form)
                    self.assertEqual(got["frame"], "1", got["error"])
                    self.assertEqual({k for k in got["launched"] if k.endswith("__h")}, {port})
                    self.assertIn("k_h16=" + stage + " ", got["notes"])
                    self.assertIn(port, got["prepared"])
                    got = create(opts, badsig=[port], frame=True, mix=not form)
                    self.assertEqual(got["created"], "0")
                    self.assertIn(port + " has another argument signature", got["error"])
                    got = create(opts, drop=(port,), frame=True, mix=not form)
                    self.assertEqual(got["frame"], "1", got["error"])
                    self.assertIn(kernel + form, got["launched"])
                    self.assertIn("no " + port + " in this build", got["notes"])
                    self.assertIn("k_h16=none", got["notes"])

        stages_csv = ",".join(self.FAST_SOFTMAX_STAGES)
        got = create("k_h16=" + stages_csv + ";k_f8=" + stages_csv, frame=True)
        self.assertEqual(got["frame"], "1", got["error"])
        self.assertFalse([k for k in got["prepared"] if k.endswith(("__h", "__q"))])

    def test_fast_softmax_stage_fp8_needs_fp16_and_both_softmax_ports(self):
        for stage, kernel in self.FAST_SOFTMAX_STAGES.items():
            opts = f"{FAST};k_h16={stage};k_f8={stage}"
            for form in ("", "__rodd"):
                port = kernel + form + "__q"
                with self.subTest(stage=stage, form=form):
                    got = create(opts, frame=True, mix=not form)
                    self.assertEqual(got["frame"], "1", got["error"])
                    self.assertEqual({k for k in got["launched"] if k.endswith(("__h", "__q"))}, {port})
                    self.assertIn("k_f8=" + stage + " ", got["notes"])
                    got = create(opts, badsig=[port], frame=True, mix=not form)
                    self.assertEqual(got["created"], "0")
                    self.assertIn(port + " has another argument signature", got["error"])
                    got = create(opts, drop=(port,), frame=True, mix=not form)
                    self.assertEqual(got["frame"], "1", got["error"])
                    self.assertIn(kernel + form + "__h", got["launched"])
                    self.assertIn("no " + port + " in this build", got["notes"])
                    self.assertIn("k_f8=none", got["notes"])
            got = create(opts, drop=(kernel + "__h",), frame=True)
            self.assertEqual(got["frame"], "1", got["error"])
            self.assertIn(kernel + "__rodd", got["launched"])
            self.assertIn("needs its __h form", got["notes"])

    def test_k_h16_option_prepares_the_h_kernels_with_k_approx_only(self):
        h = ("k_stage2_e1__h", "k_stage2_e0__h", "k_stage2_d0_hp__h")
        got = create(FAST + ";k_h16=e1,e0,d0", frame=True)
        for k in h:
            self.assertIn(k, got["prepared"])
        note = got["notes"].split(" | ")[-1]
        self.assertTrue(note.startswith(DEFAULT_LEAD), note)
        self.assertNotIn("close approximation k_approx", note)
        self.assertNotIn("faster approximation", note)
        self.assertIn("; k_h16=e1,e0,d0 (FP16-accumulating network stages", note)
        for opt in (FAST + ";k_h16=none;k_ft=none", FAST + ";k_h16=none;k_f8=e1;k_ft=none"):
            self.assertIn("model K: close approximation k_approx=a1,a2 (opt-in faster approximation; ",
                          create(opt, frame=True)["notes"])
        for approx in ("k_approx=a1", "k_approx=a2", FAST):
            got = create(approx + ";k_h16=e1")
            self.assertEqual([k for k in got["prepared"] if k.endswith("__h")], ["k_stage2_e1__h"])
        for opt in ("", "k_h16=e1", FAST + ";k_h16=e1,e9", FAST + ";k_h16=e1,"):
            with self.subTest(opt=opt):
                got = create(opt, frame=True)
                self.assertEqual(got["created"], "1", got["error"])
                self.assertEqual([k for k in got["prepared"] if k.endswith("__h")], [])
                self.assertNotIn("k_h16=", got["notes"])
        got = create(FAST + ";k_h16=e1", ["k_stage2_e1__h"])
        self.assertEqual(got["created"], "0")
        self.assertIn("CreateComputePipelineState(k_stage2_e1__h", got["error"])

    def test_default_fast_h16_refusal_falls_back_to_stock_kernel(self):
        got = create(FAST + ";k_f8=none", fails=("k_stage2_e1__h",), frame=True)
        self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
        self.assertIn("; k_h16=e0,d0,d1,e2,d2,e3,d3 (", got["notes"])
        self.assertIn("k_stage2_e1__h refused", got["notes"])
        self.assertIn("k_stage2_e1", got["launched"])
        self.assertNotIn("k_stage2_e1__h", got["launched"])

        got = create(FAST + ";k_f8=none", fails=("k_stage2_e0__h",), frame=True)
        self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
        self.assertIn("; k_h16=e1,d0,d1,e2,d2,e3,d3 (", got["notes"])
        self.assertIn("k_stage2_e0", got["launched"])
        self.assertNotIn("k_stage2_e0__h", got["launched"])

        got = create(FAST + ";k_f8=none", fails=("k_stage2_d0_hp__h",), frame=True)
        self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
        self.assertIn("; k_h16=e1,e0,d1,e2,d2,e3,d3 (", got["notes"])
        self.assertIn("k_stage2_d0_hp", got["launched"])
        self.assertNotIn("k_stage2_d0_hp__h", got["launched"])

        # a listed k_f8 stage whose default __h form is refused runs the standard kernel, without FP8
        opts = FAST + ";k_f8=e1,e0,d0"
        kernels = {"e1": "k_stage2_e1", "e0": "k_stage2_e0", "d0": "k_stage2_d0_hp"}
        for stage, kernel in kernels.items():
            with self.subTest(stage=stage, fp8=True):
                fails = (kernel + "__h", kernel + "__q")
                got = create(opts, fails=fails, frame=True)
                self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
                self.assertIn(kernel, got["launched"])
                self.assertNotIn(kernel + "__q", got["prepared"])
                self.assertEqual({k for k in got["launched"] if k.endswith("__q")},
                                 {k + "__q" for s, k in kernels.items() if s != stage})
                kept = ",".join(s for s in kernels if s != stage)
                self.assertIn("k_f8=" + kept, got["kernels"].split())

        # an explicitly listed pipeline that the driver refuses fails create
        for options, fails in ((opts, ("k_stage2_e1__q",)),
                               (opts + ";k_h16=e1,e0,d0", ("k_stage2_e1__h", "k_stage2_e1__q"))):
            with self.subTest(options=options, fails=fails):
                got = create(options, fails=fails)
                self.assertEqual(got["created"], "0")
                self.assertIn("CreateComputePipelineState(" + fails[0], got["error"])

        # a softmax stage's default __h pipeline falls back the same way
        got = create(FAST, fails=("k_stagew2_d3__rodd__h",), frame=True)
        self.assertEqual((got["created"], got.get("frame")), ("1", "1"), got["error"])
        self.assertIn("k_stagew2_d3__rodd", got["launched"])
        self.assertIn("d3 runs the standard kernel (k_stagew2_d3__rodd__h refused)", got["notes"])
        self.assertIn("; stage d3 runs the standard kernel", got["notes"])

    def test_k_h16_without_k_approx_keeps_the_exact_path(self):
        exact = create(frame=True)
        got = create("k_h16=e1,e0,d0", frame=True)
        self.assertEqual((got["prepared"], got["launched"], got["kernels"]),
                         (exact["prepared"], exact["launched"], exact["kernels"]))
        self.assertIn("model K: k_h16 ignored (read only with k_approx)", got["notes"])
        self.assertNotIn("ignored", create("k_h16=none")["notes"])
        for backend in (0, 2):
            with self.subTest(backend=backend):
                refused = create("k_h16=e1", backend=backend)
                self.assertEqual(refused["created"], "0")
                self.assertIn("model K: k_h16 runs on the native D3D12 device only", refused["error"])
                self.assertIn("k_approx runs on the native D3D12 device only",
                              create(FAST + ";k_h16=e1", backend=backend)["error"])

    def test_k_h16_follows_the_shader_set(self):
        pre = ("k_stage2_e1__h", "k_stage2_e0__h", "k_stage2_d0_hp__h")
        got = create(FAST + ";k_h16=e1,e0,d0", drop=pre, frame=True)
        self.assertNotIn("has no port", got["error"])
        self.assertEqual([k for k in got["prepared"] if k.endswith("__h")], [])
        self.assertIn("; k_h16=none", got["notes"])
        for s, k in (("e1", "k_stage2_e1__h"), ("e0", "k_stage2_e0__h"), ("d0", "k_stage2_d0_hp__h")):
            self.assertIn("%s runs the standard kernel (no %s in this build)" % (s, k), got["notes"])
        self.assertEqual(got["error"], create(FAST, drop=pre, frame=True)["error"])

    def test_k_h16_d0_needs_the_compact_head(self):
        got = create("k_approx=a1;k_head=full;k_h16=e1,d0", frame=True)
        self.assertEqual([k for k in got["prepared"] if k.endswith("__h")], ["k_stage2_e1__h"])
        self.assertIn("; k_h16=e1 (FP16-accumulating network stages", got["notes"])
        self.assertIn("d0 runs the standard kernel (d0's __h form needs the compact head", got["notes"])
        self.assertIn("; k_h16=none", create("k_approx=a1;k_head=full;k_h16=d0", frame=True)["notes"])

    def test_k_h16_ports_signature(self):
        for stage, port in (("e1", "k_stage2_e1__h"), ("e0", "k_stage2_e0__h"), ("d0", "k_stage2_d0_hp__h")):
            with self.subTest(port=port):
                got = create(FAST + ";k_h16=" + stage, badsig=[port])
                self.assertEqual(got["created"], "0")
                self.assertIn(port + " has another argument signature", got["error"])
                self.assertEqual(got["launched"], {})
        self.assertNotIn("argument signature", create(FAST + ";k_h16=none", badsig=["k_stage2_e1__h"])["error"])

    def test_k_f8_prepares_the_fp8_stage_kernels(self):
        q = ["k_stage2_e1__q", "k_stage2_e0__q", "k_stage2_d0_hp__q"]
        got = create(FAST + ";k_h16=e1,e0,d0;k_f8=e1,e0,d0", frame=True)
        for k in q:
            self.assertIn(k, got["prepared"])
        note = got["notes"].split(" | ")[-1]
        self.assertTrue(note.startswith(LEAD.format("k_h16, k_f8")), note)
        self.assertNotIn("close approximation k_approx", note)
        self.assertIn("; k_h16=e1,e0,d0 (FP16-accumulating network stages", note)
        self.assertIn("; k_f8=e1,e0,d0 (FP8 matrix products", note)
        got = create(FAST + ";k_h16=e1;k_f8=e1,d0", frame=True)
        self.assertEqual([k for k in got["prepared"] if k.endswith("__q")], ["k_stage2_e1__q"])
        self.assertIn("; k_f8=e1 ", got["notes"])
        self.assertIn("d0 stays without FP8 (its FP8 form needs its __h form: k_h16)", got["notes"])
        for opt in (FAST + ";k_h16=none;k_f8=e1", "k_h16=e1;k_f8=e1", FAST + ";k_h16=e1;k_f8=e1,x"):
            with self.subTest(opt=opt):
                self.assertEqual([k for k in create(opt)["prepared"] if k.endswith("__q")], [])
        self.assertIn("model K: k_h16, k_f8 ignored (read only with k_approx)", create("k_h16=e1;k_f8=e1", frame=True)["notes"])
        self.assertIn("model K: k_f8 runs on the native D3D12 device only", create("k_f8=e1", backend=2)["error"])
        pre = ("k_stage2_e1__q", "k_stage2_e0__q", "k_stage2_d0_hp__q")
        got = create(FAST + ";k_h16=e1,e0,d0;k_f8=e1,e0,d0", drop=pre, frame=True)
        self.assertNotIn("has no port", got["error"])
        self.assertEqual([k for k in got["prepared"] if k.endswith("__q")], [])
        self.assertIn("; k_f8=none", got["notes"])
        self.assertIn("e1 stays without FP8 (no k_stage2_e1__q in this build)", got["notes"])
        self.assertEqual([k for k in got["prepared"] if k.endswith("__h")],
                         [k for k in create(FAST + ";k_h16=e1,e0,d0")["prepared"] if k.endswith("__h")])
        for stage, port in (("e1", "k_stage2_e1__q"), ("d0", "k_stage2_d0_hp__q"), ("e0", "k_stage2_e0__q")):
            with self.subTest(port=port):
                got = create(FAST + ";k_h16=%s;k_f8=%s" % (stage, stage), badsig=[port])
                self.assertEqual(got["created"], "0")
                self.assertIn(port + " has another argument signature", got["error"])

    def test_k_f8_without_h16_runs_the_fast_kernels(self):
        stages = {"e1": "k_stage2_e1", "e0": "k_stage2_e0", "d0": "k_stage2_d0_hp"}
        pre = tuple(k + "__q" for k in stages.values())
        for drop in ((), pre):
            for stage, kernel in stages.items():
                with self.subTest(stage=stage, older_shader_set=bool(drop)):
                    got = create(FAST + ";k_h16=none;k_f8=" + stage, drop=drop, frame=True)
                    self.assertEqual(got["created"], "1", got["error"])
                    self.assertEqual(got["frame"], "1", got["error"])
                    self.assertIn(kernel, got["launched"])
                    self.assertFalse([k for k in got["launched"] if k.endswith(("__h", "__q"))])
                    self.assertFalse([k for k in got["prepared"] if k.endswith("__q")])
                    self.assertIn("k_f8=none", got["kernels"].split())
                    note = got["notes"].split(" | ")[-1]
                    self.assertIn("; k_f8=none (FP8 matrix products", note)
                    self.assertIn(stage + " stays without FP8 (its FP8 form needs its __h form: k_h16)", note)
