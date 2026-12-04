# SPDX-License-Identifier: GPL-3.0-only
"""KRuntime::create on the native D3D12 backend with the k_split_wide default, against a fake device
(clean/k/tests/k_split_wide_create_test.cpp: no memory, no arithmetic, a pipeline-preparation failure forced for named
kernels). CPU only; compiled with the first available C++ compiler (as test_k_runtime_tables.py), skipped without one.

- with the default, a rejected phase kernel (k_split_e4_* or k_split_d4_*) sends only its stage back to the one launch, with a
  note; with an explicit k_split_wide it is fatal at create, before anything is launched, as a rejected one-launch kernel
  (k_stagew4_e4) always is;
- the options: the default prepares the phases, k_split_wide=off prepares none of them.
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
SRCS = [os.path.join(HERE, "k_split_wide_create_test.cpp"), os.path.join(T.RUNTIME_K, "runtime_k.cpp"),
        os.path.join(T.RUNTIME_K, "k_filter_table.cpp"), os.path.join(T.RUNTIME_K, "model_k_load.cpp"),
        os.path.join(T.RUNTIME_K, "model_k.cpp"), os.path.join(T.RUNTIME_K, "k_pack.cpp"),
        os.path.join(T.RUNTIME, "embedded.cpp"), os.path.join(T.CONV, "src", "sha256.cpp"),
        os.path.join(T.CONV, "src", "json.cpp")]
_S = {}


def exe():
    if "exe" not in _S:
        out = os.path.join(T.build_dir(), "k_split_wide_create_test" + T.EXE)
        T.compiler()[1](SRCS, out, [T.RUNTIME_K, T.RUNTIME])
        _S["exe"] = out
    return _S["exe"]


def fixture():
    """build dir with dx12/manifest.json naming every port of the model K set, and a synthetic model dir (K/model.wgcm)."""
    if "fx" not in _S:
        root = tempfile.mkdtemp(prefix="wg_split_create_", dir=os.environ.get("WG_TEST_TMP"))
        sets = os.path.join(CLEAN, "dx12", "kernel_sets.json")
        with open(sets) as f:
            ks = json.load(f)
        names = {n: co for key in ks for n, co in ks[key]}
        os.makedirs(os.path.join(root, "build", "dx12"))
        with open(os.path.join(root, "build", "dx12", "manifest.json"), "w") as f:
            json.dump({"kernels": [{"name": n, "co": co} for n, co in sorted(names.items())]}, f)
        _, mp = write_k_model(os.path.join(root, "model"), random_network_params(11))
        _S["fx"] = (root, os.path.join(root, "build"), os.path.join(root, "model"), mp)
    return _S["fx"]


def create(options="", fails=(), badsig=()):
    root, build, model, mp = fixture()
    options = "model_k_map=" + mp + (";" + options if options else "")
    r = subprocess.run([exe(), build, model, mp, options] + ["fail:" + f for f in fails] + ["badsig:" + b for b in badsig], capture_output=True, text=True)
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


def write_text(path, text):
    with open(path, "w") as f:
        f.write(text)


def tearDownModule():
    if "fx" in _S:
        shutil.rmtree(_S["fx"][0], ignore_errors=True)


class TestSplitWideCreate(unittest.TestCase):
    def setUp(self):
        T.compiler()

    def phases(self, got, key="prepared"):
        return [k for k in got[key] if k.startswith(("k_split_e4_", "k_split_d4_"))]

    def test_default_prepares_the_phases_and_uses_them(self):
        got = create()
        self.assertEqual(len(self.phases(got)), 12, got["prepared"])
        self.assertTrue(self.phases(got, "launched"), "the self-check runs the phases by default")
        self.assertTrue(got["launched"].get("k_stagew2_e4"), "NG = 2 cases keep their one launch")

    def test_option_off_prepares_no_phase(self):
        got = create("k_split_wide=off")
        self.assertEqual(self.phases(got), [])
        self.assertEqual(self.phases(got, "launched"), [])
        self.assertTrue(got["launched"].get("k_stagew4_e4"))

    def test_a_rejected_phase_pipeline_is_fatal_with_the_option(self):
        for victim in ("k_split_e4_wo", "k_split_d4_attn__rodd", "k_split_d4_expand"):
            with self.subTest(victim=victim):
                got = create("k_split_wide=e4,d4", [victim])
                self.assertEqual(got["created"], "0")
                self.assertIn("CreateComputePipelineState(" + victim, got["error"])
                self.assertEqual(got["launched"], {})

    def test_a_rejected_phase_pipeline_falls_back_by_default(self):
        """This harness's device never passes the softmax self-check, so create ends there: the fallback shows as a create that got
        past the kernel preparation with the note, the refused stage's phases never launched and the other stage's still launched."""
        for victim, stage, other in (("k_split_e4_wo", "e4", "d4"), ("k_split_d4_attn__rodd", "d4", "e4"),
                                     ("k_split_d4_expand", "d4", "e4")):
            with self.subTest(victim=victim):
                got = create("", [victim])
                self.assertNotIn("CreateComputePipelineState", got["error"])
                self.assertIn(victim + " refused", got["notes"])
                self.assertIn("stage " + stage + " takes the one launch (k_stagew4_" + stage + ")", got["notes"])
                launched = self.phases(got, "launched")
                self.assertFalse([k for k in launched if k.startswith("k_split_" + stage + "_")], launched)
                self.assertTrue([k for k in launched if k.startswith("k_split_" + other + "_")], launched)
                self.assertTrue(got["launched"].get("k_stagew4_" + stage))
        got = create("", ["k_split_e4_", "k_split_d4_"])
        self.assertNotIn("CreateComputePipelineState", got["error"])
        self.assertEqual(self.phases(got, "launched"), [])
        self.assertEqual(got["notes"].count("takes the one launch (k_stagew4_"), 2, got["notes"])

    def test_a_phase_port_signature_is_checked_by_default(self):
        """A phase port with another argument signature refuses create before anything is prepared or launched: the default's
        fallback is only for a pipeline that fails to prepare (refused, or a missing or damaged shader file). With the option set or off, this check is not made."""
        victims = self.phases(create())
        self.assertEqual(len(victims), 12, victims)
        for victim in victims:
            with self.subTest(victim=victim):
                got = create(badsig=[victim])
                self.assertEqual(got["created"], "0")
                self.assertIn(victim + " has another argument signature than s184:p19.b32,p,p,p,p,p", got["error"])
                self.assertEqual(got["prepared"], [])
                self.assertEqual(got["launched"], {})
        for opt in ("k_split_wide=e4,d4", "k_split_wide=off"):
            self.assertNotIn("argument signature", create(opt, badsig=victims)["error"])

    def test_a_phase_port_missing_from_the_manifest_is_fatal(self):
        path = os.path.join(fixture()[1], "dx12", "manifest.json")
        with open(path) as f:
            full = f.read()
        self.addCleanup(write_text, path, full)
        for victim in ("k_split_e4_wo", "k_split_d4_expand"):
            with self.subTest(victim=victim):
                kernels = [k for k in json.loads(full)["kernels"] if k["name"] != victim]
                write_text(path, json.dumps({"kernels": kernels}))
                got = create()
                self.assertEqual(got["created"], "0")
                self.assertIn("the D3D12 build has no port of " + victim, got["error"])
                self.assertEqual(got["prepared"], [])
                self.assertEqual(got["launched"], {})

    def test_a_rejected_one_launch_pipeline_is_fatal(self):
        for victim in ("k_stagew4_e4", "k_stage_e2"):
            with self.subTest(victim=victim):
                got = create("", [victim])
                self.assertEqual(got["created"], "0")
                self.assertIn("CreateComputePipelineState(" + victim, got["error"])
                self.assertEqual(got["launched"], {})

    def test_phase_failures_do_not_matter_with_the_option_off(self):
        got = create("k_split_wide=off", ["k_split_e4_", "k_split_d4_"])
        self.assertNotIn("CreateComputePipelineState", got["error"])
        self.assertEqual(self.phases(got), [])

    def test_e0_mr_option_prepares_the_kernel(self):
        """k_e0_mr is on by default: the default and k_e0_mr=on list and prepare k_stage2_e0_mr next to k_stage2_e0 (the launch redirect is
        pinned in test_k_e0_options_emu); off does not; a bad value refuses create. A refused k_stage2_e0_mr pipeline is fatal with the
        explicit option, and with the default falls back to k_stage2_e0 with a note."""
        for opt in ("", "k_e0_mr=on"):
            prepared = create(opt)["prepared"]
            self.assertIn("k_stage2_e0_mr", prepared)
            self.assertIn("k_stage2_e0", prepared)
        self.assertNotIn("k_stage2_e0_mr", create("k_e0_mr=off")["prepared"])
        got = create("k_e0_mr=1")
        self.assertEqual(got["created"], "0")
        self.assertIn("k_e0_mr must be on or off", got["error"])
        got = create("k_e0_mr=on", ["k_stage2_e0_mr"])
        self.assertEqual(got["created"], "0")
        self.assertIn("CreateComputePipelineState(k_stage2_e0_mr", got["error"])
        # this harness's device never passes the softmax self-check, so every create here ends there: the default's fallback shows as
        # a create that got past the kernel preparation (the refusal is not the error) with the note
        got = create("", ["k_stage2_e0_mr"])
        self.assertNotIn("CreateComputePipelineState", got["error"])
        self.assertIn("k_stage2_e0_mr refused", got["notes"])
        self.assertIn("stage e0 runs k_stage2_e0", got["notes"])
        self.assertEqual(got["error"], create("")["error"])

    def test_e0_mr_port_signature_is_checked(self):
        """Whenever k_e0_mr is taken (the default and on), create checks k_stage2_e0_mr's argument signature as it does k_stage2_e0's: a
        port with another signature refuses create before anything is launched (a wrong shader set is an error, never a fallback); with
        k_e0_mr=off that port is not looked at."""
        for opt in ("", "k_e0_mr=on"):
            got = create(opt, badsig=["k_stage2_e0_mr"])
            self.assertEqual(got["created"], "0")
            self.assertIn("k_stage2_e0_mr has another argument signature", got["error"])
            self.assertEqual(got["launched"], {})
        self.assertNotIn("argument signature", create("k_e0_mr=off", badsig=["k_stage2_e0_mr"])["error"])

if __name__ == "__main__":
    unittest.main()
