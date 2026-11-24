# SPDX-License-Identifier: MIT
"""KRuntime::create on the native D3D12 backend with the k_split_wide default, against a fake device
(clean/k/tests/k_split_wide_create_test.cpp: no memory, no arithmetic, a pipeline-preparation failure forced for named
kernels). CPU only; compiled with the first available C++ compiler (as test_k_runtime_tables.py), skipped without one.

- a rejected pipeline is fatal at create, before anything is launched, for a phase kernel (k_split_e4_* or k_split_d4_*)
  as for a one-launch kernel (k_stagew4_e4), as stage m's k_split phases are: k_split_wide=off is the way back;
- the options: the default prepares the phases, k_split_wide=off prepares none of them.
"""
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
        import json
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

    def test_a_rejected_phase_pipeline_is_fatal(self):
        for victim in ("k_split_e4_wo", "k_split_d4_attn__rodd", "k_split_d4_expand"):
            with self.subTest(victim=victim):
                got = create("", [victim])
                self.assertEqual(got["created"], "0")
                self.assertIn("CreateComputePipelineState(" + victim, got["error"])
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
        """k_e0_mr=on lists and prepares k_stage2_e0_mr (the launch redirect is pinned in test_k_e0_options_emu); the default and off do
        not; a bad value refuses create; a rejected k_stage2_e0_mr is fatal (an explicit option, no fallback)."""
        self.assertIn("k_stage2_e0_mr", create("k_e0_mr=on")["prepared"])
        self.assertNotIn("k_stage2_e0_mr", create()["prepared"])
        self.assertNotIn("k_stage2_e0_mr", create("k_e0_mr=off")["prepared"])
        got = create("k_e0_mr=1")
        self.assertEqual(got["created"], "0")
        self.assertIn("k_e0_mr must be on or off", got["error"])
        got = create("k_e0_mr=on", ["k_stage2_e0_mr"])
        self.assertEqual(got["created"], "0")
        self.assertIn("CreateComputePipelineState(k_stage2_e0_mr", got["error"])

    def test_e0_mr_port_signature_is_checked(self):
        """With k_e0_mr=on, create checks k_stage2_e0_mr's argument signature as it does k_stage2_e0's: a port with another
        signature refuses create before anything is launched; without the option that port is not looked at."""
        got = create("k_e0_mr=on", badsig=["k_stage2_e0_mr"])
        self.assertEqual(got["created"], "0")
        self.assertIn("k_stage2_e0_mr has another argument signature", got["error"])
        self.assertEqual(got["launched"], {})
        self.assertNotIn("argument signature", create("", badsig=["k_stage2_e0_mr"])["error"])


if __name__ == "__main__":
    unittest.main()
