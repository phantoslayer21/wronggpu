# SPDX-License-Identifier: MIT
"""KRuntime::create on the native D3D12 backend for Model K Fast options against a fake device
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


def exe():
    if "exe" not in _S:
        out = os.path.join(T.build_dir(), "k_fast_create_test" + T.EXE)
        T.compiler()[1](SRCS, out, [T.RUNTIME_K, T.RUNTIME])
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


def create(options="", fails=(), badsig=(), drop=(), frame=False, direct=False):
    root, build, model, mp = fixture(drop)
    options = "model_k_map=" + mp + (";" + options if options else "")
    args = [exe(), build, model, mp, options]
    args += ["fail:" + f for f in fails] + ["badsig:" + b for b in badsig]
    if direct:
        args[4] += ";k_smx_test=rodd_unchecked"
        args.append("--direct-frame")
    elif frame:
        args[4] += ";k_smx_test=rodd_unchecked"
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
        got = create("k_mode=exact")
        self.assertIn("k_stage2_e0", got["prepared"])
        self.assertIn("k_stage2_e1", got["prepared"])
