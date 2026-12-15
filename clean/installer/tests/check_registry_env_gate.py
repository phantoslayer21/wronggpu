#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""WRONGGPU_REGISTRY_FILE is a test variable: the Linux registry layer reads it only in a WRONGGPU_TESTING build, so a release
build cannot be pointed at another file by the environment. Checked on the preprocessed source, with and without the define; the
check can fail both ways: the testing side must still read the variable.

    check_registry_env_gate.py <c++ compiler> <installer folder>
"""
import os
import subprocess
import sys

NAME = "WRONGGPU_REGISTRY_FILE"


def preprocess(cxx, root, testing):
    cmd = [cxx, "-std=c++17", "-E", "-P"] + (["-DWRONGGPU_TESTING"] if testing else []) + [
        "-I" + os.path.join(root, "src", "platform", "posix"), "-I" + os.path.join(root, "src"),
        os.path.join(root, "src", "platform", "posix", "win32_posix_registry.cpp")]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode:
        sys.exit("preprocess failed: " + p.stderr[-800:])
    return p.stdout


def main():
    cxx, root = sys.argv[1], sys.argv[2]
    testing, release = preprocess(cxx, root, True), preprocess(cxx, root, False)
    ok = True
    if NAME not in testing:
        print("FAILED: a testing build no longer reads " + NAME + " (the check would pass for nothing)")
        ok = False
    if NAME in release:
        print("FAILED: a release build still reads " + NAME)
        ok = False
    print("registry-env-gate: " + ("ok" if ok else "failed"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
