#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thin launcher for the frozen anonymous verification package.

Forwards all command-line arguments to evidence/verify.py and runs it with
working directory set to evidence/.  No third-party dependency is imported by
this launcher; the verifier itself needs Python 3 and the locked NumPy version.
"""
import os
import subprocess
import sys
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parent
    evidence_dir = repo_root / "evidence"
    verifier = evidence_dir / "verify.py"
    if not verifier.is_file():
        sys.stderr.write("error: evidence/verify.py not found\n")
        return 2
    cmd = [sys.executable, "-B", str(verifier)] + sys.argv[1:]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.call(cmd, cwd=str(evidence_dir), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
