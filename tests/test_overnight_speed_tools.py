"""
The overnight speed tools' self-tests (tasks/todo_overnight_speed.md §4 step 7).

Each tool's `--test` passes on clean input and raises on dirty input (random-
init nets on CPU, no model files, no MPS). Run as subprocesses from the repo
root: the tools are scripts, and micro_mps / gate_identity_xrev start their
own children.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = ["overnight_speed_lib.py", "micro_mps.py", "micro_bundle.py", "gate_identity_xrev.py",
         "vl_report.py"]


@pytest.mark.parametrize("tool", TOOLS)
def test_self_test(tool):
    r = subprocess.run([sys.executable, os.path.join("bench", "batched_mcts", tool), "--test"],
                       cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "self-test" in r.stdout, r.stdout[-2000:]
