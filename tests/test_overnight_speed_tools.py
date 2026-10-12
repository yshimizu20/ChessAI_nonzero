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


def test_queue_self_test_with_spaces(tmp_path):
    """run_overnight_speed.sh --self-test: quarantine and lib with spaces in every path."""
    d = tmp_path / "a b"
    d.mkdir()
    script = os.path.join(ROOT, "bench", "batched_mcts", "run_overnight_speed.sh")
    r = subprocess.run(["sh", script, "--self-test", str(d)], cwd=ROOT,
                       env=dict(os.environ, PY=sys.executable), capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "self-test" in r.stdout, r.stdout


def test_queue_refuses_stub_without_dry():
    script = os.path.join(ROOT, "bench", "batched_mcts", "run_overnight_speed.sh")
    r = subprocess.run(["sh", script], cwd=ROOT, env=dict(os.environ, STUB="1", DRY="0", PRE="x",
                                                          TIP="y"),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "STUB=1 needs DRY=1" in r.stderr, (r.returncode, r.stderr)
