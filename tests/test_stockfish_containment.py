"""Stockfish is an evaluation opponent only. It must never reach training.

All Stockfish code lives in bench/stockfish_elo/ (plus its test). This test
fails if any other tracked source file refers to Stockfish or to any UCI chess
engine, or if the Elo harness itself gains a training operation.
"""
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED = ("bench/stockfish_elo/", "tests/test_stockfish_elo.py",
           "tests/test_stockfish_containment.py")
ENGINE = re.compile(r"stockfish|sf_elo|chess\.engine|SimpleEngine|popen_uci", re.I)
TRAIN_OPS = re.compile(r"torch\.save|\boptim\b|torch\.optim|\.backward\(|\.step\(\)")
SF_ELO = os.path.join(ROOT, "bench", "stockfish_elo", "sf_elo.py")


def tracked_sources():
    out = subprocess.run(["git", "ls-files", "*.py", "*.sh", "*.yml", "*.yaml", "*.toml",
                          "*.cfg", "*.ipynb"], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    return [p for p in out.stdout.splitlines() if p]


def engine_refs_outside_bench(paths, read):
    """[(path, line_no, line)] of engine references in files outside ALLOWED."""
    hits = []
    for p in paths:
        if p.startswith(ALLOWED):
            continue
        for i, line in enumerate(read(p).splitlines(), 1):
            if ENGINE.search(line):
                hits.append((p, i, line.strip()[:120]))
    return hits


def _read(p):
    with open(os.path.join(ROOT, p), errors="replace") as f:
        return f.read()


def test_no_engine_code_outside_bench():
    hits = engine_refs_outside_bench(tracked_sources(), _read)
    assert not hits, "Stockfish/UCI-engine code outside bench/stockfish_elo:\n" + "\n".join(
        f"  {p}:{i}: {line}" for p, i, line in hits)


def test_elo_harness_has_no_training_ops():
    src = _read(os.path.relpath(SF_ELO, ROOT))
    hits = [(i, l.strip()) for i, l in enumerate(src.splitlines(), 1) if TRAIN_OPS.search(l)]
    assert not hits, f"training operation in sf_elo.py: {hits}"


def test_checker_catches_a_leak():
    files = {"chess_engine/train.py": "import chess.engine\n",
             "chess_engine/ok.py": "x = 1\n",
             "bench/stockfish_elo/x.py": "stockfish\n"}
    hits = engine_refs_outside_bench(list(files), files.__getitem__)
    assert hits == [("chess_engine/train.py", 1, "import chess.engine")]
