"""bench/stockfish_elo/sf_elo.py: the --test self-test (no Stockfish needed),
and one real game when a stockfish binary is on PATH (skipped in CI)."""
import os
import shutil
import subprocess
import sys

import chess
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "bench", "stockfish_elo", "sf_elo.py")


def test_self_test():
    out = subprocess.run([sys.executable, TOOL, "--test"], cwd=ROOT, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "self-test: ok" in out.stdout


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="no stockfish binary")
def test_one_game_against_stockfish(tmp_path):
    sys.path.insert(0, os.path.dirname(TOOL))
    import sf_elo
    from chess_engine.model.model import ChessModel
    torch.manual_seed(0)
    path = tmp_path / "net.pth"
    torch.save(ChessModel(verbose=False).state_dict(), path)
    sf_elo._init_worker(str(path), "stockfish", open_plies=2, max_plies=40)
    try:
        for model_white in (True, False):
            rec = sf_elo._play(dict(sims=4, level=1320, pair_seed=3, model_white=model_white))
            board = chess.Board()
            for u in rec["uci"]:
                board.push_uci(u)
            assert rec["plies"] == len(rec["uci"]) <= 40 and rec["sf_depth"] == 1
            assert rec["score"] == sf_elo.model_score(rec["result"], model_white)
            assert rec["t_sf"] > 0 and rec["t_ours"] > 0
    finally:
        sf_elo._W["engine"].quit()
