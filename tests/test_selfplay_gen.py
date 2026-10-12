"""Tests for the expert-iteration self-play recorder (chess_engine/selfplay_gen.py).

CPU, random-init ChessModels, 2-4 sims: these pin the recorded pi rows against
the legal mask, the z sign, capped-game handling, the int8 state encoding,
reproducibility, resume and refusals -- never chess strength. Games that must
finish start from a K+Q vs K FEN (--start-fen), where random-net self-play
ends in a few dozen plies.
"""

import json
import shutil
from concurrent.futures import Future

import chess
import numpy as np
import pytest
import torch

from chess_engine import selfplay_gen
from chess_engine.model.model import ChessModel
from chess_engine.utils.state import canonicalize_move, create_legal_mask, createStateObj
from chess_engine.utils.utils import get_73_plane_move_encoding

KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"
CPU = torch.device("cpu")


def _cfg(**kw):
    cfg = dict(sims=4, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
               temp_plies=30, max_plies=300, start_fen=None, repetition_draws=True)
    cfg.update(kw)
    return cfg


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


@pytest.fixture(scope="module")
def model_path(tmp_path_factory, net):
    path = tmp_path_factory.mktemp("model") / "model.pth"
    torch.save(net.state_dict(), path)
    return str(path)


def _argv(model_path, out_dir, **kw):
    opts = dict(games=4, chunk=2, sims=2, workers=1, seed=0, start_fen=KQK)
    opts.update(kw)
    argv = ["--model", model_path, "--out-dir", str(out_dir)]
    for key, value in opts.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


def _load(path):
    with np.load(path) as part:
        return {k: part[k] for k in part.files}


# 1. pi rows vs the legal mask ------------------------------------------------

def test_pi_rows_match_legal_mask(net):
    with torch.no_grad():
        records, result, fens = selfplay_gen.play_one_game(net, CPU, 3, _cfg(max_plies=16))
    assert result == "*" and len(records) == len(fens) == 16
    turns = set()
    for i, ((state, idx, probs, stm_white, ply), fen) in enumerate(zip(records, fens)):
        board = chess.Board(fen)
        turns.add(board.turn)
        assert stm_white == (board.turn == chess.WHITE) and ply == i
        assert abs(float(probs.sum()) - 1.0) < 1e-4 and (probs >= 0).all()
        expected = create_legal_mask(board).reshape(-1).nonzero().squeeze(1).tolist()
        assert sorted(idx.tolist()) == expected
        assert len(set(idx.tolist())) == len(idx)
    assert chess.BLACK in turns and chess.WHITE in turns


def test_pi_equals_root_visit_fractions(net, monkeypatch):
    """Recorded probs == edge.n / sum(edge.n) read straight off each search tree."""
    trees = []
    real = selfplay_gen.run_search

    def spy(model, board, *a, **kw):
        root = real(model, board, *a, **kw)
        trees.append((board.fen(), {m: e.n for m, e in root.children.items()}))
        return root

    monkeypatch.setattr(selfplay_gen, "run_search", spy)
    with torch.no_grad():
        records, _, fens = selfplay_gen.play_one_game(net, CPU, 5, _cfg(sims=16, max_plies=10))
    assert [fen for fen, _ in trees] == fens
    black = 0
    for (_, idx, probs, _, _), fen, (_, visits) in zip(records, fens, trees):
        board = chess.Board(fen)
        black += board.turn == chess.BLACK
        total = sum(visits.values())
        assert total == 16 and set(visits) == set(board.legal_moves)
        expected = np.array([visits[m] / total for m in board.legal_moves], dtype=np.float32)
        assert np.array_equal(probs, expected)
        assert len({round(float(p), 6) for p in expected}) > 1  # not uniform
        # index -> prob, with the index from the inference-path encoder (an
        # encoder independent of the table legal_flat_indices uses)
        by_index = {_encode(board, m): np.float32(visits[m] / total) for m in board.legal_moves}
        assert dict(zip(idx.tolist(), probs.tolist())) == by_index
    assert black > 0


def _encode(board, move):
    from_sq, plane = get_73_plane_move_encoding(
        canonicalize_move(move, board.turn == chess.BLACK))
    return from_sq * 73 + plane


def test_argmax_after_temp_plies_is_deterministic_in_visits(net):
    """With temp_plies=0 every move is argmax pi: the pushed move carries max prob."""
    with torch.no_grad():
        records, _, fens = selfplay_gen.play_one_game(net, CPU, 1,
                                                      _cfg(max_plies=8, temp_plies=0))
    for (_, idx, probs, _, _), fen, next_fen in zip(records, fens, fens[1:]):
        board = chess.Board(fen)
        played = [i for i, m in enumerate(board.legal_moves)
                  if _after(board, m) == next_fen]
        assert len(played) == 1
        assert probs[played[0]] == probs.max()


def _after(board, move):
    board = board.copy()
    board.push(move)
    return board.fen()


# 2. z sign, draws, capped games --------------------------------------------

def test_z_sign_flips_along_decisive_game_and_is_zero_in_draw(net):
    with torch.no_grad():
        records, _, _ = selfplay_gen.play_one_game(net, CPU, 0, _cfg(max_plies=10))
    for result, first in (("1-0", 1), ("0-1", -1)):
        z = selfplay_gen.z_labels(records, result)
        assert z.dtype == np.int8 and z[0] == first  # White to move at ply 0
        assert (z[1:] == -z[:-1]).all() and set(z.tolist()) == {1, -1}
    assert (selfplay_gen.z_labels(records, "1/2-1/2") == 0).all()
    with pytest.raises(ValueError):
        selfplay_gen.z_labels(records, "*")


def test_real_decisive_and_drawn_games_are_labelled_from_side_to_move(net):
    cfg = _cfg(sims=2, start_fen=KQK)
    # Which game ids end in a win or a draw depends on the float stream of the
    # random net (it differs between macOS arm64 and Linux x86_64), so search
    # for the first of each instead of hard-coding ids. Each game is played on
    # its own here for its result; the chunk below must agree with it.
    first = {}  # result -> (game id, records)
    for g in range(32):
        with torch.no_grad():
            records, result, _ = selfplay_gen.play_one_game(net, CPU, g, cfg)
        first.setdefault(result, (g, records))
        if "1-0" in first and "1/2-1/2" in first:
            break
    assert "1-0" in first and "1/2-1/2" in first, f"32 KQK games gave only {sorted(first)}"
    picked = {first[r][0]: (first[r][1], r) for r in ("1-0", "1/2-1/2")}
    arrays = selfplay_gen.play_chunk(net, CPU, sorted(picked), 0, cfg)
    stats = dict(zip(selfplay_gen.STATS_FIELDS, arrays["stats"].tolist()))
    assert stats["W"] == 1 and stats["D"] == 1 and stats["capped"] == 0
    white_score = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}
    for g, (records, result) in picked.items():
        rows = arrays["game"] == g
        ply = arrays["ply"][rows]
        assert (ply == np.arange(len(records))).all()
        sign = np.where(ply % 2 == 0, 1, -1)  # White to move at even plies of KQK
        assert (arrays["z"][rows] == white_score[result] * sign).all()


def test_capped_game_yields_no_records(net):
    arrays = selfplay_gen.play_chunk(net, CPU, [0], 0, _cfg(max_plies=6))
    stats = dict(zip(selfplay_gen.STATS_FIELDS, arrays["stats"].tolist()))
    assert stats == {"games_kept": 0, "capped": 1, "W": 0, "D": 0, "L": 0}
    assert arrays["states"].shape == (0, 21, 8, 8) and arrays["pi_off"].tolist() == [0]
    assert all(len(arrays[k]) == 0 for k in ("pi_idx", "pi_prob", "z", "game", "ply"))


# 3. int8 states, ragged pi -------------------------------------------------

def test_states_int8_lossless_and_ragged_pi_consistent(net):
    arrays = selfplay_gen.play_chunk(net, CPU, [1], 0, _cfg(sims=2, start_fen=KQK))
    n = len(arrays["z"])
    assert n > 0 and arrays["states"].dtype == np.int8
    assert arrays["pi_off"][-1] == len(arrays["pi_idx"]) == len(arrays["pi_prob"])
    assert torch.equal(torch.from_numpy(arrays["states"][0]).float(),
                       createStateObj(chess.Board(KQK)))
    for i in range(n):
        lo, hi = arrays["pi_off"][i], arrays["pi_off"][i + 1]
        assert hi > lo and abs(float(arrays["pi_prob"][lo:hi].sum()) - 1.0) < 1e-4


def _replay(fens, start=None):
    """Boards before each recorded move, rebuilt by pushing the move that leads
    to the next FEN (a FEN alone loses an unusable ep_square; plane 20 keeps it)."""
    board = chess.Board(start) if start else chess.Board()
    boards = []
    for fen, next_fen in zip(fens, fens[1:] + [None]):
        assert board.fen() == fen
        boards.append(board.copy())
        if next_fen is not None:
            (move,) = [m for m in board.legal_moves if _after(board, m) == next_fen]
            board.push(move)
    return boards


def test_every_recorded_state_equals_create_state_obj(net):
    with torch.no_grad():
        records, _, fens = selfplay_gen.play_one_game(net, CPU, 2, _cfg(max_plies=24))
    boards = _replay(fens)
    assert any(b.ep_square is not None for b in boards)
    for (state, *_), board in zip(records, boards):
        assert state.dtype == np.int8
        assert torch.equal(torch.from_numpy(state).float(), createStateObj(board))


# 4. reproducibility --------------------------------------------------------

def test_same_seed_same_parts_different_seed_different_games(model_path, tmp_path):
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        assert selfplay_gen.main(_argv(model_path, tmp_path / name, seed=seed)) == 0
    for j in range(2):
        part = f"part_{j:05d}.npz"
        a, b, c = (_load(tmp_path / name / part) for name in "abc")
        assert all(np.array_equal(a[k], b[k]) for k in selfplay_gen.PART_KEYS)
        assert (tmp_path / "a" / part).read_bytes() == (tmp_path / "b" / part).read_bytes()
        assert not (a["pi_off"].shape == c["pi_off"].shape
                    and np.array_equal(a["pi_prob"], c["pi_prob"]))
    meta = json.loads((tmp_path / "a" / "meta.json").read_text())
    assert meta["finished_utc"] and meta["games_kept"] + meta["capped"] == 4
    assert meta["positions"] == sum(len(_load(tmp_path / "a" / f"part_{j:05d}.npz")["z"])
                                    for j in range(2))
    assert set(np.concatenate([_load(tmp_path / "a" / f"part_{j:05d}.npz")["game"]
                               for j in range(2)]).tolist()) <= {0, 1, 2, 3}


def test_worker_pool_matches_in_process(model_path, tmp_path):
    assert selfplay_gen.main(_argv(model_path, tmp_path / "serial")) == 0
    assert selfplay_gen.main(_argv(model_path, tmp_path / "pool", workers=2)) == 0
    for j in range(2):
        part = f"part_{j:05d}.npz"
        assert (tmp_path / "serial" / part).read_bytes() == (tmp_path / "pool" / part).read_bytes()


# 5. resume -----------------------------------------------------------------

def test_resume_regenerates_only_the_missing_part(model_path, tmp_path, capsys):
    out = tmp_path / "sp"
    argv = _argv(model_path, out)
    assert selfplay_gen.main(argv) == 0
    p0, p1 = out / "part_00000.npz", out / "part_00001.npz"
    b0, b1, m1 = p0.read_bytes(), p1.read_bytes(), p1.stat().st_mtime_ns
    meta_before = json.loads((out / "meta.json").read_text())
    p0.unlink()
    capsys.readouterr()
    assert selfplay_gen.main(argv) == 0
    log = capsys.readouterr().out
    assert "job     1  skipped" in log and "1 jobs to run, 1 skipped" in log
    assert p0.read_bytes() == b0 and p1.read_bytes() == b1 and p1.stat().st_mtime_ns == m1
    meta_after = json.loads((out / "meta.json").read_text())
    assert meta_after["started_utc"] == meta_before["started_utc"]
    for key in ("games_kept", "capped", "positions", "W", "D", "L"):
        assert meta_after[key] == meta_before[key]
    # a finished run re-run: everything skipped, nothing rewritten
    assert selfplay_gen.main(argv) == 0
    assert "0 jobs to run, 2 skipped" in capsys.readouterr().out
    # --workers may change across a resume
    assert selfplay_gen.main(_argv(model_path, out, workers=2)) == 0


def test_resume_with_different_args_refuses_and_writes_nothing(model_path, tmp_path):
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    (out / "part_00001.npz").unlink()
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert selfplay_gen.main(_argv(model_path, out, sims=3)) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_resume_into_a_run_from_before_repetition_draws_refuses(model_path, tmp_path):
    """A meta.json written before --repetition-draws existed lacks the key:
    parts from before and after the rule change must never be mixed."""
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["repetition_draws"] == "on"
    del meta["args"]["repetition_draws"]
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "part_00001.npz").unlink()
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert selfplay_gen.main(_argv(model_path, out)) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # and flipping the flag on an existing run refuses too
    assert selfplay_gen.main(_argv(model_path, tmp_path / "on")) == 0
    assert selfplay_gen.main(_argv(model_path, tmp_path / "on", repetition_draws="off")) == 1


def test_resume_with_different_model_bytes_refuses(model_path, tmp_path):
    """Same path, different weights: the sha256 lock catches it."""
    path, out = tmp_path / "best.pth", tmp_path / "sp"
    shutil.copy(model_path, path)
    assert selfplay_gen.main(_argv(str(path), out, games=2)) == 0
    torch.manual_seed(9)
    torch.save(ChessModel(verbose=False).state_dict(), path)
    assert selfplay_gen.main(_argv(str(path), out, games=4)) == 1
    assert selfplay_gen.main(_argv(str(path), out, games=2)) == 1


def test_parts_without_meta_are_not_adopted(model_path, tmp_path):
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    (out / "meta.json").unlink()
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert selfplay_gen.main(_argv(model_path, out)) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_stray_part_file_refuses(model_path, tmp_path):
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    shutil.copy(out / "part_00000.npz", out / "part_00002.npz")  # beyond --games
    assert selfplay_gen.main(_argv(model_path, out)) == 1


def test_interrupted_resume_does_not_keep_finished_flag(model_path, tmp_path, monkeypatch):
    out = tmp_path / "sp"
    argv = _argv(model_path, out)
    assert selfplay_gen.main(argv) == 0
    (out / "part_00001.npz").unlink()

    def boom(job):
        raise KeyboardInterrupt

    monkeypatch.setattr(selfplay_gen, "_run_job", boom)
    with pytest.raises(KeyboardInterrupt):
        selfplay_gen.main(argv)
    meta = json.loads((out / "meta.json").read_text())
    assert "finished_utc" not in meta and "positions" not in meta
    monkeypatch.undo()
    assert selfplay_gen.main(argv) == 0
    assert "finished_utc" in json.loads((out / "meta.json").read_text())


# 6. refusals ---------------------------------------------------------------

def test_refusals(model_path, tmp_path):
    assert selfplay_gen.main(_argv(model_path, tmp_path / "saved_models" / "sp")) == 1
    assert selfplay_gen.main(_argv(model_path, tmp_path / "x", games=5, chunk=2)) == 1
    assert selfplay_gen.main(_argv(str(tmp_path / "missing.pth"), tmp_path / "y")) == 1
    assert not (tmp_path / "saved_models").exists()
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


def test_refuses_symlink_into_saved_models(model_path, tmp_path):
    real = tmp_path / "saved_models"
    real.mkdir()
    link = tmp_path / "innocent"
    link.symlink_to(real)
    assert selfplay_gen.main(_argv(model_path, link / "sp")) == 1
    assert list(real.iterdir()) == []


def test_refuses_policy_only_model(tmp_path):
    from chess_engine.model.model import PolicyModel
    path = tmp_path / "policy.pth"
    torch.save(PolicyModel().state_dict(), path)
    assert selfplay_gen.main(_argv(str(path), tmp_path / "sp")) == 1
    assert not (tmp_path / "sp").exists()


# 7. --cpu-freeze -------------------------------------------------------------

def test_worker_init_freezes_only_on_request(model_path):
    threads = torch.get_num_threads()
    try:
        for flag, kind in ((False, ChessModel), (True, torch.jit.ScriptModule)):
            selfplay_gen._worker_init(model_path, "cpu", flag)
            assert isinstance(selfplay_gen._W["model"], kind)
    finally:
        torch.set_num_threads(threads)
        selfplay_gen._W.clear()


class _InlinePool:
    """ProcessPoolExecutor stand-in: initializer and jobs run in this process."""

    def __init__(self, max_workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        fut = Future()
        fut.set_result(fn(*args))
        return fut


@pytest.mark.parametrize("flag, want", [(None, True), ("on", True), ("off", False)])
@pytest.mark.parametrize("workers", [1, 2])
def test_cli_passes_cpu_freeze_to_workers(model_path, tmp_path, monkeypatch, capsys,
                                          flag, want, workers):
    got, real_init = [], selfplay_gen._worker_init

    def spy(*args):
        got.append(args[2])
        real_init(*args)

    monkeypatch.setattr(selfplay_gen, "_worker_init", spy)
    monkeypatch.setattr(selfplay_gen, "ProcessPoolExecutor", _InlinePool)
    kw = {} if flag is None else {"cpu_freeze": flag}
    threads = torch.get_num_threads()
    try:
        assert selfplay_gen.main(_argv(model_path, tmp_path / "sp", workers=workers, **kw)) == 0
    finally:
        torch.set_num_threads(threads)
        selfplay_gen._W.clear()
    word = "on" if want else "off"
    assert got == [want]
    assert f"cpu_freeze {word}" in capsys.readouterr().out
    assert json.loads((tmp_path / "sp" / "meta.json").read_text())["args"]["cpu_freeze"] == word


def test_flipping_cpu_freeze_on_an_existing_run_refuses(model_path, tmp_path):
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    assert selfplay_gen.main(_argv(model_path, out, cpu_freeze="off")) == 1
