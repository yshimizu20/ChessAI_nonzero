"""Tests for the REINFORCE RL policy loop (chess_engine/rl_policy.py).

CPU, random-init PolicyModels: these pin the flat move index, legality of
sampled moves, the z sign, which positions are recorded, the loss direction
and value, reproducibility, and the loop's files / resume / refusals -- never
chess strength.
"""

import json
import os
import shutil

import chess
import numpy as np
import pytest
import torch

import play
from chess_engine import rl_policy
from chess_engine.detach_policy import random_positions
from chess_engine.model.model import PolicyModel
from chess_engine.utils.state import create_legal_mask, createStateObj


def _net(seed):
    torch.manual_seed(seed)
    return PolicyModel().eval()


@pytest.fixture(scope="module")
def nets():
    return _net(0), {0: _net(1), 7: _net(2)}


# 1. flat-index agreement ----------------------------------------------------

def test_legal_flat_indices_match_legal_mask():
    boards = random_positions(20, seed=3)
    assert {b.turn for b in boards} == {chess.WHITE, chess.BLACK}
    for board in boards:
        moves, idx = rl_policy.legal_flat_indices(board)
        assert moves == list(board.legal_moves)
        assert len(set(idx.tolist())) == len(idx)
        expected = create_legal_mask(board).reshape(-1).nonzero().squeeze(1)
        assert sorted(idx.tolist()) == expected.tolist()


def test_recorded_rows_match_their_positions(nets):
    """Replaying the game with the same generator reproduces every learner
    position; each recorded (state, mask) row belongs to that position."""
    learner, opponents = nets
    for white in (True, False):
        (rec,) = rl_policy.play_games(learner, opponents, [7], [white], seed=5,
                                      max_plies=30)
        boards = _learner_boards(learner, opponents, rec, seed=5)
        assert len(boards) == len(rec.actions) > 0
        assert {b.turn for b in boards} == {chess.WHITE if white else chess.BLACK}
        for board, state, mask, action in zip(boards, rec.states, rec.masks, rec.actions):
            assert np.array_equal(state, createStateObj(board).to(torch.int8).numpy())
            assert np.array_equal(mask, create_legal_mask(board).reshape(-1).numpy())
            assert mask[action]


def _learner_boards(learner, opponents, rec, seed):
    """Re-play a one-game batch ply by ply (one sample per ply, like play_games
    with a single board) and return the positions where the learner moved."""
    gen = torch.Generator().manual_seed(seed)
    board, boards = chess.Board(), []
    with torch.no_grad():
        while not board.is_game_over() and len(board.move_stack) < rec.plies:
            learner_to_move = (board.turn == chess.WHITE) == rec.learner_white
            net = learner if learner_to_move else opponents[rec.opponent_id]
            x = torch.from_numpy(rl_policy.state_int8(board)[None]).float()
            moves, idx = rl_policy.legal_flat_indices(board)
            move, _ = rl_policy.sample_move(rl_policy.flatten_logits(net(x))[0],
                                            moves, idx, 1.0, gen)
            if learner_to_move:
                boards.append(board.copy())
            board.push(move)
    return boards


# 2. sampled moves are legal -------------------------------------------------

def test_sampled_moves_are_legal(nets):
    learner, opponents = nets
    gen = torch.Generator().manual_seed(0)
    board = chess.Board()
    colours = set()
    with torch.no_grad():
        for ply in range(60):
            if board.is_game_over():
                break
            net = learner if ply % 2 == 0 else opponents[7]
            x = torch.from_numpy(rl_policy.state_int8(board)[None]).float()
            logits = rl_policy.flatten_logits(net(x))[0]
            moves, idx = rl_policy.legal_flat_indices(board)
            move, action = rl_policy.sample_move(logits, moves, idx, 1.0, gen)
            assert move in board.legal_moves
            assert action == idx[moves.index(move)]
            colours.add(board.turn)
            board.push(move)
    assert colours == {chess.WHITE, chess.BLACK}


# 3. int8 states are lossless ------------------------------------------------

def test_int8_states_lossless():
    for board in random_positions(100, seed=4):
        x = createStateObj(board)
        assert torch.equal(x.to(torch.int8).float(), x)
        assert torch.equal(torch.from_numpy(rl_policy.state_int8(board)).float(), x)


# 4. z sign ------------------------------------------------------------------

@pytest.mark.parametrize("result,white,black", [
    ("1-0", 1.0, -1.0), ("0-1", -1.0, 1.0), ("1/2-1/2", 0.0, 0.0), ("*", 0.0, 0.0)])
def test_z_for_learner(result, white, black):
    assert rl_policy.z_for_learner(result, True) == white
    assert rl_policy.z_for_learner(result, False) == black


# 5. only learner positions are recorded -------------------------------------

def test_only_learner_positions_recorded(nets):
    learner, opponents = nets
    ids, colours = [0, 7, 7, 0], [True, False, True, False]
    records = rl_policy.play_games(learner, opponents, ids, colours, seed=1, max_plies=40)
    assert len(records) == 4
    for rec, opp, white in zip(records, ids, colours):
        expected = (rec.plies + 1) // 2 if white else rec.plies // 2
        assert len(rec.actions) == len(rec.states) == len(rec.masks) == expected
        assert rec.opponent_id == opp and rec.learner_white == white
        assert rec.states.dtype == np.int8 and rec.states.shape[1:] == (21, 8, 8)
        assert rec.masks.shape == (expected, rl_policy.N_MOVES)
        assert rec.plies <= 40
        assert rec.z == rl_policy.z_for_learner(rec.result, white)
        assert rec.result in ("1-0", "0-1", "1/2-1/2", "*")


# 6. loss direction ----------------------------------------------------------

def _fixed_batch(n=16, seed=6):
    boards = [b for b in random_positions(2 * n, seed=seed) if not b.is_game_over()][:n]
    assert len(boards) == n
    gen = torch.Generator().manual_seed(seed)
    states, actions, masks = [], [], []
    for board in boards:
        _, idx = rl_policy.legal_flat_indices(board)
        states.append(createStateObj(board))
        actions.append(int(idx[torch.randint(len(idx), (1,), generator=gen)]))
        masks.append(create_legal_mask(board).reshape(-1))
    return torch.stack(states), torch.tensor(actions), torch.stack(masks)


def _mean_logp(model, states, actions, masks):
    logp = rl_policy.masked_log_probs(model, states, masks)
    return logp.gather(1, actions[:, None]).mean().item()


@pytest.mark.parametrize("z_value", [1.0, -1.0, 0.0])
def test_loss_direction(z_value):
    """One eval-mode update_step moves log p(taken action) in the sign of z;
    z = 0 changes nothing at all."""
    states, actions, masks = _fixed_batch()
    model = _net(3)
    before = _mean_logp(model, states, actions, masks)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    z = torch.full((len(actions),), z_value)
    rl_policy.update_step(model, opt, (states, actions, masks, z), grad_clip=1.0)
    assert not model.training
    after = _mean_logp(model, states, actions, masks)
    state = model.state_dict()
    buffers = [k for k, _ in model.named_buffers()]
    assert len(buffers) == 30  # BN running stats: frozen at their loaded values
    assert all(torch.equal(snapshot[k], state[k]) for k in buffers)
    if z_value == 0.0:
        assert all(torch.equal(v, state[k]) for k, v in snapshot.items())
    else:
        assert (after - before) * z_value > 0
        assert not all(torch.equal(v, state[k]) for k, v in snapshot.items())


# 7. loss value --------------------------------------------------------------

def test_loss_value_matches_per_sample_loop():
    states, actions, masks = _fixed_batch(n=8, seed=7)
    z = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0])
    model = _net(4)
    logits = model(states)
    loss = rl_policy.reinforce_loss(logits, actions, masks, z)
    terms = []
    for i in range(8):
        flat = logits[i].permute(1, 2, 0).reshape(-1)
        legal = flat.masked_fill(~masks[i], float("-inf"))
        terms.append(-z[i] * torch.log_softmax(legal, dim=0)[actions[i]])
    assert abs(loss.item() - torch.stack(terms).mean().item()) < 1e-6


def test_update_step_chunking_matches_full_batch():
    states, actions, masks = _fixed_batch(n=12, seed=10)
    z = torch.tensor([1.0, -1.0] * 6)
    grads = []
    for chunk in (12, 5):
        model = _net(8)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        loss, _ = rl_policy.update_step(model, opt, (states, actions, masks, z), 1e9,
                                        chunk=chunk)
        grads.append((loss, [p.grad.clone() for p in model.parameters()]))
    assert abs(grads[0][0] - grads[1][0]) < 1e-6
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(grads[0][1], grads[1][1]))


def test_update_step_refuses_non_finite_loss():
    states, actions, masks = _fixed_batch(n=4, seed=11)
    model = _net(9)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    z = torch.tensor([float("nan"), 1.0, 1.0, 1.0])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss, grad_norm = rl_policy.update_step(model, opt, (states, actions, masks, z), 1.0)
    assert grad_norm is None and loss != loss
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in snapshot.items())


def test_bn_frozen_over_three_updates_on_real_records(nets):
    """Plan test 11: after 3 update steps on real game records (z forced to
    +-1 so the steps are non-trivial), every BN running stat equals the
    initial checkpoint's while the weights moved."""
    learner, opponents = nets
    model = PolicyModel()
    model.load_state_dict(learner.state_dict())
    model.eval()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(3):
        records = rl_policy.play_games(model, opponents, [0, 7], [True, False],
                                       seed=20 + step, max_plies=30)
        states, actions, masks, _ = rl_policy.collate(records, torch.device("cpu"))
        z = torch.where(torch.arange(len(actions)) % 2 == 0, 1.0, -1.0)
        rl_policy.update_step(model, opt, (states, actions, masks, z), 1.0)
    stats = [k for k in initial
             if k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    assert len(stats) == 30
    assert all(torch.equal(model.state_dict()[k], initial[k]) for k in stats)
    assert not all(torch.equal(model.state_dict()[k], initial[k]) for k in initial)


def test_update_uses_the_policy_that_played(nets):
    """Plan test 11: on 32 recorded positions the learner's forward as called
    in the update (grad on, collated batch) equals the logits the player
    computed at play time (a one-game batch is one board per forward, so a
    ply-by-ply replay is exactly that computation)."""
    learner, opponents = nets
    (rec,) = rl_policy.play_games(learner, opponents, [0], [True], seed=13, max_plies=80)
    boards = _learner_boards(learner, opponents, rec, seed=13)
    assert len(boards) >= 32
    states, _, _, _ = rl_policy.collate([rec], torch.device("cpu"))
    learner.eval()
    batched = rl_policy.flatten_logits(learner(states[:32]))
    assert batched.requires_grad
    for i, board in enumerate(boards[:32]):
        x = torch.from_numpy(rl_policy.state_int8(board)[None]).float()
        with torch.no_grad():
            at_play = rl_policy.flatten_logits(learner(x))[0]
        assert torch.allclose(batched[i].detach(), at_play, atol=1e-5)


def test_learner_is_in_eval_mode_at_every_loss_call(sl_path, tmp_path, stub_probe,
                                                    monkeypatch):
    """Plan test 11: record learner.training at each reinforce_loss call made
    by the real training loop."""
    seen = []
    real_forward, real_loss = PolicyModel.forward, rl_policy.reinforce_loss

    def forward(self, x):
        if torch.is_grad_enabled():
            seen.append(("forward", self.training))
        return real_forward(self, x)

    def loss(logits, *a):
        seen.append(("loss", logits.requires_grad))
        return real_loss(logits, *a)

    monkeypatch.setattr(PolicyModel, "forward", forward)
    monkeypatch.setattr(rl_policy, "reinforce_loss", loss)
    assert rl_policy.main(_argv(sl_path, tmp_path / "rl", 2)) == 0
    calls = [training for kind, training in seen if kind == "forward"]
    assert [kind for kind, _ in seen].count("loss") == 2   # one per iteration
    assert calls and not any(calls)                          # never training
    assert all(grad for kind, grad in seen if kind == "loss")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_update_matches_cpu_player(nets):
    learner, opponents = nets
    records = rl_policy.play_games(learner, opponents, [0, 7], [True, False], seed=14,
                                   max_plies=40)
    cpu = rl_policy.collate(records, torch.device("cpu"))
    mps_model = PolicyModel().to("mps")
    mps_model.load_state_dict(learner.state_dict())
    mps_model.eval()
    mps = rl_policy.collate(records, torch.device("mps"))
    with torch.no_grad():
        a = rl_policy.flatten_logits(learner(cpu[0]))
        b = rl_policy.flatten_logits(mps_model(mps[0])).cpu()
    assert torch.allclose(a, b, atol=1e-4)
    opt = torch.optim.Adam(mps_model.parameters(), lr=1e-4)
    loss, grad_norm = rl_policy.update_step(mps_model, opt, mps, 1.0)
    assert np.isfinite(loss) and grad_norm is not None


# 8. reproducibility ---------------------------------------------------------

def test_play_games_reproducible(nets):
    learner, opponents = nets
    args = (learner, opponents, [0, 7], [True, False])
    a = rl_policy.play_games(*args, seed=11, max_plies=30)
    b = rl_policy.play_games(*args, seed=11, max_plies=30)
    c = rl_policy.play_games(*args, seed=12, max_plies=30)
    for x, y in zip(a, b):
        assert np.array_equal(x.actions, y.actions) and np.array_equal(x.states, y.states)
        assert np.array_equal(x.masks, y.masks)
        assert (x.z, x.plies, x.result) == (y.z, y.plies, y.result)
    assert any(not np.array_equal(x.actions, y.actions) for x, y in zip(a, c))


# 9. loop end to end ---------------------------------------------------------

@pytest.fixture
def sl_path(tmp_path):
    path = tmp_path / "policy_sl.pth"
    torch.save(_net(5).state_dict(), path)
    return path


@pytest.fixture
def stub_probe(monkeypatch):
    boards = random_positions(16, seed=8)
    X = torch.stack([createStateObj(b) for b in boards])
    masks = torch.stack([create_legal_mask(b).reshape(-1) for b in boards])
    monkeypatch.setattr(rl_policy, "build_probe", lambda *a, **k: (X, masks))


def _argv(sl_path, out_dir, iterations, *extra):
    return ["--sl", str(sl_path), "--out-dir", str(out_dir), "--tag", "t",
            "--iterations", str(iterations), "--games", "4", "--workers", "1",
            "--pool-every", "2", "--checkpoint-every", "2", "--monitor-every", "2",
            "--monitor-games", "2", "--max-plies", "60", "--device", "cpu", *extra]


def _jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_loop_end_to_end_and_resume(sl_path, tmp_path, stub_probe):
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 4)) == 0

    sl = torch.load(sl_path, weights_only=True)
    config = json.loads((root / "config.json").read_text())
    assert config["bn_mode"] == "eval"
    assert config["sl_sha256"] and config["lr"] == 1e-4 and config["games"] == 4
    assert sorted(os.listdir(root / "pool")) == ["pool_00000.pth", "pool_00002.pth"]
    pool0 = torch.load(root / "pool" / "pool_00000.pth", weights_only=True)
    assert list(pool0) == list(sl) and all(torch.equal(pool0[k], sl[k]) for k in sl)
    assert sorted(os.listdir(root / "checkpoint")) == [
        "learner_00004.pth", "optimizer_00004.pth", "state.json"]
    learner4 = torch.load(root / "checkpoint" / "learner_00004.pth", weights_only=True)
    bn_keys = [k for k in sl if "running_" in k or "num_batches_tracked" in k]
    assert len(bn_keys) == 3 * 10  # bn_input, 2 per residual block, bn_policy
    assert all(torch.equal(learner4[k], sl[k]) for k in bn_keys)
    state = json.loads((root / "checkpoint" / "state.json").read_text())
    assert state["iteration_next"] == 4 and state["pool_ids"] == [0, 2]

    rows = _jsonl(root / "train.jsonl")
    assert [r["it"] for r in rows] == [0, 1, 2, 3]
    for r in rows:
        assert r["n_games"] == 4 and r["W"] + r["D"] + r["L"] == 4
        assert sum(sum(v) for v in r["per_opponent"].values()) == 4
        assert np.isfinite(r["loss"]) and r["n_pos"] > 0
    assert set(rows[0]["per_opponent"]) == {"0"}
    mon = _jsonl(root / "monitor.jsonl")
    assert [(m["it"], m["final"]) for m in mon] == [(0, False), (2, False), (3, True)]
    assert mon[0]["mini_arena"]["W"] + mon[0]["mini_arena"]["L"] \
        + mon[0]["mini_arena"]["D"] + mon[0]["mini_arena"]["unfinished"] == 2
    assert set(mon[0]) >= {"kl_sl", "entropy", "top1_agree", "mini_arena"}

    final = root / "final" / "policy_rl_00004.pth"
    assert final.exists() and (root / "final" / "policy_rl_00004.meta.json").exists()
    assert type(play.load_model(str(final), torch.device("cpu"))) is PolicyModel

    # resume to 6: exactly two more iterations and one more pool file
    assert rl_policy.main(_argv(sl_path, out, 6, "--resume")) == 0
    assert [r["it"] for r in _jsonl(root / "train.jsonl")] == [0, 1, 2, 3, 4, 5]
    assert sorted(os.listdir(root / "pool")) == [
        "pool_00000.pth", "pool_00002.pth", "pool_00004.pth"]
    assert [(m["it"], m["final"]) for m in _jsonl(root / "monitor.jsonl")] == [
        (0, False), (2, False), (3, True), (4, False), (5, True)]
    final6 = root / "final" / "policy_rl_00006.pth"
    assert type(play.load_model(str(final6), torch.device("cpu"))) is PolicyModel
    assert not list(root.rglob("*.tmp"))

    # nothing left to do: refuse rather than overwrite
    assert rl_policy.main(_argv(sl_path, out, 6, "--resume")) == 1


def test_resume_drops_rows_after_the_checkpoint(sl_path, tmp_path, stub_probe):
    """Rows logged after the last checkpoint (a crash) are replaced, not duplicated."""
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 4)) == 0
    with open(root / "train.jsonl", "a") as f:
        f.write(json.dumps({"it": 4, "stale": True}) + "\n")
    assert rl_policy.main(_argv(sl_path, out, 5, "--resume")) == 0
    rows = _jsonl(root / "train.jsonl")
    assert [r["it"] for r in rows] == [0, 1, 2, 3, 4] and "stale" not in rows[-1]


# 10. refusals ---------------------------------------------------------------

def test_refusals(sl_path, tmp_path, stub_probe):
    out = tmp_path / "rl"
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    assert rl_policy.main(_argv(sl_path, out, 4)) == 1              # exists, no --resume
    assert rl_policy.main(_argv(sl_path, out, 4, "--resume", "--lr", "3e-4")) == 1
    other = tmp_path / "rl2"
    argv = _argv(sl_path, other, 2)
    argv[argv.index("--games") + 1], argv[argv.index("--workers") + 1] = "10", "4"
    assert rl_policy.main(argv) == 1
    assert not other.exists()
    assert rl_policy.main(_argv(sl_path, other, 2, "--resume")) == 1  # nothing to resume
    bad = tmp_path / "x" / "saved_models"
    assert rl_policy.main(_argv(sl_path, bad, 2)) == 1
    assert not bad.exists()
    full = tmp_path / "full.pth"
    from chess_engine.model.model import ChessModel
    torch.save(ChessModel(verbose=False).state_dict(), full)
    assert rl_policy.main(_argv(full, other, 2)) == 1              # has a value head


def test_launcher_files_do_not_block_a_fresh_start(sl_path, tmp_path, stub_probe):
    root = tmp_path / "rl" / "t"
    root.mkdir(parents=True)
    (root / "train.log").write_text("")
    (root / "train.pid").write_text("123\n")
    assert rl_policy.main(_argv(sl_path, tmp_path / "rl", 1)) == 0


# helpers --------------------------------------------------------------------

def test_policy_drift_is_zero_against_itself():
    states, _, masks = _fixed_batch(n=8, seed=9)
    logp = rl_policy.masked_log_probs(_net(6), states, masks)
    d = rl_policy.policy_drift(logp, logp, masks)
    assert abs(d["kl_sl"]) < 1e-6 and d["top1_agree"] == 1.0 and d["entropy"] > 0
    other = rl_policy.masked_log_probs(_net(7), states, masks)
    assert rl_policy.policy_drift(other, logp, masks)["kl_sl"] > 0


def test_elo_from_counts():
    score, elo, se = rl_policy.elo_from_counts(250, 250, 0)
    assert score == 0.5 and abs(elo) < 1e-9 and 15 < se < 20
    assert rl_policy.elo_from_counts(5, 0, 0)[1:] == (None, None)
    assert rl_policy.elo_from_counts(0, 0, 0) == (None, None, None)
    assert rl_policy.elo_from_counts(320, 180, 0)[1] > 90


def test_abort_reason():
    ok = {"entropy": 1.0, "kl_sl": 0.1, "top1_agree": 0.9}
    assert rl_policy.abort_reason(500, ok) is None
    assert "collapse" in rl_policy.abort_reason(10, {**ok, "entropy": 0.01})
    assert "collapse" in rl_policy.abort_reason(10, {**ok, "kl_sl": 6.0})
    frozen = {"entropy": 1.0, "kl_sl": 1e-4, "top1_agree": 1.0}
    assert "never moved" in rl_policy.abort_reason(500, frozen)
    assert rl_policy.abort_reason(1000, frozen) is None


# crash recovery ---------------------------------------------------------------

def test_fresh_start_commits_an_initial_checkpoint(sl_path, tmp_path, stub_probe,
                                                   monkeypatch):
    """A crash before the first periodic checkpoint still resumes (from 0),
    and a pool snapshot written by the crashed iteration is set aside."""
    out = tmp_path / "rl"
    root = out / "t"

    real_update = rl_policy.update_step

    def boom(*a, **k):
        raise RuntimeError("crash inside iteration 0")

    monkeypatch.setattr(rl_policy, "update_step", boom)
    with pytest.raises(RuntimeError):
        rl_policy.main(_argv(sl_path, out, 2))
    state = json.loads((root / "checkpoint" / "state.json").read_text())
    assert state["iteration_next"] == 0 and state["pool_ids"] == []
    assert (root / "pool" / "pool_00000.pth").exists()  # orphan of the crash
    monkeypatch.setattr(rl_policy, "update_step", real_update)
    assert rl_policy.main(_argv(sl_path, out, 2, "--resume")) == 0
    assert [r["it"] for r in _jsonl(root / "train.jsonl")] == [0, 1]
    assert len(list((root / "pool").glob("orphan_00000_*.pth.bak"))) == 1


def test_resume_finishes_an_interrupted_publication(sl_path, tmp_path, stub_probe):
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    final = root / "final" / "policy_rl_00002.pth"
    final.unlink()  # killed after the last checkpoint, before publication
    assert rl_policy.main(_argv(sl_path, out, 2, "--resume")) == 0
    assert final.exists() and len(_jsonl(root / "train.jsonl")) == 2


def test_resume_drops_a_torn_last_line(sl_path, tmp_path, stub_probe):
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    for name in ("train.jsonl", "monitor.jsonl"):
        with open(root / name, "a") as f:
            f.write('{"it": 2, "loss": 0.1')  # killed mid-append
    assert rl_policy.main(_argv(sl_path, out, 3, "--resume")) == 0
    assert [r["it"] for r in _jsonl(root / "train.jsonl")] == [0, 1, 2]
    assert [m["it"] for m in _jsonl(root / "monitor.jsonl")] == [0, 1, 2]


def test_resume_refuses_an_unexplained_pool(sl_path, tmp_path, stub_probe):
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    (root / "pool" / "pool_00000.pth").unlink()
    assert rl_policy.main(_argv(sl_path, out, 4, "--resume")) == 1


def test_run_lock_refuses_a_second_process(sl_path, tmp_path, stub_probe):
    import fcntl
    root = tmp_path / "rl" / "t"
    root.mkdir(parents=True)
    with open(root / ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert rl_policy.main(_argv(sl_path, tmp_path / "rl", 1)) == 1
    assert sorted(os.listdir(root)) == [".lock"]
    assert rl_policy.main(_argv(sl_path, tmp_path / "rl", 1)) == 0


@pytest.mark.parametrize("tag", ["..", "a/b", "/abs", ""])
def test_tag_must_be_one_directory_name(sl_path, tmp_path, stub_probe, tag):
    argv = _argv(sl_path, tmp_path / "rl", 1)
    argv[argv.index("--tag") + 1] = tag
    assert rl_policy.main(argv) == 1
    assert not (tmp_path / "rl").exists()


def test_monitor_schedule_always_covers_the_never_moved_check():
    args = rl_policy.parse_args(["--sl", "x", "--out-dir", "o", "--tag", "t",
                                 "--monitor-every", "300", "--iterations", "1000"])
    due = [it for it in range(1000) if rl_policy.monitor_due(it, args)]
    assert due == [0, 300, 500, 600, 900, 999]


def test_final_monitor_applies_the_abort_rules(sl_path, tmp_path, stub_probe,
                                               monkeypatch):
    """Only the final pass trips: exit 3, no final checkpoint, no deliverable."""
    real = rl_policy.abort_reason
    monkeypatch.setattr(rl_policy, "abort_reason",
                        lambda it, e: "forced" if e["final"] else real(it, e))
    out = tmp_path / "rl"
    root = out / "t"
    argv = _argv(sl_path, out, 3)
    argv[argv.index("--checkpoint-every") + 1] = "100"
    assert rl_policy.main(argv) == 3
    assert [(m["it"], m["final"]) for m in _jsonl(root / "monitor.jsonl")] == [
        (0, False), (2, True)]
    state = json.loads((root / "checkpoint" / "state.json").read_text())
    assert state["iteration_next"] == 0          # the last checkpoint never committed
    assert not list((root / "final").iterdir())


def test_shortened_target_resume_runs_the_final_monitor(sl_path, tmp_path, stub_probe):
    """Resuming a checkpoint with --iterations equal to its iteration_next must
    not publish without a final monitor pass for that iteration."""
    out = tmp_path / "rl"
    root = out / "t"
    argv = _argv(sl_path, out, 4)
    argv[argv.index("--monitor-every") + 1] = "100"   # passes at 0 and 3 only
    assert rl_policy.main(argv) == 0
    assert rl_policy.main(_argv(sl_path, out, 2, "--resume")) == 1  # beyond: refused
    # a checkpoint at 2 (iteration 1 was never a final pass): rebuild that state
    shutil.rmtree(root)
    argv = _argv(sl_path, out, 2)
    argv[argv.index("--monitor-every") + 1] = "100"
    assert rl_policy.main(argv) == 0
    rows = _jsonl(root / "monitor.jsonl")
    assert rows[-1]["it"] == 1 and rows[-1]["final"]
    (root / "final" / "policy_rl_00002.pth").unlink()
    with open(root / "monitor.jsonl", "w") as f:  # as if 2 were a periodic checkpoint
        f.write(json.dumps(rows[0]) + "\n")
    assert rl_policy.main(_argv(sl_path, out, 2, "--resume")) == 0
    rows = _jsonl(root / "monitor.jsonl")
    assert rows[-1]["it"] == 1 and rows[-1]["final"]
    assert (root / "final" / "policy_rl_00002.pth").exists()


def test_non_finite_gradient_takes_no_step():
    states, actions, masks = _fixed_batch(n=4, seed=12)
    model = _net(10)
    snapshot = {k: v.clone() for k, v in model.state_dict().items()}
    model.conv_input.weight.register_hook(lambda g: g * float("inf"))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    z = torch.ones(4)
    loss, grad_norm = rl_policy.update_step(model, opt, (states, actions, masks, z), 1.0)
    assert np.isfinite(loss) and grad_norm is None
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in snapshot.items())


def test_abort_on_non_finite_metrics():
    bad = {"entropy": float("nan"), "kl_sl": 0.1, "top1_agree": 0.9}
    assert "non-finite" in rl_policy.abort_reason(10, bad)


def test_loss_uses_the_sampling_temperature():
    """At temperature T the loss's log p(a) is log softmax(logits / T)[a], the
    distribution sample_move draws from."""
    states, actions, masks = _fixed_batch(n=4, seed=13)
    model = _net(11)
    with torch.no_grad():
        logits = model(states)
        flat = rl_policy.flatten_logits(logits)
        for t in (0.5, 1.0, 2.0):
            loss = rl_policy.reinforce_loss(logits, actions, masks, torch.ones(4), t)
            ref = -torch.stack([
                torch.log_softmax(flat[i][masks[i]] / t, 0)[
                    masks[i].nonzero().squeeze(1).tolist().index(int(actions[i]))]
                for i in range(4)]).mean()
            assert abs(loss.item() - ref.item()) < 1e-6


@pytest.mark.parametrize("child", ["pool", "checkpoint", "final", "train.jsonl"])
def test_symlinked_run_paths_are_refused(sl_path, tmp_path, stub_probe, child):
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    target = tmp_path / "elsewhere"
    path = root / child
    os.rename(path, target)
    path.symlink_to(target, target_is_directory=target.is_dir())
    assert rl_policy.main(_argv(sl_path, out, 4, "--resume")) == 1


def test_interrupted_initialization_restarts_fresh(sl_path, tmp_path, stub_probe):
    out = tmp_path / "rl"
    root = out / "t"
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    shutil.rmtree(root)
    for d in ("pool", "checkpoint", "final"):   # killed after the skeleton
        (root / d).mkdir(parents=True)
    assert rl_policy.main(_argv(sl_path, out, 2, "--resume")) == 1
    assert rl_policy.main(_argv(sl_path, out, 2)) == 0
    assert [r["it"] for r in _jsonl(root / "train.jsonl")] == [0, 1]


@pytest.mark.parametrize("flag,value", [("--lr", "nan"), ("--grad-clip", "inf"),
                                        ("--temperature", "0")])
def test_numeric_args_must_be_finite_and_positive(sl_path, tmp_path, stub_probe,
                                                  flag, value):
    assert rl_policy.main(_argv(sl_path, tmp_path / "rl", 1, flag, value)) == 1
    assert not (tmp_path / "rl").exists()
