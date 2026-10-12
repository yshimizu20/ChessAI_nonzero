"""Tests for the pipelined lockstep halves (tasks/todo_overnight_speed.md §4
step 2 in the main checkout): the submit / collect split of the batched
evaluator, run_lockstep(halves=2) on real self-play games, and
selfplay_gen --pipeline.

CPU, a random-init ChessModel, a few sims (tests/test_lockstep.py's
conventions). The identity tests use a per-board stub (gate_6b's): a real
forward of half the batch rounds differently from the full one. The driver's
loop order, fill rule and exception rules are tested with fake games in
tests/test_lockstep_driver.py.
"""

import json
import random
from collections import Counter

import chess
import numpy as np
import pytest
import torch

from chess_engine import inference, selfplay_gen
from chess_engine.inference import (_priors_from_policy, collect_policy_value_batch,
                                    policy_value_eval, policy_value_eval_batch,
                                    submit_policy_value_batch)
from chess_engine.model.model import ChessModel, PolicyModel
from chess_engine.utils.state import createStateObj

CPU = torch.device("cpu")
HAS_MPS = torch.backends.mps.is_available()
KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def _boards(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randrange(60)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if any(b.legal_moves):
            out.append(b)
    return out


# 1. submit / collect ---------------------------------------------------------

def _eval_batch_before_the_split(model, boards, device, prior_temp, prior_reshape=None):
    """policy_value_eval_batch as it was before the split (3ce862f), inline."""
    x = torch.stack([createStateObj(b) for b in boards]).to(device)
    with torch.no_grad():
        policy, value = model(x)
    policy, values = policy.permute(0, 2, 3, 1).cpu(), value.reshape(-1).cpu().tolist()
    return [(_priors_from_policy(b, policy[i], prior_temp, prior_reshape), values[i])
            for i, b in enumerate(boards)]


def _assert_exactly_equal(got, want):
    assert len(got) == len(want)
    for (pg, vg), (pw, vw) in zip(got, want):
        assert vg == vw and list(pg.items()) == list(pw.items())


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not HAS_MPS, reason="no MPS"))])
def test_split_equals_the_evaluator_before_the_split(net, device):
    model = net.to(device)
    try:
        boards = _boards(24)
        for prior_temp, reshape in ((1.0, None), (1.3, 0.02)):
            want = _eval_batch_before_the_split(model, boards, device, prior_temp, reshape)
            _assert_exactly_equal(policy_value_eval_batch(model, boards, device, prior_temp,
                                                          reshape), want)
            pending = submit_policy_value_batch(model, iter(boards), device)
            _assert_exactly_equal(collect_policy_value_batch(pending, prior_temp, reshape),
                                  want)
            policy, values = inference._forward_policy_value_batch(model, boards, device)
            assert values == [v for _, v in want] and policy.device.type == "cpu"
    finally:
        net.to(CPU)


def test_submit_returns_device_outputs_and_refuses_policy_only(net):
    pending = submit_policy_value_batch(net, _boards(3), CPU)
    assert pending.policy.shape == (3, 73, 8, 8) and pending.value.shape == (3, 1)
    assert len(pending.boards) == 3 and pending.done is None  # CPU: no event
    with pytest.raises(ValueError, match="policy-only"):
        submit_policy_value_batch(PolicyModel().eval(), _boards(2), CPU)


@pytest.mark.skipif(not HAS_MPS, reason="no MPS")
def test_mps_queued_copies_are_exact_collected_after_the_next_submit(net):
    """MPS: submit queues the host copies behind the forward and records an
    event. Each batch is collected after the next one is submitted (the
    driver's pattern); every output equals the blocking evaluator's, bit for
    bit. The next submit's input copy (.to, blocking) lets the previous
    batch finish first, so this does not show a real wait: the next test
    does."""
    model = net.to("mps")
    try:
        boards = _boards(96, seed=1)
        groups = [boards[i:i + 16] for i in range(0, 96, 16)]
        want = [_eval_batch_before_the_split(model, g, "mps", 1.0) for g in groups]
        for _ in range(3):
            pending = [submit_policy_value_batch(model, groups[0], "mps")]
            for i in range(1, len(groups)):
                pending.append(submit_policy_value_batch(model, groups[i], "mps"))
                _assert_exactly_equal(collect_policy_value_batch(pending[i - 1], 1.0),
                                      want[i - 1])
            _assert_exactly_equal(collect_policy_value_batch(pending[-1], 1.0), want[-1])
        assert pending[0].done is not None and pending[0].policy.device.type == "cpu"
    finally:
        net.to(CPU)



@pytest.mark.skipif(not HAS_MPS, reason="no MPS")
def test_mps_collect_waits_for_batches_still_running(net, monkeypatch):
    """MPS, calls really in flight: the inputs are encoded and copied to MPS
    beforehand (inference.createStateBatch patched to return them), so no
    submit blocks on an input copy. Six batches are submitted before any
    collect, then collected in another order; each equals the blocking
    evaluator's output bit for bit, and at least one event was still pending
    at its collect (the wait was real)."""
    model = net.to("mps")
    try:
        boards = _boards(384, seed=2)
        groups = [boards[i:i + 64] for i in range(0, 384, 64)]
        want = [_eval_batch_before_the_split(model, g, "mps", 1.0) for g in groups]
        on_mps = {tuple(map(id, g)): torch.stack([createStateObj(b) for b in g]).to("mps")
                  for g in groups}
        torch.mps.synchronize()
        monkeypatch.setattr(inference, "createStateBatch", lambda bs: on_mps[tuple(map(id, bs))])
        still_running = 0
        for _ in range(3):
            pending = [submit_policy_value_batch(model, g, "mps") for g in groups]
            for i in (5, 2, 0, 4, 1, 3):
                still_running += not pending[i].done.query()
                _assert_exactly_equal(collect_policy_value_batch(pending[i], 1.0), want[i])
        assert still_running >= 1, "every event was complete before its collect"
    finally:
        net.to(CPU)

# 2. halves=2 on real self-play games ------------------------------------------

def _cfg(**kw):
    cfg = dict(sims=8, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
               temp_plies=4, max_plies=40, start_fen=KQK, repetition_draws=True)
    cfg.update(kw)
    return cfg


def _stub(monkeypatch):
    """gate_6b's identity stub, for every evaluator selfplay_gen passes: each
    board gets policy_value_eval's batch-1 output, evaluated at collect."""
    def evaluate(model, boards, device, prior_temp):
        return [policy_value_eval(model, b, device, prior_temp) for b in boards]

    def submit(model, boards, device):
        return model, list(boards), device

    def collect(handle, prior_temp):
        return evaluate(*handle[:2], handle[2], prior_temp)

    monkeypatch.setattr(selfplay_gen, "policy_value_eval_batch", evaluate)
    monkeypatch.setattr(selfplay_gen, "submit_policy_value_batch", submit)
    monkeypatch.setattr(selfplay_gen, "collect_policy_value_batch", collect)


def _part_bytes(arrays, tmp_path, name):
    path = tmp_path / name
    selfplay_gen.write_part(arrays, str(path))
    return path.read_bytes()


@pytest.mark.parametrize("tree_reuse", [False, True])
def test_halves_equal_one_batch_and_sequential_bytes(net, monkeypatch, tmp_path, tree_reuse):
    cfg = _cfg(tree_reuse=tree_reuse)
    games, seed = range(24), 0
    with torch.no_grad():
        want = selfplay_gen.play_chunk(net, CPU, games, seed, cfg)
    stats = dict(zip(selfplay_gen.STATS_FIELDS, want["stats"].tolist()))
    assert stats["games_kept"] >= 2 and stats["capped"] >= 1  # not vacuous
    want_bytes = _part_bytes(want, tmp_path, "seq.npz")

    _stub(monkeypatch)
    for halves, k in ((1, 8), (2, 1), (2, 3), (2, 8)):
        hist = Counter()
        with torch.no_grad():
            got = selfplay_gen.play_chunk_lockstep(net, CPU, games, seed, cfg, k, hist,
                                                   halves=halves)
        assert _part_bytes(got, tmp_path, f"h{halves}_{k}.npz") == want_bytes, (halves, k)
        assert max(hist) <= (k if halves == 1 else (k + 1) // 2)


def test_halves_with_real_batches_completes(net):
    """No stub: real CPU forwards of each half. The parts need not equal the
    one-batch run's (batched numerics), but every game is played."""
    hist = Counter()
    with torch.no_grad():
        got = selfplay_gen.play_chunk_lockstep(net, CPU, range(6), 0, _cfg(sims=4), 4, hist,
                                               halves=2)
    assert got["stats"][0] + got["stats"][1] == 6 and max(hist) <= 2


@pytest.mark.skipif(not HAS_MPS, reason="no MPS")
def test_halves_on_mps_complete(net):
    model = net.to("mps")
    try:
        hist = Counter()
        with torch.no_grad():
            got = selfplay_gen.play_chunk_lockstep(model, torch.device("mps"), range(6), 0,
                                                   _cfg(sims=4), 4, hist, halves=2)
        assert got["stats"][0] + got["stats"][1] == 6 and max(hist) <= 2
    finally:
        net.to(CPU)


# 3. selfplay_gen --pipeline --------------------------------------------------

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


@pytest.mark.parametrize("pipeline, lockstep, device, resolved", [
    ("auto", "on", "mps", True),
    ("auto", "on", "cuda", True),
    ("auto", "on", "cpu", False),
    ("auto", "off", "mps", False),
    ("auto", "off", "cpu", False),
    ("on", "on", "cpu", True),
    ("on", "on", "mps", True),
    ("off", "on", "mps", False),
    ("off", "off", "cpu", False),
])
def test_pipeline_resolution(model_path, tmp_path, pipeline, lockstep, device, resolved):
    args = selfplay_gen.parse_args(_argv(model_path, tmp_path / "x", pipeline=pipeline,
                                         lockstep=lockstep, device=device))
    assert selfplay_gen.pipeline_resolved(args) is resolved


def test_pipeline_default_is_off(model_path, tmp_path):
    assert selfplay_gen.parse_args(_argv(model_path, tmp_path / "x")).pipeline == "off"


@pytest.mark.parametrize("lockstep", ["off", None])
def test_cli_pipeline_on_without_lockstep_refuses(model_path, tmp_path, capsys, lockstep):
    kw = {} if lockstep is None else {"lockstep": lockstep}
    out = tmp_path / "x"
    assert selfplay_gen.main(_argv(model_path, out, pipeline="on", **kw)) == 1
    assert "--pipeline on needs --lockstep on" in capsys.readouterr().err
    assert not out.exists()


def _capture(monkeypatch):
    """-> (cfgs each job got, halves each play_chunk_lockstep call got)."""
    cfgs, seen = [], []
    real_job, real_lock = selfplay_gen._run_job, selfplay_gen.play_chunk_lockstep

    def job(j):
        cfgs.append(dict(j[3]))
        return real_job(j)

    def lock(*a, halves=1, **kw):
        seen.append(halves)
        return real_lock(*a, halves=halves, **kw)

    monkeypatch.setattr(selfplay_gen, "_run_job", job)
    monkeypatch.setattr(selfplay_gen, "play_chunk_lockstep", lock)
    return cfgs, seen


@pytest.mark.parametrize("pipeline, lockstep, want, want_halves", [
    ("on", "on", True, [2, 2]),
    ("auto", "on", False, [1, 1]),    # cpu: auto resolves off
    ("off", "on", False, [1, 1]),
    ("auto", "off", False, []),       # sequential: no lockstep call
])
def test_cli_pipeline_reaches_the_job_and_meta(model_path, tmp_path, monkeypatch,
                                               pipeline, lockstep, want, want_halves):
    cfgs, halves = _capture(monkeypatch)
    out = tmp_path / "sp"
    argv = _argv(model_path, out, lockstep=lockstep, lockstep_games=3, pipeline=pipeline)
    assert selfplay_gen.main(argv) == 0  # real CPU forwards
    assert cfgs and all(c["pipeline"] is want for c in cfgs)
    assert halves == want_halves
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["pipeline"] == pipeline and meta["pipeline_resolved"] is want
    assert meta["games_kept"] + meta["capped"] == 4
    if lockstep == "on":
        assert all(1 <= int(b) <= (2 if want else 3) for b in meta["batch_hist"])
    assert selfplay_gen.main(argv) == 0  # resume: every part exists
    flipped = _argv(model_path, out, lockstep=lockstep, lockstep_games=3,
                    pipeline="off" if pipeline != "off" else "auto")
    assert selfplay_gen.main(flipped) == 1  # the literal is locked


def test_resume_into_a_run_from_before_pipeline_refuses(model_path, tmp_path):
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    meta = json.loads((out / "meta.json").read_text())
    del meta["args"]["pipeline"]
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "part_00001.npz").unlink()
    assert selfplay_gen.main(_argv(model_path, out)) == 1
    assert not (out / "part_00001.npz").exists()


def test_run_job_pipeline_key_absent_is_one_batch(net, monkeypatch, tmp_path):
    """A cfg without the key (older callers) plays one batch."""
    _, halves = _capture(monkeypatch)
    monkeypatch.setitem(selfplay_gen._W, "model", net)
    monkeypatch.setitem(selfplay_gen._W, "device", CPU)
    cfg = _cfg(sims=2, lockstep=True, lockstep_games=2)
    selfplay_gen._run_job((0, [0, 1], 0, cfg, str(tmp_path / "part.npz")))
    assert halves == [1]
    with np.load(tmp_path / "part.npz") as part:
        assert int(part["stats"][0] + part["stats"][1]) == 2
