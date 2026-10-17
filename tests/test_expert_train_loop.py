"""Tests for expert_train's continuous-loop flags (tasks/todo_continuous_loop.md §1.3, §4):
--sample-positions/--sample-seed, --exclude-parts, --holdout-dir, --export, and
the diag entry (M5). Synthetic recorder dirs from test_expert_train's writer;
CPU, random-init nets; never chess strength."""

import glob
import json
import os

import numpy as np
import pytest
import torch

from chess_engine import expert_train
from chess_engine.utils.fileio import sha256_file
from chess_engine.utils.moves import N_MOVES
from tests.test_expert_train import _write_dir, model_path, small_probe  # noqa: F401 (fixtures)

CPU = torch.device("cpu")


def _parts(d):
    return sorted(glob.glob(os.path.join(d, "part_*.npz")))


def _buffer(tmp_path):
    """Two recorder dirs (5 parts of 4 games each), the fixed holdout = dir a's
    part 0, the newest holdout = dir b's part 0; exclusion files for both."""
    a = _write_dir(tmp_path / "a", list(range(20)), plies=8, chunk=4, seed=1)
    b = _write_dir(tmp_path / "b", list(range(20)), plies=8, chunk=4, seed=2)
    fixed, newest = _parts(a)[:1], _parts(b)[:1]
    (tmp_path / "hold").mkdir()
    (tmp_path / "newest").mkdir()
    for d, ps in ((tmp_path / "hold", fixed), (tmp_path / "newest", newest)):
        for p in ps:
            os.symlink(p, d / os.path.basename(p))
    (tmp_path / "ex1.json").write_text(json.dumps(fixed))
    (tmp_path / "ex2.json").write_text(json.dumps(newest))
    return a, b


def _loop_args(model_path, tmp_path, a, b, out, *extra):
    return ["--model", model_path, "--data", a, b, "--out", str(out),
            "--exclude-parts", str(tmp_path / "ex1.json"), str(tmp_path / "ex2.json"),
            "--sample-positions", "100", "--sample-seed", "3",
            "--holdout-dir", str(tmp_path / "hold"), str(tmp_path / "newest"),
            "--batch", "32", "--device", "cpu", *extra]


# take_rows / load_sample ------------------------------------------------------------

def test_take_rows_matches_the_part_row_by_row(tmp_path):
    d = _write_dir(tmp_path / "sp", list(range(6)), plies=7, chunk=6)
    with np.load(_parts(d)[0]) as part:
        full = {k: part[k] for k in ("states", "z", "pi_off", "pi_idx", "pi_prob", "game")}
    rows = np.array([1, 4, 5, 20, 41], dtype=np.int64)
    got = expert_train.take_rows(full, rows)
    data = expert_train.assemble([(0, got)], [])
    for j, r in enumerate(rows):
        lo, hi = full["pi_off"][r], full["pi_off"][r + 1]
        T, M = expert_train.dense_targets(torch.tensor([j]), data.pi_off, data.pi_idx,
                                          data.pi_prob, CPU)
        idx = full["pi_idx"][lo:hi].astype(np.int64)
        assert set(M[0].nonzero().squeeze(1).tolist()) == set(idx.tolist())
        assert np.allclose(T[0, idx].numpy(), full["pi_prob"][lo:hi])
        assert torch.equal(data.states[j], torch.from_numpy(full["states"][r]))
        assert float(data.z[j]) == float(full["z"][r])
        assert data.game_key[j] == full["game"][r]
    assert not data.holdout.any()


def test_load_sample_never_draws_an_excluded_part(tmp_path):
    a, b = _buffer(tmp_path)
    excluded = expert_train.read_excluded([str(tmp_path / "ex1.json"), str(tmp_path / "ex2.json")])
    for seed in range(5):
        data, mix, candidates = expert_train.load_sample([a, b], excluded, 10_000, seed)
        # n > available: everything not excluded, nothing excluded (games 0-3 of each dir)
        assert len(data.z) == mix["n_sampled"] == mix["positions_available"]
        games_a = set(data.game_key[data.game_key < 2**32].tolist())
        games_b = {int(g - 2**32) for g in data.game_key[data.game_key >= 2**32]}
        assert games_a == set(range(4, 20)) and games_b == set(range(4, 20))
        assert not candidates & excluded
    assert [d["parts_excluded"] for d in mix["dirs"]] == [1, 1]
    assert sum(d["share_buffer"] for d in mix["dirs"]) == pytest.approx(1.0)


def test_load_sample_size_and_seed(tmp_path):
    a, b = _buffer(tmp_path)
    d1, m1, _ = expert_train.load_sample([a, b], set(), 50, 0)
    d2, _, _ = expert_train.load_sample([a, b], set(), 50, 0)
    d3, _, _ = expert_train.load_sample([a, b], set(), 50, 1)
    assert len(d1.z) == 50 and m1["n_sampled"] == 50
    assert torch.equal(d1.states, d2.states)
    assert not torch.equal(d1.states, d3.states)


# end to end -----------------------------------------------------------------------------

def test_sampled_run_export_final_and_extra_holdout(model_path, tmp_path, small_probe):
    a, b = _buffer(tmp_path)
    out = tmp_path / "gen" / "model.pth"
    rc = expert_train.main(_loop_args(model_path, tmp_path, a, b, out,
                                      "--epochs", "1", "--lr", "1e-3", "--export", "final"))
    assert rc == 0
    g = tmp_path / "gen"
    mix = json.loads((g / "sample_mix.json").read_text())
    assert mix["n_sampled"] == 100 and mix["seed"] == 3
    report = json.loads((g / "train.report.json").read_text())
    assert report["export"] == "final" and report["best_epoch"] == 1
    hold_n = len(np.load(_parts(a)[0])["z"])
    assert report["positions"] == {"train": 100, "holdout": hold_n}
    for row in report["epochs"]:
        assert set(row["extra_holdouts"]) == {"newest"}
    meta = json.loads((g / "model.meta.json").read_text())
    assert meta["sample"]["n_sampled"] == 100 and len(meta["holdout_dirs"]) == 2
    start, trained = (torch.load(p, weights_only=True) for p in (model_path, out))
    assert any(not torch.equal(start[k], trained[k]) for k in start)


def test_export_final_ignores_a_worse_holdout(model_path, tmp_path, small_probe, monkeypatch):
    """Every trained epoch scores worse than epoch 0: best would write the start
    weights back (the hidden gate); final writes the last epoch and runs them all."""
    a, b = _buffer(tmp_path)
    real = expert_train.evaluate
    calls = {"n": 0}

    def rigged(model, data, rows, *rest):
        row = real(model, data, rows, *rest)
        if data.sources and data.sources[0]["dir"].endswith("hold") and calls["n"] > 0:
            row["holdout_policy_ce"] += 100.0
        if data.sources and data.sources[0]["dir"].endswith("hold"):
            calls["n"] += 1
        return row

    monkeypatch.setattr(expert_train, "evaluate", rigged)
    for export, d in (("best", "x"), ("final", "y")):
        calls["n"] = 0
        out = tmp_path / d / "model.pth"
        assert expert_train.main(_loop_args(model_path, tmp_path, a, b, out, "--epochs", "3",
                                            "--patience", "1", "--lr", "1e-2",
                                            "--export", export)) == 0
    start = torch.load(model_path, weights_only=True)
    best = torch.load(tmp_path / "x" / "model.pth", weights_only=True)
    final = torch.load(tmp_path / "y" / "model.pth", weights_only=True)
    assert all(torch.equal(start[k], best[k]) for k in start)
    assert any(not torch.equal(start[k], final[k]) for k in start)
    rep_b = json.loads((tmp_path / "x" / "train.report.json").read_text())
    rep_f = json.loads((tmp_path / "y" / "train.report.json").read_text())
    assert rep_b["best_epoch"] == 0 and len(rep_b["epochs"]) == 2   # early stop
    assert rep_f["best_epoch"] == 3 and len(rep_f["epochs"]) == 4   # no early stop


def test_export_final_default_path_without_sampling(model_path, tmp_path, small_probe):
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    out = tmp_path / "m.pth"
    assert expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                              "--epochs", "2", "--batch", "32", "--holdout-frac", "0.2",
                              "--device", "cpu", "--export", "final"]) == 0
    rep = json.loads((tmp_path / "train.report.json").read_text())
    assert rep["best_epoch"] == 2 and not (tmp_path / "sample_mix.json").exists()


# refusals ---------------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["holdout_not_excluded", "exclude_without_sample",
                                  "holdout_without_sample", "sample_without_holdout",
                                  "sample_zero", "missing_exclude_file", "mix_exists",
                                  "holdout_twice", "empty_holdout_dir"])
def test_loop_flag_refusals(model_path, tmp_path, case):
    a, b = _buffer(tmp_path)
    out = tmp_path / "gen" / "model.pth"
    out.parent.mkdir()
    args = _loop_args(model_path, tmp_path, a, b, out, "--epochs", "1")

    def drop(flag, n):
        i = args.index(flag)
        del args[i:i + 1 + n]

    if case == "holdout_not_excluded":
        drop("--exclude-parts", 2)
        args += ["--exclude-parts", str(tmp_path / "ex1.json")]
    elif case == "exclude_without_sample":
        drop("--sample-positions", 1)
        drop("--holdout-dir", 2)
    elif case == "holdout_without_sample":
        drop("--sample-positions", 1)
        drop("--exclude-parts", 2)
    elif case == "sample_without_holdout":
        drop("--holdout-dir", 2)
    elif case == "sample_zero":
        args[args.index("--sample-positions") + 1] = "0"
    elif case == "missing_exclude_file":
        args[args.index("--exclude-parts") + 1] = str(tmp_path / "nope.json")
    elif case == "mix_exists":
        (tmp_path / "gen" / "sample_mix.json").write_text("{}")
    elif case == "holdout_twice":
        args[args.index("--holdout-dir") + 2] = str(tmp_path / "hold")
    elif case == "empty_holdout_dir":
        (tmp_path / "empty").mkdir()
        args[args.index("--holdout-dir") + 2] = str(tmp_path / "empty")
    assert expert_train.main(args) == 1
    assert not out.exists()


# diag (M5) ----------------------------------------------------------------------------------

def _diag_dir(tmp_path, model_path):
    d = _write_dir(tmp_path / "sp", list(range(12)), plies=9, chunk=4)
    meta = json.loads((tmp_path / "sp" / "meta.json").read_text())
    meta.update(model_sha256=sha256_file(model_path), capped=3, games_kept=12, W=7, D=3, L=2)
    (tmp_path / "sp" / "meta.json").write_text(json.dumps(meta))
    return d


def test_diag_writes_the_generator_prior_stats(model_path, tmp_path):
    d = _diag_dir(tmp_path, model_path)
    out = tmp_path / "m5.json"
    assert expert_train.main(["diag", "--model", model_path, "--data", d, "--n", "50",
                              "--seed", "1", "--out", str(out), "--device", "cpu"]) == 0
    res = json.loads(out.read_text())
    assert res["n"] == 50
    assert 0 <= res["pi_argmax_ne_prior_top1"] <= 1
    assert 0 < res["prior_entropy_mean"] < np.log(N_MOVES)
    assert (res["W"], res["D"], res["L"], res["mean_plies"]) == (7, 3, 2, 9)
    assert res["capped_share"] == pytest.approx(3 / 15)


def test_prior_stats_hand_values(tmp_path):
    """Uniform logits: entropy = mean log(#legal); argmax = the lowest legal flat
    index, which is where the synthetic pi puts 0.8, so no miss."""
    d = _write_dir(tmp_path / "sp", list(range(4)), plies=6, chunk=4)
    with np.load(_parts(d)[0]) as part:
        full = {k: part[k] for k in ("states", "z", "pi_off", "pi_idx", "pi_prob", "game")}
    data = expert_train.assemble(
        [(0, expert_train.take_rows(full, np.arange(len(full["z"]), dtype=np.int64)))], [])

    class Uniform(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(len(x), 73, 8, 8), torch.zeros(len(x), 1)

    res = expert_train.prior_stats(Uniform(), data, 7, CPU)
    n_legal = np.diff(full["pi_off"])
    assert res["prior_entropy_mean"] == pytest.approx(np.log(n_legal).mean(), rel=1e-5)
    assert res["pi_argmax_ne_prior_top1"] == 0.0


def test_diag_refuses_a_model_that_did_not_generate_the_data(model_path, tmp_path):
    d = _write_dir(tmp_path / "sp", list(range(4)), chunk=4)   # meta sha "synthetic"
    assert expert_train.main(["diag", "--model", model_path, "--data", d,
                              "--device", "cpu"]) == 1
