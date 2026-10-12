"""Tests for chess_engine/value_net_human.py (experiment HV).

HV's whole claim rests on things that are easy to get silently wrong, so they
are what these tests pin down:

  * the held-out month is genuinely held out (in the file list AND in the
    report), otherwise the headline R^2 is a training score;
  * the outcome labels keep createData's side-to-move sign, otherwise the net
    is trained to predict the loser and nothing downstream would notice;
  * the loss is MSE on tanh(v), not on the raw logit;
  * the eval slices spread across many games, because the game — not the
    position — is the independent unit the CI is computed over;
  * training writes nothing outside its own output directory: the supervised
    run's PGN cursor lives in runs/<run>/checkpoint and is still in use.
"""

import glob
import json
import os

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from chess_engine.model.model import ChessModel
from chess_engine.value_net_human import (
    EXPERIMENT,
    baseline_run_dir,
    baseline_trained_on,
    PositionStream,
    adjacent_months,
    assert_holdout_excluded,
    assert_out_dir_allowed,
    bootstrap_r2,
    build_eval_set,
    build_model,
    checkpoint_steps,
    default_eval_slices,
    evaluate,
    game_groups,
    load_any_geometry,
    param_counts,
    predict,
    r2_score,
    score,
    spread_indices,
    step_matched_checkpoint,
    write_svg,
    train,
    training_files,
)
import chess_engine.value_net_human as hv

WHITE_WIN = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
BLACK_WIN = ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]
TINY = dict(num_blocks=1, num_channels=4, value_channels=2, value_hidden=8)


def game_pgn(moves, result, time_control="600+0"):
    """A minimal but real PGN: python-chess must be able to replay it."""
    game = chess.pgn.Game()
    game.headers["Result"] = result
    game.headers["TimeControl"] = time_control
    node = game
    for uci in moves:
        node = node.add_variation(chess.Move.from_uci(uci))
    return str(game)


def write_pgn(path, games):
    """games: list of (moves, result, time_control)."""
    with open(path, "w") as fp:
        for moves, result, tc in games:
            fp.write(game_pgn(moves, result, tc) + "\n\n")
    return str(path)


def random_game(rng, plies=24):
    """A pseudo-random legal game, so no two fixture games share positions."""
    board = chess.Board()
    moves = []
    for _ in range(plies):
        legal = list(board.legal_moves)
        if not legal:
            break
        mv = legal[rng.integers(len(legal))]
        moves.append(mv.uci())
        board.push(mv)
    return moves


@pytest.fixture()
def varied_pgn(tmp_path):
    rng = np.random.default_rng(0)
    games = [(random_game(rng), "1-0" if i % 2 else "0-1", "600+0")
             for i in range(12)]
    return write_pgn(tmp_path / "varied.pgn", games)


@pytest.fixture()
def pgn(tmp_path):
    """Ten alternating decisive games, all at a 600s base clock."""
    games = [(WHITE_WIN if i % 2 == 0 else BLACK_WIN,
              "1-0" if i % 2 == 0 else "0-1", "600+0") for i in range(10)]
    return write_pgn(tmp_path / "games.pgn", games)


@pytest.fixture()
def mixed_pgn(tmp_path):
    """A blitz game the 300s filter must drop, then a rapid game it must keep."""
    return write_pgn(tmp_path / "mixed.pgn", [
        (WHITE_WIN, "1-0", "180+2"),
        (BLACK_WIN, "0-1", "600+0"),
    ])


class TestHoldoutMonth:
    def test_training_files_drops_the_held_out_month(self, tmp_path):
        for month in ("2020-07", "2025-05", "2025-06"):
            (tmp_path / f"lichess_elite_{month}.pgn").write_text("")
        files = training_files("2025-06", str(tmp_path))
        assert [os.path.basename(f) for f in files] == [
            "lichess_elite_2020-07.pgn", "lichess_elite_2025-05.pgn"]

    def test_missing_held_out_month_is_an_error_not_a_silent_no_op(self, tmp_path):
        (tmp_path / "lichess_elite_2020-07.pgn").write_text("")
        with pytest.raises(FileNotFoundError, match="2025-06"):
            training_files("2025-06", str(tmp_path))

    def test_leaked_month_in_an_explicit_file_list_is_rejected(self):
        assert_holdout_excluded(["data/training/lichess_elite_2024-01.pgn"], "2025-06")
        with pytest.raises(ValueError, match="held-out month"):
            assert_holdout_excluded(
                ["data/training/lichess_elite_2025-06.pgn"], "2025-06")

    def test_train_refuses_a_training_stream_containing_the_held_out_month(
            self, tmp_path, pgn):
        leak = str(tmp_path / "lichess_elite_2025-06.pgn")
        os.link(pgn, leak)
        with pytest.raises(ValueError, match="held-out month"):
            train(run_name="default", out_dir=str(tmp_path / "out"), steps=1,
                  batch=2, train_files=[leak], device="cpu", baseline_model=None,
                  eval_slices=[{"name": "s", "path": pgn}], eval_positions=4)

    def test_default_slices_name_the_held_out_month_and_the_300s_cut(self):
        names = [s["name"] for s in default_eval_slices("2025-06")]
        assert names == ["2020-06_all_tc", "2025-06_all_tc", "2025-06_tc300"]
        assert default_eval_slices("2025-06")[2]["min_tc_seconds"] == 300
        # The 2020-06 slice must skip past the standard supervised eval set.
        assert default_eval_slices("2025-06")[0]["skip_games"] >= 100

    def test_default_slices_follow_the_training_dir(self, tmp_path):
        """A custom corpus directory must not leave the eval slices pointing at
        the real data/training month."""
        slices = default_eval_slices("2025-06", str(tmp_path))
        assert slices[1]["path"] == str(tmp_path / "lichess_elite_2025-06.pgn")
        assert slices[2]["path"] == str(tmp_path / "lichess_elite_2025-06.pgn")

    def test_adjacent_months_wrap_the_year(self):
        assert adjacent_months("2025-06") == ["2025-05", "2025-07"]
        assert adjacent_months("2025-01") == ["2024-12", "2025-02"]
        assert adjacent_months("2025-12") == ["2025-11", "2026-01"]

    def test_report_lists_a_training_corpus_without_the_holdout(self, tmp_path, pgn):
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        os.link(pgn, corpus / "lichess_elite_2020-07.pgn")
        os.link(pgn, corpus / "lichess_elite_2025-06.pgn")
        report = train(run_name="default", out_dir=str(tmp_path / "out"), steps=1,
                       batch=4, eval_every=1, checkpoint_every=1,
                       eval_positions=8, positions_per_game=2, device="cpu",
                       training_dir=str(corpus), baseline_model=None,
                       resamples=0, log_every=1,
                       eval_slices=[{"name": "held", "min_tc_seconds": None,
                                     "path": str(corpus /
                                                 "lichess_elite_2025-06.pgn")}],
                       **TINY)
        assert report["train_files"] == ["lichess_elite_2020-07.pgn"]
        assert report["holdout_month"] == "2025-06"


class TestPositionStream:
    def test_batches_are_exactly_the_requested_size(self, pgn):
        stream = PositionStream([pgn])
        try:
            for _ in range(3):
                X, z = stream.get_batch(7)
                assert X.shape == (7, 21, 8, 8)
                assert z.shape == (7, 1)
                assert X.dtype == torch.float32 and z.dtype == torch.float32
        finally:
            stream.close()

    def test_labels_keep_createdata_side_to_move_sign(self, tmp_path):
        """White-to-move positions of a white win are +1, black-to-move -1."""
        path = write_pgn(tmp_path / "one.pgn", [(WHITE_WIN, "1-0", "600+0")])
        stream = PositionStream([path])
        try:
            _, z = stream.get_batch(len(WHITE_WIN))
        finally:
            stream.close()
        assert z.flatten().tolist() == [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]

    def test_time_control_filter_reaches_the_stream(self, mixed_pgn):
        """A 300s floor keeps only the rapid game, whose first mover loses."""
        stream = PositionStream([mixed_pgn], min_tc_seconds=300)
        try:
            _, z = stream.get_batch(len(BLACK_WIN))
        finally:
            stream.close()
        assert z.flatten().tolist() == [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]

    def test_reads_files_in_order_and_wraps_to_the_first(self, tmp_path, pgn):
        """One position more than a file holds forces the advance; three files
        prove ordering, and a fourth pass proves the wrap."""
        per_file = len(WHITE_WIN) * 10
        second = write_pgn(tmp_path / "second.pgn", [(BLACK_WIN, "0-1", "600+0")])
        third = write_pgn(tmp_path / "third.pgn", [(WHITE_WIN, "1-0", "600+0")])
        stream = PositionStream([pgn, second, third])
        try:
            stream.get_batch(per_file + 1)
            assert stream.current_file == second
            stream.get_batch(len(BLACK_WIN))
            assert stream.current_file == third
            stream.get_batch(len(WHITE_WIN))
            assert stream.current_file == pgn          # wrapped to index 0
            assert stream.files_exhausted == 3
            assert stream.files_seen == [os.path.basename(p)
                                         for p in (pgn, second, third)]
        finally:
            stream.close()

    def test_empty_refill_guard_names_the_filter(self, tmp_path):
        """A blitz-only file under a 300s floor must raise, not spin forever."""
        path = write_pgn(tmp_path / "blitz.pgn", [(WHITE_WIN, "1-0", "180+2")])
        stream = PositionStream([path], min_tc_seconds=300)
        try:
            with pytest.raises(RuntimeError, match="300s"):
                stream.get_batch(4)
        finally:
            stream.close()

    def test_can_start_at_a_later_file(self, tmp_path, pgn):
        """A continuation must read NEW months, not re-read the ones its
        predecessor already consumed."""
        second = write_pgn(tmp_path / "second.pgn", [(BLACK_WIN, "0-1", "600+0")])
        stream = PositionStream([pgn, second], start_file_index=1)
        try:
            assert stream.current_file == second
            assert stream.files_seen == [os.path.basename(second)]
        finally:
            stream.close()
        with pytest.raises(ValueError, match="start_file_index"):
            PositionStream([pgn, second], start_file_index=2)

    def test_writes_nothing_to_the_runs_directory(self, tmp_path, pgn, monkeypatch):
        """DataLoaderCluster would rewrite the supervised run's PGN cursor here."""
        monkeypatch.chdir(tmp_path)
        stream = PositionStream([pgn])
        try:
            stream.get_batch(len(WHITE_WIN) * 12)   # forces at least one EOF
        finally:
            stream.close()
        assert not os.path.exists(tmp_path / "runs")


class TestEvalSets:
    def test_positions_are_capped_per_game(self, pgn):
        """20,000 consecutive positions come from ~222 games; the cap is what
        makes the effective n the number the CI needs."""
        X, z, gid = build_eval_set(pgn, 20, positions_per_game=2)
        assert X.shape == (20, 21, 8, 8) and z.shape == (20, 1)
        assert len(np.unique(gid)) == 10            # 10 games, 2 positions each
        assert np.bincount(gid).tolist() == [2] * 10

    def test_spread_indices_never_takes_the_opening_or_the_final_ply(self):
        """Ply 0 is the same position in every game (a constant input no model
        can explain); ply n-1 is already decided. Both must be excluded."""
        for n in range(3, 300):
            for k in (1, 2, 3, 4, 8):
                idx = spread_indices(n, k)
                assert idx, (n, k)
                assert min(idx) >= 1, (n, k, idx)
                assert max(idx) <= n - 2, (n, k, idx)
                assert len(set(idx)) == len(idx), (n, k, idx)
                assert len(idx) <= k, (n, k, idx)

    def test_spread_indices_spreads_across_the_interior(self):
        idx = spread_indices(40, 4)
        assert idx == sorted(idx) and len(idx) == 4
        gaps = [b - a for a, b in zip(idx, idx[1:])]
        assert max(gaps) - min(gaps) <= 1        # evenly spaced
        assert spread_indices(5, 4) == [1, 2, 3]  # whole interior when short
        # No interior at all: the game contributes nothing, rather than
        # smuggling ply 0 back in through the short-game escape hatch.
        assert spread_indices(2, 4) == []
        assert spread_indices(1, 4) == []

    def test_games_too_short_to_have_an_interior_are_dropped(self, tmp_path):
        """0.08% of real games are 2 plies or fewer; admitting them would put
        copies of the shared starting position back into the slice."""
        path = write_pgn(tmp_path / "short.pgn", [
            (WHITE_WIN[:2], "1-0", "600+0"),        # 2 plies: no interior
            (WHITE_WIN, "1-0", "600+0")])
        X, z, gid = build_eval_set(path, 4, positions_per_game=4)
        assert gid.tolist() == [0] * 4              # only the longer game
        opening = torch.stack([torch.zeros_like(X[0])])  # shape probe only
        assert X.shape == (4, 21, 8, 8) and opening.shape[1:] == X.shape[1:]

    def test_no_eval_position_is_shared_across_games(self, tmp_path):
        """The bug this catches: ply 0 is byte-identical in every game, so a
        quarter of the slice was one constant input carrying no information.
        The fixture includes a 2-ply game, the one path that could reinstate
        it."""
        rng = np.random.default_rng(0)
        games = [(random_game(rng), "1-0" if i % 2 else "0-1", "600+0")
                 for i in range(12)]
        games.insert(3, (WHITE_WIN[:2], "1-0", "600+0"))
        varied_pgn = write_pgn(tmp_path / "varied_short.pgn", games)
        X, _, gid = build_eval_set(varied_pgn, 24, positions_per_game=2)
        digests = [hash(X[i].numpy().tobytes()) for i in range(len(X))]
        assert len(set(digests)) == len(digests)

    def test_skip_games_moves_past_the_first_games(self, tmp_path):
        path = write_pgn(tmp_path / "skip.pgn", [
            (WHITE_WIN, "1-0", "600+0"), (BLACK_WIN, "0-1", "600+0")])
        # A 6-ply game has 4 interior plies, the first of which is black to
        # move: -1 in a white win, +1 in a black win.
        _, first, _ = build_eval_set(path, 4, positions_per_game=4)
        _, later, _ = build_eval_set(path, 4, skip_games=1, positions_per_game=4)
        assert first.flatten().tolist() == [-1.0, 1.0, -1.0, 1.0]
        assert later.flatten().tolist() == [1.0, -1.0, 1.0, -1.0]

    def test_filter_selects_the_rapid_game_only(self, mixed_pgn):
        X, z, gid = build_eval_set(mixed_pgn, 4, min_tc_seconds=300,
                                   positions_per_game=4)
        assert X.shape == (4, 21, 8, 8)
        assert z.flatten()[0].item() == 1.0         # black win, black to move
        assert gid.tolist() == [0] * 4              # one game survived the filter

    def test_short_file_fails_instead_of_wrapping(self, pgn):
        with pytest.raises(ValueError, match="requested positions"):
            build_eval_set(pgn, 10_000)

    def test_too_few_games_to_skip_is_an_error(self, pgn):
        with pytest.raises(ValueError, match="fewer than"):
            build_eval_set(pgn, 4, skip_games=500)


class TestMetrics:
    def test_r2_is_one_for_perfect_and_zero_for_the_mean_predictor(self):
        target = torch.tensor([[1.0], [-1.0], [0.0], [1.0]])
        assert r2_score(target.clone(), target) == pytest.approx(1.0)
        mean = torch.full_like(target, float(target.mean()))
        assert r2_score(mean, target) == pytest.approx(0.0)

    def test_r2_matches_the_closed_form_on_a_hand_worked_case(self):
        target = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
        pred = torch.tensor([[0.5], [-0.5], [0.5], [-0.5]])
        # SSE = 4 * 0.25 = 1; SST = 4 * 1 = 4; R^2 = 1 - 1/4
        assert r2_score(pred, target) == pytest.approx(0.75)

    def test_r2_refuses_mismatched_shapes(self):
        """(n,) against (n,1) broadcasts to (n,n) and returns a plausible-
        looking number that is not an R^2."""
        with pytest.raises(ValueError, match="shape mismatch"):
            r2_score(torch.zeros(4), torch.zeros(4, 1))

    def test_r2_is_negative_for_a_sign_flipped_predictor(self):
        """The failure mode a wrong label convention would produce."""
        target = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
        assert r2_score(-target, target) < 0

    def test_degenerate_slice_raises_rather_than_dividing_by_zero(self):
        ones = torch.ones(4, 1)
        with pytest.raises(ValueError, match="degenerate"):
            r2_score(ones, ones)

    def test_game_groups_partition_every_position_exactly_once(self):
        gid = np.array([0, 0, 0, 1, 1, 2])
        groups = game_groups(gid)
        assert [g.tolist() for g in groups] == [[0, 1, 2], [3, 4], [5]]

    def test_bootstrap_ci_brackets_the_point_estimate(self):
        rng = np.random.default_rng(0)
        gid = np.repeat(np.arange(60), 4)
        target = np.repeat(rng.choice([-1.0, 1.0], 60), 4)
        pred = 0.6 * target + rng.normal(0, 0.3, target.shape)
        groups = game_groups(gid)
        out = bootstrap_r2(pred, target, groups, resamples=200)
        point = 1 - ((pred - target) ** 2).sum() / ((target - target.mean()) ** 2).sum()
        lo, hi = out["r2_ci"]
        assert lo < point < hi
        assert out["r2_bootstrap_sd"] > 0

    def test_paired_delta_is_narrower_than_differencing_two_intervals(self):
        """Pairing is the point: both models are scored on the SAME resampled
        games, so the shared game-to-game variation cancels. An unpaired delta
        would be roughly as wide as the two intervals combined."""
        rng = np.random.default_rng(1)
        gid = np.repeat(np.arange(80), 4)
        target = np.repeat(rng.choice([-1.0, 1.0], 80), 4)
        pred = 0.6 * target + rng.normal(0, 0.4, target.shape)
        baseline = 0.9 * pred                     # strictly worse, same shape
        groups = game_groups(gid)
        out = bootstrap_r2(pred, target, groups, baseline=baseline, resamples=300)
        paired = out["delta_ci"][1] - out["delta_ci"][0]
        naive = 2 * (out["r2_ci"][1] - out["r2_ci"][0])
        assert paired < naive / 2
        assert out["delta_ci"][0] > 0             # the better model wins

    def test_bootstrap_resamples_games_not_positions(self):
        """All positions of a game are identical here, so a game-clustered
        bootstrap over 30 games must be far wider than one over 120 rows."""
        rng = np.random.default_rng(2)
        gid = np.repeat(np.arange(30), 4)
        target = np.repeat(rng.choice([-1.0, 1.0], 30), 4)
        pred = 0.5 * target
        clustered = bootstrap_r2(pred, target, game_groups(gid), resamples=300)
        by_row = bootstrap_r2(pred, target,
                              [np.array([i]) for i in range(len(target))],
                              resamples=300)
        assert clustered["r2_bootstrap_sd"] > 2 * by_row["r2_bootstrap_sd"]

    def test_bootstrap_records_how_many_resamples_counted(self):
        gid = np.repeat(np.arange(10), 2)
        target = np.repeat(np.array([1.0, -1.0] * 5), 2)
        out = bootstrap_r2(0.5 * target, target, game_groups(gid), resamples=50)
        assert out["resamples_used"] <= 50 and out["resamples_used"] > 0

    def test_game_groups_handle_gaps_and_emptiness(self):
        assert [g.tolist() for g in game_groups(np.array([0, 0, 2, 2]))] == \
            [[0, 1], [2, 3]]                      # no empty cluster for id 1
        assert game_groups(np.array([], dtype=int)) == []

    def test_evaluate_restores_the_models_training_mode(self, pgn):
        model = build_model(**TINY)
        X, z, gid = build_eval_set(pgn, 12, positions_per_game=2)
        model.train()
        out = evaluate(model, X, z, torch.device("cpu"), gid, batch=5, resamples=50)
        assert model.training
        assert out["n"] == 12 and out["n_games"] == 6
        assert "n_games" in evaluate(model, X, z, torch.device("cpu"), gid,
                                     resamples=0)
        assert out["pred_std"] > 0                  # not a constant predictor
        assert len(out["r2_ci"]) == 2

    def test_evaluate_reports_a_signed_delta_against_the_baseline(self, pgn):
        """A baseline that is right beats an untrained net: the delta must be
        negative, not merely arithmetically consistent."""
        model = build_model(**TINY)
        X, z, gid = build_eval_set(pgn, 12, positions_per_game=2)
        perfect = z.clone()                       # a baseline that cannot lose
        out = evaluate(model, X, z, torch.device("cpu"), gid, perfect,
                       resamples=50)
        assert out["baseline_r2"] == pytest.approx(1.0)
        assert out["delta_r2"] < 0
        assert out["delta_ci"][1] < 0             # and resolvably so

    def test_evaluate_prefers_the_baseline_r2_it_is_handed(self, pgn):
        """One cached value at startup, not twenty recomputations that can
        drift apart."""
        model = build_model(**TINY)
        X, z, gid = build_eval_set(pgn, 12, positions_per_game=2)
        base = torch.zeros_like(z)
        out = evaluate(model, X, z, torch.device("cpu"), gid, base,
                       resamples=0, baseline_r2=-0.5)
        assert out["baseline_r2"] == -0.5
        assert out["delta_r2"] == pytest.approx(out["r2"] + 0.5, abs=1e-4)


class TestBaselineProvenance:
    """The report field that carries "the baseline had already trained on the
    held-out month" into the artifact. It must read the log of the run that
    produced the checkpoint, never the run HV happens to be tagged with."""

    def _run_tree(self, tmp_path, run, line):
        d = tmp_path / "runs" / run
        (d / "checkpoint" / "saved_models").mkdir(parents=True)
        (d / "log_training.txt").write_text(line)
        ckpt = d / "checkpoint" / "saved_models" / "model_225000.pth"
        ckpt.write_text("")
        return str(ckpt)

    def test_run_dir_is_derived_from_the_checkpoint_path(self, tmp_path):
        ckpt = self._run_tree(tmp_path, "10m", "")
        assert baseline_run_dir(ckpt) == str(tmp_path / "runs" / "10m")
        assert baseline_run_dir("/somewhere/else/model.pth") is None

    def test_reads_the_log_of_the_checkpoints_own_run(self, tmp_path):
        seen = self._run_tree(tmp_path, "10m",
                              "reached end of data/training/lichess_elite_2025-06.pgn\n")
        unseen = self._run_tree(tmp_path, "default",
                                "reached end of data/training/lichess_elite_2020-08.pgn\n")
        # Same holdout, same call, different checkpoints -> different answers.
        assert baseline_trained_on("2025-06", seen) is True
        assert baseline_trained_on("2025-06", unseen) is False

    def test_missing_log_is_unknown_not_false(self, tmp_path):
        d = tmp_path / "runs" / "10m" / "checkpoint" / "saved_models"
        d.mkdir(parents=True)
        (d / "model_1.pth").write_text("")
        assert baseline_trained_on("2025-06", str(d / "model_1.pth")) is None

    def test_the_real_reference_checkpoint_saw_the_held_out_month(self):
        """Regression guard on the round-1 finding itself: runs/10m looped the
        whole corpus before step 225,000, so its 2025-06 score is in-training."""
        ckpt = "runs/10m/checkpoint/saved_models/model_225000.pth"
        if not os.path.exists(ckpt):
            pytest.skip("reference checkpoint not present")
        assert baseline_trained_on("2025-06", ckpt) is True


class TestStepMatchedControl:
    """The plan's question is whether the SHARED TRUNK limits the value head.
    Comparing HV against the run's best checkpoint (45x more data at HV's step
    5,000, 4.5x by step 50,000) answers a different
    question; the control is the same run at the same step."""

    def test_finds_the_twin_checkpoint_beside_the_baseline(self, tmp_path):
        saved = tmp_path / "runs" / "10m" / "checkpoint" / "saved_models"
        saved.mkdir(parents=True)
        (saved / "model_225000.pth").write_text("")
        (saved / "model_10000.pth").write_text("")
        d = str(saved)
        assert step_matched_checkpoint(d, 10000, 1280) == str(saved / "model_10000.pth")
        assert step_matched_checkpoint(d, 12345, 1280) is None
        assert step_matched_checkpoint(None, 10000, 1280) is None
        with pytest.raises(TypeError):        # batch is required, not defaulted
            step_matched_checkpoint(d, 10000)

    def test_control_survives_disabling_the_best_available_baseline(
            self, tmp_path, pgn):
        """They answer different questions, so --baseline-model "" must not
        silently take the equal-compute control with it."""
        saved = tmp_path / "saved_models"
        saved.mkdir()
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ck"), **TINY)
        os.link(str(tmp_path / "ck" / "hv_b1c4_2.pth"), saved / "model_2.pth")
        # batch must equal the supervised run's for the pairing to mean
        # "equal compute"; the guard drops the control otherwise.
        report = _smoke(tmp_path, pgn, baseline_model=None, batch=1280,
                        step_matched_dir=str(saved), **TINY)
        sl = report["eval_history"][-1]["slices"]["slice_a"]
        assert report["baseline"]["path"] is None      # no best-available
        assert "delta_vs_step_matched" in sl           # control still there
        assert report["step_matched_dir"] == str(saved)

    def test_chart_keeps_the_decision_panel_without_a_best_available_baseline(
            self, tmp_path, pgn):
        """The control is the more important comparison; gating the panel on
        the other one made it vanish in exactly the configuration that
        decoupling them was built to enable."""
        saved = tmp_path / "saved_models"
        saved.mkdir()
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ck"), **TINY)
        os.link(str(tmp_path / "ck" / "hv_b1c4_2.pth"), saved / "model_2.pth")
        report = _smoke(tmp_path, pgn, baseline_model=None, batch=1280,
                        step_matched_dir=str(saved),
                        eval_slices=[{"name": "2025-06_tc300", "path": pgn,
                                      "min_tc_seconds": None, "skip_games": 0}],
                        **TINY)
        text = open(write_svg(report, str(tmp_path / "c.svg"))).read()
        assert "The decision:" in text          # the panel is drawn
        assert "#2e8b57" in text                # the equal-compute series
        assert "vs best available" not in text  # and only that one

    def test_evaluate_reports_both_comparisons_independently(self, pgn):
        model = build_model(**TINY)
        X, z, gid = build_eval_set(pgn, 12, positions_per_game=2)
        out = evaluate(model, X, z, torch.device("cpu"), gid,
                       baseline_pred=z.clone(),          # unbeatable
                       step_matched_pred=torch.zeros_like(z),  # trivial
                       resamples=50)
        assert out["baseline_r2"] == pytest.approx(1.0)
        assert out["delta_r2"] < 0                       # loses to the best
        assert out["delta_vs_step_matched"] > out["delta_r2"]
        assert len(out["delta_vs_step_matched_ci"]) == 2

    def test_score_refuses_the_directories_train_refuses(self, tmp_path, pgn):
        """A second entry point that writes files is not exempt from the
        guards written for exactly that risk."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ckpts"), **TINY)
        ckpt = str(tmp_path / "ckpts" / "hv_b1c4_2.pth")
        for bad, match in ((tmp_path / "checkpoint" / "saved_models" / "r.report.json",
                            "saved_models"),
                           (tmp_path / "runs" / "10m" / "value_net" / "r.report.json",
                            "value_net")):
            with pytest.raises(ValueError, match=match):
                score([ckpt], run_name="default", out_path=str(bad),
                      device="cpu", baseline_model=None, resamples=0,
                      eval_positions=4, positions_per_game=2,
                      eval_slices=[{"name": "s", "path": pgn}])

    def test_score_rejects_a_checkpoint_with_no_step_in_its_name(self, tmp_path, pgn):
        """Step 0 would plot at the origin and silently lose its twin."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ckpts"), **TINY)
        odd = str(tmp_path / "ckpts" / "checkpoint.pth")
        os.link(str(tmp_path / "ckpts" / "hv_b1c4_2.pth"), odd)
        with pytest.raises(ValueError, match="cannot read a step"):
            score([odd], run_name="default", out_path=str(tmp_path / "r.report.json"),
                  device="cpu", baseline_model=None,
                  eval_slices=[{"name": "s", "path": pgn}])

    def test_equal_compute_control_refuses_a_mismatched_batch(self, tmp_path):
        """Step N of a --batch 640 run has seen half the positions step N of
        the supervised run has; pairing them would mislabel the control."""
        saved = tmp_path / "runs" / "10m" / "checkpoint" / "saved_models"
        saved.mkdir(parents=True)
        for name in ("model_225000.pth", "model_10000.pth"):
            (saved / name).write_text("")
        d = str(saved)
        assert step_matched_checkpoint(d, 10000, batch=1280) is not None
        assert step_matched_checkpoint(d, 10000, batch=640) is None

    def test_both_deltas_agree_when_the_comparators_are_identical(self, pgn):
        """They are the same quantity by construction; rounding one of them
        from an already-rounded R² made them differ by 1e-4."""
        model = build_model(**TINY)
        X, z, gid = build_eval_set(pgn, 12, positions_per_game=2)
        same = torch.full_like(z, 0.25)
        out = evaluate(model, X, z, torch.device("cpu"), gid,
                       baseline_pred=same, step_matched_pred=same.clone(),
                       resamples=0)
        assert out["baseline_r2"] == out["step_matched_r2"]
        assert out["delta_r2"] == out["delta_vs_step_matched"]

    def test_score_mode_rescores_checkpoints_without_training(self, tmp_path, pgn):
        """A run holds its module for hours, so an eval fix cannot reach the
        artifacts it already wrote. --score re-derives them."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ckpts"), **TINY)
        ckpt = str(tmp_path / "ckpts" / "hv_b1c4_2.pth")
        before = os.stat(ckpt).st_mtime_ns
        out = str(tmp_path / "rescore.report.json")
        report = score([ckpt], run_name="default", out_path=out, device="cpu",
                       eval_positions=6, positions_per_game=2, resamples=25,
                       baseline_model=None,
                       eval_slices=[{"name": "2025-06_tc300", "path": pgn,
                                     "min_tc_seconds": None, "skip_games": 0}])
        assert report["mode"] == "score"
        assert report["eval_history"][0]["step"] == 2
        assert report["geometry"]["num_channels"] == 4
        assert os.path.exists(out) and os.path.exists(
            str(tmp_path / "rescore.svg"))
        assert os.stat(ckpt).st_mtime_ns == before      # trains nothing
        assert report["eval_history"][0]["checkpoint_sha256"]
        assert report["scorer_sha256"]

    def test_score_does_not_fall_through_to_training(self, tmp_path, pgn,
                                                     monkeypatch):
        """The single most destructive thing this entry point could do."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ckpts"), **TINY)

        def explode(*a, **k):
            raise AssertionError("score() must never call train()")

        monkeypatch.setattr(hv, "train", explode)
        score([str(tmp_path / "ckpts" / "hv_b1c4_2.pth")], run_name="default",
              out_path=str(tmp_path / "r.report.json"), device="cpu",
              eval_positions=4, positions_per_game=2, resamples=0,
              baseline_model=None,
              eval_slices=[{"name": "s", "path": pgn}])


class TestGeometry:
    def test_default_geometry_matches_the_plans_budget(self):
        total, value_path, policy = param_counts(build_model())
        assert value_path == 128_089        # 62,016 trunk + 66,073 value head
        assert policy == 11_721             # dead weight, carried not trained
        assert total == value_path + policy
        assert value_path < 383_830         # smaller than the policy net

    def test_checkpoint_steps_always_include_the_final_step(self):
        assert checkpoint_steps(50_000, 5_000)[-1] == 50_000
        assert checkpoint_steps(7, 5) == [5, 7]

    def test_checkpoint_steps_rejects_nonsense_by_name(self):
        with pytest.raises(ValueError, match="--steps"):
            checkpoint_steps(0, 5)
        for bad in (0, -1):
            with pytest.raises(ValueError, match="--checkpoint-every"):
                checkpoint_steps(10, bad)

    def test_self_play_value_directories_are_refused(self, tmp_path):
        assert_out_dir_allowed(str(tmp_path / "value_net_hv"))
        for reserved in ("value_net", "value_finetune"):
            with pytest.raises(ValueError, match=reserved):
                assert_out_dir_allowed(str(tmp_path / "runs" / "10m" / reserved))


def _smoke(tmp_path, pgn, **kwargs):
    opts = dict(run_name="default", out_dir=str(tmp_path / "out"), steps=2,
                batch=4, eval_every=1, checkpoint_every=2, eval_positions=6,
                positions_per_game=2, device="cpu", seed=0, log_every=1,
                train_files=[pgn], baseline_model=None, resamples=50,
                eval_slices=[{"name": "slice_a", "path": pgn,
                              "min_tc_seconds": None, "skip_games": 0}])
    opts.update(kwargs)
    return train(**opts)


class TestTrainSmoke:
    def test_writes_a_tagged_checkpoint_and_report(self, tmp_path, pgn):
        report = _smoke(tmp_path, pgn, **TINY)
        assert (tmp_path / "out" / "hv_b1c4_2.pth").exists()
        saved = json.loads((tmp_path / "out" / "hv_b1c4_2.report.json").read_text())
        assert saved == report
        assert saved["experiment"] == EXPERIMENT == "HV"
        assert saved["geometry"] == {"num_blocks": 1, "num_channels": 4,
                                     "value_channels": 2, "value_hidden": 8}
        assert saved["init"] == "random"
        assert saved["holdout_month"] == "2025-06"
        assert saved["target_slice"] == "2025-06_tc300"
        # This smoke run scored a custom slice, so it makes no claim on the
        # historical figure and states so rather than implying one.
        assert saved["target_slice_scored"] is False
        assert saved["headline"] is None
        assert saved["historical_target_r2"] == 0.257
        assert len(saved["eval_history"]) == 2
        assert saved["eval_history"][-1]["step"] == 2
        assert "slice_a" in saved["eval_history"][-1]["slices"]
        assert saved["positions_seen"] == 8

    def test_no_temporary_files_survive_the_save(self, tmp_path, pgn):
        _smoke(tmp_path, pgn, **TINY)
        assert glob.glob(str(tmp_path / "out" / "*.tmp")) == []

    def test_checkpoint_round_trips_at_hv_geometry(self, tmp_path, pgn):
        """The arena loader infers geometry from the state_dict; it must fit."""
        _smoke(tmp_path, pgn, **TINY)
        path = str(tmp_path / "out" / "hv_b1c4_2.pth")
        model = load_any_geometry(path, torch.device("cpu"))
        assert (model.num_blocks, model.num_channels) == (1, 4)
        sd = torch.load(path, weights_only=True)
        ChessModel(verbose=False, num_channels=4, num_blocks=1,
                   value_channels=2, value_hidden=8).load_state_dict(sd)

    def test_refuses_to_overwrite_before_spending_the_compute(self, tmp_path, pgn):
        _smoke(tmp_path, pgn, **TINY)
        mtime = (tmp_path / "out" / "hv_b1c4_2.pth").stat().st_mtime_ns
        with pytest.raises(FileExistsError):
            _smoke(tmp_path, pgn, **TINY)
        assert (tmp_path / "out" / "hv_b1c4_2.pth").stat().st_mtime_ns == mtime
        _smoke(tmp_path, pgn, overwrite=True, **TINY)
        assert (tmp_path / "out" / "hv_b1c4_2.pth").stat().st_mtime_ns != mtime

    def test_collision_is_detected_before_any_data_is_read(self, tmp_path, pgn):
        """An unreadable training file must not be reached: the collision check
        is a pre-flight, so the error is FileExistsError, not FileNotFoundError."""
        _smoke(tmp_path, pgn, **TINY)
        with pytest.raises(FileExistsError):
            _smoke(tmp_path, pgn, train_files=["/nonexistent.pgn"], **TINY)

    def test_refuses_to_write_into_saved_models(self, tmp_path, pgn):
        with pytest.raises(ValueError, match="saved_models"):
            _smoke(tmp_path, pgn, out_dir=str(tmp_path / "checkpoint" / "saved_models"))

    def test_training_touches_no_run_directory(self, tmp_path, pgn, monkeypatch):
        """Including the baseline branch, which joins runs/<run>/ paths."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ref"), **TINY)
        ref = str(tmp_path / "ref" / "hv_b1c4_2.pth")
        monkeypatch.chdir(tmp_path)
        _smoke(tmp_path, pgn, baseline_model=ref, **TINY)
        assert not os.path.exists(tmp_path / "runs")

    def test_emits_a_chart_beside_the_checkpoint(self, tmp_path, pgn):
        """The plan asks for R^2 plotted against step; the run must produce it
        without a plotting library, which the chess env does not have."""
        _smoke(tmp_path, pgn, **TINY)
        svg = tmp_path / "out" / "hv_b1c4_2.svg"
        assert svg.exists()
        text = svg.read_text()
        assert text.startswith("<svg") and text.rstrip().endswith("</svg>")
        assert "held-out R" in text and "slice_a" in text

    def test_chart_survives_a_single_eval_point(self, tmp_path, pgn):
        report = _smoke(tmp_path, pgn, steps=1, eval_every=1, checkpoint_every=1,
                        **TINY)
        path = write_svg(report, str(tmp_path / "one.svg"))
        text = open(path).read()
        # One eval means one x tick, not a duplicated label and a phantom step.
        assert text.count('>1<') <= 1
        assert "polyline" not in text          # a 1-point line draws nothing
        assert write_svg({**report, "eval_history": []},
                         str(tmp_path / "none.svg")) is None

    def test_chart_refuses_to_claim_significance_without_a_bootstrap(
            self, tmp_path, pgn):
        """With --bootstrap-resamples 0 there is no interval; the chart must
        say so rather than duplicating the point estimate into a CI."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ref"), **TINY)
        report = _smoke(tmp_path, pgn, resamples=0,
                        baseline_model=str(tmp_path / "ref" / "hv_b1c4_2.pth"),
                        **TINY)
        text = open(write_svg(report, str(tmp_path / "nb.svg"))).read()
        assert "bootstrap disabled" in text
        assert "excludes 0" not in text and "CI [" not in text
        assert "polygon" not in text           # no band without an interval

    def test_chart_draws_and_labels_the_zero_reference(self, tmp_path, pgn):
        """The delta panel's caption points at a red zero line, so the line
        must exist even when every delta sits on one side of it."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ref"), **TINY)
        report = _smoke(tmp_path, pgn,
                        baseline_model=str(tmp_path / "ref" / "hv_b1c4_2.pth"),
                        eval_slices=[{"name": "2025-06_tc300", "path": pgn,
                                      "min_tc_seconds": None, "skip_games": 0}],
                        **TINY)
        # Force the case that hid the line: every delta on one side of zero.
        for h in report["eval_history"]:
            s = h["slices"]["2025-06_tc300"]
            s["delta_r2"], s["delta_ci"] = -0.09, [-0.10, -0.08]
        text = open(write_svg(report, str(tmp_path / "z.svg"))).read()
        assert text.count('stroke="#c0392b"') >= 1
        assert "0 = HV ties the checkpoint it is compared against" in text
        assert "R² = 0: explains nothing beyond the slice mean" in text

    def test_loss_is_mse_on_tanh_not_on_the_raw_logit(self, tmp_path, pgn,
                                                      monkeypatch):
        """A net whose value bias is 50 predicts tanh(50) = 1, so MSE <= 4. On
        raw logits the same net scores ~2,500 — which is what training without
        apply_tanh would report."""
        def biased(*args, **kwargs):
            model = build_model(*args, **kwargs)
            with torch.no_grad():
                model.fc_value2.bias.fill_(50.0)
            return model
        monkeypatch.setattr(hv, "build_model", biased)
        report = _smoke(tmp_path, pgn, steps=1, checkpoint_every=1, **TINY)
        assert report["eval_history"][0]["train_mse"] < 5.0
        assert report["loss"] == "MSE on tanh(v) vs z"

    def test_scores_a_baseline_checkpoint_on_the_same_tensors(self, tmp_path, pgn):
        """The comparison is a measured baseline, not the plan's constant, and
        it round-trips a checkpoint of a DIFFERENT geometry."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "ref"), **TINY)
        ref = str(tmp_path / "ref" / "hv_b1c4_2.pth")
        report = _smoke(tmp_path, pgn, baseline_model=ref, num_blocks=2,
                        num_channels=8, value_channels=2, value_hidden=8)
        assert report["baseline"]["path"] == os.path.abspath(ref)
        assert "slice_a" in report["baseline"]["r2"]
        assert report["baseline"]["trained_on_holdout_month"] is None
        assert report["historical_target_r2"] == 0.257   # recorded once, at top
        slice_a = report["eval_history"][-1]["slices"]["slice_a"]
        # All three are rounded to 4 dp on their own and delta_r2 is taken
        # before rounding, so the identity holds to 3 half-units of 1e-4 (CI
        # Linux saw -0.1767 vs -0.1819 - -0.0051 = -0.1768).
        assert slice_a["delta_r2"] == pytest.approx(
            slice_a["r2"] - slice_a["baseline_r2"], abs=1.5e-4 + 1e-9)

    def test_missing_baseline_degrades_to_no_comparison(self, tmp_path, pgn):
        report = _smoke(tmp_path, pgn, baseline_model=str(tmp_path / "nope.pth"),
                        **TINY)
        assert report["baseline"]["path"] is None
        assert "delta_r2" not in report["eval_history"][-1]["slices"]["slice_a"]

    def test_headline_prefers_the_latest_step_over_the_best(self, tmp_path, pgn):
        """Best-of-N on one fixed slice is selection on the test set; the
        headline must be the final checkpoint and the max must be labelled."""
        report = _smoke(tmp_path, pgn, steps=4, eval_every=1, checkpoint_every=4,
                        eval_slices=[{"name": "2025-06_tc300", "path": pgn,
                                      "min_tc_seconds": None, "skip_games": 0}],
                        **TINY)
        head = report["headline"]
        assert head["latest_step"] == 4
        assert head["latest_r2"] == report["eval_history"][-1]["slices"][
            "2025-06_tc300"]["r2"]
        best = max(h["slices"]["2025-06_tc300"]["r2"]
                   for h in report["eval_history"])
        assert head["best_r2_selection_biased"] == best
        assert "selection_biased" in json.dumps(head)

    def test_headline_carries_a_window_not_only_the_last_checkpoint(
            self, tmp_path, pgn):
        """A single checkpoint's bootstrap CI answers "if I had drawn other
        games", not "where is this net"; checkpoint scatter is several times
        larger, so the artifact must carry the window."""
        report = _smoke(tmp_path, pgn, steps=4, eval_every=1, checkpoint_every=4,
                        eval_slices=[{"name": "2025-06_tc300", "path": pgn,
                                      "min_tc_seconds": None, "skip_games": 0}],
                        **TINY)
        head = report["headline"]
        # Fixed key names, count in its own field: a dynamic last{n}_ spelling
        # cannot be looked up by a script that consumes the report.
        assert head["late_window_max"] == 4
        assert head["late_window_r2_n"] == 4
        assert head["late_window_r2_mean"] == pytest.approx(
            sum(h["slices"]["2025-06_tc300"]["r2"]
                for h in report["eval_history"][-4:]) / 4, abs=1e-4)
        assert head["late_window_r2_sd"] >= 0

    def test_report_records_the_comparators_calibration(self, pgn):
        """A badly-centred comparator depresses its own R² and inflates the
        delta; the report has to make that visible."""
        model = build_model(**TINY)
        X, z, gid = build_eval_set(pgn, 12, positions_per_game=2)
        out = evaluate(model, X, z, torch.device("cpu"), gid,
                       baseline_pred=torch.full_like(z, 0.4),
                       step_matched_pred=torch.full_like(z, -0.3), resamples=0)
        assert out["baseline_pred_mean"] == pytest.approx(0.4)
        assert out["step_matched_pred_mean"] == pytest.approx(-0.3)

    def test_continuation_numbers_steps_cumulatively_and_says_what_restarted(
            self, tmp_path, pgn):
        """--init-from continues from a checkpoint's WEIGHTS. Step numbering
        must be cumulative (the equal-compute twin is looked up by it) and the
        report must admit that the optimizer state did not carry over."""
        _smoke(tmp_path, pgn, out_dir=str(tmp_path / "first"), **TINY)
        first = str(tmp_path / "first" / "hv_b1c4_2.pth")
        report = _smoke(tmp_path, pgn, out_dir=str(tmp_path / "cont"),
                        init_from=first, step_offset=2, **TINY)
        assert (tmp_path / "cont" / "hv_b1c4_4.pth").exists()   # 2 + 2
        assert report["step"] == 4 and report["steps_planned"] == 4
        assert report["init_from"] == first
        assert report["step_offset"] == 2
        assert report["optimizer_state_restarted"] is True
        assert report["eval_history"][-1]["step"] == 4

    def test_continuation_actually_loads_the_weights(self, tmp_path, pgn):
        """Not a fresh net wearing the old step numbers: the continuation's
        first eval must match its source, not a random init."""
        src = _smoke(tmp_path, pgn, out_dir=str(tmp_path / "src"), steps=150,
                     batch=8, eval_every=150, checkpoint_every=150,
                     log_every=150, num_blocks=1, num_channels=8,
                     value_channels=2, value_hidden=16)
        src_r2 = src["eval_history"][-1]["slices"]["slice_a"]["r2"]
        cont = _smoke(tmp_path, pgn, out_dir=str(tmp_path / "cont2"),
                      init_from=str(tmp_path / "src" / "hv_b1c8_150.pth"),
                      step_offset=150, steps=1, eval_every=1,
                      checkpoint_every=1, log_every=1, num_blocks=1,
                      num_channels=8, value_channels=2, value_hidden=16)
        cont_r2 = cont["eval_history"][0]["slices"]["slice_a"]["r2"]
        assert abs(cont_r2 - src_r2) < 0.1      # inherited, not re-rolled

    def test_loss_actually_falls_on_a_learnable_stream(self, tmp_path, pgn):
        """60 memorisable positions: a net that has learned anything beats the
        trivial all-zero predictor (MSE 1.0) by a wide margin."""
        report = _smoke(tmp_path, pgn, steps=150, batch=8, eval_every=150,
                        checkpoint_every=150, log_every=150, num_blocks=1,
                        num_channels=8, value_channels=2, value_hidden=16)
        assert report["eval_history"][-1]["train_mse"] < 0.3

    @pytest.mark.skipif(not torch.backends.mps.is_available(),
                        reason="MPS unavailable")
    def test_runs_on_mps(self, tmp_path, pgn):
        report = _smoke(tmp_path, pgn, device="mps", **TINY)
        assert report["device"] == "mps"
        assert report["eval_history"][-1]["slices"]["slice_a"]["n"] == 6
