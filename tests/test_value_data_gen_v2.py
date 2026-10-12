"""Tests for chess_engine/value_data_gen_v2.py (configurable-protocol generation).

Two properties carry the whole experiment and are tested hardest:

  * with default arguments this module reproduces value_data_gen's protocol
    EXACTLY, RNG draw order included (TestDefaultsMatchV1). Every protocol
    comparison in tasks/todo_label_protocol.md rests on a variant differing
    from the incumbent dataset in one variable and nothing else;
  * the protocol reaches the WORKERS (TestProtocolReachesWorkers). A variant
    that silently generates the default protocol in its worker processes would
    cost four hours and produce a confidently wrong arena result, and no test
    of the parent process can see it.
"""

import fcntl
import hashlib
import json
import os
import random
from collections import Counter

import chess
import pytest
from concurrent.futures.process import BrokenProcessPool
import torch

from chess_engine import value_data_gen as v1
from chess_engine import value_data_gen_v2 as v2
from chess_engine.model.model import ChessModel
from chess_engine.value_data_gen import load_samples

DEVICE = torch.device("cpu")

# Scholar's mate: a fully scripted 7-ply line ending 1-0, used to pin the
# label/side-to-move convention independently of any model.
SCHOLARS_MATE = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    m.eval()
    return m


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A real .pth so generate() can load it in spawned workers."""
    path = tmp_path_factory.mktemp("ckpt") / "model_1.pth"
    torch.manual_seed(0)
    torch.save(ChessModel(verbose=False).state_dict(), path)
    return str(path)


@pytest.fixture
def spawn_pool(monkeypatch):
    """Run generate()'s worker pool with spawn, as macOS does. Under fork (the
    Linux default before Python 3.14) a worker inherits the parent's memory --
    monkeypatches and module globals included -- so a test of what reaches
    the workers would pass on Linux without testing it."""
    import functools
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    monkeypatch.setattr(v2, "ProcessPoolExecutor", functools.partial(
        ProcessPoolExecutor, mp_context=multiprocessing.get_context("spawn")))


def _stub_game(model, device, rng, torch_gen=None, **protocol):
    """play_one_game stand-in: a legal FEN and a label drawn from the chunk's
    rng, so rows differ per game and per seed, without a forward pass."""
    board = chess.Board()
    for _ in range(rng.randint(1, 8)):
        board.push(rng.choice(list(board.legal_moves)))
    return board.fen(), rng.choice((-1.0, 0.0, 1.0))


class _InProcessPool:
    """ProcessPoolExecutor stand-in that runs the real initializer and job
    function in this process. On exit it does what a worker's exit does --
    closes its part file -- and undoes _worker_init's process-wide effects."""

    def __init__(self, max_workers=None, initializer=None, initargs=()):
        self._initializer, self._initargs = initializer, initargs

    def __enter__(self):
        self._threads = torch.get_num_threads()
        self._rng = torch.get_rng_state()
        try:
            if self._initializer is not None:
                self._initializer(*self._initargs)
        except BaseException:
            self.__exit__()
            raise
        return self

    def map(self, fn, jobs):
        return [fn(job) for job in jobs]

    def __exit__(self, *exc):
        fp = v2._W.pop("fp", None)
        if fp is not None:
            fp.close()
        v2._W.clear()
        torch.set_num_threads(self._threads)
        torch.set_rng_state(self._rng)
        return False


def _play(module, seed, model, **kwargs):
    """Play one game and return (sample, python RNG state, torch RNG state).

    The RNG states are the point: comparing them proves the two modules made
    the same draws in the same order even when the game was discarded, which
    a comparison of samples alone cannot do.
    """
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    sample = module.play_one_game(model, DEVICE, rng, torch_gen=gen, **kwargs)
    return sample, rng.getstate(), gen.get_state()


class _ScriptedPolicy:
    """A select_policy_move stand-in that replays a fixed line and records the
    temperature it was asked for at each ply."""

    def __init__(self, ucis):
        self.moves = list(ucis)
        self.calls = []

    def __call__(self, model, board, device, temperature=0.0, generator=None):
        move = chess.Move.from_uci(self.moves[len(self.calls)])
        self.calls.append((board.ply(), temperature, move.uci()))
        return move


class _FirstLegalPolicy:
    """Like _ScriptedPolicy but legal from any position: always the
    lowest-UCI legal move. Used where the line cannot be scripted because a
    random move intervenes."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, board, device, temperature=0.0, generator=None):
        move = sorted(board.legal_moves, key=lambda m: m.uci())[0]
        self.calls.append((board.ply(), temperature, move.uci()))
        return move


class _FixedU(random.Random):
    """A Random whose randint always returns a fixed U, so a test can state
    exactly which ply is recorded. `choice` fails loudly unless allowed, which
    is how a test proves no random move was injected."""

    def __init__(self, u, allow_choice=False):
        super().__init__(0)
        self.u = u
        self.allow_choice = allow_choice

    def randint(self, a, b):
        assert a <= self.u <= b
        return self.u

    def choice(self, seq):
        if not self.allow_choice:
            raise AssertionError("rng.choice called: a random move was injected")
        return super().choice(seq)


class TestDefaultsMatchV1:
    """Defaults reproduce the old protocol, move for move and draw for draw."""

    SEEDS = list(range(8))

    @pytest.mark.parametrize("seed", SEEDS)
    def test_same_sample_and_rng_state_as_v1(self, model, seed):
        got = _play(v2, seed, model, u_max=10)
        want = _play(v1, seed, model, u_max=10)
        assert got[0] == want[0]              # same sample (or same discard)
        assert got[1] == want[1]              # same python RNG draws
        assert torch.equal(got[2], want[2])   # same torch RNG draws

    def test_the_compared_seeds_are_not_all_vacuous(self, model):
        """Guard against the class above degenerating into None == None.

        Which seeds keep a sample depends on the float stream of the random
        net (it differs between macOS arm64 and Linux x86_64), so SEEDS alone
        can be mostly discards. Past SEEDS this test compares v1 and v2 itself,
        seed by seed, until at least 4 kept samples, one of them decisive, have
        been compared.
        """
        kept, seed = [], 0
        while len(kept) < 4 or {z for _, z in kept} == {0.0}:
            assert seed < 64, f"64 seeds gave only {len(kept)} kept: {kept}"
            got = _play(v2, seed, model, u_max=10)
            if seed not in self.SEEDS:  # SEEDS are compared by the test above
                want = _play(v1, seed, model, u_max=10)
                assert got[0] == want[0] and got[1] == want[1]
                assert torch.equal(got[2], want[2])
            if got[0] is not None:
                kept.append(got[0])
            seed += 1

    def test_defaults_are_v1s_constants(self):
        import inspect

        defaults = inspect.signature(v2.play_one_game).parameters
        assert defaults["sample_temp"].default == v1.SAMPLE_TEMP
        assert defaults["playout_temp"].default == v1.PLAYOUT_TEMP
        assert defaults["u_max"].default == v1.U_MAX
        assert defaults["max_plies"].default == v1.MAX_PLIES
        assert defaults["random_move"].default is True

    def test_chunk_seed_matches_v1s(self):
        """v1 computes it inline; if either drifts, default equivalence dies."""
        for base in (0, 1, 42):
            for idx in (0, 1, 97):
                assert v2.chunk_seed(base, idx) == (base * 1_000_003 + idx) % 2**31

    def test_default_generate_matches_v1_generate(self, tmp_path, checkpoint):
        """End to end, through the worker pool: same seed, same sample multiset.

        Multiset, not sequence: both modules merge worker part files by PID, so
        row order follows scheduling. Row order DOES reach the trainer (it
        permutes indices in file order, so batch composition changes with it);
        it is accepted as noise that treats both arms alike, not claimed to be
        irrelevant.
        """
        a = tmp_path / "v1.csv"
        b = tmp_path / "v2.csv"
        v1.generate(20, run_name="default", out_csv=str(a),
                    model_path=checkpoint, workers=2, seed=5, chunk=5)
        v2.generate(20, run_name="default", out_csv=str(b),
                    model_path=checkpoint, workers=2, seed=5, chunk=5)
        got = Counter(b.read_text().splitlines())
        want = Counter(a.read_text().splitlines())
        assert sum(want.values()) > 0
        assert got == want


@pytest.mark.usefixtures("spawn_pool")
class TestProtocolReachesWorkers:
    """The variant flags must survive the trip into the spawned workers."""

    @staticmethod
    def _oracle(checkpoint, n_games, seed, chunk, protocol):
        """Replay generate()'s chunk schedule in-process, with no pool."""
        threads = torch.get_num_threads()
        torch.set_num_threads(1)              # workers do this; match them
        try:
            model = ChessModel(verbose=False)
            model.load_state_dict(torch.load(checkpoint, weights_only=True))
            model.eval()
            sizes = [chunk] * (n_games // chunk)
            if n_games % chunk:
                sizes.append(n_games % chunk)
            lines = []
            with torch.no_grad():
                for idx, size in enumerate(sizes):
                    s = v2.chunk_seed(seed, idx)
                    rng = random.Random(s)
                    gen = torch.Generator().manual_seed(s)
                    for _ in range(size):
                        got = v2.play_one_game(model, DEVICE, rng, torch_gen=gen,
                                               **protocol)
                        if got is not None:
                            lines.append(f"{got[0]},{got[1]}")
            return Counter(lines)
        finally:
            torch.set_num_threads(threads)

    DEFAULT = dict(sample_temp=1.0, playout_temp=0.2, u_max=100, max_plies=400,
                   random_move=True)
    # The two arms the plan actually runs, each differing from DEFAULT in ONE
    # variable, plus their combination. Testing only the combination would
    # leave each single-variable arm unpinned.
    ARMS = {
        "V1_sample_temp": dict(DEFAULT, sample_temp=0.5),
        "V2_no_random_move": dict(DEFAULT, random_move=False),
        "combined": dict(DEFAULT, sample_temp=0.5, random_move=False),
    }

    @pytest.mark.parametrize("arm", sorted(ARMS))
    def test_worker_output_matches_the_arm_oracle(self, tmp_path, checkpoint, arm):
        protocol = self.ARMS[arm]
        out = tmp_path / f"{arm}.csv"
        v2.generate(12, run_name="default", out_csv=str(out),
                    model_path=checkpoint, workers=2, seed=3, chunk=4,
                    **protocol)
        produced = Counter(out.read_text().splitlines())
        assert sum(produced.values()) > 0
        assert produced == self._oracle(checkpoint, 12, 3, 4, protocol)

    @pytest.mark.parametrize("arm", sorted(ARMS))
    def test_each_arm_differs_from_the_default_protocol(self, checkpoint, arm):
        """Without this, the test above would pass if the flags were dropped
        on the way into the workers."""
        assert (self._oracle(checkpoint, 12, 3, 4, self.ARMS[arm])
                != self._oracle(checkpoint, 12, 3, 4, self.DEFAULT))

    def test_multiset_is_stable_across_worker_counts(self, tmp_path, checkpoint):
        """Row order follows scheduling; the SET of samples must not."""
        counts = []
        for i, n_workers in enumerate((1, 3)):
            out = tmp_path / f"w{i}.csv"
            v2.generate(12, run_name="default", out_csv=str(out),
                        model_path=checkpoint, workers=n_workers, seed=3,
                        chunk=4, random_move=False)
            counts.append(Counter(out.read_text().splitlines()))
        assert sum(counts[0].values()) > 0
        assert counts[0] == counts[1]

    def test_worker_refuses_a_checkpoint_that_changed(self, tmp_path, checkpoint):
        """The parent hashes the path; the worker re-opens it minutes later."""
        with pytest.raises(RuntimeError, match="changed after the run started"):
            v2._worker_init(checkpoint, str(tmp_path / "p-"),
                            dict(self.DEFAULT), "a" * 64)


class TestRandomMove:
    """random_move=False must actually skip the injected random ply."""

    class _NoChoiceRandom(random.Random):
        def choice(self, seq):
            raise AssertionError("rng.choice called: a random move was injected")

    def test_no_random_move_never_draws_a_legal_move(self, model):
        rng = self._NoChoiceRandom(0)
        gen = torch.Generator().manual_seed(0)
        v2.play_one_game(model, DEVICE, rng, torch_gen=gen, u_max=10,
                         random_move=False)

    def test_random_move_true_does_draw_one(self, model):
        rng = self._NoChoiceRandom(0)
        gen = torch.Generator().manual_seed(0)
        with pytest.raises(AssertionError):
            v2.play_one_game(model, DEVICE, rng, torch_gen=gen, u_max=10,
                             random_move=True)

    def test_ply_u_move_comes_from_the_policy(self, model, monkeypatch):
        """With random_move=False the ply-U move is the policy's, and the
        position is still recorded AFTER it."""
        scripted = _ScriptedPolicy(SCHOLARS_MATE)
        monkeypatch.setattr(v2, "select_policy_move", scripted)
        board = chess.Board()
        for uci in SCHOLARS_MATE[:3]:
            board.push(chess.Move.from_uci(uci))
        expected_fen = board.fen()

        sample = v2.play_one_game(model, DEVICE, _FixedU(3), u_max=6,
                                  max_plies=30, random_move=False)
        assert sample is not None
        assert sample[0] == expected_fen
        # Plies 1..U at sample_temp, the playout at playout_temp.
        assert [t for _, t, _ in scripted.calls[:3]] == [v1.SAMPLE_TEMP] * 3
        assert all(t == v1.PLAYOUT_TEMP for _, t, _ in scripted.calls[3:])

    def test_greedy_prefix_without_random_move_is_rejected(self, model):
        with pytest.raises(ValueError, match="sample_temp must be > 0"):
            v2.play_one_game(model, DEVICE, random.Random(0), u_max=10,
                             sample_temp=0.0, random_move=False)


class TestLabelConvention:
    """z is the final result from the RECORDED position's side to move.

    Asserted against a fully scripted decisive game, so it holds independently
    of the model, of the RNG and of the random-move flag.
    """

    @pytest.mark.parametrize("u, expect_turn, expect_z", [
        (1, chess.BLACK, -1.0),   # after 1.e4: Black to move, White later mates
        (2, chess.WHITE, 1.0),    # after 1...e5: White to move, White mates
        (3, chess.BLACK, -1.0),
    ])
    def test_recorded_side_to_move_decides_the_sign(self, model, monkeypatch, u,
                                                    expect_turn, expect_z):
        monkeypatch.setattr(v2, "select_policy_move", _ScriptedPolicy(SCHOLARS_MATE))
        sample = v2.play_one_game(model, DEVICE, _FixedU(u), u_max=6,
                                  max_plies=30, random_move=False)
        assert sample is not None
        fen, z = sample
        board = chess.Board(fen)
        assert board.turn == expect_turn
        assert board.ply() == u
        assert z == expect_z

    def test_game_ending_before_u_is_discarded(self, model, monkeypatch):
        monkeypatch.setattr(v2, "select_policy_move", _ScriptedPolicy(SCHOLARS_MATE))
        assert v2.play_one_game(model, DEVICE, _FixedU(20), u_max=30,
                                max_plies=60, random_move=False) is None

    def test_game_ending_exactly_at_the_cap_is_kept(self, model, monkeypatch):
        """The cap discards UNFINISHED games; a game that ends on the cap ply
        has a real result and must be labelled."""
        monkeypatch.setattr(v2, "select_policy_move", _ScriptedPolicy(SCHOLARS_MATE))
        sample = v2.play_one_game(model, DEVICE, _FixedU(1), u_max=1,
                                  max_plies=7, random_move=False)
        assert sample is not None and sample[1] == -1.0
        assert chess.Board(sample[0]).ply() == 1

    def test_one_ply_short_of_the_mate_is_discarded(self, model, monkeypatch):
        """Same line, cap one ply earlier: now it really is unfinished."""
        monkeypatch.setattr(v2, "select_policy_move", _ScriptedPolicy(SCHOLARS_MATE))
        assert v2.play_one_game(model, DEVICE, _FixedU(1), u_max=1,
                                max_plies=6, random_move=False) is None

    def test_unfinished_at_the_cap_is_discarded(self, model, monkeypatch):
        monkeypatch.setattr(v2, "select_policy_move",
                            _ScriptedPolicy(SCHOLARS_MATE[:4]))
        assert v2.play_one_game(model, DEVICE, _FixedU(2), u_max=3, max_plies=4,
                                random_move=False) is None


class TestSampleTemp:
    """sample_temp is threaded into select_policy_move, prefix and playout apart."""

    def test_prefix_and_playout_temperatures_are_separate(self, model,
                                                          monkeypatch):
        scripted = _ScriptedPolicy(SCHOLARS_MATE)
        monkeypatch.setattr(v2, "select_policy_move", scripted)
        v2.play_one_game(model, DEVICE, _FixedU(3), u_max=6, max_plies=30,
                         sample_temp=0.5, playout_temp=0.05, random_move=False)
        assert [t for _, t, _ in scripted.calls[:3]] == [0.5] * 3
        assert all(t == 0.05 for _, t, _ in scripted.calls[3:])
        assert len(scripted.calls) > 3, "no playout happened; the split is untested"

    def test_random_move_variant_uses_sample_temp_only_on_the_prefix(
            self, model, monkeypatch):
        policy = _FirstLegalPolicy()
        monkeypatch.setattr(v2, "select_policy_move", policy)
        v2.play_one_game(model, DEVICE, _FixedU(3, allow_choice=True), u_max=6,
                         max_plies=20, sample_temp=0.5, playout_temp=0.05,
                         random_move=True)
        # Plies 1..U-1 at sample_temp; ply U was the random move (no call).
        assert [t for _, t, _ in policy.calls[:2]] == [0.5] * 2
        assert all(t == 0.05 for _, t, _ in policy.calls[2:])
        assert len(policy.calls) > 2, "no playout happened; the split is untested"

    def test_sample_temp_changes_the_data(self, model):
        hot = [_play(v2, s, model, u_max=12, sample_temp=1.0)[0] for s in range(6)]
        cold = [_play(v2, s, model, u_max=12, sample_temp=0.05)[0] for s in range(6)]
        assert hot != cold


class TestValidation:
    """A protocol the sidecar could misdescribe must not run at all."""

    @pytest.mark.parametrize("temp", [float("nan"), float("inf"), -0.5])
    def test_non_finite_or_negative_temperatures_rejected(self, model, temp):
        # select_policy_move reads these as GREEDY, so they would silently
        # generate a protocol the sidecar does not describe.
        with pytest.raises(ValueError, match="finite"):
            v2.play_one_game(model, DEVICE, random.Random(0), sample_temp=temp)
        with pytest.raises(ValueError, match="finite"):
            v2.play_one_game(model, DEVICE, random.Random(0), playout_temp=temp)

    @pytest.mark.parametrize("kwargs", [
        dict(u_max=0), dict(u_max=400), dict(u_max=500, max_plies=400),
    ])
    def test_bad_u_max_rejected(self, model, kwargs):
        with pytest.raises(ValueError, match="u_max"):
            v2.play_one_game(model, DEVICE, random.Random(0), **kwargs)

    def test_non_bool_random_move_rejected(self, model):
        with pytest.raises(TypeError, match="random_move"):
            v2.play_one_game(model, DEVICE, random.Random(0), random_move=1)

    @pytest.mark.parametrize("temp", [True, "0.5", None])
    def test_non_numeric_temperatures_rejected(self, model, temp):
        with pytest.raises(TypeError, match="must be a number"):
            v2.play_one_game(model, DEVICE, random.Random(0), sample_temp=temp)

    @pytest.mark.parametrize("val", [True, 10.0, "10"])
    def test_non_int_u_max_rejected(self, model, val):
        with pytest.raises(TypeError, match="u_max must be an int"):
            v2.play_one_game(model, DEVICE, random.Random(0), u_max=val)

    @pytest.mark.parametrize("seed, match", [
        (True, "seed must be an int"), ("0", "seed must be an int"),
        (-1, r"seed must be in \[0, 2\*\*31\)"),
        (2**31, r"seed must be in \[0, 2\*\*31\)"),
    ])
    def test_generate_rejects_bad_seed(self, tmp_path, checkpoint, seed, match):
        """seed=True would be recorded as JSON `true` but behave as seed 1."""
        out = tmp_path / "values.csv"
        with pytest.raises((TypeError, ValueError), match=match):
            v2.generate(4, run_name="default", out_csv=str(out),
                        model_path=checkpoint, workers=1, chunk=2, seed=seed)
        assert not out.exists()

    @pytest.mark.parametrize("kwargs, match", [
        (dict(n_games=-1), "n_games must be >= 0"),
        (dict(chunk=0), "chunk must be > 0"),
        (dict(chunk=-5), "chunk must be > 0"),
        (dict(workers=0), "workers must be a positive int"),
        (dict(workers=-2), "workers must be a positive int"),
    ])
    def test_generate_rejects_bad_scheduling(self, tmp_path, checkpoint, kwargs,
                                             match):
        """-1 games would otherwise become a silent 24-game job (-1 % 25)."""
        out = tmp_path / "values.csv"
        call = dict(n_games=4, run_name="default", out_csv=str(out),
                    model_path=checkpoint, workers=1, chunk=2)
        call.update(kwargs)
        n_games = call.pop("n_games")
        with pytest.raises((ValueError, TypeError), match=match):
            v2.generate(n_games, **call)
        assert not out.exists(), "a rejected call still created the destination"


class TestGenerate:
    def test_seed_reproduces_output(self, tmp_path, checkpoint):
        contents = []
        for i in range(2):
            out = tmp_path / f"values_{i}.csv"
            v2.generate(12, run_name="default", out_csv=str(out),
                        model_path=checkpoint, workers=2, seed=42, chunk=4,
                        sample_temp=0.5, random_move=False)
            contents.append(Counter(out.read_text().splitlines()))
        assert sum(contents[0].values()) > 0
        assert contents[0] == contents[1]

    def test_a_different_seed_changes_the_output(self, tmp_path, checkpoint):
        """Otherwise the test above would pass on a hard-coded seed."""
        counts = []
        for i, seed in enumerate((1, 2)):
            out = tmp_path / f"seed_{i}.csv"
            v2.generate(12, run_name="default", out_csv=str(out),
                        model_path=checkpoint, workers=1, seed=seed, chunk=4,
                        sample_temp=0.5, random_move=False)
            counts.append(Counter(out.read_text().splitlines()))
        assert counts[0] != counts[1]

    def test_samples_are_valid(self, tmp_path, checkpoint):
        out = tmp_path / "values.csv"
        kept = v2.generate(12, run_name="default", out_csv=str(out),
                           model_path=checkpoint, workers=2, seed=0, chunk=4,
                           random_move=False)
        assert kept > 0
        fens, zs = load_samples(str(out))
        assert len(fens) == kept
        assert all(z in (-1.0, 0.0, 1.0) for z in zs)
        for fen in fens:
            board = chess.Board(fen)          # raises if unparseable
            assert board.is_valid(), fen      # parseable != a legal position
            assert not board.is_game_over()
        assert not [p for p in os.listdir(tmp_path) if p.endswith(".part")]

    def test_out_csv_is_required(self):
        with pytest.raises(ValueError, match="out_csv is required"):
            v2.generate(1, run_name="default", out_csv=None)

    def test_cli_generates_end_to_end(self, tmp_path, checkpoint):
        """Run the module the way the recipe does. Worth its ~15s: the worker
        manifest check compares this module's hash, and under `python -m` the
        parent sees it as `__main__` while a spawned worker sees it as
        `chess_engine.value_data_gen_v2`. Keying the manifest by `__name__`
        made every worker reject it -- BrokenProcessPool on the real CLI path,
        invisible to every in-process test."""
        import subprocess
        import sys

        out = tmp_path / "values.csv"
        # `python -m` with the pool forced to spawn. Under fork (the Linux
        # default before Python 3.14) the worker inherits the parent's
        # `__main__` and the bug above cannot show. run_module with
        # run_name="__main__" and alter_sys=True is what -m does: the worker
        # re-imports the module by its spec name, exactly as under -m.
        launch_as_m_with_spawn = (
            "import multiprocessing, runpy; "
            "multiprocessing.set_start_method('spawn'); "
            "runpy.run_module('chess_engine.value_data_gen_v2', "
            "run_name='__main__', alter_sys=True)")
        proc = subprocess.run(
            [sys.executable, "-c", launch_as_m_with_spawn,
             "--games", "4", "--run", "default", "--workers", "1",
             "--seed", "0", "--model", checkpoint, "--out", str(out),
             "--no-random-move"],
            capture_output=True, text=True, cwd=os.getcwd(),
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert out.exists()
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert meta["status"] == "complete"
        assert meta["games_played"] == 4
        assert meta["source_manifest"]["manifest_sha256"] == \
            v2.source_manifest()["manifest_sha256"]

    def test_cli_requires_out(self):
        """Checked on the parser, not by running the module: if --out ever lost
        `required`, running it would generate into the real run."""
        parser = v2.build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--games", "1"])
        args = parser.parse_args(["--games", "1", "--out", "x.csv"])
        assert args.random_move is True and args.sample_temp == v1.SAMPLE_TEMP
        args = parser.parse_args(["--games", "1", "--out", "x.csv",
                                  "--no-random-move", "--sample-temp", "0.5"])
        assert args.random_move is False and args.sample_temp == 0.5


class TestMetaSidecar:
    def test_records_every_protocol_field(self, tmp_path, checkpoint):
        out = tmp_path / "values.csv"
        v2.generate(4, run_name="default", out_csv=str(out),
                    model_path=checkpoint, workers=1, seed=7, chunk=2,
                    sample_temp=0.5, playout_temp=0.3, u_max=12, max_plies=90,
                    random_move=False)
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert meta["generator"] == v2.GENERATOR_ID
        assert meta["status"] == "complete"
        assert meta["sample_temp"] == 0.5
        assert meta["playout_temp"] == 0.3
        assert meta["u_max"] == 12
        assert meta["max_plies"] == 90
        assert meta["random_move"] is False
        assert meta["model_path"] == os.path.abspath(checkpoint)
        with open(checkpoint, "rb") as fp:              # not _file_sha256
            assert meta["model_sha256"] == hashlib.sha256(fp.read()).hexdigest()
        assert meta["csv_sha256"] == hashlib.sha256(
            (tmp_path / "values.csv").read_bytes()).hexdigest()
        with open(v2.__file__, "rb") as fp:
            assert meta["generator_sha256"] == hashlib.sha256(fp.read()).hexdigest()
        # The manifest covers the whole generation path, not just this module.
        import importlib
        import platform as _platform

        got = meta["source_manifest"]
        # Independently: hash each named module's file with hashlib, and
        # recompute the aggregate. Comparing against source_manifest() alone
        # would accept a wrong key-to-file mapping or a wrong aggregate.
        want_modules = {}
        for name in ("chess_engine.value_data_gen_v2", "chess_engine.value_data_gen",
                     "chess_engine.inference", "chess_engine.model.model",
                     "chess_engine.utils.moves", "chess_engine.utils.state",
                     "chess_engine.utils.utils"):
            with open(importlib.import_module(name).__file__, "rb") as fp:
                want_modules[name] = hashlib.sha256(fp.read()).hexdigest()
        assert got["modules"] == want_modules
        assert got["versions"]["python"] == _platform.python_version()
        assert got["versions"]["torch"] == torch.__version__
        assert set(got["versions"]) == {"python", "torch", "chess", "numpy"}
        want_blob = json.dumps({"modules": got["modules"],
                                "versions": got["versions"]},
                               sort_keys=True).encode()
        assert got["manifest_sha256"] == hashlib.sha256(want_blob).hexdigest()
        assert meta["seed"] == 7 and meta["chunk"] == 2
        assert meta["games_requested"] == 4 and meta["games_played"] == 4
        assert meta["samples_kept"] == meta["samples_merged"]
        assert meta["run"] == "default"
        # Counted independently of the generator's own bookkeeping.
        assert meta["total_lines_in_csv"] == len(out.read_text().splitlines())
        assert meta["samples_merged"] == len(load_samples(str(out))[0])
        for field in ("discard_rate", "workers", "wall_seconds"):
            assert field in meta

    def test_line_count_covers_both_invocations(self, tmp_path, checkpoint):
        """Appending under the SAME protocol keeps the downstream mixed-
        invocation guard honest: total_lines > samples_merged."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=2,
                      random_move=False)
        first = v2.generate(4, seed=0, **common)
        second = v2.generate(4, seed=1, **common)
        assert first > 0 and second > 0
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert meta["samples_merged"] == second
        assert meta["total_lines_in_csv"] == first + second
        assert len(out.read_text().splitlines()) == first + second

    def test_crash_still_records_provenance(self, tmp_path, checkpoint,
                                            monkeypatch):
        """A pool that dies must not leave an unattributable CSV: the run is
        3.5 hours, and the next invocation has to know what produced the rows."""
        def explode(*a, **k):
            raise RuntimeError("pool died")

        monkeypatch.setattr(v2, "ProcessPoolExecutor", explode)
        out = tmp_path / "values.csv"
        with pytest.raises(RuntimeError, match="pool died"):
            v2.generate(4, run_name="default", out_csv=str(out),
                        model_path=checkpoint, workers=1, chunk=2,
                        sample_temp=0.5, random_move=False)
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert meta["status"] == "interrupted"
        assert meta["sample_temp"] == 0.5 and meta["random_move"] is False
        assert meta["total_lines_in_csv"] == 0

    def test_destination_is_claimed_before_any_game_is_played(self, tmp_path,
                                                              checkpoint,
                                                              monkeypatch):
        """The sidecar must already describe the protocol when the pool starts,
        or a SIGKILL mid-generation leaves rows nobody can attribute."""
        seen = {}

        def inspect_then_fail(*a, **k):
            seen["meta"] = json.loads((tmp_path / "values.meta.json").read_text())
            raise RuntimeError("checked")

        monkeypatch.setattr(v2, "ProcessPoolExecutor", inspect_then_fail)
        with pytest.raises(RuntimeError, match="checked"):
            v2.generate(4, run_name="default", out_csv=str(tmp_path / "values.csv"),
                        model_path=checkpoint, workers=1, chunk=2,
                        sample_temp=0.5, random_move=False)
        assert seen["meta"]["status"] == "in_progress"
        assert seen["meta"]["sample_temp"] == 0.5
        assert seen["meta"]["random_move"] is False
        assert seen["meta"]["model_sha256"] == v2._file_sha256(checkpoint)

    def test_pool_initializer_failure_still_records_provenance(
            self, tmp_path, checkpoint, monkeypatch):
        """A real pool whose workers reject the checkpoint digest: the parent
        sees an opaque BrokenProcessPool, and must still leave a sidecar."""
        # Only the CHECKPOINT hash is falsified; every other file (the source
        # manifest's six modules) still hashes normally, or the worker would
        # reject the manifest before ever reaching the checkpoint check.
        real = v2._file_sha256
        monkeypatch.setattr(
            v2, "_file_sha256",
            lambda path: "b" * 64 if str(path).endswith(".pth") else real(path))
        out = tmp_path / "values.csv"
        with pytest.raises(BrokenProcessPool):
            v2.generate(4, run_name="default", out_csv=str(out),
                        model_path=checkpoint, workers=1, chunk=2,
                        random_move=False)
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert meta["status"] == "interrupted"
        assert meta["total_lines_in_csv"] == 0
        assert out.read_text() == ""
        assert meta["model_sha256"] == "b" * 64
        assert [inv["status"] for inv in meta["invocations"]] == ["interrupted"]
        assert not [q for q in os.listdir(tmp_path) if q.endswith(".part")]

    def test_sidecar_write_is_atomic(self, tmp_path, monkeypatch):
        """A failed write must leave the PREVIOUS sidecar intact and no debris:
        a plain truncate-then-write would fail both halves of this."""
        path = tmp_path / "values.meta.json"
        v2._write_meta(str(path), {"generator": v2.GENERATOR_ID, "a": 1})
        v2._write_meta(str(path), {"generator": v2.GENERATOR_ID, "a": 2})
        assert json.loads(path.read_text())["a"] == 2

        def boom(*a, **k):
            raise RuntimeError("disk full")

        monkeypatch.setattr(v2.json, "dump", boom)
        with pytest.raises(RuntimeError, match="disk full"):
            v2._write_meta(str(path), {"generator": v2.GENERATOR_ID, "a": 3})
        assert json.loads(path.read_text())["a"] == 2
        assert [q.name for q in tmp_path.iterdir()] == ["values.meta.json"]


class TestOutputGuard:
    """One protocol per CSV, and never a file this module did not write."""

    FEN_LINE = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1,0.0\n"

    @pytest.fixture(autouse=True)
    def _in_process_stub_games(self, request, monkeypatch):
        """These tests are about the files generate() reads and writes, not the
        games: run the pool in-process with stub games (~5 s -> ~0.1 s per
        call). The initializer, _play_chunk, part files and merge stay real.
        Real spawned workers and real games stay covered by TestDefaultsMatchV1,
        TestProtocolReachesWorkers and TestGenerate."""
        if "spawn_pool" in request.fixturenames:
            return                                # the test IS the real worker
        monkeypatch.setattr(v2, "ProcessPoolExecutor", _InProcessPool)
        monkeypatch.setattr(v2, "play_one_game", _stub_game)

    def _owned(self, tmp_path, name="values.csv", **overrides):
        """A CSV that looks like this module's own output."""
        out = tmp_path / name
        out.write_text(self.FEN_LINE)
        meta = {
            "generator": v2.GENERATOR_ID, "status": "complete",
            "sample_temp": 1.0, "playout_temp": 0.2, "u_max": 100,
            "max_plies": 400, "random_move": True, "model_sha256": "deadbeef",
            "total_lines_in_csv": 1, "samples_merged": 1,
            "invocations": [{"seed": 0, "status": "complete",
                             "samples_merged": 1, "merged_rows": True}],
        }
        meta.update(overrides)
        (tmp_path / f"{out.stem}.meta.json").write_text(json.dumps(meta))
        return str(out)

    @staticmethod
    def _snapshot(tmp_path):
        return {p.name: p.read_bytes() for p in sorted(tmp_path.iterdir())
                if p.is_file()}

    def _refuses(self, tmp_path, match, **call):
        """Assert the call is refused AND that it changed nothing on disk."""
        before = self._snapshot(tmp_path)
        with pytest.raises(ValueError, match=match):
            v2.generate(1, run_name="default", **call)
        assert self._snapshot(tmp_path) == before

    def test_refuses_non_csv_suffix(self, tmp_path, checkpoint):
        """The finding that mattered: 'value_data.V2' derives
        'value_data.meta.json' -- the incumbent dataset's own sidecar."""
        incumbent = tmp_path / "value_data.csv"
        incumbent.write_text(self.FEN_LINE)
        (tmp_path / "value_data.meta.json").write_text(json.dumps({"run": "10m"}))
        self._refuses(tmp_path, "must end in .csv",
                      out_csv=str(tmp_path / "value_data.V2"),
                      model_path=checkpoint)

    def test_refuses_foreign_sidecar_on_the_same_stem(self, tmp_path, checkpoint):
        (tmp_path / "value_data.meta.json").write_text(json.dumps({"run": "10m"}))
        self._refuses(tmp_path, "not written by",
                      out_csv=str(tmp_path / "value_data.csv"),
                      model_path=checkpoint)

    def test_refuses_nonempty_csv_with_no_sidecar(self, tmp_path, checkpoint):
        out = tmp_path / "values.csv"
        out.write_text(self.FEN_LINE)
        self._refuses(tmp_path, "no values.meta.json",
                      out_csv=str(out), model_path=checkpoint)

    def test_refuses_unreadable_sidecar(self, tmp_path, checkpoint):
        out = tmp_path / "values.csv"
        out.write_text(self.FEN_LINE)
        (tmp_path / "values.meta.json").write_text("{ truncated")
        self._refuses(tmp_path, "not written by",
                      out_csv=str(out), model_path=checkpoint)

    def test_refuses_symlinked_csv(self, tmp_path, checkpoint):
        target = tmp_path / "protected.csv"
        target.write_text(self.FEN_LINE)
        link = tmp_path / "alias.csv"
        link.symlink_to(target)
        before = self._snapshot(tmp_path)
        with pytest.raises(ValueError, match="symlink"):
            v2.generate(1, run_name="default", out_csv=str(link),
                        model_path=checkpoint)
        assert self._snapshot(tmp_path) == before
        assert target.read_text() == self.FEN_LINE

    def test_refuses_symlinked_sidecar(self, tmp_path, checkpoint):
        real_meta = tmp_path / "protected.meta.json"
        real_meta.write_text(json.dumps({"run": "10m"}))
        (tmp_path / "values.meta.json").symlink_to(real_meta)
        with pytest.raises(ValueError, match="symlink"):
            v2.generate(1, run_name="default",
                        out_csv=str(tmp_path / "values.csv"),
                        model_path=checkpoint)
        assert json.loads(real_meta.read_text()) == {"run": "10m"}

    def test_refuses_directory_as_output(self, tmp_path, checkpoint):
        (tmp_path / "values.csv").mkdir()
        with pytest.raises(ValueError, match="not a regular file"):
            v2.generate(1, run_name="default",
                        out_csv=str(tmp_path / "values.csv"),
                        model_path=checkpoint)

    @pytest.mark.parametrize("call, field", [
        (dict(random_move=False), "random_move"),
        (dict(sample_temp=0.5), "sample_temp"),
        (dict(playout_temp=0.5), "playout_temp"),
        (dict(u_max=50), "u_max"),
        (dict(max_plies=200), "max_plies"),
    ])
    def test_refuses_protocol_mismatch_on_every_field(self, tmp_path, checkpoint,
                                                      call, field):
        out = self._owned(tmp_path, model_sha256=v2._file_sha256(checkpoint))
        self._refuses(tmp_path, f"different protocol.*{field}",
                      out_csv=out, model_path=checkpoint, **call)

    def test_refuses_a_different_checkpoint_at_the_same_path(self, tmp_path):
        """Identity is the checkpoint's CONTENT, not its path."""
        ckpt = tmp_path / "model_1.pth"
        torch.manual_seed(1)
        torch.save(ChessModel(verbose=False).state_dict(), ckpt)
        out = self._owned(tmp_path, model_sha256="a" * 64)
        self._refuses(tmp_path, "different protocol.*model_sha256",
                      out_csv=out, model_path=str(ckpt))

    def test_refuses_hardlinked_csv(self, tmp_path, checkpoint):
        """Appending through a hardlink changes the other name's data too."""
        protected = tmp_path / "protected.csv"
        protected.write_text(self.FEN_LINE)
        alias = tmp_path / "alias.csv"
        os.link(protected, alias)
        before = self._snapshot(tmp_path)
        with pytest.raises(ValueError, match="hard links"):
            v2.generate(1, run_name="default", out_csv=str(alias),
                        model_path=checkpoint)
        assert self._snapshot(tmp_path) == before

    def test_refuses_a_symlinked_parent_directory(self, tmp_path, checkpoint):
        """islink() on the leaf does not see a redirected parent."""
        real = tmp_path / "real"
        real.mkdir()
        (real / "values.csv").write_text(self.FEN_LINE)
        (tmp_path / "link").symlink_to(real, target_is_directory=True)
        with pytest.raises(ValueError, match="component of the path is a symlink"):
            v2.generate(1, run_name="default",
                        out_csv=str(tmp_path / "link" / "values.csv"),
                        model_path=checkpoint)
        assert (real / "values.csv").read_text() == self.FEN_LINE

    def test_dotdot_path_is_resolved_not_bypassed(self, tmp_path, checkpoint):
        """`..` must reach the same guard as the direct path, not slip past it."""
        (tmp_path / "sub").mkdir()
        (tmp_path / "value_data.meta.json").write_text(json.dumps({"run": "10m"}))
        with pytest.raises(ValueError, match="not written by"):
            v2.generate(1, run_name="default",
                        out_csv=str(tmp_path / "sub" / ".." / "value_data.csv"),
                        model_path=checkpoint)

    @pytest.mark.parametrize("name", ["values.CSV", "values.csv ", "values.csv.bak",
                                      "values"])
    def test_refuses_any_suffix_but_csv(self, tmp_path, checkpoint, name):
        before = self._snapshot(tmp_path)
        with pytest.raises(ValueError, match="must end in .csv"):
            v2.generate(1, run_name="default", out_csv=str(tmp_path / name),
                        model_path=checkpoint)
        assert self._snapshot(tmp_path) == before

    def test_refuses_an_unfinished_dataset(self, tmp_path, checkpoint):
        """A run killed mid-merge may have half-merged parts; appending to it
        could duplicate a chunk, so it must be refused loudly."""
        out = self._owned(tmp_path, status="in_progress",
                          model_sha256=v2._file_sha256(checkpoint))
        self._refuses(tmp_path, "status='in_progress'",
                      out_csv=out, model_path=checkpoint)

    def test_refuses_while_another_invocation_holds_the_lock(self, tmp_path,
                                                             checkpoint):
        out = tmp_path / "values.csv"
        fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(ValueError, match="another invocation"):
                v2.generate(4, run_name="default", out_csv=str(out),
                            model_path=checkpoint, workers=1, chunk=2)
        finally:
            os.close(fd)
        # The lock is advisory only while held: once released, the same
        # destination is usable again.
        assert v2.generate(12, run_name="default", out_csv=str(out),
                           model_path=checkpoint, workers=1, chunk=4,
                           random_move=False) > 0

    def test_type_mismatch_in_the_sidecar_is_a_mismatch(self, tmp_path,
                                                       checkpoint):
        """JSON makes True == 1 and 100 == 100.0; the protocol does not."""
        out = self._owned(tmp_path, random_move=1,
                          model_sha256=v2._file_sha256(checkpoint))
        self._refuses(tmp_path, "different protocol.*random_move",
                      out_csv=out, model_path=checkpoint)

    def test_refuses_to_create_directories_through_a_symlink(self, tmp_path,
                                                             checkpoint):
        """makedirs would otherwise build the tree through the link before any
        check on the full path could reject it."""
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "link").symlink_to(real, target_is_directory=True)
        with pytest.raises(ValueError, match="component of the path is a symlink"):
            v2.generate(1, run_name="default",
                        out_csv=str(tmp_path / "link" / "new" / "values.csv"),
                        model_path=checkpoint)
        assert not (real / "new").exists(), "created a directory through the link"

    def test_refuses_a_seed_the_dataset_already_holds(self, tmp_path, checkpoint):
        """Re-running a finished command would otherwise append the same games
        again: same row count, half the diversity."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        before = out.read_text()
        with pytest.raises(ValueError, match="seed 0 already produced"):
            v2.generate(12, seed=0, **common)
        assert out.read_text() == before
        assert v2.generate(12, seed=1, **common) > 0   # a new seed is fine

    def test_invocation_ledger_records_every_run(self, tmp_path, checkpoint):
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        deltas = []
        for seed in (0, 1):
            before = len(out.read_text().splitlines()) if out.exists() else 0
            v2.generate(12, seed=seed, **common)
            deltas.append(len(out.read_text().splitlines()) - before)
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert [inv["seed"] for inv in meta["invocations"]] == [0, 1]
        assert all(inv["status"] == "complete" for inv in meta["invocations"])
        # Against the file's own growth, not against another number the
        # generator reported.
        assert [inv["samples_merged"] for inv in meta["invocations"]] == deltas
        assert sum(deltas) == len(out.read_text().splitlines())

    def test_pre_ledger_sidecar_still_reserves_its_seed(self, tmp_path,
                                                        checkpoint):
        """A sidecar written before the ledger existed must not let its own
        command be re-run into the same file."""
        out = tmp_path / "values.csv"
        out.write_text(self.FEN_LINE)
        (tmp_path / "values.meta.json").write_text(json.dumps({
            "generator": v2.GENERATOR_ID, "status": "complete",
            "sample_temp": 1.0, "playout_temp": 0.2, "u_max": 100,
            "max_plies": 400, "random_move": True, "seed": 4,
            "total_lines_in_csv": 1, "samples_merged": 1,
            "model_sha256": v2._file_sha256(checkpoint),
        }))                                     # note: no "invocations" key
        self._refuses(tmp_path, "seed 4 already produced",
                      out_csv=str(out), model_path=checkpoint, seed=4)

    def test_pre_ledger_sidecar_that_misses_rows_is_refused(self, tmp_path,
                                                            checkpoint):
        """Its top-level seed is only the LAST one. If it does not account for
        every row, earlier appends used seeds nothing remembers."""
        out = tmp_path / "values.csv"
        out.write_text(self.FEN_LINE * 3)
        (tmp_path / "values.meta.json").write_text(json.dumps({
            "generator": v2.GENERATOR_ID, "status": "complete",
            "sample_temp": 1.0, "playout_temp": 0.2, "u_max": 100,
            "max_plies": 400, "random_move": True, "seed": 4,
            "total_lines_in_csv": 3, "samples_merged": 1,   # 2 rows unexplained
            "model_sha256": v2._file_sha256(checkpoint),
        }))
        self._refuses(tmp_path, "predates the invocations ledger",
                      out_csv=str(out), model_path=checkpoint, seed=9)

    def test_empty_csv_with_a_sidecar_claiming_rows_is_refused(self, tmp_path,
                                                               checkpoint):
        """Deleting the CSV and re-running must not silently reset history."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        out.write_text("")                       # truncated by hand
        with pytest.raises(ValueError, match="empty but its sidecar records"):
            v2.generate(12, seed=1, **common)

    def test_a_zero_row_failure_leaves_the_dataset_usable(self, tmp_path,
                                                          checkpoint,
                                                          monkeypatch):
        """A pool that dies before merging anything changed nothing, so it must
        not condemn a good dataset for the rest of the run."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        first = v2.generate(12, seed=0, **common)
        before = json.loads((tmp_path / "values.meta.json").read_text())
        with monkeypatch.context() as m:
            m.setattr(v2, "ProcessPoolExecutor",
                      lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
            with pytest.raises(RuntimeError, match="boom"):
                v2.generate(12, seed=1, **common)
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert meta["status"] == "complete", "a no-op failure quarantined the data"
        # EVERY non-ledger field survives, not just `status`: restoring the
        # status alone would leave "complete" beside the failure's zero counts.
        assert {k: v for k, v in meta.items() if k != "invocations"} == {
            k: v for k, v in before.items() if k != "invocations"}
        assert (meta["invocations"][:len(before["invocations"])]
                == before["invocations"])
        assert [inv["status"] for inv in meta["invocations"]] == ["complete",
                                                                 "interrupted"]
        assert meta["invocations"][1]["merged_rows"] is False
        # A seed that produced no rows is not spent: the retry must be allowed.
        assert v2.generate(12, seed=1, **common) > 0
        assert len(out.read_text().splitlines()) > first

    def test_a_csv_changed_behind_our_back_is_refused(self, tmp_path,
                                                      checkpoint):
        """Another tool appending to the same path -- a stray
        `value_data_gen --out`, a shell redirect -- must not silently become
        part of a variant's dataset."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        with open(out, "a") as fp:                       # a foreign append
            fp.write(self.FEN_LINE)
        with pytest.raises(ValueError, match="sidecar records .* but the file"):
            v2.generate(12, seed=1, **common)

    def test_a_failed_run_keeps_the_earlier_ledger(self, tmp_path, checkpoint,
                                                   monkeypatch):
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        first = v2.generate(12, seed=0, **common)
        monkeypatch.setattr(v2, "ProcessPoolExecutor",
                            lambda *a, **k: (_ for _ in ()).throw(
                                RuntimeError("pool died")))
        with pytest.raises(RuntimeError, match="pool died"):
            v2.generate(12, seed=1, **common)
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        assert [inv["seed"] for inv in meta["invocations"]] == [0, 1]
        assert [inv["status"] for inv in meta["invocations"]] == ["complete",
                                                                 "interrupted"]
        assert meta["invocations"][0]["samples_merged"] == first
        assert meta["total_lines_in_csv"] == first

    def test_a_seed_whose_chunks_alias_an_earlier_one_is_refused(
            self, tmp_path, checkpoint):
        """1_000_003 is invertible mod 2**31, so seed 2_021_759_595 starts
        exactly where seed 0's chunk 1 does and replays almost every chunk.
        Comparing base seeds alone would call that a fresh dataset."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        alias = pow(1_000_003, -1, 2**31)          # == 2_021_759_595
        assert v2.chunk_seed(alias, 0) == v2.chunk_seed(0, 1)
        with pytest.raises(ValueError, match="overlap seed 0"):
            v2.generate(12, seed=alias, **common)
        # A seed whose interval really is disjoint is still accepted.
        assert v2.generate(12, seed=99, **common) > 0

    @pytest.mark.parametrize("a, la, b, lb, want", [
        (0, 4, 4, 4, False),                 # exactly adjacent: no overlap
        (0, 4, 3, 4, True),                  # one chunk shared
        (2**31 - 2, 4, 0, 2, True),          # wraps past the modulus
        (2**31 - 2, 2, 0, 2, False),         # wraps to exact adjacency
        (0, 3, 0, 0, False),                 # a zero-length run touches nothing
    ])
    def test_interval_overlap_arithmetic(self, a, la, b, lb, want):
        assert v2._intervals_overlap(a, la, b, lb) is want
        assert v2._intervals_overlap(b, lb, a, la) is want   # symmetric

    @pytest.mark.parametrize("n_games, chunk, n_chunks", [
        (100, 25, 4), (101, 25, 5), (1, 25, 1), (0, 25, 0), (25, 25, 1),
    ])
    def test_interval_length_counts_a_partial_final_chunk(self, n_games, chunk,
                                                          n_chunks):
        start, length = v2.chunk_seed_interval(7, n_games, chunk)
        assert (start, length) == (v2.chunk_seed(7, 0), n_chunks)

    def test_a_productive_entry_without_an_interval_fails_closed(
            self, tmp_path, checkpoint):
        """A ledger from before intervals were recorded is rebuilt from its own
        seed/games/chunk; if it does not say enough, the append is refused
        rather than waved through."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        meta_path = tmp_path / "values.meta.json"
        meta = json.loads(meta_path.read_text())
        entry = meta["invocations"][0]
        for field in ("chunk_seed_start", "n_chunks"):
            entry.pop(field)
        # It still records seed/games_requested/chunk, so the interval rebuilds
        # and the aliasing seed is still caught.
        meta_path.write_text(json.dumps(meta))
        alias = pow(1_000_003, -1, 2**31)
        with pytest.raises(ValueError, match="overlap seed 0"):
            v2.generate(12, seed=alias, **common)
        # Strip what it needs to rebuild, and it must refuse outright.
        entry.pop("games_requested")
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="cannot be compared"):
            v2.generate(12, seed=alias, **common)

    def test_zero_games_does_not_rewrite_the_summary(self, tmp_path, checkpoint):
        """`--games 0` adds no rows, so it must not restate the dataset in
        terms of a run that put nothing in it."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        before = json.loads((tmp_path / "values.meta.json").read_text())
        assert v2.generate(0, seed=5, **common) == 0
        after = json.loads((tmp_path / "values.meta.json").read_text())
        assert {k: v for k, v in after.items() if k != "invocations"} == {
            k: v for k, v in before.items() if k != "invocations"}
        assert [e["seed"] for e in after["invocations"]] == [0, 5]
        assert after["invocations"][1]["merged_rows"] is False

        # A zero-game run consumes no chunks, so neither the spent-seed check
        # nor the interval-overlap check has anything to object to.
        body = out.read_text()
        assert v2.generate(0, seed=0, **common) == 0            # already spent
        assert v2.generate(0, seed=pow(1_000_003, -1, 2**31), **common) == 0
        assert out.read_text() == body
        final = json.loads((tmp_path / "values.meta.json").read_text())
        assert {k: v for k, v in final.items() if k != "invocations"} == {
            k: v for k, v in before.items() if k != "invocations"}

    def test_every_ledger_entry_carries_the_code_identity(self, tmp_path,
                                                          checkpoint):
        """The subset gate compares the INVOCATION's manifest hash, not the
        top-level one, so every entry has to carry it."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        v2.generate(12, seed=0, **common)
        v2.generate(0, seed=5, **common)          # a zero-row entry too
        meta = json.loads((tmp_path / "values.meta.json").read_text())
        want = v2.source_manifest()["manifest_sha256"]
        assert len(meta["invocations"]) == 2
        for entry in meta["invocations"]:
            assert entry["manifest_sha256"] == want
            assert entry["generator_sha256"] == v2._file_sha256(v2.__file__)

    def test_a_worker_refuses_code_that_changed_mid_run(self, tmp_path,
                                                        checkpoint,
                                                        monkeypatch,
                                                        spawn_pool):
        """Spawned workers import this code fresh, minutes after the parent
        hashed it."""
        # A well-formed manifest with a wrong aggregate: the parent still gets
        # its own generator hash from it, and the worker recomputes the real
        # one and rejects the mismatch. spawn_pool: under fork the worker
        # would inherit this patch and agree with the fake.
        fake = dict(v2.source_manifest(), manifest_sha256="c" * 64)
        monkeypatch.setattr(v2, "source_manifest", lambda: fake)
        with pytest.raises(BrokenProcessPool):
            v2.generate(4, run_name="default",
                        out_csv=str(tmp_path / "values.csv"),
                        model_path=checkpoint, workers=1, chunk=2,
                        random_move=False)

    @pytest.mark.parametrize("bad", [
        {"chunk_seed_start": True, "n_chunks": 3},
        {"chunk_seed_start": -1, "n_chunks": 3},
        {"chunk_seed_start": 2**31, "n_chunks": 3},
        {"chunk_seed_start": 0, "n_chunks": 0},
        {"chunk_seed_start": 0, "n_chunks": "3"},
    ])
    def test_a_malformed_interval_fails_closed(self, tmp_path, checkpoint, bad):
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        meta_path = tmp_path / "values.meta.json"
        meta = json.loads(meta_path.read_text())
        entry = meta["invocations"][0]
        entry.update(bad)
        entry.pop("games_requested", None)        # block reconstruction too
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="cannot be compared"):
            v2.generate(12, seed=1, **common)

    def test_a_sidecar_without_a_digest_is_refused(self, tmp_path, checkpoint):
        """Without a digest nothing pins the contents, so a same-length
        replacement would pass every other check."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        meta_path = tmp_path / "values.meta.json"
        for bad in (None, "", "nothex" * 10, 0):
            meta = json.loads(meta_path.read_text())
            meta["csv_sha256"] = bad
            meta_path.write_text(json.dumps(meta))
            with pytest.raises(ValueError, match="contents cannot be checked"):
                v2.generate(12, seed=1, **common)

    def test_replacement_during_generation_is_caught_before_merging(
            self, tmp_path, checkpoint, monkeypatch):
        """The workers run for hours and the lock is advisory. A `cp` over the
        path keeps the inode, so only re-hashing the prefix catches it."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0

        class _PoolThatCorruptsTheFile:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def map(self, fn, jobs):
                rows = out.read_text().splitlines()      # same count, new bytes
                out.write_text("\n".join(reversed(rows)) + "\n")
                return [(size, 0) for _, size, _ in jobs]

        monkeypatch.setattr(v2, "ProcessPoolExecutor", _PoolThatCorruptsTheFile)
        with pytest.raises(RuntimeError, match="changed while this run was"):
            v2.generate(12, seed=1, **common)

    def test_same_length_replacement_is_detected(self, tmp_path, checkpoint):
        """`cp stale.csv values.csv` keeps the inode, defeats the lock and
        keeps the row count. Only the content digest catches it."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        n = v2.generate(12, seed=0, **common)
        before = out.read_text()
        rows = before.splitlines()
        out.write_text("\n".join(reversed(rows)) + "\n")   # same count, new bytes
        assert len(out.read_text().splitlines()) == n
        assert out.read_text() != before, "rows identical: reversal is a no-op"
        with pytest.raises(ValueError, match="not the same contents"):
            v2.generate(12, seed=1, **common)

    def test_csv_without_a_trailing_newline_is_refused(self, tmp_path,
                                                       checkpoint):
        """Appending would glue the first new sample onto the last old row."""
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=4,
                      random_move=False)
        assert v2.generate(12, seed=0, **common) > 0
        text = out.read_text()
        out.write_text(text[:-1])                  # lose the final newline
        # (the digest would also catch this; assert the specific diagnosis)
        meta_path = tmp_path / "values.meta.json"
        meta = json.loads(meta_path.read_text())
        meta["total_lines_in_csv"] = len(out.read_text().splitlines())
        meta["csv_sha256"] = v2.csv_digest(str(out))
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="no newline"):
            v2.generate(12, seed=1, **common)

    def test_merge_writes_every_byte_in_part_order(self, tmp_path):
        """The merge writes through a descriptor; a dropped tail would leave a
        fragment that still counts as a row."""
        out = tmp_path / "values.csv"
        prefix = f"{out}.deadbeef-"
        parts = {f"{prefix}100.part": ["a" * 5000 + ",1.0\n", "b,0.0\n"],
                 f"{prefix}200.part": ["c,-1.0\n"]}
        for path in reversed(list(parts)):      # created out of order on purpose
            with open(path, "w") as fp:
                fp.writelines(parts[path])
        fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            merged = v2._merge_parts_into_fd(prefix, fd)
        finally:
            os.close(fd)
        assert merged == 3
        expected = "".join(parts[f"{prefix}100.part"] + parts[f"{prefix}200.part"])
        assert out.read_text() == expected      # bytes, order, and line count
        assert not [q for q in os.listdir(tmp_path) if q.endswith(".part")]

    def test_glob_metacharacters_in_the_output_path(self, tmp_path, checkpoint):
        """`values[1].csv` makes part names the merge glob would not match, so
        a run could report samples and merge none."""
        out = tmp_path / "values[1].csv"
        kept = v2.generate(12, run_name="default", out_csv=str(out),
                           model_path=checkpoint, workers=1, chunk=4,
                           random_move=False)
        assert kept > 0
        assert len(out.read_text().splitlines()) == kept
        meta = json.loads((tmp_path / "values[1].meta.json").read_text())
        assert meta["samples_merged"] == kept and meta["status"] == "complete"

    def test_replaced_destination_is_detected(self, tmp_path):
        """The lock is on an inode; the pathname can be repointed elsewhere."""
        out = tmp_path / "values.csv"
        out.write_text("")
        fd = os.open(str(out), os.O_WRONLY | os.O_APPEND)
        try:
            v2._assert_still_the_locked_file(fd, str(out))     # same file: ok
            out.unlink()
            (tmp_path / "other.csv").write_text("x")
            os.link(tmp_path / "other.csv", out)               # same name, new inode
            with pytest.raises(ValueError, match="was replaced while this run"):
                v2._assert_still_the_locked_file(fd, str(out))
        finally:
            os.close(fd)

    def test_empty_existing_csv_is_adopted(self, tmp_path, checkpoint):
        """What a crashed invocation leaves behind must not block a retry."""
        out = tmp_path / "values.csv"
        out.touch()
        kept = v2.generate(12, run_name="default", out_csv=str(out),
                           model_path=checkpoint, workers=2, chunk=4,
                           random_move=False)
        assert kept > 0
        assert len(out.read_text().splitlines()) == kept

    def test_matching_protocol_appends(self, tmp_path, checkpoint):
        out = tmp_path / "values.csv"
        common = dict(run_name="default", out_csv=str(out),
                      model_path=checkpoint, workers=1, chunk=2,
                      sample_temp=0.5)
        first = v2.generate(4, seed=0, **common)
        before = out.read_text()
        second = v2.generate(4, seed=1, **common)   # same protocol: allowed
        after = out.read_text()
        assert first > 0 and second > 0
        assert after.startswith(before)
        assert len(after.splitlines()) - len(before.splitlines()) == second
