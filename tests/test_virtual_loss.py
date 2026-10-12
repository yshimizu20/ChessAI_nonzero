"""Tests for virtual loss (mcts.search_coroutine vl_k / vl_frac, the lockstep
driver's list requests, selfplay_gen --vl-k / --vl-frac;
tasks/todo_overnight_speed.md §4 step 3 and §5 "C4" G1 in the main checkout).

CPU, a random-init ChessModel, a few sims (tests/test_lockstep.py's
conventions). The identity test loads the search of the commit before C4
(PRE_C4) from git; a clone without that commit (a shallow CI checkout) skips
it, and the frozen references of tests/test_lockstep.py and
tests/test_tree_reuse.py still pin vl_k == 1 there. The invariant tests
wrap mcts._reserve / _release (`tracker`) to see every reservation.
"""

import importlib.util
import json
import subprocess
from collections import Counter
from functools import partial
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from chess_engine import selfplay_gen
from chess_engine.inference import policy_value_eval
from chess_engine.model.model import ChessModel
from chess_engine.search import lockstep, mcts
from chess_engine.search.mcts import (_check_tree, _grouped_sims, drive, pick_move,
                                      root_visit_policy, run_search, search_coroutine, subtree)

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parent.parent
PRE_C4 = "95b9ae5"  # the commit before C4: items 1 and 2 of the plan
KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"
ONE_MOVE = "k7/8/1K6/8/8/8/8/R7 b - - 0 1"        # black in check: Kb8 only
MATE_IN_1 = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"  # Ra8#
SHUFFLE = ("Nf3", "Nf6", "Ng1", "Ng8")


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def _board(*sans, fen=None):
    board = chess.Board(fen) if fen else chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def _per_board(model, boards, device, prior_temp=1.0):
    """gate_6b's identity stub: each board gets the batch-1 evaluator's output."""
    return [policy_value_eval(model, b, device, prior_temp) for b in boards]


def _answer(net, request):
    """The outputs for one request of a search: a tuple or a list request."""
    if isinstance(request, list):
        return _per_board(net, [b for b, _ in request], CPU)
    return policy_value_eval(net, request[0], CPU)


class Tracker:
    """Every node a reservation ever touched (kept alive; its VL list holds
    the edges'), the trails reserved now, and the most reserved at once. A
    trail is [(node, edge index), ...]."""

    def __init__(self):
        self.touched, self.trails, self.max_pending = {}, [], 0

    def reserve(self, trail):
        for node, _ in trail:
            self.touched[id(node)] = node
        self.trails.append(trail)
        self.max_pending = max(self.max_pending, len(self.trails))
        for node, i in trail:  # the counters match the live reservations
            assert node.VL[i] == sum(any(n is node and j == i for n, j in t)
                                     for t in self.trails)

    def release(self, trail):
        self.trails.remove(trail)

    def holds(self, root):
        """Does the search of `root` hold a reservation now?"""
        return any(trail[0][0] is root for trail in self.trails)

    def assert_clear(self):
        assert self.trails == []
        assert all(vl == 0 for node in self.touched.values() for vl in node.VL)
        assert all(node.vl_n == 0 for node in self.touched.values())


@pytest.fixture
def tracker(monkeypatch):
    t = Tracker()
    real_reserve, real_release = mcts._reserve, mcts._release

    def reserve(trail):
        real_reserve(trail)
        t.reserve(trail)

    def release(trail):
        real_release(trail)
        t.release(trail)

    monkeypatch.setattr(mcts, "_reserve", reserve)
    monkeypatch.setattr(mcts, "_release", release)
    return t


# 1. vl_k == 1 is the search of the commit before C4 ---------------------------

@pytest.fixture(scope="module")
def pre_c4(tmp_path_factory):
    """PRE_C4's chess_engine/search/mcts.py as a module, from git."""
    try:
        src = subprocess.run(["git", "show", f"{PRE_C4}:chess_engine/search/mcts.py"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {PRE_C4} is not in this clone (shallow checkout)")
    path = tmp_path_factory.mktemp("pre_c4") / "mcts_pre_c4.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("mcts_pre_c4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not hasattr(module, "_grouped_steps")  # really the search before C4
    return module


IDENTITY_BOARDS = [
    lambda: _board(),
    lambda: _board("e4", "e5", "Nf3"),
    lambda: _board(*(SHUFFLE + SHUFFLE[:3])),  # Ng8 makes a threefold: repetition draws
    lambda: _board(fen=MATE_IN_1),             # terminal leaves
    lambda: _board(fen=KQK),
]


def _game(mod, board, plies, seed, reuse, rep, eps, sims=16, vl=None):
    """A few moves of one game as a run_lockstep game: yields (board, search
    kwargs, 0), receives the root. -> per ply (root rows, pi). The move is
    sampled for 2 plies, then the argmax (mod's pick_move / subtree)."""
    board, gen = board.copy(), torch.Generator().manual_seed(seed)
    node, rows = None, []
    for ply in range(plies):
        if board.is_game_over():
            break
        kw = dict(num_simulations=sims, dirichlet_eps=eps, generator=gen,
                  repetition_draws=rep, reuse_root=node, **(vl or {}))
        root = yield board, kw, 0
        rows.append(([(m.uci(), e.n, e.w, e.p) for m, e in root.children.items()],
                     sorted((m.uci(), p) for m, p in mod.root_visit_policy(root).items())))
        move = mod.pick_move(root, 1.0 if ply < 2 else 0.0, gen)
        node = mod.subtree(root, [move]) if reuse else None
        board.push(move)
    return rows


def _sequential(game, search, net):
    """Play a _game with `search` (a run_search) on CPU. -> its result."""
    try:
        board, kw, _ = next(game)
    except StopIteration as done:
        return done.value
    while True:
        root = search(net, board, CPU, **kw)
        try:
            board, kw, _ = game.send(root)
        except StopIteration as done:
            return done.value


def _stub_submit(model, boards, device):
    return model, list(boards), device


def _stub_collect(handle, prior_temp):
    return _per_board(*handle, prior_temp)


@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "reuse"])
@pytest.mark.parametrize("rep", [True, False], ids=["rep_on", "rep_off"])
def test_vl_k1_equals_the_search_before_c4(net, pre_c4, reuse, rep):
    """Sequential (run_search) and lockstep (halves 1 and 2, per-board stub)
    at vl_k == 1 give root stats and pi equal to PRE_C4's sequential search,
    Dirichlet on with seeded generators."""
    starts = [(i, partial(_game, pre_c4, make(), 6, i, reuse, rep, 0.25))
              for i, make in enumerate(IDENTITY_BOARDS)]
    with torch.no_grad():
        want = {i: _sequential(make(), pre_c4.run_search, net) for i, make in starts}
        got = {i: _sequential(partial(_game, mcts, IDENTITY_BOARDS[i](), 6, i, reuse, rep,
                                      0.25)(), run_search, net) for i, _ in starts}
        assert got == want
        new_starts = [(i, partial(_game, mcts, make(), 6, i, reuse, rep, 0.25))
                      for i, make in enumerate(IDENTITY_BOARDS)]
        for halves in (1, 2):
            got = lockstep.run_lockstep(new_starts, (net,), CPU, 1.0, 3, evaluate=_per_board,
                                        halves=halves, submit=_stub_submit,
                                        collect=_stub_collect)
            assert got == want, halves
    assert sum(len(rows) for rows in want.values()) >= 20


def test_vl_k1_never_touches_a_counter(net, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("a virtual-loss path ran at vl_k == 1")

    for name in ("_reserve", "_release", "_select_vl", "_grouped_steps"):
        monkeypatch.setattr(mcts, name, boom)
    board = _board("e4")
    with torch.no_grad():
        root = run_search(net, board, CPU, num_simulations=20)
        _check_tree(root)
        starts = [(0, partial(_game, mcts, board, 3, 0, True, True, 0.25))]
        lockstep.run_lockstep(starts, (net,), CPU, 1.0, 1, evaluate=_per_board)
    assert root.vl_collisions == 0


# 2. Invariants after every step and every search, vl_k 4 ---------------------

@pytest.fixture
def audit(monkeypatch, tracker):
    """Wrap the search internals for full lockstep self-play at vl_k 4:
    `_check_tree` at every step boundary (a vl walk while its search holds
    no reservation: the step before it is fully backed up; other searches
    may hold theirs, in their own trees) and after every search, plus the
    backup and expansion counts. -> the counters (a Counter) and the tracker."""
    c = Counter()
    first_sum = {}  # id(root) -> (root, sum_n at its search's first walk)
    real_descend, real_backup = mcts._descend, mcts._backup
    real_expand, real_pi = mcts._expand_with, selfplay_gen.root_visit_policy

    def descend(root, board, c_puct, path, vl=False):
        first_sum.setdefault(id(root), (root, root.sum_n))
        if vl and not tracker.holds(root):
            _check_tree(root)
            c["step_checks"] += 1
        return real_descend(root, board, c_puct, path, vl)

    def backup(trail, value):
        c["backups"] += 1
        node, i = trail[-1]
        c["terminal_backups"] += node.child[i].terminal is not None
        c[("root_backups", id(trail[0][0]))] += 1
        real_backup(trail, value)

    def expand(node, priors):
        c["expanded"] += 1
        real_expand(node, priors)

    def pi(root):  # selfplay_gen reads pi right after each search
        _check_tree(root)
        assert root.sum_n == c["sims"]
        start = first_sum.pop(id(root))[1]
        assert c.pop(("root_backups", id(root)), 0) == c["sims"] - start
        c["searches"] += 1
        return real_pi(root)

    def evaluate(model, boards, device, prior_temp):
        c["positions"] += len(boards)
        c["calls"] += 1
        return _per_board(model, boards, device, prior_temp)

    real_search = lockstep.search_coroutine

    def search(board, **kw):
        c["fresh_roots"] += kw.get("reuse_root") is None
        return real_search(board, **kw)

    monkeypatch.setattr(mcts, "_descend", descend)
    monkeypatch.setattr(mcts, "_backup", backup)
    monkeypatch.setattr(mcts, "_expand_with", expand)
    monkeypatch.setattr(selfplay_gen, "root_visit_policy", pi)
    monkeypatch.setattr(selfplay_gen, "policy_value_eval_batch", evaluate)
    monkeypatch.setattr(lockstep, "search_coroutine", search)
    return c


def _cfg(**kw):
    cfg = dict(sims=12, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
               temp_plies=4, max_plies=40, start_fen=KQK, repetition_draws=True,
               vl_k=4, vl_frac=1.0)
    cfg.update(kw)
    return cfg


@pytest.mark.parametrize("vl_frac", [1.0, 0.6])
@pytest.mark.parametrize("tree_reuse", [False, True], ids=["fresh", "reuse"])
def test_invariants_over_full_lockstep_games(net, audit, tracker, tree_reuse, vl_frac):
    cfg = _cfg(tree_reuse=tree_reuse, vl_frac=vl_frac)
    audit["sims"] = cfg["sims"]
    hist, tally = Counter(), Counter()
    with torch.no_grad():
        arrays = selfplay_gen.play_chunk_lockstep(net, CPU, range(8), 0, cfg, 4, hist,
                                                  tally=tally)
    stats = dict(zip(selfplay_gen.STATS_FIELDS, arrays["stats"].tolist()))
    assert stats["games_kept"] + stats["capped"] == 8 and stats["games_kept"] >= 1
    tracker.assert_clear()
    # every evaluated leaf was expanded and backed up once; terminals at once
    assert audit["backups"] == audit["expanded"] + audit["terminal_backups"]
    assert audit["positions"] == audit["expanded"] + audit["fresh_roots"]
    assert not any(isinstance(k, tuple) for k in audit)  # every search was audited
    assert audit["searches"] >= 8 and audit["step_checks"] >= audit["searches"]
    # not vacuous: real groups, terminals inside the search, bigger calls
    assert tracker.max_pending >= 2 and audit["terminal_backups"] >= 1
    assert max(hist) > 4 and sum(b * n for b, n in hist.items()) == audit["positions"]
    pi_sums = np.add.reduceat(arrays["pi_prob"], arrays["pi_off"][:-1]) if len(
        arrays["z"]) else np.ones(1)
    assert np.all(np.abs(pi_sums - 1.0) < 1e-4)
    assert tally["vl_collisions"] >= 0


def test_real_batches_complete(net, tracker):
    """No stub: real CPU forwards of the flattened positions."""
    hist = Counter()
    with torch.no_grad():
        arrays = selfplay_gen.play_chunk_lockstep(net, CPU, range(4), 1,
                                                  _cfg(tree_reuse=True), 2, hist)
    assert arrays["stats"][0] + arrays["stats"][1] == 4 and max(hist) > 2
    tracker.assert_clear()


# 3. Exit paths -----------------------------------------------------------------

def test_collision_ends_the_step(net, tracker):
    """One legal move: walk 2 reaches walk 1's pending leaf. The step yields
    one leaf, the collision is counted, nothing stays reserved."""
    board = _board(fen=ONE_MOVE)
    search = search_coroutine(board, num_simulations=2, vl_k=4, batched=True)
    request = next(search)
    assert request[1] is False  # the root request stays a single tuple
    request = search.send(_answer(net, request))
    assert isinstance(request, list) and len(request) == 1
    (trail,) = tracker.trails
    root, i = trail[0]
    assert root.vl_n == 1 and root.VL[i] == 1 and len(trail) == 1
    request = search.send(_answer(net, request))  # step 2: one walk under Kb8
    assert isinstance(request, list) and len(request) == 1
    with pytest.raises(StopIteration) as done:
        search.send(_answer(net, request))
    assert done.value.value is root and root.vl_collisions == 1 and root.sum_n == 2
    _check_tree(root)
    tracker.assert_clear()


def test_terminal_walks_count_toward_vl_k(tracker, monkeypatch):
    """Mate in one, the mate second in prior, vl_k 4, 10 sims. Step 1: walk 1
    reserves the decoy, walks 2-4 mate and back up at once; terminal walks
    use up the step's 4, so the step yields the decoy alone with 3
    simulations done. Steps 2 (4 mates) and 3 (2 mates, the budget) have no
    pending leaf: they yield nothing, and the search ends at the send that
    answers step 1."""
    board = _board(fen=MATE_IN_1)
    mate, decoy = board.parse_san("Ra8#"), board.parse_san("Kf1")
    moves = list(board.legal_moves)
    rest = 0.1 / (len(moves) - 2)
    priors = {m: 0.6 if m == decoy else 0.3 if m == mate else rest for m in moves}
    walks, real_descend = [], mcts._descend

    def descend(*args, **kw):
        walks.append(len(tracker.trails))  # pending walks when this one starts
        return real_descend(*args, **kw)

    monkeypatch.setattr(mcts, "_descend", descend)
    search = search_coroutine(board, num_simulations=10, vl_k=4, repetition_draws=False,
                              batched=True)
    next(search)
    request = search.send((priors, 0.0))
    assert isinstance(request, list) and len(request) == 1
    assert request[0][0].fen() == _board("Kf1", fen=MATE_IN_1).fen()
    assert len(walks) == 4  # vl_k walks, then the yield
    (trail,) = tracker.trails
    root = trail[0][0]
    assert root.sum_n == 3 and root.children[mate].n == 3 and root.children[mate].w == 3.0
    assert root.children[mate].vl == 0 and root.children[decoy].vl == 1 and root.vl_n == 1
    with pytest.raises(StopIteration) as done:
        search.send([({m: 1.0 / 20 for m in request[0][0].legal_moves}, 0.5)])
    assert done.value.value is root and root.sum_n == 10 and root.children[mate].n == 9
    assert root.children[decoy].n == 1 and root.children[decoy].w == -0.5
    assert walks == [0, 1, 1, 1] + [0] * 6 and tracker.max_pending == 1
    _check_tree(root)
    tracker.assert_clear()


def _grouped_request(net, board, **kw):
    search = search_coroutine(board, num_simulations=12, vl_k=4, batched=True, **kw)
    request = search.send(_answer(net, next(search)))
    assert isinstance(request, list) and len(request) == 4
    return search


def test_close_mid_step_clears_the_counters(net, tracker):
    search = _grouped_request(net, _board("e4"))
    assert len(tracker.trails) == 4
    search.close()
    tracker.assert_clear()


def test_exception_at_the_yield_clears_the_counters(net, tracker):
    search = _grouped_request(net, _board("e4"))
    with pytest.raises(RuntimeError, match="evaluator"):
        search.throw(RuntimeError("evaluator"))
    tracker.assert_clear()


def test_wrong_output_count_clears_the_counters(net, tracker):
    search = _grouped_request(net, _board("e4"))
    with pytest.raises(ValueError, match="3 outputs for 4"):
        search.send([(None, 0.0)] * 3)
    tracker.assert_clear()


def _vl_games(n, sims=12):
    return [(i, partial(_game, mcts, _board("e4"), 4, i, True, True, 0.25, sims,
                        dict(vl_k=4))) for i in range(n)]


@pytest.mark.parametrize("halves", [1, 2])
def test_evaluator_error_through_the_driver_clears_the_counters(net, tracker, halves):
    """The third call raises while every search holds reservations: the
    driver closes them, so no counter stays set, even while the traceback
    (which keeps the driver's frames and searches alive) is still held."""
    calls, pending_at_raise = [], []

    def evaluate(model, boards, device, prior_temp=1.0):
        calls.append(len(boards))
        if len(calls) == 3:
            pending_at_raise.append(len(tracker.trails))
            raise RuntimeError("boom")
        return _per_board(model, boards, device, prior_temp)

    with torch.no_grad(), pytest.raises(RuntimeError, match="boom") as excinfo:
        lockstep.run_lockstep(_vl_games(4), (net,), CPU, 1.0, 4, evaluate=evaluate,
                              halves=halves, submit=_stub_submit,
                              collect=lambda h, t: evaluate(*h, t))
    assert pending_at_raise[0] >= 4 and excinfo.tb is not None
    tracker.assert_clear()


# 4. Refusals ---------------------------------------------------------------------

def test_drive_and_run_search_refuse_vl(net, tracker):
    calls = []

    def evaluate(board, need_value):
        calls.append(board)
        return policy_value_eval(net, board, CPU)

    with pytest.raises(ValueError, match="lockstep driver only"):
        drive(search_coroutine(_board("e4"), num_simulations=12, vl_k=4), evaluate)
    assert calls == []  # refused on the first next(), before the root request
    tracker.assert_clear()
    with pytest.raises(ValueError, match="vl_k must be 1"):
        run_search(net, _board("e4"), CPU, num_simulations=12, vl_k=4)
    with pytest.raises(ValueError, match="vl_k must be 1"):
        selfplay_gen.play_one_game(net, CPU, 0, _cfg())


def test_drive_refuses_vl_even_without_a_request(tracker):
    """A reused mate-in-one root whose new walks all mate makes no request at
    all (no list could give it away); drive still refuses vl_k 4, on the
    first next(), and the root is untouched. Control: vl_k 1 really passes
    through drive without a request, and so does vl_k 4 with batched=True."""
    board = _board(fen=MATE_IN_1)
    mate = board.parse_san("Ra8#")
    moves = list(board.legal_moves)
    priors = {m: 0.9 if m == mate else 0.1 / (len(moves) - 1) for m in moves}
    calls = []

    def evaluate(b, need_value):
        calls.append(b.fen())
        return dict(priors), 0.0

    root = drive(search_coroutine(board, num_simulations=5, repetition_draws=False), evaluate)
    assert calls == [board.fen()] and root.sum_n == root.children[mate].n == 5
    with pytest.raises(ValueError, match="lockstep driver only"):
        drive(search_coroutine(board, num_simulations=9, repetition_draws=False,
                               reuse_root=root, vl_k=4), evaluate)
    assert root.sum_n == 5
    assert drive(search_coroutine(board, num_simulations=9, repetition_draws=False,
                                  reuse_root=root), evaluate) is root
    with pytest.raises(StopIteration):
        next(search_coroutine(board, num_simulations=13, repetition_draws=False,
                              reuse_root=root, vl_k=4, batched=True))
    assert calls == [board.fen()] and root.sum_n == root.children[mate].n == 13
    _check_tree(root)
    tracker.assert_clear()


@pytest.mark.parametrize("kw", [dict(vl_k=0), dict(vl_frac=0.0), dict(vl_frac=1.5),
                                dict(vl_k=4, vl_frac=-0.1)])
def test_search_coroutine_refuses_bad_vl(kw):
    with pytest.raises(ValueError, match="vl_k"):
        next(search_coroutine(_board(), **kw))


@pytest.fixture(scope="module")
def model_path(tmp_path_factory, net):
    path = tmp_path_factory.mktemp("model") / "model.pth"
    torch.save(net.state_dict(), path)
    return str(path)


def _argv(model_path, out_dir, **kw):
    opts = dict(games=4, chunk=2, sims=4, workers=1, seed=0, start_fen=KQK)
    opts.update(kw)
    argv = ["--model", model_path, "--out-dir", str(out_dir)]
    for key, value in opts.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


@pytest.mark.parametrize("kw, msg", [
    (dict(vl_k=4), "--vl-k > 1 needs --lockstep on"),
    (dict(vl_k=4, lockstep="off"), "--vl-k > 1 needs --lockstep on"),
    (dict(vl_k=0, lockstep="on"), "--vl-k (0) must be >= 1"),
    (dict(vl_k=4, lockstep="on", vl_frac=0), "--vl-frac (0.0) must be in (0, 1]"),
    (dict(vl_k=4, lockstep="on", vl_frac=1.5), "--vl-frac (1.5) must be in (0, 1]"),
    (dict(vl_frac=float("nan")), "--vl-frac (nan) must be in (0, 1]"),
])
def test_cli_refuses(model_path, tmp_path, capsys, kw, msg):
    out = tmp_path / "x"
    assert selfplay_gen.main(_argv(model_path, out, **kw)) == 1
    assert msg in capsys.readouterr().err
    assert not out.exists()


def test_cli_vl_reaches_the_search_and_meta(model_path, tmp_path, monkeypatch):
    seen = []
    real = lockstep.search_coroutine

    def search(board, **kw):
        seen.append((kw["vl_k"], kw["vl_frac"]))
        return real(board, **kw)

    monkeypatch.setattr(lockstep, "search_coroutine", search)
    out = tmp_path / "sp"
    argv = _argv(model_path, out, lockstep="on", lockstep_games=2, vl_k=4, vl_frac=0.6,
                 sims=8)
    assert selfplay_gen.main(argv) == 0  # real CPU forwards
    assert seen and set(seen) == {(4, 0.6)}
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["vl_k"] == 4 and meta["args"]["vl_frac"] == 0.6
    assert isinstance(meta["vl_collisions"], int) and meta["vl_collisions"] >= 0
    assert meta["games_kept"] + meta["capped"] == 4
    assert max(int(b) for b in meta["batch_hist"]) > 2  # groups: more positions than games
    assert selfplay_gen.main(argv) == 0  # resume: every part exists
    assert selfplay_gen.main(_argv(model_path, out, lockstep="on", lockstep_games=2,
                                   vl_k=4, vl_frac=1.0, sims=8)) == 1  # locked


def test_cli_defaults_and_old_meta(model_path, tmp_path):
    args = selfplay_gen.parse_args(_argv(model_path, tmp_path / "x"))
    assert (args.vl_k, args.vl_frac) == (1, 1.0)
    assert "vl_collisions" in selfplay_gen.DONE_KEYS
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out, lockstep="on", lockstep_games=2)) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["vl_collisions"] == 0
    for key in ("vl_k", "vl_frac"):  # a run from before the flags refuses to resume
        old = json.loads((out / "meta.json").read_text())
        changed = json.loads(json.dumps(old))
        del changed["args"][key]
        (out / "meta.json").write_text(json.dumps(changed))
        assert selfplay_gen.main(_argv(model_path, out, lockstep="on", lockstep_games=2)) == 1
        (out / "meta.json").write_text(json.dumps(old))


# 5. vl_frac: grouped and single simulations --------------------------------------

@pytest.mark.parametrize("new, frac, want", [(10, 0.6, 6), (100, 0.6, 60), (10, 1.0, 10),
                                             (37, 0.6, 23), (1, 0.01, 1), (7, 0.5, 4),
                                             (3, 0.3, 1), (100, 0.07, 7), (1, 1e-10, 1),
                                             (10, 0.60000000001, 7), (100, 0.14, 14)])
def test_grouped_sims(new, frac, want):
    assert _grouped_sims(new, frac) == want


def _requests(net, board, sims, **kw):
    """Drive one vl search by hand. -> (root, list sizes, single leaf requests)."""
    search = search_coroutine(board, num_simulations=sims, vl_k=4, batched=True, **kw)
    sizes, singles = [], 0
    try:
        request = next(search)
        while True:
            if isinstance(request, list):
                sizes.append(len(request))
            elif request[1]:
                singles += 1
            request = search.send(_answer(net, request))
    except StopIteration as done:
        return done.value, sizes, singles


@pytest.mark.parametrize("frac, grouped", [(0.6, 6), (1.0, 10)])
def test_vl_frac_splits_the_simulations(net, tracker, frac, grouped):
    """The opening, 10 sims (no terminal is reachable): the first `grouped`
    are in steps of at most 4, the rest single requests."""
    with torch.no_grad():
        root, sizes, singles = _requests(net, _board(), 10, vl_frac=frac)
    assert sum(sizes) == grouped and singles == 10 - grouped
    assert max(sizes) <= 4 and sizes[0] == 4
    assert root.sum_n == 10
    _check_tree(root)
    tracker.assert_clear()


def test_vl_frac_counts_new_simulations_under_reuse(net, tracker):
    board = _board("e4")
    with torch.no_grad():
        first = run_search(net, board, CPU, num_simulations=30, repetition_draws=False)
        move = pick_move(first, 0.0)
        reuse = subtree(first, [move])
        board.push(move)
        carried = reuse.sum_n
        assert 1 <= carried < 30
        root, sizes, singles = _requests(net, board, 40, vl_frac=0.6, reuse_root=reuse,
                                         repetition_draws=False)
    new = 40 - carried
    assert root is reuse and root.sum_n == 40
    assert sum(sizes) == _grouped_sims(new, 0.6) and singles == new - sum(sizes)
    _check_tree(root)
    tracker.assert_clear()


# 6. The driver with list requests ------------------------------------------------

def _fake_search(board, sizes=(1,), **kw):
    """Yields one request per entry of `sizes`: 0 = a single tuple, k = a list
    of k; returns what it received."""
    got = []
    for j, size in enumerate(sizes):
        if size:
            out = yield [(f"{board}#{j}.{i}", True) for i in range(size)]
        else:
            out = yield f"{board}#{j}", True
        got.append(out)
    return got


def _fake_game(name, sizes):
    root = yield name, {"sizes": sizes}, 0
    return root


def test_driver_flattens_and_splits(monkeypatch):
    monkeypatch.setattr(lockstep, "search_coroutine", _fake_search)
    calls, hist = [], Counter()

    def evaluate(model, boards, device, prior_temp):
        calls.append(list(boards))
        return [("out", b) for b in boards]

    starts = [("A", partial(_fake_game, "A", (0, 3))), ("B", partial(_fake_game, "B", (2, 0))),
              ("C", partial(_fake_game, "C", (0,)))]
    out = lockstep.run_lockstep(starts, ("m",), "cpu", 1.0, 3, hist, evaluate=evaluate)
    assert calls == [["A#0", "B#0.0", "B#0.1", "C#0"], ["A#1.0", "A#1.1", "A#1.2", "B#1"]]
    assert hist == Counter({4: 2})
    assert out["A"] == [("out", "A#0"), [("out", f"A#1.{i}") for i in range(3)]]
    assert out["B"] == [[("out", "B#0.0"), ("out", "B#0.1")], ("out", "B#1")]


def test_driver_checks_the_count_of_positions(monkeypatch):
    sends = []

    def search(board, **kw):
        sends.append(board)
        return (yield from _fake_search(board, **kw))

    monkeypatch.setattr(lockstep, "search_coroutine", search)
    short = lambda boards: [None] * (len(boards) - 1)  # noqa: E731
    starts = [("A", partial(_fake_game, "A", (2, 0))), ("B", partial(_fake_game, "B", (0,)))]
    with pytest.raises(ValueError, match="2 outputs for 3 positions"):
        lockstep.run_lockstep(starts, ("m",), "cpu", 1.0, 2,
                              evaluate=lambda m, boards, d, t: short(boards))
    with pytest.raises(ValueError, match="1 outputs for 2 positions"):  # A alone in half 0
        lockstep.run_lockstep(starts, ("m",), "cpu", 1.0, 2, halves=2,
                              submit=lambda m, boards, d: list(boards),
                              collect=lambda h, t: short(h))
    assert sends == ["A", "B", "A", "B"]  # searches started, none received an output


@pytest.mark.parametrize("tree_reuse", [False, True], ids=["fresh", "reuse"])
def test_halves_two_equal_one_batch_at_vl_k4(net, monkeypatch, tracker, tmp_path, tree_reuse):
    """Per-board stub: each search is the same under either loop, so the
    parts are byte-identical; halves=2 calls hold groups of positions."""
    monkeypatch.setattr(selfplay_gen, "policy_value_eval_batch", _per_board)
    monkeypatch.setattr(selfplay_gen, "submit_policy_value_batch", _stub_submit)
    monkeypatch.setattr(selfplay_gen, "collect_policy_value_batch", _stub_collect)
    cfg = _cfg(tree_reuse=tree_reuse, vl_frac=0.6)
    parts, hists = [], []
    for halves in (1, 2):
        hist = Counter()
        with torch.no_grad():
            arrays = selfplay_gen.play_chunk_lockstep(net, CPU, range(8), 0, cfg, 4, hist,
                                                      halves=halves)
        path = tmp_path / f"h{halves}.npz"
        selfplay_gen.write_part(arrays, str(path))
        parts.append(path.read_bytes())
        hists.append(hist)
    assert parts[0] == parts[1]
    assert max(hists[1]) > 2  # more positions than the half's 2 games
    tracker.assert_clear()
