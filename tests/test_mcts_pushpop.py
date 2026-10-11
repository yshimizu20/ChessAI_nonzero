"""The search's board ownership under push/pop (mcts.search_coroutine): one
private copy per search, each simulation pushes down it and pops back to the
root in a `finally`. The caller's board never changes (also when the
evaluator raises or the coroutine is closed), the private board is back at
the root after every simulation, and searches equal a reference that copies
the board once per simulation (the pre-push/pop code)."""

import math
import random

import chess
import pytest

from chess_engine.search import mcts


def _midgame(seed=0, plies=30):
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(plies):
        board.push(rng.choice(list(board.legal_moves)))
    return board


def _evaluate(board, need_value):
    """Deterministic, board-dependent priors and value (no net)."""
    moves = list(board.legal_moves)
    h = hash(board._transposition_key()) % 1000 / 1000
    w = [1.0 + ((i * 7919 + int(h * 1000)) % 13) for i in range(len(moves))]
    t = sum(w)
    return {m: x / t for m, x in zip(moves, w)}, math.sin(h * 6.28)


def _snapshot(board):
    return board.fen(), list(board.move_stack), len(board._stack)


@pytest.mark.parametrize("rep", [True, False])
def test_private_board_back_at_root_after_every_simulation(monkeypatch, rep):
    board = _midgame()
    before = _snapshot(board)
    real_descend, starts = mcts._descend, []

    def descend(root, b, c_puct, path):  # every simulation starts at the root
        assert _snapshot(b) == before
        starts.append(1)
        return real_descend(root, b, c_puct, path)

    monkeypatch.setattr(mcts, "_descend", descend)
    search = mcts.search_coroutine(board, num_simulations=60, repetition_draws=rep)
    leaf, need = next(search)
    assert leaf is board and not need  # the root request is the caller's board
    leaves = []
    try:
        while True:
            out = _evaluate(leaf, need)
            leaf, need = search.send(out)
            if leaves:
                assert leaf is leaves[0]  # one private board for the whole search
            leaves.append(leaf)
            assert leaf is not board
            assert leaf.move_stack[:len(board.move_stack)] == board.move_stack
    except StopIteration:
        pass
    assert _snapshot(board) == before
    assert _snapshot(leaves[0]) == before  # popped back to the root
    assert len(starts) == 60


class Boom(Exception):
    pass


@pytest.mark.parametrize("how", ["close", "throw"])
def test_caller_board_unchanged_on_close_and_throw(how):
    board = _midgame(seed=1)
    before = _snapshot(board)
    search = mcts.search_coroutine(board, num_simulations=40)
    leaf, need = next(search)
    for _ in range(5):
        leaf, need = search.send(_evaluate(leaf, need))
    private = leaf
    assert len(private.move_stack) > len(board.move_stack)  # at a leaf now
    if how == "close":
        search.close()
    else:
        with pytest.raises(Boom):
            search.throw(Boom())
    assert _snapshot(board) == before
    assert _snapshot(private) == before  # the finally popped it back


def test_run_search_evaluator_raises_leaves_board(monkeypatch):
    board = _midgame(seed=2)
    before = _snapshot(board)
    calls = []

    def evaluator(model, device, prior_temp=1.0, value_model=None, prior_reshape=None):
        def evaluate(b, need):
            calls.append(1)
            if len(calls) == 7:
                raise Boom()
            return _evaluate(b, need)
        return evaluate

    monkeypatch.setattr(mcts, "_single_evaluator", evaluator)
    with pytest.raises(Boom):
        mcts.run_search(None, board, None, num_simulations=30)
    assert _snapshot(board) == before


def test_drive_evaluator_raises_restores_private_board():
    """An evaluator that raises inside drive abandons the search: the
    generator is closed when its last reference goes (CPython refcounting),
    and its finally pops the private board back to the root."""
    board = _midgame(seed=1)
    before = _snapshot(board)
    seen = []

    def evaluate(b, need):
        seen.append(b)
        if len(seen) == 6:
            assert len(b.move_stack) > len(board.move_stack)  # at a leaf
            raise Boom()
        return _evaluate(b, need)

    with pytest.raises(Boom):
        mcts.drive(mcts.search_coroutine(board, num_simulations=40), evaluate)
    assert _snapshot(board) == before
    assert seen[5] is not board and _snapshot(seen[5]) == before


def _reference_search(board, num_simulations, c_puct, repetition_draws, evaluate=_evaluate):
    """search_coroutine before push/pop: a fresh board.copy() per simulation."""
    root = mcts._Node()
    priors, _ = evaluate(board, False)
    for m, p in priors.items():
        root.children[m] = mcts._Edge(p)
    root.expanded = True
    pre_root = mcts._pre_root_counts(board) if repetition_draws else None
    key = board._transposition_key() if repetition_draws else None
    for _ in range(num_simulations):
        b = board.copy()
        path = mcts._Path(pre_root, key) if repetition_draws else None
        trail, leaf = mcts._descend(root, b, c_puct, path)
        if leaf.terminal is not None:
            mcts._backup(trail, leaf.terminal)
        else:
            priors, value = evaluate(b, True)
            mcts._expand_with(leaf, priors)
            mcts._backup(trail, value)
    return root


def _stats(node):
    return [(m.uci(), e.n, e.w, e.p, _stats(e.child) if e.child else None)
            for m, e in node.children.items()]


def _shuffle_board():
    """The start position after Nf3 Nf6 Ng1 Ng8 twice: positions one and two
    plies down already occurred twice, so with knight moves favoured
    (_knight_evaluate) the search reaches threefold repetitions near the root."""
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        board.push_uci(uci)
    return board


def _knight_evaluate(board, need_value):
    moves = list(board.legal_moves)
    w = [20.0 if board.piece_type_at(m.from_square) == chess.KNIGHT else 1.0 for m in moves]
    t = sum(w)
    return {m: x / t for m, x in zip(moves, w)}, 0.1 * math.cos(len(board.move_stack))


CASES = {"seed0": (lambda: _midgame(seed=0, plies=20), _evaluate),
         "seed3": (lambda: _midgame(seed=3, plies=23), _evaluate),
         "seed4": (lambda: _midgame(seed=4, plies=24), _evaluate),
         "shuffle": (_shuffle_board, _knight_evaluate)}


def _terminals(node, rep_only=False):
    return sum((e.child.terminal is not None and (not rep_only or mcts._is_repetition_draw(e.child)))
               + _terminals(e.child, rep_only)
               for e in node.children.values() if e.child)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("rep", [True, False])
def test_equals_copy_per_simulation_reference(case, rep):
    make, evaluate = CASES[case]
    board = make()
    got = mcts.drive(mcts.search_coroutine(board, num_simulations=400, repetition_draws=rep),
                     evaluate)
    want = _reference_search(board, 400, 1.5, rep, evaluate)
    assert _stats(got) == _stats(want)


def test_reference_cases_reach_terminals():
    """The cases above exercise the terminal pop paths: a game-end terminal
    in seed0, repetition-draw terminals in shuffle with the rule on."""
    def root(case, rep):
        make, evaluate = CASES[case]
        return mcts.drive(mcts.search_coroutine(make(), num_simulations=400,
                                                repetition_draws=rep), evaluate)
    assert _terminals(root("seed0", False)) > 0
    assert _terminals(root("shuffle", True), rep_only=True) > 0
