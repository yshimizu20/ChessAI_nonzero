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
def test_private_board_back_at_root_after_every_simulation(rep):
    board = _midgame()
    before = _snapshot(board)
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


class Boom(Exception):
    pass


@pytest.mark.parametrize("how", ["raise", "close", "throw"])
def test_caller_board_unchanged_on_exception_and_close(how):
    board = _midgame(seed=1)
    before = _snapshot(board)
    search = mcts.search_coroutine(board, num_simulations=40)
    leaf, need = next(search)
    for _ in range(5):
        leaf, need = search.send(_evaluate(leaf, need))
    private = leaf
    assert len(private.move_stack) > len(board.move_stack)  # at a leaf now
    if how == "raise":  # the driver's evaluator raises: the search is abandoned
        with pytest.raises(Boom):
            raise Boom()
        assert _snapshot(board) == before
        del search  # garbage collection closes it (GeneratorExit at the yield)
    elif how == "close":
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

    def evaluator(model, device, prior_temp=1.0, value_model=None):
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


def _reference_search(board, num_simulations, c_puct, repetition_draws):
    """search_coroutine before push/pop: a fresh board.copy() per simulation."""
    root = mcts._Node()
    priors, _ = _evaluate(board, False)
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
            priors, value = _evaluate(b, True)
            mcts._expand_with(leaf, priors)
            mcts._backup(trail, value)
    return root


def _stats(node):
    return [(m.uci(), e.n, e.w, e.p, _stats(e.child) if e.child else None)
            for m, e in node.children.items()]


@pytest.mark.parametrize("seed", [0, 3, 4])
@pytest.mark.parametrize("rep", [True, False])
def test_equals_copy_per_simulation_reference(seed, rep):
    board = _midgame(seed=seed, plies=20 + seed)
    got = mcts.drive(mcts.search_coroutine(board, num_simulations=200, repetition_draws=rep),
                     _evaluate)
    want = _reference_search(board, 200, 1.5, rep)
    assert _stats(got) == _stats(want)
