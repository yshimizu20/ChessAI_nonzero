"""Tests for the MCTS repetition rule (chess_engine/search/mcts.py,
repetition_draws): a repeated position below the root is scored as a draw.

A stub *model* cannot say "Black is winning" (its input is canonical, side to
move only), so these tests monkeypatch `mcts.policy_value_eval` with a function
of the board itself: priors over the legal moves and a value that can depend
on the side to move.
"""

import chess
import pytest
import torch

from chess_engine.search import mcts
from chess_engine.search.mcts import _Path, _pre_root_counts, run_search, select_mcts_move

DEVICE = torch.device("cpu")
SHUFFLE = ("Nf3", "Nf6", "Ng1", "Ng8")


def _board(*sans):
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def _stub(monkeypatch, value_for_black):
    """Uniform priors; value +value_for_black with Black to move, the negation
    with White to move (so it is one consistent evaluation of the game)."""
    def fake(model, board, device, prior_temp=1.0, prior_reshape=None):
        moves = list(board.legal_moves)
        v = value_for_black if board.turn == chess.BLACK else -value_for_black
        return {m: 1.0 / len(moves) for m in moves}, v

    monkeypatch.setattr(mcts, "policy_value_eval", fake)


def _stub_cycle(monkeypatch):
    """~0.999 of the prior on the knight-shuffle move of the moment (Nf3, Nf6,
    Ng1, Ng8 in turn, by ply from an empty stack), value 0 everywhere."""
    def fake(model, board, device, prior_temp=1.0, prior_reshape=None):
        want = board.parse_san(SHUFFLE[len(board.move_stack) % 4])
        moves = list(board.legal_moves)
        rest = 0.001 / (len(moves) - 1)
        return {m: 0.999 if m == want else rest for m in moves}, 0.0

    monkeypatch.setattr(mcts, "policy_value_eval", fake)


def _follow(root, board, sans):
    """Nodes along `sans` from the root through edge.child (None if unvisited)."""
    board = board.copy()
    node, nodes = root, []
    for san in sans:
        move = board.parse_san(san)
        board.push(move)
        node = node.children[move].child
        nodes.append(node)
        if node is None:
            break
    return nodes


# --- the rule on key lists ----------------------------------------------------

def test_path_rule_on_key_lists():
    path = _Path({"A": 1, "B": 2}, "R")
    assert path.is_draw("R", False)          # repeats the root, in the tree
    assert not path.is_draw("A", False)      # one pre-root occurrence: twofold only
    assert path.is_draw("B", False)          # two pre-root occurrences: threefold
    assert not path.is_draw("Z", False)
    assert not path.is_draw("R", True)       # irreversible move: nothing repeats
    path.push("X", False)
    path.push("A", False)
    assert path.is_draw("A", False) and path.is_draw("X", False)
    path.push("Y", True)                      # window restarts at Y
    for key in ("R", "X", "A", "B"):
        assert not path.is_draw(key, False), key
    assert path.is_draw("Y", False)
    path.pop()
    assert path.is_draw("B", False) and path.keys == ["R", "X", "A"]
    path.pop()
    path.pop()
    assert path.keys == ["R"] and path.starts == [0]


def test_pre_root_counts_stop_at_the_last_irreversible_move():
    board = _board("e4", "e5", *SHUFFLE, *SHUFFLE, "Nf3")
    counts = _pre_root_counts(board)
    after_e5 = _board("e4", "e5")._transposition_key()
    assert counts[after_e5] == 3                  # plies 2, 6, 10
    assert sum(counts.values()) == 9              # plies 2..10 (11 is the root)
    assert _board("e4")._transposition_key() not in counts
    assert _pre_root_counts(chess.Board()) == {}
    assert _pre_root_counts(_board("e4")) == {}   # e4 is irreversible


# --- winning side avoids / losing side seeks a threefold ------------------------

# Black to move; the root is only twofold. Ng8 recreates the start position for
# the THIRD time (plies 0, 4, 8): a draw through pre-root history.
ROOT_SANS = SHUFFLE + SHUFFLE[:3]


def test_winning_side_avoids_the_threefold(monkeypatch):
    _stub(monkeypatch, value_for_black=0.8)
    board = _board(*ROOT_SANS)
    ng8 = board.parse_san("Ng8")
    root = run_search(None, board, DEVICE, num_simulations=200)
    assert select_mcts_move(None, board, DEVICE, num_simulations=200) != ng8
    best = max(root.children.values(), key=lambda e: e.n)
    assert best.q == pytest.approx(0.8)
    edge = root.children[ng8]
    if edge.n > 0:
        assert edge.child.terminal == 0.0


def test_losing_side_seeks_the_threefold(monkeypatch):
    _stub(monkeypatch, value_for_black=-0.8)
    board = _board(*ROOT_SANS)
    ng8 = board.parse_san("Ng8")
    root = run_search(None, board, DEVICE, num_simulations=200)
    edge = root.children[ng8]
    assert edge.child.terminal == 0.0 and not edge.child.expanded
    assert edge.q == 0.0
    others = [e for m, e in root.children.items() if m != ng8 and e.n > 0]
    assert others and all(e.q == pytest.approx(-0.8) for e in others)
    assert max(root.children, key=lambda m: root.children[m].n) == ng8
    assert select_mcts_move(None, board, DEVICE, num_simulations=200) == ng8


def test_repetition_draws_off_scores_the_threefold_like_any_move(monkeypatch):
    _stub(monkeypatch, value_for_black=-0.8)
    board = _board(*ROOT_SANS)
    ng8 = board.parse_san("Ng8")
    root = run_search(None, board, DEVICE, num_simulations=200, repetition_draws=False)
    edge = root.children[ng8]
    assert edge.n > 0 and edge.child.terminal is None and edge.child.expanded
    assert edge.q == pytest.approx(-0.8)


# --- in-tree twofold: a controlled cycle ----------------------------------------

def test_in_tree_repeat_is_a_draw_on_its_first_recurrence(monkeypatch):
    _stub_cycle(monkeypatch)
    board = chess.Board()
    root = run_search(None, board, DEVICE, num_simulations=10)
    d1, d2, d3, d4 = _follow(root, board, SHUFFLE)
    assert all(n.terminal is None and n.expanded for n in (d1, d2, d3))
    assert d4.terminal == 0.0 and not d4.expanded   # the root position again
    assert sum(e.n for e in root.children.values()) == 10


def test_in_tree_repeat_off_is_expanded(monkeypatch):
    _stub_cycle(monkeypatch)
    board = chess.Board()
    root = run_search(None, board, DEVICE, num_simulations=10, repetition_draws=False)
    nodes = _follow(root, board, SHUFFLE * 2)
    assert len(nodes) == 8 and all(n.terminal is None and n.expanded for n in nodes)


# --- pre-root history: threefold yes, twofold no --------------------------------

def test_single_pre_root_occurrence_is_not_a_draw_unless_also_in_tree(monkeypatch):
    _stub_cycle(monkeypatch)
    board = _board(*SHUFFLE[:3])  # root after Nf3 Nf6 Ng1; Black to move
    root = run_search(None, board, DEVICE, num_simulations=10)
    # Ng8 (start pos, 1 pre-root occurrence), Nf3, Nf6 (1 each): twofold -> live;
    # Ng1 recreates the ROOT position: an in-tree repeat -> draw.
    ng8, nf3, nf6, ng1 = _follow(root, board, ("Ng8", "Nf3", "Nf6", "Ng1"))
    assert all(n.terminal is None and n.expanded for n in (ng8, nf3, nf6))
    assert ng1.terminal == 0.0


def test_two_pre_root_occurrences_make_a_draw(monkeypatch):
    _stub_cycle(monkeypatch)
    board = _board(*SHUFFLE, *SHUFFLE[:3])  # the start position occurred twice
    root = run_search(None, board, DEVICE, num_simulations=10)
    (ng8,) = _follow(root, board, ("Ng8",))
    assert ng8.terminal == 0.0
    # the same line with the rule off is scored by the net
    root = run_search(None, board, DEVICE, num_simulations=10, repetition_draws=False)
    (ng8,) = _follow(root, board, ("Ng8",))
    assert ng8.terminal is None and ng8.expanded


def test_root_is_never_a_draw(monkeypatch):
    _stub(monkeypatch, value_for_black=0.8)
    board = _board(*SHUFFLE, *SHUFFLE)  # the root position itself is threefold
    assert board.is_repetition(3) and not board.is_game_over()
    root = run_search(None, board, DEVICE, num_simulations=50)
    assert root.terminal is None and root.expanded
    assert sum(e.n for e in root.children.values()) == 50
    # every child that revisits a twice-seen position is a draw (Nf3 here)
    nf3 = root.children[board.parse_san("Nf3")]
    if nf3.n:
        assert nf3.child.terminal == 0.0
    assert select_mcts_move(None, board, DEVICE, num_simulations=50) in board.legal_moves


def test_mate_beats_the_repetition_rule():
    """Node creation checks python-chess game over first, so a mated position
    stays -1 even when the path says it repeats. (A real game cannot repeat
    a mate; the path is forged to pin the order in _new_node.)"""
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1")
    board.push_san("Ra8#")
    path = _Path({board._transposition_key(): 5}, board._transposition_key())
    node = mcts._new_node(board, path, irreversible=False)
    assert node.terminal == -1.0
