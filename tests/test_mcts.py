"""Tests for the MCTS move-picker (chess_engine/search/mcts.py).

The strength-style test (finding the mate) uses a *scripted* fake model rather
than a trained checkpoint: checkpoint/saved_models/ is empty and the point is to
verify the search machinery (terminal detection + value backup drive the choice)
independent of weights. The fake model gives a chosen non-mating "decoy" move
the top policy logit (so raw-policy argmax picks it) while leaving the mating
move a healthy prior, so MCTS still explores it and the terminal +1 wins.
"""

import chess
import pytest
import torch

from chess_engine.model.model import ChessModel
from chess_engine.inference import select_policy_move
from chess_engine.search.mcts import run_search, select_mcts_move, _terminal_value
from chess_engine.utils.state import canonicalize_move
from chess_engine.utils.utils import get_73_plane_move_encoding

DEVICE = torch.device("cpu")

# White: Ra1 mates on a8 (Ra8#); Black king boxed in by its own pawns.
WHITE_MATE_FEN = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"
WHITE_MATE = chess.Move.from_uci("a1a8")
# Mirror: Black rook mates on a1 (Ra1#).
BLACK_MATE_FEN = "r6k/8/8/8/8/8/5PPP/6K1 b - - 0 1"
BLACK_MATE = chess.Move.from_uci("a8a1")
# White to move, in check, one legal move (Rf1); Black then mates (Qxf1#).
# A forced two-ply line for exercising recursive backup sign alternation.
FORCED_LOSS_FEN = "k7/8/8/5R2/8/8/6PP/4q2K w - - 0 1"


class _ZeroModel:
    """Uniform policy, zero value: only terminal outcomes carry any signal."""

    def __call__(self, x):
        return torch.zeros(x.shape[0], 73, 8, 8), torch.zeros(x.shape[0], 1)


def _fake_model_favoring(board, decoy):
    """A model whose policy gives `decoy` the top logit for `board` and 0
    elsewhere, with a constant value of 0. Returns the same fixed tensors for
    any input (only the mate line, via terminal detection, carries signal)."""
    rotate = board.turn == chess.BLACK
    from_sq, plane = get_73_plane_move_encoding(canonicalize_move(decoy, rotate))
    policy = torch.zeros(1, 73, 8, 8)
    policy[0, plane, from_sq // 8, from_sq % 8] = 1.0  # mild boost, not a spike

    class _Fake:
        def __call__(self, x):
            return policy, torch.zeros(x.shape[0], 1)

    return _Fake()


REP_MODES = pytest.mark.parametrize("rep", [True, False], ids=["rep_on", "rep_off"])


@pytest.fixture(scope="module")
def random_model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    m.eval()
    return m


# --- terminal value: side-to-move perspective, both colors + draw ------------

def test_terminal_value_white_to_move_mated():
    board = chess.Board()
    for mv in ("f3", "e5", "g4", "Qh4#"):  # fool's mate: White is mated
        board.push_san(mv)
    assert board.is_checkmate() and board.turn == chess.WHITE
    assert _terminal_value(board) == -1.0


def test_terminal_value_black_to_move_mated():
    board = chess.Board()
    for mv in ("e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"):  # Black is mated
        board.push_san(mv)
    assert board.is_checkmate() and board.turn == chess.BLACK
    assert _terminal_value(board) == -1.0


def test_terminal_value_stalemate_is_zero():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert board.is_stalemate()
    assert _terminal_value(board) == 0.0


# --- E2 acceptance: search finds a mate that raw policy misses ---------------

@REP_MODES
def test_mate_in_1_found_white(rep):
    board = chess.Board(WHITE_MATE_FEN)
    decoy = next(m for m in board.legal_moves if m != WHITE_MATE)
    model = _fake_model_favoring(board, decoy)

    # Raw policy argmax follows the decoy prior and misses the mate.
    assert select_policy_move(model, board, DEVICE) == decoy
    # MCTS backs up the terminal +1 and plays the mate.
    assert select_mcts_move(model, board, DEVICE, num_simulations=100,
                            repetition_draws=rep) == WHITE_MATE


@REP_MODES
def test_mate_in_1_found_black(rep):
    board = chess.Board(BLACK_MATE_FEN)
    decoy = next(m for m in board.legal_moves if m != BLACK_MATE)
    model = _fake_model_favoring(board, decoy)

    assert select_policy_move(model, board, DEVICE) == decoy
    assert select_mcts_move(model, board, DEVICE, num_simulations=100,
                            repetition_draws=rep) == BLACK_MATE


@REP_MODES
def test_backup_sign_mate_edge_positive_others_zero(rep):
    """The mating edge accrues Q ~ +1 (terminal -1 negated once); non-mating
    edges stay ~0. Guards the per-ply negation direction."""
    board = chess.Board(WHITE_MATE_FEN)
    decoy = next(m for m in board.legal_moves if m != WHITE_MATE)
    model = _fake_model_favoring(board, decoy)

    children = run_search(model, board, DEVICE, num_simulations=100,
                          repetition_draws=rep).children
    assert children[WHITE_MATE].q > 0.99
    # Every visited non-mating edge has value ~0 (constant-zero value head).
    for move, edge in children.items():
        if move != WHITE_MATE and edge.n > 0:
            assert abs(edge.q) < 1e-6


@REP_MODES
def test_backup_sign_two_ply_alternates(rep):
    """A forced White move leads to a Black mate one ply later. The sign must
    flip at each level: the Black child edge (delivering mate) is ~+1 while the
    White root edge (walking into it) is negative. Catches an extra or missing
    negation across two recursive nodes, which the one-ply mate test cannot."""
    board = chess.Board(FORCED_LOSS_FEN)
    assert not board.is_game_over() and board.turn == chess.WHITE
    root = run_search(_ZeroModel(), board, DEVICE, num_simulations=300,
                      repetition_draws=rep)

    root_move = max(root.children, key=lambda m: root.children[m].n)
    assert root.children[root_move].q < -0.5  # White is walking into mate

    child = root.children[root_move].child
    child_move = max(child.children, key=lambda m: child.children[m].n)
    assert child.children[child_move].q > 0.99  # Black's mate: opposite sign


# --- invariants / guards ------------------------------------------------------

@REP_MODES
def test_small_positive_temperature_does_not_crash(random_model, rep):
    board = chess.Board()
    move = select_mcts_move(random_model, board, DEVICE, num_simulations=20,
                            repetition_draws=rep,
                            temperature=0.001)
    assert move in board.legal_moves


@REP_MODES
def test_board_not_mutated(random_model, rep):
    board = chess.Board()
    fen_before, stack_before = board.fen(), len(board.move_stack)
    select_mcts_move(random_model, board, DEVICE, num_simulations=20, repetition_draws=rep)
    assert board.fen() == fen_before
    assert len(board.move_stack) == stack_before


@REP_MODES
def test_returns_legal_move(random_model, rep):
    board = chess.Board()
    move = select_mcts_move(random_model, board, DEVICE, num_simulations=20, repetition_draws=rep)
    assert move in board.legal_moves


@REP_MODES
def test_visits_sum_to_num_simulations(random_model, rep):
    board = chess.Board()
    root = run_search(random_model, board, DEVICE, num_simulations=30, repetition_draws=rep)
    assert sum(e.n for e in root.children.values()) == 30


@REP_MODES
def test_temperature_zero_is_deterministic(random_model, rep):
    board = chess.Board()
    m1 = select_mcts_move(random_model, board, DEVICE, num_simulations=30,
                          temperature=0.0, repetition_draws=rep)
    m2 = select_mcts_move(random_model, board, DEVICE, num_simulations=30,
                          temperature=0.0, repetition_draws=rep)
    assert m1 == m2


@REP_MODES
def test_terminal_position_raises(random_model, rep):
    board = chess.Board()
    for mv in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(mv)
    assert board.is_game_over()
    with pytest.raises(ValueError):
        select_mcts_move(random_model, board, DEVICE, num_simulations=20, repetition_draws=rep)


@REP_MODES
def test_num_simulations_must_be_positive(random_model, rep):
    board = chess.Board()
    with pytest.raises(ValueError):
        select_mcts_move(random_model, board, DEVICE, num_simulations=0, repetition_draws=rep)
