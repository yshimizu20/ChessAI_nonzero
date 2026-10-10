"""Tests for the inference move-picker (chess_engine/inference.py).

These check the board -> policy -> move path on an untrained model: correctness
of encoding/selection, not chess strength. Weights are random, so we only assert
legality, determinism, and coverage -- never which move is chosen.
"""

import chess
import pytest
import torch

from chess_engine import rules
from chess_engine.model.model import ChessModel, PolicyModel
from chess_engine.inference import (
    legal_move_logits,
    select_policy_move,
    select_policy_topk_value_move,
    select_value_move,
)

DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    m.eval()
    return m


def test_logits_cover_all_legal_moves(model):
    board = chess.Board()
    logits = legal_move_logits(model, board, DEVICE)
    assert set(logits.keys()) == set(board.legal_moves)


def test_selected_move_always_legal(model):
    board = chess.Board()
    for _ in range(20):
        if board.is_game_over():
            break
        move = select_policy_move(model, board, DEVICE)
        assert move in board.legal_moves
        board.push(move)


def test_temperature_zero_is_deterministic(model):
    board = chess.Board()
    m1 = select_policy_move(model, board, DEVICE, temperature=0.0)
    m2 = select_policy_move(model, board, DEVICE, temperature=0.0)
    assert m1 == m2


def test_black_to_move_position(model):
    board = chess.Board()
    board.push_san("e4")
    assert board.turn == chess.BLACK
    logits = legal_move_logits(model, board, DEVICE)
    assert set(logits.keys()) == set(board.legal_moves)
    assert select_policy_move(model, board, DEVICE) in board.legal_moves


def test_castling_move_encodable(model):
    # Italian-like position: White can legally castle kingside (e1g1).
    board = chess.Board(
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 1"
    )
    castle = chess.Move.from_uci("e1g1")
    assert castle in board.legal_moves
    logits = legal_move_logits(model, board, DEVICE)
    assert castle in logits
    assert select_policy_move(model, board, DEVICE) in board.legal_moves


def test_promotion_moves_encodable(model):
    # White pawn on a7 can promote (queen + underpromotions).
    board = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    logits = legal_move_logits(model, board, DEVICE)
    for uci in ("a7a8q", "a7a8r", "a7a8b", "a7a8n"):
        promo = chess.Move.from_uci(uci)
        assert promo in board.legal_moves
        assert promo in logits


def test_terminal_board_has_no_moves(model):
    # Fool's mate: checkmate, no legal moves.
    board = chess.Board()
    for mv in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(mv)
    assert board.is_game_over()
    assert legal_move_logits(model, board, DEVICE) == {}
    with pytest.raises(ValueError):
        select_policy_move(model, board, DEVICE)


def test_topk_value_move_is_legal(model):
    board = chess.Board()
    move = select_policy_topk_value_move(model, board, DEVICE, top_k=5)
    assert move in board.legal_moves


# --- select_value_move (value-head-only engine) ---

class _MaterialValueNet:
    """Stub net: value = tanh((side-to-move material - opponent material) / 40)
    from the canonical state (planes 0-5 side to move, 6-11 opponent), or a
    constant if `const` is set. Policy logits are zeros."""

    WEIGHTS = torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0, 0.0])

    def __init__(self, const=None):
        self.const = const

    def __call__(self, x):
        b = x.shape[0]
        if self.const is not None:
            value = torch.full((b, 1), self.const)
        else:
            counts = x[:, :12].sum(dim=(2, 3))  # (B, 12) pieces per plane
            diff = counts[:, :6] @ self.WEIGHTS - counts[:, 6:] @ self.WEIGHTS
            value = torch.tanh(diff / 40).unsqueeze(1)
        return torch.zeros(b, 73, 8, 8), value


class _NeverCalledNet:
    def __call__(self, x):
        raise AssertionError("the net must not be consulted")


def test_value_move_is_legal(model):
    board = chess.Board()
    assert select_value_move(model, board, DEVICE) in board.legal_moves
    rng = __import__("random").Random(7)
    for _ in range(31):  # a random mid-game position, Black to move
        board.push(rng.choice(list(board.legal_moves)))
    assert board.turn == chess.BLACK and rules.outcome(board) is None
    assert select_value_move(model, board, DEVICE) in board.legal_moves


def test_value_move_plays_mate_in_one_without_the_net():
    board = chess.Board()
    for mv in ("e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6"):
        board.push_san(mv)
    assert select_value_move(_NeverCalledNet(), board, DEVICE) == board.parse_san("Qxf7#")
    assert len(board.move_stack) == 6  # board left as it was


@pytest.mark.parametrize("mirror", [False, True])
def test_value_move_picks_the_child_worst_for_the_opponent(mirror):
    # Rxd5 wins the queen. The child's side to move is the opponent, so the
    # engine must pick the LOWEST child value; argmax would play a non-capture.
    board = chess.Board("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1")
    capture = chess.Move(chess.D2, chess.D5)
    if mirror:  # same position, Black to move (canonical flip path)
        board = board.mirror()
        capture = chess.Move(chess.square_mirror(chess.D2), chess.square_mirror(chess.D5))
    assert capture in board.legal_moves
    assert select_value_move(_MaterialValueNet(), board, DEVICE) == capture


def test_value_move_ties_go_to_first_legal_move():
    board = chess.Board()
    first = next(iter(board.legal_moves))
    assert select_value_move(_MaterialValueNet(const=0.3), board, DEVICE) == first


def test_value_move_scores_a_finished_child_as_a_draw():
    # Qg6 already covers g7, g8 and h7, so every quiet White king move (and
    # Qf7) stalemates the h8 king: finished non-mate children, scored 0.
    board = chess.Board("7k/8/6Q1/8/8/8/8/K7 w - - 0 1")
    stalemates = set()
    for move in board.legal_moves:
        board.push(move)
        if board.is_stalemate():
            stalemates.add(move)
        board.pop()
    assert board.parse_san("Qf7") in stalemates and len(stalemates) < board.legal_moves.count()
    # every other child looks won for the opponent (+0.5) -> a draw is best
    assert select_value_move(_MaterialValueNet(const=0.5), board, DEVICE) in stalemates
    # every other child looks lost for the opponent (-0.5) -> never a draw
    assert select_value_move(_MaterialValueNet(const=-0.5), board, DEVICE) not in stalemates


def test_value_move_threefold_child_is_a_draw():
    # Knights shuffle: Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1 Ng8 -> the start position has
    # occurred 3 times after the last Ng8. One ply earlier, Ng8 makes the third
    # occurrence: a threefold child (rules.outcome), scored 0 like a stalemate.
    board = chess.Board()
    for mv in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"):
        board.push_san(mv)
    repeat = board.parse_san("Ng8")
    board.push(repeat)
    assert rules.outcome(board).termination == chess.Termination.THREEFOLD_REPETITION
    board.pop()
    assert select_value_move(_MaterialValueNet(const=0.5), board, DEVICE) == repeat
    assert select_value_move(_MaterialValueNet(const=-0.5), board, DEVICE) != repeat


def test_value_move_errors():
    with pytest.raises(ValueError):  # policy-only model: no value head
        select_value_move(PolicyModel().eval(), chess.Board(), DEVICE)
    board = chess.Board()
    for mv in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(mv)
    with pytest.raises(ValueError):  # finished game: no legal moves
        select_value_move(_NeverCalledNet(), board, DEVICE)
