"""Tests for the inference move-picker (chess_engine/inference.py).

These check the board -> policy -> move path on an untrained model: correctness
of encoding/selection, not chess strength. Weights are random, so we only assert
legality, determinism, and coverage -- never which move is chosen.
"""

import chess
import pytest
import torch

from chess_engine.model.model import ChessModel
from chess_engine.inference import (
    legal_move_logits,
    select_policy_move,
    select_policy_topk_value_move,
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
