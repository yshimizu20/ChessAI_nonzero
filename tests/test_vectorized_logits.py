"""Equivalence tests for the vectorized legal-move logit gather
(chess_engine/inference.py: _legal_move_indices / _legal_values).

The contract is exact: for every input, the same moves in the same order with
`==` logits, priors and value as the per-move .item() loop it replaced. The
reference below is that loop, copied from the pre-change inference.py. Every
comparison is over ORDERED items (dict `==` ignores order, and MCTS breaks
PUCT ties by dict order).
"""

import random

import chess
import pytest
import torch
import torch.nn.functional as F

from chess_engine import inference
from chess_engine.inference import (
    _NO_VALUE_HEAD,
    _legal_logits_from_policy,
    legal_move_logits,
    policy_value_eval,
)
from chess_engine.model.model import ChessModel, PolicyModel
from chess_engine.search import mcts
from chess_engine.search.mcts import run_search
from chess_engine.utils.state import canonicalize_move
from chess_engine.utils.utils import get_73_plane_move_encoding

DEVICE = torch.device("cpu")
TEMPS = (1.0, 0.7, 1.5)


# ---------------------------------------------------------------------------
# Reference: the pre-change code (inference.py at a79a4c2), with
# _reference_policy_value_eval calling _reference_logits, not production.
# ---------------------------------------------------------------------------

def _reference_logits(board, policy):
    rotate = board.turn == chess.BLACK
    logits = {}
    for move in board.legal_moves:
        canonical = canonicalize_move(move, rotate)
        try:
            from_sq, plane = get_73_plane_move_encoding(canonical)
        except ValueError:
            continue
        rank, file = from_sq // 8, from_sq % 8
        logits[move] = policy[rank, file, plane].item()
    return logits


def _reference_policy_value_eval(model, board, device, prior_temp=1.0, prior_reshape=None):
    # Looked up at call time so a monkeypatched _forward_policy_value applies
    # to the reference and the production path alike.
    assert prior_reshape is None  # the reference predates prior_reshape
    policy, value = inference._forward_policy_value(model, board, device)
    if value is None:
        raise ValueError(_NO_VALUE_HEAD)
    logits = _reference_logits(board, policy)
    if not logits:
        return {}, value
    moves = list(logits.keys())
    scores = torch.tensor([logits[m] for m in moves])
    probs = F.softmax(scores / prior_temp, dim=0)
    priors = {m: probs[i].item() for i, m in enumerate(moves)}
    return priors, value


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

FIXED_FENS = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    # §2.3 benchmark position (White can castle kingside).
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # Castling both ways, both colours.
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
    # Legal en passant: White e5xf6, Black e4xd3.
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
    # Promotions incl. every underpromotion, straight and capturing, both colours.
    "8/P7/8/8/8/8/8/k6K w - - 0 1",
    "1r6/P7/8/8/8/8/8/k6K w - - 0 1",
    "K6k/8/8/8/8/8/p7/8 b - - 0 1",
    "k6K/8/8/8/8/8/p7/1R6 b - - 0 1",
    # Checkmate (White mated, Black mated) and stalemate: no legal moves.
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
]
NO_MOVE_FENS = FIXED_FENS[-3:]


def _random_boards(n, seed=0, max_plies=120):
    """n boards from seeded random games (each keeps its move_stack)."""
    rng = random.Random(seed)
    boards = []
    while len(boards) < n:
        board = chess.Board()
        for _ in range(max_plies):
            moves = list(board.legal_moves)
            if not moves or len(boards) >= n:
                break
            board.push(rng.choice(moves))
            boards.append(board.copy())
    return boards


def _corpus():
    return [chess.Board(f) for f in FIXED_FENS] + _random_boards(300)


def _seeded_policy(dtype, device="cpu", seed=0):
    """Non-saturated (8, 8, 73) permuted view, logits ~N(0, 0.7^2) in ±2."""
    g = torch.Generator().manual_seed(seed)
    raw = (torch.randn(1, 73, 8, 8, generator=g) * 0.7).clamp(-2.0, 2.0)
    return raw.to(dtype).to(device).permute(0, 2, 3, 1).squeeze(0)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    m.eval()
    return m


def _items(d):
    return list(d.items())


# ---------------------------------------------------------------------------
# 1. Exact equivalence, many positions
# ---------------------------------------------------------------------------

def test_corpus_covers_required_cases():
    boards = _corpus()
    assert len(boards) >= 300
    assert any(b.turn == chess.WHITE for b in boards)
    assert any(b.turn == chess.BLACK for b in boards)
    assert any(b.is_castling(m) for b in boards for m in b.legal_moves)
    assert any(b.is_en_passant(m) for b in boards for m in b.legal_moves)
    for color in (chess.WHITE, chess.BLACK):
        promos = {m.promotion for b in boards if b.turn == color
                  for m in b.legal_moves if m.promotion}
        assert promos == {chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN}
    assert any(b.is_checkmate() for b in boards)
    assert any(b.is_stalemate() for b in boards)


def test_logits_and_priors_equal_reference(model):
    for board in _corpus():
        policy, value = inference._forward_policy_value(model, board, DEVICE)
        ref = _reference_logits(board, policy)
        assert _items(_legal_logits_from_policy(board, policy)) == _items(ref)
        assert _items(legal_move_logits(model, board, DEVICE)) == _items(ref)
        for temp in TEMPS:
            priors, v = policy_value_eval(model, board, DEVICE, prior_temp=temp)
            ref_priors, ref_v = _reference_policy_value_eval(
                model, board, DEVICE, prior_temp=temp)
            assert _items(priors) == _items(ref_priors)
            assert v == ref_v


def test_no_legal_moves_gives_empty(model):
    for fen in NO_MOVE_FENS:
        board = chess.Board(fen)
        assert not any(board.legal_moves)
        assert legal_move_logits(model, board, DEVICE) == {}
        priors, value = policy_value_eval(model, board, DEVICE)
        _, ref_value = _reference_policy_value_eval(model, board, DEVICE)
        assert priors == {} and value == ref_value


# ---------------------------------------------------------------------------
# 2. Whole-search equivalence
# ---------------------------------------------------------------------------

def _assert_trees_equal(a, b):
    """Walk both trees in parallel; every node and edge must match exactly."""
    stack = [(a, b)]
    nodes = 0
    while stack:
        x, y = stack.pop()
        nodes += 1
        assert x.sum_n == y.sum_n
        assert x.expanded == y.expanded and x.terminal == y.terminal
        assert list(x.children) == list(y.children)
        for move, ex in x.children.items():
            ey = y.children[move]
            assert (ex.p, ex.n, ex.w) == (ey.p, ey.n, ey.w)
            assert (ex.child is None) == (ey.child is None)
            if ex.child is not None:
                assert ex.child.terminal == ey.child.terminal
                assert ex.child.expanded == ey.child.expanded
                stack.append((ex.child, ey.child))
    return nodes


def _search_boards():
    """The fixed positions with moves, then random-game positions (these carry
    a move_stack, so pre-root repetition history is exercised) up to 20."""
    fixed = [chess.Board(f) for f in FIXED_FENS if f not in NO_MOVE_FENS]
    rng = random.Random(1)
    return fixed + rng.sample(_random_boards(300), 20 - len(fixed))


@pytest.mark.parametrize("eps", [0.0, 0.25])
def test_run_search_equal_reference(model, monkeypatch, eps):
    boards = _search_boards()
    assert len(boards) == 20
    total_nodes = 0
    for i, board in enumerate(boards):
        kwargs = dict(num_simulations=50, dirichlet_eps=eps,
                      repetition_draws=True)
        new = run_search(model, board, DEVICE,
                         generator=torch.Generator().manual_seed(i), **kwargs)
        with monkeypatch.context() as m:
            m.setattr(mcts, "policy_value_eval", _reference_policy_value_eval)
            ref = run_search(model, board, DEVICE,
                             generator=torch.Generator().manual_seed(i), **kwargs)
        total_nodes += _assert_trees_equal(new, ref)
    assert total_nodes > 20 * 10  # the walk really descended the trees


# ---------------------------------------------------------------------------
# 3. Other dtypes (policy fed directly, bypassing the model)
# ---------------------------------------------------------------------------

DTYPE_BOARDS = [chess.STARTING_FEN, FIXED_FENS[1], FIXED_FENS[2],
                FIXED_FENS[7], FIXED_FENS[9]]


def _assert_policy_equal(monkeypatch, policy, value=0.25):
    monkeypatch.setattr(inference, "_forward_policy_value",
                        lambda model, board, device: (policy, value))
    for fen in DTYPE_BOARDS:
        board = chess.Board(fen)
        assert (_items(_legal_logits_from_policy(board, policy))
                == _items(_reference_logits(board, policy)))
        for temp in TEMPS:
            priors, v = policy_value_eval(None, board, DEVICE, prior_temp=temp)
            ref, ref_v = _reference_policy_value_eval(None, board, DEVICE,
                                                      prior_temp=temp)
            assert _items(priors) == _items(ref) and v == ref_v


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_policy(monkeypatch, dtype):
    _assert_policy_equal(monkeypatch, _seeded_policy(dtype))


def test_float64_default_dtype(monkeypatch):
    policy = _seeded_policy(torch.float32)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        _assert_policy_equal(monkeypatch, policy)
    finally:
        torch.set_default_dtype(old)


# ---------------------------------------------------------------------------
# 4. Policy-only model
# ---------------------------------------------------------------------------

def test_policy_only_model(monkeypatch):
    torch.manual_seed(3)
    pm = PolicyModel()
    pm.eval()
    for board in [chess.Board(f) for f in FIXED_FENS[:11]]:
        policy, value = inference._forward_policy_value(pm, board, DEVICE)
        assert value is None
        assert (_items(legal_move_logits(pm, board, DEVICE))
                == _items(_reference_logits(board, policy)))

    # The value-head error comes before any logit work.
    def boom(board, policy):
        raise AssertionError("logit work before the value-head check")

    monkeypatch.setattr(inference, "_legal_values", boom)
    with pytest.raises(ValueError, match="policy-only"):
        policy_value_eval(pm, chess.Board(), DEVICE)


# ---------------------------------------------------------------------------
# 5. Missing-key guard (new code only; not an equivalence test)
# ---------------------------------------------------------------------------

def test_missing_key_is_skipped(model, monkeypatch):
    board = chess.Board()
    policy, _ = inference._forward_policy_value(model, board, DEVICE)
    drop = chess.Move.from_uci("e2e4")
    table = dict(inference._MOVE_ENCODING_TABLE)
    del table[(drop.from_square, drop.to_square, None)]
    monkeypatch.setattr(inference, "_MOVE_ENCODING_TABLE", table)

    logits = _legal_logits_from_policy(board, policy)
    assert list(logits) == [m for m in board.legal_moves if m != drop]
    ref = _reference_logits(board, policy)
    assert _items(logits) == [(m, v) for m, v in ref.items() if m != drop]


def test_missing_key_black_rotated(model, monkeypatch):
    board = chess.Board(FIXED_FENS[1])  # Black to move
    policy, _ = inference._forward_policy_value(model, board, DEVICE)
    drop = chess.Move.from_uci("e7e5")
    table = dict(inference._MOVE_ENCODING_TABLE)
    del table[(63 - drop.from_square, 63 - drop.to_square, None)]
    monkeypatch.setattr(inference, "_MOVE_ENCODING_TABLE", table)
    assert list(_legal_logits_from_policy(board, policy)) == [
        m for m in board.legal_moves if m != drop]


def test_all_keys_missing(model, monkeypatch):
    board = chess.Board()
    policy, value = inference._forward_policy_value(model, board, DEVICE)
    monkeypatch.setattr(inference, "_MOVE_ENCODING_TABLE", {})
    assert _legal_logits_from_policy(board, policy) == {}
    assert policy_value_eval(model, board, DEVICE) == ({}, value)


# ---------------------------------------------------------------------------
# 6. Device path
# ---------------------------------------------------------------------------

DEVICES = [
    pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="no MPS")),
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="no CUDA")),
]


@pytest.mark.parametrize("device", DEVICES)
def test_device_policy(monkeypatch, device):
    policy = _seeded_policy(torch.float32, device=device)
    assert policy.device.type == device and policy.shape == (8, 8, 73)
    assert not policy.is_contiguous()
    _assert_policy_equal(monkeypatch, policy)


@pytest.mark.parametrize("device", DEVICES)
def test_device_model_forward(model, device):
    dev = torch.device(device)
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    m.load_state_dict(model.state_dict())
    m.to(dev).eval()
    for fen in DTYPE_BOARDS:
        board = chess.Board(fen)
        policy, _ = inference._forward_policy_value(m, board, dev)
        assert policy.device.type == device
        assert (_items(legal_move_logits(m, board, dev))
                == _items(_reference_logits(board, policy)))
        for temp in TEMPS:
            priors, v = policy_value_eval(m, board, dev, prior_temp=temp)
            ref, ref_v = _reference_policy_value_eval(m, board, dev,
                                                      prior_temp=temp)
            assert _items(priors) == _items(ref) and v == ref_v
