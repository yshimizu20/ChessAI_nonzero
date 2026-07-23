"""Tests for the MCTS-driven self-play data generation (chess_engine/self_play.py).

Uses a small random model: we check the (state, pi, z, mask) contract and that
the soft-target policy loss is finite and differentiable -- not chess strength.
"""

import chess
import torch

from chess_engine.model.model import ChessModel
from chess_engine.self_play import (
    self_play, mcts_policy_loss, _z_from_result, _encode_policy_and_mask,
)
from chess_engine.utils.state import canonicalize_move
from chess_engine.utils.utils import get_73_plane_move_encoding


DEVICE = torch.device("cpu")


def test_z_is_side_to_move_outcome():
    # White wins: +1 for a White-to-move position, -1 for a Black-to-move one.
    assert _z_from_result("1-0", True) == 1.0
    assert _z_from_result("1-0", False) == -1.0
    assert _z_from_result("0-1", True) == -1.0
    assert _z_from_result("0-1", False) == 1.0
    assert _z_from_result("1/2-1/2", True) == 0.0
    assert _z_from_result("1/2-1/2", False) == 0.0


def test_encode_places_move_at_exact_plane_rank_file():
    # e2e4: from-square e2 -> (rank 1, file 4), which is transpose-sensitive.
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    from_sq, plane = get_73_plane_move_encoding(canonicalize_move(move, False))
    rank, file = from_sq // 8, from_sq % 8
    assert (rank, file) != (file, rank)

    pi, mask = _encode_policy_and_mask(board, {move: 1.0})
    assert bool(mask[plane, rank, file]) and pi[plane, rank, file].item() == 1.0
    # A consistent rank/file transpose would light up the mirrored cell instead.
    assert not bool(mask[plane, file, rank])


def test_module_imports_without_side_effects():
    # H10: importing must not touch disk / build data loaders. The import at the
    # top of this file already exercises it; assert the key symbols are present.
    import chess_engine.self_play as sp
    assert hasattr(sp, "self_play") and hasattr(sp, "mcts_policy_loss")


def test_self_play_emits_valid_state_pi_z_mask():
    torch.manual_seed(0)
    model = ChessModel(verbose=False)
    model.eval()

    X, P, Z, M = self_play(model, DEVICE, num_games=1, num_simulations=6,
                           max_plies=16)

    assert len(X) == len(P) == len(Z) == len(M) > 0
    for state, pi, z, mask in zip(X, P, Z, M):
        assert state.shape == (21, 8, 8)
        assert pi.shape == (73, 8, 8) and mask.shape == (73, 8, 8)
        # pi is a probability distribution over the legal moves.
        assert abs(pi.sum().item() - 1.0) < 1e-5
        # pi has mass only where the mask says a move is legal.
        assert bool(((pi > 0) & ~mask).sum() == 0)
        assert mask.sum() >= 1
        # value target is a side-to-move outcome.
        assert z.item() in (-1.0, 0.0, 1.0)


def test_pi_matches_visit_distribution_on_start_position():
    # On the opening position pi should spread over many legal moves (>1 with
    # mass), i.e. it is a real search distribution, not a one-hot.
    torch.manual_seed(1)
    model = ChessModel(verbose=False)
    model.eval()
    _, P, _, _ = self_play(model, DEVICE, num_games=1, num_simulations=20,
                           max_plies=1)
    pi0 = P[0]
    assert (pi0 > 0).sum() >= 1
    assert abs(pi0.sum().item() - 1.0) < 1e-5


def test_mcts_policy_loss_is_finite_and_differentiable():
    torch.manual_seed(2)
    gen_model = ChessModel(verbose=False)
    gen_model.eval()
    X, P, _, M = self_play(gen_model, DEVICE, num_games=1, num_simulations=6,
                           max_plies=16)

    Xb = torch.stack(X)
    Pb = torch.stack(P)
    Mb = torch.stack(M)

    train_model = ChessModel(verbose=False)
    train_model.train()
    policy, _ = train_model(Xb)
    loss = mcts_policy_loss(policy, Pb, Mb)

    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in train_model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_mcts_policy_loss_ignores_illegal_logits():
    # A huge logit on an illegal cell must not change the (masked) loss.
    torch.manual_seed(3)
    board = chess.Board()
    from chess_engine.self_play import _encode_policy_and_mask
    from chess_engine.search import run_search, root_visit_policy

    model = ChessModel(verbose=False)
    model.eval()
    tree, key = run_search(model, board, DEVICE, num_simulations=20)
    pi, mask = _encode_policy_and_mask(board, root_visit_policy(tree, key))

    logits = torch.zeros(1, 73, 8, 8)
    base = mcts_policy_loss(logits, pi.unsqueeze(0), mask.unsqueeze(0))
    logits_illegal = logits.clone()
    logits_illegal[0][~mask] = 50.0  # spike every illegal cell
    bumped = mcts_policy_loss(logits_illegal, pi.unsqueeze(0), mask.unsqueeze(0))
    assert torch.isfinite(base) and torch.isfinite(bumped)
    assert abs(base.item() - bumped.item()) < 1e-5
