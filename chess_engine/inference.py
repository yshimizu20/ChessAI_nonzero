"""Inference helpers: turn a trained ChessModel into a move picker.

These wrap the board -> canonical state -> policy/value forward pass so a game
loop (play.py) can ask the model for a move. There is no search: the model sees
one position and returns one move. This is a play / qualitative-inspection tool,
NOT a strength estimator.

The scoring path mirrors training/self-play exactly: canonicalize the board to
the side-to-move perspective, run the policy head, and index the (8, 8, 73)
output at (from_rank, from_file, plane) for each legal move's 73-plane encoding.
"""

import chess
import torch
import torch.nn.functional as F

from chess_engine.utils.state import createStateObj, canonicalize_move
from chess_engine.utils.utils import get_73_plane_move_encoding


def _forward_policy_value(model, board, device):
    """Single forward pass. Returns (policy (8, 8, 73) tensor, value float).

    value is the side-to-move value estimate in [-1, 1] (tanh applied, the
    model's inference default). This is the one primitive both the policy-logit
    extraction and the MCTS leaf evaluation share, so a caller never runs the
    net twice to get both heads.

    A policy-only model (PolicyModel) returns logits alone; value is then None.
    """
    state = createStateObj(board)
    with torch.no_grad():
        out = model(state.unsqueeze(0).to(device))  # (1,73,8,8)[, (1,1)]
    if isinstance(out, tuple):
        policy, value = out
        value = value.item()
    else:
        policy, value = out, None
    policy = policy.permute(0, 2, 3, 1).squeeze(0)  # (8, 8, 73)
    return policy, value


_NO_VALUE_HEAD = ("policy-only model has no value head; use engine=policy "
                  "or pass a ChessModel")


def _legal_logits_from_policy(board, policy):
    """{legal chess.Move: policy logit} given a (8, 8, 73) policy tensor.

    Moves that cannot be encoded in the 73-plane space are skipped (this should
    not happen for legal moves, but matches the self-play prototype's guard).
    """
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


def legal_move_logits(model, board, device):
    """Return {legal chess.Move: policy logit} for the side to move."""
    policy, _ = _forward_policy_value(model, board, device)
    return _legal_logits_from_policy(board, policy)


def policy_value_eval(model, board, device, prior_temp=1.0):
    """One forward pass -> (priors, value) for MCTS leaf expansion.

    priors: {legal chess.Move: probability}, a softmax over the legal moves'
    logits only (÷ prior_temp; > 1 flattens, < 1 sharpens). This matches the
    training convention (log-softmax over legal moves) and, unlike normalizing
    raw logits by their sum, stays valid for negative logits.
    value: side-to-move value estimate in [-1, 1].
    """
    policy, value = _forward_policy_value(model, board, device)
    if value is None:
        raise ValueError(_NO_VALUE_HEAD)
    logits = _legal_logits_from_policy(board, policy)
    if not logits:
        return {}, value
    moves = list(logits.keys())
    scores = torch.tensor([logits[m] for m in moves])
    probs = F.softmax(scores / prior_temp, dim=0)
    priors = {m: probs[i].item() for i, m in enumerate(moves)}
    return priors, value


def select_policy_move(model, board, device, temperature=0.0, generator=None):
    """Pick a move from the policy head.

    temperature == 0: argmax over legal-move logits (deterministic).
    temperature  > 0: sample from softmax(logits / temperature) over legal moves.
    """
    logits = legal_move_logits(model, board, device)
    if not logits:
        raise ValueError("No encodable legal moves in this position")

    moves = list(logits.keys())
    values = torch.tensor([logits[m] for m in moves])

    if temperature and temperature > 0:
        probs = F.softmax(values / temperature, dim=0)
        idx = torch.multinomial(probs, 1, generator=generator).item()
        return moves[idx]
    return moves[int(torch.argmax(values).item())]


def select_policy_topk_value_move(model, board, device, top_k=10):
    """EXPERIMENTAL hybrid: shortlist the top_k policy moves, then pick the one
    that minimizes the opponent's value after the move (1-ply lookahead).

    WARNING: the value head was NOT trained as a stationary position evaluation
    (targets are gamma-discounted and grow with game progress), so this is a
    rough heuristic, not a real value search. Prefer select_policy_move for
    inspection. Kept because the self-play prototype used this scheme.

    Sign note: after pushing our move it is the opponent to move, so the value
    is the opponent's expected result -- minimizing it maximizes ours.
    """
    policy, value = _forward_policy_value(model, board, device)
    if value is None:
        raise ValueError(_NO_VALUE_HEAD)
    logits = _legal_logits_from_policy(board, policy)
    if not logits:
        raise ValueError("No encodable legal moves in this position")

    shortlist = sorted(logits, key=logits.get, reverse=True)[:top_k]

    best_move, best_value = None, float("inf")
    for move in shortlist:
        board.push(move)
        state = createStateObj(board).unsqueeze(0).to(device)
        with torch.no_grad():
            _, value = model(state)
        board.pop()
        v = value.item()
        if v < best_value:
            best_move, best_value = move, v
    return best_move
