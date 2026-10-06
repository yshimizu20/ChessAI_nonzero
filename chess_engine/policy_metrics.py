"""Policy monitoring: held-out probe positions, drift from a reference
policy, and Elo from game counts.

Moved verbatim from rl_policy.py so the live expert-iteration loop does
not import finished experiments.
"""

import math

import torch

from chess_engine.utils.moves import N_MOVES, flatten_logits


PROBE_PGN = "data/validation/lichess_elite_2020-06.pgn"
PROBE_SKIP_GAMES = 300    # the repo's held-out convention skips the first 300 games
PROBE_POSITIONS = 2048


def build_probe(path=PROBE_PGN, n=PROBE_POSITIONS):
    """(X (n,21,8,8) float32, masks (n,4672) bool): held-out human positions."""
    from chess_engine.utils.dataloader import DataLoader

    loader = DataLoader(path, training_mode=False)
    loader.get_data(PROBE_SKIP_GAMES)  # discard: the held-out convention
    xs, ms = [], []
    while len(xs) < n:
        X, _, _, legal_masks = loader.get_data(30)
        if len(X) != len(legal_masks):
            raise RuntimeError(f"probe: {len(X)} states vs {len(legal_masks)} masks")
        if not X:
            raise RuntimeError(f"probe: {path} yielded no positions")
        xs.extend(X)
        ms.extend(legal_masks)
    X = torch.stack(xs[:n]).float()
    masks = torch.stack(ms[:n]).reshape(n, N_MOVES)
    if not bool(masks.any(dim=1).all()):
        raise RuntimeError("probe: a position has no legal move")
    return X, masks


def masked_log_probs(model, X, masks):
    """log p over legal moves (-inf elsewhere), eval mode, no grad."""
    with torch.no_grad():
        flat = flatten_logits(model(X)).masked_fill(~masks, float("-inf"))
        return torch.log_softmax(flat, dim=1)


def policy_drift(logp, logp_sl, masks):
    """kl_sl = KL(p || p_SL), entropy of p, top1 agreement; legal moves only."""
    p = logp.exp()  # exactly 0 off the legal set
    lp = logp.masked_fill(~masks, 0.0)
    lq = logp_sl.masked_fill(~masks, 0.0)
    return {
        "kl_sl": float((p * (lp - lq)).sum(dim=1).mean()),
        "entropy": float(-(p * lp).sum(dim=1).mean()),
        "top1_agree": float((logp.argmax(dim=1) == logp_sl.argmax(dim=1)).float().mean()),
    }


def elo_from_counts(wins, losses, draws):
    """(score, Elo, SE) over completed games, plan §8; Elo/SE None at 0 or 1."""
    n = wins + losses + draws
    if n == 0:
        return None, None, None
    p = (wins + 0.5 * draws) / n
    if p <= 0.0 or p >= 1.0:
        return p, None, None
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    var = max((wins + 0.25 * draws) / n - p * p, 0.0)
    se = math.sqrt(var / n) * 400.0 / (math.log(10) * p * (1.0 - p))
    return p, elo, se
