"""AlphaZero-style PUCT MCTS for the current 21-channel / 8x8x73 ChessModel.

Ported from the 2023 prototype (git 0058b3d, notebooks/test_model.ipynb, class
`MCTSAgent`), adapted to the current model format:
  * priors come from the 8x8x73 policy head, softmax over legal moves only
    (via inference.policy_value_eval), not the old flat-1968 UCI table;
  * the value head is read from the same forward pass (side-to-move perspective,
    tanh applied at inference);
  * terminal leaves use the true game result from the side-to-move perspective.

Sign convention (verified): a leaf value is from the perspective of the side to
move at that leaf. It is returned unchanged from expansion / terminal
evaluation; every parent negates it exactly once as it propagates up. There is
no negation inside expansion or terminal evaluation -- the single negation lives
on the edge in `_simulate`.

The tree is a dict keyed by board.fen(). This is a per-search position cache,
NOT a full transposition table: FEN carries the halfmove/fullmove clocks (so
many transpositions miss) and cannot encode repetition history (neural
repetition awareness is deferred, see ISSUES.md T11). Draw detection uses
python-chess defaults (claim_draw=False).

The search never mutates the caller's board: every simulation runs on a
`board.copy()`.
"""

import math

import chess
import numpy as np
import torch

from chess_engine.inference import _forward_policy_value, policy_value_eval


class _Node:
    """Per-position stats: total visits and one edge per legal move."""

    __slots__ = ("sum_n", "children", "expanded")

    def __init__(self):
        self.sum_n = 0
        self.children = {}  # chess.Move -> _Edge
        self.expanded = False


class _Edge:
    """Per-move stats: visit count, value sum, prior."""

    __slots__ = ("n", "w", "p")

    def __init__(self, prior):
        self.n = 0
        self.w = 0.0
        self.p = prior

    @property
    def q(self):
        return self.w / self.n if self.n else 0.0


def _terminal_value(board):
    """Game-over value from the side-to-move perspective.

    A checkmated side is the side to move (it has no moves) and gets -1; a draw
    gets 0. `board.result()` is White-absolute, so flip it for Black to move.
    """
    result = board.result(claim_draw=False)
    if result == "1-0":
        z = 1.0
    elif result == "0-1":
        z = -1.0
    else:
        return 0.0
    return z if board.turn == chess.WHITE else -z


def _select(node, c_puct):
    """PUCT: argmax over edges of q + c_puct * p * sqrt(sum_n) / (1 + n)."""
    sqrt_sum = math.sqrt(node.sum_n + 1)
    best_score, best_move = -math.inf, None
    for move, edge in node.children.items():
        score = edge.q + c_puct * edge.p * sqrt_sum / (1 + edge.n)
        if score > best_score:
            best_score, best_move = score, move
    return best_move


def _expand(node, model, board, device, prior_temp, value_model=None):
    """Populate node.children from the policy head; return leaf value.

    With `value_model` the leaf value comes from a SECOND network instead of
    `model`'s value head (AlphaGo 2016's split: separate policy and value
    nets). That costs a second forward pass per expansion, which is why it is
    opt-in; only the value is taken from it, so the legal-move logit work is
    not repeated.
    """
    priors, value = policy_value_eval(model, board, device, prior_temp=prior_temp)
    if not priors:  # legal but unencodable moves; guards a None from _select
        raise ValueError("No encodable legal moves in this position")
    if value_model is not None:
        _, value = _forward_policy_value(value_model, board, device)
    for move, prior in priors.items():
        node.children[move] = _Edge(prior)
    node.expanded = True
    return value


def _simulate(tree, model, board, device, c_puct, prior_temp, value_model=None):
    """One simulation from `board` (a private copy). Returns the leaf value
    from the perspective of `board`'s side to move."""
    if board.is_game_over():
        return _terminal_value(board)

    node = tree.setdefault(board.fen(), _Node())
    if not node.expanded:
        return _expand(node, model, board, device, prior_temp, value_model)

    move = _select(node, c_puct)
    board.push(move)
    leaf_v = -_simulate(tree, model, board, device, c_puct, prior_temp,
                        value_model)

    edge = node.children[move]
    edge.n += 1
    edge.w += leaf_v
    node.sum_n += 1
    return leaf_v


def run_search(model, board, device, num_simulations=100, c_puct=1.5,
               prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
               generator=None, value_model=None):
    """Run MCTS from `board` without mutating it.

    Returns (tree, root_key) where tree[root_key] is the expanded root _Node;
    inspect tree[root_key].children[move].n / .q for per-move stats.

    Dirichlet root noise (off by default) mixes into the root priors only, for
    exploration/variety: p <- (1-eps)*p + eps*noise. When `generator` is given
    the noise seed is derived from it so runs are reproducible.

    `value_model` (optional) scores leaves instead of `model`'s value head, so
    priors and values can come from different networks. None keeps the
    single-network behaviour exactly: the root call below already discards its
    value, so nothing else in the search changes.
    """
    if num_simulations < 1:
        raise ValueError("num_simulations must be >= 1")
    if board.is_game_over() or not any(board.legal_moves):
        raise ValueError("No legal moves in this position")

    tree = {}
    root_key = board.fen()
    root = tree.setdefault(root_key, _Node())

    priors, _ = policy_value_eval(model, board, device, prior_temp=prior_temp)
    moves = list(priors.keys())
    if not moves:  # legal but unencodable moves
        raise ValueError("No encodable legal moves in this position")
    if dirichlet_eps > 0:
        seed = None
        if generator is not None:
            seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator).item())
        noise = np.random.default_rng(seed).dirichlet([dirichlet_alpha] * len(moves))
        for i, move in enumerate(moves):
            priors[move] = (1 - dirichlet_eps) * priors[move] + dirichlet_eps * noise[i]
    for move in moves:
        root.children[move] = _Edge(priors[move])
    root.expanded = True

    for _ in range(num_simulations):
        _simulate(tree, model, board.copy(), device, c_puct, prior_temp,
                  value_model)

    return tree, root_key


def root_visit_policy(tree, root_key):
    """Normalized MCTS visit-count policy at the root: {move: prob}.

    This is the AlphaZero self-play policy target (pi) -- the distribution the
    policy head is trained to match. Falls back to the raw priors only if no
    simulation descended past the root (num_simulations too small to visit any
    edge), which run_search's pre-expansion + >=1 sim makes unreachable here.
    """
    children = tree[root_key].children
    total = sum(edge.n for edge in children.values())
    if total == 0:
        return {move: edge.p for move, edge in children.items()}
    return {move: edge.n / total for move, edge in children.items()}


def select_mcts_move(model, board, device, num_simulations=100, c_puct=1.5,
                     temperature=0.0, prior_temp=1.0, dirichlet_eps=0.0,
                     dirichlet_alpha=0.3, generator=None, value_model=None):
    """Pick a move by running MCTS and reading the root visit counts.

    temperature == 0: argmax visit count (deterministic; ties broken by UCI).
    temperature  > 0: sample from visits ** (1 / temperature).

    Same call shape as the inference.py selectors. Never mutates `board`.
    """
    tree, root_key = run_search(
        model, board, device, num_simulations=num_simulations, c_puct=c_puct,
        prior_temp=prior_temp, dirichlet_eps=dirichlet_eps,
        dirichlet_alpha=dirichlet_alpha, generator=generator,
        value_model=value_model,
    )
    children = tree[root_key].children
    moves = list(children.keys())

    if temperature and temperature > 0:
        visits = torch.tensor([children[m].n for m in moves], dtype=torch.float)
        # Normalize by the max visit count before exponentiating: a tiny
        # temperature would otherwise send visits ** (1/temp) to inf -> NaN.
        # max >= 1 (visits sum to num_simulations), so the divisor is safe and
        # the largest entry maps to 1, giving a well-formed distribution.
        scaled = (visits / visits.max()) ** (1.0 / temperature)
        probs = scaled / scaled.sum()
        idx = torch.multinomial(probs, 1, generator=generator).item()
        return moves[idx]

    best_n = max(children[m].n for m in moves)
    return min((m for m in moves if children[m].n == best_n), key=lambda m: m.uci())
