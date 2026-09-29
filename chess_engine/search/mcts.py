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

The tree has one node per PATH: each edge owns its child node (`_Edge.child`,
created the first time the edge is traversed), and no position key is
computed to find a node. Transpositions (different move orders reaching the
same position) are therefore separate nodes. In exchange, a node's history is
fixed within a search, so whether it is game over is decided once, when the
node is created, and cached in `_Node.terminal`. Game-over detection uses
python-chess defaults (claim_draw=False: mate, stalemate, insufficient
material, 75-move rule, fivefold repetition), on a board that carries the
pre-root game history plus the search path.

Repetition = draw (`repetition_draws=True`, the default). The net has no
history input (ISSUES.md T11), so a repeated position would otherwise get the
same value as its first occurrence; instead the search scores it 0.0, so a
winning side steers away from repeating and a losing side toward it. Position
identity is python-chess `Board._transposition_key()` (pieces, side to move,
castling rights, ep square only if an ep capture is legal; no clocks), the
same comparison `is_repetition()` makes, over the positions after the last
irreversible move (`board.is_irreversible`). A node at depth >= 1 is a draw if
its position already occurs on the search path (root included) -- a repeat
inside the search is a draw on its first recurrence, as in standard engines --
or if path plus pre-root game history together hold it twice, i.e. reaching it
is a real threefold (chess_engine/rules.py adjudicates threefold as a draw).
One pre-root occurrence alone is not enough: the opponent could still deviate.
The root itself is never a draw: the search must return a move.
`repetition_draws=False` keeps the old rule (only python-chess's fivefold).

The search never mutates the caller's board: every simulation runs on a
`board.copy()`.
"""

import math

import numpy as np
import torch

from chess_engine.inference import _forward_policy_value, policy_value_eval


class _Node:
    """Per-path stats: total visits and one edge per legal move.

    `terminal` is None for a live node, or its game-over value (side-to-move
    perspective), fixed when the node is created: a terminal node is never
    expanded.

    `key` (repetition_draws only) is the position's _transposition_key() and
    `irreversible` whether the move into it was irreversible (nothing before it
    can repeat).
    """

    __slots__ = ("sum_n", "children", "expanded", "terminal", "key", "irreversible")

    def __init__(self, terminal=None, key=None, irreversible=False):
        self.sum_n = 0
        self.children = {}  # chess.Move -> _Edge
        self.expanded = False
        self.terminal = terminal
        self.key = key
        self.irreversible = irreversible


class _Edge:
    """Per-move stats: visit count, value sum, prior, and the child node
    (None until the edge is first traversed)."""

    __slots__ = ("n", "w", "p", "child")

    def __init__(self, prior):
        self.n = 0
        self.w = 0.0
        self.p = prior
        self.child = None

    @property
    def q(self):
        return self.w / self.n if self.n else 0.0


def _terminal_value(board):
    """Game-over value from the side-to-move perspective (board must be over).

    A checkmated side is the side to move (it has no moves) and gets -1; a draw
    gets 0.
    """
    return _outcome_value(board.outcome(claim_draw=False), board.turn)


def _outcome_value(outcome, turn):
    """chess.Outcome -> value for the side `turn` (to move): +1 / 0 / -1."""
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == turn else -1.0


class _Path:
    """Repetition bookkeeping along the single path one simulation descends.

    keys[d] is the position key at depth d (root = 0); starts[d] is the depth
    of the first position that position can repeat (positions before the last
    irreversible move cannot recur). A window starting at 0 reaches past the
    root into `pre_root`: {key: count} over the pre-root game positions after
    the last irreversible move. Appended on the way down, popped on the way up.
    """

    __slots__ = ("pre_root", "keys", "starts")

    def __init__(self, pre_root, root_key):
        self.pre_root = pre_root
        self.keys = [root_key]
        self.starts = [0]

    def push(self, key, irreversible):
        self.starts.append(len(self.keys) if irreversible else self.starts[-1])
        self.keys.append(key)

    def pop(self):
        self.keys.pop()
        self.starts.pop()

    def is_draw(self, key, irreversible):
        """Is position `key`, reached from the end of the path by a move that
        is (not) `irreversible`, a repetition draw? In-tree repeat -> draw;
        otherwise a draw only as a threefold with pre-root history."""
        if irreversible:
            return False
        start = self.starts[-1]
        in_tree = self.keys[start:].count(key)
        in_history = self.pre_root.get(key, 0) if start == 0 else 0
        return in_tree >= 1 or in_tree + in_history >= 2


def _pre_root_counts(board):
    """{key: count} of the positions before `board` back to the last
    irreversible move -- the same walk python-chess is_repetition() does."""
    counts = {}
    b = board.copy()
    while b.move_stack:
        move = b.pop()
        if b.is_irreversible(move):
            break
        key = b._transposition_key()
        counts[key] = counts.get(key, 0) + 1
    return counts


def _new_node(board, path=None, irreversible=False):
    """Node for `board` (the position just reached), game-over status fixed.

    Order: python-chess game over first (a mate stays a mate), then, with a
    `path` (repetition_draws), the repetition rule; otherwise a live node.
    """
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return _Node(terminal=_outcome_value(outcome, board.turn))
    if path is None:
        return _Node()
    key = board._transposition_key()
    if path.is_draw(key, irreversible):
        return _Node(terminal=0.0)
    return _Node(key=key, irreversible=irreversible)


def _select(node, c_puct):
    """PUCT: argmax over edges of q + c_puct * p * sqrt(sum_n + 1) / (1 + n)."""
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


def _simulate(node, model, board, device, c_puct, prior_temp, value_model=None,
              path=None):
    """One simulation from `node`, whose position is `board` (a private copy).
    Returns the leaf value from the perspective of `board`'s side to move.
    `path` (a _Path ending at `node`) enables repetition draws; None = off."""
    if node.terminal is not None:
        return node.terminal
    if not node.expanded:
        return _expand(node, model, board, device, prior_temp, value_model)

    move = _select(node, c_puct)
    edge = node.children[move]
    child = edge.child
    if child is None:
        irreversible = path is not None and board.is_irreversible(move)  # before push
        board.push(move)
        child = edge.child = _new_node(board, path, irreversible)
    else:
        board.push(move)
    if path is not None:
        path.push(child.key, child.irreversible)
    leaf_v = -_simulate(child, model, board, device, c_puct, prior_temp,
                        value_model, path)
    if path is not None:
        path.pop()

    edge.n += 1
    edge.w += leaf_v
    node.sum_n += 1
    return leaf_v


def run_search(model, board, device, num_simulations=100, c_puct=1.5,
               prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
               generator=None, value_model=None, repetition_draws=True):
    """Run MCTS from `board` without mutating it.

    Returns the expanded root _Node; inspect root.children[move].n / .q for
    per-move stats and root.children[move].child for the subtree.

    Dirichlet root noise (off by default) mixes into the root priors only, for
    exploration/variety: p <- (1-eps)*p + eps*noise. When `generator` is given
    the noise seed is derived from it so runs are reproducible.

    `value_model` (optional) scores leaves instead of `model`'s value head, so
    priors and values can come from different networks. None keeps the
    single-network behaviour exactly: the root call below already discards its
    value, so nothing else in the search changes.

    `repetition_draws` scores repeated positions below the root as draws (see
    the module docstring); False keeps python-chess's fivefold-only rule. The
    pre-root history comes from `board.move_stack`: a board built from a FEN
    has none, so repetition counting starts there.
    """
    if num_simulations < 1:
        raise ValueError("num_simulations must be >= 1")
    if board.is_game_over() or not any(board.legal_moves):
        raise ValueError("No legal moves in this position")

    root = _Node()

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

    pre_root = _pre_root_counts(board) if repetition_draws else None
    root_key = board._transposition_key() if repetition_draws else None
    for _ in range(num_simulations):
        path = _Path(pre_root, root_key) if repetition_draws else None
        _simulate(root, model, board.copy(), device, c_puct, prior_temp,
                  value_model, path)

    return root


def root_visit_policy(root):
    """Normalized MCTS visit-count policy at the root: {move: prob}.

    This is the AlphaZero self-play policy target (pi) -- the distribution the
    policy head is trained to match. Falls back to the raw priors only if no
    simulation descended past the root (num_simulations too small to visit any
    edge), which run_search's pre-expansion + >=1 sim makes unreachable here.
    """
    children = root.children
    total = sum(edge.n for edge in children.values())
    if total == 0:
        return {move: edge.p for move, edge in children.items()}
    return {move: edge.n / total for move, edge in children.items()}


def select_mcts_move(model, board, device, num_simulations=100, c_puct=1.5,
                     temperature=0.0, prior_temp=1.0, dirichlet_eps=0.0,
                     dirichlet_alpha=0.3, generator=None, value_model=None,
                     repetition_draws=True):
    """Pick a move by running MCTS and reading the root visit counts.

    temperature == 0: argmax visit count (deterministic; ties broken by UCI).
    temperature  > 0: sample from visits ** (1 / temperature).

    Same call shape as the inference.py selectors. Never mutates `board`.
    """
    root = run_search(
        model, board, device, num_simulations=num_simulations, c_puct=c_puct,
        prior_temp=prior_temp, dirichlet_eps=dirichlet_eps,
        dirichlet_alpha=dirichlet_alpha, generator=generator,
        value_model=value_model, repetition_draws=repetition_draws,
    )
    children = root.children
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
