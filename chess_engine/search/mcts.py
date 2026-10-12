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
no negation inside expansion or terminal evaluation -- the single negation per
level lives in `_backup`.

The tree has one node per PATH: each edge owns its child node (`child[i]` of
its node, created the first time the edge is traversed), and no position key
is computed to find a node. A node keeps its edges as parallel lists in
legal-move order (`_Node`: moves, P, N, W, child, VL; edge i is index i of
each), so the hot path (select, expand, backup) reads and writes list
elements, never one object per edge. Transpositions (different move orders
reaching the same position) are therefore separate nodes. In exchange, a
node's history is fixed within a search, so whether it is game over is
decided once, when the node is created, and cached in `_Node.terminal`.
Game-over detection uses python-chess defaults (claim_draw=False: mate,
stalemate, insufficient material, 75-move rule, fivefold repetition), on a
board that carries the pre-root game history plus the search path.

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

Tree reuse (`run_search(..., reuse_root=subtree(prev_root, moves_played))`,
off by default). A tree may outlive its search: after a move is played, the
subtree under it becomes the next search's root, and the search runs only
enough new simulations to bring the root back to `num_simulations` visits.
The reused root keeps its priors (no re-evaluation) and gets fresh Dirichlet
noise. Cached python-chess terminals stay valid, since a node's board history
(game + path) is the same move sequence under either root. Repetition draws
do not: re-rooting moves the old root (and any position between it and the
new root) from the search path into the pre-root history, which can only turn
a repetition draw into a live node, never the reverse (in_tree + in_history
is unchanged and in_tree can only drop). `_drop_stale_draws` re-scores every
repetition-draw node under the new root and removes each one that is now
live: its edge count is subtracted from every ancestor (its value sum was
exactly 0.0, so no `w` changes), and the edge is re-created by the next
simulation through it, under the new path.

The search never mutates the caller's board. It makes one private copy per
search (one `Board.copy()`, whose cost grows with the game's move stack);
each simulation pushes its moves on that copy and pops back to the root in a
`finally`, so an evaluator exception or a closed coroutine still leaves it at
the root. With `reuse_root` the search does mutate that tree.

The search is a coroutine (`search_coroutine`) so one implementation serves
both the sequential search and lockstep batching across games. It yields
evaluation requests `(board, need_value)` and receives `(priors, value)`;
`need_value` is False only for the fresh root (its value is discarded, so a
`value_model` is never run there) and True for every leaf. Each simulation
descends (`_descend`), then either backs up a terminal value or yields one
request for the leaf, expands it (`_expand_with`) and backs up (`_backup`):
simulations inside one search stay strictly sequential. `run_search` drives
it with the per-position evaluator (`_single_evaluator`); the lockstep
self-play driver (chess_engine/selfplay_gen.py) multiplexes many searches
over one batched forward. The evaluator owns `prior_temp`, `prior_reshape`
and `value_model`.

Virtual loss (`vl_k > 1`, lockstep only; plan: tasks/todo_overnight_speed.md
§2 "C4" and §4 step 3 in the main checkout). During the first `vl_frac` of a
search's new simulations, each step makes up to `vl_k` walks (each one
counts, a terminal one too) and yields their pending leaves as ONE request,
a list of `(leaf board, True)`, answered by a list of `(priors, value)` in
the same order; a step with no pending leaf yields nothing. Only the
lockstep driver creates such a search (`batched=True`); without it
`vl_k > 1` raises. Each walk to a non-terminal leaf reserves its path:
`node.VL[i] += 1` on every edge of its trail and `node.vl_n += 1` on every
node it leaves, so `_select_vl` makes the next walk of the step see each
reserved visit as a loss and take another path.
A walk that reaches a terminal backs up at once (it reserves nothing); a
walk that reaches a leaf already pending in the step is a collision: it is
counted (`root.vl_collisions`), reserves nothing, and ends the step's
collection. When the outputs arrive every reservation is removed, then each
leaf is expanded and backed up as usual. Virtual loss lives only in those
integer counters, never in `N`, `W` or `sum_n` (`W` is a float: undoing a
loss by arithmetic would drift it), and every counter is 0 between steps;
a `finally` clears the pending ones when the coroutine is closed or the
evaluator raises. The remaining simulations, and every simulation at
`vl_k == 1`, take the single-request path above, which never reads or
changes a counter. It changes the search, so it is measured for speed first.
"""

import math
from collections.abc import Mapping
from decimal import Decimal

import numpy as np
import torch

from chess_engine.inference import _forward_policy_value, policy_value_eval


class _Node:
    """Per-path stats: total visits and one edge per legal move.

    The edges are parallel lists in legal-move order, edge i at index i:
    `moves[i]` (a chess.Move), `P[i]` its prior, `N[i]` its visit count,
    `W[i]` its value sum, `child[i]` its child node (None until the edge is
    first traversed) and `VL[i]` its pending walks of the current grouped
    step (virtual loss; 0 between steps). An unexpanded node holds empty
    tuples; _expand_with sets all six lists at once, _add_child appends one
    edge. `children` is a read-only {move: _EdgeView} mapping for readers
    (tests, tools); the search reads the lists by index.

    `terminal` is None for a live node, or its game-over value (side-to-move
    perspective), fixed when the node is created: a terminal node is never
    expanded.

    `key` (repetition_draws only) is the position's _transposition_key() and
    `irreversible` whether the move into it was irreversible (nothing before it
    can repeat). Live nodes and repetition draws store both; python-chess
    terminals keep key=None. So a node is a repetition draw iff `terminal is not
    None and key is not None` (`_is_repetition_draw`), and a draw remembers why
    it is one, which a re-rooted tree needs (`_drop_stale_draws`).

    `vl_n` (virtual loss) counts the walks of the current grouped step that
    pass through this node and are still pending (0 between steps);
    `vl_collisions`, set on a search's root when a vl_k > 1 search ends, is
    how many walks of that search hit a leaf already pending.
    """

    __slots__ = ("sum_n", "moves", "P", "N", "W", "child", "VL", "expanded", "terminal",
                 "key", "irreversible", "vl_n", "vl_collisions")

    def __init__(self, terminal=None, key=None, irreversible=False):
        self.sum_n = 0
        self.moves = self.P = self.N = self.W = self.child = self.VL = ()
        self.expanded = False
        self.terminal = terminal
        self.key = key
        self.irreversible = irreversible
        self.vl_n = 0
        self.vl_collisions = 0

    @property
    def children(self):
        return _Children(self)


def _is_repetition_draw(node):
    return node.terminal is not None and node.key is not None


def _list_field(name):
    """_EdgeView property: element `index` of the node's list `name`."""
    return property(lambda view: getattr(view.node, name)[view.index],
                    lambda view, value: getattr(view.node, name).__setitem__(view.index, value))


class _EdgeView:
    """Edge `index` of `node`, made per lookup by `node.children` (tests and
    tools; never the hot path): n, w, p, child and vl read and write the
    node's lists, q = w / n (0.0 with no visit). Two views are equal (and
    hash alike) when they name the same node and index; identity means
    nothing, a lookup makes a new view."""

    __slots__ = ("node", "index")

    def __init__(self, node, index):
        self.node, self.index = node, index

    n, w, p = _list_field("N"), _list_field("W"), _list_field("P")
    child, vl = _list_field("child"), _list_field("VL")

    @property
    def q(self):
        n = self.n
        return self.w / n if n else 0.0

    def __eq__(self, other):
        return (isinstance(other, _EdgeView) and other.node is self.node
                and other.index == self.index)

    def __hash__(self):
        return hash((id(self.node), self.index))

    def __repr__(self):
        return f"_EdgeView({self.node.moves[self.index]}, n={self.n}, w={self.w}, p={self.p})"


class _Children(Mapping):
    """`node.children`: {move: _EdgeView} over the node's lists, in
    legal-move order. Read-only: there is no item assignment (_add_child
    appends an edge). A lookup by move is a linear search."""

    __slots__ = ("_node",)

    def __init__(self, node):
        self._node = node

    def __getitem__(self, move):
        try:
            return _EdgeView(self._node, self._node.moves.index(move))
        except ValueError:
            raise KeyError(move) from None

    def __contains__(self, move):
        return move in self._node.moves

    def __iter__(self):
        return iter(self._node.moves)

    def __len__(self):
        return len(self._node.moves)


def _add_child(node, move, prior):
    """Append one edge (`move`, `prior`, no visit, no child) to `node`, the
    way to build a node by hand (tests); _expand_with sets a whole node at
    once. A move the node already has raises ValueError. -> its index."""
    if not node.moves:  # an unexpanded node holds empty tuples
        node.moves, node.P, node.N, node.W, node.child, node.VL = [], [], [], [], [], []
    if move in node.moves:
        raise ValueError(f"{move} is already an edge of this node")
    node.moves.append(move)
    node.P.append(prior)
    node.N.append(0)
    node.W.append(0.0)
    node.child.append(None)
    node.VL.append(0)
    return len(node.moves) - 1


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
    A repetition draw keeps its key and irreversible flag so a re-rooted tree
    can re-score it (a fresh search never reads them: _descend pushes a
    terminal child's key onto a path it then discards).
    """
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return _Node(terminal=_outcome_value(outcome, board.turn))
    if path is None:
        return _Node()
    key = board._transposition_key()
    if path.is_draw(key, irreversible):
        return _Node(terminal=0.0, key=key, irreversible=irreversible)
    return _Node(key=key, irreversible=irreversible)


def _select(node, c_puct):
    """PUCT: the index of the edge with the largest
    q + c_puct * p * sqrt(sum_n + 1) / (1 + n), q = w / n (0.0 with no
    visit); the first maximum wins."""
    sqrt_sum = math.sqrt(node.sum_n + 1)
    best_score, best = -math.inf, None
    i = 0
    for p, n, w in zip(node.P, node.N, node.W):
        score = (w / n if n else 0.0) + c_puct * p * sqrt_sum / (1 + n)
        if score > best_score:
            best_score, best = score, i
        i += 1
    return best


def _select_vl(node, c_puct):
    """_select inside a grouped step, at a node with pending walks (vl_n > 0):
    each of an edge's `vl` pending walks counts as one more visit that lost,
    q = (w - vl) / (n + vl), the exploration term divides by 1 + n + vl, and
    the parent total adds the node's vl_n. An edge with no pending walk reads
    its q as _select does. -> an index."""
    sqrt_sum = math.sqrt(node.sum_n + node.vl_n + 1)
    best_score, best = -math.inf, None
    i = 0
    for p, n, w, vl in zip(node.P, node.N, node.W, node.VL):
        q = (w - vl) / (n + vl) if vl else (w / n if n else 0.0)
        score = q + c_puct * p * sqrt_sum / (1 + n + vl)
        if score > best_score:
            best_score, best = score, i
        i += 1
    return best


def _descend(root, board, c_puct, path, vl=False):
    """Select from `root` down to a leaf (terminal or unexpanded node).

    `board` is root's position, a private copy: the moves taken are pushed on
    it, so at return it is the leaf's position. Missing children are created
    with _new_node; with a `path` (repetition_draws) every child's key is
    pushed on it. -> (trail, leaf), trail = [(node, index of the edge
    taken), ...] root-first. vl (a grouped step): a node with pending walks
    selects with _select_vl; vl=False never reads a counter.
    """
    node, trail = root, []
    while node.terminal is None and node.expanded:
        i = _select_vl(node, c_puct) if vl and node.vl_n else _select(node, c_puct)
        move = node.moves[i]
        child = node.child[i]
        if child is None:
            irreversible = path is not None and board.is_irreversible(move)  # before push
            board.push(move)
            child = node.child[i] = _new_node(board, path, irreversible)
        else:
            board.push(move)
        if path is not None:
            path.push(child.key, child.irreversible)
        trail.append((node, i))
        node = child
    return trail, node


def _set_edges(node, moves, P):
    """Expand `node` with one edge per move (lists `moves` and priors `P`,
    in legal-move order): no visit, no child, no pending walk."""
    k = len(moves)
    node.moves, node.P = moves, P
    node.N, node.W, node.child, node.VL = [0] * k, [0.0] * k, [None] * k, [0] * k
    node.expanded = True


def _expand_with(node, priors):
    """Expand a leaf from `priors` ({move: prior}, legal-move order)."""
    if not priors:  # legal but unencodable moves; guards a None from _select
        raise ValueError("No encodable legal moves in this position")
    _set_edges(node, list(priors), list(priors.values()))


def _backup(trail, leaf_value):
    """Add one visit along `trail`. `leaf_value` is from the leaf's side to
    move; each level up negates it once, so the edge into the leaf gets
    -leaf_value, the edge above it +leaf_value, and so on."""
    v = leaf_value
    for node, i in reversed(trail):
        v = -v
        node.N[i] += 1
        node.W[i] += v
        node.sum_n += 1


def _reserve(trail):
    """Virtual loss: one pending walk on every edge and node of `trail`."""
    for node, i in trail:
        node.VL[i] += 1
        node.vl_n += 1


def _release(trail):
    """Remove the pending walk _reserve put on `trail`."""
    for node, i in trail:
        node.VL[i] -= 1
        node.vl_n -= 1


def _grouped_sims(new, vl_frac):
    """How many of a search's `new` simulations are grouped: the exact
    ceil(vl_frac * new) of vl_frac as written (its shortest decimal, str), so
    0.07 * 100 is 7 (the float product 7.000000000000001 would ceil to 8),
    1e-10 * 1 is 1 and 0.60000000001 * 10 is 7 (no rounding hides them)."""
    return min(new, math.ceil(Decimal(str(float(vl_frac))) * new))


def subtree(root, moves):
    """The node reached from `root` by `moves` (edge by edge), for reuse as a
    search root, or None: a move missing from the tree, an edge never
    traversed, a terminal node on the way or at the end, or an end node never
    expanded. Pure: no stats change. `moves` must be non-empty: a search root
    is not itself reusable (it stores no position key)."""
    if not moves:
        raise ValueError("subtree needs at least one move")
    node = root
    for move in moves:
        try:
            child = node.child[node.moves.index(move)]
        except ValueError:  # not a move of this node
            return None
        if child is None or child.terminal is not None:
            return None
        node = child
    return node if node.expanded else None


def _drop_stale_draws(root, pre_root, root_key):
    """Remove the repetition draws that are live under the new root. -> the
    number of visits removed.

    Walks the reused tree with the repetition path of the NEW root. A draw
    whose position `_Path.is_draw` now calls live loses its visits: k = N[i]
    of its edge is subtracted from every ancestor edge's N and every ancestor
    node's sum_n (the root included), and the edge forgets its child, so the
    next simulation through it re-creates the node under the new path. No W
    changes: a draw leaf backs up exactly 0.0 at every level. The walk also
    asserts the one-way rule of the module docstring (no live node became a
    draw).
    """
    path = _Path(pre_root, root_key)
    ancestors = []  # (node, index of the edge taken) from the root down to the current node
    removed = 0

    def walk(node):
        nonlocal removed
        for i, child in enumerate(node.child):
            if child is None:
                continue
            if _is_repetition_draw(child):
                if path.is_draw(child.key, child.irreversible):
                    continue
                k = node.N[i]
                assert node.W[i] == 0.0, f"repetition draw with w={node.W[i]}"
                for anc_node, anc_i in ancestors:
                    anc_node.N[anc_i] -= k
                    anc_node.sum_n -= k
                node.sum_n -= k
                node.N[i] = 0
                node.child[i] = None
                removed += k
            elif child.terminal is None:
                assert not path.is_draw(child.key, child.irreversible), \
                    "a live node became a repetition draw after re-rooting"
                path.push(child.key, child.irreversible)
                ancestors.append((node, i))
                walk(child)
                ancestors.pop()
                path.pop()

    walk(root)
    return removed


def _check_tree(root):
    """Assert the visit-accounting invariants over the whole tree (tests only;
    run_search does not call it): the six edge lists of every node have one
    length and distinct moves, and no virtual loss is pending: every VL and
    vl_n counter is 0, as it must be between grouped steps."""
    stack = [root]
    while stack:
        node = stack.pop()
        k = len(node.moves)
        assert (len(node.P), len(node.N), len(node.W), len(node.child), len(node.VL)) == \
            (k,) * 5, "edge lists of different lengths"
        assert len(set(node.moves)) == k, "a move appears twice"
        assert node.sum_n == sum(node.N), f"sum_n {node.sum_n} != sum of edge n"
        assert node.vl_n == 0, f"vl_n {node.vl_n} pending"
        for move, n, w, child, vl in zip(node.moves, node.N, node.W, node.child, node.VL):
            assert vl == 0, f"{move}: vl {vl} pending"
            if child is None:
                assert n == 0, f"{move}: n={n} with no child"
            elif child.terminal is not None:
                assert child.sum_n == 0, f"{move}: terminal child with sum_n={child.sum_n}"
                if _is_repetition_draw(child):
                    assert w == 0.0, f"{move}: repetition draw with w={w}"
            else:
                assert child.expanded, f"{move}: live child never expanded"
                assert n == child.sum_n + 1, \
                    f"{move}: n={n} != child.sum_n {child.sum_n} + 1"
                stack.append(child)


def _dirichlet_noise(num_moves, dirichlet_alpha, generator):
    """Root noise; with a `generator` its seed is one torch.randint draw."""
    seed = None
    if generator is not None:
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator).item())
    return np.random.default_rng(seed).dirichlet([dirichlet_alpha] * num_moves)


def _check_reuse_root(node, board, repetition_draws):
    """Cheap sanity checks on a reuse_root (not a proof that it is `board`'s
    node: see run_search). Raises ValueError."""
    if not node.expanded or node.terminal is not None:
        raise ValueError("reuse_root must be an expanded, non-terminal node")
    if set(node.moves) != set(board.legal_moves):
        raise ValueError("reuse_root's moves are not the board's legal moves")
    if repetition_draws:
        if node.key != board._transposition_key():
            raise ValueError("reuse_root is not the board's position")
    elif node.key is not None:
        raise ValueError("reuse_root was searched with repetition_draws=True")


def _grouped_steps(root, b, c_puct, repetition_draws, pre_root, root_key, vl_k, grouped):
    """The first `grouped` simulations of a vl_k > 1 search, in steps of up to
    vl_k walks with virtual loss (module docstring). A generator for
    search_coroutine's `yield from`: yields one list request per step and
    receives the list of outputs. `b` is the search's private board at the
    root, and is back at the root at every yield. -> (simulations run, which
    is `grouped`; collisions).

    Every walk counts toward a step's vl_k: one to a pending leaf, one to a
    terminal (backed up at once) and a collision alike. A step ends after
    vl_k walks, at a collision, or when the simulations done plus its
    pending walks reach `grouped` (never more than `grouped` simulations); a
    step that ends with no pending leaf (every walk hit a terminal) yields
    nothing and the next step starts. Every step makes progress: its first
    walk cannot collide (nothing is pending yet), so it either backs up a
    terminal or becomes a pending leaf.
    """
    done = collisions = 0
    reserved = []  # this step's pending walks: (trail, leaf, leaf board), reserved
    try:
        while done < grouped:
            pending = set()  # leaf nodes of `reserved` (one node per path)
            walks = 0  # this step's walks: pending, terminal and collision
            while walks < vl_k and done + len(reserved) < grouped:
                walks += 1
                path = _Path(pre_root, root_key) if repetition_draws else None
                trail, leaf = _descend(root, b, c_puct, path, vl=True)
                try:
                    if leaf.terminal is not None:
                        _backup(trail, leaf.terminal)
                        done += 1
                    elif leaf in pending:
                        collisions += 1
                        break
                    else:
                        _reserve(trail)
                        # the net reads the position only: no move stack needed
                        reserved.append((trail, leaf, b.copy(stack=False)))
                        pending.add(leaf)
                finally:  # back to the root, also on an exception
                    for _ in trail:
                        b.pop()
            if not reserved:  # every walk of the step ended at a terminal
                continue
            outs = yield [(leaf_board, True) for _, _, leaf_board in reserved]
            step, reserved = reserved, []
            for trail, _, _ in step:
                _release(trail)
            if len(outs) != len(step):
                raise ValueError(f"{len(outs)} outputs for {len(step)} positions")
            for (trail, leaf, _), (priors, value) in zip(step, outs):
                _expand_with(leaf, priors)
                _backup(trail, value)
            done += len(step)
    finally:  # close() or an exception at the yield: no reservation outlives the step
        for trail, _, _ in reserved:
            _release(trail)
    return done, collisions


def search_coroutine(board, num_simulations=100, c_puct=1.5, dirichlet_eps=0.0,
                     dirichlet_alpha=0.3, generator=None, repetition_draws=True,
                     reuse_root=None, vl_k=1, vl_frac=1.0, *, batched=False):
    """The search of run_search as a generator (see run_search for the
    arguments; prior_temp, prior_reshape and value_model belong to the
    evaluator).

    Yields `(board, need_value)` requests and receives `(priors, value)`
    through send(): priors {legal move: prior} in board.legal_moves order,
    value from that board's side to move. Returns the root (as
    StopIteration.value). need_value is False for the fresh root's request
    (its value is discarded) and True for every leaf; a reused root makes no
    root request. The root request's board is `board` itself; a leaf's is the
    search's private board, which holds the leaf position only until the next
    send() (the search then pops it back to the root): copy it to keep it.
    Neither may be mutated by the evaluator. A search whose simulations all
    end at terminals returns without yielding. run_search's argument checks
    (num_simulations, no legal move, a bad reuse_root or spent budget) raise
    on the first next(), before any request; "no encodable legal moves"
    raises in the send() that delivers the empty priors.

    vl_k > 1 (virtual loss, module docstring; the lockstep driver only): the
    first ceil(vl_frac * new) of the search's new simulations (new =
    num_simulations, minus a reused root's visits) run in steps of up to
    vl_k walks, each step ONE request: a list of `(leaf board, True)`, every
    board a private copy without move stack, answered by a list of
    `(priors, value)` in the same order. The root request and the remaining
    simulations stay single requests. The root's vl_collisions is set to the
    number of walks that hit a leaf already pending. vl_k == 1 (the default)
    is the search above, unchanged: no counter is read or changed.

    batched (keyword only): True only from the lockstep driver, which takes
    list requests. vl_k > 1 without it raises ValueError on the first next(),
    before any request, so a search that would never yield a list (every
    walk a terminal) cannot pass through drive or run_search either.
    """
    if num_simulations < 1:
        raise ValueError("num_simulations must be >= 1")
    if vl_k < 1 or not 0 < vl_frac <= 1:
        raise ValueError(f"need vl_k >= 1 and 0 < vl_frac <= 1, got {vl_k}, {vl_frac}")
    if vl_k > 1 and not batched:
        raise ValueError(f"vl_k > 1 (got {vl_k}) runs in the lockstep driver only "
                         "(batched=True): it yields list requests")
    if board.is_game_over() or not any(board.legal_moves):
        raise ValueError("No legal moves in this position")

    if reuse_root is not None:
        root = reuse_root
        _check_reuse_root(root, board, repetition_draws)
        pre_root = _pre_root_counts(board) if repetition_draws else None
        root_key = board._transposition_key() if repetition_draws else None
        if repetition_draws:
            _drop_stale_draws(root, pre_root, root_key)
        sims = num_simulations - root.sum_n
        if sims < 1:
            raise ValueError(f"reuse_root already has {root.sum_n} visits; "
                             f"num_simulations={num_simulations} leaves no new simulation")
        if dirichlet_eps > 0:
            P = root.P
            noise = _dirichlet_noise(len(P), dirichlet_alpha, generator)
            for i in range(len(P)):
                P[i] = (1 - dirichlet_eps) * P[i] + dirichlet_eps * noise[i]
    else:
        root = _Node()
        priors, _ = yield (board, False)
        moves = list(priors.keys())
        if not moves:  # legal but unencodable moves
            raise ValueError("No encodable legal moves in this position")
        if dirichlet_eps > 0:
            noise = _dirichlet_noise(len(moves), dirichlet_alpha, generator)
            for i, move in enumerate(moves):
                priors[move] = (1 - dirichlet_eps) * priors[move] + dirichlet_eps * noise[i]
        _set_edges(root, moves, list(priors.values()))
        pre_root = _pre_root_counts(board) if repetition_draws else None
        root_key = board._transposition_key() if repetition_draws else None
        sims = num_simulations

    b = board.copy()  # private: every simulation pushes down it and pops back
    done = 0
    if vl_k > 1:
        done, root.vl_collisions = yield from _grouped_steps(
            root, b, c_puct, repetition_draws, pre_root, root_key, vl_k,
            _grouped_sims(sims, vl_frac))
    for _ in range(sims - done):
        path = _Path(pre_root, root_key) if repetition_draws else None
        trail, leaf = _descend(root, b, c_puct, path)
        try:
            if leaf.terminal is not None:
                _backup(trail, leaf.terminal)
            else:
                priors, value = yield (b, True)  # b is now the leaf's position
                _expand_with(leaf, priors)
                _backup(trail, value)
        finally:  # back to the root, also on an exception or close()
            for _ in trail:
                b.pop()

    assert root.sum_n == num_simulations, (root.sum_n, num_simulations)
    return root


def _single_evaluator(model, device, prior_temp=1.0, value_model=None,
                      prior_reshape=None):
    """evaluate(board, need_value) -> (priors, value): one forward per
    position; priors as policy_value_eval(prior_temp, prior_reshape). With
    `value_model` a leaf's value comes from a SECOND network instead of
    `model`'s value head (AlphaGo 2016's split: separate policy and value
    nets), at the cost of a second forward per expansion; only the value is
    taken from it. It is skipped where the value is not used: the
    root (need_value False) and a leaf with no encodable move (the search
    raises there)."""
    def evaluate(board, need_value):
        # Module globals, looked up per call: tests patch them on the module.
        priors, value = policy_value_eval(model, board, device, prior_temp=prior_temp,
                                          prior_reshape=prior_reshape)
        if need_value and value_model is not None and priors:
            _, value = _forward_policy_value(value_model, board, device)
        return priors, value
    return evaluate


def drive(search, evaluate):
    """Run a search coroutine to completion with evaluate(board, need_value);
    -> its return value (the root). StopIteration is caught only around
    next()/send(), never around the evaluator: an evaluator that raised
    StopIteration would otherwise pass for a finished search. One position
    per request: a vl_k > 1 search refuses to run without batched=True
    (search_coroutine), so a list request cannot reach here."""
    try:
        request = next(search)
    except StopIteration as done:
        return done.value
    while True:
        assert not isinstance(request, list), "drive got a list request (vl_k > 1)"
        result = evaluate(*request)
        try:
            request = search.send(result)
        except StopIteration as done:
            return done.value


def run_search(model, board, device, num_simulations=100, c_puct=1.5,
               prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
               generator=None, value_model=None, repetition_draws=True,
               reuse_root=None, prior_reshape=None, vl_k=1, vl_frac=1.0):
    """Run MCTS from `board` without mutating it.

    Returns the expanded root _Node; inspect root.children[move].n / .q for
    per-move stats and root.children[move].child for the subtree. The root
    ends with exactly `num_simulations` visits (root.sum_n).

    Dirichlet root noise (off by default) mixes into the root priors only, for
    exploration/variety: p <- (1-eps)*p + eps*noise. When `generator` is given
    the noise seed is derived from it so runs are reproducible.

    `value_model` (optional) scores leaves instead of `model`'s value head, so
    priors and values can come from different networks. None keeps the
    single-network behaviour exactly: the root call below already discards its
    value, so nothing else in the search changes.

    `prior_reshape` (None = off) moves that much prior mass onto rank 1 at
    every expansion, root included, before any noise
    (inference.reshape_priors).

    `repetition_draws` scores repeated positions below the root as draws (see
    the module docstring); False keeps python-chess's fivefold-only rule. The
    pre-root history comes from `board.move_stack`: a board built from a FEN
    has none, so repetition counting starts there.

    `reuse_root` (tree reuse; None = a fresh tree) is `subtree(prev_root,
    moves)` of an earlier search, and becomes this search's root: its stale
    repetition draws are dropped, noise is mixed into its priors (not
    re-evaluated: they are the same pure priors a fresh root would get), and
    only num_simulations - reuse_root.sum_n new simulations run. The caller
    guarantees that `board` is the earlier board plus exactly `moves`, with
    its move_stack intact, and the same model, c_puct, prior_temp,
    prior_reshape, value_model and repetition_draws; the checks here only
    catch gross misuse (wrong move set, wrong position key, the other
    repetition rule, a terminal or unexpanded node, a budget already spent)
    and raise ValueError.

    `vl_k` / `vl_frac` are accepted so a game's search kwargs pass through
    (selfplay_gen); virtual loss (vl_k > 1) needs the lockstep driver, so
    vl_k != 1 raises ValueError here.
    """
    if vl_k != 1:
        raise ValueError(f"run_search is sequential: vl_k must be 1, got {vl_k} "
                         f"(virtual loss runs only under the lockstep driver)")
    return drive(search_coroutine(board, num_simulations, c_puct, dirichlet_eps,
                                  dirichlet_alpha, generator, repetition_draws,
                                  reuse_root, vl_k=1, vl_frac=vl_frac),
                 _single_evaluator(model, device, prior_temp, value_model,
                                   prior_reshape=prior_reshape))


def root_visit_policy(root):
    """Normalized MCTS visit-count policy at the root: {move: prob}.

    This is the AlphaZero self-play policy target (pi) -- the distribution the
    policy head is trained to match. Falls back to the raw priors only if no
    simulation descended past the root (num_simulations too small to visit any
    edge), which run_search's pre-expansion + >=1 sim makes unreachable here.
    """
    total = sum(root.N)
    if total == 0:
        return dict(zip(root.moves, root.P))
    return {move: n / total for move, n in zip(root.moves, root.N)}


def select_mcts_move(model, board, device, num_simulations=100, c_puct=1.5,
                     temperature=0.0, prior_temp=1.0, dirichlet_eps=0.0,
                     dirichlet_alpha=0.3, generator=None, value_model=None,
                     repetition_draws=True, prior_reshape=None):
    """Pick a move by running MCTS and reading the root visit counts
    (run_search + pick_move; a fresh tree every call).

    Same call shape as the inference.py selectors. Never mutates `board`.
    """
    root = run_search(
        model, board, device, num_simulations=num_simulations, c_puct=c_puct,
        prior_temp=prior_temp, dirichlet_eps=dirichlet_eps,
        dirichlet_alpha=dirichlet_alpha, generator=generator,
        value_model=value_model, repetition_draws=repetition_draws,
        prior_reshape=prior_reshape,
    )
    return pick_move(root, temperature, generator)


def pick_move(root, temperature, generator=None):
    """A move from a searched root's visit counts.

    temperature == 0: argmax visit count (deterministic; ties broken by UCI).
    temperature  > 0: sample from visits ** (1 / temperature).
    """
    moves, counts = root.moves, root.N

    if temperature and temperature > 0:
        visits = torch.tensor(counts, dtype=torch.float)
        # Normalize by the max visit count before exponentiating: a tiny
        # temperature would otherwise send visits ** (1/temp) to inf -> NaN.
        # max >= 1 (visits sum to num_simulations), so the divisor is safe and
        # the largest entry maps to 1, giving a well-formed distribution.
        scaled = (visits / visits.max()) ** (1.0 / temperature)
        probs = scaled / scaled.sum()
        idx = torch.multinomial(probs, 1, generator=generator).item()
        return moves[idx]

    best_n = max(counts)
    return min((m for m, n in zip(moves, counts) if n == best_n), key=lambda m: m.uci())
