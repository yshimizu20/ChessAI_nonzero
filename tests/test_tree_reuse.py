"""Tests for MCTS tree reuse (tasks/todo_tree_reuse.md §5): subtree, the
unchanged fresh path, tree invariants under sustained reuse, the stale
repetition-draw fix-up, root noise, the reuse_root guards and the
selfplay_gen / match plumbing.

The stale-draw fixtures steer the search with a board-dependent
`policy_value_eval` stub, as tests/test_mcts_repetition.py does; everything
else uses a small random ChessModel (or gen_03, skipped when absent).
"""

import argparse
import json
import math
import os
import random
import sys

import chess
import numpy as np
import pytest
import torch

import match
from chess_engine import rules, selfplay_gen
from chess_engine.model.model import ChessModel
from chess_engine.search import mcts
from chess_engine.search.mcts import (_add_child, _Node, _Path, _check_tree,
                                      _drop_stale_draws, _is_repetition_draw,
                                      _new_node, _pre_root_counts,
                                      pick_move, run_search, select_mcts_move,
                                      subtree)

CPU = torch.device("cpu")
SHUFFLE = ("Nf3", "Nf6", "Ng1", "Ng8")
G3 = "/Users/yukohshimizu/Desktop/ChessAI_nonzero_main/runs/default/expert_iter/gen_03/model.pth"


def _board(*sans):
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def _model(seed=0):
    torch.manual_seed(seed)
    return ChessModel(verbose=False).eval()


@pytest.fixture(scope="module")
def model():
    return _model()


def _stub_cycle(monkeypatch, value=lambda board: 0.0):
    """~0.999 of the prior on the knight-shuffle move of the moment (Nf3, Nf6,
    Ng1, Ng8 in turn, by ply from an empty stack), value(board) for the side
    to move."""
    def fake(model, board, device, prior_temp=1.0, prior_reshape=None):
        want = board.parse_san(SHUFFLE[len(board.move_stack) % 4])
        moves = list(board.legal_moves)
        rest = 0.001 / (len(moves) - 1)
        return {m: 0.999 if m == want else rest for m in moves}, value(board)

    monkeypatch.setattr(mcts, "policy_value_eval", fake)


def _node_at(root, board, sans):
    """(node, edge into it) reached from `root` along `sans`."""
    board = board.copy()
    node, edge = root, None
    for san in sans:
        move = board.parse_san(san)
        board.push(move)
        edge = node.children[move]
        node = edge.child
    return node, edge


def _all_edges(root):
    """[(path of moves, edge)] over the whole tree, depth first."""
    out, stack = [], [((), root)]
    while stack:
        moves, node = stack.pop()
        for move, edge in node.children.items():
            out.append((moves + (move,), edge))
            if edge.child is not None and edge.child.terminal is None:
                stack.append((moves + (move,), edge.child))
    return out


def _all_nodes(root):
    out, stack = [((), root)], [((), root)]
    while stack:
        moves, node = stack.pop()
        for move, edge in node.children.items():
            if edge.child is not None:
                out.append((moves + (move,), edge.child))
                if edge.child.terminal is None:
                    stack.append((moves + (move,), edge.child))
    return out


# --- the oracle: terminal status vs a fresh classification under the new root --

def _oracle(root, board):
    """-> (mismatches, stale draws): every node below `root` re-classified with
    _new_node under the repetition path that starts at `board` (the root's
    position, full move_stack). A stale draw is a repetition draw that the
    fresh classification calls live."""
    assert root.terminal is None  # run_search keeps its root live by design
    path = _Path(_pre_root_counts(board), board._transposition_key())
    counts = [0, 0]

    def walk(node, b):
        for move, edge in node.children.items():
            child = edge.child
            if child is None:
                continue
            irreversible = b.is_irreversible(move)
            b.push(move)
            fresh = _new_node(b, path, irreversible)  # the PARENT's path
            if fresh.terminal != child.terminal:
                counts[0] += 1
                if _is_repetition_draw(child) and fresh.terminal is None:
                    counts[1] += 1
            if child.terminal is None:
                assert child.key == b._transposition_key()
                path.push(child.key, child.irreversible)
                walk(child, b)
                path.pop()
            b.pop()

    walk(root, board.copy())
    return tuple(counts)


# --- 1. subtree ----------------------------------------------------------------

def test_subtree_follows_one_and_two_moves(model):
    board = chess.Board()
    root = run_search(model, board, CPU, num_simulations=60)
    m1 = max(root.children, key=lambda m: root.children[m].n)
    child = root.children[m1].child
    assert subtree(root, [m1]) is child
    m2 = max(child.children, key=lambda m: child.children[m].n)
    assert subtree(root, [m1, m2]) is child.children[m2].child
    with pytest.raises(ValueError, match="at least one move"):
        subtree(root, [])  # a search root is not reusable


def test_subtree_returns_none_when_nothing_is_kept(model, monkeypatch):
    board = chess.Board()
    root = run_search(model, board, CPU, num_simulations=10)
    unvisited = next(m for m, e in root.children.items() if e.n == 0)
    assert root.children[unvisited].child is None
    assert subtree(root, [unvisited]) is None                   # child is None
    assert subtree(root, [chess.Move.from_uci("e2e5")]) is None  # not a move here
    # a child that exists but was never expanded
    edge = root.children[unvisited]
    edge.child = _Node(key="k")
    assert subtree(root, [unvisited]) is None
    # a terminal child (a repetition draw)
    _stub_cycle(monkeypatch)
    root = run_search(None, board, CPU, num_simulations=10)
    shuffle = [chess.Move.from_uci(u) for u in ("g1f3", "g8f6", "f3g1", "f6g8")]
    assert subtree(root, shuffle[:3]).children[shuffle[3]].child.terminal == 0.0
    assert subtree(root, shuffle) is None
    assert subtree(root, shuffle + [chess.Move.from_uci("g1f3")]) is None


def test_subtree_is_pure(model):
    root = run_search(model, chess.Board(), CPU, num_simulations=40)
    before = [(p, e.n, e.w, e.p) for p, e in _all_edges(root)]
    m1 = max(root.children, key=lambda m: root.children[m].n)
    subtree(root, [m1])
    subtree(root, [m1, chess.Move.from_uci("a7a6")])
    assert [(p, e.n, e.w, e.p) for p, e in _all_edges(root)] == before


# --- 2. off path unchanged: reference copy of the pre-change code ----------------

def _ref_new_node(board, path=None, irreversible=False):
    """mcts._new_node at 00214b5: repetition draws did not keep their key."""
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return _Node(terminal=mcts._outcome_value(outcome, board.turn))
    if path is None:
        return _Node()
    key = board._transposition_key()
    if path.is_draw(key, irreversible):
        return _Node(terminal=0.0)
    return _Node(key=key, irreversible=irreversible)


def _ref_expand(node, model, board, device, prior_temp, value_model=None):
    """mcts._expand at 02b66f3, verbatim except that mcts names are looked up
    through the module (so monkeypatches on it apply) and (C7b) an edge is
    added with _add_child.

    Populate node.children from the policy head; return leaf value.

    With `value_model` the leaf value comes from a SECOND network instead of
    `model`'s value head (AlphaGo 2016's split: separate policy and value
    nets). That costs a second forward pass per expansion, which is why it is
    opt-in; only the value is taken from it, so the legal-move logit work is
    not repeated.
    """
    priors, value = mcts.policy_value_eval(model, board, device, prior_temp=prior_temp)
    if not priors:  # legal but unencodable moves; guards a None from _select
        raise ValueError("No encodable legal moves in this position")
    if value_model is not None:
        _, value = mcts._forward_policy_value(value_model, board, device)
    for move, prior in priors.items():
        _add_child(node, move, prior)
    node.expanded = True
    return value


def _ref_simulate(node, model, board, device, c_puct, prior_temp, value_model=None,
                  path=None):
    """mcts._simulate at 02b66f3, verbatim except for module lookups, the
    _ref_* names and (C7b) _select's index turned into its move (the edge is
    node.children's read view, whose fields write the node's lists). One simulation from `node`, whose position is `board` (a private copy).
    Returns the leaf value from the perspective of `board`'s side to move.
    `path` (a _Path ending at `node`) enables repetition draws; None = off."""
    if node.terminal is not None:
        return node.terminal
    if not node.expanded:
        return _ref_expand(node, model, board, device, prior_temp, value_model)

    move = node.moves[mcts._select(node, c_puct)]
    edge = node.children[move]
    child = edge.child
    if child is None:
        irreversible = path is not None and board.is_irreversible(move)  # before push
        board.push(move)
        child = edge.child = mcts._new_node(board, path, irreversible)
    else:
        board.push(move)
    if path is not None:
        path.push(child.key, child.irreversible)
    leaf_v = -_ref_simulate(child, model, board, device, c_puct, prior_temp,
                            value_model, path)
    if path is not None:
        path.pop()

    edge.n += 1
    edge.w += leaf_v
    node.sum_n += 1
    return leaf_v


def _ref_run_search(model, board, device, num_simulations=100, c_puct=1.5,
                    prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
                    generator=None, value_model=None, repetition_draws=True):
    """mcts.run_search at 00214b5, verbatim except (C7b) _add_child (call with
    _ref_new_node patched in)."""
    if num_simulations < 1:
        raise ValueError("num_simulations must be >= 1")
    if board.is_game_over() or not any(board.legal_moves):
        raise ValueError("No legal moves in this position")

    root = _Node()

    priors, _ = mcts.policy_value_eval(model, board, device, prior_temp=prior_temp)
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
        _add_child(root, move, priors[move])
    root.expanded = True

    pre_root = _pre_root_counts(board) if repetition_draws else None
    root_key = board._transposition_key() if repetition_draws else None
    for _ in range(num_simulations):
        path = _Path(pre_root, root_key) if repetition_draws else None
        _ref_simulate(root, model, board.copy(), device, c_puct, prior_temp,
                      value_model, path)

    return root


def _ref_pick(root, temperature, generator=None):
    """The selection half of mcts.select_mcts_move at 00214b5, verbatim."""
    children = root.children
    moves = list(children.keys())

    if temperature and temperature > 0:
        visits = torch.tensor([children[m].n for m in moves], dtype=torch.float)
        scaled = (visits / visits.max()) ** (1.0 / temperature)
        probs = scaled / scaled.sum()
        idx = torch.multinomial(probs, 1, generator=generator).item()
        return moves[idx]

    best_n = max(children[m].n for m in moves)
    return min((m for m in moves if children[m].n == best_n), key=lambda m: m.uci())


def _ref_search(monkeypatch, *a, **kw):
    with monkeypatch.context() as m:
        m.setattr(mcts, "_new_node", _ref_new_node)
        return _ref_run_search(*a, **kw)


POSITIONS = [
    (),
    ("e4",),
    ("e4", "e5"),
    ("d4", "d5", "c4"),
    ("e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3"),
    SHUFFLE,                                    # the start position, twice
    SHUFFLE + SHUFFLE[:3],                      # twofold root, Ng8 is a threefold
    ("e4", "e5") + SHUFFLE + SHUFFLE,
    ("e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6"),   # Qxf7# is available
    ("f3", "e5", "g4"),                         # Qh4# is available
    ("e4", "d5", "exd5", "Qxd5", "Nc3", "Qa5", "d4", "c6", "Nf3", "Bf5"),
]


def _tree_items(root):
    """Every edge of the tree in order: (path, n, w, p, child terminal)."""
    return [(p, e.n, e.w, e.p, None if e.child is None else e.child.terminal)
            for p, e in _all_edges(root)]


@pytest.mark.parametrize("sans", POSITIONS, ids=lambda s: " ".join(s) or "start")
@pytest.mark.parametrize("eps", [0.0, 0.25])
@pytest.mark.parametrize("rep", [True, False])
def test_off_path_matches_the_reference(model, monkeypatch, sans, eps, rep):
    board = _board(*sans)
    kw = dict(num_simulations=40, dirichlet_eps=eps, repetition_draws=rep)
    new = run_search(model, board, CPU, generator=torch.Generator().manual_seed(7), **kw)
    ref = _ref_search(monkeypatch, model, board, CPU,
                      generator=torch.Generator().manual_seed(7), **kw)
    assert [(m, e.n, e.w, e.p) for m, e in new.children.items()] == \
        [(m, e.n, e.w, e.p) for m, e in ref.children.items()]
    assert _tree_items(new) == _tree_items(ref)
    assert new.sum_n == ref.sum_n == 40


@pytest.mark.parametrize("sans", POSITIONS, ids=lambda s: " ".join(s) or "start")
@pytest.mark.parametrize("eps", [0.0, 0.25])
def test_select_mcts_move_matches_the_reference(model, monkeypatch, sans, eps):
    board = _board(*sans)
    for temperature in (0.0, 1.0):
        g_new, g_ref = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        new = select_mcts_move(model, board, CPU, num_simulations=30,
                               temperature=temperature, dirichlet_eps=eps,
                               generator=g_new)
        root = _ref_search(monkeypatch, model, board, CPU, num_simulations=30,
                           dirichlet_eps=eps, generator=g_ref)
        assert new == _ref_pick(root, temperature, g_ref)
        assert torch.equal(g_new.get_state(), g_ref.get_state())


def test_pick_move_matches_the_reference_on_a_fixed_root(model):
    root = run_search(model, chess.Board(), CPU, num_simulations=50)
    for temperature in (0.0, 1e-3, 0.5, 1.0, 2.0):
        for seed in range(20):
            got = pick_move(root, temperature, torch.Generator().manual_seed(seed))
            want = _ref_pick(root, temperature, torch.Generator().manual_seed(seed))
            assert got == want
    # a tie on the max count goes to the smallest UCI
    tied = _Node()
    for uci, n in (("g1f3", 5), ("b1c3", 5), ("e2e4", 3)):
        i = _add_child(tied, chess.Move.from_uci(uci), 1 / 3)
        tied.N[i] = n
    assert pick_move(tied, 0.0) == _ref_pick(tied, 0.0) == chess.Move.from_uci("b1c3")


# --- 3 + 4. invariants and the oracle under sustained reuse ---------------------

def _reuse_game(model, sims, eps, temp_plies, max_plies, two_ply, seed,
                open_plies=0, stats=None):
    """One game with tree reuse on and repetition draws on. 1-ply: one tree
    shared by both sides (selfplay_gen); 2-ply: one tree per colour (match).
    After every search: _check_tree, root.sum_n == sims, and the oracle finds
    no mismatch. Before every re-rooted search: the stale draws the promoted
    subtree holds, and the visits _drop_stale_draws then removes (> 0 exactly
    when there was a stale draw). -> (stats, final board)."""
    stats = stats if stats is not None else dict.fromkeys(
        ("searches", "reroots", "stale", "stale_visits", "mismatches"), 0)
    gen = torch.Generator().manual_seed(seed)
    board = chess.Board()
    rng = random.Random(seed)
    for _ in range(open_plies):
        board.push(rng.choice(list(board.legal_moves)))
    trees = {chess.WHITE: None, chess.BLACK: None}
    prev = None  # 1-ply: (root, move)
    real_drop, dropped, reroots0 = mcts._drop_stale_draws, [], stats["reroots"]

    def spy(*a):
        dropped.append(real_drop(*a))
        return dropped[-1]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mcts, "_drop_stale_draws", spy)
        while rules.outcome(board) is None and len(board.move_stack) < max_plies:
            reuse = None
            if two_ply and trees[board.turn] is not None:
                root, plies = trees[board.turn]
                reuse = subtree(root, board.move_stack[plies:])
            elif not two_ply and prev is not None:
                reuse = subtree(prev[0], [prev[1]])
            if reuse is not None:
                stats["reroots"] += 1
                mismatches, stale = _oracle(reuse, board)
                assert mismatches == stale  # before cleanup: stale draws only
                stats["stale"] += stale
            root = run_search(model, board, CPU, num_simulations=sims,
                              dirichlet_eps=eps, generator=gen, reuse_root=reuse)
            stats["searches"] += 1
            if reuse is not None:
                assert root is reuse
                assert (dropped[-1] > 0) == (stale > 0)
                stats["stale_visits"] += dropped[-1]
            _check_tree(root)
            assert root.sum_n == sims
            mismatches, _ = _oracle(root, board)
            stats["mismatches"] += mismatches
            assert mismatches == 0
            temperature = 1.0 if len(board.move_stack) < temp_plies else 0.0
            move = pick_move(root, temperature, gen)
            if two_ply:
                trees[board.turn] = (root, len(board.move_stack))
            prev = (root, move)
            board.push(move)
    assert len(dropped) == stats["reroots"] - reroots0  # once per re-rooted search
    return stats, board


@pytest.mark.parametrize("two_ply", [False, True], ids=["1-ply", "2-ply"])
def test_invariants_and_oracle_over_full_games(model, two_ply, capsys):
    stats = None
    for seed in (2, 5):  # small-model games that finish in both modes
        stats, board = _reuse_game(model, sims=30, eps=0.25, temp_plies=10,
                                   max_plies=300, two_ply=two_ply, seed=seed,
                                   stats=stats)
        o = rules.outcome(board)
        assert o is not None  # a full game, not a capped one
        with capsys.disabled():
            print(f"\n[reuse {'2' if two_ply else '1'}-ply seed {seed}] "
                  f"{len(board.move_stack)} plies, "
                  f"{o.termination.name if o else 'CAPPED'}")
    with capsys.disabled():
        print(f"[reuse {'2' if two_ply else '1'}-ply totals] {stats}")
    assert stats["reroots"] > 0 and stats["mismatches"] == 0


@pytest.mark.skipif(not os.path.exists(G3), reason="needs gen_03")
@pytest.mark.parametrize("two_ply", [False, True], ids=["1-ply", "2-ply"])
def test_oracle_on_a_gen03_game(two_ply, capsys):
    """Real net, 100 sims: stale draws occur here without steering (§2.3)."""
    import play
    torch.set_num_threads(1)
    g3 = play.load_model(G3, CPU)
    eps, temp_plies, open_plies = (0.0, 0, 6) if two_ply else (0.25, 30, 0)
    stats, board = _reuse_game(g3, sims=100, eps=eps, temp_plies=temp_plies,
                               max_plies=160, two_ply=two_ply, seed=1,
                               open_plies=open_plies)
    with capsys.disabled():
        print(f"\n[gen_03 {'2' if two_ply else '1'}-ply] "
              f"{len(board.move_stack)} plies: {stats}")
    assert stats["reroots"] > 0 and stats["mismatches"] == 0


# --- 5. deterministic stale fixtures ---------------------------------------------

STALE_LINE = SHUFFLE[1:]  # Nf6 Ng1 Ng8, from the root after 1.Nf3


def _stale_fixture(monkeypatch, sans=()):
    """Search from `sans` so that `sans + Nf3 Nf6 Ng1 Ng8` is explored, then
    promote the subtree after Nf3. -> (new root, board after Nf3). Leaf values
    differ by ply (a constant would cancel along a line, sign alternating by
    depth), so every w off the draw is nonzero and must survive."""
    _stub_cycle(monkeypatch, value=lambda board: 0.1 * (1 + len(board.move_stack) % 4))
    board = _board(*sans)
    root = run_search(None, board, CPU, num_simulations=12)
    nf3 = board.parse_san("Nf3")
    board.push(nf3)
    return subtree(root, [nf3]), board


def test_5a_drop_stale_draws_arithmetic(monkeypatch):
    new_root, board = _stale_fixture(monkeypatch)
    draw, draw_edge = _node_at(new_root, board, STALE_LINE)
    assert _is_repetition_draw(draw) and draw_edge.n > 0  # present before fix-up
    assert _oracle(new_root, board) == (1, 1)
    ancestors = []  # (node, edge view) along the line, root first
    node, b = new_root, board.copy()
    for san in STALE_LINE:
        move = b.parse_san(san)
        b.push(move)
        ancestors.append((node, node.children[move]))
        node = node.children[move].child
    k = draw_edge.n
    assert ancestors[-1][1] == draw_edge  # same node and index
    assert all(e.w != 0.0 for _, e in ancestors[:-1])  # the w that must survive
    edges_before = {p: (e.n, e.w.hex()) for p, e in _all_edges(new_root)}
    sums_before = [n.sum_n for n, _ in ancestors]
    ancestor_edges = {e for _, e in ancestors}

    removed = _drop_stale_draws(new_root, _pre_root_counts(board),
                                board._transposition_key())

    assert removed == k
    assert draw_edge.child is None and draw_edge.n == 0
    assert [n.sum_n for n, _ in ancestors] == [s - k for s in sums_before]
    for p, e in _all_edges(new_root):
        n0, w0 = edges_before[p]
        assert e.w.hex() == w0  # every w bitwise unchanged
        assert e.n == (n0 - k if e in ancestor_edges else n0)
    _check_tree(new_root)
    assert _oracle(new_root, board) == (0, 0)


def test_5b_run_search_drops_the_stale_draw(monkeypatch):
    new_root, board = _stale_fixture(monkeypatch)
    calls = []
    real = mcts._drop_stale_draws

    def spy(*a):
        calls.append(real(*a))
        return calls[-1]

    monkeypatch.setattr(mcts, "_drop_stale_draws", spy)
    root = run_search(None, board, CPU, num_simulations=12, reuse_root=new_root)
    assert len(calls) == 1 and calls[0] > 0
    assert root is new_root and root.sum_n == 12
    _check_tree(root)
    assert _oracle(root, board) == (0, 0)
    # the edge was re-created under the new path: the start position is live now
    start, _ = _node_at(root, board, STALE_LINE)
    assert start.terminal is None and start.expanded


def test_5c_a_real_threefold_stays_a_draw(monkeypatch):
    # the start position occurs twice before the old root (plies 0 and 4)...
    new_root, board = _stale_fixture(monkeypatch, sans=SHUFFLE)
    draw, draw_edge = _node_at(new_root, board, STALE_LINE)
    assert _is_repetition_draw(draw)
    before = [(p, e.n, e.w.hex(), e.child) for p, e in _all_edges(new_root)]
    # ...so under the new root, reaching it again is still a threefold
    assert _drop_stale_draws(new_root, _pre_root_counts(board),
                             board._transposition_key()) == 0
    assert [(p, e.n, e.w.hex(), e.child) for p, e in _all_edges(new_root)] == before
    assert draw_edge.child is draw and draw.terminal == 0.0
    assert _oracle(new_root, board) == (0, 0)


# --- 6. noise on a reused root ----------------------------------------------------

def _reusable(model, sims=40):
    board = chess.Board()
    root = run_search(model, board, CPU, num_simulations=sims)
    move = max(root.children, key=lambda m: root.children[m].n)
    board.push(move)
    return subtree(root, [move]), board


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reused_root_gets_the_noise_a_fresh_root_would(model, seed):
    eps, alpha = 0.25, 0.3
    reuse, board = _reusable(model)
    p_pure = [e.p for e in reuse.children.values()]
    gen = torch.Generator().manual_seed(seed)
    clone = torch.Generator()
    clone.set_state(gen.get_state())
    noise_seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=clone).item())
    noise = np.random.default_rng(noise_seed).dirichlet([alpha] * len(p_pure))

    fresh_gen = torch.Generator()
    fresh_gen.set_state(gen.get_state())
    root = run_search(model, board, CPU, num_simulations=60, dirichlet_eps=eps,
                      dirichlet_alpha=alpha, generator=gen, reuse_root=reuse)
    assert [e.p for e in root.children.values()] == \
        [(1 - eps) * p + eps * x for p, x in zip(p_pure, noise)]
    # the same priors a fresh root gets from the same incoming generator state
    fresh = run_search(model, board, CPU, num_simulations=1, dirichlet_eps=eps,
                       dirichlet_alpha=alpha, generator=fresh_gen)
    assert list(root.children) == list(fresh.children)
    assert [e.p for e in root.children.values()] == [e.p for e in fresh.children.values()]
    assert torch.equal(gen.get_state(), clone.get_state())  # one draw, as fresh


def test_reused_root_priors_unchanged_without_noise(model):
    reuse, board = _reusable(model)
    p_pure = [e.p for e in reuse.children.values()]
    gen = torch.Generator().manual_seed(0)
    state = gen.get_state()
    root = run_search(model, board, CPU, num_simulations=60, generator=gen,
                      reuse_root=reuse)
    assert [e.p for e in root.children.values()] == p_pure
    assert torch.equal(gen.get_state(), state)


# --- 7. guards ------------------------------------------------------------------

def test_guard_wrong_position(model):
    reuse, board = _reusable(model)
    # same pieces and legal moves, castling rights stripped: another position
    other = chess.Board(board.fen().replace(" KQkq ", " - "))
    assert set(other.legal_moves) == set(board.legal_moves)
    assert other._transposition_key() != board._transposition_key()
    with pytest.raises(ValueError, match="position"):
        run_search(model, other, CPU, num_simulations=60, reuse_root=reuse)


def test_guard_wrong_move_set(model):
    reuse, _ = _reusable(model)
    with pytest.raises(ValueError, match="legal moves"):
        run_search(model, _board("d4", "d5"), CPU, num_simulations=60, reuse_root=reuse)


@pytest.mark.parametrize("built_with", [True, False])
def test_guard_other_repetition_rule(model, built_with):
    board = chess.Board()
    root = run_search(model, board, CPU, num_simulations=40, repetition_draws=built_with)
    move = max(root.children, key=lambda m: root.children[m].n)
    board.push(move)
    reuse = subtree(root, [move])
    with pytest.raises(ValueError, match="position" if not built_with else "repetition_draws"):
        run_search(model, board, CPU, num_simulations=60, reuse_root=reuse,
                   repetition_draws=not built_with)


def test_guard_terminal_or_unexpanded_node(model):
    board = chess.Board()
    for node in (_Node(), _Node(terminal=0.0, key=board._transposition_key())):
        with pytest.raises(ValueError, match="expanded, non-terminal"):
            run_search(model, board, CPU, num_simulations=10, reuse_root=node)


def test_guard_budget_already_spent(model):
    reuse, board = _reusable(model)
    n = reuse.sum_n
    assert n > 0
    with pytest.raises(ValueError, match="no new simulation"):
        run_search(model, board, CPU, num_simulations=n, reuse_root=reuse)
    # one more than inherited is fine: exactly one new simulation
    root = run_search(model, board, CPU, num_simulations=n + 1, reuse_root=reuse)
    assert root.sum_n == n + 1


# --- 8. plumbing ----------------------------------------------------------------

_CFG = dict(sims=6, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
            temp_plies=4, max_plies=14, start_fen=None, repetition_draws=True)


def _spy_selfplay(monkeypatch):
    """Record every run_search reuse_root and every subtree result."""
    seen, kept = [], []
    real_search, real_subtree = selfplay_gen.run_search, selfplay_gen.subtree

    def search(*a, **kw):
        seen.append(kw["reuse_root"])
        return real_search(*a, **kw)

    def sub(root, moves):
        kept.append(real_subtree(root, moves))
        return kept[-1]

    monkeypatch.setattr(selfplay_gen, "run_search", search)
    monkeypatch.setattr(selfplay_gen, "subtree", sub)
    return seen, kept


@pytest.mark.parametrize("cfg", [dict(_CFG, tree_reuse=False), dict(_CFG)],
                         ids=["off", "absent"])
def test_selfplay_off_never_reuses(model, monkeypatch, cfg):
    seen, kept = _spy_selfplay(monkeypatch)
    records, result, fens = selfplay_gen.play_one_game(model, CPU, 5, cfg)
    assert seen and all(r is None for r in seen) and kept == []
    # absent == off, record for record
    monkeypatch.undo()
    off = selfplay_gen.play_one_game(model, CPU, 5, dict(_CFG, tree_reuse=False))
    assert fens == off[2] and result == off[1]
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(records, off[0]))


def test_selfplay_on_passes_the_kept_subtree(model, monkeypatch):
    seen, kept = _spy_selfplay(monkeypatch)
    records, _, _ = selfplay_gen.play_one_game(model, CPU, 5, dict(_CFG, tree_reuse=True))
    assert seen[0] is None
    assert len(kept) == len(seen)  # one subtree call after every search
    assert all(s is k for s, k in zip(seen[1:], kept))
    assert any(s is not None for s in seen[1:])
    assert all(abs(float(r[2].sum()) - 1.0) < 1e-4 for r in records)


def test_selfplay_on_with_nothing_kept_searches_fresh(model, monkeypatch):
    seen, _ = _spy_selfplay(monkeypatch)
    monkeypatch.setattr(selfplay_gen, "subtree", lambda root, moves: None)
    selfplay_gen.play_one_game(model, CPU, 5, dict(_CFG, tree_reuse=True))
    assert len(seen) > 1 and all(r is None for r in seen)


@pytest.mark.parametrize("flag, want", [("on", True), ("off", False), (None, True)])
def test_selfplay_cli_sets_the_flag(model, monkeypatch, tmp_path, flag, want):
    path = tmp_path / "model.pth"
    torch.save(model.state_dict(), path)
    got = []
    real = selfplay_gen.play_one_game

    def spy(m, device, game_seed, cfg):
        got.append(cfg["tree_reuse"])
        return real(m, device, game_seed, cfg)

    monkeypatch.setattr(selfplay_gen, "play_one_game", spy)
    argv = ["--model", str(path), "--out-dir", str(tmp_path / "sp"), "--games", "1",
            "--chunk", "1", "--sims", "3", "--workers", "1", "--max-plies", "6"]
    argv += ["--tree-reuse", flag] if flag else []
    assert selfplay_gen.main(argv) == 0
    assert got == [want]
    with open(tmp_path / "sp" / "meta.json") as f:
        assert json.load(f)["args"]["tree_reuse"] == (flag or "on")


_MOPTS = dict(sims=6, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0,
              dirichlet_alpha=0.3, repetition_draws=True)


def _spy_match(monkeypatch):
    """Record (side to move, reuse_root) per reuse search, (root, moves,
    result) per subtree call, and every select_move call."""
    searches, subs, selects = [], [], []
    real_search, real_subtree, real_select = match.run_search, match.subtree, match.select_move

    def search(model, board, *a, **kw):
        root = real_search(model, board, *a, **kw)
        searches.append((board.turn, kw["reuse_root"], root))
        return root

    def sub(root, moves):
        subs.append((root, list(moves), real_subtree(root, moves)))
        return subs[-1][2]

    def select(model, board, *a, **kw):
        selects.append(board.turn)
        return real_select(model, board, *a, **kw)

    monkeypatch.setattr(match, "run_search", search)
    monkeypatch.setattr(match, "subtree", sub)
    monkeypatch.setattr(match, "select_move", select)
    return searches, subs, selects


@pytest.mark.parametrize("opts", [dict(_MOPTS, tree_reuse=False), dict(_MOPTS)],
                         ids=["off", "absent"])
def test_match_off_uses_select_move(model, monkeypatch, opts):
    searches, subs, selects = _spy_match(monkeypatch)

    def boom(*a, **kw):
        raise AssertionError("reuse path taken with reuse off")

    monkeypatch.setattr(match, "select_mcts_move_reusing", boom)
    _, plies, _ = match.play_game_ending(model, model, CPU, [], 10, "mcts", "mcts",
                                         0.0, opts)
    assert len(selects) == plies == 10 and searches == [] and subs == []


def test_match_on_keeps_one_tree_per_colour(model, monkeypatch):
    searches, subs, selects = _spy_match(monkeypatch)
    opts = dict(_MOPTS, sims=40, tree_reuse=True)  # enough to visit grandchildren
    _, plies, _ = match.play_game_ending(model, model, CPU, [], 12, "mcts", "mcts",
                                         0.0, opts)
    assert selects == [] and len(searches) == plies == 12
    assert searches[0][1] is None and searches[1][1] is None  # each side's first
    assert len(subs) == 10
    for i, (root, moves, result) in enumerate(subs):
        turn, reuse, _ = searches[i + 2]
        assert root is searches[i][2]           # this side's previous root
        assert len(moves) == 2                  # its own move + the reply
        assert reuse is result                  # identity
        assert turn == searches[i][0]
    assert any(r is not None for _, r, _ in searches[2:])


def test_match_on_with_nothing_kept_searches_fresh(model, monkeypatch):
    searches, _, _ = _spy_match(monkeypatch)
    monkeypatch.setattr(match, "subtree", lambda root, moves: None)
    match.play_game_ending(model, model, CPU, [], 8, "mcts", "mcts", 0.0,
                           dict(_MOPTS, tree_reuse=True))
    assert len(searches) == 8 and all(r is None for _, r, _ in searches)


def test_match_non_mcts_side_ignores_tree_reuse(model, monkeypatch):
    searches, _, selects = _spy_match(monkeypatch)
    match.play_game_ending(model, model, CPU, [], 8, "policy", "mcts", 0.0,
                           dict(_MOPTS, tree_reuse=True))
    assert selects == [chess.WHITE] * 4
    assert [t for t, _, _ in searches] == [chess.BLACK] * 4


@pytest.mark.parametrize("a_is_white", [True, False])
def test_match_tree_reuse_follows_the_model_across_colours(monkeypatch, a_is_white):
    monkeypatch.setattr(match, "_CFG", dict(
        device=CPU, model_a="A", model_b="B", value_a=None, value_b=None, max_plies=300,
        engine_a="mcts", engine_b="mcts", temperature=0.0, open_plies=0,
        mcts_opts_a=dict(_MOPTS, tree_reuse=True),
        mcts_opts_b=dict(_MOPTS, tree_reuse=False)))
    reused, selected = [], []

    def shuffle(board):
        return board.parse_san(SHUFFLE[len(board.move_stack) % 4])

    def fake_reuse(model, board, device, temperature, opts, value, tree):
        reused.append((model, board.turn, tree))
        return shuffle(board), ("tree", model, len(board.move_stack))

    def fake_select(model, board, device, engine, temperature, opts, value_model=None):
        selected.append((model, board.turn))
        return shuffle(board)

    monkeypatch.setattr(match, "select_mcts_move_reusing", fake_reuse)
    monkeypatch.setattr(match, "select_move", fake_select)
    _, _, result, plies, _, _ = match._play_job((0, a_is_white, 0))
    assert (result, plies) == ("1/2-1/2", 8)
    a_colour = chess.WHITE if a_is_white else chess.BLACK
    assert {(m, t) for m, t, _ in reused} == {("A", a_colour)}
    assert set(selected) == {("B", not a_colour)}
    # the tree handed back is the one this side's previous call returned
    a_plies = [0, 2, 4] if a_is_white else [1, 3, 5]  # A's searches before its last
    assert reused[0][2] is None
    assert [tree for _, _, tree in reused[1:]] == [("tree", "A", p) for p in a_plies]


@pytest.mark.parametrize("argv, want", [
    ([], (True, True)),  # on is the arena default
    (["--tree-reuse", "off"], (False, False)),
    (["--tree-reuse", "on"], (True, True)),
    (["--tree-reuse", "off", "--tree-reuse-a", "on"], (True, False)),
    (["--tree-reuse", "on", "--tree-reuse-b", "off"], (True, False)),
])
def test_match_cli_builds_per_side_tree_reuse(monkeypatch, capsys, tmp_path, argv, want):
    got = {}

    def fake_init(*args):
        got["a"], got["b"] = args[8]["tree_reuse"], args[11]["tree_reuse"]

    results = [(0, True, "1/2-1/2", 8, "THREEFOLD_REPETITION", []),
               (1, False, "1-0", 31, "CHECKMATE", [])]
    monkeypatch.setattr(match, "_init_worker", fake_init)
    monkeypatch.setattr(match, "_play_job", lambda job: results[job[0]])
    out = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y",
                                      "--engine", "mcts", "--games", "2",
                                      "--results-json", str(out)] + argv)
    match.main()
    assert (got["a"], got["b"]) == want
    captured = capsys.readouterr()
    text = captured.out
    if want[0] == want[1]:
        assert f"tree_reuse={'on' if want[0] else 'off'}\n" in text
    else:
        assert "tree_reuse=on" in text and "tree_reuse=off" in text
    assert ("warning: tree reuse is off" in captured.err) == (not all(want))
    assert json.loads(out.read_text()) == [list(r) for r in results]


@pytest.mark.parametrize("engines, reuse, want", [
    (("mcts", "mcts"), ("on", "on"), None),
    (("mcts", "mcts"), ("off", "on"), "Model A:"),
    (("mcts", "mcts"), ("on", "off"), "Model B:"),
    (("mcts", "mcts"), ("off", "off"), "Model A and B:"),
    (("policy", "mcts"), ("off", "on"), None),  # reuse only means something for mcts
    (("policy", "topk-value"), ("off", "off"), None),
])
def test_match_reuse_warning(engines, reuse, want):
    msg = match.reuse_warning(*engines, *reuse)
    if want is None:
        assert msg is None
    else:
        assert msg.startswith("warning: tree reuse is off for ") and want in msg


@pytest.mark.parametrize("flag, warns", [("on", True), ("off", False)])
def test_selfplay_reuse_warning(flag, warns):
    msg = selfplay_gen.reuse_warning(argparse.Namespace(tree_reuse=flag))
    assert (msg is not None) == warns
    if warns:
        assert msg.startswith("warning: --tree-reuse on")


def test_match_without_results_json_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(match, "_init_worker", lambda *a: None)
    monkeypatch.setattr(match, "_play_job",
                        lambda job: (job[0], job[1], "1/2-1/2", 8, "THREEFOLD_REPETITION", []))
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y",
                                      "--games", "2"])
    match.main()
    assert os.listdir(tmp_path) == []
