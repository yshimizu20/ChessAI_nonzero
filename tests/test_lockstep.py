"""Tests for lockstep batched MCTS (tasks/todo_batched_mcts.md §5 in the main
checkout): the search as a coroutine, the batched evaluator, and the lockstep
self-play driver.

CPU, random-init ChessModels (the `net` / `_cfg` conventions of
tests/test_selfplay_gen.py), a few sims. Identity tests compare against a
frozen copy of the search at 02b66f3 (`_ref02b_*`) or, for the lockstep
driver, against the sequential play_chunk with an evaluator stub that makes
the batched path call the per-board one (a real batched forward is not
bit-identical to batch 1). MPS tests skip when MPS is unavailable.
"""

import json
import random
from collections import Counter

import chess
import numpy as np
import pytest
import torch

from chess_engine import selfplay_gen
from chess_engine.inference import (_forward_policy_value, _forward_policy_value_batch,
                                    _legal_values, policy_value_eval,
                                    policy_value_eval_batch)
from chess_engine.model.model import ChessModel, PolicyModel
from chess_engine.search import mcts
from chess_engine.search.mcts import (_add_child, _backup, _check_tree, _descend, _expand_with,
                                      _Node, _single_evaluator, drive, run_search,
                                      search_coroutine, subtree)

CPU = torch.device("cpu")
HAS_MPS = torch.backends.mps.is_available()


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def _random_boards(n, seed, lo=0, hi=60):
    """n boards with legal moves after lo..hi random plies (full move stacks)."""
    r = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(r.randint(lo, hi)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(r.choice(moves))
        if any(b.legal_moves):
            out.append(b)
    return out


# Hand-picked corners: promotions (incl. underpromotion squares), a single
# legal move, black to move.
SPECIAL_FENS = [
    "8/P6k/8/8/8/8/6Kp/8 w - - 0 1",        # white promotes, black pawn on h2
    "8/P6k/8/8/8/8/6Kp/8 b - - 0 1",        # black to move, promotes
    "1n5k/P7/8/8/8/8/8/K7 w - - 0 1",       # promotion with a capture option
    "k7/8/1K6/8/8/8/8/R7 b - - 0 1",        # black in check: one legal move (Kb8)
    "4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1",      # black promotes, with a capture option
]


def _eval_boards():
    boards = _random_boards(14, seed=7)
    for fen in SPECIAL_FENS:
        b = chess.Board(fen)
        if any(b.legal_moves):
            boards.append(b)
    return boards


# 4. Batched evaluator --------------------------------------------------------

def test_eval_boards_cover_the_corners():
    boards = _eval_boards()
    assert len(boards) >= 16
    assert {b.turn for b in boards} == {chess.WHITE, chess.BLACK}
    assert any(m.promotion for b in boards for m in b.legal_moves)
    assert any(len(list(b.legal_moves)) == 1 for b in boards)


def _compare_batch(net, boards, device, prior_tol, value_tol, prior_temp=1.0):
    batch = policy_value_eval_batch(net, boards, device, prior_temp=prior_temp)
    assert len(batch) == len(boards)
    for b, (priors, value) in zip(boards, batch):
        ref_priors, ref_value = policy_value_eval(net, b, CPU, prior_temp=prior_temp)
        assert list(priors) == list(ref_priors)  # keys and their order
        if prior_tol == 0:
            assert priors == ref_priors and value == ref_value
        else:
            assert max(abs(priors[m] - ref_priors[m]) for m in priors) <= prior_tol
            assert abs(value - ref_value) <= value_tol
        assert isinstance(value, float)


def test_batched_priors_match_per_board_on_cpu(net):
    _compare_batch(net, _eval_boards(), CPU, prior_tol=1e-4, value_tol=1e-5)
    _compare_batch(net, _eval_boards(), CPU, prior_tol=1e-4, value_tol=1e-5, prior_temp=1.7)


def test_batch_of_one_is_exact_on_cpu(net):
    for b in _eval_boards():
        _compare_batch(net, [b], CPU, prior_tol=0, value_tol=0)


@pytest.mark.skipif(not HAS_MPS, reason="MPS not available")
def test_batched_priors_match_per_board_on_mps(net):
    mps = torch.device("mps")
    net_mps = ChessModel(verbose=False).eval()
    net_mps.load_state_dict(net.state_dict())
    net_mps.to(mps)
    boards = _eval_boards()
    batch = policy_value_eval_batch(net_mps, boards, mps)
    for b, (priors, value) in zip(boards, batch):
        ref_priors, ref_value = policy_value_eval(net, b, CPU)
        assert list(priors) == list(ref_priors)
        assert max(abs(priors[m] - ref_priors[m]) for m in priors) <= 1e-4
        assert abs(value - ref_value) <= 1e-5


def test_forward_batch_shapes_and_logits(net):
    boards = _eval_boards()
    policy, values = _forward_policy_value_batch(net, boards, CPU)
    assert policy.device.type == "cpu" and tuple(policy.shape) == (len(boards), 8, 8, 73)
    assert len(values) == len(boards) and all(isinstance(v, float) for v in values)
    for i, b in enumerate(boards):  # the permute: logits land where _legal_values reads
        ref_policy, ref_value = _forward_policy_value(net, b, CPU)
        _, vals = _legal_values(b, policy[i])
        _, ref_vals = _legal_values(b, ref_policy)
        assert torch.allclose(vals, ref_vals, atol=1e-4, rtol=0)
        assert abs(values[i] - ref_value) <= 1e-5


def test_batch_with_policy_only_model_raises():
    torch.manual_seed(0)
    policy_net = PolicyModel().eval()
    with pytest.raises(ValueError, match="policy-only"):
        policy_value_eval_batch(policy_net, _eval_boards()[:3], CPU)


# Frozen reference: the search at 02b66f3 ------------------------------------
# run_search, _search_reused, _simulate and _expand verbatim, except that
# every mcts name is looked up through the module object (so monkeypatches on
# it apply to both arms), the functions are renamed _ref02b_*, and (C7b) an
# edge is added with _add_child and _select's index is turned into its move;
# `node.children[move]` is the read view whose fields write the node's lists.

def _ref02b_expand(node, model, board, device, prior_temp, value_model=None):
    priors, value = mcts.policy_value_eval(model, board, device, prior_temp=prior_temp)
    if not priors:  # legal but unencodable moves; guards a None from _select
        raise ValueError("No encodable legal moves in this position")
    if value_model is not None:
        _, value = mcts._forward_policy_value(value_model, board, device)
    for move, prior in priors.items():
        mcts._add_child(node, move, prior)
    node.expanded = True
    return value


def _ref02b_simulate(node, model, board, device, c_puct, prior_temp, value_model=None,
                     path=None):
    if node.terminal is not None:
        return node.terminal
    if not node.expanded:
        return _ref02b_expand(node, model, board, device, prior_temp, value_model)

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
    leaf_v = -_ref02b_simulate(child, model, board, device, c_puct, prior_temp,
                               value_model, path)
    if path is not None:
        path.pop()

    edge.n += 1
    edge.w += leaf_v
    node.sum_n += 1
    return leaf_v


def _ref02b_run_search(model, board, device, num_simulations=100, c_puct=1.5,
                       prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
                       generator=None, value_model=None, repetition_draws=True,
                       reuse_root=None):
    if num_simulations < 1:
        raise ValueError("num_simulations must be >= 1")
    if board.is_game_over() or not any(board.legal_moves):
        raise ValueError("No legal moves in this position")

    if reuse_root is not None:
        return _ref02b_search_reused(model, board, device, num_simulations, c_puct,
                                     prior_temp, dirichlet_eps, dirichlet_alpha,
                                     generator, value_model, repetition_draws,
                                     reuse_root)

    root = mcts._Node()

    priors, _ = mcts.policy_value_eval(model, board, device, prior_temp=prior_temp)
    moves = list(priors.keys())
    if not moves:  # legal but unencodable moves
        raise ValueError("No encodable legal moves in this position")
    if dirichlet_eps > 0:
        noise = mcts._dirichlet_noise(len(moves), dirichlet_alpha, generator)
        for i, move in enumerate(moves):
            priors[move] = (1 - dirichlet_eps) * priors[move] + dirichlet_eps * noise[i]
    for move in moves:
        mcts._add_child(root, move, priors[move])
    root.expanded = True

    pre_root = mcts._pre_root_counts(board) if repetition_draws else None
    root_key = board._transposition_key() if repetition_draws else None
    for _ in range(num_simulations):
        path = mcts._Path(pre_root, root_key) if repetition_draws else None
        _ref02b_simulate(root, model, board.copy(), device, c_puct, prior_temp,
                         value_model, path)

    assert root.sum_n == num_simulations, (root.sum_n, num_simulations)
    return root


def _ref02b_search_reused(model, board, device, num_simulations, c_puct, prior_temp,
                          dirichlet_eps, dirichlet_alpha, generator, value_model,
                          repetition_draws, root):
    mcts._check_reuse_root(root, board, repetition_draws)
    pre_root = mcts._pre_root_counts(board) if repetition_draws else None
    root_key = board._transposition_key() if repetition_draws else None
    if repetition_draws:
        mcts._drop_stale_draws(root, pre_root, root_key)
    sims = num_simulations - root.sum_n
    if sims < 1:
        raise ValueError(f"reuse_root already has {root.sum_n} visits; "
                         f"num_simulations={num_simulations} leaves no new simulation")
    if dirichlet_eps > 0:
        edges = list(root.children.values())
        noise = mcts._dirichlet_noise(len(edges), dirichlet_alpha, generator)
        for i, edge in enumerate(edges):
            edge.p = (1 - dirichlet_eps) * edge.p + dirichlet_eps * noise[i]

    for _ in range(sims):
        path = mcts._Path(pre_root, root_key) if repetition_draws else None
        _ref02b_simulate(root, model, board.copy(), device, c_puct, prior_temp,
                         value_model, path)

    assert root.sum_n == num_simulations, (root.sum_n, num_simulations)
    return root


def _tree(node):
    """Everything the search stores, as nested tuples, children in dict order."""
    return (node.sum_n, node.expanded, node.terminal, node.key, node.irreversible,
            [(m.uci(), e.n, e.w, e.p, None if e.child is None else _tree(e.child))
             for m, e in node.children.items()])


def _root_items(root):
    return [(m, e.n, e.w, e.p) for m, e in root.children.items()]


def _board(*sans, fen=None):
    board = chess.Board(fen) if fen else chess.Board()
    for san in sans:
        board.push_san(san)
    return board


SHUFFLE = ("Nf3", "Nf6", "Ng1", "Ng8")
MATE_IN_1 = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"        # Ra8#
SEARCH_BOARDS = [
    lambda: _board(),
    lambda: _board("e4"),
    lambda: _board("e4", "e5", "Nf3", "Nc6", "Bb5"),
    lambda: _board("d4", "d5", "c4", "e6", "Nc3", "Nf6"),
    lambda: _board(*SHUFFLE),                                  # start position again
    lambda: _board(*(SHUFFLE + SHUFFLE[:3])),                  # Ng8 makes a threefold
    lambda: _board(fen=MATE_IN_1),
    lambda: _board("Kf8", fen="6k1/8/6K1/8/8/8/8/Q7 b - - 0 1"),
    lambda: _board(fen="7k/8/6K1/8/8/8/8/Q7 w - - 0 1"),       # K+Q vs K
    lambda: _board(fen="4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1"),    # promotions
    lambda: _board(fen="r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),  # castling
]


def _both(net, board, seed, ref=False, **kw):
    gen = torch.Generator().manual_seed(seed)
    fn = _ref02b_run_search if ref else run_search
    return fn(net, board, CPU, generator=gen, **kw)


# 1. Sequential search unchanged ----------------------------------------------

@pytest.mark.parametrize("eps", [0.0, 0.25])
@pytest.mark.parametrize("rep", [True, False])
def test_fresh_search_equals_02b66f3(net, eps, rep):
    kinds = {"terminal": 0, "repetition": 0}
    for i, make in enumerate(SEARCH_BOARDS):
        board = make()
        kw = dict(num_simulations=40, dirichlet_eps=eps, repetition_draws=rep)
        want = _both(net, board, i, ref=True, **kw)
        got = _both(net, board, i, **kw)
        assert _root_items(got) == _root_items(want)
        assert _tree(got) == _tree(want)
        _check_tree(got)
        assert got.sum_n == 40
        _count_terminals(got, kinds)
    assert kinds["terminal"] >= 1  # not vacuous: terminal leaves were backed up
    if rep:
        assert kinds["repetition"] >= 1
    else:
        assert kinds["repetition"] == 0


def _count_terminals(node, kinds):
    for e in node.children.values():
        c = e.child
        if c is None:
            continue
        if c.terminal is not None:
            kinds["repetition" if c.key is not None else "terminal"] += 1
        else:
            _count_terminals(c, kinds)


@pytest.mark.parametrize("eps", [0.0, 0.25])
@pytest.mark.parametrize("rep", [True, False])
def test_reused_search_equals_02b66f3(net, eps, rep):
    """Search, take the subtree under the most-visited move, search again
    from it, twice (two plies of reuse), in both implementations."""
    for i, make in enumerate(SEARCH_BOARDS[:6]):
        trees = []
        for ref in (True, False):
            board = make()
            gen = torch.Generator().manual_seed(100 + i)
            fn = _ref02b_run_search if ref else run_search
            kw = dict(num_simulations=40, dirichlet_eps=eps, repetition_draws=rep,
                      generator=gen)
            root = fn(net, board, CPU, **kw)
            out = []
            for _ in range(2):
                move = mcts.pick_move(root, 0.0)
                reuse = subtree(root, [move])
                board.push(move)
                if reuse is None or board.is_game_over():
                    break
                root = fn(net, board, CPU, reuse_root=reuse, **kw)
                out.append(_tree(root))
                if not ref:
                    _check_tree(root)
                    assert root.sum_n == 40
            trees.append(out)
        assert len(trees[0]) == 2 and trees[0] == trees[1]


def test_value_model_search_equals_02b66f3(net, monkeypatch):
    """Equal roots with a second net scoring leaves; the value net runs exactly
    once per leaf expansion and never for the root (a spy on the name
    _single_evaluator calls)."""
    torch.manual_seed(1)
    value_net = ChessModel(verbose=False).eval()
    calls = []
    real = mcts._forward_policy_value

    def spy(model, board, device):
        if model is value_net:
            calls.append(board.fen())
        return real(model, board, device)

    monkeypatch.setattr(mcts, "_forward_policy_value", spy)
    for i, make in enumerate(SEARCH_BOARDS):
        board = make()
        kw = dict(num_simulations=40, dirichlet_eps=0.25, value_model=value_net)
        want = _both(net, board, i, ref=True, **kw)
        calls.clear()
        got = _both(net, board, i, **kw)
        assert _tree(got) == _tree(want)
        assert len(calls) == _count_expanded(got) - 1  # leaves only, not the root


def _count_expanded(node):
    return node.expanded + sum(_count_expanded(e.child) for e in node.children.values()
                               if e.child is not None)


# 2. Coroutine protocol -----------------------------------------------------

def _run_recording(search, evaluate):
    """drive(), recording every request as (board copy, need_value)."""
    requests = []

    def recording(board, need_value):
        requests.append((board.copy(), need_value))
        return evaluate(board, need_value)

    return drive(search, recording), requests


def test_fresh_search_request_count_and_flags(net):
    evaluate = _single_evaluator(net, CPU)
    saw_terminal = False
    for make in SEARCH_BOARDS:
        board = make()
        root, requests = _run_recording(search_coroutine(board, num_simulations=40), evaluate)
        _check_tree(root)
        assert root.sum_n == 40
        assert requests[0][1] is False and requests[0][0] == board
        assert requests[0][0].move_stack == board.move_stack
        assert all(need for _, need in requests[1:])
        leaves = _count_expanded(root) - 1
        assert len(requests) == 1 + leaves  # one request per non-terminal simulation
        saw_terminal |= leaves < 40
        # (d) each leaf board extends the root board by the moves of a tree path
        reached = set()
        for leaf_board, _ in requests[1:]:
            n = len(board.move_stack)
            assert leaf_board.move_stack[:n] == board.move_stack
            extra = leaf_board.move_stack[n:]
            assert extra
            node = root
            for move in extra:
                node = node.children[move].child
            assert node.expanded and id(node) not in reached
            reached.add(id(node))
    assert saw_terminal  # some simulation ended at a terminal without a request


def test_reused_search_never_asks_for_the_root(net):
    evaluate = _single_evaluator(net, CPU)
    board = _board("e4", "e5")
    root = run_search(net, board, CPU, num_simulations=40)
    move = mcts.pick_move(root, 0.0)
    reuse = subtree(root, [move])
    board.push(move)
    before = reuse.sum_n
    root2, requests = _run_recording(
        search_coroutine(board, num_simulations=40, reuse_root=reuse), evaluate)
    assert root2 is reuse and root2.sum_n == 40
    assert requests and all(need for _, need in requests)
    assert len(requests) <= 40 - before
    _check_tree(root2)


def _terminal_only_root(num_simulations):
    """A reusable root for MATE_IN_1 with num_simulations - 1 visits, all on
    Ra8# (a terminal child): its next simulation hits the terminal again."""
    board = chess.Board(MATE_IN_1)
    mate = board.parse_san("Ra8#")
    root = _Node(key=board._transposition_key())
    moves = list(board.legal_moves)
    for m in moves:
        _add_child(root, m, 0.9 if m == mate else 0.1 / (len(moves) - 1))
    root.expanded = True
    k = num_simulations - 1
    edge = root.children[mate]
    edge.child = _Node(terminal=-1.0)
    edge.n, edge.w = k, float(k)
    root.sum_n = k
    _check_tree(root)
    return board, root


def test_search_ending_at_terminals_returns_without_a_request():
    board, root = _terminal_only_root(10)
    search = search_coroutine(board, num_simulations=10, reuse_root=root)
    with pytest.raises(StopIteration) as done:
        next(search)
    assert done.value.value is root
    assert root.sum_n == 10 and root.children[board.parse_san("Ra8#")].n == 10
    _check_tree(root)


def test_guards_raise_before_any_request(net):
    with pytest.raises(ValueError, match="num_simulations"):
        next(search_coroutine(chess.Board(), num_simulations=0))
    with pytest.raises(ValueError, match="No legal moves"):
        next(search_coroutine(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")))


def test_drive_does_not_swallow_an_evaluator_stop_iteration():
    """An evaluator's StopIteration must propagate, not pass for a finished
    search returning its payload."""
    def evaluate(board, need_value):
        raise StopIteration("not a root")

    with pytest.raises(StopIteration):
        drive(search_coroutine(chess.Board(), num_simulations=2), evaluate)


# 3. Backup sign ------------------------------------------------------------

def test_backup_sign_on_a_hand_built_tree(net):
    """root -(e4)-> child (expanded) -(e5)-> unexpanded grandchild. One
    simulation whose leaf value is 0.37 from the grandchild's side to move:
    the edge into the grandchild gets -0.37, the edge into the child +0.37."""
    board = chess.Board()
    e4, e5 = chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")
    root = _Node()
    moves = list(board.legal_moves)
    for m in moves:
        _add_child(root, m, 0.9 if m == e4 else 0.1 / (len(moves) - 1))
    root.expanded = True
    child = _Node()
    after_e4 = board.copy()
    after_e4.push(e4)
    replies = list(after_e4.legal_moves)
    for m in replies:
        _add_child(child, m, 0.9 if m == e5 else 0.1 / (len(replies) - 1))
    child.expanded = True
    root_edge = root.children[e4]
    root_edge.child, root_edge.n = child, 1  # the child's own expansion visit
    root.sum_n = 1
    _check_tree(root)

    search = search_coroutine(board, num_simulations=2, repetition_draws=False,
                              reuse_root=root)
    leaf_board, need_value = next(search)
    assert need_value and leaf_board.move_stack == [e4, e5]
    priors, _ = policy_value_eval(net, leaf_board, CPU)
    with pytest.raises(StopIteration) as done:
        search.send((priors, 0.37))
    assert done.value.value is root

    grand_edge = child.children[e5]
    grandchild = grand_edge.child
    assert grand_edge.w == -0.37 and grand_edge.n == 1
    assert root_edge.w == 0.37 and root_edge.n == 2
    assert root.sum_n == 2 and child.sum_n == 1 and grandchild.sum_n == 0
    assert grandchild.expanded and list(grandchild.children) == list(priors)
    assert all(e.n == 0 for m, e in root.children.items() if m != e4)
    _check_tree(root)


def test_backup_alone():
    a, b = _Node(), _Node()
    ia = _add_child(a, chess.Move.from_uci("e2e4"), 0.5)
    ib = _add_child(b, chess.Move.from_uci("e7e5"), 0.5)
    _backup([(a, ia), (b, ib)], 0.25)
    assert (b.N[ib], b.W[ib], a.N[ia], a.W[ia], a.sum_n, b.sum_n) == (1, -0.25, 1, 0.25, 1, 1)



# 5. Lockstep identity (plumbing) ---------------------------------------------

KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"
MATED = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"   # black is checkmated: no request at all


def _cfg(**kw):
    cfg = dict(sims=8, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
               temp_plies=4, max_plies=40, start_fen=KQK, repetition_draws=True)
    cfg.update(kw)
    return cfg


def _stub_batch(monkeypatch, calls=None):
    """§3.5 identity stub: the batched evaluator calls the per-board one."""
    def stub(model, boards, device, prior_temp):
        if calls is not None:
            calls.append(len(boards))
        return [policy_value_eval(model, b, device, prior_temp) for b in boards]

    monkeypatch.setattr(selfplay_gen, "policy_value_eval_batch", stub)


def _part_bytes(arrays, tmp_path, name):
    path = tmp_path / name
    selfplay_gen.write_part(arrays, str(path))
    return path.read_bytes()


def _assert_same_part(a, b):
    assert set(a) == set(b) == set(selfplay_gen.PART_KEYS)
    for key in selfplay_gen.PART_KEYS:
        assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key


@pytest.mark.parametrize("tree_reuse", [False, True])
def test_lockstep_equals_sequential_bytes(net, monkeypatch, tmp_path, tree_reuse):
    cfg = _cfg(tree_reuse=tree_reuse)
    games, seed = range(8), 0
    with torch.no_grad():
        played = [selfplay_gen.play_one_game(net, CPU, seed * selfplay_gen.GAME_SEED_STRIDE + g,
                                             cfg) for g in games]
        want = selfplay_gen.play_chunk(net, CPU, games, seed, cfg)
    # Preconditions: the comparison is not vacuous.
    results = [r for _, r, _ in played]
    plies = [len(fens) for _, _, fens in played]
    assert sum(r != "*" for r in results) >= 2 and "*" in results
    assert any(plies[i] > plies[j] for i in range(8) for j in range(i + 1, 8))
    want_bytes = _part_bytes(want, tmp_path, "seq.npz")

    _stub_batch(monkeypatch)
    for k in (1, 3, 8):
        hist = Counter()
        with torch.no_grad():
            got = selfplay_gen.play_chunk_lockstep(net, CPU, games, seed, cfg, k, hist)
        _assert_same_part(got, want)
        assert _part_bytes(got, tmp_path, f"lock{k}.npz") == want_bytes
        assert max(hist) <= k


# 6. Driver edge cases --------------------------------------------------------

def test_batch_larger_than_chunk(net, monkeypatch):
    cfg = _cfg(sims=4)
    with torch.no_grad():
        want = selfplay_gen.play_chunk(net, CPU, [5, 2, 7], 1, cfg)
        _stub_batch(monkeypatch)
        hist = Counter()
        got = selfplay_gen.play_chunk_lockstep(net, CPU, [5, 2, 7], 1, cfg, 64, hist)
    _assert_same_part(got, want)
    assert max(hist) <= 3


def test_games_may_be_a_one_shot_iterator(net, monkeypatch):
    cfg = _cfg(sims=4)
    with torch.no_grad():
        want = selfplay_gen.play_chunk(net, CPU, [0, 1, 2], 0, cfg)
        _assert_same_part(selfplay_gen.play_chunk(net, CPU, iter([0, 1, 2]), 0, cfg), want)
        _stub_batch(monkeypatch)
        got = selfplay_gen.play_chunk_lockstep(net, CPU, iter([0, 1, 2]), 0, cfg, 2)
    _assert_same_part(got, want)
    assert want["stats"][0] + want["stats"][1] == 3


def test_many_games_that_end_before_their_first_request(net, monkeypatch):
    calls = []
    _stub_batch(monkeypatch, calls)
    cfg = _cfg(start_fen=MATED)
    got = selfplay_gen.play_chunk_lockstep(net, CPU, range(1100), 0, cfg, 2)
    stats = dict(zip(selfplay_gen.STATS_FIELDS, got["stats"].tolist()))
    assert stats == {"games_kept": 1100, "capped": 0, "W": 1100, "D": 0, "L": 0}
    assert len(got["z"]) == 0 and calls == []


def test_search_that_finishes_without_a_request_is_delivered(net, monkeypatch):
    """A game whose one search returns on its first next() (every simulation
    hits a terminal) still gets its root and finishes."""
    roots, received = [], []

    def stub_game(game_seed, cfg):
        board, root = _terminal_only_root(10)
        roots.append(root)
        got = yield board, dict(num_simulations=10, c_puct=1.5, prior_temp=1.0,
                                dirichlet_eps=0.0, dirichlet_alpha=0.3, generator=None,
                                repetition_draws=True, reuse_root=root), 0
        received.append(got)
        return [], "1-0", []

    calls = []
    _stub_batch(monkeypatch, calls)
    monkeypatch.setattr(selfplay_gen, "_game_coroutine", stub_game)
    got = selfplay_gen.play_chunk_lockstep(net, CPU, [0, 1], 0, _cfg(), 2)
    assert len(roots) == 2 and received == roots and calls == []
    assert all(r.sum_n == 10 for r in roots)
    assert got["stats"].tolist()[:3] == [2, 0, 2]


def test_lockstep_refuses_mixed_prior_temp(net, monkeypatch):
    def stub_game(game_seed, cfg):
        yield chess.Board(), dict(num_simulations=2, prior_temp=2.0), 0
        return [], "1-0", []

    monkeypatch.setattr(selfplay_gen, "_game_coroutine", stub_game)
    with pytest.raises(ValueError, match="prior_temp"):
        selfplay_gen.play_chunk_lockstep(net, CPU, [0], 0, _cfg(), 2)


def _job_spies(monkeypatch, net):
    used = []
    real_seq, real_lock = selfplay_gen.play_chunk, selfplay_gen.play_chunk_lockstep

    def seq(*a, **kw):
        used.append("sequential")
        return real_seq(*a, **kw)

    def lock(*a, **kw):
        used.append("lockstep")
        return real_lock(*a, **kw)

    monkeypatch.setattr(selfplay_gen, "play_chunk", seq)
    monkeypatch.setattr(selfplay_gen, "play_chunk_lockstep", lock)
    monkeypatch.setitem(selfplay_gen._W, "model", net)
    monkeypatch.setitem(selfplay_gen._W, "device", CPU)
    return used


def test_run_job_without_lockstep_keys_is_sequential(net, monkeypatch, tmp_path):
    used = _job_spies(monkeypatch, net)
    cfg = _cfg(sims=2)
    assert "lockstep" not in cfg
    j, stats, seconds, hist, peak = selfplay_gen._run_job(
        (0, [0, 1], 0, cfg, str(tmp_path / "part.npz")))
    assert used == ["sequential"] and hist == {} and peak > 0
    assert stats["games_kept"] + stats["capped"] == 2


def test_run_job_lockstep_histogram(net, monkeypatch, tmp_path):
    used = _job_spies(monkeypatch, net)
    calls = []
    _stub_batch(monkeypatch, calls)
    cfg = _cfg(sims=4, lockstep=True, lockstep_games=3)
    _, _, _, hist, peak = selfplay_gen._run_job(
        (0, list(range(6)), 0, cfg, str(tmp_path / "part.npz")))
    assert used == ["lockstep"] and peak > 0
    assert sum(hist.values()) == len(calls)  # one entry per step
    assert Counter(calls) == Counter(hist) and max(hist) <= 3


# 7. CLI plumbing -------------------------------------------------------------

@pytest.fixture(scope="module")
def model_path(tmp_path_factory, net):
    path = tmp_path_factory.mktemp("model") / "model.pth"
    torch.save(net.state_dict(), path)
    return str(path)


def _argv(model_path, out_dir, **kw):
    opts = dict(games=4, chunk=2, sims=2, workers=1, seed=0, start_fen=KQK)
    opts.update(kw)
    argv = ["--model", model_path, "--out-dir", str(out_dir)]
    for key, value in opts.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


def _capture_cfgs(monkeypatch):
    cfgs = []
    real = selfplay_gen._run_job

    def capture(job):
        cfgs.append(dict(job[3]))
        return real(job)

    monkeypatch.setattr(selfplay_gen, "_run_job", capture)
    return cfgs


def test_cli_lockstep_flags_reach_the_job(model_path, tmp_path, monkeypatch):
    cfgs = _capture_cfgs(monkeypatch)
    out = tmp_path / "on"
    assert selfplay_gen.main(_argv(model_path, out, lockstep="on", lockstep_games=3)) == 0
    assert cfgs and all(c["lockstep"] is True and c["lockstep_games"] == 3 for c in cfgs)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["lockstep"] == "on" and meta["args"]["lockstep_games"] == 3
    hist = meta["batch_hist"]
    assert hist and all(1 <= int(b) <= 3 for b in hist) and all(n > 0 for n in hist.values())
    assert meta["peak_rss_mb"] > 0

    cfgs.clear()
    out = tmp_path / "off"
    assert selfplay_gen.main(_argv(model_path, out, lockstep="off")) == 0
    assert cfgs and all(c["lockstep"] is False for c in cfgs)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["lockstep"] == "off" and "batch_hist" not in meta
    assert meta["peak_rss_mb"] > 0

    cfgs.clear()
    out = tmp_path / "default"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    default_b = selfplay_gen.parse_args(_argv(model_path, out)).lockstep_games
    assert all(c["lockstep"] is False and c["lockstep_games"] == default_b for c in cfgs)


def test_cli_lockstep_on_cpu_with_real_batches_runs(model_path, tmp_path):
    """No stub: a real batched CPU forward. Parts need not equal the
    sequential run's (batched numerics), but the run completes and records."""
    out = tmp_path / "real"
    assert selfplay_gen.main(_argv(model_path, out, lockstep="on", lockstep_games=2)) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["jobs_skipped"] == 0 and meta["games_kept"] + meta["capped"] == 4


def test_cli_lockstep_games_below_one_refuses(model_path, tmp_path):
    assert selfplay_gen.main(_argv(model_path, tmp_path / "x", lockstep_games=0)) == 1
    assert not (tmp_path / "x").exists()


def test_cli_unavailable_mps_refuses(model_path, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    out = tmp_path / "x"
    assert selfplay_gen.main(_argv(model_path, out, device="mps", lockstep="on")) == 1
    assert "--device mps is not available" in capsys.readouterr().err
    assert not out.exists()
    # cpu needs no check
    assert selfplay_gen.main(_argv(model_path, tmp_path / "cpu", device="cpu")) == 0


@pytest.mark.parametrize("lockstep, chunk, lockstep_games, warned", [
    ("on", 2, 1, True),     # 2 < 4
    ("on", 4, 1, False),    # 4 = 4 x 1
    ("off", 2, 1, False),   # sequential path: no batch to keep full
])
def test_cli_small_chunk_warns_and_still_runs(model_path, tmp_path, capsys,
                                              lockstep, chunk, lockstep_games, warned):
    out = tmp_path / "x"
    argv = _argv(model_path, out, games=4, chunk=chunk, lockstep=lockstep,
                 lockstep_games=lockstep_games)
    assert selfplay_gen.main(argv) == 0
    assert ("warning: --chunk" in capsys.readouterr().err) == warned
    assert (out / "meta.json").exists()


def test_validate_never_probes_cuda_in_the_parent(model_path, tmp_path, monkeypatch):
    def probe():
        raise AssertionError("torch.cuda.is_available() called in the parent")

    monkeypatch.setattr(torch.cuda, "is_available", probe)
    args = selfplay_gen.parse_args(_argv(model_path, tmp_path / "x", device="cuda"))
    assert selfplay_gen.validate(args) is None


def test_resume_into_a_run_from_before_lockstep_refuses(model_path, tmp_path):
    out = tmp_path / "sp"
    assert selfplay_gen.main(_argv(model_path, out)) == 0
    for key in ("lockstep", "lockstep_games"):
        meta = json.loads((out / "meta.json").read_text())
        old = dict(meta)
        del meta["args"][key]
        (out / "meta.json").write_text(json.dumps(meta))
        (out / "part_00001.npz").unlink(missing_ok=True)
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        assert selfplay_gen.main(_argv(model_path, out)) == 1
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
        (out / "meta.json").write_text(json.dumps(old))
    # flipping the flag on an existing run refuses too
    assert selfplay_gen.main(_argv(model_path, out, lockstep="on")) == 1


def test_done_keys_cover_the_new_meta_keys(model_path, tmp_path, monkeypatch):
    """A rerun after completion drops them with the other completion keys, so
    an interrupted rerun cannot leave the previous invocation's numbers."""
    assert {"batch_hist", "peak_rss_mb"} <= set(selfplay_gen.DONE_KEYS)
    out = tmp_path / "sp"
    argv = _argv(model_path, out, lockstep="on", lockstep_games=2)
    assert selfplay_gen.main(argv) == 0
    (out / "part_00001.npz").unlink()

    def boom(job):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(selfplay_gen, "_run_job", boom)
        with pytest.raises(KeyboardInterrupt):
            selfplay_gen.main(argv)
    meta = json.loads((out / "meta.json").read_text())
    assert "batch_hist" not in meta and "peak_rss_mb" not in meta
    assert selfplay_gen.main(argv) == 0  # one job reran: this invocation's numbers
    meta = json.loads((out / "meta.json").read_text())
    assert meta["jobs_run"] == 1 and meta["jobs_skipped"] == 1
    assert meta["batch_hist"] and meta["peak_rss_mb"] > 0
