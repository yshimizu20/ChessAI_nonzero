"""_Node's parallel edge lists (C7b of tasks/todo_overnight_speed.md in the main
checkout): _add_child, the read-only `children` view, _check_tree on broken
lists, and that the search itself never reads the view (sequential and
lockstep self-play, virtual loss, tree reuse with noise, pick_move, pi).

Equality with the dict-of-_Edge search is in test_lockstep (_ref02b_*),
test_tree_reuse (_ref_*) and test_mcts_pushpop (frozen references), and
byte-identical self-play parts and arena results across the change are in
the C7b commit message.
"""

from collections import Counter

import chess
import pytest
import torch

from chess_engine import selfplay_gen
from chess_engine.model.model import ChessModel
from chess_engine.search import mcts
from chess_engine.search.mcts import (_add_child, _check_tree, _Node, pick_move,
                                      root_visit_policy, run_search, subtree)

CPU = torch.device("cpu")
KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"
E4, D4, NF3 = (chess.Move.from_uci(u) for u in ("e2e4", "d2d4", "g1f3"))


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def _hand_node():
    node = _Node()
    assert [_add_child(node, m, p) for m, p in ((E4, 0.5), (D4, 0.3), (NF3, 0.2))] == [0, 1, 2]
    return node


def test_add_child_appends_one_edge_to_every_list():
    node = _hand_node()
    assert node.moves == [E4, D4, NF3] and node.P == [0.5, 0.3, 0.2]
    assert (node.N, node.W, node.child, node.VL) == ([0] * 3, [0.0] * 3, [None] * 3, [0] * 3)
    with pytest.raises(ValueError, match="already an edge"):
        _add_child(node, D4, 0.1)
    assert len(node.moves) == 3
    node.expanded = True
    _check_tree(node)


def test_children_is_a_read_only_view_over_the_lists():
    node = _hand_node()
    view = node.children
    assert list(view) == [E4, D4, NF3] and len(view) == 3 and D4 in view
    assert chess.Move.from_uci("a2a3") not in view
    with pytest.raises(KeyError):
        view[chess.Move.from_uci("a2a3")]
    with pytest.raises(TypeError):
        view[E4] = None  # no item assignment: _add_child adds an edge
    edge = view[D4]
    edge.n, edge.w = 4, 2.0  # an edge's fields write the node's lists
    assert node.N == [0, 4, 0] and node.W == [0.0, 2.0, 0.0] and edge.q == 0.5
    assert view[NF3].q == 0.0 and view[NF3].p == 0.2
    assert edge == node.children[D4] and edge != view[E4]  # same node and index
    assert len({edge, node.children[D4], view[E4]}) == 2


@pytest.mark.parametrize("field", ["P", "N", "W", "child", "VL"])
def test_check_tree_catches_lists_of_different_lengths(field):
    node = _hand_node()
    node.expanded = True
    getattr(node, field).append(0)
    with pytest.raises(AssertionError, match="different lengths"):
        _check_tree(node)


def test_check_tree_catches_a_repeated_move():
    node = _hand_node()
    node.expanded = True
    node.moves[2] = E4
    with pytest.raises(AssertionError, match="twice"):
        _check_tree(node)


@pytest.fixture
def no_view(monkeypatch):
    """node.children raises: the search must run on the lists alone."""
    def forbidden(node):
        raise AssertionError("the search read node.children")
    monkeypatch.setattr(_Node, "children", property(forbidden))


def test_the_search_never_reads_the_view(net, no_view):
    gen = torch.Generator().manual_seed(0)
    board = chess.Board()
    with torch.no_grad():
        root = run_search(net, board, CPU, num_simulations=30, dirichlet_eps=0.25,
                          generator=gen)
        move = pick_move(root, 1.0, gen)
        assert pick_move(root, 0.0) in root.moves
        assert abs(sum(root_visit_policy(root).values()) - 1.0) < 1e-9
        reuse = subtree(root, [move])
        board.push(move)
        root2 = run_search(net, board, CPU, num_simulations=30, dirichlet_eps=0.25,
                           generator=gen, reuse_root=reuse)
    assert root2 is reuse and root2.sum_n == 30
    _check_tree(root2)
    with pytest.raises(AssertionError, match="read node.children"):
        root2.children  # the fixture is live


@pytest.mark.parametrize("vl_k", [1, 4])
def test_lockstep_self_play_never_reads_the_view(net, no_view, vl_k):
    cfg = dict(sims=12, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3, temp_plies=4,
               max_plies=40, start_fen=KQK, repetition_draws=True, tree_reuse=True,
               vl_k=vl_k, vl_frac=1.0)
    hist = Counter()
    with torch.no_grad():
        arrays = selfplay_gen.play_chunk_lockstep(net, CPU, range(4), 0, cfg, 4, hist)
        sequential = selfplay_gen.play_chunk(net, CPU, range(2), 0, dict(cfg, vl_k=1))
    assert arrays["stats"][0] + arrays["stats"][1] == 4 and max(hist) > 1
    assert sequential["stats"][0] + sequential["stats"][1] == 2
