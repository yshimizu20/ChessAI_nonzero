"""_priors_batch (C8 of tasks/todo_overnight_speed.md in the main checkout):
collect_policy_value_batch's priors for a whole batch, from one gather and a
padded softmax, equal the per-board _priors_from_policy on the same batched
policy bit for bit: same keys in board.legal_moves order, the same Python
floats. With prior_temp and prior_reshape, at B 64 / 7 / 1, with boards of
every row-length bucket (fewer than 4, 8 and 16 legal moves and more) in one
batch, and a board with no encodable move ({}).
bench/batched_mcts/gate_priors_batch.py runs the same check on 2,000
random-move positions (imports this module).
"""

import math
from collections import Counter

import chess
import pytest
import torch

from chess_engine import inference
from chess_engine.inference import (_SOFTMAX_BUCKETS, _host_outputs, _legal_flat_indices,
                                    _legal_move_indices, _priors_from_policy,
                                    collect_policy_value_batch, submit_policy_value_batch)
from chess_engine.model.model import ChessModel
from tests.test_state_batch import random_positions

CPU = torch.device("cpu")
# 1, 3, 5, 6, 12 and 20 legal moves: every bucket of _SOFTMAX_BUCKETS
FEW_MOVES = ["k7/8/1K6/8/8/8/8/R7 b - - 0 1", "7k/8/8/8/8/8/R7/K7 b - - 0 1",
             "4k3/8/8/8/8/8/8/R3K3 b Q - 0 1", "4k3/4p3/8/8/8/8/8/4K2R b K - 0 1",
             "4k3/pppp4/8/8/8/8/8/4K3 b - - 0 1", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"]


def bucket(n_moves):
    """-> the _SOFTMAX_BUCKETS lower bound of a row of n_moves (0: no move)."""
    return max((lo for lo in _SOFTMAX_BUCKETS[:-1] if n_moves >= lo), default=0)


def compare(want, got):
    """Per-board prior dicts -> (max abs diff, exact). Raises AssertionError
    on a different board count or key order (keys must be legal-move order) or
    on a non-finite prior (max(0.0, nan) is 0.0: a NaN would pass as diff 0)."""
    assert len(got) == len(want), f"{len(got)} boards != {len(want)}"
    worst, exact = 0.0, True
    for i, (w, g) in enumerate(zip(want, got)):
        assert list(g) == list(w), f"board {i}: keys or their order differ"
        for move, p in w.items():
            assert math.isfinite(p) and math.isfinite(g[move]), (
                f"board {i} {move.uci()}: prior {g[move]} vs {p}: not finite")
            worst = max(worst, abs(g[move] - p))
            exact &= g[move] == p and type(g[move]) is type(p)
    assert math.isfinite(worst), f"max abs prior diff {worst}: not finite"
    return worst, exact


def check_batches(model, boards, batch, prior_temp=1.0, prior_reshape=None, tol=1e-6,
                  collect=collect_policy_value_batch):
    """`collect`'s priors vs _priors_from_policy per board on the same batched
    CPU policy, in batches of `batch`. Raises AssertionError naming the
    batch if the max abs diff exceeds `tol`. -> (max abs diff, exact)."""
    worst, exact = 0.0, True
    for s in range(0, len(boards), batch):
        chunk = boards[s:s + batch]
        pending = submit_policy_value_batch(model, chunk, CPU)
        policy, values = _host_outputs(pending)
        want = [_priors_from_policy(b, policy[i], prior_temp, prior_reshape)
                for i, b in enumerate(chunk)]
        got = collect(pending, prior_temp, prior_reshape)
        assert [v for _, v in got] == values
        d, e = compare(want, [p for p, _ in got])
        if not math.isfinite(d) or d > tol:  # a NaN diff fails, never compares as small
            raise AssertionError(f"boards {s}-{s + len(chunk) - 1} (prior_temp {prior_temp}, "
                                 f"reshape {prior_reshape}): max abs prior diff {d:.3g} > {tol}")
        worst, exact = max(worst, d), exact and e
    return worst, exact


def few_move_boards():
    return [chess.Board(f) for f in FEW_MOVES]


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def test_flat_indices_are_the_legal_move_indices():
    for b in few_move_boards() + random_positions(200, 5):
        moves, ranks, files, planes = _legal_move_indices(b)
        got_moves, flat = _legal_flat_indices(b)
        assert got_moves == moves
        assert flat == [p * 64 + r * 8 + f for r, f, p in zip(ranks, files, planes)]


@pytest.mark.parametrize("batch", [64, 7, 1])
@pytest.mark.parametrize("prior_temp,reshape", [(1.0, None), (0.7, None), (1.3, 0.016)])
def test_bit_for_bit_with_the_per_board_priors(net, batch, prior_temp, reshape):
    boards = few_move_boards() + random_positions(150, 6)
    boards = boards[6:40] + boards[:6] + boards[40:]  # the few-move boards inside a batch
    assert {bucket(len(_legal_flat_indices(b)[0])) for b in boards[:64]} == {1, 4, 8, 16}
    with torch.no_grad():
        assert check_batches(net, boards, batch, prior_temp, reshape) == (0.0, True)


def test_a_board_without_an_encodable_move_gets_empty_priors(net, monkeypatch):
    lone = chess.Board(FEW_MOVES[0])  # one legal move
    (move,) = lone.legal_moves
    key = (63 - move.from_square, 63 - move.to_square, move.promotion)  # Black: rotated
    for name in ("_MOVE_ENCODING_TABLE", "_MOVE_FLAT_INDEX"):
        table = dict(getattr(inference, name))
        del table[key]
        monkeypatch.setattr(inference, name, table)
    boards = random_positions(6, 7)[:3] + [lone] + random_positions(6, 8)[:3]
    with torch.no_grad():
        assert check_batches(net, boards, 7, 1.0, 0.016) == (0.0, True)
        got = collect_policy_value_batch(submit_policy_value_batch(net, boards, CPU))
        assert got[3][0] == {} and all(p for p, _ in got[:3] + got[4:])
        assert collect_policy_value_batch(submit_policy_value_batch(net, [lone], CPU))[0][0] == {}


@pytest.mark.parametrize("corrupt", ["prior", "order", "nan", "inf"])
def test_check_batches_fails_on_a_corrupted_prior(net, corrupt):
    boards = random_positions(20, 9)

    def bad(pending, prior_temp, prior_reshape):
        out = collect_policy_value_batch(pending, prior_temp, prior_reshape)
        priors, value = out[-1]
        moves = list(priors)
        if corrupt in ("prior", "nan", "inf"):
            priors = dict(priors)
            priors[moves[0]] = {"prior": priors[moves[0]] + 1e-5, "nan": math.nan,
                                "inf": math.inf}[corrupt]
        else:
            priors = {m: priors[m] for m in moves[::-1]}
        return out[:-1] + [(priors, value)]

    with torch.no_grad(), pytest.raises(AssertionError, match="prior diff|order|not finite"):
        check_batches(net, boards, 8, collect=bad)


def test_buckets_are_seen_by_random_positions():
    """The gate's random-move positions reach every bucket."""
    c = Counter(bucket(len(_legal_flat_indices(b)[0])) for b in random_positions(2000, 0))
    assert all(c[lo] for lo in (1, 4, 8, 16)), c


def test_one_bucket_would_not_be_exact(net, monkeypatch):
    """Why _SOFTMAX_BUCKETS exists: padding a row of fewer than 8 moves past
    the vector width changes its softmax's last bits (float32 here)."""
    monkeypatch.setattr(inference, "_SOFTMAX_BUCKETS", (1, math.inf))
    boards = random_positions(40, 6) + few_move_boards()
    with torch.no_grad():
        worst, exact = check_batches(net, boards, 64)
    assert not exact and 0.0 < worst < 1e-6
