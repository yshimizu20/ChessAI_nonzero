"""Tests for chess_engine/value_ensemble.py.

The ensemble is a value_model for MCTS, so what must hold is (a) it is a
faithful drop-in for a single ChessModel when it has one member -- otherwise a
"no-op" ensemble would already move the arena and no comparison means anything
-- (b) averaging happens post-tanh so the output stays a legal value, and (c)
the search actually reads the averaged number.
"""

import chess
import pytest
import torch

from chess_engine.inference import _forward_policy_value
from chess_engine.model.model import ChessModel
from chess_engine.search.mcts import _single_evaluator
from chess_engine.value_ensemble import ValueEnsemble

DEVICE = torch.device("cpu")


def small_model(seed):
    torch.manual_seed(seed)
    return ChessModel(verbose=False, num_blocks=1, num_channels=8,
                      value_channels=2, value_hidden=16).to(DEVICE).eval()


@pytest.fixture
def x():
    torch.manual_seed(0)
    return torch.randn(4, 21, 8, 8)


def test_single_member_reproduces_that_member(x):
    """One member must be a pure pass-through, not an approximation."""
    a = small_model(1)
    ens = ValueEnsemble(a, [a])
    with torch.no_grad():
        _, want = a(x, apply_tanh=True)
        _, got = ens(x, apply_tanh=True)
    assert torch.equal(got, want)


def test_policy_comes_from_base(x):
    """Priors must be the base model's, untouched by the value members."""
    base, other = small_model(1), small_model(2)
    ens = ValueEnsemble(base, [base, other])
    with torch.no_grad():
        want, _ = base(x, apply_tanh=True)
        got, _ = ens(x, apply_tanh=True)
    assert torch.equal(got, want)


def test_identical_members_reproduce_them(x):
    a = small_model(1)
    ens = ValueEnsemble(a, [a, small_model(1)])
    with torch.no_grad():
        _, want = a(x, apply_tanh=True)
        _, got = ens(x, apply_tanh=True)
    assert torch.allclose(got, want, atol=1e-6)


def test_two_members_average_post_tanh(x):
    """Post-tanh mean, not tanh of the pre-tanh mean.

    Untrained nets sit near v = 0 where tanh is linear and the two orders
    agree numerically, so the members are biased apart into saturation --
    which is exactly where trained heads that disagree about a position live.
    """
    a, b = small_model(1), small_model(2)
    with torch.no_grad():
        a.fc_value2.bias.fill_(2.0)
        b.fc_value2.bias.fill_(-0.5)
    ens = ValueEnsemble(a, [a, b])
    with torch.no_grad():
        _, va = a(x, apply_tanh=True)
        _, vb = b(x, apply_tanh=True)
        _, ra = a(x, apply_tanh=False)
        _, rb = b(x, apply_tanh=False)
        _, got = ens(x, apply_tanh=True)
    assert torch.allclose(got, 0.5 * (va + vb), atol=1e-6)
    assert not torch.allclose(got, torch.tanh(0.5 * (ra + rb)), atol=1e-3)


def test_weights_are_normalized(x):
    a, b = small_model(1), small_model(2)
    with torch.no_grad():
        _, va = a(x, apply_tanh=True)
        _, vb = b(x, apply_tanh=True)
        _, got = ValueEnsemble(a, [a, b], weights=[3.0, 1.0])(x, apply_tanh=True)
    assert torch.allclose(got, 0.75 * va + 0.25 * vb, atol=1e-6)


def test_output_stays_in_range(x):
    a, b = small_model(1), small_model(2)
    with torch.no_grad():
        _, v = ValueEnsemble(a, [a, b])(x, apply_tanh=True)
    assert v.min() >= -1.0 and v.max() <= 1.0


def test_apply_tanh_false_inverts_the_mean(x):
    """A pre-tanh caller gets atanh(mean), so both call styles agree."""
    a, b = small_model(1), small_model(2)
    ens = ValueEnsemble(a, [a, b])
    with torch.no_grad():
        _, post = ens(x, apply_tanh=True)
        _, pre = ens(x, apply_tanh=False)
    assert torch.allclose(torch.tanh(pre), post, atol=1e-5)


def test_rejects_empty_members():
    a = small_model(1)
    with pytest.raises(ValueError):
        ValueEnsemble(a, [])


def test_rejects_mismatched_weights():
    a, b = small_model(1), small_model(2)
    with pytest.raises(ValueError):
        ValueEnsemble(a, [a, b], weights=[1.0])


def test_mcts_expand_reads_the_ensemble_value():
    """The leaf value MCTS stores must be the average, not the base's own."""
    base, other = small_model(1), small_model(2)
    ens = ValueEnsemble(base, [base, other])
    board = chess.Board()
    _, want = _forward_policy_value(ens, board, DEVICE)
    got = _single_evaluator(base, DEVICE, 1.0, value_model=ens)(board, True)[1]
    assert got == pytest.approx(want)

    _, base_only = _forward_policy_value(base, board, DEVICE)
    assert got != pytest.approx(base_only)
