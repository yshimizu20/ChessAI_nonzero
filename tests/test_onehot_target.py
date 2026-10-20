import numpy as np
import pytest
import torch

from chess_engine.expert_train import onehot_pi


def test_onehot_picks_most_visited_and_first_tie():
    off = torch.tensor([0, 3, 4, 6], dtype=torch.int64)
    idx = torch.tensor([10, 11, 12, 20, 30, 31], dtype=torch.int16)
    prob = torch.tensor([0.2, 0.5, 0.3, 1.0, 0.5, 0.5], dtype=torch.float32)
    o, i, p = onehot_pi(off, idx, prob)
    assert o.tolist() == off.tolist()            # every legal entry kept (legal mask)
    assert i.tolist() == idx.tolist()
    assert p.tolist() == [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    assert i.dtype == torch.int16 and p.dtype == torch.float32


def test_onehot_rejects_empty_row():
    off = torch.tensor([0, 2, 2], dtype=torch.int64)
    idx = torch.tensor([1, 2], dtype=torch.int16)
    prob = torch.tensor([0.4, 0.6], dtype=torch.float32)
    with pytest.raises(ValueError):
        onehot_pi(off, idx, prob)
