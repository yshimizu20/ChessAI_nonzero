"""Average two value heads at the MCTS leaf (AlphaGo 2016's lambda mix).

AlphaGo scored a leaf with `(1 - lambda) * v_net + lambda * rollout` and beat
either component alone, because the two estimates' errors were only partly
correlated. Here the two estimates are two value heads trained on DIFFERENT
label sets -- the incumbent on human game outcomes, `vnet_fb2` on self-play
outcomes -- so the same argument applies without needing rollouts.

Used as `value_model` in the search: `inference._forward_policy_value` calls
`model(state)` and reads `[1]`, so this module only has to match ChessModel's
`(policy_logits, value)` return shape. The policy it returns is the base
model's and is discarded by that caller; it is returned anyway so the module is
a drop-in ChessModel substitute.

Averaging happens in POST-TANH space, i.e. over values in [-1, 1], which is the
space the search actually compares. `apply_tanh=False` callers get `atanh` of
that mean rather than a mean of pre-tanh logits, so the two call styles agree.
"""

import torch
import torch.nn as nn

# atanh(+/-1) is infinite; clamp just inside the open interval before inverting.
_ATANH_EPS = 1e-6


class ValueEnsemble(nn.Module):
    """Policy from `base`; leaf value = weighted mean of the members' values.

    `members` are ChessModel-shaped nets whose post-tanh value outputs are
    averaged. `base` may itself appear in `members` (the intended
    configuration: incumbent policy, incumbent + vnet_fb2 values); its value is
    then taken from the policy forward pass rather than recomputed, so the
    ensemble costs one extra forward per leaf, not two.

    `weights` default to uniform and are normalized to sum to 1.
    """

    def __init__(self, base, members, weights=None):
        super().__init__()
        if not members:
            raise ValueError("ValueEnsemble needs at least one member")
        self.base = base
        self.members = nn.ModuleList(members)
        if weights is None:
            weights = [1.0] * len(members)
        if len(weights) != len(members):
            raise ValueError(
                f"{len(weights)} weights for {len(members)} members")
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("weights must sum to a positive number")
        self.weights = [float(w) / total for w in weights]

    def forward(self, x, apply_tanh=True):
        policy, base_value = self.base(x, apply_tanh=True)
        value = None
        for weight, member in zip(self.weights, self.members):
            v = base_value if member is self.base else member(x, apply_tanh=True)[1]
            term = weight * v
            value = term if value is None else value + term
        if not apply_tanh:
            value = torch.atanh(value.clamp(-1 + _ATANH_EPS, 1 - _ATANH_EPS))
        return policy, value
