import torch
import torch.nn as nn
import torch.nn.functional as F

# Note: gradient checkpointing disabled during debugging
# import torch.utils.checkpoint as checkpoint

from chess_engine.utils.state import STATE_CHANNELS


def value_head_shape(state_dict):
    """(value_channels, value_hidden) implied by a checkpoint's value head.

    Lets a loader rebuild the right head geometry for a checkpoint instead of
    assuming the constructor defaults, so wider-head checkpoints load too.
    """
    return (int(state_dict["conv_value.weight"].shape[0]),
            int(state_dict["fc_value1.weight"].shape[0]))


# Value-head submodules of ChessModel. A state_dict with no key under any of
# these prefixes is a policy-only checkpoint (trunk + policy head).
VALUE_HEAD_MODULES = ("conv_value", "bn_value", "fc_value1", "fc_value2")


def _is_value_head_key(key):
    return any(key.startswith(f"{m}.") for m in VALUE_HEAD_MODULES)


def is_policy_only(state_dict):
    """True when the state_dict carries no value-head weights."""
    return not any(_is_value_head_key(k) for k in state_dict)


def policy_state_dict(state_dict):
    """The trunk + policy-head entries of a ChessModel state_dict, in order.

    Loads strict into PolicyModel, whose module names match ChessModel's.
    """
    return {k: v for k, v in state_dict.items() if not _is_value_head_key(k)}


class _TrunkPolicy:
    """Trunk + policy head shared by ChessModel and PolicyModel.

    One construction and one forward for both classes, so they cannot drift:
    same module names (hence state_dict keys, in the same order) and the same
    ops, so a ChessModel and a PolicyModel holding the same weights produce
    bit-identical policy logits.
    """

    def _build_trunk_and_policy(self, num_blocks, num_channels):
        self.num_blocks = num_blocks
        self.num_channels = num_channels

        # Input channels match the state representation (21 planes)
        # Planes encode pieces and state from side-to-move's perspective
        # See state.py for the canonical representation description
        self.conv_input = nn.Conv2d(STATE_CHANNELS, num_channels, 3, padding="same")
        self.bn_input = nn.BatchNorm2d(num_channels)
        self.relu_input = nn.ReLU()

        self.res_layers = nn.ModuleList([self.residual_layer() for _ in range(num_blocks)])

        # Policy head: 8×8×73 convolutional output (AlphaZero format)
        # Each of 64 squares outputs a distribution over 73 possible move types.
        # AlphaZero-style head: hidden conv (with BN+ReLU on features) followed
        # by a 1x1 projection to logits. BatchNorm is intentionally NOT applied
        # after the final conv — normalization belongs on hidden features, not
        # on the output logits (batch-dependent stats + train/eval skew would
        # otherwise distort the move distribution).
        self.conv_policy = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        self.bn_policy = nn.BatchNorm2d(num_channels)
        self.relu_policy = nn.ReLU()
        self.conv_policy_out = nn.Conv2d(num_channels, 73, kernel_size=1)
        # Final conv output is spatial raw logits (batch, 73, 8, 8)

    def residual_layer(self):
        return nn.Sequential(
            nn.Conv2d(self.num_channels, self.num_channels, 3, padding="same"),
            nn.BatchNorm2d(self.num_channels),
            nn.ReLU(),
            nn.Conv2d(self.num_channels, self.num_channels, 3, padding="same"),
            nn.BatchNorm2d(self.num_channels),
            # No ReLU here - applied after skip connection in forward()
        )

    def _trunk_policy_forward(self, x):
        """-> (trunk features (B, C, 8, 8), policy logits (B, 73, 8, 8))."""
        x = self.conv_input(x)
        x = self.bn_input(x)
        x = self.relu_input(x)

        for layer in self.res_layers:
            # Standard ResNet: ReLU after skip connection addition
            # Note: gradient checkpointing disabled during debugging
            x = F.relu(layer(x) + x)

        policy_out = self.conv_policy(x)
        policy_out = self.bn_policy(policy_out)
        policy_out = self.relu_policy(policy_out)
        policy_out = self.conv_policy_out(policy_out)
        # Return raw logits in shape (batch, 73, 8, 8) — no BN on the output
        # CrossEntropyLoss will be applied per from-square in the loss function
        return x, policy_out


class PolicyModel(_TrunkPolicy, nn.Module):
    """Trunk + policy head of ChessModel, no value head.

    Module names are IDENTICAL to ChessModel's, so state_dict keys line up
    1:1 and a ChessModel checkpoint minus its value-head keys loads strict.
    """

    def __init__(self, num_blocks=4, num_channels=64):
        super().__init__()
        self._build_trunk_and_policy(num_blocks, num_channels)

    def forward(self, x):
        """-> policy logits (B, 73, 8, 8), nothing else."""
        return self._trunk_policy_forward(x)[1]


class ChessModel(_TrunkPolicy, nn.Module):
    def __init__(self, num_blocks=4, num_channels=64, verbose=True,
                 value_channels=4, value_hidden=128):
        """
        Initialize ChessModel with configurable architecture.

        Args:
            num_blocks (int): Number of residual blocks
            num_channels (int): Number of channels in conv layers
            verbose (bool): Print model configuration and parameter counts
            value_channels (int): 1x1 conv width in the value head. The default
                4 squeezes the trunk's 64 planes into 256 features; raising it
                is the knob for testing whether that squeeze, rather than the
                trunk's features, is what limits value accuracy.
            value_hidden (int): Width of the value head's first FC layer.

        The model receives canonicalized board states where the side-to-move
        is always represented from their perspective (as if playing from the
        bottom of the board). This eliminates color asymmetry in the training data.

        Default configuration: ~384K parameters (4 blocks, 64 channels)
        """
        super(ChessModel, self).__init__()
        self.value_channels = value_channels
        self.value_hidden = value_hidden

        # Trunk + policy head (shared with PolicyModel, see _TrunkPolicy)
        self._build_trunk_and_policy(num_blocks, num_channels)

        self.conv_value = nn.Conv2d(num_channels, value_channels, 1)
        self.bn_value = nn.BatchNorm2d(value_channels)
        self.relu_value = nn.ReLU()
        self.flatten_value = nn.Flatten()
        self.fc_value1 = nn.Linear(8 * 8 * value_channels, value_hidden)
        self.relu_value_fc = nn.ReLU()
        self.fc_value2 = nn.Linear(value_hidden, 1)

        if verbose:
            self.print_model_summary()

    def forward(self, x, apply_tanh=True):
        x, policy_out = self._trunk_policy_forward(x)

        value_out = self.conv_value(x)
        value_out = self.bn_value(value_out)
        value_out = self.relu_value(value_out)
        value_out = self.flatten_value(value_out)
        value_out = self.fc_value1(value_out)
        value_out = self.relu_value_fc(value_out)
        value_out = self.fc_value2(value_out)
        # Apply tanh only at inference to avoid gradient saturation during training
        if apply_tanh:
            value_out = torch.tanh(value_out)

        return policy_out, value_out

    def print_model_summary(self):
        """Print detailed model configuration and parameter counts."""
        print("\n" + "=" * 70)
        print("CHESS MODEL CONFIGURATION")
        print("=" * 70)
        print(f"Architecture: {self.num_blocks} residual blocks, {self.num_channels} channels")
        print(f"Input channels: {STATE_CHANNELS} (canonical side-to-move representation)")
        print("=" * 70)

        def count_parameters(module):
            return sum(p.numel() for p in module.parameters())

        print("\nLAYER-BY-LAYER PARAMETER COUNT:")
        print("-" * 70)

        # Input block
        input_params = count_parameters(self.conv_input) + count_parameters(self.bn_input)
        print(f"Input Block:")
        print(
            f"  Conv2d({STATE_CHANNELS}, {self.num_channels}, 3x3):".ljust(45)
            + f"{count_parameters(self.conv_input):>10,}"
        )
        print(f"  BatchNorm2d({self.num_channels}):".ljust(45) + f"{count_parameters(self.bn_input):>10,}")
        print(f"  {'Subtotal:'.ljust(45)}{input_params:>10,}")
        print()

        # Residual blocks
        total_res_params = 0
        for i, layer in enumerate(self.res_layers):
            layer_params = count_parameters(layer)
            total_res_params += layer_params
            print(f"Residual Block {i+1}:")
            print(
                f"  Conv2d({self.num_channels}, {self.num_channels}, 3x3) x2 + BN x2:".ljust(45)
                + f"{layer_params:>10,}"
            )
        print(f"  {'Residual Blocks Total:'.ljust(45)}{total_res_params:>10,}")
        print()

        # Policy head (AlphaZero-style: hidden conv + 1x1 projection to 8×8×73)
        policy_params = (
            count_parameters(self.conv_policy)
            + count_parameters(self.bn_policy)
            + count_parameters(self.conv_policy_out)
        )
        p_hidden = self.conv_policy.out_channels
        p_kernel = self.conv_policy.kernel_size[0]
        p_out = self.conv_policy_out.out_channels
        print(f"Policy Head (8×8×73 format):")
        print(f"  Conv2d({self.num_channels}, {p_hidden}, {p_kernel}x{p_kernel}):".ljust(45) + f"{count_parameters(self.conv_policy):>10,}")
        print(f"  BatchNorm2d({p_hidden}):".ljust(45) + f"{count_parameters(self.bn_policy):>10,}")
        print(f"  Conv2d({p_hidden}, {p_out}, 1x1):".ljust(45) + f"{count_parameters(self.conv_policy_out):>10,}")
        print(f"  {'Subtotal:'.ljust(45)}{policy_params:>10,}")
        print()

        # Value head
        value_params = (
            count_parameters(self.conv_value)
            + count_parameters(self.bn_value)
            + count_parameters(self.fc_value1)
            + count_parameters(self.fc_value2)
        )
        v_conv_out = self.conv_value.out_channels
        v_fc1_in = self.fc_value1.in_features
        v_fc1_out = self.fc_value1.out_features
        v_fc2_out = self.fc_value2.out_features
        print(f"Value Head:")
        print(f"  Conv2d({self.num_channels}, {v_conv_out}, 1x1):".ljust(45) + f"{count_parameters(self.conv_value):>10,}")
        print(f"  BatchNorm2d({v_conv_out}):".ljust(45) + f"{count_parameters(self.bn_value):>10,}")
        print(f"  Linear({v_fc1_in}, {v_fc1_out}):".ljust(45) + f"{count_parameters(self.fc_value1):>10,}")
        print(f"  Linear({v_fc1_out}, {v_fc2_out}):".ljust(45) + f"{count_parameters(self.fc_value2):>10,}")
        print(f"  {'Subtotal:'.ljust(45)}{value_params:>10,}")

        # Total
        total_params = count_parameters(self)
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print()
        print("=" * 70)
        print(f"{'TOTAL PARAMETERS:'.ljust(45)}{total_params:>10,}")
        print(f"{'Trainable parameters:'.ljust(45)}{trainable_params:>10,}")
        print(f"{'Non-trainable parameters:'.ljust(45)}{(total_params - trainable_params):>10,}")
        print("=" * 70)
        print(f"Model size: ~{total_params / 1e6:.2f}M parameters")
        print("=" * 70 + "\n")
