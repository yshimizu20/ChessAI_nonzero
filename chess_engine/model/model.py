import torch
import torch.nn as nn
import torch.nn.functional as F
# Note: gradient checkpointing disabled during debugging
# import torch.utils.checkpoint as checkpoint

from chess_engine.utils.state import STATE_CHANNELS


class ChessModel(nn.Module):
    def __init__(self, num_blocks=4, num_channels=64):
        """
        Initialize ChessModel with configurable architecture.
        
        Args:
            num_blocks (int): Number of residual blocks (default: 4)
            num_channels (int): Number of channels in conv layers (default: 64)
        
        Default configuration: ~300K parameters for faster training
        """
        super(ChessModel, self).__init__()
        self.num_blocks = num_blocks
        self.num_channels = num_channels
        
        # Input channels match the state representation (18 planes)
        # See state.py for the description of each plane
        self.conv_input = nn.Conv2d(STATE_CHANNELS, num_channels, 5, padding="same")
        self.bn_input = nn.BatchNorm2d(num_channels)
        self.relu_input = nn.ReLU()

        self.res_layers = nn.ModuleList([self.residual_layer() for _ in range(num_blocks)])

        self.conv_policy = nn.Conv2d(num_channels, 2, 1)
        self.bn_policy = nn.BatchNorm2d(2)
        self.relu_policy = nn.ReLU()
        self.flatten_policy = nn.Flatten()
        self.fc_policy = nn.Linear(8 * 8 * 2, 1968)

        self.conv_value = nn.Conv2d(num_channels, 4, 1)
        self.bn_value = nn.BatchNorm2d(4)
        self.relu_value = nn.ReLU()
        self.flatten_value = nn.Flatten()
        self.fc_value1 = nn.Linear(8 * 8 * 4, 32)
        self.fc_value2 = nn.Linear(32, 1)

    def residual_layer(self):
        return nn.Sequential(
            nn.Conv2d(self.num_channels, self.num_channels, 3, padding="same"),
            nn.BatchNorm2d(self.num_channels),
            nn.ReLU(),
            nn.Conv2d(self.num_channels, self.num_channels, 3, padding="same"),
            nn.BatchNorm2d(self.num_channels),
            # No ReLU here - applied after skip connection in forward()
        )

    def forward(self, x):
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
        policy_out = self.flatten_policy(policy_out)
        policy_out = self.fc_policy(policy_out)
        # memo: Return raw logits - CrossEntropyLoss applies log_softmax internally

        value_out = self.conv_value(x)
        value_out = self.bn_value(value_out)
        value_out = self.relu_value(value_out)
        value_out = self.flatten_value(value_out)
        value_out = self.fc_value1(value_out)
        value_out = self.relu_value(value_out)
        value_out = self.fc_value2(value_out)
        value_out = torch.tanh(value_out)

        return policy_out, value_out
