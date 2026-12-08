"""A deliberately shallow baseline CNN."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SimpleCNN(nn.Module):
    """Two convolutional layers followed by two fully connected layers.

    The architecture is kept exactly as in the original study so that published
    comparisons against :class:`~xai_imgcls.models.complex_cnn.ComplexCNN`
    remain valid.
    """

    #: Attribute name of the convolution used as the Grad-CAM target layer.
    target_layer_name = "conv2"

    def __init__(self, num_classes: int = 5, image_size: int = 32) -> None:
        """Initialise the network.

        Args:
            num_classes: Number of output logits.
            image_size: Side length of the square input, needed to size the
                first fully connected layer.

        """
        super().__init__()
        if image_size % 4 != 0:
            raise ValueError("image_size must be divisible by 4 (two pooling stages)")
        self.num_classes = num_classes
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        spatial = image_size // 4
        self.fc1 = nn.Linear(32 * spatial * spatial, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a normalised image batch to class logits."""
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
