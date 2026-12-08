"""A deeper CNN with batch normalisation and dropout."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ComplexCNN(nn.Module):
    """Five convolutional layers, batch normalisation, dropout and three FC layers.

    Kept architecturally identical to the original study; only the code layout
    has changed.
    """

    #: Attribute name of the convolution used as the Grad-CAM target layer.
    target_layer_name = "conv5"

    def __init__(self, num_classes: int = 5, image_size: int = 32) -> None:
        """Initialise the network.

        Args:
            num_classes: Number of output logits.
            image_size: Side length of the square input (three pooling stages).

        """
        super().__init__()
        if image_size % 8 != 0:
            raise ValueError("image_size must be divisible by 8 (three pooling stages)")
        self.num_classes = num_classes

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout2d(0.25)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout2d(0.25)

        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.drop3 = nn.Dropout2d(0.25)

        spatial = image_size // 8
        self.fc1 = nn.Linear(256 * spatial * spatial, 512)
        self.drop4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 128)
        self.drop5 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a normalised image batch to class logits."""
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(F.relu(self.bn2(self.conv2(x))))
        x = self.drop1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool2(F.relu(self.bn4(self.conv4(x))))
        x = self.drop2(x)

        x = self.pool3(F.relu(self.bn5(self.conv5(x))))
        x = self.drop3(x)

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.drop4(x)
        x = F.relu(self.fc2(x))
        x = self.drop5(x)
        return self.fc3(x)
