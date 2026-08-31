import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    A from-scratch CNN (not pretrained) for CIFAR-10 classification.
    Architecture: 3 conv blocks (conv -> batchnorm -> relu -> pool) + 2 FC layers.
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()

        # Block 1: 32x32x3 -> 16x16x32
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Block 2: 16x16x32 -> 8x8x64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Block 3: 8x8x64 -> 4x4x128
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # -> 16x16x32
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # -> 8x8x64
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # -> 4x4x128

        x = x.view(x.size(0), -1)  # flatten
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    model = SimpleCNN()
    print(model)

    # Sanity check: forward pass with dummy input
    dummy_input = torch.randn(4, 3, 32, 32)  # batch of 4 fake images
    output = model(dummy_input)
    print(f"\nOutput shape: {output.shape}")  # should be [4, 10]

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")