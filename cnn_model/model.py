import torch
import torch.nn as nn


# Define the MLP model
class ConvSparseMLP(nn.Module):
    def __init__(self, input_channels=3, hidden_size=256, output_size=10, img_size=32):
        super(ConvSparseMLP, self).__init__()

        # A simple conv stem
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # After 2 poolings, 32x32 images -> 8x8 (for CIFAR)
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, img_size, img_size)
            flatten_size = self.conv(dummy).view(1, -1).size(1)

        # Reuse your MLP layers
        self.fc1 = nn.Linear(flatten_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x
