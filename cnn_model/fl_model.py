import torch
import torch.nn as nn
import torch.nn.functional as F

class NewModifiedCNN(nn.Module):
    def __init__(self, input_channels=3, output_size=100, img_size=32):
        super(NewModifiedCNN, self).__init__()

        # Define the convolutional backbone from the second architecture
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)

        # Dynamic flattening calculation to preserve compatibility with your img_size pipeline
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, img_size, img_size)
            flatten_size = self._get_flattened_size(dummy_input)

        # Using the single linear layer from the second model, mapped to output_size
        self.fc = nn.Linear(flatten_size, output_size)

    def _get_features(self, x):
        # Extract features using the second model's forward path logic
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        return x

    def _get_flattened_size(self, x):
        # Calculates the size of the flattened layer dynamically
        x = self._get_features(x)
        x = torch.flatten(x, 1)
        return x.size(1)

    def forward(self, x):
        # Pass through the convolutional layers
        x = self._get_features(x)

        # Flatten the output
        x = torch.flatten(x, 1)

        # Pass through the single linear classifier layer from the second model
        return self.fc(x)