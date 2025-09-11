import torch
import torch.nn as nn


# Define the MLP model
class ConvSparseMLP(nn.Module):
    def __init__(self, input_channels=3, hidden_size=512, output_size=10, img_size=28):
        super(ConvSparseMLP, self).__init__()

        # Block 1
        self.conv1_1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.relu1_1 = nn.ReLU()
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.relu1_2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)  # 32 -> 16

        # Block 2
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu2_1 = nn.ReLU()
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.relu2_2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)  # 16 -> 8

        # Block 3
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.relu3_1 = nn.ReLU()
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.relu3_2 = nn.ReLU()
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.relu3_3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)  # 8 -> 4

        # Block 4
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.relu4_1 = nn.ReLU()
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.relu4_2 = nn.ReLU()
        self.conv4_3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.relu4_3 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(2, 2)  # 4 -> 2

        # Block 5
        self.conv5_1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.relu5_1 = nn.ReLU()
        self.conv5_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.relu5_2 = nn.ReLU()
        self.conv5_3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.relu5_3 = nn.ReLU()
        self.pool5 = nn.AdaptiveAvgPool2d((1, 1))  # 2 -> 1 (for 32×32 input)

        # Compute flatten size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, img_size, img_size)
            flatten_size = self._forward_features(dummy).view(1, -1).size(1)

        # Custom classifier (you can modify hidden_size as you like)
        self.fc1 = nn.Linear(flatten_size, hidden_size)
        self.relu_fc1 = nn.ReLU()
        self.dropout1 = nn.Dropout()

        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu_fc2 = nn.ReLU()
        self.dropout2 = nn.Dropout()

        self.fc3 = nn.Linear(hidden_size, output_size)

    def _forward_features(self, x):
        # Block 1
        x = self.relu1_1(self.conv1_1(x))
        x = self.relu1_2(self.conv1_2(x))
        x = self.pool1(x)

        # Block 2
        x = self.relu2_1(self.conv2_1(x))
        x = self.relu2_2(self.conv2_2(x))
        x = self.pool2(x)

        # Block 3
        x = self.relu3_1(self.conv3_1(x))
        x = self.relu3_2(self.conv3_2(x))
        x = self.relu3_3(self.conv3_3(x))
        x = self.pool3(x)

        # Block 4
        x = self.relu4_1(self.conv4_1(x))
        x = self.relu4_2(self.conv4_2(x))
        x = self.relu4_3(self.conv4_3(x))
        x = self.pool4(x)

        # Block 5
        x = self.relu5_1(self.conv5_1(x))
        x = self.relu5_2(self.conv5_2(x))
        x = self.relu5_3(self.conv5_3(x))
        x = self.pool5(x)

        return x

    def forward(self, x):
        x = self._forward_features(x)
        x = torch.flatten(x, 1)  # flatten before FC
        x = self.fc1(x); x = self.relu_fc1(x); x = self.dropout1(x)
        x = self.fc2(x); x = self.relu_fc2(x); x = self.dropout2(x)
        x = self.fc3(x)
        return x
