import torch
import torch.nn as nn
import torch.nn.functional as F


class Main9000MLP(nn.Module):
    def __init__(self, input_size, num_classes, use_random_init=False):
        super(Main9000MLP, self).__init__()

        self.flatten = nn.Flatten()

        # First hidden layer
        self.fc1 = nn.Linear(input_size, 4000)
        self.srelu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)

        # Second hidden layer
        self.fc2 = nn.Linear(4000, 1000)
        self.srelu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)

        # Third hidden layer
        self.fc3 = nn.Linear(1000, 4000)
        self.srelu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.3)

        # Output layer
        self.fc4 = nn.Linear(4000, num_classes)

        # Apply completely random initialization
        if use_random_init:
            self.random_init_weights()

        # Compute the FLOPs when the model is initialized
        self.flops = self.compute_flops(input_size)


    # Random initialization of weights and biases with Normal and Uniform distributions
    def random_init_weights(self):
        print("Applying random initialization to all layers")
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=10.0 / 3.0)
                m.weight.data.clamp_(-10.0, 10.0)
                if m.bias is not None:
                    nn.init.uniform_(m.bias, a=-10.0, b=10.0)

    # Forward pass through the model
    def forward(self, x):
        x = self.flatten(x)

        # First layer operations
        x = self.fc1(x)
        x = self.srelu1(x)
        x = self.dropout1(x)

        # Second layer operations
        x = self.fc2(x)
        x = self.srelu2(x)
        x = self.dropout2(x)

        # Third layer operations
        x = self.fc3(x)
        x = self.srelu3(x)
        x = self.dropout3(x)

        # Output layer
        x = self.fc4(x)
        x = F.softmax(x, dim=1)

        return x

    # Method to compute the FLOPs for the MLP model
    def compute_flops(self, input_size):
        """
        Compute the FLOPs for the MLP model dynamically by iterating through each layer.
        This method calculates the number of floating-point operations for each layer and sums them.
        """
        total_flops = 0
        prev_size = input_size

        # First hidden layer
        # Formula: 2 * input * output for each element (multiplication + addition)
        total_flops += 2 * prev_size * self.fc1.out_features
        prev_size = self.fc1.out_features

        # Second hidden layer
        total_flops += 2 * prev_size * self.fc2.out_features
        prev_size = self.fc2.out_features

        # Third hidden layer
        total_flops += 2 * prev_size * self.fc3.out_features
        prev_size = self.fc3.out_features

        # Output layer
        total_flops += 2 * prev_size * self.fc4.out_features

        return total_flops