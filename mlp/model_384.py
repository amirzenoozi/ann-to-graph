import torch
import torch.nn as nn
import torch.nn.functional as F


class Main384MLP(nn.Module):
    def __init__(self, input_size, num_classes, use_random_init=False):
        super(Main384MLP, self).__init__()

        self.flatten = nn.Flatten()

        # First hidden layer
        self.fc1 = nn.Linear(input_size, 256)
        self.srelu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)

        # Second hidden layer
        self.fc2 = nn.Linear(256, 128)
        self.srelu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)

        # Output layer
        self.fc3 = nn.Linear(128, num_classes)

        # Apply completely random initialization
        if use_random_init:
            self.random_init_weights()


    # Random initialization of weights and biases with Normal and Uniform distributions
    def random_init_weights(self):
        print("Applying random initialization to all layers")
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                if m.bias is not None:
                    nn.init.uniform_(m.bias, a=-1.0, b=1.0)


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

        # Output layer
        x = self.fc3(x)
        x = F.softmax(x, dim=1)

        return x


    # Method to compute the FLOPs for the MLP model
    def compute_flops(self, input_size, sparsity=0.0):
        """
        Compute effective FLOPs based on sparsity.
        sparsity: fraction of weights pruned (e.g. 0.8 = 80% pruned)
        """
        density = 1.0 - sparsity
        total_flops = 0
        prev_size = input_size

        for layer in [self.fc1, self.fc2, self.fc3]:
            out_features = layer.out_features
            flops = 2 * prev_size * out_features
            total_flops += flops * density
            prev_size = out_features

        return total_flops  # FLOPs per sample
