import argparse
import os
import pathlib
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as tprune
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.multiprocessing import freeze_support
from model import SparseMLP

# Set random seed for reproducibility
torch.manual_seed(42)

# Hyperparameters
input_size = 28 * 28
hidden_size = 3
output_size = 10 # Ther Number of MNIST Dataset Classes
learning_rate = 0.001
batch_size = 4
epochs = 5
sparsity_amount = 0.5


def parse_args():
    desc = "Train a model to classify images of dogs and cats"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-E', '--epochs', type=int, default=10, help='Number of epochs to train the model: Default is 10')
    parser.add_argument('-B', '--batch_size', type=int, default=4, help='Batch size for training: Default is 64')
    parser.add_argument('-L', '--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer: Default is 0.001')
    parser.add_argument('-D', '--data_dir', type=pathlib.Path, default='./dataset', help='Path to the dataset directory: Default is ./dataset')

    return parser.parse_args()


def main(args):
    # Load MNIST dataset
    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    # Initialize the model, loss function, and optimizer
    model = SparseMLP(input_size, hidden_size, output_size)
    # Apply pruning to the first layer of the model
    tprune.l1_unstructured(model.fc1, name='weight', amount=sparsity_amount)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate)

    # Directory to save model checkpoints
    checkpoint_dir = 'model_checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Training loop
    for epoch in range(args.epochs):
        total_loss = 0
        for inputs, labels in train_loader:
            inputs = inputs.view(-1, input_size)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f'Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader)}')

        # Save the model checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch + 1}.pth')
        torch.save(model.state_dict(), checkpoint_path)


if __name__ == '__main__':
    # Call the main function
    args = parse_args()

    # Add the freeze_support() call for Windows
    freeze_support()
    
    # Call the main function
    main(args)
