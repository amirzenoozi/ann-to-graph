import argparse
import os
import pathlib
import torch
import json
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as tprune
from datetime import datetime
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torch.multiprocessing import freeze_support
from model import SparseMLP
from early_stopping import EarlyStopping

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
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load MNIST dataset
    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)

    # Split dataset into training and validation sets
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Initialize the model, loss function, and optimizer
    model = SparseMLP(input_size, hidden_size, output_size).to(device)
    # Apply pruning to the first layer of the model
    tprune.l1_unstructured(model.fc1, name='weight', amount=sparsity_amount)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate)

    # Directory to save model checkpoints
    checkpoint_dir = 'model_checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Training information
    training_info = {
        'total_epochs': args.epochs,
        'epochs': {},
    }

    # Early stopping object
    early_stopping = EarlyStopping(patience=5, min_delta=0.01)
    current_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    target_directory = os.path.join(checkpoint_dir, current_date)
    if not os.path.exists(target_directory):
        os.makedirs(target_directory)

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.view(-1, input_size)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        # Validation loop
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                inputs = inputs.view(-1, input_size)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        print(f'Epoch {epoch + 1}/{args.epochs}, Loss: {total_loss / len(train_loader)}')

        # Save the model checkpoint
        checkpoint_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}.pth')
        torch.save(model.state_dict(), checkpoint_path)

        # Store the training information
        training_info['epochs'][epoch] = total_loss / len(train_loader)

        # Early stopping
        early_stopping(avg_val_loss)
        if early_stopping.early_stop:
            print("Early stopping in epoch: ", epoch)
            # break

    with open(os.path.join(target_directory, 'model.json'), 'w') as file:
        json.dump(training_info, file)


if __name__ == '__main__':
    # Call the main function
    args = parse_args()

    # Add the freeze_support() call for Windows
    freeze_support()
    
    # Call the main function
    main(args)
