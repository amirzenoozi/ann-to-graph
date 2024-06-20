import argparse
import os
import pathlib
import torch
import json
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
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


def generate_metrics_plot(train_losses, val_losses, accuracies, target_directory):
    epochs_range = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))

    plt.plot(epochs_range, train_losses, 'r', label='Training Loss')
    plt.plot(epochs_range, val_losses, 'b', label='Validation Loss')
    plt.plot(epochs_range, accuracies, 'g', label='Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Value')
    plt.legend()
    plt.title('Training Loss, Validation Loss, and Accuracy')

    plt.tight_layout()
    plt.savefig(os.path.join(target_directory, 'training_plot.png'))
    plt.show()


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

    train_losses = []
    val_losses = []
    accuracies = []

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
        train_losses.append(avg_train_loss)

        # Validation loop
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                inputs = inputs.view(-1, input_size)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        accuracy = 100 * correct / total
        accuracies.append(accuracy)

        print(f'Epoch {epoch + 1}/{args.epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.2f}%')

        # Save the model checkpoint
        checkpoint_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}.pth')
        torch.save(model.state_dict(), checkpoint_path)

        # Store the training information
        training_info['epochs'][epoch] = {
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'accuracy': accuracy
        }

        # Early stopping
        early_stopping(avg_val_loss)
        if early_stopping.early_stop:
            print("Early stopping in epoch: ", epoch)
            # break

    # Save the training plot metrics
    generate_metrics_plot(train_losses, val_losses, accuracies, target_directory)

    with open(os.path.join(target_directory, 'model.json'), 'w') as file:
        json.dump(training_info, file)


if __name__ == '__main__':
    # Call the main function
    args = parse_args()

    # Add the freeze_support() call for Windows
    freeze_support()
    
    # Call the main function
    main(args)
