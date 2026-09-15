import ucimlrepo
import torch
import sys
import os
import pandas as pd
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def handle_breast_cancer_wisconsin_diagnostic(data_frame):
    """
    Handle the target variable for the Breast Cancer Wisconsin Diagnostic dataset.
    Args:
        data_frame (pandas.DataFrame): Dataframe containing the target variable
    Returns:
        x: pd.DataFrame: Features of the dataset.
        y: pd.Series: Targets of the dataset, converted to binary values (M=1, B=0).
    """
    x = data_frame.data.features
    y = data_frame.data.targets

    if isinstance(y, pd.DataFrame):  # Check if target is in DataFrame format
        y = y.iloc[:, 0]

    y = y.replace({'M': 1, 'B': 0})

    return x, y


def handle_dermatology_labels(data_frame):
    """
    Convert Dermatology dataset labels from 1-indexed to 0-indexed for PyTorch CrossEntropyLoss compatibility.
    Args:
        data_frame (pd.DataFrame): Dermatology dataset.
    Returns:
        x: pd.DataFrame: Features of the dataset.
        y: pd.Series: Targets of the dataset, converted to 0-indexed integers.
    """
    x = data_frame.data.features
    y = data_frame.data.targets.squeeze()

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = y.astype(int) - 1

    return x, y


def handle_letter_recognition_labels(data_frame):
    """
    Convert Letter Recognition dataset labels ('A'-'Z') to 0-indexed integers for PyTorch CrossEntropyLoss compatibility.
    Args:
        data_frame (pandas.DataFrame): Dataframe containing the target variable
    Returns:
        x: pd.DataFrame: Features of the dataset.
        y: pd.Series: Targets of the dataset, converted to 0-indexed integers (A=0, ..., Z=25).
    """
    x = data_frame.data.features
    y = data_frame.data.targets

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    y = y.apply(lambda letter: ord(letter) - ord('A'))

    return x, y


def return_dataset_shape(dataset):
    """
    Return the shape of the dataset based on its ID.
    Args:
        dataset (str): Dataset Name.
    Returns:
        tuple: Shape of the dataset (number of samples, number of features).
    """
    if dataset.lower() == 'mnist':
        # MNIST is 28x28 grayscale images
        # Features: 28 * 28 = 784
        # Classes: 0-9 = 10
        return 784, 10

    elif dataset.lower() == 'fmnist':
        # MNIST is 28x28 grayscale images
        # Features: 28 * 28 = 784
        # Classes: 0-9 = 10
        return 784, 10

    elif dataset.lower() == 'kmnist':
        # Kuzushiji-MNIST is 28x28 grayscale images
        # Features: 28 * 28 = 784
        # Classes: 0-9 = 10
        return 784, 10

    dataset_id_map = {
        'breast': 17,
        'dermatology': 33,
        'letter': 59,
    }
    data_frame = ucimlrepo.fetch_ucirepo(id=dataset_id_map[dataset])
    x = data_frame.data.features
    y = data_frame.data.targets

    return len(x.columns), y.nunique().item()


def uci_dataset_loader(dataset, batch_size=64, train_subset_size=None):
    """
    Load dataset from a CSV file and return a DataLoader.
    Args:
        dataset (str): Dataset Name.
        batch_size (int): Batch size for the DataLoader.
        train_subset_size (int or None): If set, only use N samples from train set.
    Returns:
        train_loader (DataLoader): DataLoader for the training set.
        test_loader (DataLoader): DataLoader for the test set.
    """
    if dataset.lower() == 'mnist':
        # Download and load the standard MNIST splits
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        if (os.path.exists('/data/users/adouzandehzenoozi/Datasets')):
            dataset_path = '/data/users/adouzandehzenoozi/Datasets'
        else:
            dataset_path = './Datasets'

        train_set = datasets.MNIST(root=dataset_path, train=True, download=True, transform=transform)
        test_set = datasets.MNIST(root=dataset_path, train=False, download=True, transform=transform)

        # Flatten images: (N, 28, 28) -> (N, 784)
        X_train_raw = train_set.data.numpy().reshape(-1, 28 * 28)
        y_train_raw = train_set.targets.numpy()
        X_test_raw = test_set.data.numpy().reshape(-1, 28 * 28)
        y_test_raw = test_set.targets.numpy()

        # Concatenate them to treat as a single pool (to respect your custom split logic later)
        X = np.concatenate((X_train_raw, X_test_raw), axis=0)
        y = np.concatenate((y_train_raw, y_test_raw), axis=0)

        # Convert to Pandas/Series to match the expected format of the downstream code
        X = pd.DataFrame(X)
        y = pd.Series(y)

    elif dataset.lower() == 'fmnist':
        # Download and load the standard FashionMNIST splits
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        if (os.path.exists('/data/users/adouzandehzenoozi/Datasets')):
            dataset_path = '/data/users/adouzandehzenoozi/Datasets'
        else:
            dataset_path = './Datasets'

        train_set = datasets.FashionMNIST(root=dataset_path, train=True, download=True, transform=transform)
        test_set = datasets.FashionMNIST(root=dataset_path, train=False, download=True, transform=transform)

        # Flatten images: (N, 28, 28) -> (N, 784)
        X_train_raw = train_set.data.numpy().reshape(-1, 28 * 28)
        y_train_raw = train_set.targets.numpy()
        X_test_raw = test_set.data.numpy().reshape(-1, 28 * 28)
        y_test_raw = test_set.targets.numpy()

        # Concatenate them to treat as a single pool (to respect your custom split logic later)
        X = np.concatenate((X_train_raw, X_test_raw), axis=0)
        y = np.concatenate((y_train_raw, y_test_raw), axis=0)

        # Convert to Pandas/Series to match the expected format of the downstream code
        X = pd.DataFrame(X)
        y = pd.Series(y)

    elif dataset.lower() == 'kmnist':
        # Download and load the standard Kuzushiji-MNIST splits
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        if (os.path.exists('/data/users/adouzandehzenoozi/Datasets')):
            dataset_path = '/data/users/adouzandehzenoozi/Datasets'
        else:
            dataset_path = './Datasets'

        train_set = datasets.KMNIST(root=dataset_path, train=True, download=True, transform=transform)
        test_set = datasets.KMNIST(root=dataset_path, train=False, download=True, transform=transform)

        # Flatten images: (N, 28, 28) -> (N, 784)
        X_train_raw = train_set.data.numpy().reshape(-1, 28 * 28)
        y_train_raw = train_set.targets.numpy()
        X_test_raw = test_set.data.numpy().reshape(-1, 28 * 28)
        y_test_raw = test_set.targets.numpy()

        # Concatenate them to treat as a single pool (to respect your custom split logic later)
        X = np.concatenate((X_train_raw, X_test_raw), axis=0)
        y = np.concatenate((y_train_raw, y_test_raw), axis=0)

        # Convert to Pandas/Series to match the expected format of the downstream code
        X = pd.DataFrame(X)
        y = pd.Series(y)

        # --- OPTION 2: UCI Datasets ---
    else:
        dataset_id_map = {
            'breast': 17,
            'dermatology': 33,
            'letter': 59,
        }
        if dataset not in dataset_id_map:
            print(f"Dataset '{dataset}' not found in map.")
            sys.exit(1)

        data_frame = ucimlrepo.fetch_ucirepo(id=dataset_id_map[dataset])
        if dataset == 'breast':
            X, y = handle_breast_cancer_wisconsin_diagnostic(data_frame)
        if dataset == 'dermatology':
            X, y = handle_dermatology_labels(data_frame)
        if dataset == 'letter':
            X, y = handle_letter_recognition_labels(data_frame)

    features_size = len(X.columns)

    # Handle missing values if any (you can also replace with mean, median, or remove rows/columns)
    # Replace missing values with column mean
    X = pd.DataFrame(X).fillna(X.mean()).values

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Convert data to PyTorch tensors
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.long)

    # Split the dataset into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

    if train_subset_size is not None:
        X_train = X_train[:train_subset_size]
        y_train = y_train[:train_subset_size]

    # Create DataLoader for mini-batch processing
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, features_size
