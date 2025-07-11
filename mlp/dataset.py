import ucimlrepo
import torch
import pandas as pd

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


def return_dataset_shape(dataset_id):
    """
    Return the shape of the dataset based on its ID.
    Args:
        dataset_id (int): Dataset ID for UCI ML Repository.
    Returns:
        tuple: Shape of the dataset (number of samples, number of features).
    """
    data_frame = ucimlrepo.fetch_ucirepo(id=dataset_id)
    if dataset_id == 17:
        X, y = handle_breast_cancer_wisconsin_diagnostic(data_frame)
    if dataset_id == 33:
        X, y = handle_dermatology_labels(data_frame)
    return len(X.columns), len(y.columns)


def uci_dataset_loader(dataset_id, batch_size=64, train_subset_size=None):
    """
    Load dataset from a CSV file and return a DataLoader.
    Args:
        dataset_id (int): Dataset ID for UCI ML Repository.
        batch_size (int): Batch size for the DataLoader.
        train_subset_size (int or None): If set, only use N samples from train set.
    Returns:
        train_loader (DataLoader): DataLoader for the training set.
        test_loader (DataLoader): DataLoader for the test set.
    """
    data_frame = ucimlrepo.fetch_ucirepo(id=dataset_id)
    if dataset_id == 17:
        X, y = handle_breast_cancer_wisconsin_diagnostic(data_frame)
    if dataset_id == 33:
        X, y = handle_dermatology_labels(data_frame)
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
