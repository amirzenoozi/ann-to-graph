import json
import csv
import numpy as np


def store_adjacency_matrix(matrix, filename):
    """
    Store the adjacency matrix in CSV format.
    Args:
        matrix: np.ndarray: The adjacency matrix to be stored.
        filename: str: The name of the file where the matrix will be stored.
    Returns:
        None
    """
    np.savetxt(filename, matrix, delimiter=",")


def json_exporter(data, filename):
    """
    Export data to a JSON file.
    Args:
        data: dict: The data to be exported.
        filename: str: The name of the file where the data will be stored.
    Returns:
        None
    """
    with open(filename, 'w') as file:
        json.dump(data, file, indent=4)


def json_importer(filename):
    """
    Import data from a JSON file.
    Args:
        filename: str: The name of the file to read from.
    Returns:
        dict: The data read from the file.
    """
    with open(filename, 'r') as file:
        return json.load(file)


def write_all_epochs_to_csv(file_name, pth_file, sorted_values):
    """
    Write one metric values for all epochs to a CSV file.
    Args:
        file_name: str: The name of the CSV file to write to.
        pth_file: str: The path to the model file.
        sorted_values: list: A list of metric values sorted by epoch.
    Returns:
        None
    """
    # Open the CSV file and write the data
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([pth_file] + sorted_values)

def excel_column_letter_to_number(column_letter):
    column_letter = column_letter.upper()  # Ensure the column letter is in uppercase
    column_number = 0
    length = len(column_letter)

    for i, letter in enumerate(column_letter):
        column_number += (ord(letter) - ord('A') + 1) * (26 ** (length - i - 1))

    return column_number