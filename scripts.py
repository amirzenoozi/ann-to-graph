import json
import numpy as np


def store_adjacency_matrix(matrix, filename):
    np.savetxt(filename, matrix)


def store_matrix_parameters(data, filename):
    # Store Data in Json Format
    with open(filename, 'w') as file:
        json.dump(data, file)
