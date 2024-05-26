import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import json
import networkx as nx


def split_layers(model):
    feature_layers = []
    classification_layers = []
    is_classification = False

    for layer in model.children():
        if isinstance(layer, nn.Linear):
            is_classification = True

        if is_classification:
            classification_layers.append(layer)
        else:
            feature_layers.append(layer)

    return feature_layers, classification_layers


def extract_adjacency_matrix(model):
    # Map neuron indices to unique integers
    neuron_indices = {}
    current_index = 0
    last_layer = None
    layers_nodes = []
    size = 0

    last_layer, layers_nodes, size = extract_layer_information(model, layers_nodes, size, last_layer)

    size += last_layer.weight.shape[0]
    layers_nodes.append(last_layer.weight.shape[0])

    # Create an empty square adjacency matrix (dense representation)
    adjacency_matrix = np.zeros((size, size), dtype=float)

    # Update the adjacency matrix based on connections
    layer_number = 0
    for layer in list(model):
        try:
            num_outputs, num_inputs, *rest = layer.weight.shape
            for i in range(num_inputs):
                for j in range(num_outputs):
                    i_index, j_index = sum(layers_nodes[0: layer_number]) + i, sum(layers_nodes[0: layer_number + 1]) + j

                    # For convolutional layers, reduce kernel to single value
                    if len(rest) > 0:
                        weight = layer.weight[j, i].view(-1).mean().item()

                    # For fully connected layers
                    else:
                        weight = layer.weight[j, i].item()

                    adjacency_matrix[i_index, j_index] = weight
            layer_number += 1
        except AttributeError:
            pass

    num_nodes = size
    num_edges = np.count_nonzero(adjacency_matrix)

    print(f"Number of Nodes: {num_nodes}")
    print(f"Number of Edges: {num_edges}")

    return adjacency_matrix, num_nodes, num_edges, layers_nodes
    # return [], 0, 0, []


def extract_layer_information(model_layers, layers_nodes, size, last_layer):
    local_last_layer = last_layer
    local_layers_nodes = layers_nodes
    local_size = size

    for layer in model_layers:
        try:
            if not isinstance(layer, nn.Sequential):
                num_outputs, num_inputs, *rest = layer.weight.shape
                local_layers_nodes.append(num_inputs)
                local_size += num_inputs
                local_last_layer = layer
            else:
                local_last_layer, local_layers_nodes, local_size = extract_layer_information(layer.children(), local_layers_nodes, local_size, local_last_layer)
        except AttributeError:
            pass

    return local_last_layer, local_layers_nodes, local_size


def store_adjacency_matrix(matrix, filename):
    np.savetxt(filename, matrix)


def store_matrix_parameters(data, filename):
    # Store Data in Json Format
    with open(filename, 'w') as file:
        json.dump(data, file)