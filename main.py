import torch
import matrix
import visualizer
from mnist.model import MLP
import torch.nn as nn
import torchvision.models as models

input_size = 28 * 28
hidden_size = 3
output_size = 10 # Ther Number of MNIST Dataset Classes


def main():
    model = MLP(input_size, hidden_size, output_size)
    # model = models.vgg19(weights=None)

    # Load the saved model state dictionary from a .pth file
    checkpoint_path = 'vgg19.pth'
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint)

    # netw.draw_graph_directly(model)
    matrix, nodes, edges, layers = matrix.extract_adjacency_matrix(model)
    # visualizer.draw_network_from_adjacency_matrix(matrix, layers)


if __name__ == '__main__':
    # Call the main function
    main()
