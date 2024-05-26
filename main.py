import argparse
import torch
import visualizer
from pathlib import Path
from mnist.model import MLP
from dog_vs_cat.model import DogVsCats
import matrix as mx
import scripts as sc
from timeit import default_timer as timer


def parse_args():
    desc = "Visualize the Neural Network Architecture from a PyTorch Model Checkpoint"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-P', '--pth', type=str, default='./models/mlp_model.pth', help='What is Your Model Path?')
    parser.add_argument('-M', '--model', type=str, default='MNIST', help='MNIST or DogVsCat?', choices=['MNIST', 'DogVsCat'])
    parser.add_argument('-J', '--json', type=int, default=0, help='Save the Json Parameters? (1/0)', choices=[0, 1])
    parser.add_argument('-C', '--csv', type=int, default=0, help='Save the Matrix as a CSV File? (1/0)', choices=[0, 1])
    parser.add_argument('-V', '--visualize', type=int, default=0, help='Visualize the Network? (1/0)', choices=[0, 1])

    return parser.parse_args()


def main(args):
    if args.model == 'MNIST':
        input_size = 28 * 28
        hidden_size = 3
        output_size = 10
        model = MLP(input_size, hidden_size, output_size)
    elif args.model == 'DogVsCat':
        model = DogVsCats()
    else:
        print('Model not found!')
        return

    # Extract the parent directory and the file name
    checkpoint_path = Path(args.pth)
    checkpoint_parent_dir = checkpoint_path.parent.absolute()
    file_name = checkpoint_path.name.split('.')[0]
    output_filename = f'{checkpoint_parent_dir}/{file_name}'

    # Load the saved model state dictionary from a .pth file
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint)

    # Extract the adjacency matrix from the model
    start_time = timer()
    feature_layers, classification_layers = mx.split_layers(model)
    matrix, nodes, edges, layers = mx.extract_adjacency_matrix(classification_layers)
    end_time = timer()

    # Model Parameters to be stored in JSON
    if args.json == 1:
        print('Storing the Model Parameters in a JSON File...')
        model_parameters = {
            'nodes': nodes,
            'edges': edges,
            'time': end_time - start_time,
            'csv': f'{output_filename}.csv',
            'model_path': args.pth,
            'model_name': args.model
        }
        sc.store_matrix_parameters(model_parameters, f'{output_filename}.json')
        degrees, probabilities = mx.calculate_degree_distribution(matrix, True)
        mx.plot_degree_distribution(degrees, probabilities, file_name, f'{output_filename}_degree_distribution.png')

    if args.csv == 1:
        print('Storing the Adjacency Matrix as a CSV File...')
        sc.store_adjacency_matrix(matrix, f'{output_filename}.csv')

    if args.visualize == 1:
        print('Visualizing the Network...')
        visualizer.draw_network_from_adjacency_matrix(matrix, layers, f'{output_filename}.png')


if __name__ == '__main__':
    # Call the main function
    args = parse_args()
    main(args)
