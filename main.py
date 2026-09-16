import argparse
import pathlib
import torch
import visualizer
import os
import sys

import matrix as mx
import scripts as sc

from mlp import pruning_methods as pmethods
from mlp import dataset as dataset_utils
from mlp.model_9000 import Main9000MLP
from mlp.model_96 import Main96MLP
from yaspin import yaspin
from pathlib import Path
from timeit import default_timer as timer


def parse_args():
    desc = "Visualize the Neural Network Architecture from a PyTorch Model Checkpoint"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-P', '--pth', type=str, default='./models/mlp_model.pth', help='What is Your Model Path?')
    parser.add_argument('-F', '--folder', type=pathlib.Path, default='./models/', help='What is Your Model Folder?')
    parser.add_argument('-J', '--json', type=int, default=0, help='Save the Json Parameters? (1/0)', choices=[0, 1])
    parser.add_argument('-C', '--adj_matrix', type=int, default=0, help='Save the Matrix as a CSV File? (1/0)', choices=[0, 1])
    parser.add_argument('-L', '--adj_list', type=int, default=0, help='Save the Adj as a Json File? (1/0)', choices=[0, 1])
    parser.add_argument('-V', '--visualize', type=int, default=0, help='Visualize the Network? (1/0)', choices=[0, 1])
    parser.add_argument('-W', '--weighted', type=int, default=1, help='Does it a Weighted Graph? (1/0)', choices=[0, 1])
    parser.add_argument('-D', '--dataset', type=str, default='breast', choices=['breast', 'mnist', 'dermatology', 'fmnist', 'kmnist', 'letter'], help='What is The Dataset?')

    return parser.parse_args()


def main(args):
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    print("Loading the Model and Dataset...")
    input_size, output_size = dataset_utils.return_dataset_shape(args.dataset)
    model = Main96MLP(input_size=input_size, num_classes=output_size, use_random_init=False).to(device)

    files_to_process = []
    if args.folder:
        folder_path = Path(args.folder)

        if folder_path.exists() and folder_path.is_dir():
            found_files = list(folder_path.glob('*.pth'))

            if found_files:
                files_to_process = found_files
            else:
                print(f"Warning: Folder '{folder_path}' exists but contains no .pth files.")
        else:
            print(f"Warning: The path '{args.folder}' is not a valid directory.")

    if not files_to_process and args.pth:
        file_path = Path(args.pth)

        if file_path.exists() and file_path.is_file():
            if file_path.suffix == '.pth':
                files_to_process = [file_path]
            else:
                print(f"Error: The file '{args.pth}' is not a .pth file.")
        else:
            print(f"Error: The file '{args.pth}' does not exist.")

    if not files_to_process:
        print("\nCRITICAL ERROR: No valid input found.")
        print("Please provide a valid folder with .pth files OR a valid single .pth file.")
        sys.exit(1)


    for current_pth_file in files_to_process:
        # Extract the parent directory and the file name
        print("Retrieving the Model Checkpoint...")
        checkpoint_path = Path(current_pth_file)
        checkpoint_parent_dir = checkpoint_path.parent.absolute()
        file_name = checkpoint_path.name.split('.')[0]
        output_filename = f'{checkpoint_parent_dir}/{file_name}'

        # Load the saved model state dictionary from a .pth file
        print(f"Loading the Model Checkpoint from {checkpoint_path}...")
        state_dict = torch.load(checkpoint_path, map_location=device)
        clean_state_dict = pmethods.mlp_mask_remover(state_dict, False)
        # Some checkpoints (e.g. mlp/train_live_deltacon.py's) are saved mask-merged
        # and sparse to save space; densify before loading into the model.
        clean_state_dict = {
            k: v.to_dense() if v.is_sparse else v
            for k, v in clean_state_dict.items()
        }

        # Load the checkpoint into the model
        print("Loading the Model State Dictionary...")
        model.load_state_dict(clean_state_dict)

        # Extract the adjacency matrix from the model
        with yaspin(text="Extracting adjacency matrix...", color="cyan") as spinner:
            start_time = timer()
            feature_layers, classification_layers = mx.split_layers(model)
            matrix, nodes, edges, layers = mx.extract_adjacency_matrix(classification_layers, bool(args.weighted))
            end_time = timer()
            spinner.ok("✅")

        # Store the adjacency matrix in CSV format
        if args.adj_matrix == 1:
            with yaspin(text="Storing the Adjacency Matrix as a CSV File...", color="cyan") as spinner:
                sc.store_adjacency_matrix(matrix, f'{output_filename}.csv')
                spinner.ok("✅")

        # Store the adjacency list in JSON format
        if args.adj_list == 1:
            with yaspin(text="Storing the Adjacency List as a JSON File...", color="cyan") as spinner:
                adj_list = mx.adj_matrix_to_adj_list(matrix, args.weighted)
                sc.json_exporter(adj_list, f'{output_filename}_adj_list.json')
                spinner.ok("✅")

        # Model Parameters to be stored in JSON
        if args.json == 1:
            with yaspin(text="Storing the Model Parameters in a JSON File...", color="cyan") as spinner:
                degrees, probabilities = mx.calculate_degree_distribution(matrix, bool(args.weighted))
                in_degree_centrality, out_degree_centrality, betweenness_centrality, eigenvector_centrality = mx.calculate_centrality_metrics(matrix, bool(args.weighted))
                largest_cc_size = mx.calculate_largest_connected_component_size(matrix, True)
                model_parameters = {
                    'nodes': nodes,
                    'edges': edges,
                    'csv': f'{output_filename}.csv',
                    'adj_list': f'{output_filename}_adj_list.json',
                    'model_path': args.pth,
                    'largest_connected_component_size': largest_cc_size,
                    'extraction_time': end_time - start_time,
                }

                sc.json_exporter(model_parameters, f'{output_filename}.json')
                mx.plot_degree_distribution(degrees, probabilities, file_name, f'{output_filename}_degree_distribution.png', args.visualize)

                # Centrality Ranking of the Nodes with 3 different methods
                in_degree_ranking = mx.rank_nodes(in_degree_centrality)
                out_degree_ranking = mx.rank_nodes(out_degree_centrality)
                betweenness_ranking = mx.rank_nodes(betweenness_centrality)
                eigenvector_ranking = mx.rank_nodes(eigenvector_centrality)

                # Draw ranking Plot
                mx.plot_centrality_histogram(in_degree_centrality, 'InDegree Centrality Distribution', f'{output_filename}_in_degree_centrality.png', args.visualize)
                mx.plot_centrality_histogram(out_degree_centrality, 'OutDegree Centrality Distribution', f'{output_filename}_out_degree_centrality.png', args.visualize)
                mx.plot_centrality_histogram(betweenness_centrality, 'Betweenness Centrality Distribution', f'{output_filename}_betweenness_centrality.png', args.visualize)
                mx.plot_centrality_histogram(eigenvector_centrality, 'Eigenvector Centrality Distribution', f'{output_filename}_eigenvector_centrality.png', args.visualize)
                mx.store_graph_in_gephi_format(matrix, f'{output_filename}_gephi.gexf')
                spinner.ok("✅")

        # Visualize the Network
        if args.visualize == 1:
            with yaspin(text="Visualizing the Network...", color="cyan") as spinner:
                visualizer.draw_network_from_adjacency_matrix(matrix, layers, f'{output_filename}.png')
                spinner.ok("✅")


        print("\n")
        print('=====================================')
        print(f'Matric Extraction Time: {end_time - start_time:.2f} seconds')
        print(f'Number of Nodes: {nodes}')
        print(f'Number of Edges: {edges}')
        print(f'Adjacency Matrix Shape: {matrix.shape}')
        print(f'Adjacency Matrix File: {output_filename}.csv')
        print(f'Adjacency List File: {output_filename}_adj_list.json')
        print(f'Graph Parameters File: {output_filename}.json')
        print(f'Gephi Format File: {output_filename}_gephi.gexf')
        print('=====================================')



if __name__ == '__main__':
    # Call the main function
    args = parse_args()
    main(args)
