import argparse
import pathlib
import re
import sys
import scripts
import mlp.dataset as dataset
import matrix as mx

def parse_args():
    desc = "Clean and convert .pth model files"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-F', '--first_epoch', type=pathlib.Path, default='', help="Path To first epoch Adj list .json file")
    parser.add_argument('-S', '--second_epoch', type=pathlib.Path, default='', help="Path To second epoch Adj list .json file")

    parser.add_argument('-f', '--folder', type=pathlib.Path, help="Folder containing a sequence of .json adj list files")

    parser.add_argument('-O', '--output', type=pathlib.Path, default='graph_similarity_results.json', help="Path to save the results .json file")
    parser.add_argument('-D', '--dataset', type=int, default='33', help='Dataset ID for UCI ML Repository')

    return parser.parse_args()


def get_file_number(path):
    match = re.search(r'\d+', path.name)
    return int(match.group()) if match else -1


def get_valid_files(folder_path):
    """
    Scans folder for files strictly matching 'model_epoch_{N}_adj_list.json'.
    Returns a sorted list of (number, Path) tuples.
    """
    # Regex to capture the number N in model_epoch_{N}_adj_list.json
    pattern = re.compile(r"^model_epoch_(\d+)_adj_list\.json$")

    valid_files = []

    for file_path in folder_path.glob('*.json'):
        match = pattern.match(file_path.name)
        if match:
            epoch_num = int(match.group(1))
            valid_files.append((epoch_num, file_path))

    # Sort by the extracted epoch number (1, 2, 3...)
    valid_files.sort(key=lambda x: x[0])

    # Return just the path objects, now sorted
    return [f[1] for f in valid_files]


def compute_edge_overlap(G1, G2, architecture):
    edges_1 = set(G1.edges())
    edges_2 = set(G2.edges())
    intersection = edges_1 & edges_2
    union = edges_1 | edges_2

    layerwise_common = {}
    for src, dst in intersection:
        src_layer = mx.compute_layer(src, architecture)
        dst_layer = mx.compute_layer(dst, architecture)
        if src_layer == 'unknown' or dst_layer == 'unknown':
            continue
        key = f"{src_layer}->{dst_layer}"
        layerwise_common[key] = layerwise_common.get(key, 0) + 1

    return {
        "total_edges_first_epoch": len(edges_1),
        "total_edges_second_epoch": len(edges_2),
        "common_edges": len(intersection),
        "union_edges": len(union),
        "jaccard_similarity": round(len(intersection) / len(union), 4) if union else 0.0,
        "differing_edges": list(edges_1 ^ edges_2),
        "layerwise_common_edges": layerwise_common
    }


def process_single_pair(file1, file2, model_architecture):
    """Helper function to process two specific files."""
    first_epoch_adj_list = scripts.json_importer(file1)
    second_epoch_adj_list = scripts.json_importer(file2)

    G1 = mx.build_graph_from_adj_list(first_epoch_adj_list)
    G2 = mx.build_graph_from_adj_list(second_epoch_adj_list)

    results = compute_edge_overlap(G1, G2, model_architecture)
    results["first_model"] = str(file1)
    results["second_model"] = str(file2)
    return results


def main():
    args = parse_args()
    input_size, output_size = dataset.return_dataset_shape(args.dataset)
    # model_architecture = [input_size, 4000, 1000, 4000, output_size]
    model_architecture = [input_size, 64, 32, output_size]
    final_results = {}

    # --- MODE 1: Folder Processing ---
    if args.folder and args.folder.exists() and args.folder.is_dir():
        print(f"📂 Processing folder: {args.folder}")

        # Filter and Sort files
        sorted_files = get_valid_files(args.folder)

        if len(sorted_files) < 2:
            print("Error: Could not find at least 2 files matching pattern 'model_epoch_{N}_adj_list.json'")
            return

        print(f"Found {len(sorted_files)} valid files matching pattern. Starting sequential comparison...")

        # Initialize the first graph
        current_file = sorted_files[0]
        current_adj = scripts.json_importer(current_file)
        current_G = mx.build_graph_from_adj_list(current_adj)

        # Loop: Compare File[i] vs File[i+1]
        for next_file in sorted_files[1:]:
            # Generate key based on file numbers, e.g., "1_vs_2"
            # We extract numbers again simply for the key name
            curr_num = re.search(r'\d+', current_file.name).group()
            next_num = re.search(r'\d+', next_file.name).group()

            print(f"Comparing Epoch {curr_num} vs Epoch {next_num}...")

            # Load next graph
            next_adj = scripts.json_importer(next_file)
            next_G = mx.build_graph_from_adj_list(next_adj)

            # Compare
            res = compute_edge_overlap(current_G, next_G, model_architecture)

            # Add Metadata
            res["first_model"] = str(current_file.name)
            res["second_model"] = str(next_file.name)

            # Save using clean key
            key_name = f"{curr_num}_vs_{next_num}"
            final_results[key_name] = res

            # Update current for next iteration
            current_file = next_file
            current_G = next_G

        # --- MODE 2: Single Pair Processing ---
    elif args.first_epoch and args.second_epoch:
        print(f"📄 Processing single pair...")
        final_results = process_single_pair(args.first_epoch, args.second_epoch, model_architecture)

    else:
        print("Error: Provide --folder OR (--first_epoch AND --second_epoch)")
        sys.exit(1)

        # --- Output ---
    print("\n✅ Processing Complete.")
    scripts.json_exporter(final_results, args.output)
    print(f"Results saved to: {args.output}")

if __name__ == '__main__':
    main()