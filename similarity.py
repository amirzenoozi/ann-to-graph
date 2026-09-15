import argparse
import pathlib
import re
import json
import sys
import scripts
import scipy.sparse.linalg

import numpy as np
import networkx as nx
import scipy.sparse as sp
import mlp.dataset as dataset
import matrix as mx

def parse_args():
    desc = "Clean and convert .pth model files"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-F', '--first_epoch', type=pathlib.Path, default='', help="Path To first epoch Adj list .json file")
    parser.add_argument('-S', '--second_epoch', type=pathlib.Path, default='', help="Path To second epoch Adj list .json file")

    parser.add_argument('-P', '--folder', type=pathlib.Path, help="Folder containing a sequence of .json adj list files")
    parser.add_argument('-R', '--reference_epoch', type=int, default=None, help="The epoch number to use as a fixed reference for comparison")
    parser.add_argument('-E', '--end_epoch', type=int, default=None, help="The last epoch number to process (if processing a folder)")
    parser.add_argument('-G', '--steps', type=int, default=1, help='How many steps to take between the two epochs (if processing a folder)')

    parser.add_argument('-O', '--output', type=pathlib.Path, default='graph_similarity_results.json', help="Path to save the results .json file")
    parser.add_argument('-D', '--dataset', type=str, default='breast', choices=['breast', 'mnist', 'dermatology', 'fmnist', 'kmnist', 'letter'], help='What is The Dataset?')


    return parser.parse_args()


def save_compact_json(data, output_path):
    """
    Saves JSON with indentation but collapses small lists (like edges)
    onto a single line to save space.
    """
    # Dump with standard indentation first
    json_str = json.dumps(data, indent=4)

    # Regex to find lists of numbers/tuples that are spread over multiple lines
    # It looks for [ followed by digits/comma/space/brackets/newlines and ending with ]
    # We then remove the newlines within those matches.
    def collapse_match(match):
        return match.group(0).replace('\n', '').replace('    ', ' ')

    # Pattern attempts to match lists that contain numbers, tuples, or simple structures
    # avoiding nested objects or complex dicts if possible.
    # This specifically targets the "differing_edges" style lists.
    pattern = re.compile(r'\[\s*(?:[0-9(),\s]|\[|\])+\s*\]')

    compact_json = pattern.sub(collapse_match, json_str)

    with open(output_path, 'w') as f:
        f.write(compact_json)


# Matches both 'model_epoch_{N}_adj_list.json' (end-of-epoch) and
# 'model_epoch_{N}_chunk_{C}_adj_list.json' (intra-epoch chunk) files.
STEP_PATTERN = re.compile(r"^model_epoch_(\d+)(?:_chunk_(\d+))?_adj_list\.json$")


def parse_step(filename):
    """
    Parses a filename into (epoch_num, chunk_num). chunk_num is None for a
    plain end-of-epoch file (which sorts as the last chunk of that epoch).
    Returns (None, None) if the filename doesn't match the expected pattern.
    """
    match = STEP_PATTERN.match(filename)
    if not match:
        return None, None
    epoch_num = int(match.group(1))
    chunk_num = int(match.group(2)) if match.group(2) is not None else None
    return epoch_num, chunk_num


def format_step_label(filename):
    """Human-readable step label: 'N' for an epoch, 'N.C' for a chunk within it."""
    epoch_num, chunk_num = parse_step(filename)
    if epoch_num is None:
        return filename
    return str(epoch_num) if chunk_num is None else f"{epoch_num}.{chunk_num}"


def get_valid_files(folder_path, end_epoch=None):
    """
    Scans folder for files matching 'model_epoch_{N}_adj_list.json' or
    'model_epoch_{N}_chunk_{C}_adj_list.json'.
    Returns a sorted list of Path objects, ordered by epoch then chunk (a
    plain end-of-epoch file sorts after all of that epoch's chunk files).
    """
    valid_files = []

    for file_path in folder_path.glob('*.json'):
        epoch_num, chunk_num = parse_step(file_path.name)
        if epoch_num is not None:
            # Apply epoch cutoff if specified
            if end_epoch is None or epoch_num <= end_epoch:
                # None (end-of-epoch) sorts after any real chunk number
                chunk_sort_key = chunk_num if chunk_num is not None else float('inf')
                valid_files.append((epoch_num, chunk_sort_key, file_path))

    # Sort by (epoch, chunk)
    valid_files.sort(key=lambda x: (x[0], x[1]))

    # Return just the path objects, now sorted
    return [f[2] for f in valid_files]


def solve_deltacon(G1, G2):
    """
    Calculates DeltaCon similarity between two NetworkX graphs.
    """
    # 1. Align the Nodes
    # Create a master list of all nodes to ensure matrices match dimensions
    all_nodes = list(set(G1.nodes()) | set(G2.nodes()))
    all_nodes.sort()
    n = len(all_nodes)

    # If graphs are empty, return 0 or 1 based on logic (here assuming 1 if both empty)
    if n == 0:
        return 1.0

    # We must ensure both graphs contain every node in 'all_nodes'.
    # This adds missing nodes as isolated nodes (no edges), which is mathematically correct for DeltaCon.
    G1.add_nodes_from(all_nodes)
    G2.add_nodes_from(all_nodes)

    # 2. Create Adjacency Matrices (Sparse)
    # nodelist ensures that row i always corresponds to the same node in both matrices
    A1 = nx.to_scipy_sparse_array(G1, nodelist=all_nodes, weight='weight', format='csc')
    A2 = nx.to_scipy_sparse_array(G2, nodelist=all_nodes, weight='weight', format='csc')

    # 3. Define Helper Variables
    I = sp.identity(n, format='csc')

    # Degree Matrix (D)
    d1 = A1.sum(axis=1).flatten()
    D1 = sp.diags(d1)

    d2 = A2.sum(axis=1).flatten()
    D2 = sp.diags(d2)

    # Epsilon constant
    max_d = max(d1.max(), d2.max()) if n > 0 else 1
    epsilon = 1 / (1 + max_d)

    # 4. Compute Affinity Matrices (S)
    # Formula: S = inverse(I + epsilon^2 * D - epsilon * A)
    # Using linear solver for efficiency: M * S = I  => S = inv(M)

    M1 = I + (epsilon ** 2 * D1) - (epsilon * A1)
    M2 = I + (epsilon ** 2 * D2) - (epsilon * A2)

    # Invert matrices (S1 = M1^-1)
    # Note: For very large graphs (millions of nodes), use FaBP approximation instead of exact inverse.
    try:
        S1 = scipy.sparse.linalg.inv(M1)
        S2 = scipy.sparse.linalg.inv(M2)
    except RuntimeError:
        # Fallback if matrix is singular or calculation fails
        return 0.0

    # 5. Matusita Distance
    # Convert to dense for element-wise operation (safe for small/medium graphs)
    S1_dense = S1.toarray()
    S2_dense = S2.toarray()

    # Floating point math can create tiny negative numbers (e.g. -1e-18).
    # We force anything below 0 to become 0.
    S1_dense = np.clip(S1_dense, a_min=0, a_max=None)
    S2_dense = np.clip(S2_dense, a_min=0, a_max=None)

    diff = np.sqrt(S1_dense) - np.sqrt(S2_dense)
    dist = np.sqrt(np.sum(diff ** 2))

    # 6. Similarity Score
    return 1 / (1 + dist)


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

    deltacon_score = solve_deltacon(G1, G2)

    return {
        "total_edges_first_epoch": len(edges_1),
        "total_edges_second_epoch": len(edges_2),
        "common_edges": len(intersection),
        "union_edges": len(union),
        "jaccard_similarity": round(len(intersection) / len(union), 4) if union else 0.0,
        "deltacon_similarity": round(deltacon_score, 4),
        "layerwise_common_edges": layerwise_common,
        "differing_edges": list(edges_1 ^ edges_2)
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

    # Lists to store ordered metrics
    summary_metrics = {
        "all_jaccard_similarity": [],
        "all_deltacon_similarity": [],
        "all_common_edges": [],
        "all_union_edges": []
    }
    # --- MODE 1: Folder Processing ---
    if args.folder and args.folder.exists() and args.folder.is_dir():
        print(f"📂 Scanning folder: {args.folder}", flush=True)

        sorted_files = get_valid_files(args.folder, args.end_epoch)

        if len(sorted_files) < 2:
            print("Error: Could not find at least 2 files matching pattern 'model_epoch_{N}[_chunk_{C}]_adj_list.json'", flush=True)
            return

        print(f"Found {len(sorted_files)} valid files matching pattern. Starting sequential comparison...", flush=True)

        if args.reference_epoch is not None:
            # Matches the first file found at that epoch: its earliest chunk if
            # the run was chunked, otherwise its single end-of-epoch file.
            ref_idx = next((i for i, f in enumerate(sorted_files) if parse_step(f.name)[0] == args.reference_epoch), None)

            if ref_idx is None:
                print(f"Error: Reference epoch {args.reference_epoch} not found.", flush=True)
                return

            current_file = sorted_files[ref_idx]
            files_to_process_indices = [i for i in range(0, len(sorted_files), args.steps) if i != ref_idx]
        else:
            current_file = sorted_files[0]
            files_to_process_indices = range(0, len(sorted_files), args.steps)

        # Make Sure that we always have the last epoch in the list too
        last_idx = len(sorted_files) - 1
        files_to_process_indices = list(files_to_process_indices)
        if files_to_process_indices[-1] != last_idx:
            files_to_process_indices.append(last_idx)

        current_adj = scripts.json_importer(current_file)
        current_G = mx.build_graph_from_adj_list(current_adj)

        # List of Files to Process According to Step Size
        files_to_process = [sorted_files[i] for i in files_to_process_indices]

        for next_file in files_to_process:
            curr_num = format_step_label(current_file.name)
            next_num = format_step_label(next_file.name)

            print(f"Comparing Step {curr_num} vs Step {next_num}...", flush=True)

            next_adj = scripts.json_importer(next_file)
            next_G = mx.build_graph_from_adj_list(next_adj)

            res = compute_edge_overlap(current_G, next_G, model_architecture)

            # --- Collect Metrics for Summary ---
            summary_metrics["all_jaccard_similarity"].append(res["jaccard_similarity"])
            summary_metrics["all_deltacon_similarity"].append(res["deltacon_similarity"])
            summary_metrics["all_common_edges"].append(res["common_edges"])
            summary_metrics["all_union_edges"].append(res["union_edges"])

            # Metadata
            res["first_model"] = str(current_file.name)
            res["second_model"] = str(next_file.name)

            key_name = f"{curr_num}_vs_{next_num}"
            final_results[key_name] = res

            current_file = next_file
            current_G = next_G

        # Add the summary dictionary to the final results
        final_results["summary_statistics"] = summary_metrics

    # --- MODE 2: Single Pair Processing ---
    elif args.first_epoch and args.second_epoch:
        print(f"📄 Processing single pair...", flush=True)
        res = process_single_pair(args.first_epoch, args.second_epoch, model_architecture)

        # Even for single pair, we format it similarly
        final_results = res
        final_results["summary_statistics"] = {
            "all_jaccard_similarity": [res["jaccard_similarity"]],
            "all_deltacon_similarity": [res["deltacon_similarity"]],
            "all_common_edges": [res["common_edges"]],
            "all_union_edges": [res["union_edges"]]
        }

    else:
        print("Error: Provide --folder OR (--first_epoch AND --second_epoch)", flush=True)
        sys.exit(1)

    # --- Output ---
    print("\n✅ Processing Complete.", flush=True)

    # Use the custom saver instead of scripts.json_exporter
    save_compact_json(final_results, args.output)
    print(f"Results saved to: {args.output}", flush=True)


if __name__ == '__main__':
    main()