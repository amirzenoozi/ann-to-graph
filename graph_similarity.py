import argparse
import pathlib
import scripts
import mlp.dataset as dataset
import matrix as mx

def parse_args():
    desc = "Clean and convert .pth model files"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-F', '--first_epoch', type=pathlib.Path, default='', required=True, help="Path To first epoch Adj list .json file")
    parser.add_argument('-S', '--second_epoch', type=pathlib.Path, default='', required=True, help="Path To second epoch Adj list .json file")
    parser.add_argument('-O', '--output', type=pathlib.Path, default='graph_similarity_results.json', help="Path to save the results .json file")
    parser.add_argument('-D', '--dataset', type=int, default='33', help='Dataset ID for UCI ML Repository')

    return parser.parse_args()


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


def main():
    args = parse_args()
    input_size, output_size = dataset.return_dataset_shape(args.dataset)
    model_architecture = [input_size, 4000, 1000, 4000, output_size] # It's for Model96MLP
    first_epoch_adj_list = scripts.json_importer(args.first_epoch)
    second_epoch_adj_list = scripts.json_importer(args.second_epoch)

    G1 = mx.build_graph_from_adj_list(first_epoch_adj_list)
    G2 = mx.build_graph_from_adj_list(second_epoch_adj_list)

    # Compute edge overlap
    results = compute_edge_overlap(G1, G2, model_architecture)
    results["first_model"] = args.first_epoch
    results["second_model"] = args.second_epoch

    print("\n✅ Graph Edge Similarity Summary:")
    for k, v in results.items():
        if k != "differing_edges":
            print(f"{k}: {v}")

    # Save result
    scripts.json_exporter(results, args.output)

if __name__ == '__main__':
    main()