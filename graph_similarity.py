import argparse
import pathlib
import scripts
import matrix as mx

def parse_args():
    desc = "Clean and convert .pth model files"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-F', '--first_epoch', type=pathlib.Path, default='', required=True, help="Path To first epoch Adj list .json file")
    parser.add_argument('-S', '--second_epoch', type=pathlib.Path, default='', required=True, help="Path To second epoch Adj list .json file")

    return parser.parse_args()


def graph_jaccard_similarity(G1, G2):
    edges_1 = set(G1.edges())
    edges_2 = set(G2.edges())
    intersection = len(edges_1 & edges_2)
    union = len(edges_1 | edges_2)
    return intersection / union if union > 0 else 0.0


def graph_edge_difference(G1, G2):
    return list(set(G1.edges()) ^ set(G2.edges()))


def main():
    args = parse_args()
    first_epoch_adj_list = scripts.json_importer(args.first_epoch)
    second_epoch_adj_list = scripts.json_importer(args.second_epoch)

    G1 = mx.build_graph_from_adj_list(first_epoch_adj_list)
    G2 = mx.build_graph_from_adj_list(second_epoch_adj_list)

    jaccard = graph_jaccard_similarity(G1, G2)
    diff_edges = graph_edge_difference(G1, G2)

    print(f"🔁 Jaccard Similarity (Edge-level): {jaccard:.4f}")
    print(f"⚠️ Differing Edges: {len(diff_edges)}")

    results = {
        "first_model": str(args.first_epoch),
        "second_model": str(args.second_epoch),
        "jaccard_similarity": jaccard,
        "differing_edges": diff_edges
    }
    scripts.json_exporter(results, "graph_similarity_results.json")

if __name__ == '__main__':
    main()