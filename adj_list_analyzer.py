import argparse
import json
import networkx as nx
import scripts as sc

from yaspin import yaspin
from pathlib import Path


def parse_args():
    desc = "Adjacency list analyzer"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument("-P", "--path", required=True, help="Path to adj_list.json")

    return parser.parse_args()


def load_adj_list(path):
    with open(path, 'r') as f:
        return json.load(f)


def build_graph_from_adj_list(adj_list, filter_fn=None):
    G = nx.DiGraph()
    for src, neighbors in adj_list.items():
        for dest, weight in neighbors.items():
            weight = float(weight)
            if filter_fn is None or filter_fn(weight):
                G.add_edge(int(src), int(dest), weight=weight)
    return G


def compute_graph_metrics(G: nx.DiGraph) -> dict:
    metrics = {
        "num_edges": G.number_of_edges(),
        "avg_weight": round(
            sum(abs(data['weight']) for _, _, data in G.edges(data=True)) / G.number_of_edges(), 4
        ) if G.number_of_edges() > 0 else 0.0,

        "avg_in_degree": round(
            sum(dict(G.in_degree(weight='weight')).values()) / G.number_of_nodes(), 2
        ) if G.number_of_nodes() > 0 else 0.0,

        "avg_out_degree": round(
            sum(dict(G.out_degree(weight='weight')).values()) / G.number_of_nodes(), 2
        ) if G.number_of_nodes() > 0 else 0.0,

        "avg_edge_betweenness": round(
            sum(nx.edge_betweenness_centrality(G, weight='weight').values()) / G.number_of_edges(), 6
        ) if G.number_of_edges() > 0 else 0.0,

        "avg_clustering": round(
            nx.average_clustering(G.to_undirected()), 4
        ) if G.number_of_nodes() > 0 else 0.0,

        "num_weakly_connected_components": nx.number_weakly_connected_components(G),
        "num_strongly_connected_components": nx.number_strongly_connected_components(G)
    }
    return metrics


def compare_positive_negative_edges(adj_list_path):
    with yaspin(text="Loading adjacency list...", color="cyan") as spinner:
        adj_list = load_adj_list(Path(adj_list_path))
        spinner.ok("✅")

    with yaspin(text="Building Positive Edge Graph...", color="cyan") as spinner:
        G_pos = build_graph_from_adj_list(adj_list, lambda w: w > 0)
        spinner.ok("✅")

    with yaspin(text="Building Negative Edge Graph...", color="cyan") as spinner:
        G_neg = build_graph_from_adj_list(adj_list, lambda w: w < 0)
        spinner.ok("✅")

    with yaspin(text="Computing Graph Metrics...", color="cyan") as spinner:
        spinner.text = "Computing metrics for positive edges..."
        pos_metrics = compute_graph_metrics(G_pos)

        spinner.text = "Computing metrics for negative edges..."
        neg_metrics = compute_graph_metrics(G_neg)
        spinner.ok("✅")

    print("\n🔍 Positive Edge Metrics:")
    for k, v in pos_metrics.items():
        print(f"  {k}: {v}")

    print("\n🔍 Negative Edge Metrics:")
    for k, v in neg_metrics.items():
        print(f"  {k}: {v}")

    # Prepare the full report
    full_metrics = {
        "positive_edge_metrics": pos_metrics,
        "negative_edge_metrics": neg_metrics
    }
    output_path = Path(adj_list_path).with_name(Path(adj_list_path).stem + "_edge_metrics.json")
    sc.json_exporter(full_metrics, output_path)

    # Return the metrics for further processing if needed
    return pos_metrics, neg_metrics


if __name__ == "__main__":
    # Call the main function
    args = parse_args()
    compare_positive_negative_edges(args.path)