import argparse
import networkx as nx
import matrix as mx
import scripts
from pathlib import Path
from collections import defaultdict
import mlp.dataset as dataset

def parse_args():
    desc = "Analyze adjacency list for node, layer, and graph metrics."
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument("-P", "--path", required=True, help="Path to the adjacency list JSON file")
    parser.add_argument('-D', '--dataset', type=int, default='33', help='Dataset ID for UCI ML Repository')
    parser.add_argument("--save", action="store_true", help="Flag to save metrics to file")

    return parser.parse_args()


def analyze_graph(G: nx.DiGraph, architecture: list):
    node_metrics = {}
    layer_metrics = defaultdict(lambda: {
        'in_degree': [],
        'out_degree': [],
        'pagerank': [],
        'clustering': [],
        'positive_edges': 0,
        'negative_edges': 0
    })

    try:
        pagerank = nx.pagerank(G, weight='weight', max_iter=500, tol=1e-4)
    except nx.PowerIterationFailedConvergence:
        pagerank = {n: 1 / G.number_of_nodes() for n in G.nodes()}
    clustering = nx.clustering(G.to_undirected(), weight='weight')

    for u, v, data in G.edges(data=True):
        layer = mx.compute_layer(u, architecture)
        weight = data.get("weight", 0)
        if weight > 0:
            layer_metrics[layer]['positive_edges'] += 1
        elif weight < 0:
            layer_metrics[layer]['negative_edges'] += 1

    for node in G.nodes():
        in_deg = G.in_degree(node, weight='weight')
        out_deg = G.out_degree(node, weight='weight')
        pr = pagerank.get(node, 0.0)
        clust = clustering.get(node, 0.0)

        node_metrics[node] = {
            'in_degree': in_deg,
            'out_degree': out_deg,
            'pagerank': pr,
            'clustering': clust
        }

        layer = mx.compute_layer(node, architecture)
        layer_metrics[layer]['in_degree'].append(in_deg)
        layer_metrics[layer]['out_degree'].append(out_deg)
        layer_metrics[layer]['pagerank'].append(pr)
        layer_metrics[layer]['clustering'].append(clust)

        # Aggregate layer metrics
    layer_summary = {}
    for layer, metrics in layer_metrics.items():
        if len(metrics['in_degree']) > 0:
            layer_summary[layer] = {
                'avg_in_degree': round(sum(metrics['in_degree']) / len(metrics['in_degree']), 4),
                'avg_out_degree': round(sum(metrics['out_degree']) / len(metrics['out_degree']), 4),
                'avg_pagerank': round(sum(metrics['pagerank']) / len(metrics['pagerank']), 6),
                'avg_clustering': round(sum(metrics['clustering']) / len(metrics['clustering']), 6),
                'num_positive_edges': metrics['positive_edges'],
                'num_negative_edges': metrics['negative_edges'],
            }
        else:
            layer_summary[layer] = {
                'avg_in_degree': 0.0,
                'avg_out_degree': 0.0,
                'avg_pagerank': 0.0,
                'avg_clustering': 0.0,
                'num_positive_edges': metrics['positive_edges'],
                'num_negative_edges': metrics['negative_edges'],
            }

    return node_metrics, layer_summary


def compute_graph_metrics(G: nx.DiGraph) -> dict:
    pos_weights = 0
    neg_weights = 0

    for _, _, data in G.edges(data=True):
        weight = data.get("weight", 0)
        if weight > 0:
            pos_weights += 1
        elif weight < 0:
            neg_weights += 1

    return {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "density": nx.density(G),
        "num_weakly_connected_components": nx.number_weakly_connected_components(G),
        "num_strongly_connected_components": nx.number_strongly_connected_components(G),
        "num_positive_edges": pos_weights,
        "num_negative_edges": neg_weights
    }


def main():
    args = parse_args()

    adj_list = scripts.json_importer(Path(args.path))
    G = mx.build_graph_from_adj_list(adj_list)
    input_size, output_size = dataset.return_dataset_shape(args.dataset)
    model_architecture = [input_size, 64, 32, output_size] # It's for Model96MLP

    node_metrics, layer_metrics = analyze_graph(G, model_architecture)
    graph_metrics = compute_graph_metrics(G)

    print("\n📊 Graph-level Metrics:")
    for k, v in graph_metrics.items():
        print(f"  {k}: {v}")

    print("\n📊 Layer-wise Metrics:")
    for layer, metrics in layer_metrics.items():
        print(f"\n  Layer: {layer}")
        for k, v in metrics.items():
            print(f"    {k}: {v}")

    print("\n📊 Per-node Metrics (Sample):")
    for node, metrics in list(node_metrics.items())[:10]:
        print(f"  Node {node}: {metrics}")

    if args.save:
        results = {
            'graph_metrics': graph_metrics,
            'layerwise_metrics': layer_metrics,
            'node_metrics': node_metrics
        }
        out_path = Path(args.path).with_suffix('.metrics.json')
        scripts.json_exporter(results, out_path)
        print(f"✅ Saved metrics to {out_path}")


if __name__ == '__main__':
    main()
