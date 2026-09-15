import argparse
import pathlib
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys


def get_metric_config(metric_name):
    """Returns the JSON keys and Display names based on user choice."""
    if metric_name == 'common':
        return {
            'list_key': 'all_common_edges',
            'pair_key': 'common_edges',
            'title': 'Common Edges Count',
            'ylabel': 'Number of Common Edges'
        }
    elif metric_name == 'union':
        return {
            'list_key': 'all_union_edges',
            'pair_key': 'union_edges',
            'title': 'Union Edges Count',
            'ylabel': 'Total Union of Edges'
        }
    elif metric_name == 'deltacon':
        return {
            'list_key': 'all_deltacon_similarity',
            'pair_key': 'deltacon_similarity',
            'title': 'DELTACON Similarity',
            'ylabel': 'Similarity (0.0 - 1.0)'
        }
    else: # Default to jaccard
        return {
            'list_key': 'all_jaccard_similarity',
            'pair_key': 'jaccard_similarity',
            'title': 'Jaccard Similarity',
            'ylabel': 'Similarity (0.0 - 1.0)'
        }


def load_metrics(json_path, config):
    """Dynamically loads the specific metric list from the JSON file."""
    if not json_path.exists():
        print(f"Error: File not found - {json_path}", flush=True)
        sys.exit(1)

    with open(json_path, 'r') as f:
        data = json.load(f)

    list_key = config['list_key']
    pair_key = config['pair_key']

    # 1. Try loading from "summary_statistics" (Best case)
    if "summary_statistics" in data and list_key in data["summary_statistics"]:
        metrics = data["summary_statistics"][list_key]
        if metrics and metrics[0] == 1.0:
            metrics.pop(0)
        return metrics

    # 2. Try loading from root (Legacy format)
    elif list_key in data:
        metrics = data[list_key]
        if metrics and metrics[0] == 1.0:
            metrics.pop(0)
        return data[list_key]

    # 3. Fallback: Reconstruct list from individual pairs (e.g. "1_vs_2")
    else:
        values = []
        # Sort keys numerically to ensure order (1_vs_2, 2_vs_3...)
        sorted_keys = sorted(
            [k for k in data.keys() if '_' in k and k.split('_')[0].isdigit()],
            key=lambda x: int(x.split('_')[0])
        )

        for k in sorted_keys:
            if isinstance(data[k], dict) and pair_key in data[k]:
                values.append(data[k][pair_key])

        # Apply the same logic to the reconstructed list
        if values and values[0] == 1.0:
            values.pop(0)

        if not values:
            print(f"⚠️ Warning: Could not find metric '{list_key}' or '{pair_key}' in {json_path.name}", flush=True)

        return values


def calculate_stability_stats(metrics, window=5):
    """Calculates statistics for the last 'window' epochs."""
    if not metrics:
        return {"mean_final": 0, "total_fluctuation": 0}

    if len(metrics) < window:
        window = len(metrics)

    recent_data = metrics[-window:]
    return {
        "mean_final": np.mean(recent_data),
        "total_fluctuation": np.std(metrics)
    }


def resolve_output_path(user_path, metric_name, prefix):
    """Determines the final output path based on user input and metric."""
    default_filename = f"analysis_{metric_name}.png"
    if prefix is not None:
        default_filename = f'{prefix}__{default_filename}'

    # Case 1: User did not provide path -> Save beside the script
    if user_path is None:
        # __file__ gives the script's path. .parent gives its directory.
        return pathlib.Path(__file__).parent / default_filename

    # Case 2: User provided a path that exists and is a directory
    if user_path.exists() and user_path.is_dir():
        return user_path / default_filename

    # Case 3: User provided a full file path (or a new file path)
    return user_path


def main():
    desc = "Visualize the Neural Graph Similarity Metrics Across Multiple Training Runs."
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('--files', type=pathlib.Path, nargs='+', required=True, help='Where is Your Json Files')
    parser.add_argument('--labels', type=str, nargs='+', required=True, help='What is Their Labels?')
    parser.add_argument('--metric', type=str, default='jaccard', choices=['jaccard', 'common', 'union', 'deltacon'], help='Which Metric to Analyze?')
    parser.add_argument('--output', type=pathlib.Path, default=None, help='Where to Save the Analysis Plot? If omitted, saves beside the script.')
    parser.add_argument('--prefix', type=str, default=None, help='Custom name for the output file (overrides default naming).')
    parser.add_argument('--ignore', type=str, default=None, help='ignore this epoch from plots')
    parser.add_argument('--ymax', type=float, default=None, help='Set the maximum y-axis value for the plot.')
    parser.add_argument('--ymin', type=float, default=None, help='Set the minimum y-axis value for the plot.')

    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.files):
        print(f"Error: You provided {len(args.files)} files but {len(args.labels)} labels.", flush=True)
        sys.exit(1)

    config = get_metric_config(args.metric)
    output_path = resolve_output_path(args.output, args.metric, args.prefix)

    labels = args.labels if args.labels else [f.stem for f in args.files]
    colors = ['blue', 'red', 'green', 'purple', 'orange']

    print("-" * 50, flush=True)
    print(f"📊 Analyzing Metric: {config['title']}", flush=True)
    print("-" * 50, flush=True)

    plt.rcParams.update({'font.size': 14})
    plt.figure(figsize=(12, 7))
    stats_text = ""

    for i, file_path in enumerate(args.files):
        label = labels[i]
        color = colors[i % len(colors)]

        metrics = load_metrics(file_path, config)

        print("-" * 50, flush=True)
        print(f"📊 Number of Comparison Elements: {len(metrics)}", flush=True)
        print("-" * 50, flush=True)

        if args.ignore is not None:
            metrics.pop(int(args.ignore))

        if not metrics:
            continue

        series = pd.Series(metrics)
        smooth_series = series.rolling(window=3, min_periods=1).mean()

        plt.plot(metrics, color=color, alpha=0.2, linewidth=1)
        plt.plot(smooth_series, color=color, linewidth=3, label=label)

        # stats = calculate_stability_stats(metrics)
        # stats_str = (
        #     f"[{label.upper()}]\n"
        #     f"  Final Mean: {stats['mean_final']:.4f}\n"
        #     f"  Volatility: {stats['total_fluctuation']:.4f}\n"
        # )
        # stats_text += stats_str + "\n"
        # print(stats_str.strip(), flush=True)

    # 1. Set Y-Axis Range (Adjust 0.0 and 1.0 to your preferred min/max)
    if args.ymin is not None and args.ymax is not None:
        plt_ymin = args.ymin if args.ymin is not None else 0
        plt_ymax = args.ymax if args.ymax is not None else 0.5
        plt.ylim(plt_ymin, plt_ymax)

    # 2. Make numbers (ticks) larger and bolder
    plt.xticks(fontsize=14, fontweight='bold')
    plt.yticks(fontsize=14, fontweight='bold')

    # plt.title(f"Structural Evolution: {config['title']}", fontsize=18, fontweight='bold')
    plt.xlabel("Comparison Step (Epoch or Epoch.Chunk)", fontsize=14, fontweight='bold')
    plt.ylabel(config['ylabel'], fontsize=14, fontweight='bold')

    plt.grid(True, linestyle='--', alpha=0.6)

    # 3. Legend adjustment to prevent overlap
    plt.legend(fontsize=12, loc='best', frameon=True)

    # plt.gcf().text(0.92, 0.5, stats_text.strip(), fontsize=9, va='center', bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.5', edgecolor='gray'))

    plt.tight_layout()

    plt.savefig(output_path)
    print(f"✅ Plot saved to: {output_path}", flush=True)


if __name__ == '__main__':
    main()