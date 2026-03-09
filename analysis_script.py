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


def load_metrics(json_path, config, step=1):
    """Dynamically loads metrics, filtering for specific step gaps (e.g., 1_vs_4)."""
    if not json_path.exists():
        print(f"Error: File not found - {json_path}", flush=True)
        sys.exit(1)

    with open(json_path, 'r') as f:
        data = json.load(f)

    pair_key = config['pair_key']
    values = []

    # Filter keys that match the pattern 'start_vs_end'
    # and ensure the gap between 'end' and 'start' equals our step
    valid_pairs = []
    for k in data.keys():
        if '_' in k and 'vs' in k:
            parts = k.split('_')
            if parts[0].isdigit() and parts[2].isdigit():
                start, end = int(parts[0]), int(parts[2])
                if (end - start) == step:
                    valid_pairs.append((start, k))

    # Sort by the start epoch to keep the timeline linear
    valid_pairs.sort(key=lambda x: x[0])

    # Now, ensure we are actually hopping correctly (1->4, 4->7...)
    # If the user wants step=3, we shouldn't just take every gap of 3,
    # we should take the chain starting from the first available epoch.
    if valid_pairs:
        current_epoch = valid_pairs[0][0]
        for start, key in valid_pairs:
            if start == current_epoch:
                if isinstance(data[key], dict) and pair_key in data[key]:
                    values.append(data[key][pair_key])
                    # Move the expected start to the end of this window
                    current_epoch = int(key.split('_')[2])

    if not values:
        print(f"⚠️ Warning: No pairs found with step={step} in {json_path.name}", flush=True)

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
    parser.add_argument('--steps', type=int, default=1, help='Add Steps to Sequential Comparison Plots')

    args = parser.parse_args()

    step_size = int(args.steps) if args.steps else 1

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

    plt.figure(figsize=(12, 7))
    stats_text = ""

    for i, file_path in enumerate(args.files):
        label = labels[i]
        color = colors[i % len(colors)]

        metrics = load_metrics(file_path, config, step=step_size)
        if args.ignore is not None:
            metrics.pop(int(args.ignore))  # Ignore the specified epoch

        if not metrics:
            continue

        series = pd.Series(metrics)
        smooth_series = series.rolling(window=3, min_periods=1).mean()

        x_axis = [1 + (j * step_size) for j in range(len(metrics))]

        plt.plot(metrics, color=color, alpha=0.2, linewidth=1)
        plt.plot(smooth_series, color=color, linewidth=2.5, label=label)

        stats = calculate_stability_stats(metrics)
        stats_str = (
            f"[{label.upper()}]\n"
            f"  Final Mean: {stats['mean_final']:.4f}\n"
            f"  Volatility: {stats['total_fluctuation']:.4f}\n"
        )
        stats_text += stats_str + "\n"
        print(stats_str.strip(), flush=True)

    plt.title(f"Structural Evolution: {config['title']}", fontsize=16)
    plt.xlabel("Comparison Step (Epochs)", fontsize=12)
    plt.ylabel(config['ylabel'], fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(fontsize=11)

    plt.gcf().text(0.92, 0.5, stats_text.strip(), fontsize=9, va='center', bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.5', edgecolor='gray'))

    plt.tight_layout(rect=[0, 0, 0.9, 1])

    plt.savefig(output_path)
    print(f"✅ Plot saved to: {output_path}", flush=True)


if __name__ == '__main__':
    main()