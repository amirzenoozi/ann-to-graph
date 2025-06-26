import os
import json
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List


def parse_args():
    parser = argparse.ArgumentParser(description="Plot metrics comparison from test results")
    parser.add_argument('-R', '--results_dir', type=str, required=True, help='Path to the directory containing experiment subfolders')
    parser.add_argument('-P', '--plot_type', type=str, default='box', choices=['box', 'dot'], help='Type of plot to generate')
    parser.add_argument('-O', '--output_path', type=str, default='flops_comparison_plot.png', help='Path to save the generated plot')

    return parser.parse_args()


def extract_flops_from_results(results_dir: str) -> Dict[str, List[float]]:
    """
    Traverse subdirectories in the results directory and extract FLOPs per second from each JSON file.
    """
    flops_data = {}
    results_path = Path(results_dir)

    for subfolder in results_path.iterdir():
        if subfolder.is_dir():
            label = subfolder.name
            flops_data[label] = []

            for json_file in subfolder.glob('test_results_*.json'):
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                        flops = data.get("flops_per_second")
                        if isinstance(flops, (int, float)):
                            flops_data[label].append(flops)
                except Exception as e:
                    print(f"Error reading {json_file}: {e}")

    return flops_data


def plot_box(flops_data: Dict[str, List[float]], output_path: str):
    """Generate a box plot comparing FLOPs across different experiment types."""
    data = []
    labels = []
    for label, flops_list in flops_data.items():
        data.extend(flops_list)
        labels.extend([label] * len(flops_list))

    plt.figure(figsize=(10, 6))
    sns.boxplot(x=labels, y=data)
    plt.title('FLOPs per Second (Box Plot)')
    plt.ylabel('FLOPs/s')
    plt.xlabel('Experiment Type')
    plt.grid(True)
    plt.savefig(os.path.join(output_path, f'output_box.png'))
    plt.close()


def plot_dot(flops_data: Dict[str, List[float]], output_path: str):
    """Generate a dot plot showing each run's FLOPs for different experiment types."""
    plt.figure(figsize=(10, 6))

    for idx, (label, flops_list) in enumerate(flops_data.items()):
        y = [idx] * len(flops_list)
        plt.scatter(flops_list, y, label=label)

    plt.yticks(range(len(flops_data)), flops_data.keys())
    plt.title('FLOPs per Second (Dot Plot)')
    plt.xlabel('FLOPs/s')
    plt.ylabel('Experiment Type')
    plt.grid(True)
    plt.savefig(os.path.join(output_path, f'output_dot.png'))
    plt.close()


def main():
    args = parse_args()
    flops_data = extract_flops_from_results(args.results_dir)

    if args.plot_type == 'box':
        plot_box(flops_data, args.output_path)
    elif args.plot_type == 'dot':
        plot_dot(flops_data, args.output_path)


if __name__ == '__main__':
    main()
