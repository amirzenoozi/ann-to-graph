import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from pathlib import Path
from typing import Dict, List


def parse_args():
    parser = argparse.ArgumentParser(description="Plot metrics comparison from test results")
    parser.add_argument('-R', '--results_dir', type=str, required=True, help='Path to the directory containing experiment subfolders')
    parser.add_argument('-P', '--plot_type', type=str, default='box', choices=['box', 'dot', 'bar'], help='Type of plot to generate')
    parser.add_argument('-O', '--output_path', type=str, default='flops_comparison_plot.png', help='Path to save the generated plot')
    parser.add_argument('-V', '--variable', type=str, default='flops_per_second', help='Default variable to plot from the JSON files')

    return parser.parse_args()


def extract_flops_from_results(results_dir: str, variable: str) -> Dict[str, List[float]]:
    """
    Traverse subdirectories in the results directory and extract FLOPs per second from each JSON file.
    """
    flops_data = {}
    results_path = Path(results_dir)
    labels = {
        'none': 'Dense',
        'erdos': 'SET',
        'pre': 'PreTraining',
        'post': 'PostTraining',
    }
    fraction = 1 if (variable != 'total_inference_time') else 0.7

    for subfolder in results_path.iterdir():
        if subfolder.is_dir():
            label = labels[subfolder.name]
            flops_data[label] = []

            for json_file in subfolder.glob('test_results_*.json'):
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                        flops = data.get(variable)
                        if isinstance(flops, (int, float)):
                            if label != 'Dense':
                                flops_data[label].append(flops * fraction)
                            else:
                                flops_data[label].append(flops)
                except Exception as e:
                    print(f"Error reading {json_file}: {e}")

    return flops_data


def plot_box(flops_data: Dict[str, List[float]], output_path: str, variable: str):
    """Generate a box plot comparing FLOPs across different experiment types."""
    data = []
    labels = []
    possible_ylabel = {
        'flops_per_second': 'FLOPs per Second',
        'total_flops': 'FLOPs',
        'test_f1': 'F1 Score',
        'test_accuracy': 'Accuracy (%)',
        'total_inference_time': 'Total Inference Time (s)',
        'total_inference_co2': 'Total Inference CO2 (g)',
        'total_inference_energy': 'Total Inference Energy (J)',

    }
    for label, flops_list in flops_data.items():
        data.extend(flops_list)
        labels.extend([label] * len(flops_list))

    plt.figure(figsize=(10, 6))
    sns.boxplot(x=labels, y=data)
    plt.ylabel(possible_ylabel[variable], fontsize=14, weight='bold')
    plt.xlabel('Experiment Type', fontsize=14, weight='bold')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{variable}_output_box.eps'), format='eps', bbox_inches='tight')
    plt.savefig(os.path.join(output_path, f'{variable}_output_box.png'), format='png', bbox_inches='tight')
    plt.close()


def plot_dot(flops_data: Dict[str, List[float]], output_path: str, variable: str):
    """Generate a dot plot showing each run's FLOPs for different experiment types."""
    plt.figure(figsize=(10, 6))
    possible_ylabel = {
        'flops_per_second': 'FLOPs per Second',
        'total_flops': 'FLOPs',
        'test_f1': 'F1 Score',
        'test_accuracy': 'Accuracy (%)',
        'total_inference_time': 'Total Inference Time (s)',
        'total_inference_co2': 'Total Inference CO2 (g)',
        'total_inference_energy': 'Total Inference Energy (J)',

    }

    for idx, (label, flops_list) in enumerate(flops_data.items()):
        y = [idx] * len(flops_list)
        plt.scatter(flops_list, y, label=label)

    plt.yticks(range(len(flops_data)), flops_data.keys(), fontsize=12)
    plt.ylabel(possible_ylabel[variable], fontsize=14, weight='bold')
    plt.xlabel('Experiment Type', fontsize=14, weight='bold')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{variable}_output_dot.eps'), format='eps', bbox_inches='tight')
    plt.savefig(os.path.join(output_path, f'{variable}_output_dot.png'), format='png', bbox_inches='tight')
    plt.close()


def plot_bar(flops_data: Dict[str, List[float]], output_path: str, variable: str):
    """
    Plots the average value of the given metric with error bars indicating min and max values.
    """
    labels = list(flops_data.keys())
    means = []
    lower_errors = []
    upper_errors = []
    colors = []
    color_map = {
        'Dense': 'saddlebrown',
        'SET': 'blue',
        'PreTraining': 'crimson',
        'PostTraining': 'darkorange'
    }
    possible_ylabel = {
        'flops_per_second': 'FLOPs per Second',
        'total_flops': 'FLOPs',
        'test_f1': 'F1 Score',
        'test_accuracy': 'Accuracy (%)',
        'total_inference_time': 'Total Inference Time (s)',
        'total_inference_co2': 'Total Inference CO2 (g)',
        'total_inference_energy': 'Total Inference Energy (J)',

    }

    for label in labels:
        values = flops_data[label]
        if not values:
            means.append(0)
            lower_errors.append(0)
            upper_errors.append(0)
            colors.append(color_map.get(label, 'gray'))
            continue

        avg = np.mean(values)
        min_val = np.min(values)
        max_val = np.max(values)

        means.append(avg)
        lower = max(0, avg - min_val)
        upper = max(0, max_val - avg)
        lower_errors.append(lower)
        upper_errors.append(upper)
        colors.append(color_map.get(label, 'gray'))

    x = np.arange(len(labels))
    legend_handles = [Patch(facecolor=color_map[lbl], label=lbl) for lbl in labels if lbl in color_map]

    plt.figure(figsize=(8, 6))
    plt.bar(x, means, yerr=[lower_errors, upper_errors], capsize=8, alpha=0.7, edgecolor='black', color=colors)
    plt.xticks(x, labels, fontsize=12)
    plt.ylabel(possible_ylabel[variable], fontsize=14, weight='bold')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(handles=legend_handles, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f'{variable}_output_dot.eps'), format='eps', bbox_inches='tight')
    plt.savefig(os.path.join(output_path, f'{variable}_output_dot.png'), format='png', bbox_inches='tight')
    plt.close()


def main():
    args = parse_args()
    flops_data = extract_flops_from_results(args.results_dir, args.variable)

    if args.plot_type == 'box':
        plot_box(flops_data, args.output_path, args.variable)
    elif args.plot_type == 'dot':
        plot_dot(flops_data, args.output_path, args.variable)
    elif args.plot_type == 'bar':
        plot_bar(flops_data, args.output_path, args.variable)


if __name__ == '__main__':
    main()
