import argparse
import pathlib
import torch
import os
import time
import json
import platform

import mlp.psutil_script as psutil_script
import mlp.dataset as dataset_utils

from codecarbon import EmissionsTracker
from sklearn.metrics import precision_score, recall_score, f1_score
from zeus.monitor import ZeusMonitor
from mlp.model_9000 import Main9000MLP
from mlp.model_96 import Main96MLP

output_size = 6  # Number of classes in the dataset (e.g., 10 for MNIST)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
has_pyrapl = False

arch = platform.machine().lower()
if 'arm' in arch or 'aarch64' in arch:
    print('Skipping pyRAPL setup for non-x86_64 architecture')
    has_pyrapl = False
else:
    try:
        import pyRAPL
        pyRAPL.setup()
        has_pyrapl = True
    except Exception as e:
        print(f"pyRAPL failed to initialize: {e}")
        has_pyrapl = False


def parse_args():
    desc = "PyTorch Model Inference"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-M', '--model_path', type=pathlib.Path, default='./model_checkpoints', help='Path to the model checkpoints directory: Default is ./model_checkpoints')
    parser.add_argument('-B', '--batch_size', type=int, default=4, help='Batch size for training: Default is 64')
    parser.add_argument('-T', '--test_device', type=str, default='cpu', help='Device to evaluate the model on: Default is cpu')
    parser.add_argument('-D', '--dataset', type=int, default='17', help='Dataset ID for UCI ML Repository')
    parser.add_argument('-P', '--save_dir', type=pathlib.Path, default="./", help="Directory to save cleaned .json files")
    parser.add_argument('-S', '--sparsity', type=float, default=0.8, help='Sparsity level for pruning: Default is 0.5')

    return parser.parse_args()


def get_unique_filename(base_name, ext, directory='./'):
    i = 1
    filename = f"{base_name}_{i}.{ext}"
    while os.path.exists(os.path.join(directory, filename)):
        i += 1
        filename = f"{base_name}_{i}.{ext}"
    return filename


def main(args):
    # Check if GPU is available
    device = args.test_device
    dtype_mapping = {
        'float32': torch.float32,
        'float16': torch.float16,
        'bfloat16': torch.bfloat16,
        'int8': torch.int8,
    }
    print(f'Using device: {device}')

    train_loader, test_loader, input_size = dataset_utils.uci_dataset_loader(args.dataset, args.batch_size)

    # Initialize the model, loss function, and optimizer
    model = Main9000MLP(input_size, output_size).to(device)
    state_dict = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state_dict)
    if has_pyrapl:
        py_rapl_test = pyRAPL.Measurement('test_cpu')
        monitor = ZeusMonitor(gpu_indices=[0])

    model.eval()
    correct_test = 0
    total_test = 0
    all_labels_test = []
    all_predictions_test = []

    total_inference_time = 0
    total_inference_energy = 0
    total_inference_co2 = 0
    num_batches = 0
    test_co2_tracker = EmissionsTracker(save_to_file=False, allow_multiple_runs=True, measure_power_secs=1, log_level="error")

    # No need to calculate gradients during testing
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.view(-1, input_size)

            if has_pyrapl:
                monitor.begin_window("inference")
                py_rapl_test.begin()
            test_co2_tracker.start()
            start_time = time.time()
            outputs = model(inputs)
            end_time = time.time()
            total_inference_co2 += test_co2_tracker.stop()
            if has_pyrapl:
                py_rapl_test.end()
                inference_measurement = monitor.end_window("inference")

            batch_inference_time = end_time - start_time
            total_inference_time += batch_inference_time
            num_batches += 1
            if has_pyrapl:
                total_inference_energy += inference_measurement.total_energy

            _, predicted = torch.max(outputs.data, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()

            # Store labels and predictions for metrics calculation
            all_labels_test.extend(labels.cpu().numpy())
            all_predictions_test.extend(predicted.cpu().numpy())

    # Calculate average inference time per batch
    avg_inference_time_per_batch = total_inference_time / num_batches
    if has_pyrapl:
        avg_inference_energy_per_batch = total_inference_energy / num_batches

    test_accuracy = 100 * correct_test / total_test
    flops_per_sample = model.compute_flops(input_size=input_size, sparsity=args.sparsity)
    total_samples = args.batch_size * len(test_loader)
    flops_per_second = flops_per_sample * total_samples / total_inference_time

    # Calculate additional metrics for test data
    test_precision = precision_score(all_labels_test, all_predictions_test, average='macro', zero_division=0)
    test_recall = recall_score(all_labels_test, all_predictions_test, average='macro')
    test_f1 = f1_score(all_labels_test, all_predictions_test, average='macro')

    # Collect results in a dictionary
    results = {
        "test_accuracy": test_accuracy,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1,
        "total_inference_time": total_inference_time,
        "total_inference_energy": total_inference_energy if has_pyrapl else 'N/A',
        "num_batches": num_batches,
        "avg_inference_time_per_batch": avg_inference_time_per_batch,
        "avg_inference_energy_per_batch": avg_inference_energy_per_batch if has_pyrapl else 'N/A',
        "total_inference_co2": total_inference_co2,
        "pyRAPL_inference_energy": str(py_rapl_test.result) if has_pyrapl else 'N/A',
        "flops_per_sample": flops_per_sample,
        "total_samples": total_samples,
        "total_flops": flops_per_sample * total_samples,
        "flops_per_second": flops_per_second,
    }

    results_filename = get_unique_filename("test_results", "json", args.save_dir)
    # Create the save directory if it doesn't exist
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    results_filename = os.path.join(args.save_dir, results_filename)
    with open(results_filename, "w") as f:
        json.dump(results, f, indent=4)

    print("\n")
    print('=====================================')
    print('Test Results:')
    print(f'Test Accuracy: {test_accuracy:.2f}%')
    print(f'Test Precision: {test_precision:.4f}')
    print(f'Test Recall: {test_recall:.4f}')
    print(f'Test F1 Score: {test_f1:.4f}')
    print(f'Total Inference Time: {total_inference_time:.6f} seconds')
    print(f'Total Number of Batches: {num_batches}')
    print(f'Average Inference Time per Batch: {avg_inference_time_per_batch:.6f} seconds')
    print(f'Total Inference CO2 Emissions: {total_inference_co2}')
    print(f'FLOPs per Sample: {flops_per_sample:.2e}')
    print(f'Total Samples: {total_samples}')
    print(f'Total FLOPs: {results["total_flops"]:.2e}')
    print(f'FLOPs per second: {flops_per_second} FLOPs/s')
    if has_pyrapl:
        print(f'Total Inference Energy: {total_inference_energy:.6f} J')
        print(f'Average Inference Energy per Batch: {avg_inference_energy_per_batch:.6f} J')
        print(f'pyRAPL Inference Energy: {py_rapl_test.result}')
    print('=====================================')



if __name__ == '__main__':
    # Call the main function
    args = parse_args()
    psutil_script.estimate_power_usage_during(main, args)