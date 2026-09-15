import argparse
import os
import pathlib
import platform
import sys

import torch
import json
import time

import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import mlp.pruning_methods as pmethods
import mlp.fuzzy_pruning as fuzzy
import mlp.dataset as dataset_utils

from codecarbon import EmissionsTracker
from datetime import datetime
from zeus.monitor import ZeusMonitor
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from torch.utils.data import DataLoader, TensorDataset
from torch.multiprocessing import freeze_support
from mlp.model_9000 import Main9000MLP
from mlp.model_96 import Main96MLP
from mlp.early_stopping import EarlyStopping

# Set random seed for reproducibility
random_seed = int(time.time())
torch.manual_seed(random_seed)
# torch.manual_seed(42)

# Hyperparameters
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
    desc = "Supported Options for The Training Process:"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-E', '--epochs', type=int, default=10, help='Number of epochs to train the model: Default is 10')
    parser.add_argument('-B', '--batch_size', type=int, default=4, help='Batch size for training: Default is 4')
    parser.add_argument('-L', '--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer: Default is 0.001')
    parser.add_argument('-D', '--dataset', type=str, default='breast', choices=['breast', 'mnist', 'dermatology', 'fmnist', 'kmnist', 'letter'], help='What is The Dataset?')
    parser.add_argument('-P', '--pruning_type', type=str, default='before', help='Type of pruning?', choices=['before', 'after', 'manual', 'none', 'erdos', 'l1-erdos', 'fuzzy'])
    parser.add_argument('-S', '--sparsity', type=float, default=0.5, help='Sparsity level for pruning: Default is 0.5')
    parser.add_argument('-M', '--model_dir', type=pathlib.Path, default='./model_checkpoints', help='Path to the model checkpoints directory: Default is ./model_checkpoints')
    parser.add_argument('-T', '--test_device', type=str, default='cuda', help='Device to evaluate the model on: Default is cuda')
    parser.add_argument('-F', '--set_fraction', type=float, default=0.2, help='The Fraction of weight replacement in the SET method: Default is 0.2')
    parser.add_argument('-Y', '--dtype', type=str, default='float32', choices=['float32', 'float16', 'bfloat16', 'int8'], help='Set model weight dtype at test time (float32 or float16)')
    parser.add_argument('-R', '--random_init', type=bool, default=False, help='Use random initialization for the model weights: Default is False')
    parser.add_argument('-Q', '--samples', type=int, default=0, help='Dataset Total Samples')
    parser.add_argument('-H', '--history_len', type=int, default=5, help='Activity history window in epochs (fuzzy pruning): Default is 5')
    parser.add_argument('--min_active_rate', type=float, default=0.05, help='Firing rate below this => fully "rarely active" (fuzzy pruning): Default is 0.05')
    parser.add_argument('--max_active_rate', type=float, default=0.20, help='Firing rate above this => not "rarely active" (fuzzy pruning): Default is 0.20')
    parser.add_argument('--w_small_q1', type=float, default=0.2, help='Quantile anchor for "weight is small" mu=1 (fuzzy pruning): Default is 0.2')
    parser.add_argument('--w_small_q2', type=float, default=0.6, help='Quantile anchor for "weight is small" mu=0 (fuzzy pruning): Default is 0.6')
    parser.add_argument('-K', '--chunks_per_epoch', type=int, default=1, help='Split each epoch into this many chunks, saving a checkpoint at the end of each (Default 1 = only the end-of-epoch checkpoint, i.e. current behavior)')

    return parser.parse_args()


def generate_metrics_plot(train, val, target_directory, filename, early_stopping_epoch=None):
    epochs_range = range(1, len(train) + 1)
    plt.figure(figsize=(10, 5))

    plt.plot(epochs_range, train, 'r', label='Training')
    plt.plot(epochs_range, val, 'b', label='Validation')

    plt.xlabel('Epochs')
    plt.ylabel('Value')

    plt.legend()
    plt.title('Training, Validation Plot')
    plt.xticks(epochs_range)
    plt.grid(True)

    # Highlight the early stopping epoch if provided
    if early_stopping_epoch is not None:
        # Add a vertical line at the early stopping epoch
        plt.axvline(x=early_stopping_epoch, color='g', linestyle='--', label='Early Stopping')

        # Annotate the early stopping epoch with an arrow and text
        plt.annotate('Early Stopping\nEpoch: {}'.format(early_stopping_epoch),
                     xy=(early_stopping_epoch, val[early_stopping_epoch - 1]),
                     xytext=(early_stopping_epoch + 1, max(train + val) * 0.9),
                     arrowprops=dict(facecolor='green', shrink=0.05),
                     horizontalalignment='left',
                     verticalalignment='top')

    plt.tight_layout()
    plt.savefig(os.path.join(target_directory, filename))
    # plt.show()


def evaluate_model(model, test_loader, device, monitor, input_size, measurement):
    """
    Evaluate the model on the test set and return accuracy, precision, recall, and F1 score.
    Args:
        model (nn.Module): The trained model.
        test_loader (DataLoader): DataLoader for the test set.
        device (torch.device): Device to run the model on (CPU or GPU).
        monitor (Monitor): Monitor is an object to track metrics during training.
        input_size (int): Size of the input features.
        measurement: pyRAPL measurement object to track energy consumption.
    Returns:
        dict: Dictionary containing accuracy, precision, recall, and F1 score.
    """
    model.eval()
    correct_test = 0
    total_test = 0
    all_labels_test = []
    all_predictions_test = []

    total_inference_time = 0
    total_inference_energy = 0
    total_inference_co2 = 0
    num_batches = 0
    test_co2_tracker = EmissionsTracker(save_to_file=False, allow_multiple_runs=True)

    with torch.no_grad():  # No need to calculate gradients during testing
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.view(-1, input_size)

            if has_pyrapl:
                monitor.begin_window("inference")
                measurement.begin()
            test_co2_tracker.start()
            start_time = time.time()
            outputs = model(inputs)
            end_time = time.time()
            total_inference_co2 += test_co2_tracker.stop()
            if has_pyrapl:
                measurement.end()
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
    flops_per_second = flops_per_sample * len(test_loader) / total_inference_time

    # Calculate additional metrics for test data
    test_precision = precision_score(all_labels_test, all_predictions_test, average='macro', zero_division=0)
    test_recall = recall_score(all_labels_test, all_predictions_test, average='macro')
    test_f1 = f1_score(all_labels_test, all_predictions_test, average='macro')

    return {
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'total_inference_time': total_inference_time,
        'total_inference_energy': total_inference_energy if has_pyrapl else 'N/A',
        'num_batches': num_batches,
        'avg_inference_time_per_batch': avg_inference_time_per_batch,
        'avg_inference_energy_per_batch': avg_inference_energy_per_batch if has_pyrapl else 'N/A',
        'flops_per_sample': flops_per_sample,
        'total_samples': total_samples,
        'total_flops': flops_per_sample * total_samples,
        'flops_per_second': flops_per_second,
        'total_inference_co2': total_inference_co2,
        'pyrapl_energy': measurement.result if has_pyrapl else 'N/A',
    }


def main(args):
    sys.stdout.reconfigure(line_buffering=True)

    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_loader, test_loader, _ = dataset_utils.uci_dataset_loader(args.dataset, args.batch_size, train_subset_size=None if (args.samples == 0) else args.samples)
    input_size, output_size = dataset_utils.return_dataset_shape(args.dataset)

    # Initialize the model, loss function, and optimizer
    model = Main96MLP(input_size, output_size, args.random_init).to(device)
    if has_pyrapl:
        monitor = ZeusMonitor(gpu_indices=[0])

    if args.pruning_type == 'before':
        model = pmethods.l1_pruning_technique(model, args.sparsity)
    elif args.pruning_type == 'manual':
        model = pmethods.random_pruning_technique(model, args.sparsity)
    elif args.pruning_type == 'l1-erdos':
        model = pmethods.l1_pruning_technique(model, args.sparsity)
    elif args.pruning_type == 'erdos':
        model = pmethods.erdos_renyi_initiate_model(model, args.sparsity)
    elif args.pruning_type == 'fuzzy':
        model = pmethods.erdos_renyi_initiate_model(model, args.sparsity)

    fuzzy_tracker = None
    if args.pruning_type == 'fuzzy':
        fuzzy_tracker = fuzzy.ActivityTracker(model, history_len=args.history_len, min_rate=args.min_active_rate, max_rate=args.max_active_rate)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Directory to save model checkpoints
    checkpoint_dir = args.model_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    pruning_names = {
        'before': 'PreTraining',
        'none': 'None',
        'manual': 'SetMethod',
        'erdos': 'ErdosRenyi',
        'after': 'PostTraining',
        'l1-erdos': 'L1WithSET',
        'fuzzy': 'FuzzySet',
    }
    current_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    target_folder_name = f'Dataset-UCI-{args.dataset}__Sparsity-{int(args.sparsity * 100)}%__Pruning-{pruning_names[args.pruning_type]}__{current_date}'
    target_directory = os.path.join(checkpoint_dir, target_folder_name)
    os.makedirs(target_directory, exist_ok=True)

    # Training information
    training_info = {
        'total_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'pruning_type': args.pruning_type,
        'final_sparsity': args.sparsity,
        'input_size': input_size,
        'output_size': output_size,
        'total_energy': '',
        'dataset': args.dataset,
        'stopped_at': None,
        'training_duration': None,
        'max_memory_allocated': 0,
        'test_results': {},
        'epochs': {},
    }

    # Early stopping object
    early_stopping = EarlyStopping(patience=10, min_delta=0, save_path=os.path.join(target_directory, 'best_model.pth'))

    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    train_precisions = []
    val_precisions = []
    train_recalls = []
    val_recalls = []
    train_f1s = []
    val_f1s = []
    epoch_memory_allocated = []

    # Training loop
    total_training_time = 0
    total_training_energy = 0
    total_training_co2 = 0
    training_co2_tracker = EmissionsTracker(save_to_file=False, allow_multiple_runs=True)
    if has_pyrapl:
        monitor.begin_window("training")
        py_rapl_training = pyRAPL.Measurement('training')
        py_rapl_training.begin()
    for epoch in range(args.epochs):
        if has_pyrapl:
            monitor.begin_window("epoch")
        training_co2_tracker.start()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        epoch_start_time = time.time()
        model.train()

        # Calculate current sparsity level based on schedule
        if args.pruning_type == 'fuzzy':
            if fuzzy_tracker.is_warm():
                verbose = (epoch == args.history_len)
                model = fuzzy.modify_weights_with_fuzzy(model, fuzzy_tracker, args.set_fraction, args.w_small_q1, args.w_small_q2, verbose=verbose)
        elif ['manual', 'erdos', 'l1-erdos'].count(args.pruning_type) > 0:
            model = pmethods.modify_weights_with_set(model, args.set_fraction)

        total_loss = 0
        correct_train = 0
        total_train = 0
        all_labels_train = []
        all_predictions_train = []

        # Map the batch index that concludes each intra-epoch chunk (all but the
        # last one, which coincides with the existing end-of-epoch checkpoint) to
        # its chunk number, so we can snapshot the model mid-epoch for chunk-level
        # DeltaCon comparisons.
        num_batches = len(train_loader)
        chunk_boundary_batches = {}
        if args.chunks_per_epoch > 1 and num_batches > 1:
            for c in range(1, args.chunks_per_epoch):
                boundary_idx = round(c * num_batches / args.chunks_per_epoch) - 1
                boundary_idx = max(0, min(boundary_idx, num_batches - 2))
                chunk_boundary_batches[boundary_idx] = c

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.view(-1, input_size)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            # Store labels and predictions for metrics calculation
            all_labels_train.extend(labels.cpu().numpy())
            all_predictions_train.extend(predicted.cpu().numpy())

            if batch_idx in chunk_boundary_batches:
                chunk_num = chunk_boundary_batches[batch_idx]
                chunk_checkpoint_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}_chunk_{chunk_num}.pth')
                torch.save(model.state_dict(), chunk_checkpoint_path)

        # End timer for the current epoch
        epoch_training_time = time.time() - epoch_start_time
        total_training_time += epoch_training_time
        total_training_co2 += training_co2_tracker.stop()

        if fuzzy_tracker is not None:
            fuzzy_tracker.end_epoch()

        # End energy for the current epoch
        if has_pyrapl:
            measurement = monitor.end_window("epoch")
            total_training_energy += measurement.total_energy

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        train_accuracy = 100 * correct_train / total_train
        train_accuracies.append(train_accuracy)

        # Calculate additional metrics for training data
        train_precision = precision_score(all_labels_train, all_predictions_train, average='macro', zero_division=0)
        train_precisions.append(train_precision)
        train_recall = recall_score(all_labels_train, all_predictions_train, average='macro')
        train_recalls.append(train_recall)
        train_f1 = f1_score(all_labels_train, all_predictions_train, average='macro')
        train_f1s.append(train_f1)

        # Validation loop
        model.eval()
        val_loss = 0
        correct_val = 0
        total_val = 0
        all_labels_val = []
        all_predictions_val = []

        # Calculate the epoch training duration
        epoch_end_time = time.time()

        # Calculate the peak memory allocated in the current epoch
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.max_memory_allocated()
            epoch_memory_allocated.append(memory_allocated)
        else:
            memory_allocated = 0
            epoch_memory_allocated.append(memory_allocated)

        if has_pyrapl:
            epoch_energy = measurement.total_energy
        else:
            epoch_energy = 'N/A'
        print(f'Epoch {epoch + 1}/{args.epochs}, Train Loss: {avg_train_loss:.4f}, 'f'Train Accuracy: {train_accuracy:.2f}%, Energy: {epoch_energy}J')

        # Save the model checkpoint
        checkpoint_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}.pth')
        torch.save(model.state_dict(), checkpoint_path)


        # Store the training information
        training_info['epochs'][epoch] = {
            'train_loss': avg_train_loss,
            'train_accuracy': train_accuracy,
            'train_precision': train_precision,
            'train_recall': train_recall,
            'train_f1': train_f1,
            'energy': f'{epoch_energy}J',
            'train_and_validation_duration': f'{epoch_end_time - epoch_start_time} seconds',
            'epoch_training_duration': f'{epoch_training_time} seconds',
            'max_memory_allocated': f'{memory_allocated / (1024 ** 2):.2f} MB'
        }

        # Early stopping
        if training_info['stopped_at'] is None and epoch > 10:
            early_stopping(avg_train_loss, model)
            if early_stopping.early_stop:
                training_info['stopped_at'] = epoch
                print("Early stopping in epoch: ", epoch)
                # break

    # Calculate the total training energy
    if has_pyrapl:
        py_rapl_training.end()
        measurement = monitor.end_window("training")
    training_info['total_energy'] = f'{total_training_energy} J' if has_pyrapl else 'N/A'
    if has_pyrapl:
        print(f"Entire Training Energy: {total_training_energy} J")
        print(f"Entire Training and Validation Energy: {measurement.total_energy} J")
        # pkg parameters: list of the CPU energy consumption -expressed in micro Joules- (one value for each socket) if None, no CPU energy consumption was recorded
        # dram parameters: list of the RAM energy consumption -expressed in seconds- (one value for each socket) if None, no RAM energy consumption was recorded
        print(f"pyRAPL Training Energy: {py_rapl_training.result if has_pyrapl else 'N/A'} J")

    # Calculate the total training duration
    training_info['training_duration'] = f'{total_training_time} seconds'
    # Calculate the maximum memory allocated during training
    training_info['max_memory_allocated'] = f'{max(epoch_memory_allocated) / (1024 ** 2):.2f} MB'

    if args.pruning_type == 'after':
        # Load the best model before pruning
        best_model_path = os.path.join(target_directory, f'model_epoch_{args.epochs}.pth')
        model.load_state_dict(torch.load(best_model_path))

        # Apply pruning
        model = pmethods.l1_pruning_technique(model, args.sparsity)

        # Save the pruned best model
        checkpoint_path = os.path.join(target_directory, f'post_pruned_model.pth')
        torch.save(model.state_dict(), checkpoint_path)

    # Test loop (after training is complete)
    if args.pruning_type == 'after':
        try:
            print("Loading the post-pruned model")
            cleaned_state_dict = torch.load(os.path.join(target_directory, 'post_pruned_model.pth'), weights_only=True)
        except FileNotFoundError:
            print("Load the 'stopped_at' epoch")
            # cleaned_state_dict = torch.load(os.path.join(target_directory, f'model_epoch_{training_info["stopped_at"]}.pth'))
    else:
        print("Loading the last saved model")
        cleaned_state_dict = torch.load(os.path.join(target_directory, f'model_epoch_{args.epochs}.pth'), weights_only=True)

    # Remove pruning masks
    cleaned_state_dict = pmethods.mlp_mask_remover(cleaned_state_dict)
    # Convert the state_dict to float16 if pruning is applied
    if args.pruning_type != 'none':
        dtype_mapping = {
            'float32': torch.float32,
            'float16': torch.float16,
            'bfloat16': torch.bfloat16,
            'int8': torch.int8,
        }
        cleaned_state_dict = pmethods.convert_state_dict_dtype(cleaned_state_dict, dtype=dtype_mapping[args.dtype])

    # Save a sparse (nonzero-only) version of the model to reduce file size
    sparse_state_dict = {
        k: v.to_sparse() if v.ndim >= 2 else v
        for k, v in cleaned_state_dict.items()
    }
    sparse_path = os.path.join(target_directory, f'model_epoch_{args.epochs}_compressed_sparse.pth')
    torch.save(sparse_state_dict, sparse_path)

    # Load the sparse file for the test phase and densify it back into the model
    # NOTE: weights_only=True cannot load sparse tensors on torch < 2.3, so plain load (file is self-produced)
    test_model = Main96MLP(input_size, output_size).to(args.test_device)
    sparse_state_dict = torch.load(sparse_path)
    dense_state_dict = {
        k: v.to_dense() if v.is_sparse else v
        for k, v in sparse_state_dict.items()
    }
    test_model.load_state_dict(dense_state_dict)
    torch.save(test_model.state_dict(), os.path.join(target_directory, f'model_epoch_{args.epochs}_compressed.pth'))
    if has_pyrapl:
        py_rapl_test = pyRAPL.Measurement('inference')
        evaluation_results = evaluate_model(test_model, test_loader, args.test_device, monitor, input_size, py_rapl_test)
    else:
        evaluation_results = evaluate_model(test_model, test_loader, args.test_device, None, input_size, None)

    print('=====================================')
    print('Test Results:')
    print(f'Test Accuracy: {evaluation_results["test_accuracy"]:.2f}%')
    print(f'Test Precision: {evaluation_results["test_precision"]:.4f}')
    print(f'Test Recall: {evaluation_results["test_recall"]:.4f}')
    print(f'Test F1 Score: {evaluation_results["test_f1"]:.4f}')
    try:
        print(f'Total Inference Time: {evaluation_results["total_inference_time"]:.6f} seconds')
        print(f'Total Inference Energy: {evaluation_results["total_inference_energy"]:.6f} J')
    except:
        print('Total Inference Time: N/A')
        print('Total Inference Energy: N/A')
    print(f'Total Number of Batches: {evaluation_results["num_batches"]}')
    print(f'Average Inference Time per Batch: {evaluation_results["avg_inference_time_per_batch"]:.6f} seconds')
    try:
        print(f'Average Inference Energy per Batch: {evaluation_results["avg_inference_energy_per_batch"]:.6f} J')
    except:
        print('Average Inference Energy per Batch: N/A')
    print(f'Total Training Time: {total_training_time:.6f} seconds')
    print(f'Total Training CO2 Emissions: {total_training_co2}')
    print(f'Total Inference CO2 Emissions: {evaluation_results["total_inference_co2"]}')
    try:
        print(f'pyRAPL Inference Energy: {evaluation_results["pyrapl_energy"]:.6f} J')
    except:
        print('pyRAPL Inference Energy: N/A')
    print(f'FLOPs per Sample: {evaluation_results["flops_per_sample"]:.2e}')
    print(f'Total Samples: {evaluation_results["total_samples"]}')
    print(f'Total FLOPs: {evaluation_results["total_flops"]:.2e}')
    print(f'FLOPs per second: {evaluation_results["flops_per_second"]} FLOPs/s')
    print('=====================================')
    print('Checkpoints saved in:', target_directory)
    print('=====================================')

    # Save the test results to the training_info dictionary
    training_info['test_results'] = {
        'test_accuracy': evaluation_results['test_accuracy'],
        'test_precision': evaluation_results['test_precision'],
        'test_recall': evaluation_results['test_recall'],
        'test_f1': evaluation_results['test_f1'],
        'total_inference_time': evaluation_results['total_inference_time'],
        'total_inference_energy': evaluation_results['total_inference_energy'],
        'num_batches': evaluation_results['num_batches'],
        'avg_inference_time_per_batch': evaluation_results['avg_inference_time_per_batch'],
        'avg_inference_energy_per_batch': evaluation_results['avg_inference_energy_per_batch'],
        'total_training_time': total_training_time,
        'total_training_co2': total_training_co2,
        'total_inference_co2': evaluation_results['total_inference_co2'],
        'pyrapl_energy': evaluation_results['pyrapl_energy'],
        'flops_per_sample': evaluation_results['flops_per_sample'],
        'total_samples': evaluation_results['total_samples'],
        'total_flops': evaluation_results['total_flops'],
        'flops_per_second': evaluation_results['flops_per_second'],
    }

    # Save the training plot metrics
    # generate_metrics_plot(train_losses, val_losses, target_directory, 'training_loss_plot.png', training_info['stopped_at'])
    # generate_metrics_plot(train_accuracies, val_accuracies, target_directory, 'training_accuracy_plot.png', training_info['stopped_at'])
    # generate_metrics_plot(train_precisions, val_precisions, target_directory, 'training_precision_plot.png', training_info['stopped_at'])
    # generate_metrics_plot(train_recalls, val_recalls, target_directory, 'training_recall_plot.png', training_info['stopped_at'])
    # generate_metrics_plot(train_f1s, val_f1s, target_directory, 'training_f1_plot.png', training_info['stopped_at'])

    with open(os.path.join(target_directory, 'model.json'), 'w') as file:
        json.dump(training_info, file, indent=4)


if __name__ == '__main__':
    # Call the main function
    args = parse_args()

    # Add the freeze_support() call for Windows
    freeze_support()

    # Call the main function
    main(args)


