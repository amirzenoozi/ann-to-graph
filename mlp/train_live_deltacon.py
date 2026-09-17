import argparse
import json
import os
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

import mlp.dataset as dataset_utils
import mlp.pruning_methods as pmethods

from datetime import datetime
from mlp.model_384 import Main384MLP

try:
    from codecarbon import EmissionsTracker
    HAS_CODECARBON = True
except Exception:
    HAS_CODECARBON = False

# Fixed seed, managed manually here (not via CLI) -- edit this value directly
# to compare specific seeds across runs. To get a fresh random seed instead,
# replace the line below with: SEED = int(time.time())
SEED = 42
torch.manual_seed(SEED)


def parse_args():
    desc = "Train an MLP while computing DeltaCon graph-similarity live, at sub-epoch (chunk) granularity."
    parser = argparse.ArgumentParser(description=desc)

    # --- Core training options (mirrors the most important flags in mlp/train.py) ---
    parser.add_argument('-E', '--epochs', type=int, default=10, help='Number of epochs to train the model: Default is 10')
    parser.add_argument('-B', '--batch_size', type=int, default=4, help='Batch size for training: Default is 4')
    parser.add_argument('-L', '--learning_rate', type=float, default=0.001, help='Learning rate for the optimizer: Default is 0.001')
    parser.add_argument('-D', '--dataset', type=str, default='breast', choices=['breast', 'mnist', 'dermatology', 'fmnist', 'kmnist', 'letter'], help='What is The Dataset?')
    parser.add_argument('-P', '--pruning_type', type=str, default='before', help='Type of pruning?', choices=['before', 'after', 'drs', 'none', 'erdos', 'l1-erdos'])
    parser.add_argument('-S', '--sparsity', type=float, default=0.5, help='Sparsity level for pruning: Default is 0.5')
    parser.add_argument('-M', '--model_dir', type=pathlib.Path, default='./model_checkpoints', help='Path to the model checkpoints directory: Default is ./model_checkpoints')
    parser.add_argument('-F', '--set_fraction', type=float, default=0.2, help='The Fraction of weight replacement in the SET method: Default is 0.2')
    parser.add_argument('-R', '--random_init', type=bool, default=False, help='Use random initialization for the model weights: Default is False')
    parser.add_argument('-Q', '--samples', type=int, default=0, help='Dataset Total Samples')

    # --- Live DeltaCon options ---
    parser.add_argument('-K', '--chunks_per_epoch', type=int, default=4, help='Split each epoch into this many chunks and emit a live DeltaCon reading at each boundary. Default is 4; use 1 for epoch-level only.')
    parser.add_argument('-W', '--weighted', type=int, default=1, choices=[0, 1], help='Use edge weights (1) or just topology (0) for the live DeltaCon graph. Default is 1 (matches main.py -W).')
    parser.add_argument('--save_checkpoints', type=int, default=0, choices=[0, 1], help='Also save a .pth at every chunk boundary, not just at epoch end. Off by default: the live metric never touches disk.')
    parser.add_argument('--live_log_name', type=str, default=None, help='Filename (written inside the run folder) that DeltaCon/epoch-summary rows are appended to. Defaults to a name derived from the dataset, pruning type, sparsity and timestamp, so multiple experiments in one batch job never collide once their files are copied to a shared folder.')
    parser.add_argument('--calibration_samples', type=int, default=5, help='Number of independently initialized/pruned (untrained) networks used to estimate the DeltaCon floor for this configuration, for Adjusted DeltaCon. Default is 5 (10 pairwise comparisons). Set to 0 to skip calibration (adjusted_* fields will be null).')

    return parser.parse_args()


def get_effective_weight(module, device):
    """
    Returns the module's current dense weight tensor, merging torch.nn.utils.prune's
    weight_orig/weight_mask reparametrization the same way mlp.pruning_methods.mlp_mask_remover
    does for a saved state_dict -- but read directly off the live module, no disk round trip.
    """
    if hasattr(module, 'weight_mask') and hasattr(module, 'weight_orig'):
        weight = module.weight_orig.detach() * module.weight_mask.detach()
    else:
        weight = module.weight.detach()
    return weight.to(device=device, dtype=torch.float64)


def extract_live_adjacency(model, device, weighted=True):
    """
    Builds the full node-to-node adjacency matrix directly from the model's Linear
    layers' live weights via block placement (vectorized slice assignment), instead
    of matrix.py's per-neuron Python double loop. Node ordering/count is fixed for a
    given architecture, so no node-alignment step is needed between two snapshots.
    """
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    weights = [get_effective_weight(m, device) for m in linear_layers]

    layer_sizes = [weights[0].shape[1]] + [w.shape[0] for w in weights]
    total_nodes = sum(layer_sizes)

    adjacency = torch.zeros((total_nodes, total_nodes), dtype=torch.float64, device=device)

    offset = 0
    for w in weights:
        in_size, out_size = w.shape[1], w.shape[0]
        # nn.Linear.weight is (out_features, in_features); adjacency[i, j] is the
        # edge from input-side node i to output-side node j, i.e. w.T.
        block = w.t() if weighted else (w.t() != 0).to(torch.float64)
        adjacency[offset:offset + in_size, offset + in_size:offset + in_size + out_size] = block
        offset += in_size

    return adjacency


def deltacon_similarity(A1, A2):
    """
    Same DeltaCon formula as similarity.py's solve_deltacon (Matusita distance between
    fast-belief-propagation affinity matrices), but as a dense torch computation on
    whatever device A1/A2 already live on, so it never needs to leave the GPU.
    """
    n = A1.shape[0]
    if n == 0:
        return 1.0

    device = A1.device
    I = torch.eye(n, dtype=torch.float64, device=device)

    d1 = A1.sum(dim=1)
    d2 = A2.sum(dim=1)

    max_d = torch.max(d1.max(), d2.max()).item()
    epsilon = 1.0 / (1.0 + max_d)

    M1 = I + (epsilon ** 2) * torch.diag(d1) - epsilon * A1
    M2 = I + (epsilon ** 2) * torch.diag(d2) - epsilon * A2

    S1 = torch.linalg.solve(M1, I)
    S2 = torch.linalg.solve(M2, I)

    S1 = torch.clamp(S1, min=0)
    S2 = torch.clamp(S2, min=0)

    dist = torch.sqrt(torch.sum((torch.sqrt(S1) - torch.sqrt(S2)) ** 2)).item()

    return 1.0 / (1.0 + dist)


def adjusted_deltacon(raw_score, floor):
    """
    Rescales a raw DeltaCon score against this configuration's calibrated
    floor (see calibrate_deltacon_floor), the same chance-correction idea
    behind the Adjusted Rand Index: floor -> 0 (no more structural
    relationship than independently initialized/pruned networks of this
    same architecture would show), 1 -> 1 (identical), unchanged in between.
    Returns None if there's no usable headroom to normalize against (floor
    at or above 1, or no floor available).
    """
    if floor is None or (1.0 - floor) < 1e-9:
        return None
    return (raw_score - floor) / (1.0 - floor)


def apply_initial_pruning(model, pruning_type, sparsity):
    """One-shot pruning/init applied before training starts (shared by the
    real model and by calibrate_deltacon_floor's untrained candidates, so
    both go through the exact same setup)."""
    if pruning_type == 'before':
        model = pmethods.l1_pruning_technique(model, sparsity)
    elif pruning_type == 'drs':
        model = pmethods.random_pruning_technique(model, sparsity)
    elif pruning_type == 'l1-erdos':
        model = pmethods.l1_pruning_technique(model, sparsity)
    elif pruning_type == 'erdos':
        model = pmethods.erdos_renyi_initiate_model(model, sparsity)
    return model


def calibrate_deltacon_floor(args, input_size, output_size, device, weighted):
    """
    Estimates the DeltaCon floor for this run's exact configuration
    (architecture, pruning type, sparsity): the average DeltaCon similarity
    between independently initialized-and-pruned networks that share this
    configuration but never see any training data -- i.e. how different two
    networks with this same skeleton can look from random chance alone.

    Draws args.calibration_samples candidates back to back off whatever the
    ambient RNG state is (each one naturally different, since building a
    model consumes random state), computes every pairwise raw DeltaCon score
    between them, and returns (mean_floor, all_pairwise_scores). Returns
    (None, []) if calibration_samples < 2 (nothing to pair up).
    """
    num_samples = args.calibration_samples
    if num_samples < 2:
        return None, []

    snapshots = []
    for i in range(num_samples):
        candidate = Main384MLP(input_size, output_size, args.random_init).to(device)
        candidate = apply_initial_pruning(candidate, args.pruning_type, args.sparsity)
        snapshots.append(extract_live_adjacency(candidate, device, weighted))

    scores = []
    for i in range(len(snapshots)):
        for j in range(i + 1, len(snapshots)):
            scores.append(deltacon_similarity(snapshots[i], snapshots[j]))

    floor = sum(scores) / len(scores)
    return floor, scores


def save_compressed_checkpoint(model, path):
    """
    Saves a merged + sparse checkpoint instead of a raw model.state_dict().
    When pruning is active, a raw state_dict carries both weight_orig and
    weight_mask (two full-size dense tensors) with the pruning effect not yet
    applied -- this merges them into a single dense weight
    (mlp.pruning_methods.mlp_mask_remover), then converts every 2D+ tensor to
    sparse COO, the same compression mlp/train.py applies once at the very
    end of training, just applied to every checkpoint this script writes.
    main.py already densifies sparse tensors before loading, so these load
    the same way any other checkpoint does.
    """
    cleaned_state_dict = pmethods.mlp_mask_remover(model.state_dict(), print_log=False)
    sparse_state_dict = {
        k: v.to_sparse() if v.ndim >= 2 else v
        for k, v in cleaned_state_dict.items()
    }
    torch.save(sparse_state_dict, path)


def evaluate_test_set(model, test_loader, device, input_size, criterion):
    """
    One pass over the held-out test set: average loss and accuracy. Meant to
    be called once per epoch (not per chunk) -- cheap enough at that rate,
    and it's the only way to actually see whether a run is generalizing or
    overfitting, which train-only metrics can't tell you.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.view(-1, input_size)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def append_jsonl(path, row):
    """Appends one JSON line and flushes immediately so the file can be tailed live."""
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')
        f.flush()
        os.fsync(f.fileno())


def compute_chunk_boundaries(num_batches, chunks_per_epoch):
    """
    Maps the batch index that concludes each chunk to its chunk number (1..chunks_per_epoch).
    The last batch of the epoch always closes the final chunk, so every epoch emits a reading
    even if chunks_per_epoch doesn't evenly divide num_batches.
    """
    boundaries = {}
    if chunks_per_epoch > 1 and num_batches > 1:
        for c in range(1, chunks_per_epoch):
            boundary_idx = round(c * num_batches / chunks_per_epoch) - 1
            boundary_idx = max(0, min(boundary_idx, num_batches - 2))
            boundaries[boundary_idx] = c
    boundaries[num_batches - 1] = chunks_per_epoch
    return boundaries


def main(args):
    sys.stdout.reconfigure(line_buffering=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_loader, test_loader, _ = dataset_utils.uci_dataset_loader(args.dataset, args.batch_size, train_subset_size=None if (args.samples == 0) else args.samples)
    input_size, output_size = dataset_utils.return_dataset_shape(args.dataset)

    weighted = bool(args.weighted)

    # Calibrate the DeltaCon floor for this exact configuration using disposable,
    # untrained candidates, drawn before the actual model is built.
    print(f'Calibrating DeltaCon floor from {args.calibration_samples} untrained candidate(s)...')
    deltacon_floor, calibration_scores = calibrate_deltacon_floor(args, input_size, output_size, device, weighted)
    if deltacon_floor is not None:
        print(f'DeltaCon floor: {deltacon_floor:.4f} (from {len(calibration_scores)} pairwise comparisons)')
    else:
        print('Skipping calibration (--calibration_samples < 2) -- adjusted_* fields will be null.')

    model = Main384MLP(input_size, output_size, args.random_init).to(device)
    model = apply_initial_pruning(model, args.pruning_type, args.sparsity)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    checkpoint_dir = args.model_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    pruning_names = {
        'before': 'PreTraining',
        'none': 'None',
        'drs': 'DRS',
        'erdos': 'ErdosRenyi',
        'after': 'PostTraining',
        'l1-erdos': 'L1WithSET',
    }
    current_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    target_folder_name = f'Dataset-UCI-{args.dataset}__Sparsity-{int(args.sparsity * 100)}%__Pruning-{pruning_names[args.pruning_type]}__LiveDeltaCon__{current_date}'
    target_directory = os.path.join(checkpoint_dir, target_folder_name)
    os.makedirs(target_directory, exist_ok=True)

    if args.live_log_name is not None:
        live_log_name = args.live_log_name
    else:
        live_log_name = f'deltacon_live__{args.dataset}__{pruning_names[args.pruning_type]}__Sparsity-{int(args.sparsity * 100)}__{current_date}.jsonl'
    live_log_path = os.path.join(target_directory, live_log_name)
    print(f'Live DeltaCon readings will be appended to: {live_log_path}')

    append_jsonl(live_log_path, {
        'type': 'calibration',
        'deltacon_floor': round(deltacon_floor, 6) if deltacon_floor is not None else None,
        'calibration_samples': args.calibration_samples,
        'calibration_pairwise_scores': [round(s, 6) for s in calibration_scores],
        'timestamp': datetime.now().isoformat(timespec='seconds'),
    })

    training_start_time = time.time()
    global_batch_counter = 0

    co2_tracker = EmissionsTracker(save_to_file=False, allow_multiple_runs=True) if HAS_CODECARBON else None
    if not HAS_CODECARBON:
        print('codecarbon not installed -- training_co2_kg will be logged as null.')

    # Baseline snapshot: the model as initialized/pruned, before any training.
    prev_chunk_snapshot = extract_live_adjacency(model, device, weighted)

    for epoch in range(args.epochs):
        model.train()

        if co2_tracker is not None:
            co2_tracker.start()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        if ['drs', 'erdos', 'l1-erdos'].count(args.pruning_type) > 0:
            model = pmethods.modify_weights_with_set(model, args.set_fraction)

        # Baseline for "drift since this epoch started" -- captured after this
        # epoch's own rewiring step, before any of its batches are trained.
        epoch_start_snapshot = extract_live_adjacency(model, device, weighted)

        total_loss = 0
        correct_train = 0
        total_train = 0

        num_batches = len(train_loader)
        chunk_boundary_batches = compute_chunk_boundaries(num_batches, args.chunks_per_epoch)

        epoch_start_time = time.time()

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

            global_batch_counter += 1

            if batch_idx in chunk_boundary_batches:
                chunk_num = chunk_boundary_batches[batch_idx]
                current_snapshot = extract_live_adjacency(model, device, weighted)

                deltacon_vs_prev_chunk = deltacon_similarity(prev_chunk_snapshot, current_snapshot)
                deltacon_vs_epoch_start = deltacon_similarity(epoch_start_snapshot, current_snapshot)

                adjusted_vs_prev_chunk = adjusted_deltacon(deltacon_vs_prev_chunk, deltacon_floor)
                adjusted_vs_epoch_start = adjusted_deltacon(deltacon_vs_epoch_start, deltacon_floor)

                row = {
                    'type': 'chunk',
                    'epoch': epoch + 1,
                    'chunk': chunk_num,
                    'chunks_per_epoch': args.chunks_per_epoch,
                    'batch_index': batch_idx,
                    'global_batch': global_batch_counter,
                    'deltacon_vs_prev_chunk': round(deltacon_vs_prev_chunk, 6),
                    'deltacon_vs_epoch_start': round(deltacon_vs_epoch_start, 6),
                    'deltacon_vs_prev_chunk_adjusted': round(adjusted_vs_prev_chunk, 6) if adjusted_vs_prev_chunk is not None else None,
                    'deltacon_vs_epoch_start_adjusted': round(adjusted_vs_epoch_start, 6) if adjusted_vs_epoch_start is not None else None,
                    'deltacon_floor': round(deltacon_floor, 6) if deltacon_floor is not None else None,
                    'train_loss_running_avg': round(total_loss / (batch_idx + 1), 6),
                    'elapsed_seconds': round(time.time() - training_start_time, 3),
                    'timestamp': datetime.now().isoformat(timespec='seconds'),
                }
                append_jsonl(live_log_path, row)

                def _fmt_adjusted(value):
                    return f'{value:.4f}' if value is not None else 'n/a'

                print(
                    f"[Epoch {row['epoch']}/{args.epochs} | Chunk {chunk_num}/{args.chunks_per_epoch}] "
                    f"DeltaCon vs prev chunk: {row['deltacon_vs_prev_chunk']:.4f} (adj: {_fmt_adjusted(row['deltacon_vs_prev_chunk_adjusted'])}) | "
                    f"vs epoch start: {row['deltacon_vs_epoch_start']:.4f} (adj: {_fmt_adjusted(row['deltacon_vs_epoch_start_adjusted'])})",
                    flush=True,
                )

                prev_chunk_snapshot = current_snapshot

                if args.save_checkpoints:
                    chunk_ckpt_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}_chunk_{chunk_num}.pth')
                    save_compressed_checkpoint(model, chunk_ckpt_path)

        epoch_training_time = time.time() - epoch_start_time
        avg_train_loss = total_loss / num_batches
        train_accuracy = 100 * correct_train / total_train

        test_loss, test_accuracy = evaluate_test_set(model, test_loader, device, input_size, criterion)
        model.train()

        epoch_co2_kg = co2_tracker.stop() if co2_tracker is not None else None
        peak_memory_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else None

        print(
            f'Epoch {epoch + 1}/{args.epochs}, Train Loss: {avg_train_loss:.4f}, Train Accuracy: {train_accuracy:.2f}%, '
            f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%, Duration: {epoch_training_time:.2f}s',
            flush=True,
        )

        epoch_summary_row = {
            'type': 'epoch_summary',
            'epoch': epoch + 1,
            'train_loss': round(avg_train_loss, 6),
            'train_accuracy': round(train_accuracy, 4),
            'test_loss': round(test_loss, 6),
            'test_accuracy': round(test_accuracy, 4),
            'epoch_duration_seconds': round(epoch_training_time, 3),
            'peak_memory_mb': peak_memory_mb,
            'training_co2_kg': round(epoch_co2_kg, 8) if epoch_co2_kg is not None else None,
            'elapsed_seconds': round(time.time() - training_start_time, 3),
            'timestamp': datetime.now().isoformat(timespec='seconds'),
        }
        append_jsonl(live_log_path, epoch_summary_row)

        checkpoint_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}.pth')
        save_compressed_checkpoint(model, checkpoint_path)

    print('=====================================')
    print('Training complete.')
    print('Checkpoints saved in:', target_directory)
    print('Live DeltaCon log:', live_log_path)
    print('=====================================')


if __name__ == '__main__':
    args = parse_args()
    main(args)
