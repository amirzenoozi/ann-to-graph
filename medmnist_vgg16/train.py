import argparse
import os
import pathlib
import torch
import json
import time
import timm
import medmnist

import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.nn.utils.prune as tprune

from timm.optim import AdamW
from timm.scheduler import CosineLRScheduler
from medmnist import INFO
from datetime import datetime
from zeus.monitor import ZeusMonitor
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torch.multiprocessing import freeze_support
from erdos_renyi_pruning import ErdosRenyiPruningMethod
from early_stopping import EarlyStopping

# Set random seed for reproducibility
torch.manual_seed(42)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def parse_args():
    desc = "Train a model to classify images of dogs and cats"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-E', '--epochs', type=int, default=10, help='Number of epochs to train the model: Default is 10')
    parser.add_argument('-B', '--batch_size', type=int, default=64, help='Batch size for training: Default is 64')
    parser.add_argument('-L', '--learning_rate', type=float, default=0.0001, help='Learning rate for the optimizer: Default is 0.001')
    parser.add_argument('-D', '--data_dir', type=pathlib.Path, default='./dataset', help='Path to the dataset directory: Default is ./dataset')
    parser.add_argument('-P', '--pruning_type', type=str, default='before', help='Type of pruning?', choices=['before', 'after', 'manual', 'none', 'erdos'])
    parser.add_argument('-S', '--sparsity', type=float, default=0.5, help='Sparsity level for pruning: Default is 0.5')
    parser.add_argument('-K', '--dataset', type=str, default='bloodmnist', help='Choose DataSet Name From MedMNIST Dataset', choices=['bloodmnist', 'breastmnist', 'chestmnist', 'dermamnist', 'octmnist', 'organamnist', 'organcmnist', 'organsmnist', 'pathmnist', 'pneumoniamnist', 'retinamnist', 'tissuemnist'])
    parser.add_argument('-M', '--model_dir', type=pathlib.Path, default='./model_checkpoints', help='Path to the model checkpoints directory: Default is ./model_checkpoints')
    parser.add_argument('-A', '--arch', type=str, default='vgg16', help='Model architecture used for training: Default is vgg16')
    parser.add_argument('-T', '--layer_type', type=str, default='conv', help='Type of layer to prune', choices=['fc', 'both'])

    return parser.parse_args()


def modify_weights_mocanu(model, prune_percentage=0.2, layer_type='fc'):
    with torch.no_grad():
        for name, module in model.named_modules():
            if not name.startswith('features.') and isinstance(module, nn.Linear):
                if hasattr(module, 'weight_mask') and hasattr(module, 'weight_orig'):
                    # Access weight_mask and weight_orig
                    weight_mask = module.weight_mask
                    weight_orig = module.weight_orig
                    weights = module.weight

                    # Get the device of the weight tensor
                    device = weights.device

                    dims = tuple(range(1, weight_mask.dim()))
                    not_pruned_indices = (weight_mask.sum(dim=dims) > 0).nonzero(as_tuple=True)
                    not_pruned_indices = not_pruned_indices[0]

                    # Gather weights that are not pruned
                    not_pruned_weights = weight_orig[not_pruned_indices]

                    num_to_prune = int(not_pruned_weights.numel() * prune_percentage)
                    positive_num = num_to_prune // 2
                    negative_num = num_to_prune - positive_num

                    if num_to_prune > 0:
                        positive_weights = not_pruned_weights[not_pruned_weights > 0]
                        if positive_weights.numel() > 0:
                            positive_num = min(positive_num, positive_weights.numel())
                            pos_indices = (not_pruned_weights > 0).nonzero(as_tuple=True)[0].to(device)
                            smallest_pos_indices = pos_indices[torch.topk(positive_weights, positive_num, largest=False).indices].to(device)
                        else:
                            smallest_pos_indices = torch.tensor([], dtype=torch.long, device=device)

                        negative_weights = not_pruned_weights[not_pruned_weights < 0]
                        if negative_weights.numel() > 0:
                            negative_num = min(negative_num, negative_weights.numel())
                            neg_indices = (not_pruned_weights < 0).nonzero(as_tuple=True)[0].to(device)
                            largest_neg_indices = neg_indices[torch.topk(negative_weights, negative_num, largest=True).indices].to(device)
                        else:
                            largest_neg_indices = torch.tensor([], dtype=torch.long, device=device)

                    random_positive_weights = torch.randn(positive_num, device=weights.device)
                    random_negative_weights = -torch.randn(negative_num, device=weights.device)

                    prune_indices = torch.cat((smallest_pos_indices, largest_neg_indices))
                    random_weights = torch.cat((random_positive_weights, random_negative_weights))

                    if prune_indices.numel() > 0:
                        row_indices = not_pruned_indices[prune_indices]
                        zeros_shape = (prune_indices.numel(),) + weight_mask.shape[1:]
                        zeros_tensor = torch.zeros(zeros_shape, dtype=weight_mask.dtype, device=device)

                        # Remove the smallest weights that we found
                        weight_mask.index_put_((row_indices,), zeros_tensor)

                    # Generate new connections
                    zero_mask_indices = (weight_mask == 0).nonzero(as_tuple=True)
                    if len(zero_mask_indices[0]) >= num_to_prune:
                        random_zero_indices = torch.randperm(len(zero_mask_indices[0]))[:num_to_prune]
                        selected_zero_mask_indices = (zero_mask_indices[0][random_zero_indices], zero_mask_indices[1][random_zero_indices])
                        weight_mask.index_put_(selected_zero_mask_indices, torch.ones(num_to_prune, dtype=weight_mask.dtype, device=weights.device))


                    # if name == 'fc3':
                    #     print(positive_num, negative_num)
                    #     print(positive_weights)
                    #     print(negative_weights)
                    #     print(weight_orig)
                    #     print(row_indices, col_indices)

            if name.startswith('features.') and isinstance(module, nn.Conv2d) and layer_type == 'both':
                if hasattr(module, 'weight_mask') and hasattr(module, 'weight_orig'):
                    weight_mask = module.weight_mask
                    weight_orig = module.weight_orig
                    weights = module.weight

                    # Get the device of the weight tensor
                    local_device = weights.device

                    # Count the number of filters that are pruned and remaining
                    # num_pruned_filters = ((weight_mask.sum(dim=(1, 2, 3)) == 0).sum()).item()
                    # num_remaining_filters = ((weight_mask.sum(dim=(1, 2, 3)) > 0).sum()).item()
                    # print(f'Number of pruned filters: {num_pruned_filters}, Number of remaining filters: {num_remaining_filters}')

                    filter_sums = weight_orig.view(weight_orig.size(0), -1).abs().sum(dim=1)
                    mask_sums = (weight_mask.view(weight_mask.size(0), -1).sum(dim=1) > 0).int()

                    not_pruned_indices = (mask_sums == 1).nonzero(as_tuple=True)[0]
                    not_pruned_weights = filter_sums[not_pruned_indices]

                    num_to_prune = int(not_pruned_weights.numel() * 0.2)
                    if num_to_prune > 0:
                        # Use absolute values to find the smallest elements
                        abs_weights = torch.abs(not_pruned_weights)
                        smallest_indices = torch.topk(abs_weights, k=num_to_prune, largest=False).indices

                        # Get the original indices corresponding to the smallest weights
                        prune_indices = not_pruned_indices[smallest_indices]

                        # Check if the indices are valid before updating mask sums
                        if prune_indices.numel() > 0:
                            mask_sums.index_put_((prune_indices,), torch.zeros(prune_indices.size(0), dtype=mask_sums.dtype, device=local_device))

                    # print("Updated mask sums:", mask_sums.sum().item())

                    zero_mask_indices = (mask_sums == 0).nonzero(as_tuple=True)
                    actual_changed_elements = prune_indices.numel() if prune_indices.numel() > 0 else 0
                    # print(f"Number of elements that changed: {actual_changed_elements}")

                    if len(zero_mask_indices[0]) >= actual_changed_elements:
                        random_zero_indices = torch.randperm(len(zero_mask_indices[0]))[:actual_changed_elements]
                        mask_sums.index_put_((zero_mask_indices[0][random_zero_indices],), torch.ones(random_zero_indices.size(0), dtype=mask_sums.dtype, device=local_device))

                    # Create the new weight mask based on mask_sums
                    new_weight_mask = (mask_sums == 1).float()
                    weight_mask[:] = new_weight_mask.view(-1, 1, 1, 1)

def apply_pruning(model, amount, layer_type='fc'):
    for name, module in model.named_modules():
        # Prune fully connected layers (nn.Linear)
        if not name.startswith('features.') and isinstance(module, nn.Linear):
            tprune.l1_unstructured(module, name='weight', amount=amount)

        # Prune convolutional layers (nn.Conv2d)
        if name.startswith('features.') and isinstance(module, nn.Conv2d) and layer_type == 'both':
            # Ensure weights are on the same device as the model
            # device = module.weight.device
            #
            # # Get the weight tensor and convert it to a NumPy array
            # weight = module.weight.data.to(device)
            #
            # # Calculate the L1 norm of each filter
            # filter_l1_norms = torch.sum(torch.abs(weight), axis=(1, 2, 3))
            #
            # # Determine the number of filters to prune (20% of total filters)
            # num_filters = weight.shape[0]
            # num_filters_to_prune = int(amount * num_filters)
            #
            # # Identify the filters with the smallest L1 norms
            # filters_to_prune = torch.argsort(filter_l1_norms)[:num_filters_to_prune]
            #
            # # Create a mask with ones and set the identified filters to zero
            # weight_mask = torch.ones_like(weight, device=device)
            # for filter_idx in filters_to_prune:
            #     weight_mask[filter_idx, :, :, :] = 0.0
            #
            # # Convert the mask and original weights back to PyTorch tensors
            # weight_mask_tensor = weight_mask.to(device)
            # weight_orig_tensor = weight.to(device)
            #
            # # Register the mask and original weights in the module
            # module.register_buffer('weight_mask', weight_mask_tensor)
            # module.register_parameter('weight_orig', nn.Parameter(weight_orig_tensor))
            #
            # # Apply the mask to the original weights
            # module.weight.data = module.weight_orig * module.weight_mask

            # Apply the mask to the bias if it exists
            tprune.ln_structured(module, name='weight', amount=0.2, n=1, dim=0)


def erdos_renyi_pruning(model, amount, layer_type='fc'):
    """
    Apply Erdos-Renyi based pruning to a tensor in a module.

    Args:
        module (nn.Module): The module containing the tensor to prune.
        p (float): The target sparsity level, a probability of pruning a given connection.
    """
    name = 'weight'
    with torch.no_grad():
        for layer_name, module in model.named_modules():
            # Apply Erdos-Renyi pruning for Linear layers
            if isinstance(module, nn.Linear):
                ErdosRenyiPruningMethod.apply(module, name=name, p=amount)
                # Make sure the `weight` attribute exists after pruning
                setattr(module, name, module._parameters[name + '_orig'] * module._buffers[name + '_mask'])

            # Apply Erdos-Renyi pruning for Conv2D layers
            if isinstance(module, nn.Conv2d) and layer_type == 'both':
                ErdosRenyiPruningMethod.apply(module, name=name, p=amount)
                # Make sure the `weight` attribute exists after pruning
                setattr(module, name, module._parameters[name + '_orig'] * module._buffers[name + '_mask'])
    return module


def apply_random_pruning(model, amount, layer_type='fc'):
    # Apply Erdős–Rényi random graph initialization
    for name, module in model.named_modules():
        if not name.startswith('features.') and isinstance(module, nn.Linear):
            tprune.random_unstructured(module, name='weight', amount=amount)

        if name.startswith('features.') and isinstance(module, nn.Conv2d) and layer_type == 'both':
            # Ensure weights are on the same device as the model
            # device = module.weight.device
            #
            # # Get the weight tensor and ensure it is on the correct device
            # weight = module.weight.data.to(device)
            #
            # # Determine the number of weights (unstructured) to prune
            # num_weights = weight.numel()  # Total number of weights in the Conv2D layer
            # num_weights_to_prune = int(amount * num_weights)
            #
            # # Create weight_mask and weight_orig if they don't exist
            # if not hasattr(module, 'weight_mask') or not hasattr(module, 'weight_orig'):
            #     # Store the original weights and create a mask
            #     weight_orig_tensor = module.weight.data.clone().to(device)
            #     weight_mask_tensor = torch.ones_like(weight_orig_tensor, device=device)
            #
            #     # Register them in the module
            #     module.register_parameter('weight_orig', nn.Parameter(weight_orig_tensor))
            #     module.register_buffer('weight_mask', weight_mask_tensor)

            # Use the original weights and mask for pruning
            # weight_orig = module.weight_orig
            # weight_mask = module.weight_mask
            #
            # # Flatten the weights to randomly select weights for pruning
            # flat_weight_mask = weight_mask.view(-1)
            #
            # # Randomly select indices to prune from the entire weight tensor
            # prune_indices = torch.randperm(flat_weight_mask.numel(), device=device)[:num_weights_to_prune]
            #
            # # Set selected indices in the mask to zero (prune these weights)
            # flat_weight_mask[prune_indices] = 0.0
            #
            # # Reshape the mask back to the original shape
            # weight_mask = flat_weight_mask.view_as(weight_orig)
            #
            # # Apply the mask to the original weights
            # module.weight.data = weight_orig * weight_mask

            tprune.random_unstructured(module, name='weight', amount=0.2)


def remove_pruning(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            tprune.remove(module, 'weight')


def clean_state_dict(state_dict):
    new_state_dict = {}
    for key in state_dict:
        # Replace 'weight_orig' with 'weight'
        if 'weight_orig' in key:
            new_key = key.replace('weight_orig', 'weight')
            new_state_dict[new_key] = state_dict[key]
        # Skip 'weight_mask' keys
        elif 'weight_mask' not in key:
            new_state_dict[key] = state_dict[key]
    return new_state_dict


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


def count_nonzero_weights(model):
    total_params = 0
    nonzero_params = 0
    for name, param in model.named_parameters():
        if 'weight' in name:
            total_params += param.numel()
            nonzero_params += param.nonzero().size(0)
    return nonzero_params, total_params


def find_smallest_filter(conv_layer):
    """
    Find the index of the filter with the smallest L1 norm in a Conv2D layer.

    Args:
        conv_layer (nn.Conv2d): The Conv2D layer to inspect.

    Returns:
        int: The index of the filter with the smallest weight.
    """
    # Access the weights of the Conv2D layer
    weights = conv_layer.weight.data  # Shape: [out_channels, in_channels, kernel_height, kernel_width]

    # Compute the L1 norm of each filter (sum of absolute values)
    filter_norms = weights.view(weights.size(0), -1).abs().sum(dim=1)  # Shape: [num_filters]

    # Find the index of the filter with the smallest L1 norm
    smallest_filter_index = torch.argmin(filter_norms).item()  # Get the index as a Python integer

    return smallest_filter_index


def find_largest_filter(conv_layer):
    """
    Find the index of the filter with the largest L1 norm in a Conv2D layer.

    Args:
        conv_layer (nn.Conv2d): The Conv2D layer to inspect.

    Returns:
        int: The index of the filter with the largest weight.
    """
    # Access the weights of the Conv2D layer
    weights = conv_layer.weight.data  # Shape: [out_channels, in_channels, kernel_height, kernel_width]

    # Compute the L1 norm of each filter (sum of absolute values)
    filter_norms = weights.view(weights.size(0), -1).abs().sum(dim=1)  # Shape: [num_filters]

    # Find the index of the filter with the largest L1 norm
    largest_filter_index = torch.argmax(filter_norms).item()  # Get the index as a Python integer

    return largest_filter_index


def main(args):
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Extract the dataset and its metadata
    info = INFO[args.dataset]
    task, in_channel, num_classes = info['task'], info['n_channels'], len(info['label'])
    DataClass = getattr(medmnist, info['python_class'])

    total_padding = max(0, 224 - 28)
    padding_left, padding_top = total_padding // 2, total_padding // 2
    padding_right, padding_bottom = total_padding - padding_left, total_padding - padding_top

    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.Pad((padding_left, padding_top, padding_right, padding_bottom), fill=0, padding_mode='constant')
    ])

    # Create the datasets
    train_dataset = DataClass(split='train', transform=data_transform, download=False, as_rgb=True, size=28, root=args.data_dir)
    val_dataset = DataClass(split='val', transform=data_transform, download=False, as_rgb=True, size=28, root=args.data_dir)
    test_dataset = DataClass(split='test', transform=data_transform, download=False, as_rgb=True, size=28, root=args.data_dir)

    # Create the dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Initialize the model, loss function, and optimizer
    # model = models.vgg16(pretrained=True)
    # model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(info['label']))
    model = timm.create_model(args.arch, pretrained=True, num_classes=len(info['label']))
    model = model.to(device)
    if device != torch.device('cpu'):
        monitor = ZeusMonitor(gpu_indices=[0])

    if args.pruning_type == 'before':
        apply_pruning(model, args.sparsity, args.layer_type)
    elif args.pruning_type == 'manual':
        apply_random_pruning(model, args.sparsity, args.layer_type)
    elif args.pruning_type == 'erdos':
        erdos_renyi_pruning(model, args.sparsity, args.layer_type)


    # print("Debugging the model")
    # with torch.no_grad():
    #     for name, module in model.named_modules():
    #         if name.startswith('features.19') and isinstance(module, nn.Conv2d) and args.layer_type == 'both':
    #             if hasattr(module, 'weight_mask') and hasattr(module, 'weight_orig'):
    #                 weight_mask = module.weight_mask
    #                 weight_orig = module.weight_orig
    #                 weights = module.weight
    #
    #                 # Count the number of filters that are pruned and remaining
    #                 num_pruned_filters = ((weight_mask.sum(dim=(1, 2, 3)) == 0).sum()).item()
    #                 num_remaining_filters = ((weight_mask.sum(dim=(1, 2, 3)) > 0).sum()).item()
    #                 print(f'Number of pruned filters: {num_pruned_filters}, Number of remaining filters: {num_remaining_filters}')
    #
    #                 filter_sums = weight_orig.view(weight_orig.size(0), -1).sum(dim=1)
    #                 mask_sums = (weight_mask.view(weight_mask.size(0), -1).sum(dim=1) > 0).int()
    #
    #                 not_pruned_indices = (mask_sums == 1).nonzero(as_tuple=True)[0]
    #                 not_pruned_weights = filter_sums[not_pruned_indices]
    #
    #                 num_to_prune = int(not_pruned_weights.numel() * 0.2)
    #                 if num_to_prune > 0:
    #                     # Use absolute values to find the smallest elements
    #                     abs_weights = torch.abs(not_pruned_weights)
    #                     smallest_indices = torch.topk(abs_weights, k=num_to_prune, largest=False).indices
    #
    #                     # Get the original indices corresponding to the smallest weights
    #                     prune_indices = not_pruned_indices[smallest_indices]
    #
    #                     # Check if the indices are valid before updating mask sums
    #                     if prune_indices.numel() > 0:
    #                         mask_sums.index_put_((prune_indices,), torch.zeros(prune_indices.size(0), dtype=mask_sums.dtype, device=device))
    #
    #                 # print("Updated mask sums:", mask_sums.sum().item())
    #
    #                 zero_mask_indices = (mask_sums == 0).nonzero(as_tuple=True)
    #                 actual_changed_elements = prune_indices.numel() if prune_indices.numel() > 0 else 0
    #                 # print(f"Number of elements that changed: {actual_changed_elements}")
    #
    #                 if len(zero_mask_indices[0]) >= actual_changed_elements:
    #                     random_zero_indices = torch.randperm(len(zero_mask_indices[0]))[:actual_changed_elements]
    #                     mask_sums.index_put_((zero_mask_indices[0][random_zero_indices],), torch.ones(random_zero_indices.size(0), dtype=mask_sums.dtype, device=device))
    #
    #                 # Create the new weight mask based on mask_sums
    #                 new_weight_mask = (mask_sums == 1).float()
    #                 weight_mask[:] = new_weight_mask.view(-1, 1, 1, 1)

                    # Recount pruned filters after adjustments
                    # num_pruned_filters = ((weight_mask.sum(dim=(1, 2, 3)) == 0).sum()).item()
                    # print(f'Number of pruned filters after adjustments: {num_pruned_filters}')

                    # print(weight_mask[50])
                    # print(weight_mask[-1])
                    # # print(weight_orig[50])
                    #
                    # print(torch.abs(weight_orig)[50].sum())
                    # print(torch.abs(weight_orig)[-1].sum())
                    # print(weight_orig[496].sum())
                    # print(find_smallest_filter(module))
                    # print(find_largest_filter(module))



    #                 # Count the number of filters that are pruned and remaining
    #                 num_pruned_filters = ((weight_mask.sum(dim=(1, 2, 3)) == 0).sum()).item()  # Count of filters with value 0
    #                 num_remaining_filters = ((weight_mask.sum(dim=(1, 2, 3)) == (3 * 3 * 512)).sum()).item()  # Count of filters with value 1
    #                 print(f'Number of pruned filters: {num_pruned_filters}, Number of remaining filters: {num_remaining_filters}')
    #
    #                 # print(torch.abs(weight_orig)[-1])
    # return False



    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = CosineLRScheduler(optimizer, t_initial=args.epochs, cycle_limit=1, t_in_epochs=True)

    if task == "multi-label, binary-class":
        criterion = nn.BCEWithLogitsLoss().to(device)
        prediction = nn.Sigmoid()
    else:
        criterion = nn.CrossEntropyLoss().to(device)
        prediction = nn.Softmax(dim=1)

    # Directory to save model checkpoints
    checkpoint_dir = args.model_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    pruning_names = {
        'before': 'PreTraining',
        'none': 'None',
        'manual': 'SetMethod',
        'erdos': 'ErdosRenyi',
        'after': 'PostTraining',
    }
    current_date = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    target_folder_name = f'Dataset-{args.dataset}__Model-{args.arch}__Sparsity-{int(args.sparsity * 100)}__Pruning-{pruning_names[args.pruning_type]}__{current_date}'
    target_directory = os.path.join(checkpoint_dir, target_folder_name)

    # Training information
    training_info = {
        'model_architecture': args.arch,
        'total_epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'pruning_type': args.pruning_type,
        'final_sparsity': args.sparsity,
        'total_energy': '',
        'dataset': 'MNIST',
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
    if device != torch.device('cpu'):
        monitor.begin_window("training")

    for epoch in range(args.epochs):
        if device != torch.device('cpu'):
            monitor.begin_window("epoch")

        torch.cuda.reset_peak_memory_stats()
        epoch_start_time = time.time()
        model.train()

        # Calculate current sparsity level based on schedule
        if args.pruning_type == 'manual' or args.pruning_type == 'erdos':
            modify_weights_mocanu(model, 0.2, args.layer_type)

        total_loss = 0
        correct_train = 0
        total_train = 0
        all_labels_train = []
        all_predictions_train = []

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            if task == 'multi-label, binary-class':
                labels = labels.to(torch.float32).to(device)
            else:
                labels = torch.squeeze(labels, 1).long().to(device)

            # Run the forward pass
            outputs = model(inputs)

            # Apply sigmoid for multi-label binary-class tasks
            if task == 'multi-label, binary-class':
                outputs = torch.sigmoid(outputs)

            # Compute the loss and perform backpropagation
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            loss.backward()

            # Update the weights
            optimizer.step()
            optimizer.zero_grad()

            if task == 'multi-label, binary-class':
                # Threshold outputs to get binary predictions (1 if >= 0.5, else 0)
                predicted = (outputs >= 0.5).float()

                # Calculate accuracy by comparing predictions to labels
                total_train += labels.numel()  # Count all elements
                correct_train += (predicted == labels).sum().item()
            else:
                _, predicted = torch.max(outputs.data, 1)
                total_train += labels.size(0)
                correct_train += (predicted == labels).sum().item()

            # Store labels and predictions for metrics calculation
            all_labels_train.extend(labels.cpu().numpy())
            all_predictions_train.extend(predicted.cpu().numpy())

        # End timer for the current epoch
        epoch_training_time = time.time() - epoch_start_time
        total_training_time += epoch_training_time

        # End energy for the current epoch
        if device != torch.device('cpu'):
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

        # Update the learning rate
        scheduler.step(epoch=epoch)

        # Validation loop
        model.eval()
        val_loss = 0
        correct_val = 0
        total_val = 0
        all_labels_val = []
        all_predictions_val = []

        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            if task == 'multi-label, binary-class':
                labels = labels.to(torch.float32).to(device)
            else:
                labels = torch.squeeze(labels, 1).long().to(device)

            # Run the forward pass
            outputs = model(inputs)

            # Apply sigmoid for multi-label binary-class tasks
            if task == 'multi-label, binary-class':
                outputs = torch.sigmoid(outputs)

            # Compute the loss and perform backpropagation
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            if task == 'multi-label, binary-class':
                # Threshold outputs to get binary predictions (1 if >= 0.5, else 0)
                predicted = (outputs >= 0.5).float()

                # Calculate accuracy by comparing predictions to labels
                total_val += labels.numel()
                correct_val += (predicted == labels).sum().item()
            else:
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

            # Store labels and predictions for metrics calculation
            all_labels_val.extend(labels.cpu().numpy())
            all_predictions_val.extend(predicted.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        val_accuracy = 100 * correct_val / total_val
        val_accuracies.append(val_accuracy)

        # Calculate additional metrics for validation data
        val_precision = precision_score(all_labels_val, all_predictions_val, average='macro', zero_division=0)
        val_precisions.append(val_precision)
        val_recall = recall_score(all_labels_val, all_predictions_val, average='macro')
        val_recalls.append(val_recall)
        val_f1 = f1_score(all_labels_val, all_predictions_val, average='macro')
        val_f1s.append(val_f1)

        # Calculate the epoch training duration
        epoch_end_time = time.time()

        # Calculate the peak memory allocated in the current epoch
        memory_allocated = torch.cuda.max_memory_allocated()
        epoch_memory_allocated.append(memory_allocated)

        print(f'Epoch {epoch + 1}/{args.epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, '
              f'Train Accuracy: {train_accuracy:.2f}%, Val Accuracy: {val_accuracy:.2f}%, Energy: {measurement.total_energy}J')

        if not os.path.exists(target_directory):
            os.makedirs(target_directory)

        # Save the model checkpoint
        checkpoint_path = os.path.join(target_directory, f'model_epoch_{epoch + 1}.pth')
        torch.save(model.state_dict(), checkpoint_path)


        # Store the training information
        training_info['epochs'][epoch] = {
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'train_precision': train_precision,
            'val_precision': val_precision,
            'train_recall': train_recall,
            'val_recall': val_recall,
            'train_f1': train_f1,
            'val_f1': val_f1,
            'energy': f'{measurement.total_energy or 0}J',
            'train_and_validation_duration': f'{epoch_end_time - epoch_start_time} seconds',
            'epoch_training_duration': f'{epoch_training_time} seconds',
            'max_memory_allocated': f'{memory_allocated / (1024 ** 2):.2f} MB'
        }

        # Early stopping
        if training_info['stopped_at'] is None and epoch > 10:
            early_stopping(avg_val_loss, model)
            if early_stopping.early_stop:
                training_info['stopped_at'] = epoch
                print("Early stopping in epoch: ", epoch)
                # break

    # Calculate the total training energy
    if device != torch.device('cpu'):
        measurement = monitor.end_window("training")
    training_info['total_energy'] = f'{total_training_energy} J'
    print(f"Entire Training Energy: {total_training_energy} J")

    if device != torch.device('cpu'):
        print(f"Entire Training and Validation Energy: {measurement.total_energy} J")
    # Calculate the total training duration
    training_info['training_duration'] = f'{total_training_time} seconds'
    # Calculate the maximum memory allocated during training
    training_info['max_memory_allocated'] = f'{max(epoch_memory_allocated) / (1024 ** 2):.2f} MB'

    # Remove the pruning reparametrizations to make the model explicitly sparse
    if args.pruning_type in ['manual', 'before']:
        remove_pruning(model)

    if args.pruning_type == 'after':
        # Load the best model before pruning
        best_model_path = os.path.join(target_directory, 'best_model.pth')
        model.load_state_dict(torch.load(best_model_path))

        # Debug: Before pruning
        # nonzero, total = count_nonzero_weights(model)
        # print(f'Before pruning: {nonzero}/{total} ({nonzero / total:.2%} non-zero)')

        # Apply pruning
        apply_pruning(model, args.sparsity)
        remove_pruning(model)

        # Debug: After pruning
        # nonzero, total = count_nonzero_weights(model)
        # print(f'After pruning: {nonzero}/{total} ({nonzero / total:.2%} non-zero)')

        # Save the pruned best model
        checkpoint_path = os.path.join(target_directory, f'post_pruned_model.pth')
        torch.save(model.state_dict(), checkpoint_path)

    # Test loop (after training is complete)
    test_model = timm.create_model(args.arch, pretrained=True, num_classes=len(info['label']))
    test_model = test_model.to(device)
    # if args.pruning_type in ['none', 'manual', 'before', 'erdos']:
    #     try:
    #         print("Loading the best model")
    #         cleaned_state_dict = torch.load(os.path.join(target_directory, 'best_model.pth'))
    #     except FileNotFoundError:
    #         print("Load the 'stopped_at' epoch")
    #         cleaned_state_dict = torch.load(os.path.join(target_directory, f'model_epoch_{training_info["stopped_at"]}.pth'))
    if args.pruning_type == 'after':
        try:
            print("Loading the post-pruned model")
            cleaned_state_dict = torch.load(os.path.join(target_directory, 'post_pruned_model.pth'))
        except FileNotFoundError:
            print("Load the 'stopped_at' epoch")
            # cleaned_state_dict = torch.load(os.path.join(target_directory, f'model_epoch_{training_info["stopped_at"]}.pth'))
    else:
        print("Loading the last saved model")
        cleaned_state_dict = torch.load(os.path.join(target_directory, f'model_epoch_{args.epochs}.pth'))

    test_model.load_state_dict(clean_state_dict(cleaned_state_dict))
    torch.save(test_model.state_dict(), os.path.join(target_directory, f'model_epoch_{args.epochs}_compressed.pth'))
    test_model.eval()
    correct_test = 0
    total_test = 0
    all_labels_test = []
    all_predictions_test = []

    total_inference_time = 0
    total_inference_energy = 0
    num_batches = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            if task == 'multi-label, binary-class':
                labels = labels.to(torch.float32).to(device)
            else:
                labels = torch.squeeze(labels, 1).long().to(device)
            
            if device != torch.device('cpu'):
                monitor.begin_window("inference")
            
            start_time = time.time()
            outputs = test_model(inputs)
            # Apply sigmoid for multi-label binary-class tasks
            if task == 'multi-label, binary-class':
                outputs = torch.sigmoid(outputs)

            end_time = time.time()

            if device != torch.device('cpu'):
                inference_measurement = monitor.end_window("inference")

            batch_inference_time = end_time - start_time
            total_inference_time += batch_inference_time

            if device != torch.device('cpu'):
                total_inference_energy += inference_measurement.total_energy

            num_batches += 1

            if task == 'multi-label, binary-class':
                # Threshold outputs to get binary predictions (1 if >= 0.5, else 0)
                predicted = (outputs >= 0.5).float()
                total_test += labels.numel()
                correct_test += (predicted == labels).sum().item()
            else:
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()

            # Store labels and predictions for metrics calculation
            all_labels_test.extend(labels.cpu().numpy())
            all_predictions_test.extend(predicted.cpu().numpy())

    # Calculate average inference time per batch
    avg_inference_time_per_batch = total_inference_time / num_batches
    avg_inference_energy_per_batch = total_inference_energy / num_batches

    test_accuracy = 100 * correct_test / total_test

    # Calculate additional metrics for test data
    test_precision = precision_score(all_labels_test, all_predictions_test, average='macro', zero_division=0)
    test_recall = recall_score(all_labels_test, all_predictions_test, average='macro')
    test_f1 = f1_score(all_labels_test, all_predictions_test, average='macro')

    print('=====================================')
    print('Test Results:')
    print(f'Test Accuracy: {test_accuracy:.2f}%')
    print(f'Test Precision: {test_precision:.4f}')
    print(f'Test Recall: {test_recall:.4f}')
    print(f'Test F1 Score: {test_f1:.4f}')
    print(f'Total Inference Time: {total_inference_time:.6f} seconds')
    print(f'Total Inference Energy: {total_inference_energy:.6f} J')
    print(f'Total Number of Batches: {num_batches}')
    print(f'Average Inference Time per Batch: {avg_inference_time_per_batch:.6f} seconds')
    print(f'Average Inference Energy per Batch: {avg_inference_energy_per_batch:.6f} J')
    print(f'Total Training Time: {total_training_time:.6f} seconds')
    print('=====================================')

    # Save the test results to the training_info dictionary
    training_info['test_results'] = {
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'total_inference_time': total_inference_time,
        'total_inference_energy': total_inference_energy,
        'num_batches': num_batches,
        'avg_inference_time_per_batch': avg_inference_time_per_batch,
        'avg_inference_energy_per_batch': avg_inference_energy_per_batch,
        'total_training_time': total_training_time,
    }

    # Save the training plot metrics
    generate_metrics_plot(train_losses, val_losses, target_directory, 'training_loss_plot.png', training_info['stopped_at'])
    generate_metrics_plot(train_accuracies, val_accuracies, target_directory, 'training_accuracy_plot.png', training_info['stopped_at'])
    generate_metrics_plot(train_precisions, val_precisions, target_directory, 'training_precision_plot.png', training_info['stopped_at'])
    generate_metrics_plot(train_recalls, val_recalls, target_directory, 'training_recall_plot.png', training_info['stopped_at'])
    generate_metrics_plot(train_f1s, val_f1s, target_directory, 'training_f1_plot.png', training_info['stopped_at'])

    with open(os.path.join(target_directory, 'model.json'), 'w') as file:
        json.dump(training_info, file, indent=4)


if __name__ == '__main__':
    # Call the main function
    args = parse_args()

    # Add the freeze_support() call for Windows
    freeze_support()

    # Call the main function
    main(args)
